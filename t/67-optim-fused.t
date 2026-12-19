#!/usr/bin/env perl
# t/67-optim-fused.t — optimizador fusionado (un kernel, un envío para todos los parámetros)
# contra el paso con operaciones de Tensor (_step_ops), en SGD, SGD+momentum, Adam (+L2) y AdamW.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var);

PDL::srandom(67);
my $M = 'AI::Telar::Backend::XS';

my @cfg = (
    [ 'sgd',          type => 'sgd',   lr => 0.1 ],
    [ 'sgd+momentum', type => 'sgd',   lr => 0.05, momentum => 0.9, weight_decay => 0.01 ],
    [ 'adam',         type => 'adam',  lr => 0.01 ],
    [ 'adam+L2',      type => 'adam',  lr => 0.01, weight_decay => 0.05 ],
    [ 'adamw',        type => 'adamw', lr => 0.01, weight_decay => 0.1 ],
);
my @shapes = ([5], [3, 4], [2, 3, 4], [300]);
my @w0 = map { (random(double, reverse @$_) * 2 - 1)->float } @shapes;
my @gs = map { my $s = $_; [ map { (random(double, reverse @$s) * 2 - 1)->float } 1 .. 6 ] } @shapes;

for my $c (@cfg) {
    my ($name, %o) = @$c;
    my @pf = map { var($_->copy) } @w0;          # fusionado
    my @po = map { var($_->copy) } @w0;          # por operaciones
    my $of = AI::Telar::Autograd::Optim->new(params => \@pf, %o);
    my $oo = AI::Telar::Autograd::Optim->new(params => \@po, %o);
    $M->can('queue_stats_reset')->();
    my $commits = 0;
    for my $it (0 .. 5) {
        for my $i (0 .. $#shapes) {
            my $g = AI::Telar::Tensor->from_pdl_packed($gs[$i][$it], $pf[$i]->tensor->{context}, $shapes[$i]);
            $pf[$i]{grad} = $g;
            $po[$i]{grad} = $g;
        }
        my $q0 = $M->can('queue_stats')->();
        $of->step;
        my $q1 = $M->can('queue_stats')->();
        $commits += ($q1->{commits} - $q0->{commits}) + ($q1->{batch_ops} - $q0->{batch_ops});   # envíos o ops en lote
        $oo->_step_ops;
    }
    my $err = 0;
    for my $i (0 .. $#shapes) {
        my $d = max(abs($pf[$i]->pdl - $po[$i]->pdl));
        $err = $d if $d > $err;
    }
    ok($err < 1e-5, "$name: fusionado = por operaciones tras 6 pasos") or diag("diferencia máxima $err");
    SKIP: { skip 'backend síncrono: sin cola de GPU que contar', 1 unless AI::Telar::Backend::is_async();
        is($commits, 6, "$name: una sola operación de GPU por paso para ".scalar(@shapes)." parámetros");
    }
}

# parámetros sin gradiente se saltan; el estado sigue por parámetro
{
    my @p = map { var($_->copy) } @w0[0, 1];
    my $o = AI::Telar::Autograd::Optim->new(params => \@p, type => 'adam', lr => 0.1);
    $p[0]{grad} = AI::Telar::Tensor->from_pdl_packed($gs[0][0], $p[0]->tensor->{context}, [5]);
    my $before = $p[1]->pdl->copy;
    $o->step;
    ok(max(abs($p[1]->pdl - $before)) == 0, 'un parámetro sin gradiente no cambia');
    ok(max(abs($p[0]->pdl - $w0[0])) > 0.05, 'el parámetro con gradiente sí cambia (Adam: ~lr por elemento)');
}

done_testing;
