#!/usr/bin/env perl
# t/32-train.t
# Fase B (docs/DISENO-backward-grafo.md §5, §6, §8.4–8.6):
#   - mse_mask en GPU = referencia host (valor y dP), sin fallback
#   - Adam en GPU = Adam en doble precisión en Perl (3 pasos), sin fallback
#   - train_step con Adam: la pérdida baja >= 10x
#   - memoria estable entre pasos
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;

sub T     { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd   { [ map { 2*rand()-1 } 1..$_[0] ] }
sub f32   { [ unpack 'f*', pack 'f*', @{$_[0]} ] }
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }
sub maxdiff { my ($a,$b) = @_; max map { abs($a->[$_]-$b->[$_]) } 0..$#$a }
sub fb_ok { my ($tag) = @_; my $fb = AI::Telar::Backend::XS::fallback_stats();
    is_deeply($fb, {}, "$tag: sin fallback a CPU") or diag "fallbacks: ".join(', ', map { "$_=$fb->{$_}" } sort keys %$fb) }

sub make_model {
    my ($xs) = @_;
    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name=>'data', shape=>$xs);
    my $e = $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>6, pad=>'SAME'), name=>'a1');
    $D->Convolution($e, name=>'c2', kernel=>[3,3], num_filter=>2, pad=>'SAME');
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->bind(data_shapes=>[['data',$xs]], for_training=>1);
    return $m;
}

srand(32);

# --- mse_mask: GPU vs host ---
{
    my $ps = [2,5,4,2];
    my ($P, $Tg) = (f32(rnd(numel($ps))), f32(rnd(numel($ps))));
    my $M = [ map { rand() < 0.7 ? 1 : 0 } 1..2*5*4 ];
    my $m = make_model([1,4,4,2]);
    AI::Telar::Backend::XS::fallback_reset();
    my ($L, $dP) = $m->mse_mask_loss(T($P,$ps), $Tg, $M);
    fb_ok('mse_mask');
    ok(Scalar::Util::blessed($dP), 'mse_mask: dP queda en GPU (Tensor)');
    my ($Lr, $dPr) = AI::Telar::Backward::mse_mask($P, $Tg, $M, $ps);
    ok(abs($L-$Lr) <= 1e-5*max(1,abs($Lr)), sprintf('mse_mask: L GPU = host (%.6g vs %.6g)', $L, $Lr));
    ok(maxdiff($dP->to_array_flat, $dPr) <= 1e-6, 'mse_mask: dP GPU = host');
    my (undef, $dP2) = $m->mse_mask_loss(T($P,$ps), $Tg, $M, no_loss=>1);
    ok(maxdiff($dP2->to_array_flat, $dPr) <= 1e-6, 'mse_mask no_loss: mismo dP');
}

# --- Adam: GPU vs referencia en doble precisión ---
{
    my $m = make_model([1,4,4,2]);
    $m->init_optimizer(optimizer=>'adam', lr=>1e-2);
    my %th = map { $_ => $m->{params}{$_}->to_array_flat } keys %{ $m->{params} };
    my (%mo, %vo);
    my ($b1,$b2,$eps,$lr) = (0.9, 0.999, 1e-8, 1e-2);
    AI::Telar::Backend::XS::fallback_reset();
    for my $t (1..3) {
        my %g = map { $_ => f32(rnd(scalar @{ $th{$_} })) } keys %th;
        $m->{grads} = { %g };
        $m->update;
        for my $nm (keys %th) {
            my ($tv, $gv) = ($th{$nm}, $g{$nm});
            $mo{$nm} //= [ (0) x @$tv ]; $vo{$nm} //= [ (0) x @$tv ];
            for my $i (0..$#$tv) {
                $mo{$nm}[$i] = $b1*$mo{$nm}[$i] + (1-$b1)*$gv->[$i];
                $vo{$nm}[$i] = $b2*$vo{$nm}[$i] + (1-$b2)*$gv->[$i]**2;
                $tv->[$i] -= $lr * ($mo{$nm}[$i]/(1-$b1**$t)) / (sqrt($vo{$nm}[$i]/(1-$b2**$t)) + $eps);
            }
        }
    }
    fb_ok('adam');
    my $err = max map { maxdiff($m->{params}{$_}->to_array_flat, $th{$_}) } keys %th;
    ok($err <= 1e-5, sprintf('adam: 3 pasos GPU = referencia (max err %.2e)', $err));
    # el forward ve los pesos actualizados (nodos apuntan al mismo tensor, modificado en el lugar)
    my ($cn) = grep { ($_->{name}//'') eq 'c1' } @{ $m->{graph}{nodes} };
    ok(maxdiff($cn->{_W}->to_array_flat, $th{c1_W}) <= 1e-5, 'adam: el nodo c1 ve el peso actualizado');
}

# --- train_step con Adam: alumno imita a un maestro fijo; la pérdida baja >= 10x; memoria estable ---
{
    my $xs = [4,8,8,2];
    my $teacher = make_model($xs);
    my $student = make_model($xs);
    $student->init_optimizer(optimizer=>'adam', lr=>1e-2);
    my $X  = rnd(numel($xs));
    my $Y  = $teacher->forward({ data => T($X, $xs) })->to_array_flat;
    my $Mk = [ map { rand() < 0.8 ? 1 : 0 } 1..4*8*8 ];
    my ($Xt, $Yt, $Mt) = (T($X,$xs), T($Y,$xs), T($Mk,[4,8,8,1]));

    my $L0 = $student->train_step(feeds=>{ data=>$Xt }, label=>$Yt, mask=>$Mt);
    my ($L, $mem20, $mem) = ($L0);
    AI::Telar::Backend::XS::fallback_reset();
    for my $step (2..200) {
        $L = $student->train_step(feeds=>{ data=>$Xt }, label=>$Yt, mask=>$Mt);
        $mem20 = AI::Telar::Backend::XS::device_allocated_bytes($ctx) if $step == 20;
    }
    $mem = AI::Telar::Backend::XS::device_allocated_bytes($ctx);
    ok($L < $L0/10, sprintf('train_step Adam: la pérdida baja >= 10x (%.4g -> %.4g)', $L0, $L));
    fb_ok('train_step (mse_mask + adam)');
    my $dmb = ($mem - $mem20)/2**20;
    ok($dmb < 1, sprintf('memoria estable entre el paso 20 y el 200 (%+.2f MB)', $dmb));
}

done_testing();
