#!/usr/bin/env perl
# t/18-module-init.t
# Inicialización de parámetros en Module::bind y paso de atributos DSL -> Graph.
# Bugs corregidos 2026-11-19:
#   - _init_params_xavier ignoraba 'init' (bias/beta/gamma salían aleatorios)
#   - DSL::Deconvolution no pasaba no_bias ni impl al nodo
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;

my $ctx = AI::Telar->context;

srand(18);
my $G = AI::Telar::Graph->new;
my $D = AI::Telar::DSL->new($G);
my $x = $G->Input(name=>'data', shape=>[1,16,16,8]);
my $c = $D->Convolution($x, name=>'c1', kernel=>[3,3], num_filter=>32, pad=>'SAME');
my $n = $D->InstanceNorm($c, name=>'in1');
my $u = $D->Deconvolution($n, name=>'up', kernel=>[4,4], num_filter=>16, stride=>[2,2],
                          pad=>'SAME', no_bias=>1, impl=>'native');
my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
$m->bind(data_shapes=>[['data',[1,16,16,8]]], for_training=>0);

# --- atributos del nodo Deconvolution ---
my ($dn) = grep { ($_->{type}//'') eq 'Deconvolution' } @{ $G->{nodes} };
is($dn->{attrs}{impl}, 'native', 'Deconvolution: impl llega al nodo');
ok($dn->{attrs}{no_bias},        'Deconvolution: no_bias llega al nodo');
ok(!exists $m->{params}{up_b},   'Deconvolution no_bias: no se registra up_b');

# --- inicialización por rol ---
my %seen;
for my $name (sort keys %{ $G->{params} }) {
    my $spec = $G->{params}{$name};
    my $role = $spec->{role} // '';
    my $v    = $m->{params}{$name}->to_array_flat;
    $seen{$role}++;
    if ($role eq 'bias' || $role eq 'beta') {
        is(max(map { abs } @$v), 0, "$name ($role): todo 0");
    } elsif ($role eq 'gamma') {
        is(max(map { abs($_-1) } @$v), 0, "$name ($role): todo 1");
    } elsif ($role eq 'weight') {
        my @s = @{ $spec->{shape} };
        my $std_exp = sqrt(2 / ($s[0]*$s[1]*$s[2] + $s[0]*$s[1]*$s[3]));
        my $mean = sum(@$v)/@$v;
        my $std  = sqrt(sum(map { ($_-$mean)**2 } @$v)/@$v);
        ok(abs($std/$std_exp - 1) < 0.15, sprintf("%s (weight): std Xavier %.4f ~ %.4f", $name, $std, $std_exp));
        ok(abs($mean) < 3*$std_exp/sqrt(@$v), "$name (weight): media ~ 0");
    }
}
ok($seen{gamma} && $seen{beta} && $seen{bias} && $seen{weight}, 'se revisaron weight, bias, gamma y beta');

done_testing();
