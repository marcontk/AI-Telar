#!/usr/bin/env perl
# t/52-freeze.t — Module: freeze/unfreeze (transfer learning) y poda del backward
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Data qw(pdl_to_tensor);

AI::Telar::set_random_seed(52);
my ($N, $H, $W) = (4, 8, 8);
my $G = AI::Telar::Graph->new;
my $D = AI::Telar::DSL->new($G);
my $x = $G->Input(name => 'data', shape => [$N, $H, $W, 2]);
my $h = $D->Activation($D->Convolution($x, name => 'c1', num_filter => 4, kernel => [3,3], pad => 'SAME'), name => 'r1', act_type => 'relu');
$h    = $D->Pooling($h, name => 'p1', pool_type => 'max', kernel => [2,2], stride => [2,2]);
my $y = $D->Convolution($h, name => 'c2', num_filter => 2, kernel => [3,3], pad => 'SAME');
my $m = AI::Telar::Module->new(graph => $G, outputs => [$y], context => AI::Telar->context);
$m->bind(data_shapes => [[ 'data', [$N, $H, $W, 2] ]], for_training => 1);

my $X = pdl_to_tensor(random(float, $N, 2, $H, $W) * 2 - 1);
my $T = pdl_to_tensor(random(float, $N, 2, $H/2, $W/2) * 2 - 1);
my $M = pdl_to_tensor(ones(float, $N, 1, $H/2, $W/2));
my $flat = sub { [ map { 0 + $_ } @{ $_[0]->to_array_flat } ] };
my $grads = sub {
    my $P = $m->forward({ data => $X }, is_train => 1);
    my (undef, $dP) = $m->mse_mask_loss($P, $T, $M);
    $m->backward(out_grads => [ $dP ]);
    return { map { $_ => $flat->($m->{grads}{$_}) } keys %{ $m->{grads} } };
};
my $maxdif = sub { my ($a, $b) = @_; my $d = 0; for (0 .. $#$a) { my $e = abs($a->[$_] - $b->[$_]); $d = $e if $e > $d } $d };

my $g0 = $grads->();
ok(exists $g0->{c1_W} && exists $g0->{c2_W}, "sin congelar: gradientes de c1 y c2");
ok($m->{input_grads}{data}, "sin congelar: gradiente de la entrada (como antes)");

$m->freeze('c1_W', 'c1_b');
is_deeply([ $m->frozen_params ], [ 'c1_W', 'c1_b' ], "frozen_params");
is_deeply([ $m->trainable_params ], [ 'c2_W', 'c2_b' ], "trainable_params");
delete $m->{input_grads};
my $g1 = $grads->();
ok(!exists $g1->{c1_W} && !exists $g1->{c1_b}, "c1 congelada: sin gradiente");
cmp_ok($maxdif->($g1->{c2_W}, $g0->{c2_W}), '<', 1e-6, "c2: mismo gradiente con poda");
cmp_ok($maxdif->($g1->{c2_b}, $g0->{c2_b}), '<', 1e-6, "c2 bias: mismo gradiente con poda");
ok(!$m->{input_grads}{data}, "con congelados: no se calcula el gradiente de la entrada");
ok(!eval { $m->freeze('no_existe'); 1 }, "freeze de un parámetro inexistente: error");

my %before = map { $_ => $flat->($m->{params}{$_}) } qw(c1_W c1_b c2_W);
$m->init_optimizer(optimizer => 'adam', lr => 1e-2);
ok(!$m->{_opt}{m}{c1_W}, "sin estados de Adam para c1 congelada");
for (1 .. 5) { $grads->(); $m->update }
is($maxdif->($flat->($m->{params}{c1_W}), $before{c1_W}), 0, "c1_W no cambió (congelada)");
is($maxdif->($flat->($m->{params}{c1_b}), $before{c1_b}), 0, "c1_b no cambió (congelada)");
cmp_ok($maxdif->($flat->($m->{params}{c2_W}), $before{c2_W}), '>', 1e-4, "c2_W sí cambió");

$m->unfreeze;
is_deeply([ $m->frozen_params ], [], "unfreeze sin nombres: todo entrenable");
$grads->(); $m->update;
cmp_ok($maxdif->($flat->($m->{params}{c1_W}), $before{c1_W}), '>', 0, "descongelada: c1_W entrena (estados de Adam creados al vuelo)");

done_testing;
