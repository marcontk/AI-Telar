#!/usr/bin/env perl
# t/46-optim.t — AdamW (weight decay desacoplado, GPU = fórmula), schedules de learning rate,
# LearningRateScheduler y ReduceLROnPlateau
use strict; use warnings;
use Test::More;
use List::Util ();
use PDL;
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Peras qw(:all);

set_random_seed(46);
my $ctx = AI::Telar->context;
sub T { AI::Telar::Tensor->from_array([ @{$_[0]} ], $ctx, [ @{$_[1]} ]) }
sub maxdif { my ($a, $b) = @_; List::Util::max(map { abs($a->[$_] - $b->[$_]) } 0..$#$b) }

# --- AdamW en GPU = fórmula (un paso desde m = v = 0) ---
{
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name => 'data', shape => [4,1,1,5]);
    $D->FullyConnected($d, name => 'fc', num_hidden => 3);
    my $m = AI::Telar::Module->new(graph => $G, context => $ctx);
    $m->bind(data_shapes => [['data', [4,1,1,5]]], for_training => 1);
    my ($lr, $wd, $b1, $b2, $eps) = (0.01, 0.1, 0.9, 0.999, 1e-8);
    $m->init_optimizer(optimizer => 'adamw', lr => $lr, weight_decay => $wd);
    my $th0 = $m->{params}{fc_W}->to_array_flat;
    $m->forward({ data => T([ map { 2*rand()-1 } 1..20 ], [4,1,1,5]) }, is_train => 1);
    my $g = $m->backward(out_grads => [ map { 2*rand()-1 } 1..12 ]);
    my $gw = $g->{fc_W}->to_array_flat;
    $m->update;
    my ($c1, $c2) = (1/(1-$b1), 1/(1-$b2));
    my $ref = [ map { my $t = $th0->[$_] * (1 - $lr*$wd); my $mm = (1-$b1)*$gw->[$_]; my $vv = (1-$b2)*$gw->[$_]**2;
                      $t - $lr * $mm*$c1 / (sqrt($vv*$c2) + $eps) } 0..$#$th0 ];
    ok(maxdif($m->{params}{fc_W}->to_array_flat, $ref) < 1e-6, "AdamW: paso en GPU = fórmula (decay desacoplado + Adam)");
    is(AI::Telar::Backend::XS::fallback_stats()->{adam_step} // 0, 0, "AdamW sin caída a CPU");
}

# --- schedules (por paso, como keras.optimizers.schedules) ---
{
    my $e = ExponentialDecay(initial_learning_rate => 0.1, decay_steps => 10, decay_rate => 0.5);
    is_deeply([ map { sprintf '%.6g', $e->at($_) } 0, 5, 10, 20 ], [ qw(0.1 0.0707107 0.05 0.025) ], "ExponentialDecay");
    my $es = ExponentialDecay(initial_learning_rate => 0.1, decay_steps => 10, decay_rate => 0.5, staircase => 1);
    is_deeply([ map { sprintf '%.6g', $es->at($_) } 0, 9, 10, 19 ], [ qw(0.1 0.1 0.05 0.05) ], "ExponentialDecay staircase");
    my $c = CosineDecay(initial_learning_rate => 0, warmup_target => 1, warmup_steps => 10, decay_steps => 100, alpha => 0.1);
    is_deeply([ map { sprintf '%.6g', $c->at($_) } 0, 5, 10, 60, 110, 500 ], [ qw(0 0.5 1 0.55 0.1 0.1) ], "CosineDecay con warmup");
    my $p = PiecewiseConstantDecay(boundaries => [100, 200], values => [1, 0.5, 0.1]);
    is_deeply([ map { $p->at($_) } 0, 100, 101, 200, 201 ], [ 1, 1, 0.5, 0.5, 0.1 ], "PiecewiseConstantDecay");
    ok(!eval { PiecewiseConstantDecay(boundaries => [1], values => [1]); 1 }, "PiecewiseConstantDecay mal formado: error claro");
}

# --- en fit ---
my $X = random(float, 64, 6) * 2 - 1;
my $Y = ($X->slice(':,0:1') * 2)->sever;
sub mk { my $i = Input(shape => [6]); Model(inputs => $i, outputs => Dense(2)->(Dense(16, activation => 'relu')->($i))) }
{
    my $sch = ExponentialDecay(initial_learning_rate => 0.01, decay_steps => 4, decay_rate => 0.5);
    my $m = mk(); $m->compile(optimizer => Adam(learning_rate => $sch), loss => 'mse');
    my $H = $m->fit($X, $Y, batch_size => 16, epochs => 3, verbose => 0)->history;   # 4 pasos por época
    is_deeply([ map { sprintf '%.6g', $_ } @{ $H->{learning_rate} } ], [ map { sprintf '%.6g', $sch->at(4*$_ + 3) } 0..2 ],
              "fit con schedule: learning_rate por paso (historial = último paso de cada época)");
}
{
    my $m = mk(); $m->compile(optimizer => Adam(learning_rate => 0.1), loss => 'mse');
    my $H = $m->fit($X, $Y, batch_size => 16, epochs => 4, verbose => 0,
                    callbacks => [ LearningRateScheduler(sub { my ($ep, $lr) = @_; 0.01 * 0.5**$ep }) ])->history;
    is_deeply([ map { sprintf '%.6g', $_ } @{ $H->{learning_rate} } ], [ qw(0.01 0.005 0.0025 0.00125) ], "LearningRateScheduler por época");
}
{
    my $m = mk(); $m->compile(optimizer => Adam(learning_rate => 0.01), loss => 'mse');
    # min_delta enorme: nunca "mejora" tras la primera época -> baja el lr cada época desde la segunda
    my $H = $m->fit($X, $Y, batch_size => 16, epochs => 4, verbose => 0,
                    callbacks => [ ReduceLROnPlateau(monitor => 'loss', factor => 0.5, patience => 1, min_delta => 1e9) ])->history;
    is_deeply([ map { sprintf '%.6g', $_ } @{ $H->{learning_rate} } ], [ qw(0.01 0.01 0.005 0.0025) ], "ReduceLROnPlateau");
}
{
    my $m = mk(); $m->compile(optimizer => Adam(learning_rate => ExponentialDecay(initial_learning_rate => 0.01, decay_steps => 4, decay_rate => 0.5)), loss => 'mse');
    ok(!eval { $m->fit($X, $Y, batch_size => 16, epochs => 1, verbose => 0, callbacks => [ LearningRateScheduler(sub { 0.1 }) ]); 1 },
       "schedule + LearningRateScheduler: error claro");
}
# --- AdamW achica los pesos respecto de Adam (misma semilla, mismos datos) ---
{
    my %norm;
    for my $o (['adam', Adam(learning_rate => 1e-2)], ['adamw', AdamW(learning_rate => 1e-2, weight_decay => 0.5)]) {
        set_random_seed(7);
        my $m = mk(); $m->compile(optimizer => $o->[1], loss => 'mse');
        $m->fit($X, $Y, batch_size => 16, epochs => 20, shuffle => 0, verbose => 0);
        my $P = $m->module->{params}; my $s = 0;
        for my $k (grep { /_W$/ } keys %$P) { $s += $_**2 for @{ $P->{$k}->to_array_flat } }
        $norm{ $o->[0] } = sqrt $s;
    }
    ok($norm{adamw} < 0.9 * $norm{adam}, sprintf("AdamW: pesos más chicos que Adam (|W| %.3f vs %.3f)", $norm{adamw}, $norm{adam}));
}

done_testing();
