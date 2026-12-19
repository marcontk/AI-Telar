#!/usr/bin/env perl
# t/42-softmax-ce.t — Softmax por canales y entropía cruzada fusionada (GPU = host, derivada numérica),
# y clasificación con Peras (Dense + softmax + SparseCategoricalCrossentropy + accuracy)
use strict; use warnings;
use Test::More;
use List::Util ();
use PDL;
use AI::Telar;
use AI::Telar::Backward;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Peras qw(:all);

CORE::srand(42); PDL::srandom(42);
my $ctx = AI::Telar->context;
my $B   = 'AI::Telar::Backward';
sub T { AI::Telar::Tensor->from_array([ @{$_[0]} ], $ctx, [ @{$_[1]} ]) }
sub rnd { [ map { 3*(2*rand()-1) } 1..$_[0] ] }
sub maxdif { my ($a, $b) = @_; List::Util::max(map { abs($a->[$_] - $b->[$_]) } 0..$#$b) }
AI::Telar::Backend::XS::fallback_reset();

# --- softmax por canales: GPU = host ---
{
    my ($xs, $K) = ([2,3,3,5], 5);
    my $x = rnd(90);
    my $Y = T($x, $xs)->softmax_ch;
    my $yh = $B->can('softmax_ch')->($x, $K);
    ok(maxdif($Y->to_array_flat, $yh) < 1e-6, "softmax forward GPU = host");
    my $y = $Y->to_array_flat; my $ok = 1;
    for (my $o = 0; $o < @$y; $o += $K) { my $s = 0; $s += $y->[$o+$_] for 0..$K-1; $ok = 0 if abs($s - 1) > 1e-5 }
    ok($ok, "softmax: cada fila suma 1");
    ok(maxdif(T([1000, 0, -1000], [1,1,1,3])->softmax_ch->to_array_flat, [1, 0, 0]) < 1e-6, "softmax estable con logits grandes");
    my $g = rnd(90);
    my $dX = $Y->softmax_ch_backward(T($g, $xs));
    ok(maxdif($dX->to_array_flat, $B->can('softmax_ch_bwd')->($yh, $g, $K)) < 1e-5, "softmax backward GPU = host");
}

# --- entropía cruzada fusionada: GPU = host (sparse / one-hot, con y sin máscara) ---
for my $case ([1, 0], [1, 1], [0, 0], [0, 1]) {
    my ($sparse, $masked) = @$case;
    my $tag = ($sparse ? 'sparse' : 'one-hot') . ($masked ? ' con máscara' : '');
    my ($R, $K) = (12, 4);
    my $z = rnd($R*$K);
    my @cls = map { int rand $K } 1..$R;
    my $t = $sparse ? [ @cls ] : [ map { my $c = $_; map { $_ == $c ? 1 : 0 } 0..$K-1 } @cls ];
    my $m = $masked ? [ map { rand() < 0.3 ? 0 : 1 } 1..$R ] : undef;
    my ($Lh, $dzh, $ah) = $B->can('softmax_ce')->($z, $K, $t, $sparse, $m);
    # from_logits => 1: solo usa el contexto (sin grafo)
    my ($L, $dZ, $acc) = AI::Telar::Module::softmax_ce_loss(bless({ context => $ctx, outputs => [0] }, 'AI::Telar::Module'),
                            T($z, [$R,1,1,$K]), T($t, [$R,1,1,($sparse ? 1 : $K)]), ($m ? T($m, [$R,1,1,1]) : undef),
                            sparse => $sparse, from_logits => 1);
    ok(abs($L - $Lh) < 1e-5 * (1 + abs $Lh), "CE $tag: pérdida GPU = host") or diag "gpu=$L host=$Lh";
    ok(maxdif($dZ->to_array_flat, $dzh) < 1e-6, "CE $tag: dZ GPU = host");
    ok(abs($acc - $ah) < 1e-6, "CE $tag: accuracy GPU = host");
}
{
    my $fb = AI::Telar::Backend::XS::fallback_stats();
    is(($fb->{softmax} // 0) + ($fb->{softmax_bwd} // 0) + ($fb->{softmax_ce} // 0), 0, "softmax y CE sin caída a CPU");
}

# --- derivada de la CE a través del grafo (FC -> softmax), contra diferencias finitas ---
{
    my ($N, $D0, $K) = (6, 5, 3);
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name => 'data', shape => [$N,1,1,$D0]);
    $D->Activation($D->FullyConnected($d, name => 'fc', num_hidden => $K), name => 'sm', act_type => 'softmax');
    my $m = AI::Telar::Module->new(graph => $G, context => $ctx);
    $m->bind(data_shapes => [['data', [$N,1,1,$D0]]], for_training => 1);
    my $x = rnd($N*$D0); my $lab = [ map { int rand $K } 1..$N ];
    my $loss = sub { my $P = $m->forward({ data => T($x, [$N,1,1,$D0]) }, is_train => 1);
                     my ($L, $dZ, $a, $zid) = $m->softmax_ce_loss($P, T($lab, [$N,1,1,1]), undef, sparse => 1);
                     return ($L, $dZ, $zid) };
    my ($L0, $dZ, $zid) = $loss->();
    isnt($zid, $m->{outputs}[0], "from_logits => 0: el gradiente entra en los logits (antes del softmax)");
    my $g = $m->backward(seed => { $zid => $dZ });
    for my $p (qw(fc_W fc_b)) {
        my $gv = $g->{$p}->to_array_flat; my $th = $m->{params}{$p}->to_array_flat;
        my $v  = rnd(scalar @$th); my $h = 1e-3;
        $m->set_param($p, [ map { $th->[$_] + $h*$v->[$_] } 0..$#$th ]); my ($Lp) = $loss->(); delete $m->{_tape};
        $m->set_param($p, [ map { $th->[$_] - $h*$v->[$_] } 0..$#$th ]); my ($Lm) = $loss->(); delete $m->{_tape};
        $m->set_param($p, $th);
        my $num = ($Lp - $Lm) / (2*$h); my $ana = 0; $ana += $gv->[$_]*$v->[$_] for 0..$#$v;
        ok(abs($num - $ana) <= 2e-2*List::Util::max(abs $num, abs $ana) + 1e-3, "CE: d/d $p analítico = numérico")
            or diag "analítico=$ana numérico=$num";
    }
}

# --- Peras: clasificador de 3 nubes de puntos ---
my ($Ntr, $Dim, $K) = (300, 6, 3);
my $centers = random(float, $Dim, $K) * 6 - 3;                           # (D, K)
my $lab = (random($Ntr) * $K)->floor->long;                               # (N)
my $X = (random(float, $Dim, $Ntr) - 0.5) + $centers->dice_axis(1, $lab); # (D, N): channels_last
$X = $X->reorder(1, 0)->sever;                                            # (N, D)
my $Y = $lab->float;                                                      # (N) clases

sub clf { my %o = @_; my $i = Input(shape => [$Dim]);
    my $h = Dense(16, activation => 'relu')->($i);
    Model(inputs => $i, outputs => Dense($K, ($o{logits} ? () : (activation => 'softmax')))->($h)) }
{
    my $m = clf();
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $H = $m->fit($X, $Y, batch_size => 30, epochs => 30, verbose => 0, validation_split => 0.2,
                    callbacks => [ EarlyStopping(monitor => 'val_accuracy', patience => 30, restore_best_weights => 1) ])->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 4, sprintf("sparse CE: la pérdida baja >= 4x (%.3f -> %.3f)", $H->{loss}[0], $H->{loss}[-1]));
    ok($H->{accuracy}[-1] > 0.95, sprintf("sparse CE: accuracy de entrenamiento %.3f > 0.95", $H->{accuracy}[-1]));
    ok(exists $H->{val_accuracy}, "historial con val_accuracy");
    my $P = $m->predict($X, batch_size => 30);
    is_deeply([ $P->dims ], [$Ntr, $K], "predict: probabilidades (N, K)");
    ok(max(abs($P->xchg(0,1)->sumover - 1)) < 1e-4, "predict: cada fila suma 1 (softmax)");
    my $pred = $P->xchg(0,1)->maximum_ind;
    my $hit = ($pred == $lab)->float->avg;                         # float: avg de un entero divide entero (297/300 -> 0)
    ok($hit > 0.95, sprintf("predict: argmax acierta %.3f", $hit));
    my $e = $m->evaluate($X, $Y, batch_size => 30);
    ok($e->{accuracy} > 0.95 && defined $e->{loss}, sprintf("evaluate: accuracy %.3f", $e->{accuracy}));
}
{
    my $m = clf(logits => 1);
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => SparseCategoricalCrossentropy(from_logits => 1), metrics => ['acc']);
    my $H = $m->fit($X, $Y, batch_size => 30, epochs => 30, verbose => 0)->history;
    ok($H->{accuracy}[-1] > 0.95, sprintf("from_logits => 1: accuracy %.3f", $H->{accuracy}[-1]));
}
{
    my $oh = zeroes(float, $Ntr, $K); $oh->index2d(sequence($Ntr), $lab) .= 1;    # one-hot (N, K)
    my $m = clf();
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => CategoricalCrossentropy(), metrics => ['accuracy']);
    my $H = $m->fit($X, $oh, batch_size => 30, epochs => 30, verbose => 0)->history;
    ok($H->{accuracy}[-1] > 0.95, sprintf("categorical (one-hot): accuracy %.3f", $H->{accuracy}[-1]));
}
ok(!eval { clf()->compile(loss => 'sparse_categorical_crossentropy', metrics => ['mse']); 1 }, "mse con entropía cruzada: error claro");
ok(!eval { my $m = clf(logits => 1); $m->compile(loss => 'sparse_categorical_crossentropy');
           $m->fit($X, $Y, batch_size => 30, epochs => 1, verbose => 0); 1 }, "salida sin softmax y from_logits => 0: error claro");

done_testing();
