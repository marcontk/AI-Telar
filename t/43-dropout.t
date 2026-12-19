#!/usr/bin/env perl
# t/43-dropout.t — Dropout invertido en GPU (máscara por hash de la semilla, igual a la referencia en host),
# entrenamiento vs inferencia, backward con la misma máscara, y capa Dropout de Peras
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

CORE::srand(43); PDL::srandom(43);
my $ctx = AI::Telar->context;
my $B   = 'AI::Telar::Backward';
sub T { AI::Telar::Tensor->from_array([ @{$_[0]} ], $ctx, [ @{$_[1]} ]) }
AI::Telar::Backend::XS::fallback_reset();

# --- kernel: GPU = host bit a bit, fracción y escala ---
{
    my $n = 4*16*16*8;
    my $x = [ map { 1 + rand() } 1..$n ];
    my $Y = T($x, [4,16,16,8])->dropout(0.3, 12345)->to_array_flat;
    my $yh = $B->can('dropout')->($x, 0.3, 12345);
    is(scalar(grep { ($Y->[$_] == 0) != ($yh->[$_] == 0) } 0..$n-1), 0, "dropout: misma máscara en GPU y host");
    ok(List::Util::max(map { abs($Y->[$_] - $yh->[$_]) } 0..$n-1) < 1e-5, "dropout: mismos valores (escala 1/(1-p))");
    my $z = grep { $_ == 0 } @$Y;
    ok(abs($z/$n - 0.3) < 0.02, sprintf("dropout: apaga ~30%% (%.3f)", $z/$n));
    my $Y2 = T($x, [4,16,16,8])->dropout(0.3, 12346)->to_array_flat;
    ok(scalar(grep { ($Y->[$_] == 0) != ($Y2->[$_] == 0) } 0..$n-1) > $n/10, "otra semilla, otra máscara");
    my $s = 0; $s += $_ for @$Y; my $sx = 0; $sx += $_ for @$x;
    ok(abs($s/$sx - 1) < 0.03, "dropout invertido: conserva la media");
}

# --- en el grafo: entrenamiento vs inferencia, backward con la misma máscara (GPU = host) ---
{
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name => 'data', shape => [8,1,1,20]);
    $D->FullyConnected($D->Dropout($D->Activation($D->FullyConnected($d, name => 'fc1', num_hidden => 32), name => 'a1'),
                                   name => 'do', p => 0.5), name => 'fc2', num_hidden => 3);
    my $m = AI::Telar::Module->new(graph => $G, context => $ctx);
    $m->bind(data_shapes => [['data', [8,1,1,20]]], for_training => 1);
    my $x = T([ map { 2*rand()-1 } 1..160 ], [8,1,1,20]);
    my $p1 = $m->forward({ data => $x })->to_array_flat;
    my $p2 = $m->forward({ data => $x })->to_array_flat;
    is_deeply($p1, $p2, "inferencia: determinista (Dropout = identidad)");
    my $t1 = $m->forward({ data => $x }, is_train => 1)->to_array_flat; delete $m->{_tape};
    my $t2 = $m->forward({ data => $x }, is_train => 1)->to_array_flat; delete $m->{_tape};
    ok(List::Util::max(map { abs($t1->[$_] - $t2->[$_]) } 0..$#$t1) > 1e-4, "entrenamiento: cada paso, otra máscara");
    my $v1 = $m->forward({ data => $x }, is_train => 1, training => 0)->to_array_flat; delete $m->{_tape};
    is_deeply($v1, $p1, "is_train => 1, training => 0 (validación): sin dropout");

    my $R = [ map { 2*rand()-1 } 1..24 ];
    $m->{dropout_seed} = 777;                                        # misma máscara en los dos backward
    $m->forward({ data => $x }, is_train => 1); my $gG = $m->backward(out_grads => $R);
    $m->forward({ data => $x }, is_train => 1); my $gH = $m->backward(out_grads => $R, impl => 'host');
    for my $k (sort keys %$gH) {
        my ($a, $b) = ($gG->{$k}->to_array_flat, $gH->{$k});
        ok(List::Util::max(map { abs($a->[$_] - $b->[$_]) } 0..$#$b) < 1e-4, "backward con dropout: grad $k GPU = host");
    }
    # semilla fija: el modelo es una función fija de los pesos -> derivada numérica
    my $Lf = sub { my $y = $m->forward({ data => $x }, is_train => 1)->to_array_flat; delete $m->{_tape};
                   my $s = 0; $s += $y->[$_]*$R->[$_] for 0..$#$R; $s };
    my $th = $m->{params}{fc1_W}->to_array_flat; my $v = [ map { 2*rand()-1 } @$th ]; my $h = 1e-3;
    $m->set_param('fc1_W', [ map { $th->[$_] + $h*$v->[$_] } 0..$#$th ]); my $Lp = $Lf->();
    $m->set_param('fc1_W', [ map { $th->[$_] - $h*$v->[$_] } 0..$#$th ]); my $Lm = $Lf->();
    $m->set_param('fc1_W', $th);
    my $ana = 0; my $ga = $gG->{fc1_W}->to_array_flat; $ana += $ga->[$_]*$v->[$_] for 0..$#$v;
    my $num = ($Lp-$Lm)/(2*$h);
    ok(abs($num-$ana) <= 2e-2*List::Util::max(abs $num, abs $ana) + 2e-2, "dropout: d/d fc1_W analítico = numérico")
        or diag "analítico=$ana numérico=$num";
}
is(AI::Telar::Backend::XS::fallback_stats()->{dropout} // 0, 0, "dropout sin caída a CPU");

# --- Peras ---
{
    my $i = Input(shape => [10]);
    my $o = Dense(2)->(Dropout(0.5)->(Dense(16, activation => 'relu')->($i)));
    my $m = Model(inputs => $i, outputs => $o);
    like((grep { $_->class_name eq 'Dropout' } @{ $m->layers })[0]->name, qr/^dropout/, "capa Dropout (nombre Keras)");
    my $X = random(float, 64, 10);
    my $P1 = $m->predict($X, batch_size => 16); my $P2 = $m->predict($X, batch_size => 16);
    ok(max(abs($P1 - $P2)) == 0, "predict: Dropout inactivo (determinista)");
    my $Y = $X->slice(':,0:1')->sever * 2;
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
    my $H = $m->fit($X, $Y, batch_size => 16, epochs => 60, verbose => 0)->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 3, sprintf("fit con Dropout: la pérdida baja (%.4f -> %.4f)", $H->{loss}[0], $H->{loss}[-1]));
    ok(!eval { Dropout(1.0); 1 }, "Dropout(1.0): error claro");
}

done_testing();
