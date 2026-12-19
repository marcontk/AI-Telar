#!/usr/bin/env perl
# t/40-dense.t — Flatten / Reshape / Dense (FullyConnected = conv 1x1 en GPU) en Peras
# (el grad-check de FullyConnected y Reshape está en t/31-grad-graph.t)
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar;
use AI::Telar::Peras qw(:all);

CORE::srand(40); PDL::srandom(40);
my $dir = tempdir(CLEANUP => 1);

# --- view_as: otra forma, misma memoria, sin copiar ---
{
    my $ctx = AI::Telar->context;
    my $t = AI::Telar::Tensor->from_array([ map { $_ - 5 } 0..23 ], $ctx, [2,2,2,3]);
    my $v = $t->view_as([2,1,1,12]);
    is_deeply($v->shape, [2,1,1,12], "view_as: forma nueva");
    is_deeply($v->to_array_flat, $t->to_array_flat, "view_as: mismos datos");
    is_deeply($v->relu->to_array_flat, [ map { $_ > 0 ? $_ : 0 } map { $_ - 5 } 0..23 ], "view_as: op en GPU sobre la vista");
    ok(!eval { $t->view_as([5,5]); 1 }, "view_as: número de elementos distinto muere");
}

# --- formas (como Keras) ---
{
    my $i = Input(shape => [6, 5, 3]);
    is_deeply(Flatten()->($i)->shape, [90], "Flatten: H*W*C");
    is_deeply(Dense(7)->(Flatten()->($i))->shape, [7], "Dense sobre vector");
    is_deeply(Dense(7)->($i)->shape, [6, 5, 7], "Dense sobre imagen: último eje (por píxel)");
    is_deeply(Reshape([3, 10, -1])->($i)->shape, [3, 10, 3], "Reshape con -1");
    is_deeply(Reshape([-1])->($i)->shape, [90], "Reshape a vector");
    ok(!eval { Reshape([7, 7, 2])->($i); 1 }, "Reshape: tamaño incompatible, error claro");
    my $v = Input(shape => [12]);
    ok(!eval { Conv2D(2, 3)->($v); 1 }, "Conv2D sobre un vector: error claro");
    is_deeply(Concatenate()->(Dense(3)->($v), Dense(4)->($v))->shape, [7], "Concatenate de vectores");
}

# --- MLP sobre vectores: datos PDL 2D (N, D) ---
sub mlp { my $i = Input(shape => [6]); Model(inputs => $i, outputs => Dense(3)->(Dense(16, activation => 'relu')->($i))) }
{
    my $teacher = mlp();
    is($teacher->summary, 6*16+16 + 16*3+3, "MLP: número de parámetros");
    my $X = random(float, 64, 6) * 2 - 1;                              # (N, D)
    my $Y = $teacher->predict($X, batch_size => 16);
    is_deeply([ $Y->dims ], [64, 3], "MLP predict: (N, D)");
    my $Yl = $teacher->predict($X->reorder(1,0)->sever, data_format => 'channels_last', batch_size => 16);
    ok(max(abs($Yl->reorder(1,0) - $Y)) < 1e-6, "MLP channels_last: (D, N)");

    my $s = mlp();
    $s->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse', metrics => ['mae']);
    my $H = $s->fit($X, $Y, batch_size => 16, epochs => 60, verbose => 0)->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 10, sprintf("MLP fit: la pérdida baja >= 10x (%.4g -> %.4g)", $H->{loss}[0], $H->{loss}[-1]));
}

# --- CNN -> Flatten -> Dense: imagen a vector, y save/load ---
sub cnn {
    my $i = Input(shape => [6, 6, 1], name => 'img');
    my $x = Flatten()->(Conv2D(4, 3, padding => 'same', activation => 'relu')->($i));
    Model(inputs => $i, outputs => Dense(2)->(Dense(8, activation => 'relu')->($x)), name => 'cnn')
}
{
    my $teacher = cnn();
    is($teacher->summary, (9*1*4+4) + (144*8+8) + (8*2+2), "CNN+Dense: número de parámetros");
    my $X = random(float, 48, 1, 6, 6) * 2 - 1;                        # (N, C, H, W)
    my $Y = $teacher->predict($X, batch_size => 16);
    is_deeply([ $Y->dims ], [48, 2], "CNN+Dense predict: (N, D)");

    my $s = cnn();
    $s->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
    my $H = $s->fit($X, $Y, batch_size => 16, epochs => 60, verbose => 0)->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 5, sprintf("CNN+Dense fit: la pérdida baja >= 5x (%.4g -> %.4g)", $H->{loss}[0], $H->{loss}[-1]));

    $s->save("$dir/cnn");
    my $re = load_model("$dir/cnn");
    ok(max(abs($re->predict($X, batch_size => 16) - $s->predict($X, batch_size => 16))) < 1e-6, "load_model: misma predicción");
}

# --- Reshape vector -> imagen -> conv -> Flatten ---
{
    my $i = Input(shape => [12]);
    my $o = Flatten()->(Conv2D(2, 1)->(Reshape([2, 2, 3])->($i)));
    my $m = Model(inputs => $i, outputs => $o);
    my $X = random(float, 4, 12);
    my $Y = $m->predict($X, batch_size => 4);
    is_deeply([ $Y->dims ], [4, 8], "Reshape -> Conv2D -> Flatten: (N, 8)");
    # conv 1x1 por píxel = la misma combinación lineal de cada trío de canales
    my $P = $m->module->{params};
    my ($wn) = grep { /_W$/ } keys %$P; my ($bn) = grep { /_b$/ } keys %$P;
    my @w  = @{ $P->{$wn}->to_array_flat };                          # [1,1,3,2]
    my @bb = @{ $P->{$bn}->to_array_flat };                          # [2]
    my @x  = $X->slice('(0),:')->list;                               # muestra 0, (h,w,c) aplanado
    my @ref;
    for my $p (0..3) { for my $co (0..1) { my $z = $bb[$co]; $z += $x[3*$p+$_] * $w[$_*2+$co] for 0..2; push @ref, $z } }
    ok(max(abs(pdl(float, \@ref) - $Y->slice('(0),:'))) < 1e-5, "Reshape+conv 1x1: valores = referencia");
}

done_testing();
