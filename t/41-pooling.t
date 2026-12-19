#!/usr/bin/env perl
# t/41-pooling.t — Pooling max / average en GPU (N >= 1) contra la referencia en host, y capas de Peras
# (el grad-check del nodo Pooling en el grafo está en t/31-grad-graph.t)
use strict; use warnings;
use Test::More;
use List::Util ();
use PDL;
use AI::Telar;
use AI::Telar::Backward;
use AI::Telar::Peras qw(:all);

CORE::srand(41); PDL::srandom(41);
my $ctx = AI::Telar->context;
my $B   = 'AI::Telar::Backward';
sub T { AI::Telar::Tensor->from_array([ @{$_[0]} ], $ctx, [ @{$_[1]} ]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub maxdif { my ($a, $b) = @_; List::Util::max(map { abs($a->[$_] - $b->[$_]) } 0..$#$b) }

AI::Telar::Backend::XS::fallback_reset() if AI::Telar::Backend::XS->can('fallback_reset');

# --- GPU = host: forward y backward ---
my @cfg = (
  # [ xs, mode, kernel, stride, padding, incl ]
  [ [2,6,6,3],   'max', [2,2], [2,2], 'VALID', 0 ],
  [ [1,7,7,2],   'max', [3,3], [2,2], 'SAME',  0 ],
  [ [2,5,6,4],   'avg', [2,2], [2,2], 'VALID', 0 ],
  [ [1,7,5,3],   'avg', [3,3], [2,2], 'SAME',  0 ],
  [ [1,7,5,3],   'avg', [3,3], [2,2], 'SAME',  1 ],
  [ [2,6,6,2],   'max', [3,3], [1,1], 'SAME',  0 ],   # ventanas solapadas
  [ [1,9,9,2],   'avg', [3,2], [2,3], [1,0,1,1], 0 ], # pads explícitos, ventana y paso no cuadrados
  [ [3,4,4,5],   'avg', [4,4], [4,4], 'VALID', 0 ],   # global
  [ [2,28,28,8], 'max', [2,2], [2,2], 'VALID', 0 ],   # MNIST: 28 -> 14
);
for my $c (@cfg) {
    my ($xs, $mode, $k, $s, $pad, $incl) = @$c;
    my $tag = sprintf("%s %dx%d s%dx%d %s%s [%s]", $mode, @$k, @$s, (ref $pad ? "[@$pad]" : $pad), ($incl ? ' incl' : ''), join(',', @$xs));
    my $n = 1; $n *= $_ for @$xs;
    my $x = rnd($n);
    my %o = (mode => $mode, kernel => $k, stride => $s, padding => $pad, count_include_pad => $incl);
    my $Y = T($x, $xs)->pool2d(%o);
    my ($yh, $ysh) = $B->can('pool2d')->($x, $xs, $mode, $k, $s, $pad, $incl);
    is_deeply($Y->shape, $ysh, "$tag: forma");
    ok(maxdif($Y->to_array_flat, $yh) < 1e-6, "$tag: forward GPU = host");
    my $dy = rnd(scalar @$yh);
    my $dX = T($x, $xs)->pool2d_backward(T($dy, $ysh), %o);
    my $dh = $B->can('pool2d_bwd')->($x, $xs, $dy, $mode, $k, $s, $pad, $incl);
    ok(maxdif($dX->to_array_flat, $dh) < 1e-5, "$tag: backward GPU = host");
}
{
    my $fb = AI::Telar::Backend::XS::fallback_stats();
    is(($fb->{pool2d} // 0) + ($fb->{pool2d_bwd} // 0), 0, "pooling sin caída a CPU (todo en GPU)");
}
is_deeply([ ($B->can('pool_geom')->('VALID', 28, 28, 2, 2, 2, 2))[0,1] ], [14, 14], "pool_geom: 28 -> 14 (VALID 2x2 s2)");

# --- Peras: formas y nombres (como Keras) ---
{
    my $i = Input(shape => [28, 28, 3]);
    is_deeply(MaxPooling2D()->($i)->shape, [14, 14, 3], "MaxPooling2D por defecto: 2x2 s2 valid");
    is_deeply(MaxPooling2D(3, strides => 2)->($i)->shape, [13, 13, 3], "MaxPooling2D 3 s2 valid");
    is_deeply(AveragePooling2D(3, strides => 2, padding => 'same')->($i)->shape, [14, 14, 3], "AveragePooling2D same");
    is_deeply(GlobalAveragePooling2D()->($i)->shape, [3], "GlobalAveragePooling2D -> (C)");
    is_deeply(GlobalMaxPooling2D()->($i)->shape, [3], "GlobalMaxPooling2D -> (C)");
    like(MaxPooling2D()->name, qr/^max_pooling2d(_\d+)?$/, "nombre al estilo Keras");
    ok(!eval { MaxPooling2D(3)->(Input(shape => [2, 2, 1])); 1 }, "ventana más grande que la entrada: error claro");
}

# --- CNN chica con pooling: aprende de un maestro ---
sub cnn {
    my $i = Input(shape => [12, 12, 1]);
    my $x = MaxPooling2D()->(Conv2D(6, 3, padding => 'same', activation => 'relu')->($i));
    $x = AveragePooling2D()->(Conv2D(8, 3, padding => 'same', activation => 'relu')->($x));
    my $o = Dense(3)->(GlobalAveragePooling2D()->(Conv2D(8, 1, activation => 'relu')->($x)));
    Model(inputs => $i, outputs => $o);
}
{
    my $teacher = cnn();
    my $X = random(float, 64, 1, 12, 12) * 2 - 1;
    my $Y = $teacher->predict($X, batch_size => 16);
    is_deeply([ $Y->dims ], [64, 3], "CNN con pooling: predict (N, 3)");
    my $s = cnn();
    $s->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
    my $H = $s->fit($X, $Y, batch_size => 16, epochs => 80, verbose => 0)->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 5, sprintf("CNN con pooling: la pérdida baja >= 5x (%.4g -> %.4g)", $H->{loss}[0], $H->{loss}[-1]));
}

done_testing();
