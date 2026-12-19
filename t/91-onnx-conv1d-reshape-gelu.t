#!/usr/bin/env perl
# t/91-onnx-conv1d-reshape-gelu.t — exportación a ONNX (2026-12-11) de Conv1D ('valid', 'same', 'causal', con
# dilatación y stride), MaxPooling1D y AveragePooling1D (Transpose a (N, C, L), operación 1D, Transpose de vuelta),
# Reshape entre imagen, secuencia y vector, Flatten de una secuencia (en el orden de memoria de Telar, (H, W, C)) y la activación GELU
# exacta (Div, Erf, Add, Mul, Mul: opset 17 no tiene Gelu; fuse_patterns la vuelve a unir).
# Cada archivo se ejecuta con el ejecutor de referencia en PDL puro y debe dar lo mismo que predict de Telar.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(91); PDL::srandom(91); set_random_seed(91);
my $dir = tempdir(CLEANUP => 1);
sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

sub check {
    my ($tag, $model, $X, %o) = @_;
    my $Y = $model->predict($X, batch_size => 4);
    my $f = "$dir/$tag.onnx";
    $model->save_onnx($f);
    my $m = AI::Telar::Import::ONNX::read_onnx($f);
    is($m->{opset}{'ai.onnx'}, 17, "$tag: opset 17");
    my %ops; $ops{ $_->{op} }++ for @{ $m->{graph}{nodes} };
    for (@{ $o{ops} // [] }) { ok($ops{$_}, "$tag: usa $_") }
    my $R = AI::Telar::Import::ONNX::run_reference($m, $X);
    $R = $R->reorder(reverse 0 .. $R->ndims - 1);                              # dims ONNX invertidas -> como predict
    is("@{[ $R->dims ]}", "@{[ $Y->dims ]}", "$tag: forma de la salida");
    my $e = relerr($R, $Y);
    ok($e < 1e-4, sprintf('%s: ONNX (referencia en PDL) = predict de Telar (error relativo %.1e)', $tag, $e));
    return $m;
}

# 1. Conv1D en sus tres rellenos, con dilatación y stride, pooling 1D y GELU
{
    my $in = Input(shape => [ 17, 3 ]);
    my $x = Conv1D(filters => 6, kernel_size => 3, padding => 'causal', dilation_rate => 2, activation => 'gelu')->($in);
    $x = Conv1D(filters => 5, kernel_size => 4, padding => 'same', activation => 'relu')->($x);
    $x = MaxPooling1D(pool_size => 2)->($x);
    $x = Conv1D(filters => 4, kernel_size => 3, strides => 2, padding => 'valid')->($x);
    $x = AveragePooling1D(pool_size => 3, strides => 2, padding => 'same')->($x);
    my $out = Dense(2, activation => 'softmax')->(GlobalAveragePooling1D()->($x));
    my $m = check('conv1d', Model(inputs => $in, outputs => $out), random(float, 4, 17, 3) - 0.5,
                  ops => [qw(Conv MaxPool AveragePool Transpose Erf)]);
    my ($f, $cnt) = AI::Telar::Import::ONNX::fuse_patterns($m);
    is($cnt->{Gelu}, 1, 'conv1d: fuse_patterns reconoce la GELU exportada');
}

# 2. Reshape: imagen -> secuencia -> vector -> imagen
{
    my $in = Input(shape => [ 4, 6, 2 ]);                                      # (H, W, C)
    my $x = Conv2D(filters => 3, kernel_size => 3, padding => 'same')->($in);
    $x = Reshape(target_shape => [ 8, 9 ])->($x);                              # (L, C), orden de memoria (H, W, C)
    $x = Conv1D(filters => 4, kernel_size => 2)->($x);                         # (7, 4)
    $x = Reshape(target_shape => [ -1 ])->($x);                                # (28)
    $x = Dense(24, activation => 'gelu')->($x);
    $x = Reshape(target_shape => [ 2, 3, 4 ])->($x);                           # (H, W, C)
    $x = Conv2D(filters => 2, kernel_size => 2)->($x);
    check('reshape', Model(inputs => $in, outputs => Flatten()->($x)), random(float, 4, 2, 4, 6) - 0.5,
          ops => [qw(Reshape Transpose Conv Gemm)]);
}

# 3. Flatten de una secuencia (orden (L, C), sin Transpose)
{
    my $in = Input(shape => [ 6, 4 ]);
    my $x = Conv1D(filters => 3, kernel_size => 2, padding => 'same')->($in);
    check('flatten_seq', Model(inputs => $in, outputs => Dense(2)->(Flatten()->($x))), random(float, 4, 6, 4) - 0.5,
          ops => [qw(Flatten Gemm)]);
}

# 4. Activation('gelu') sola sobre un vector
{
    my $in = Input(shape => [ 5 ]);
    my $out = Dense(3)->(Activation('gelu')->(Dense(7)->($in)));
    check('gelu', Model(inputs => $in, outputs => $out), random(float, 4, 5) * 4 - 2, ops => [qw(Erf Div Mul)]);
}

done_testing;
