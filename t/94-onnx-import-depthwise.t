#!/usr/bin/env perl
# t/94-onnx-import-depthwise.t — importación de convoluciones depthwise (Conv con group = canales) y de Clip [0, 6]
# (ReLU6), lo que usa MobileNetV2 (2026-12-12). Ida y vuelta: un modelo de Peras con DepthwiseConv2D, SeparableConv2D,
# ReLU6, BatchNorm y un atajo residual se exporta a ONNX, se importa con load_model y debe predecir lo mismo; además,
# relu6 contra su definición y su gradiente, y el ejecutor de referencia con Clip.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(94); PDL::srandom(94); set_random_seed(94);
my $dir = tempdir(CLEANUP => 1);
sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

# 1. Activation('relu6'): min(max(x, 0), 6) y gradiente 1 solo en (0, 6)
{
    my $in = Input(shape => [ 8 ]);
    my $m = Model(inputs => $in, outputs => Activation('relu6')->(Dense(8, name => 'd')->($in)));
    my $X = random(float, 5, 8) * 20 - 10;
    my $Y = $m->predict($X, batch_size => 5);
    my $W = pdl($m->module->{params}{d_W}->to_array_flat)->reshape(8, 8);
    my $b = pdl($m->module->{params}{d_b}->to_array_flat);
    my $z = ($X->double->transpose x $W->double)->transpose + $b->dummy(0, 5);
    ok(max(abs($Y - $z->clip(0, 6))) < 1e-5, 'relu6: min(max(x, 0), 6)');
    ok(max($Y) <= 6 && min($Y) >= 0 && ($z > 6)->sum > 0 && ($z < 0)->sum > 0, 'relu6: hay valores recortados en los dos lados');
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'mse');
    $m->_build(5);
    my $T = $z->clip(0, 6)->float + 0.5;                                        # d = 2(y - T)/n: el gradiente pasa solo en (0, 6)
    my $b0 = pdl(float, $m->module->{params}{d_b}->to_array_flat);
    $m->fit($X, $T, batch_size => 5, epochs => 1, shuffle => 0, verbose => 0);
    my $gb = $b0 - pdl(float, $m->module->{params}{d_b}->to_array_flat);         # Σ_n dL/dz
    my $act = (($z > 0) & ($z < 6))->float;
    my $ref = (2 * ($z->clip(0, 6) - $T) / (5 * 8) * $act)->sumover;                 # suma sobre N (eje 0)
    ok(max(abs($gb - $ref)) < 1e-5, 'relu6: gradiente = d en (0, 6) y 0 fuera');
}

# 2. ida y vuelta: Peras -> ONNX -> load_model
{
    my $in = Input(shape => [ 12, 10, 6 ]);
    my $x = Conv2D(8, 3, padding => 'same', use_bias => 0, name => 'c0')->($in);
    $x = Activation('relu6')->(BatchNormalization(name => 'bn0')->($x));
    my $r = $x;
    $x = DepthwiseConv2D(3, padding => 'same', use_bias => 0, name => 'dw1')->($x);         # como MobileNetV2: dw, BN, ReLU6
    $x = Activation('relu6')->(BatchNormalization(name => 'bn1')->($x));
    $x = Conv2D(8, 1, use_bias => 0, name => 'pw1')->($x);
    $x = BatchNormalization(name => 'bn2')->($x);
    $x = Add()->([ $x, $r ]);                                                    # atajo residual
    $x = DepthwiseConv2D(3, strides => 2, padding => 'same', activation => 'relu6', name => 'dw2')->($x);
    $x = SeparableConv2D(5, 3, padding => 'same', activation => 'relu', name => 'sep')->($x);
    my $out = Dense(4, activation => 'softmax')->(GlobalAveragePooling2D()->($x));
    my $m = Model(inputs => $in, outputs => $out);
    my $mm = $m->_build(4);                                                      # BatchNorm con estadísticas no triviales
    for my $p (grep { /_(gamma|beta|moving_mean|moving_var)$/ } keys %{ $mm->{params} }) {
        my $k = $mm->{params}{$p}->shape->[0];
        my $v = $p =~ /moving_var$|gamma$/ ? random($k) + 0.5 : random($k) - 0.5;
        $mm->set_param($p, [ $v->list ]);
    }
    my $X = random(float, 4, 6, 12, 10) - 0.5;
    my $Y = $m->predict($X, batch_size => 4);
    $m->save_onnx("$dir/mn.onnx");
    my $o = AI::Telar::Import::ONNX::read_onnx("$dir/mn.onnx");
    my @g = grep { $_->{op} eq 'Conv' && ($_->{attrs}{group} // 1) > 1 } @{ $o->{graph}{nodes} };
    is(scalar @g, 3, 'el ONNX tiene 3 Conv por grupos (dos depthwise y la de la separable)');
    ok((grep { $_->{op} eq 'Clip' } @{ $o->{graph}{nodes} }) == 3, 'y 3 Clip (ReLU6)');
    my $R = AI::Telar::Import::ONNX::run_reference($o, $X);
    ok(relerr($R->xchg(0, 1), $Y) < 1e-4, sprintf('ejecutor de referencia (Clip, Conv por grupos) = predict (%.1e)', relerr($R->xchg(0, 1), $Y)));
    my $net = AI::Telar::Import::ONNX::load_model("$dir/mn.onnx", batch_size => 4);
    my $Yi = $net->predict($X);
    is("@{[ $Yi->dims ]}", "@{[ $Y->dims ]}", 'importado: forma de la salida');
    ok(relerr($Yi, $Y) < 1e-4, sprintf('importado en Telar (depthwise como kernel diagonal, BN plegada) = predict (%.1e)', relerr($Yi, $Y)));
}

# 3. lo que todavía no se importa: grupos intermedios y Clip con otros límites
{
    my $in = Input(shape => [ 6, 6, 4 ]);
    my $m = Model(inputs => $in, outputs => GlobalAveragePooling2D()->(DepthwiseConv2D(3, name => 'dw')->($in)));
    $m->predict(random(float, 2, 4, 6, 6), batch_size => 2);
    $m->save_onnx("$dir/g.onnx");
    my $o = AI::Telar::Import::ONNX::read_onnx("$dir/g.onnx");
    my ($c) = grep { $_->{op} eq 'Conv' } @{ $o->{graph}{nodes} };
    $c->{attrs}{group} = 2;                                                      # group = 2 con 4 canales:
    my $w = $o->{graph}{initializers}{ $c->{inputs}[1] };                        # pesos [4, 2, 3, 3] (un ONNX válido)
    $w->{dims} = [ 4, 2, 3, 3 ]; $w->{raw} = pack('f<*', map { rand() - 0.5 } 1 .. 72);
    ok(!eval { AI::Telar::Import::ONNX::load_model($o, batch_size => 2); 1 }, 'Conv con 1 < group < canales: no se importa');
    like($@, qr/solo depthwise/, '  mensaje claro');
}

done_testing;
