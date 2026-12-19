#!/usr/bin/env perl
# t/39-keras.t — API de alto nivel al estilo Keras (AI::Telar::Peras)
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(39); PDL::srandom(39);
my $dir = tempdir(CLEANUP => 1);

# --- formas de salida (como Keras) ---
{
    my $i = Input(shape => [13, 11, 3]);
    is_deeply(Conv2D(4, 3, padding => 'same')->($i)->shape,                 [13, 11, 4], "Conv2D same s1");
    is_deeply(Conv2D(4, 3, padding => 'same', strides => 2)->($i)->shape,   [7, 6, 4],   "Conv2D same s2 (ceil)");
    is_deeply(Conv2D(4, 3)->($i)->shape,                                     [11, 9, 4],  "Conv2D valid");
    is_deeply(Conv2D(4, 3, dilation_rate => 2)->($i)->shape,                 [9, 7, 4],   "Conv2D valid dilatada");
    is_deeply(Conv2D(4, 3, padding => [1,1,1,1], strides => 2)->($i)->shape, [7, 6, 4],   "Conv2D pads explícitos s2");
    is_deeply(Conv2DTranspose(2, 4, strides => 2, padding => 'same')->($i)->shape, [26, 22, 2], "Conv2DTranspose same s2");
    is_deeply(Concatenate()->($i, $i)->shape, [13, 11, 6], "Concatenate");
    ok(!eval { Add()->($i, Conv2D(4, 1)->($i)); 1 }, "Add con formas distintas: error claro");
}

# --- modelo chico: conv -> IN -> relu -> (skip + conv) -> conv -> unit norm ---
sub build {
    my $inp = Input(shape => [8, 8, 2], name => 'data');
    my $x   = ReLU()->(InstanceNormalization()->(Conv2D(8, 3, padding => 'same')->($inp)));
    my $s   = Conv2D(8, 1)->($x);
    $x = Add()->($x, Conv2D(8, 3, padding => 'same', activation => 'relu')->($s));
    my $out = UnitNormalization()->(Conv2D(2, 3, padding => 'same')->($x));
    return Model(inputs => $inp, outputs => $out, name => 'mini');
}
my $teacher = build();
my $np = $teacher->summary;
is($np, (3*3*2*8+8) + 2*8 + (1*1*8*8+8) + (3*3*8*8+8) + (3*3*8*2+2), "summary: número de parámetros");

my $X  = random(float, 20, 2, 8, 8) * 2 - 1;                         # (N, C, H, W)
my $Mk = ones(float, 20, 1, 8, 8);
my $Y  = $teacher->predict($X, batch_size => 4);
is_deeply([ $Y->dims ], [20, 2, 8, 8], "predict: (N, C, H, W)");
ok(max(abs(sqrt($Y->slice(":,(0),:,:")**2 + $Y->slice(":,(1),:,:")**2) - 1)) < 1e-3, "predict: salida (cos,sin) ~ unitaria");

# channels_last: el arreglo NHWC de Keras (dims PDL (C,W,H,N)) da lo mismo
{
    my $Yl = $teacher->predict($X->reorder(1,3,2,0)->sever, data_format => 'channels_last');
    ok(max(abs($Yl->reorder(3,0,2,1) - $Y)) < 1e-6, "data_format channels_last = channels_first");
}

# --- fit: alumno aprende a imitar al maestro ---
my $student = build();
$student->compile(optimizer => Adam(learning_rate => 1e-2), loss => MaskedMSE(grad_beta => 0.1), metrics => ['mse', 'mae']);
my $h = $student->fit($X, $Y, sample_weight => $Mk, batch_size => 4, epochs => 40, shuffle => 0,
                      validation_split => 0.2, verbose => 0,
                      callbacks => [ EarlyStopping(monitor => 'val_loss', patience => 10, restore_best_weights => 1),
                                     ModelCheckpoint("$dir/best.params", monitor => 'val_loss') ]);
my $H = $h->history;
ok(@{ $H->{loss} } >= 2, "fit: historial");
# >= 3x: aprende (sin aprender queda cerca de 1x); el factor exacto depende de los pesos iniciales (4.7x con AI::Telar::RNG)
ok($H->{loss}[-1] < $H->{loss}[0] / 3, sprintf("fit: la pérdida baja >= 3x (%.4g -> %.4g)", $H->{loss}[0], $H->{loss}[-1]));
ok(exists $H->{val_loss} && exists $H->{mse} && exists $H->{val_mse}, "fit: loss, mse, val_loss, val_mse");
ok(-s "$dir/best.params", "ModelCheckpoint: escribió los pesos");
{
    my $e = $student->evaluate($X, $Y, sample_weight => $Mk, batch_size => 4);
    ok(defined $e->{loss} && defined $e->{mse} && defined $e->{mae}, "evaluate: loss, mse, mae");
}

# --- save / load_model ---
$student->save("$dir/alumno");
ok(-s "$dir/alumno.json" && -s "$dir/alumno.params", "save: arquitectura (.json) y pesos (.params)");
my $re = load_model("$dir/alumno");
ok(max(abs($re->predict($X) - $student->predict($X))) < 1e-6, "load_model: misma predicción");
is($re->summary, $np, "load_model: misma arquitectura (parámetros)");

# --- capa compartida: misma Conv2D dos veces = un solo juego de pesos ---
{
    my $inp = Input(shape => [6, 6, 4]);
    my $c   = Conv2D(4, 3, padding => 'same');
    my $out = $c->($c->($inp));
    my $m   = Model(inputs => $inp, outputs => $out);
    $m->compile(loss => 'mse');
    $m->predict(random(float, 2, 4, 6, 6), batch_size => 2);
    is(scalar(grep { /^conv2d/ } keys %{ $m->module->{params} }), 2, "capa compartida: un peso y un bias (no cuatro)");
}

done_testing();
