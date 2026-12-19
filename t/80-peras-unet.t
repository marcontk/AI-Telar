#!/usr/bin/env perl
# t/80-peras-unet.t — UpSampling2D, ZeroPadding2D y Cropping2D en Peras (2026-12-07): formas y formatos de los
# argumentos (como Keras), composiciones que deben dar la identidad exacta, una U-Net pequeña que entrena, guardar y
# cargar, y errores claros. El gradiente de las capas se verifica en t/31 (grad-check del grafo).
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(80); PDL::srandom(80); set_random_seed(80);
my $dir = tempdir(CLEANUP => 1);
sub out_shape { my ($in, @layers) = @_; my $x = Input(shape => $in); $x = $_->($x) for @layers; $x->shape }

# 1. formas, con los tres formatos de cantidad
is_deeply(out_shape([5, 6, 3], UpSampling2D()),                       [10, 12, 3], 'UpSampling2D: x2');
is_deeply(out_shape([5, 6, 3], UpSampling2D(size => [2, 2])),         [10, 12, 3], 'UpSampling2D(size => [2, 2])');
is_deeply(out_shape([5, 6, 3], ZeroPadding2D()),                      [7, 8, 3],   'ZeroPadding2D(): 1 por lado (Keras)');
is_deeply(out_shape([5, 6, 3], ZeroPadding2D(2)),                     [9, 10, 3],  'ZeroPadding2D(2)');
is_deeply(out_shape([5, 6, 3], ZeroPadding2D([1, 3])),                [7, 12, 3],  'ZeroPadding2D([nh, nw])');
is_deeply(out_shape([5, 6, 3], ZeroPadding2D([[0, 1], [2, 0]])),      [6, 8, 3],   'ZeroPadding2D([[arriba, abajo], [izq, der]])');
is_deeply(out_shape([5, 6, 3], Cropping2D(1)),                        [3, 4, 3],   'Cropping2D(1)');
is_deeply(out_shape([5, 6, 3], Cropping2D(cropping => [[1, 2], [0, 3]])), [2, 3, 3], 'Cropping2D(cropping => [[...], [...]])');

# 2. identidades exactas: relleno y recorte iguales; agrandar y promediar 2x2
my $X = (random(float, 3, 2, 5, 7) - 0.5)->float;              # PDL (N, C, H, W), channels_first; float: - 0.5 lo sube a double
for my $c ([ 'ZeroPadding2D + Cropping2D', ZeroPadding2D([[1, 2], [0, 3]]), Cropping2D([[1, 2], [0, 3]]) ],
           [ 'UpSampling2D + AveragePooling2D(2)', UpSampling2D(), AveragePooling2D(2) ]) {
    my ($tag, @L) = @$c;
    my $in = Input(shape => [5, 7, 2]); my $t = $in; $t = $_->($t) for @L;
    my $m = Model(inputs => $in, outputs => $t);
    my $Y = $m->predict($X, batch_size => 3);
    is_deeply([ $Y->dims ], [ $X->dims ], "$tag: misma forma");
    ok(max(abs($Y - $X)) == 0, "$tag: identidad exacta");
}

# 3. una U-Net pequeña: codificador, cuello y decodificador con salto (Concatenate) y recorte de bordes
my $inp = Input(shape => [16, 16, 1], name => 'img');
my $e1  = Conv2D(4, 3, padding => 'same', activation => 'relu', name => 'e1')->($inp);
my $b   = Conv2D(8, 3, padding => 'same', activation => 'relu', name => 'b')->(MaxPooling2D(2)->($e1));
my $u   = UpSampling2D(name => 'up')->($b);
my $d1  = Conv2D(4, 3, padding => 'same', activation => 'relu', name => 'd1')->(Concatenate()->([ $e1, $u ]));
my $out = Conv2D(1, 1, activation => 'sigmoid', name => 'out')->(Cropping2D(1)->(ZeroPadding2D(1)->($d1)));
my $net = Model(inputs => $inp, outputs => $out, name => 'unet');
is_deeply($out->shape, [16, 16, 1], 'U-Net: salida del tamaño de la entrada');
my $Xi = random(float, 16, 1, 16, 16);
my $Yi = ($Xi > 0.5)->float;                                     # segmentación trivial: umbral por píxel
$net->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'binary_crossentropy');
my $h = $net->fit($Xi, $Yi, batch_size => 8, epochs => 25, verbose => 0)->history;
ok($h->{loss}[-1] < 0.5 * $h->{loss}[0], sprintf('U-Net: la pérdida baja a menos de la mitad (%.3f -> %.3f)', $h->{loss}[0], $h->{loss}[-1]));

# 4. guardar y cargar
$net->save("$dir/unet");
my $n2 = load_model("$dir/unet");
ok(max(abs($n2->predict($Xi, batch_size => 8) - $net->predict($Xi, batch_size => 8))) < 1e-6, 'save / load_model: misma predicción');

# 5. errores
ok(!eval { UpSampling2D(3); 1 }, 'UpSampling2D(3): error');                       like($@, qr/solo size => 2/, '  mensaje');
ok(!eval { UpSampling2D(interpolation => 'bilinear'); 1 }, 'bilinear: error');    like($@, qr/nearest/, '  mensaje');
ok(!eval { ZeroPadding2D(-1); 1 }, 'ZeroPadding2D(-1): error');                   like($@, qr/entero >= 0/, '  mensaje');
ok(!eval { ZeroPadding2D([1, 2, 3]); 1 }, 'ZeroPadding2D con 3 valores: error');  like($@, qr/\[\[arriba, abajo\]/, '  mensaje');
ok(!eval { out_shape([4, 4, 1], Cropping2D(2)); 1 }, 'recorte que vacía la imagen: error'); like($@, qr/vacía/, '  mensaje');
ok(!eval { out_shape([8], UpSampling2D()); 1 }, 'UpSampling2D sobre un vector: error');       like($@, qr/imagen/, '  mensaje');

done_testing;
