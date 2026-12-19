#!/usr/bin/env perl
# t/77-onnx-export.t — exportación de modelos de Peras a ONNX (AI::Telar::Export::ONNX).
# Cada modelo se exporta y el archivo se ejecuta con el ejecutor de referencia en PDL puro (run_reference, NCHW,
# semántica de ONNX, independiente de la GPU): debe dar lo mismo que predict de Telar. Cubre pads 'same' con
# stride, dilatación, BatchNormalization con medias móviles, pooling con relleno, Flatten -> (Dropout ->) Dense
# (filas permutadas), Flatten como salida (Transpose), Dense por píxel (Conv 1x1), ramas con Add y Concatenate, y
# las activaciones, InstanceNormalization, UnitNormalization, convoluciones transpuestas (pads 'same' asimétricos, output_padding)
# y una U-Net con UpSampling2D, ZeroPadding2D y Cropping2D (Resize, Pad, Slice). Dos modelos se vuelven a importar con el importador de Telar.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(77); PDL::srandom(77);
my $dir = tempdir(CLEANUP => 1);
sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

# BatchNorm con estadísticas no triviales (si no, BN es casi la identidad y no se prueba nada)
sub bn_random {
    my ($model) = @_;
    my $m = $model->_build(4);
    for my $p (grep { /_(gamma|beta|moving_mean|moving_var)$/ } keys %{ $m->{params} }) {
        my $n = $m->{params}{$p}->shape->[0];
        my $v = $p =~ /moving_var$/ ? random($n) + 0.5 : $p =~ /gamma$/ ? random($n) + 0.5 : random($n) - 0.5;
        $m->set_param($p, [ $v->list ]);
    }
}

sub check {
    my ($tag, $model, $X, %o) = @_;
    bn_random($model);
    my $Y = $model->predict($X, batch_size => 4);
    my $f = "$dir/$tag.onnx";
    $model->save_onnx($f);
    ok(-s $f, "$tag: archivo escrito");
    my $m = AI::Telar::Import::ONNX::read_onnx($f);
    is($m->{opset}{'ai.onnx'}, 17, "$tag: opset 17");
    is($m->{producer_name}, 'AI::Telar', "$tag: producer AI::Telar");
    my %ops; $ops{ $_->{op} }++ for @{ $m->{graph}{nodes} };
    for (@{ $o{ops} // [] }) { ok($ops{$_}, "$tag: usa $_") }
    my $R = AI::Telar::Import::ONNX::run_reference($m, $X);
    $R = $Y->ndims == 2 ? $R->xchg(0, 1) : $R->reorder(3, 2, 1, 0);          # dims ONNX invertidas -> como predict
    is("@{[ $R->dims ]}", "@{[ $Y->dims ]}", "$tag: forma de la salida");
    my $e = relerr($R, $Y);
    ok($e < 1e-4, "$tag: ONNX (referencia en PDL) = predict de Telar") or diag "error relativo $e";
    return $f;
}

# 1. estilo detecta_buque: conv same + BN + pooling + flatten -> dense -> dropout -> dense -> softmax
{
    my $in = Input(shape => [12, 12, 3], name => 'imagen');
    my $x = BatchNormalization(epsilon => 1e-5)->(Conv2D(4, 3, padding => 'same', activation => 'relu')->($in));
    $x = MaxPooling2D(2)->($x);
    $x = Conv2D(6, 3, padding => 'same', strides => 2)->($x);                # 6 -> 3
    $x = AveragePooling2D(2, padding => 'same')->($x);                       # 3 -> 2, con relleno
    $x = Flatten()->($x);
    $x = Dropout(0.5)->(Dense(8, activation => 'relu')->($x));
    my $out = Softmax()->(Dense(3)->($x));
    check('cnn', Model(inputs => $in, outputs => $out, name => 'cnn'), random(float, 6, 3, 12, 12) - 0.5,
          ops => [qw(Conv BatchNormalization MaxPool AveragePool Flatten Gemm Relu Softmax)]);
}

# 2. ramas: Add, Concatenate, tanh, sigmoid, pooling global y una densa
{
    my $in = Input(shape => [8, 8, 2]);
    my $a = Conv2D(3, 3, padding => 'same', activation => 'tanh')->($in);
    my $b = Conv2D(3, 1, activation => 'sigmoid')->($in);
    my $s = Add()->($a, $b);
    my $c = Concatenate()->($s, Conv2D(2, 3, padding => 'same', use_bias => 0)->($in));
    my $out = Dense(2)->(GlobalAveragePooling2D()->($c));
    check('ramas', Model(inputs => $in, outputs => $out), random(float, 5, 2, 8, 8) - 0.5,
          ops => [qw(Add Concat Tanh Sigmoid GlobalAveragePool Gemm)]);
}

# 3. Flatten como salida: el orden de Telar (H, W, C) se conserva con un Transpose; conv dilatada
{
    my $in = Input(shape => [5, 6, 2]);
    my $out = Flatten()->(Conv2D(3, 3, padding => 'same', dilation_rate => 2)->($in));
    check('flatten_salida', Model(inputs => $in, outputs => $out), random(float, 4, 2, 5, 6) - 0.5,
          ops => [qw(Transpose Flatten)]);
}

# 4. Dense sobre una imagen (Conv 1x1), max pooling con stride 1, pooling global máximo, salida imagen y vector
{
    my $in = Input(shape => [5, 5, 3]);
    my $x = MaxPooling2D(2, strides => 1)->(Dense(4, activation => 'relu')->($in));
    check('densa_pixel', Model(inputs => $in, outputs => $x), random(float, 4, 3, 5, 5) - 0.5, ops => [qw(Conv MaxPool)]);
    my $out = Dense(2)->(GlobalMaxPooling2D()->($x));
    check('global_max', Model(inputs => $in, outputs => $out), random(float, 4, 3, 5, 5) - 0.5, ops => [qw(GlobalMaxPool)]);
}

# 5. ida y vuelta con el importador de Telar (conv -> pool -> flatten -> densa; sin BN, que el importador pliega
#    solo justo después de una Conv)
{
    my $in = Input(shape => [10, 10, 1]);
    my $out = Dense(5)->(Flatten()->(MaxPooling2D(2)->(Conv2D(4, 3, activation => 'relu')->($in))));
    my $model = Model(inputs => $in, outputs => $out);
    my $X = random(float, 8, 1, 10, 10);
    my $f = check('ida_vuelta', $model, $X);
    my $net = AI::Telar::Import::ONNX::load_model($f, batch_size => 4);
    my $e = relerr($net->predict($X), $model->predict($X, batch_size => 4));
    ok($e < 1e-4, "ida_vuelta: importar el ONNX exportado da lo mismo") or diag "error relativo $e";
}

# 5b. U-Net: UpSampling2D (Resize nearest), ZeroPadding2D asimétrico (Pad) y Cropping2D asimétrico (Slice), con salto
#     (Concatenate); el ONNX se vuelve a importar
{
    my $in = Input(shape => [8, 6, 2]);
    my $e  = Conv2D(3, 3, padding => 'same', activation => 'relu')->($in);
    my $b  = Conv2D(4, 3, padding => 'same', activation => 'tanh')->(MaxPooling2D(2)->($e));
    my $u  = UpSampling2D()->($b);                                                   # 8x6
    my $z  = Cropping2D([[2, 1], [0, 2]])->(ZeroPadding2D([[1, 2], [2, 0]])->(Concatenate()->([ $e, $u ])));   # 8x6
    my $model = Model(inputs => $in, outputs => Conv2D(2, 3, padding => 'same')->($z));
    my $X = random(float, 4, 2, 8, 6) - 0.5;
    my $f = check('unet', $model, $X, ops => [ qw(Resize Pad Slice Concat) ]);
    my $net = AI::Telar::Import::ONNX::load_model($f, batch_size => 4);
    my $e2 = relerr($net->predict($X), $model->predict($X, batch_size => 4));
    ok($e2 < 1e-4, "unet: importar el ONNX exportado da lo mismo") or diag "error relativo $e2";
}

# 6. Conv2DTranspose (ConvTranspose): 'same' con relleno asimétrico (k=3, s=2), 'valid' sin sesgo, 'same' con
#    k < s (output_padding), 'same' con s=1 y activación
{
    my $in = Input(shape => [5, 4, 3]);
    my $x = Conv2DTranspose(4, 3, strides => 2, padding => 'same', activation => 'relu')->($in);   # 10x8
    $x = Conv2DTranspose(2, 2, strides => 2, use_bias => 0)->($x);                                # 20x16
    $x = Conv2DTranspose(3, 1, strides => 2, padding => 'same')->($x);                            # 40x32
    $x = Conv2DTranspose(2, 3, padding => 'same', activation => 'tanh')->($x);                    # 40x32
    check('deconv', Model(inputs => $in, outputs => $x), random(float, 4, 3, 5, 4) - 0.5,
          ops => [qw(ConvTranspose Relu Tanh)]);
}

# 7. InstanceNormalization: tras una Conv con ReLU (la ruta fusionada de Telar) y suelta tras un Add, con epsilon
#    distinto; gamma y beta aleatorios (bn_random)
{
    my $in = Input(shape => [7, 6, 3]);
    my $a = ReLU()->(InstanceNormalization()->(Conv2D(4, 3, padding => 'same')->($in)));
    my $b = Conv2D(4, 1)->($in);
    my $out = InstanceNormalization(epsilon => 1e-5)->(Add()->($a, $b));
    check('instnorm', Model(inputs => $in, outputs => $out), random(float, 4, 3, 7, 6) - 0.5,
          ops => [qw(InstanceNormalization Relu Add)]);
}

# 8. UnitNormalization: sobre canales de una imagen (2 canales, como la salida del AE de InSAR) y sobre un vector,
#    con un epsilon grande para que se note si falta
{
    my $in = Input(shape => [6, 5, 3]);
    my $img = UnitNormalization()->(Conv2D(2, 3, padding => 'same')->($in));
    check('unitnorm_img', Model(inputs => $in, outputs => $img), random(float, 4, 3, 6, 5) - 0.5,
          ops => [qw(ReduceSumSquare Sqrt Div)]);
    my $vec = UnitNormalization(epsilon => 0.1)->(Dense(4)->(GlobalAveragePooling2D()->($in)));
    check('unitnorm_vec', Model(inputs => $in, outputs => $vec), random(float, 4, 3, 6, 5) - 0.5,
          ops => [qw(ReduceSumSquare Sqrt Div)]);
}

# 9. DepthwiseConv2D y SeparableConv2D (2026-12-11): Conv con group = C; separable con el 1x1 aparte
{
    my $in = Input(shape => [9, 8, 3]);
    my $x = DepthwiseConv2D(kernel_size => 3, padding => 'same', activation => 'relu')->($in);
    $x = DepthwiseConv2D(kernel_size => [2, 3], strides => 2, use_bias => 0)->($x);
    $x = SeparableConv2D(5, 3, padding => 'same', dilation_rate => 2, activation => 'tanh')->($x);
    $x = SeparableConv2D(4, 2, use_bias => 0)->($x);
    check('depthwise', Model(inputs => $in, outputs => $x), random(float, 4, 3, 9, 8) - 0.5, ops => [qw(Conv Relu Tanh)]);
    my $mo = AI::Telar::Import::ONNX::read_onnx("$dir/depthwise.onnx");
    my @g = map { $_->{attrs}{group} } grep { $_->{op} eq 'Conv' && ($_->{attrs}{group} // 1) > 1 } @{ $mo->{graph}{nodes} };
    is("@g", '3 3 3 5', 'depthwise: Conv por grupos con group = canales de entrada (3, 3, 3 y 5)');
}

# 10. lo no soportado muere con un mensaje claro
{
    my $in = Input(shape => [16, 4]);
    # todas las capas de Peras se exportan: una subclase sin exportación hace de capa desconocida
    @AI::Telar::Peras::Layers::CapaRara::ISA = ('AI::Telar::Peras::Layers::Dense');
    my $m = Model(inputs => $in, outputs => AI::Telar::Peras::Layers::CapaRara->new(units => 2, name => 'rara')->(Flatten()->($in)));
    ok(!eval { $m->save_onnx("$dir/rara.onnx"); 1 }, 'capa desconocida: no se exporta');
    like($@, qr/'rara' \(CapaRara\) aún no soportada/, 'capa desconocida: mensaje claro con el nombre de la capa');
}

done_testing;
