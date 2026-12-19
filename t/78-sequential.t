#!/usr/bin/env perl
# t/78-sequential.t — Sequential (Peras): modelo en línea recta armado con una lista de capas o con add. Debe ser
# idéntico al mismo modelo con la API funcional (parámetros y predicción con los mismos pesos), entrenar,
# guardarse y cargarse, exportarse a ONNX, y dar errores claros cuando se usa mal.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(78); PDL::srandom(78); set_random_seed(78);
my $dir = tempdir(CLEANUP => 1);
my $X = random(float, 8, 1, 12, 12) - 0.5;
my $Y = (sequence(8) % 3)->float;
my $capas = sub { (Conv2D(4, 3, padding => 'same', activation => 'relu', name => 'c1'), MaxPooling2D(2, name => 'p1'),
                   Flatten(name => 'f'), Dense(6, activation => 'relu', name => 'd1'), Dense(3, name => 'd2')) };

# 1. lista de capas = API funcional
my $seq = Sequential(Input(shape => [12, 12, 1], name => 'x'), $capas->(), name => 'seq');
isa_ok($seq, 'AI::Telar::Peras::Model', 'Sequential');
my $fun = do { my $in = Input(shape => [12, 12, 1], name => 'x'); my $t = $in; $t = $_->($t) for $capas->(); Model(inputs => $in, outputs => $t) };
is($seq->summary, $fun->summary, 'mismo número de parámetros que la API funcional');
is_deeply($seq->{outputs}[0]->shape, [3], 'forma de la salida');
$seq->_build(4); $fun->_build(4);
$seq->module->set_param($_, $fun->module->{params}{$_}->to_array_flat) for keys %{ $fun->module->{params} };
ok(max(abs($seq->predict($X, batch_size => 4) - $fun->predict($X, batch_size => 4))) < 1e-6, 'misma predicción con los mismos pesos');

# 2. con add e input_shape; entrena
my $m = Sequential(input_shape => [12, 12, 1]);
$m->add($_) for $capas->();
is_deeply($m->{outputs}[0]->shape, [3], 'add: forma de la salida');
$m->compile(optimizer => Adam(learning_rate => 1e-2), loss => SparseCategoricalCrossentropy(from_logits => 1), metrics => ['accuracy']);
my $h = $m->fit($X, $Y, batch_size => 4, epochs => 20, verbose => 0)->history;
is(scalar @{ $h->{loss} }, 20, 'fit: 20 épocas');
ok($h->{loss}[-1] < $h->{loss}[0], sprintf('fit: la pérdida baja (%.3f -> %.3f)', $h->{loss}[0], $h->{loss}[-1]));

# 3. save / load_model y save_onnx
$m->save("$dir/seq");
my $m2 = load_model("$dir/seq");
ok(max(abs($m2->predict($X, batch_size => 4) - $m->predict($X, batch_size => 4))) < 1e-6, 'save / load_model: misma predicción');
$m->save_onnx("$dir/seq.onnx");
ok(-s "$dir/seq.onnx", 'save_onnx');

# 4. errores
ok(!eval { $m->add(Dense(2)); 1 }, 'add después de entrenar: error');      like($@, qr/después de construir/, '  mensaje');
ok(!eval { Sequential(Dense(2)); 1 }, 'sin Input: error');                    like($@, qr/falta la entrada/, '  mensaje');
ok(!eval { Sequential(Input(shape => [4]), Add()); 1 }, 'Add en Sequential: error'); like($@, qr/API funcional/, '  mensaje');
ok(!eval { Sequential(Input(shape => [4]))->predict(random(float, 2, 4)); 1 }, 'sin capas: error'); like($@, qr/no tiene capas/, '  mensaje');

done_testing;
