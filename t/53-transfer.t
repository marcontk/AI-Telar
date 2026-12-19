#!/usr/bin/env perl
# t/53-transfer.t — transfer learning con un modelo ONNX: cabeza nueva (num_classes), resto congelado, fit
use strict; use warnings;
use Test::More;
use FindBin;
use PDL;
use AI::Telar;
use AI::Telar::Import::ONNX;

my $file = "$FindBin::Bin/data/mnist-8.onnx";
plan skip_all => "falta $file" unless -f $file;
AI::Telar::set_random_seed(53);

# datos: entradas al azar; la clase es el argmax de las 3 primeras salidas del modelo original.
# Es una función lineal de las features del backbone: una cabeza nueva la puede aprender.
my ($N, $B) = (96, 16);
my $x = random(float, $N, 1, 28, 28);
my $orig = AI::Telar::Import::ONNX::load_model($file, batch_size => $B)->predict($x);   # (N, 10)
my $y = $orig->slice(':,0:2')->xchg(0, 1)->maximum_ind->float;                              # (N) en {0,1,2}

my $net = AI::Telar::Import::ONNX::load_model($file, batch_size => $B, num_classes => 3);
my $mod = $net->module;
my @head = $net->head_params;
is(scalar @head, 2, "cabeza nueva: peso y sesgo");
is_deeply([ $mod->trainable_params ], [ sort @head ], "solo la cabeza es entrenable");
ok(scalar($mod->frozen_params) >= 4, "el backbone (2 convoluciones) está congelado");
is_deeply([ $net->predict($x->slice('0:' . ($B-1) . ',:,:,:'))->dims ], [ $B, 3 ], "salida (N, 3)");

my %before = map { $_ => [ @{ $mod->{params}{$_}->to_array_flat } ] } $mod->frozen_params;
my $h = $net->fit($x, $y, epochs => 25, learning_rate => 2e-2, verbose => 0);
ok($h->{loss}[-1] < $h->{loss}[0] * 0.5, sprintf("la pérdida baja (%.3f -> %.3f)", $h->{loss}[0], $h->{loss}[-1]));
cmp_ok($h->{accuracy}[-1], '>=', 0.85, sprintf("accuracy de entrenamiento %.2f", $h->{accuracy}[-1]));
my $same = 1;
for my $p (keys %before) { my $a = $mod->{params}{$p}->to_array_flat; $same &&= !grep { $a->[$_] != $before{$p}[$_] } 0 .. $#$a }
ok($same, "los parámetros congelados no cambiaron");

my $pred = $net->predict($x)->xchg(0, 1)->maximum_ind;
my $acc = ($pred == $y)->float->avg;
cmp_ok($acc, '>=', 0.85, sprintf("predict: accuracy %.2f", $acc));

ok(!eval { AI::Telar::Import::ONNX::load_model($file, num_classes => 0); 1 }, "num_classes inválido: error");
done_testing;
