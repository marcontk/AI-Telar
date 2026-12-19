#!/usr/bin/env perl
# t/51-onnx.t — AI::Telar::Import::ONNX: lector, referencia PDL y conversión a Telar (mnist-8)
use strict; use warnings;
use Test::More;
use FindBin;
use PDL;
use AI::Telar;                     # backend y compatibilidad de PDL (PDL::srandom en PDL anteriores)
use AI::Telar::Import::ONNX;

my $file = "$FindBin::Bin/data/mnist-8.onnx";
plan skip_all => "falta $file" unless -f $file;

# --- lector ---
my $m = AI::Telar::Import::ONNX::read_onnx($file);
my $s = AI::Telar::Import::ONNX::summary($m);
is($s->{nodes}, 12, "12 nodos");
is($s->{params}, 5998, "5998 parámetros");
is($m->{opset}{'ai.onnx'}, 8, "opset 8");
is_deeply($m->{graph}{data_inputs}[0]{shape}, [1, 1, 28, 28], "entrada [1,1,28,28]");
is_deeply($s->{ops}, { Conv => 2, Add => 3, Relu => 2, MaxPool => 2, Reshape => 2, MatMul => 1 }, "operaciones");
my ($conv) = grep { $_->{op} eq 'Conv' } @{ $m->{graph}{nodes} };
is($conv->{attrs}{auto_pad}, 'SAME_UPPER', "atributo string (auto_pad)");
is_deeply($conv->{attrs}{kernel_shape}, [5, 5], "atributo lista de enteros (kernel_shape)");
my ($shp) = grep { $m->{graph}{initializers}{$_}{data_type} == 7 } keys %{ $m->{graph}{initializers} };
ok(defined $shp, "hay un tensor int64 (forma de un Reshape)");
ok(scalar(grep { $_ == -1 || $_ > 0 } AI::Telar::Import::ONNX::tensor_values($m->{graph}{initializers}{$shp})), "tensor_values int64");

# --- Telar (GPU) contra la referencia PDL (CPU), con lote 3 (el modelo fija el lote en 1) ---
PDL::srandom(51);
my $x   = random(float, 3, 1, 28, 28);                                  # (N, C, H, W)
my $ref = AI::Telar::Import::ONNX::run_reference($m, $x)->xchg(0, 1);   # (N, 10)
my $net = AI::Telar::Import::ONNX::load_model($file, batch_size => 3);
my $y   = $net->predict($x);
is_deeply([ $y->dims ], [3, 10], "salida (N, 10)");
my $rel = abs($y - $ref)->max / abs($ref)->max;
cmp_ok($rel, '<', 1e-4, "Telar = referencia (rel " . sprintf('%.1e', $rel) . ")");
is_deeply([ $y->maximum_ind->list ], [ $ref->maximum_ind->list ], "misma clase en las 3 muestras");

# --- modelo truncado en la primera convolución: salida 4D ---
{
    my %g = %{ $m->{graph} };
    my ($k) = grep { $g{nodes}[$_]{op} eq 'Conv' } 0 .. $#{ $g{nodes} };
    $g{nodes} = [ @{ $g{nodes} }[0 .. $k] ];
    $g{outputs} = [ { name => $g{nodes}[-1]{outputs}[0], shape => [] } ];
    my $mt = { %$m, graph => \%g };
    my $r4 = AI::Telar::Import::ONNX::run_reference($mt, $x)->reorder(3, 2, 1, 0);
    my $y4 = AI::Telar::Import::ONNX::to_module($mt, batch_size => 3)->predict($x);
    is_deeply([ $y4->dims ], [3, 8, 28, 28], "Conv sola: salida (N, C, H, W)");
    cmp_ok(abs($y4 - $r4)->max / abs($r4)->max, '<', 1e-4, "Conv sola = referencia");
}

# --- operación no soportada: error claro ---
{
    my %g = %{ $m->{graph} };
    $g{nodes} = [ map { { %$_ } } @{ $g{nodes} } ];
    $_->{op} = 'Inventada' for grep { $_->{op} eq 'Relu' } @{ $g{nodes} };
    ok(!eval { AI::Telar::Import::ONNX::to_module({ %$m, graph => \%g }); 1 }, "op no soportada: muere");
    like($@, qr/Inventada.*no soportada/, "el mensaje nombra la operación");
}
ok(!eval { AI::Telar::Import::ONNX::read_onnx("$FindBin::Bin/51-onnx.t"); 1 }, "archivo que no es ONNX: error");

done_testing;
