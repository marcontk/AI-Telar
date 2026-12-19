#!/usr/bin/env perl
# t/86-onnx-secuencias.t — exportación a ONNX de modelos de secuencias (2026-12-08): Embedding (Gather con ids
# int64), PositionEmbedding (constante), MultiHeadAttention (con y sin máscara causal), LayerNormalization, Dense por
# paso (MatMul + Add), GlobalAveragePooling1D (ReduceMean), LSTM, GRU y Bidirectional (operaciones LSTM/GRU de ONNX).
# Cada archivo se ejecuta con el ejecutor de referencia en PDL puro y debe dar lo mismo que predict de Telar.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(86); PDL::srandom(86); set_random_seed(86);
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
    is($m->{graph}{data_inputs}[0]{elem_type}, $o{ids} ? 7 : 1, "$tag: entrada " . ($o{ids} ? 'int64' : 'float'));
    my $R = AI::Telar::Import::ONNX::run_reference($m, $X);
    $R = $R->reorder(reverse 0 .. $R->ndims - 1);                              # dims ONNX invertidas -> como predict
    is("@{[ $R->dims ]}", "@{[ $Y->dims ]}", "$tag: forma de la salida");
    my $e = relerr($R, $Y);
    ok($e < 1e-4, sprintf('%s: ONNX (referencia en PDL) = predict de Telar (error relativo %.1e)', $tag, $e));
    return $f;
}

# 1. transformer de clasificación: tokens + posiciones, atención con máscara causal, feed-forward, LayerNorm
{
    my ($V, $L) = (30, 7);
    my $ids = Input(shape => [ $L ]);
    my $x = Embedding($V, 8)->($ids);
    $x = Add()->([ $x, PositionEmbedding($L)->($x) ]);
    my $a = MultiHeadAttention(num_heads => 2, key_dim => 4, use_causal_mask => 1)->($x, $x);
    $x = LayerNormalization(epsilon => 1e-6)->(Add()->([ $x, Dropout(0.1)->($a) ]));
    my $f = Dense(8)->(Dense(16, activation => 'relu')->($x));
    $x = LayerNormalization()->(Add()->([ $x, $f ]));
    my $out = Dense(3, activation => 'softmax')->(GlobalAveragePooling1D()->($x));
    check('transformer', Model(inputs => $ids, outputs => $out), (random(6, $L) * $V)->floor->float, ids => 1,
          ops => [qw(Gather LayerNormalization MatMul Transpose Reshape Softmax ReduceMean Gemm)]);
}

# 2. atención sin máscara, con value_dim distinto y salida secuencia (softmax por paso)
{
    my $in = Input(shape => [ 5, 6 ]);
    my $a = MultiHeadAttention(num_heads => 3, key_dim => 2, value_dim => 4, output_shape => 5)->($in, $in);
    check('atencion', Model(inputs => $in, outputs => Dense(4, activation => 'softmax')->($a)), random(float, 4, 5, 6) - 0.5,
          ops => [qw(MatMul Softmax Add)]);
}

# 3. recurrentes con salida secuencia: Bidirectional(LSTM) -> GRU -> Dense por paso
{
    my $in = Input(shape => [ 9, 3 ]);
    my $x = Bidirectional(LSTM(5, return_sequences => 1))->($in);
    $x = GRU(4, return_sequences => 1)->($x);
    check('rnn_secuencia', Model(inputs => $in, outputs => Dense(2)->($x)), random(float, 4, 9, 3) - 0.5, ops => [qw(LSTM GRU)]);
}

# 4. recurrentes con el último estado: LSTM y Bidirectional(GRU) concatenados -> Dense
{
    my $in = Input(shape => [ 8, 2 ]);
    my $c = Concatenate()->([ LSTM(4)->($in), Bidirectional(GRU(3))->($in) ]);
    check('rnn_ultimo', Model(inputs => $in, outputs => Dense(1, activation => 'sigmoid')->($c)), random(float, 4, 8, 2) - 0.5,
          ops => [qw(LSTM GRU Concat)]);
}

done_testing;
