#!/usr/bin/env perl
# t/87-onnx-import-secuencias.t — ida y vuelta de modelos de secuencias por ONNX (2026-12-08): cada modelo de Peras
# se exporta (t/86) y se vuelve a importar con load_model; el modelo importado debe predecir lo mismo que el original.
# Cubre Gather -> Embedding, la tabla de posiciones, MultiHeadAttention (escala plegada en BatchMatMul, máscara
# causal reconocida), LayerNormalization, ReduceMean, Dense por paso, y LSTM / GRU / Bidirectional.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(87); PDL::srandom(87); set_random_seed(87);
my $dir = tempdir(CLEANUP => 1);
sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

sub ida_y_vuelta {
    my ($tag, $model, $X) = @_;
    my $Y = $model->predict($X, batch_size => 4);
    $model->save_onnx("$dir/$tag.onnx");
    my $net = eval { AI::Telar::Import::ONNX::load_model("$dir/$tag.onnx", batch_size => 4) };
    ok($net, "$tag: importado") or return diag $@;
    my $Z = $net->predict($X);
    is("@{[ $Z->dims ]}", "@{[ $Y->dims ]}", "$tag: forma de la salida");
    my $e = relerr($Z, $Y);
    ok($e < 1e-4, sprintf('%s: el modelo importado predice lo mismo (error relativo %.1e)', $tag, $e));
    return $net;
}

{
    my ($V, $L) = (30, 7);
    my $ids = Input(shape => [ $L ]);
    my $x = Embedding($V, 8)->($ids);
    $x = Add()->([ $x, PositionEmbedding($L)->($x) ]);
    my $a = MultiHeadAttention(num_heads => 2, key_dim => 4, use_causal_mask => 1)->($x, $x);
    $x = LayerNormalization(epsilon => 1e-6)->(Add()->([ $x, $a ]));
    my $f = Dense(8)->(Dense(16, activation => 'relu')->($x));
    $x = LayerNormalization()->(Add()->([ $x, $f ]));
    my $out = Dense(3, activation => 'softmax')->(GlobalAveragePooling1D()->($x));
    my $net = ida_y_vuelta('transformer', Model(inputs => $ids, outputs => $out), (random(8, $L) * $V)->floor->float);
    if ($net) {
        my @bmm = grep { $_->{type} eq 'BatchMatMul' } @{ $net->module->{graph}{nodes} };
        ok((grep { $_->{attrs}{causal} } @bmm) == 1, 'transformer: máscara causal reconocida en Q·Kᵀ');
        ok((grep { abs(($_->{attrs}{alpha} // 1) - 0.5) < 1e-6 } @bmm) == 1, 'transformer: escala 1/sqrt(4) plegada en alpha');
    }
}
{
    my $in = Input(shape => [ 5, 6 ]);
    my $a = MultiHeadAttention(num_heads => 3, key_dim => 2, value_dim => 4, output_shape => 5)->($in, $in);
    ida_y_vuelta('atencion', Model(inputs => $in, outputs => Dense(4, activation => 'softmax')->($a)), random(float, 8, 5, 6) - 0.5);
}
{
    my $in = Input(shape => [ 9, 3 ]);
    my $x = Bidirectional(LSTM(5, return_sequences => 1))->($in);
    $x = GRU(4, return_sequences => 1)->($x);
    ida_y_vuelta('rnn_secuencia', Model(inputs => $in, outputs => Dense(2)->($x)), random(float, 8, 9, 3) - 0.5);
}
{
    my $in = Input(shape => [ 8, 2 ]);
    my $c = Concatenate()->([ LSTM(4)->($in), Bidirectional(GRU(3))->($in) ]);
    ida_y_vuelta('rnn_ultimo', Model(inputs => $in, outputs => Dense(1, activation => 'sigmoid')->($c)), random(float, 8, 8, 2) - 0.5);
}

done_testing;
