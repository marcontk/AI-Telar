#!/usr/bin/env perl
# t/88-gelu-onnx-terceros.t — erf y GELU exacta (2026-12-08), y la importación de un transformer de terceros:
# all-MiniLM-L6-v2 exportado por PyTorch (opset 14) con plegado de constantes (simplify) y patrones (fuse_patterns).
# La parte de MiniLM se salta si no está data/minilm/model.onnx (sentence-transformers/all-MiniLM-L6-v2, onnx/).
use strict; use warnings;
use Test::More;
use PDL;
use PDL::Math ();
use AI::Telar;
use AI::Telar::Peras qw(:all);
use AI::Telar::Import::ONNX;

CORE::srand(88); PDL::srandom(88); set_random_seed(88);
my $ctx = AI::Telar->context;

# 1. erf del backend contra PDL::Math::erf
{
    my $x = (sequence(float, 401) - 200) / 50;                                   # -4 .. 4
    my $T = AI::Telar::Tensor->from_array([ $x->list ], $ctx, [ 401 ]);
    my $e = max(abs(pdl($T->erf->to_array_flat) - PDL::Math::erf($x->double)));
    ok($e < 5e-7, sprintf('erf del backend = PDL::Math::erf (máx dif %.1e)', $e));
}

# 2. Dense(activation => 'gelu'): salida x·Φ(x) exacta y gradiente contra diferencias finitas
{
    my ($N, $D, $K) = (6, 4, 5);
    my $in = Input(shape => [ $D ]);
    my $m = Model(inputs => $in, outputs => Dense($K, activation => 'gelu', name => 'g')->($in));
    my $X = random(float, $N, $D) * 4 - 2;
    my $Y = $m->predict($X, batch_size => $N);
    my $W = pdl($m->module->{params}{g_W}->to_array_flat)->reshape($K, $D);     # [D, K] en memoria
    my $b = pdl($m->module->{params}{g_b}->to_array_flat);
    my $z = ($X->double->transpose x $W->double)->transpose + $b->dummy(0, $N);   # (N, K)
    my $ref = 0.5 * $z * (1 + PDL::Math::erf($z / sqrt(2)));
    ok(max(abs($Y - $ref)) < 1e-5, 'gelu: x·Φ(x) exacta (erf), no la aproximación con tanh');
    my $T = random(float, $N, $K) - 0.5;
    $m->_build($N);
    my $P = $m->module->{params};
    my %w0 = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
    my $set = sub { $m->module->set_param($_, $_[0]{$_}) for keys %{ $_[0] } };
    my $Lf = sub { $set->($_[0]); $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0)->history->{loss}[0] };
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'mse');
    $set->(\%w0);
    $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
    my %g = map { $_ => ($w0{$_} - pdl(float, $P->{$_}->to_array_flat))->double } keys %w0;
    $m->compile(optimizer => SGD(learning_rate => 0.0), loss => 'mse');
    for my $p (sort keys %w0) {
        my $ng = sqrt(($g{$p}**2)->sum); my $v = $g{$p} / $ng;
        my %wp = %w0; $wp{$p} = ($w0{$p}->double + 1e-3 * $v)->float;
        my %wm = %w0; $wm{$p} = ($w0{$p}->double - 1e-3 * $v)->float;
        my $r = (($Lf->(\%wp) - $Lf->(\%wm)) / 2e-3) / $ng;
        ok(abs($r - 1) < 0.02, sprintf('gelu: gradiente de %s, dif. finita / analítico = %.4f', $p, $r));
    }
}

# 3. MiniLM (PyTorch, opset 14): plegado, patrones e importación; Telar = referencia del grafo original
SKIP: {
    my $f = 'data/minilm/model.onnx';
    skip "falta $f (sentence-transformers/all-MiniLM-L6-v2)", 9 unless -e $f;
    my @ids = (101, 2023, 2003, 1037, 3231, 6251, 2005, 1996, 2944, 102);
    my $L = @ids;
    my $m = AI::Telar::Import::ONNX::read_onnx($f);
    my $ids = pdl(\@ids)->float->dummy(0, 1)->sever;
    my $R = AI::Telar::Import::ONNX::run_reference($m, { input_ids => $ids, attention_mask => ones(1, $L), token_type_ids => zeroes(1, $L) });
    my $s = AI::Telar::Import::ONNX::simplify($m, shapes => { input_ids => [ 1, $L ] }, values => { attention_mask => 1, token_type_ids => 0 });
    ok(@{ $s->{graph}{nodes} } < 400, 'MiniLM: simplify pliega los subgrafos de formas (' . scalar(@{ $s->{graph}{nodes} }) . ' de 780 nodos)');
    ok(max(abs($R - AI::Telar::Import::ONNX::run_reference($s, $ids))) < 1e-5, 'MiniLM: el grafo simplificado da lo mismo');
    my ($fz, $cnt) = AI::Telar::Import::ONNX::fuse_patterns($s);
    is($cnt->{LayerNormalization}, 13, 'MiniLM: 13 LayerNorm reconocidas');
    is($cnt->{Gelu}, 6, 'MiniLM: 6 GELU reconocidas');
    my $net = AI::Telar::Import::ONNX::to_module($fz, batch_size => 1);
    my $Y = $net->predict($ids);
    my $Rt = $R->reorder(2, 1, 0);
    is("@{[ $Y->dims ]}", "1 $L 384", 'MiniLM: salida (1, L, 384)');
    ok(max(abs($Y - $Rt)) / max(abs($Rt)) < 1e-5, sprintf('MiniLM en Telar = referencia del ONNX original (error relativo %.1e)', max(abs($Y - $Rt)) / max(abs($Rt))));

    # lote con relleno: la máscara de atención como entrada (fuse_attention_mask), frases de 10 y 6 tokens
    my @b = ([ @ids ], [ 101, 1996, 4633, 2003, 8403, 102 ]);
    my $X = zeroes(2, $L); my $M = zeroes(2, $L);
    for my $i (0, 1) { my $n = @{ $b[$i] }; $X->slice("($i),0:" . ($n - 1)) .= pdl($b[$i]); $M->slice("($i),0:" . ($n - 1)) .= 1 }
    my $R2 = AI::Telar::Import::ONNX::run_reference($m, { input_ids => $X, attention_mask => $M, token_type_ids => zeroes(2, $L) });
    my $s2 = AI::Telar::Import::ONNX::simplify($m, shapes => { input_ids => [ 2, $L ] }, values => { token_type_ids => 0 });
    my $m2 = AI::Telar::Import::ONNX::fuse_attention_mask($s2, 'attention_mask');
    is(scalar(grep { $_->{op} eq 'AttentionMask' } @{ $m2->{graph}{nodes} }), 6, 'MiniLM: la máscara llega a las 6 capas de atención');
    my ($f2) = AI::Telar::Import::ONNX::fuse_patterns($m2);
    my $net2 = AI::Telar::Import::ONNX::to_module($f2, batch_size => 2);
    my $Y2 = $net2->predict($X, $M);
    my $R2t = $R2->reorder(2, 1, 0);
    is("@{[ $Y2->dims ]}", "2 $L 384", 'MiniLM con máscara: salida (2, L, 384)');
    ok(max(abs($Y2 - $R2t)) / max(abs($R2t)) < 1e-5,
       sprintf('MiniLM con relleno y máscara = referencia del ONNX original (error relativo %.1e)', max(abs($Y2 - $R2t)) / max(abs($R2t))));
}

done_testing;
