#!/usr/bin/env perl
# t/83-peras-transformer.t — Embedding, PositionEmbedding, LayerNormalization y MultiHeadAttention en Peras
# (2026-12-08): formas y parámetros como Keras, salida contra referencias en Perl puro, gradiente de punta a punta
# contra diferencias finitas en un transformer chico, y que ese transformer aprenda una tarea simple.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(83); PDL::srandom(83); set_random_seed(83);
my $dir = tempdir(CLEANUP => 1);
sub P { my ($m, $n) = @_; $m->module->{params}{$n}->to_array_flat }

# 1. formas y parámetros (Keras: MHA(2 cabezas, key_dim 4) sobre dim 8 = 4 x (8·8 + 8) = 288)
{
    my $ids = Input(shape => [ 6 ]);
    my $emb = Embedding(50, 8);
    my $e   = $emb->($ids);
    is_deeply($e->shape, [ 6, 8 ], 'Embedding: (L) -> (L, D)');
    is($emb->param_count, 400, 'Embedding: input_dim * output_dim');
    my $pe = PositionEmbedding(10);
    is_deeply($pe->($e)->shape, [ 6, 8 ], 'PositionEmbedding: misma forma');
    is($pe->param_count, 80, 'PositionEmbedding: sequence_length * D');
    my $mha = MultiHeadAttention(num_heads => 2, key_dim => 4);
    is_deeply($mha->($e, $e)->shape, [ 6, 8 ], 'MultiHeadAttention: forma de query');
    is($mha->param_count, 288, 'MultiHeadAttention: parámetros como Keras');
    my $ln = LayerNormalization();
    $ln->($e);
    is($ln->param_count, 16, 'LayerNormalization: gamma y beta');
    ok(!eval { Embedding(50, 8)->(Input(shape => [ 6, 3 ])); 1 }, 'Embedding sobre una secuencia: error');
    ok(!eval { PositionEmbedding(4)->($e); 1 }, 'PositionEmbedding más corta que la secuencia: error');
}

# 2. MultiHeadAttention + LayerNormalization contra una referencia en Perl
my ($N, $L, $D, $h, $dk) = (2, 3, 8, 2, 4);
{
    my $in  = Input(shape => [ $L, $D ]);
    my $a   = MultiHeadAttention(num_heads => $h, key_dim => $dk, name => 'mha')->($in, $in);
    my $out = LayerNormalization(epsilon => 1e-6, name => 'ln')->($a);
    my $m   = Model(inputs => $in, outputs => $out);
    my $X   = random(float, $N, $L, $D) - 0.5;
    $m->predict($X, batch_size => $N);
    for my $t (qw(query key value attention_output)) {             # bias no nulos, para que cuenten
        my $b = "mha_${t}_b"; my $n = @{ P($m, $b) };
        $m->module->set_param($b, [ map { 0.1 * sin($_ + 1) } 0 .. $n - 1 ]);
    }
    $m->module->set_param('ln_gamma', [ map { 1 + 0.1 * $_ } 1 .. $D ]);
    $m->module->set_param('ln_beta',  [ map { 0.05 * $_ } 1 .. $D ]);
    my $Y = $m->predict($X, batch_size => $N);
    my %W = map { $_ => P($m, $_) } map { ("mha_${_}_W", "mha_${_}_b") } qw(query key value attention_output);
    my ($g, $bt) = (P($m, 'ln_gamma'), P($m, 'ln_beta'));
    my $lin = sub { my ($x, $Wn, $din, $dout) = @_;                  # x [L][din] -> [L][dout]
        [ map { my $r = $_; [ map { my $o = $_; my $v = $W{"${Wn}_b"}[$o]; $v += $r->[$_] * $W{"${Wn}_W"}[$_ * $dout + $o] for 0 .. $din - 1; $v } 0 .. $dout - 1 ] } @$x ] };
    my $e = 0;
    for my $n (0 .. $N - 1) {
        my $x = [ map { my $l = $_; [ map { $X->at($n, $l, $_) } 0 .. $D - 1 ] } 0 .. $L - 1 ];
        my ($Q, $K, $V) = map { $lin->($x, "mha_$_", $D, $h * $dk) } qw(query key value);
        my @ctx = map { [ (0) x ($h * $dk) ] } 0 .. $L - 1;
        for my $hd (0 .. $h - 1) { for my $i (0 .. $L - 1) {
            my @s = map { my $j = $_; my $v = 0; $v += $Q->[$i][$hd * $dk + $_] * $K->[$j][$hd * $dk + $_] for 0 .. $dk - 1; $v / sqrt($dk) } 0 .. $L - 1;
            my $mx = $s[0]; $mx < $_ and $mx = $_ for @s;
            my @p = map { exp($_ - $mx) } @s; my $z = 0; $z += $_ for @p; @p = map { $_ / $z } @p;
            for my $c (0 .. $dk - 1) { my $v = 0; $v += $p[$_] * $V->[$_][$hd * $dk + $c] for 0 .. $L - 1; $ctx[$i][$hd * $dk + $c] = $v }
        } }
        my $O = $lin->(\@ctx, 'mha_attention_output', $h * $dk, $D);
        for my $i (0 .. $L - 1) {
            my $mu = 0; $mu += $_ for @{ $O->[$i] }; $mu /= $D;
            my $var = 0; $var += ($_ - $mu)**2 for @{ $O->[$i] }; $var /= $D;
            for my $c (0 .. $D - 1) {
                my $r = ($O->[$i][$c] - $mu) / sqrt($var + 1e-6) * $g->[$c] + $bt->[$c];
                my $d = abs($r - $Y->at($n, $i, $c)); $e = $d if $d > $e;
            }
        }
    }
    ok($e < 1e-4, sprintf('MultiHeadAttention + LayerNormalization: igual a la referencia (máx dif %.1e)', $e));
}

# 2b. máscara causal: referencia con softmax solo sobre j <= i, y la salida en i no depende de posiciones posteriores
{
    my ($Lc, $Dc) = (5, 4);
    my $in  = Input(shape => [ $Lc, $Dc ]);
    my $m   = Model(inputs => $in, outputs => MultiHeadAttention(num_heads => 1, key_dim => 3, use_causal_mask => 1, name => 'cm')->($in, $in));
    my $X   = random(float, 2, $Lc, $Dc) - 0.5;
    my $Y   = $m->predict($X, batch_size => 2);
    my %W = map { $_ => P($m, $_) } map { ("cm_${_}_W", "cm_${_}_b") } qw(query key value attention_output);
    my $lin = sub { my ($x, $Wn, $din, $dout) = @_;
        [ map { my $r = $_; [ map { my $o = $_; my $v = $W{"${Wn}_b"}[$o]; $v += $r->[$_] * $W{"${Wn}_W"}[$_ * $dout + $o] for 0 .. $din - 1; $v } 0 .. $dout - 1 ] } @$x ] };
    my $e = 0;
    for my $n (0, 1) {
        my $x = [ map { my $l = $_; [ map { $X->at($n, $l, $_) } 0 .. $Dc - 1 ] } 0 .. $Lc - 1 ];
        my ($Q, $K, $V) = map { $lin->($x, "cm_$_", $Dc, 3) } qw(query key value);
        my @ctx;
        for my $i (0 .. $Lc - 1) {
            my @s = map { my $j = $_; my $v = 0; $v += $Q->[$i][$_] * $K->[$j][$_] for 0 .. 2; $v / sqrt(3) } 0 .. $i;
            my $mx = $s[0]; $mx < $_ and $mx = $_ for @s;
            my @p = map { exp($_ - $mx) } @s; my $z = 0; $z += $_ for @p;
            $ctx[$i] = [ map { my $c = $_; my $v = 0; $v += $p[$_] / $z * $V->[$_][$c] for 0 .. $i; $v } 0 .. 2 ];
        }
        my $O = $lin->(\@ctx, 'cm_attention_output', 3, $Dc);
        for my $i (0 .. $Lc - 1) { for my $c (0 .. $Dc - 1) { my $d = abs($O->[$i][$c] - $Y->at($n, $i, $c)); $e = $d if $d > $e } }
    }
    ok($e < 1e-5, sprintf('máscara causal: igual a la referencia con softmax sobre j <= i (máx dif %.1e)', $e));
    my $X2 = $X->copy; $X2->slice(':,(' . ($Lc - 1) . '),:') .= 9;         # cambia solo la última posición
    my $Y2 = $m->predict($X2, batch_size => 2);
    ok(max(abs($Y2->slice(':,0:' . ($Lc - 2) . ',:') - $Y->slice(':,0:' . ($Lc - 2) . ',:'))) == 0,
       'máscara causal: las posiciones anteriores no ven la última');
}

# 3. Embedding y PositionEmbedding: filas de la tabla
{
    my $ids = Input(shape => [ 4 ]);
    my $tok = Embedding(7, 3, name => 'tok')->($ids);
    my $pos = PositionEmbedding(6, name => 'pos')->($tok);
    my $m   = Model(inputs => $ids, outputs => Add()->([ $tok, $pos ]));
    my $I   = pdl(float, [ [ 0, 6, 2, 2 ], [ 5, 1, 0, 3 ] ])->transpose->sever;     # (N, L)
    my $Y   = $m->predict($I, batch_size => 2);
    my ($T, $Pt) = (P($m, 'tok_W'), P($m, 'pos_W'));
    my $e = 0;
    for my $n (0, 1) { for my $l (0 .. 3) { for my $c (0 .. 2) {
        my $d = abs($T->[ $I->at($n, $l) * 3 + $c ] + $Pt->[ $l * 3 + $c ] - $Y->at($n, $l, $c)); $e = $d if $d > $e } } }
    ok($e < 1e-6, 'Embedding + PositionEmbedding: fila del token + fila de la posición');
    ok(!eval { $m->predict(pdl(float, [ [ 0, 7, 1, 1 ] ])->transpose->sever, batch_size => 1); 1 }, 'id fuera del vocabulario: error');
}

# 4. transformer chico: gradiente de cada parámetro contra diferencias finitas
my ($V, $Lt) = (6, 5);
sub transformer {
    my $ids = Input(shape => [ $Lt ]);
    my $x   = Embedding($V, 8, name => 'tok')->($ids);
    $x = Add()->([ $x, PositionEmbedding($Lt, name => 'pos')->($x) ]);
    my $a = MultiHeadAttention(num_heads => 2, key_dim => 4, name => 'att')->($x, $x);
    $x = LayerNormalization(name => 'ln1')->(Add()->([ $x, $a ]));
    my $f = Dense(8, name => 'ff2')->(Dense(16, activation => 'relu', name => 'ff1')->($x));
    $x = LayerNormalization(name => 'ln2')->(Add()->([ $x, $f ]));
    $x = GlobalAveragePooling1D()->($x);
    return Model(inputs => $ids, outputs => Dense(2, activation => 'softmax', name => 'cls')->($x));
}
my $Nt = 64;
my $Xt = (random($Nt, $Lt) * $V)->floor->float;
my $Yt = (($Xt == 3)->mv(1, 0)->sumover > 0)->float;                         # clase 1: la secuencia contiene el token 3
{
    my $m = transformer();
    $m->_build(8);
    my $P = $m->module->{params};
    my %w0 = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
    my $set = sub { $m->module->set_param($_, $_[0]{$_}) for keys %{ $_[0] } };
    my ($X8, $Y8) = ($Xt->slice('0:7,:')->sever, $Yt->slice('0:7')->sever);
    my $Lf = sub { $set->($_[0]); $m->fit($X8, $Y8, batch_size => 8, epochs => 1, shuffle => 0, verbose => 0)->history->{loss}[0] };
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'sparse_categorical_crossentropy');
    $set->(\%w0);
    $m->fit($X8, $Y8, batch_size => 8, epochs => 1, shuffle => 0, verbose => 0);
    my %g = map { $_ => ($w0{$_} - pdl(float, $P->{$_}->to_array_flat))->double } keys %w0;
    $m->compile(optimizer => SGD(learning_rate => 0.0), loss => 'sparse_categorical_crossentropy');
    # el bias de key suma Q·b igual a todos los puntajes de una fila: el softmax no cambia y su gradiente es 0 exacto
    my $kb = sqrt(($g{att_key_b}**2)->sum);
    ok($kb < 1e-6, sprintf('gradiente de att_key_b: 0 (el softmax no ve un desplazamiento común; |g| = %.1e)', $kb));
    for my $p (sort grep { $_ ne 'att_key_b' } keys %w0) {
        my $ng = sqrt(($g{$p}**2)->sum);
        if ($ng < 1e-7) { fail("gradiente de $p: nulo"); next }
        my $v = $g{$p} / $ng;
        # paso h: con |g| chico (Q y K de la atención al inicio, ~5e-4) la pérdida cambia ~2·h·|g| y con h = 1e-3 el
        # redondeo de float32 (~1e-7) pesa ~10 %; h = 3e-2 da 30 veces más señal (el error de la diferencia central es O(h²))
        my $h = $ng < 1e-2 ? 3e-2 : 1e-3;
        my %wp = %w0; $wp{$p} = ($w0{$p}->double + $h * $v)->float;
        my %wm = %w0; $wm{$p} = ($w0{$p}->double - $h * $v)->float;
        my $r = (($Lf->(\%wp) - $Lf->(\%wm)) / (2 * $h)) / $ng;
        ok(abs($r - 1) < 0.05, sprintf('gradiente de %-26s dif. finita / analítico = %.4f  (|g| = %.2e)', $p, $r, $ng));
    }
}

# 5. aprende: ¿la secuencia contiene el token 3?
{
    my $m = transformer();
    $m->compile(optimizer => Adam(learning_rate => 3e-3), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $hh = $m->fit($Xt, $Yt, batch_size => 16, epochs => 40, verbose => 0)->history;
    ok($hh->{accuracy}[-1] > 0.9, sprintf('transformer chico: aprende la tarea (exactitud %.3f, pérdida %.3f -> %.3f)',
                                          $hh->{accuracy}[-1], $hh->{loss}[0], $hh->{loss}[-1]));
    $m->save("$dir/tr");
    my $m2 = load_model("$dir/tr");
    ok(max(abs($m2->predict($Xt, batch_size => 16) - $m->predict($Xt, batch_size => 16))) < 1e-6, 'save / load_model: misma predicción');
}

done_testing;
