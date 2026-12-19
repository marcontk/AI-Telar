#!/usr/bin/env perl
# t/84-peras-rnn.t — LSTM, GRU y Bidirectional en Peras (2026-12-08): formas y parámetros como Keras, salida contra
# una referencia en Perl puro (con las ecuaciones de Keras), gradiente de cada parámetro contra diferencias finitas,
# una tarea que exige memoria, y guardar / cargar.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(84); PDL::srandom(84); set_random_seed(84);
my $dir = tempdir(CLEANUP => 1);
sub P { my ($m, $n) = @_; $m->module->{params}{$n}->to_array_flat }
sub sig { 1 / (1 + exp(-$_[0])) }
sub th  { my $e = exp(2 * $_[0]); ($e - 1) / ($e + 1) }

# 1. formas y parámetros (Keras: LSTM 4(CH + H² + H), GRU 3(CH + H² + 2H))
{
    my $in = Input(shape => [ 5, 3 ]);
    my $l = LSTM(8); my $g = GRU(8, return_sequences => 1); my $b = Bidirectional(LSTM(8, return_sequences => 1));
    is_deeply($l->($in)->shape, [ 8 ], 'LSTM: último estado (units)');
    is_deeply($g->($in)->shape, [ 5, 8 ], 'GRU return_sequences: (L, units)');
    is_deeply($b->($in)->shape, [ 5, 16 ], 'Bidirectional: concatena las dos direcciones');
    is($l->param_count, 384, 'LSTM: 4·(3·8 + 8·8 + 8) = 384 (como Keras)');
    is($g->param_count, 312, 'GRU: 3·(3·8 + 8·8 + 2·8) = 312 (como Keras)');
    is($b->param_count, 768, 'Bidirectional(LSTM(8)): el doble');
    ok(!eval { LSTM(4)->(Input(shape => [ 6 ])); 1 }, 'LSTM sobre un vector: error');
}

# referencia: ecuaciones de Keras, paso a paso; devuelve [t][j] con la salida de cada paso (en su posición)
sub ref_rnn {
    my ($cell, $x, $W, $U, $b, $C, $H, $rev) = @_;                 # x: [L][C]
    my $G = $cell eq 'lstm' ? 4 : 3; my $GH = $G * $H; my $L = @$x;
    my @h = (0) x $H; my @c = (0) x $H; my @out;
    for my $t ($rev ? reverse(0 .. $L - 1) : (0 .. $L - 1)) {
        my (@xz, @hz);
        for my $j (0 .. $GH - 1) {
            my $v = $b->[$j]; $v += $x->[$t][$_] * $W->[$_ * $GH + $j] for 0 .. $C - 1; $xz[$j] = $v;
            my $u = $cell eq 'gru' ? $b->[$GH + $j] : 0; $u += $h[$_] * $U->[$_ * $GH + $j] for 0 .. $H - 1; $hz[$j] = $u;
        }
        my @hn;
        for my $k (0 .. $H - 1) {
            if ($cell eq 'lstm') {
                my ($i, $f, $g, $o) = (sig($xz[$k] + $hz[$k]), sig($xz[$H + $k] + $hz[$H + $k]),
                                       th($xz[2 * $H + $k] + $hz[2 * $H + $k]), sig($xz[3 * $H + $k] + $hz[3 * $H + $k]));
                $c[$k] = $f * $c[$k] + $i * $g; $hn[$k] = $o * th($c[$k]);
            } else {
                my ($z, $r) = (sig($xz[$k] + $hz[$k]), sig($xz[$H + $k] + $hz[$H + $k]));
                my $hh = th($xz[2 * $H + $k] + $r * $hz[2 * $H + $k]);
                $hn[$k] = $z * $h[$k] + (1 - $z) * $hh;
            }
        }
        @h = @hn; $out[$t] = [ @h ];
    }
    return (\@out, \@h);
}

# 2. salida contra la referencia: LSTM, GRU (con bias no nulos) y Bidirectional
my ($N, $L, $C, $H) = (2, 4, 3, 5);
my $X = random(float, $N, $L, $C) - 0.5;
sub xs { my ($n) = @_; [ map { my $t = $_; [ map { $X->at($n, $t, $_) } 0 .. $C - 1 ] } 0 .. $L - 1 ] }
for my $cell (qw(lstm gru)) {
    my $in = Input(shape => [ $L, $C ]);
    my $lay = ($cell eq 'lstm' ? \&LSTM : \&GRU)->($H, return_sequences => 1, name => "r$cell");
    my $m = Model(inputs => $in, outputs => $lay->($in));
    $m->predict($X, batch_size => $N);
    my $nb = scalar @{ P($m, "r${cell}_bias") };
    $m->module->set_param("r${cell}_bias", [ map { 0.2 * sin($_) } 1 .. $nb ]);
    my $Y = $m->predict($X, batch_size => $N);
    my $e = 0;
    for my $n (0 .. $N - 1) {
        my ($o) = ref_rnn($cell, xs($n), P($m, "r${cell}_kernel"), P($m, "r${cell}_recurrent_kernel"), P($m, "r${cell}_bias"), $C, $H);
        for my $t (0 .. $L - 1) { for my $k (0 .. $H - 1) { my $d = abs($o->[$t][$k] - $Y->at($n, $t, $k)); $e = $d if $d > $e } }
    }
    ok($e < 1e-5, sprintf('%s: igual a la referencia con las ecuaciones de Keras (máx dif %.1e)', uc $cell, $e));
}
{
    my $in = Input(shape => [ $L, $C ]);
    my $m = Model(inputs => $in, outputs => Bidirectional(GRU($H), name => 'bi')->($in));
    my $Y = $m->predict($X, batch_size => $N);                       # (N, 2H): [adelante | atrás]
    my $e = 0;
    for my $n (0 .. $N - 1) {
        my (undef, $hf) = ref_rnn('gru', xs($n), map({ P($m, "bi_forward_$_") } qw(kernel recurrent_kernel bias)), $C, $H, 0);
        my (undef, $hb) = ref_rnn('gru', xs($n), map({ P($m, "bi_backward_$_") } qw(kernel recurrent_kernel bias)), $C, $H, 1);
        my @r = (@$hf, @$hb);
        for my $k (0 .. 2 * $H - 1) { my $d = abs($r[$k] - $Y->at($n, $k)); $e = $d if $d > $e }
    }
    ok($e < 1e-5, sprintf('Bidirectional(GRU): adelante y atrás iguales a la referencia (máx dif %.1e)', $e));
}

# 3. inicio como Keras: recurrente ortogonal, bias de olvido en 1
{
    my $in = Input(shape => [ $L, $C ]);
    my $m = Model(inputs => $in, outputs => LSTM(4, name => 'ini')->($in));
    $m->predict($X, batch_size => $N);
    my $U = pdl(P($m, 'ini_recurrent_kernel'))->reshape(16, 4);   # (4H, H) en PDL = [H][4H]
    my $I = $U x $U->transpose;                                     # filas ortonormales: U·Uᵀ = I
    ok(max(abs($I - identity(4))) < 1e-5, 'LSTM: kernel recurrente con filas ortonormales');
    is_deeply([ map { 0 + $_ } @{ P($m, 'ini_bias') } ], [ (0) x 4, (1) x 4, (0) x 8 ], 'LSTM: bias de la compuerta de olvido en 1');
}

# 4. gradiente de cada parámetro contra diferencias finitas: Bidirectional(LSTM) -> GRU -> Dense
{
    my $in = Input(shape => [ $L, $C ]);
    my $x = Bidirectional(LSTM(4, return_sequences => 1), name => 'bl')->($in);
    $x = GRU(3, name => 'gr')->($x);
    my $m = Model(inputs => $in, outputs => Dense(2, name => 'out')->($x));
    my $T = random(float, $N, 2) - 0.5;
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
        my $ng = sqrt(($g{$p}**2)->sum);
        if ($ng < 1e-7) { fail("gradiente de $p: nulo"); next }
        my $v = $g{$p} / $ng;
        my %wp = %w0; $wp{$p} = ($w0{$p}->double + 1e-3 * $v)->float;
        my %wm = %w0; $wm{$p} = ($w0{$p}->double - 1e-3 * $v)->float;
        my $r = (($Lf->(\%wp) - $Lf->(\%wm)) / 2e-3) / $ng;
        ok(abs($r - 1) < 0.05, sprintf('gradiente de %-26s dif. finita / analítico = %.4f', $p, $r));
    }
}

# 5. memoria: repetir el primer valor de una secuencia de 12 pasos (una red sin memoria no puede)
{
    my ($Nm, $Lm) = (256, 12);
    my $Xm = random(float, $Nm, $Lm, 1) - 0.5;
    my $Ym = $Xm->slice(':,(0),:')->sever;                          # (N, 1)
    for my $cell (qw(LSTM GRU)) {
        my $in = Input(shape => [ $Lm, 1 ]);
        my $f = $cell eq 'LSTM' ? \&LSTM : \&GRU;
        my $m = Model(inputs => $in, outputs => Dense(1)->($f->(16)->($in)));
        $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
        my $hh = $m->fit($Xm, $Ym, batch_size => 32, epochs => 60, verbose => 0)->history;
        ok($hh->{loss}[-1] < 0.1 * $hh->{loss}[0], sprintf('%s: recuerda el primer paso (mse %.4f -> %.4f)', $cell, $hh->{loss}[0], $hh->{loss}[-1]));
        if ($cell eq 'GRU') {
            $m->save("$dir/rnn");
            my $m2 = load_model("$dir/rnn");
            ok(max(abs($m2->predict($Xm, batch_size => 32) - $m->predict($Xm, batch_size => 32))) < 1e-6, 'save / load_model: misma predicción');
        }
    }
    my $in = Input(shape => [ $Lm, 1 ]);
    my $m = Model(inputs => $in, outputs => Bidirectional(LSTM(4))->($in));
    $m->save("$dir/bi");
    my $m2 = load_model("$dir/bi");
    ok(max(abs($m2->predict($Xm, batch_size => 32) - $m->predict($Xm, batch_size => 32))) < 1e-6, 'Bidirectional: save / load_model');
}

done_testing;
