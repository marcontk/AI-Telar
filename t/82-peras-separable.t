#!/usr/bin/env perl
# t/82-peras-separable.t — SeparableConv2D (2026-12-08): salida contra una referencia en Perl (depthwise + 1x1),
# con 'same' y con 'valid' + stride 2; el gradiente contra diferencias finitas; los pesos fuera de la diagonal
# siguen en 0 exacto al entrenar con Adam; cantidad de parámetros como Keras; guardar y cargar.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(82); PDL::srandom(82); set_random_seed(82);
my $dir = tempdir(CLEANUP => 1);
my ($N, $C, $S, $F) = (2, 3, 5, 4);

# referencia: Y[n,o,y,x] = b[o] + sum_c pw[c,o] * sum_{ky,kx} dw[ky,kx,c,c] * X[n, c, y*s+ky-p, x*s+kx-p]
sub referencia {
    my ($m, $name, $X, $k, $s, $p, $Ho) = @_;
    my $P  = $m->module->{params};
    my @dw = @{ $P->{"${name}_dw_W"}->to_array_flat };
    my @pw = @{ $P->{"${name}_pw_W"}->to_array_flat };
    my @b  = @{ $P->{"${name}_b"}->to_array_flat };
    my $Y = zeroes(double, $N, $F, $Ho, $Ho);
    for my $n (0 .. $N - 1) { for my $y (0 .. $Ho - 1) { for my $x (0 .. $Ho - 1) {
        my @d;
        for my $c (0 .. $C - 1) {
            my $acc = 0;
            for my $ky (0 .. $k - 1) { for my $kx (0 .. $k - 1) {
                my ($iy, $ix) = ($y * $s + $ky - $p, $x * $s + $kx - $p);
                next if $iy < 0 || $ix < 0 || $iy >= $S || $ix >= $S;
                $acc += $dw[(($ky * $k + $kx) * $C + $c) * $C + $c] * $X->at($n, $c, $iy, $ix);
            } }
            $d[$c] = $acc;
        }
        for my $o (0 .. $F - 1) {
            my $v = $b[$o]; $v += $pw[$_ * $F + $o] * $d[$_] for 0 .. $C - 1;
            $Y->set($n, $o, $y, $x, $v);
        }
    } } }
    return $Y;
}
sub fuera_de_diagonal {      # máx |w| fuera de la diagonal canal-canal y cantidad de valores no nulos en la diagonal
    my ($m, $name, $k, $pname) = @_;
    my @w = @{ $m->module->{params}{ $pname // "${name}_dw_W" }->to_array_flat };
    my ($fuera, $diag) = (0, 0);
    for my $q (0 .. $k * $k - 1) { for my $i (0 .. $C - 1) { for my $o (0 .. $C - 1) {
        my $v = abs $w[($q * $C + $i) * $C + $o];
        if ($i == $o) { $diag++ if $v > 0 } else { $fuera = $v if $v > $fuera }
    } } }
    return ($fuera, $diag);
}

my $X = random(float, $N, $C, $S, $S) - 0.5;

# 1. salida: 'same' (con bias) y 'valid' + stride 2
for my $caso ([ 'same', 1, 1, $S ], [ 'valid', 2, 0, 2 ]) {
    my ($pad, $s, $p, $Ho) = @$caso;
    my $in  = Input(shape => [ $S, $S, $C ]);
    my $lay = SeparableConv2D($F, 3, padding => $pad, strides => $s, name => "sep_$pad");
    my $out = $lay->($in);
    my $m   = Model(inputs => $in, outputs => $out);
    is_deeply($out->shape, [ $Ho, $Ho, $F ], "$pad, stride $s: forma");
    my $Y = $m->predict($X, batch_size => $N);
    $m->module->set_param("sep_${pad}_b", [ map { 0.1 * $_ } 1 .. $F ]);
    $Y = $m->predict($X, batch_size => $N);
    my $R = referencia($m, "sep_$pad", $X, 3, $s, $p, $Ho);
    my $e = max(abs($Y->double - $R));
    ok($e < 1e-5, sprintf("$pad, stride $s: igual a la referencia depthwise + 1x1 (máx dif %.1e)", $e));
    my ($fuera, $diag) = fuera_de_diagonal($m, "sep_$pad", 3);
    ok($fuera == 0 && $diag == 9 * $C, "$pad: el kernel depthwise inicial es diagonal");
}

# 2. parámetros como Keras: 3*3*C + C*F + F
{
    my $in = Input(shape => [ $S, $S, $C ]);
    my $l = SeparableConv2D($F, 3, padding => 'same');
    $l->($in);
    is($l->param_count, 9 * $C + $C * $F + $F, 'param_count: 3*3*C + C*F + F (como Keras)');
}

# 3. gradiente contra diferencias finitas (un paso de SGD con lr = 1 da -g; lr = 0 da la pérdida)
my $in  = Input(shape => [ $S, $S, $C ]);
my $m   = Model(inputs => $in, outputs => SeparableConv2D($F, 3, padding => 'same', activation => 'tanh', name => 'g')->($in));
my $T   = random(float, $N, $F, $S, $S) - 0.5;
$m->_build($N);
my $P   = $m->module->{params};
my %w0  = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
my $set = sub { $m->module->set_param($_, $_[0]{$_}) for keys %{ $_[0] } };
my $L   = sub { $set->($_[0]); $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0)->history->{loss}[0] };
$m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'mse');
$set->(\%w0);
$m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
my %g = map { $_ => ($w0{$_} - pdl(float, $P->{$_}->to_array_flat))->double } keys %w0;
$m->compile(optimizer => SGD(learning_rate => 0.0), loss => 'mse');
for my $p (sort keys %w0) {
    my $ng = sqrt(($g{$p}**2)->sum);
    my $v  = $g{$p} / $ng;
    my %wp = %w0; $wp{$p} = ($w0{$p}->double + 1e-3 * $v)->float;
    my %wm = %w0; $wm{$p} = ($w0{$p}->double - 1e-3 * $v)->float;
    my $fd = ($L->(\%wp) - $L->(\%wm)) / 2e-3;
    ok(abs($fd / $ng - 1) < 0.03, sprintf("gradiente de %s: dif. finita / analítico = %.4f", $p, $fd / $ng));
}

# 4. entrenar con Adam: la pérdida baja y fuera de la diagonal sigue en 0 exacto
$set->(\%w0);
$m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
my $h = $m->fit($X, $T, batch_size => $N, epochs => 30, verbose => 0)->history;
ok($h->{loss}[-1] < $h->{loss}[0], sprintf('Adam: la pérdida baja (%.4f -> %.4f)', $h->{loss}[0], $h->{loss}[-1]));
my ($fuera, $diag) = fuera_de_diagonal($m, 'g', 3);
ok($fuera == 0, 'Adam: los pesos fuera de la diagonal siguen en 0 exacto');
ok($diag == 9 * $C, 'Adam: la diagonal sigue completa');

# 5. DepthwiseConv2D: forma, parámetros, salida contra la referencia (canal por canal + bias) y diagonal tras Adam
{
    my $in  = Input(shape => [ $S, $S, $C ]);
    my $lay = DepthwiseConv2D(3, padding => 'same', name => 'dw');
    my $out = $lay->($in);
    is_deeply($out->shape, [ $S, $S, $C ], 'DepthwiseConv2D: conserva los canales');
    is($lay->param_count, 9 * $C + $C, 'DepthwiseConv2D: param_count 3*3*C + C (como Keras)');
    my $md = Model(inputs => $in, outputs => $out);
    $md->predict($X, batch_size => $N);
    $md->module->set_param('dw_b', [ map { 0.1 * $_ } 1 .. $C ]);
    my $Y = $md->predict($X, batch_size => $N);
    my @w = @{ $md->module->{params}{dw_W}->to_array_flat };
    my @b = @{ $md->module->{params}{dw_b}->to_array_flat };
    my $e = 0;
    for my $n (0 .. $N - 1) { for my $c (0 .. $C - 1) { for my $y (0 .. $S - 1) { for my $x (0 .. $S - 1) {
        my $v = $b[$c];
        for my $ky (0 .. 2) { for my $kx (0 .. 2) {
            my ($iy, $ix) = ($y + $ky - 1, $x + $kx - 1);
            next if $iy < 0 || $ix < 0 || $iy >= $S || $ix >= $S;
            $v += $w[(($ky * 3 + $kx) * $C + $c) * $C + $c] * $X->at($n, $c, $iy, $ix);
        } }
        my $d = abs($v - $Y->at($n, $c, $y, $x)); $e = $d if $d > $e;
    } } } }
    ok($e < 1e-5, sprintf('DepthwiseConv2D: igual a la referencia canal por canal (máx dif %.1e)', $e));
    my $Td = random(float, $N, $C, $S, $S) - 0.5;
    $md->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
    my $hd = $md->fit($X, $Td, batch_size => $N, epochs => 20, verbose => 0)->history;
    ok($hd->{loss}[-1] < $hd->{loss}[0], 'DepthwiseConv2D: la pérdida baja con Adam');
    my ($fuera) = fuera_de_diagonal($md, 'dw', 3, 'dw_W');
    ok($fuera == 0, 'DepthwiseConv2D: fuera de la diagonal sigue en 0 exacto');
}

# 6. guardar y cargar
$m->save("$dir/sep");
my $m2 = load_model("$dir/sep");
ok(max(abs($m2->predict($X, batch_size => $N) - $m->predict($X, batch_size => $N))) < 1e-6, 'save / load_model: misma predicción');

done_testing;
