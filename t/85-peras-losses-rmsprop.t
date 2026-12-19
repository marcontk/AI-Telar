#!/usr/bin/env perl
# t/85-peras-losses-rmsprop.t — pérdidas MAE y Huber y optimizador RMSprop en Peras (2026-12-08): valor de la pérdida
# contra PDL, gradiente contra diferencias finitas, el primer paso de RMSprop contra la fórmula de Keras, y que
# RMSprop entrene.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);

CORE::srand(85); PDL::srandom(85); set_random_seed(85);
my ($N, $D, $K) = (8, 5, 3);
my $X = random(float, $N, $D) - 0.5;
my $T = (random(float, $N, $K) - 0.5) * 4;                          # errores grandes y chicos: las dos ramas de Huber
sub modelo { my $in = Input(shape => [ $D ]); Model(inputs => $in, outputs => Dense($K, name => 'd')->($in)) }
sub huber { my ($e, $dl) = @_; my $a = abs($e); my $q = $a->clip(undef, $dl); (0.5 * $q * $q + $dl * ($a - $q))->avg }

# 1. valor de la pérdida (fit de una época con lr = 0 y evaluate) contra PDL
for my $c ([ 'mae', sub { abs($_[0])->avg } ], [ 'mean_absolute_error', sub { abs($_[0])->avg } ],
           [ 'huber', sub { huber($_[0], 1) } ], [ Huber(delta => 0.5), sub { huber($_[0], 0.5) } ]) {
    my ($loss, $ref) = @$c;
    my $tag = ref $loss ? 'Huber(delta => 0.5)' : $loss;
    my $m = modelo();
    $m->compile(optimizer => SGD(learning_rate => 0.0), loss => $loss);
    my $l = $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0)->history->{loss}[0];
    my $r = $ref->(($m->predict($X, batch_size => $N) - $T)->double)->sclr;
    ok(abs($l - $r) < 1e-5 * (1 + $r), sprintf('%s: pérdida de entrenamiento %.6f = PDL %.6f', $tag, $l, $r));
    my $ev = $m->evaluate($X, $T, batch_size => $N);
    ok(abs($ev->{loss} - $r) < 1e-5 * (1 + $r), sprintf('%s: evaluate %.6f', $tag, $ev->{loss}));
}

# 2. gradiente contra diferencias finitas (Huber con delta 0.5 y MAE)
for my $loss ('mae', Huber(delta => 0.5)) {
    my $tag = ref $loss ? 'Huber' : 'MAE';
    my $m = modelo();
    $m->_build($N);
    my $P = $m->module->{params};
    my %w0 = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
    my $set = sub { $m->module->set_param($_, $_[0]{$_}) for keys %{ $_[0] } };
    my $Lf = sub { $set->($_[0]); $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0)->history->{loss}[0] };
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => $loss);
    $set->(\%w0);
    $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
    my %g = map { $_ => ($w0{$_} - pdl(float, $P->{$_}->to_array_flat))->double } keys %w0;
    $m->compile(optimizer => SGD(learning_rate => 0.0), loss => $loss);
    for my $p (sort keys %w0) {
        my $ng = sqrt(($g{$p}**2)->sum);
        my $v = $g{$p} / $ng;
        my %wp = %w0; $wp{$p} = ($w0{$p}->double + 1e-3 * $v)->float;
        my %wm = %w0; $wm{$p} = ($w0{$p}->double - 1e-3 * $v)->float;
        my $r = (($Lf->(\%wp) - $Lf->(\%wm)) / 2e-3) / $ng;
        ok(abs($r - 1) < 0.02, sprintf('%s: gradiente de %s, dif. finita / analítico = %.4f', $tag, $p, $r));
    }
}

# 3. RMSprop: el primer paso es w - lr·g / (sqrt(0.1·g²) + eps) (Keras: rho 0.9, epsilon 1e-7)
{
    my $m = modelo();
    $m->_build($N);
    my $P = $m->module->{params};
    my %w0 = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'mse');
    $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
    my %g = map { $_ => ($w0{$_} - pdl(float, $P->{$_}->to_array_flat))->double } keys %w0;
    $m->module->set_param($_, $w0{$_}) for keys %w0;
    $m->compile(optimizer => RMSprop(learning_rate => 0.01), loss => 'mse');
    $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
    my $e = 0;
    for my $p (keys %w0) {
        my $exp = $w0{$p}->double - 0.01 * $g{$p} / (sqrt(0.1 * $g{$p}**2) + 1e-7);
        my $d = max(abs(pdl(float, $P->{$p}->to_array_flat)->double - $exp)); $e = $d if $d > $e;
    }
    ok($e < 1e-5, sprintf('RMSprop: primer paso igual a la fórmula de Keras (máx dif %.1e)', $e));
    ok(!eval { RMSprop(momentum => 0.9); 1 }, 'RMSprop con momentum: error claro');
}

# 4. RMSprop entrena (regresión lineal con ruido)
{
    my $Xr = random(float, 256, $D) - 0.5;
    my $W  = random(float, $K, $D) - 0.5;                          # matriz D x K (PDL: columnas primero)
    my $Yr = ($Xr->transpose x $W)->transpose + 0.01 * grandom(256, $K)->float;   # (N, K)
    my $m = modelo();
    $m->compile(optimizer => RMSprop(learning_rate => 1e-2), loss => 'huber');
    my $h = $m->fit($Xr, $Yr, batch_size => 32, epochs => 40, verbose => 0)->history;
    ok($h->{loss}[-1] < 0.05 * $h->{loss}[0], sprintf('RMSprop + Huber: la pérdida baja (%.5f -> %.5f)', $h->{loss}[0], $h->{loss}[-1]));
}

done_testing;
