#!/usr/bin/env perl
# t/81-peras-augment.t — aumentación de Peras (2026-12-07): RandomFlip y RandomCrop. Cada salida debe ser una de las
# transformaciones permitidas de su entrada; en segmentación la máscara recibe la misma transformación que su imagen
# (con el borde repetido en la máscara y 0 en sample_weight al desplazar); una etiqueta de clasificación no se toca.
# Además: lista con un sub, fit con augment, y errores claros.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);
require AI::Telar::Peras::Augment;

CORE::srand(81); PDL::srandom(81); set_random_seed(81);
my ($B, $C, $H, $W) = (64, 2, 5, 6);
my $X  = (random(float, $B, $C, $H, $W) - 0.5)->float;
my $Y  = ($X->slice(':,0:0,:,:') > 0)->float;                 # máscara (B, 1, H, W) que depende de la imagen
my $SW = ones(float, $B, 1, $H, $W);
my $YC = sequence(float, $B);                                  # etiqueta de clasificación (B)
sub same { my ($a, $b) = @_; max(abs($a - $b)) == 0 }

# 1. RandomFlip: cada muestra es la original o la volteada, y la máscara sigue a su imagen
for my $mode ('horizontal', 'vertical', 'horizontal_and_vertical') {
    my ($x, $y) = RandomFlip($mode)->apply($X, $Y, undef);
    my @var = ([ ':,:,:', 'nada' ]);
    push @var, [ ':,:,-1:0', 'h' ]           if $mode =~ /horizontal/;
    push @var, [ ':,-1:0,:', 'v' ]           if $mode =~ /vertical/;
    push @var, [ ':,-1:0,-1:0', 'hv' ]       if $mode eq 'horizontal_and_vertical';
    my ($ok, $sigue, %n) = (1, 1);
    for my $i (0 .. $B - 1) {
        my ($v) = grep { same($x->slice("($i)"), $X->slice("($i)")->slice($_->[0])) } @var;
        unless ($v) { $ok = 0; next }
        $n{ $v->[1] }++;
        $sigue = 0 unless same($y->slice("($i)"), $Y->slice("($i)")->slice($v->[0]));
    }
    ok($ok, "RandomFlip('$mode'): cada imagen es una variante permitida");
    ok($sigue, "RandomFlip('$mode'): la máscara recibe el mismo volteo que su imagen");
    ok(($n{nada} // 0) > 0 && ($n{nada} // 0) < $B, "RandomFlip('$mode'): voltea algunas y otras no (" . join(' ', map { "$_=$n{$_}" } sort keys %n) . ')');
}
{
    my ($x, $y) = RandomFlip()->apply($X, $YC, undef);
    ok(same($y, $YC), 'RandomFlip: una etiqueta de clasificación no se toca');
}

# 2. RandomCrop: ventana desplazada; imagen y pesos con 0 en el borde que entra, máscara con el borde repetido
sub shift_ref {                                                # (C, H, W), origen (oy, ox), relleno
    my ($img, $oy, $ox, $fill) = @_;
    my $out = zeroes(float, $img->dims);
    for my $r (0 .. $H - 1) { for my $c (0 .. $W - 1) {
        my ($sr, $sc) = ($r + $oy, $c + $ox);
        my $in = $sr >= 0 && $sr < $H && $sc >= 0 && $sc < $W;
        next if !$in && $fill eq 'zero';
        $sr = $sr < 0 ? 0 : $sr > $H - 1 ? $H - 1 : $sr; $sc = $sc < 0 ? 0 : $sc > $W - 1 ? $W - 1 : $sc;
        $out->slice(":,($r),($c)") .= $img->slice(":,($sr),($sc)");
    } }
    return $out;
}
{
    my $p = 2;
    my ($x, $y, $m) = RandomCrop(padding => $p)->apply($X, $Y, $SW);
    my ($ok, $sigue, %off) = (1, 1);
    for my $i (0 .. $B - 1) {
        my ($o) = grep { same($x->slice("($i)"), shift_ref($X->slice("($i)"), @$_, 'zero')) }
                  map { my $a = $_; map { [ $a, $_ ] } -$p .. $p } -$p .. $p;
        unless ($o) { $ok = 0; next }
        $off{"@$o"}++;
        $sigue = 0 unless same($y->slice("($i)"), shift_ref($Y->slice("($i)"), @$o, 'edge'))
                       && same($m->slice("($i)"), shift_ref($SW->slice("($i)"), @$o, 'zero'));
    }
    ok($ok, 'RandomCrop: cada imagen es la original desplazada hasta 2 píxeles, con 0 en el borde');
    ok($sigue, 'RandomCrop: máscara con el mismo desplazamiento (borde repetido) y sample_weight con 0 en el borde');
    ok(keys(%off) > 5, 'RandomCrop: desplazamientos variados (' . scalar(keys %off) . ' distintos)');
    my (undef, $yc) = RandomCrop(padding => $p)->apply($X, $YC, undef);
    ok(same($yc, $YC), 'RandomCrop: una etiqueta de clasificación no se toca');
}

# 3. lista con un sub: se aplican en orden
{
    my $f = AI::Telar::Peras::Augment::compose([ sub { $_[0] * 0 + 1 }, RandomFlip() ]);
    my ($x, $y) = $f->($X, $Y, undef);
    ok(same($x, ones(float, $X->dims)), 'lista: el sub se aplica y luego RandomFlip');
}

# 4. fit con augment (segmentación): entrena
{
    my $in = Input(shape => [ 8, 8, 1 ]);
    my $out = Conv2D(2, 1, activation => 'softmax')->(Conv2D(4, 3, padding => 'same', activation => 'relu')->($in));
    my $m = Model(inputs => $in, outputs => $out);
    my $Xs = random(float, 32, 1, 8, 8);
    my $Ys = ($Xs > 0.5)->float;
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy');
    my $h = $m->fit($Xs, $Ys, batch_size => 8, epochs => 15, verbose => 0,
                    augment => [ RandomCrop(padding => 1), RandomFlip('horizontal_and_vertical') ])->history;
    ok($h->{loss}[-1] < $h->{loss}[0], sprintf('fit con augment: la pérdida baja (%.3f -> %.3f)', $h->{loss}[0], $h->{loss}[-1]));
}

# 5. errores
ok(!eval { RandomFlip('diagonal'); 1 }, "RandomFlip('diagonal'): error");   like($@, qr/horizontal_and_vertical/, '  mensaje');
ok(!eval { RandomCrop(padding => 0); 1 }, 'RandomCrop(padding => 0): error'); like($@, qr/entero >= 1/, '  mensaje');
ok(!eval { AI::Telar::Peras::Augment::compose([ 'volteo' ]); 1 }, 'augment con una cadena: error'); like($@, qr/RandomFlip/, '  mensaje');

done_testing;
