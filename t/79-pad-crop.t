#!/usr/bin/env perl
# t/79-pad-crop.t — pad_crop2d (2026-12-07): ventana desplazada con ceros sobre H y W (NHWC), base de ZeroPadding2D y
# Cropping2D. Y[n,oy,ox,c] = X[n, oy+top, ox+left, c], 0 fuera de X. Se compara con la referencia en Perl
# (AI::Telar::Backward::pad_crop2d; es una copia: igualdad exacta) y se verifica el adjunto, que es el backward:
# <S x, d> = <x, S* d> con S* = pad_crop2d(-top, -left, H, W).
use strict; use warnings;
use Test::More;
use List::Util qw(max sum);
use AI::Telar;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;
CORE::srand(20261207);

sub T { my ($flat, $s) = @_; AI::Telar::Tensor->from_array([ @$flat ], $ctx)->reshape([ @$s ]) }
sub rnd { [ map { unpack 'f', pack 'f', 2 * rand() - 1 } 1 .. $_[0] ] }   # float32: la copia debe ser exacta

for my $xs ([1, 3, 3, 1], [2, 5, 4, 3], [3, 6, 7, 8]) {
    my ($N, $H, $W, $C) = @$xs;
    my @cases = (
        [ 'relleno',            -1, -2, $H + 3, $W + 4 ],
        [ 'recorte',             1,  1, $H - 2 > 0 ? $H - 2 : 1, $W - 2 > 0 ? $W - 2 : 1 ],
        [ 'mixto',              -1,  2, $H + 1, $W - 2 > 0 ? $W - 2 : 1 ],
        [ 'identidad',           0,  0, $H, $W ],
        [ 'fuera de la imagen', $H + 1, 0, 2, 2 ],
    );
    for my $cs (@cases) {
        my ($what, $top, $left, $OH, $OW) = @$cs;
        my $tag = "[@$xs] $what ($top,$left -> ${OH}x$OW)";
        my $x = rnd($N * $H * $W * $C);
        my ($ref) = AI::Telar::Backward::pad_crop2d($x, $xs, $top, $left, $OH, $OW);
        for my $dev (0, 1) {
            my $X = T($x, $xs);
            $X->to_device if $dev;
            my $Y = eval { $X->pad_crop2d($top, $left, $OH, $OW) };
            unless ($Y) { fail("$tag: murió: $@"); next }
            is_deeply($Y->shape4d, [ $N, $OH, $OW, $C ], "$tag: forma" . ($dev ? ' (en el dispositivo)' : ''));
            my $g = $Y->to_array_flat;
            is(scalar(grep { $g->[$_] != $ref->[$_] } 0 .. $#$ref), 0, "$tag: igual a la referencia" . ($dev ? ' (en el dispositivo)' : ''));
        }
        # adjunto: <S x, d> = <x, S* d>
        my $d  = rnd($N * $OH * $OW * $C);
        my $Sx = T($x, $xs)->pad_crop2d($top, $left, $OH, $OW)->to_array_flat;
        my $Sd = T($d, [ $N, $OH, $OW, $C ])->pad_crop2d(-$top, -$left, $H, $W);
        is_deeply($Sd->shape4d, $xs, "$tag: el adjunto tiene la forma de X");
        my $Sdf = $Sd->to_array_flat;
        my ($l, $r) = (sum(map { $Sx->[$_] * $d->[$_] } 0 .. $#$d), sum(map { $x->[$_] * $Sdf->[$_] } 0 .. $#$x));
        ok(abs($l - $r) <= 1e-4 * max(1, abs $l), "$tag: adjunto <Sx,d> = <x,S*d>") or diag("$l vs $r");
    }
}

# en un backend asíncrono el resultado queda pendiente (no espera a la GPU)
SKIP: {
    skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async();
    my $X = T(rnd(2 * 4 * 4 * 3), [2, 4, 4, 3])->to_device;
    my $Y = $X->pad_crop2d(-1, -1, 6, 6);
    ok(AI::Telar::Backend::XS::_tensor_pending($Y->{_native_tensor}), 'pad_crop2d sobre buffers -> pendiente');
}

done_testing();
