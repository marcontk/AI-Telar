#!/usr/bin/env perl
# t/13-upsample.t
# Regresión upsample2x (nearest) forward y backward GPU vs referencia en Perl puro (NHWC).
# Cubre: race de descarga de textura (salía todo en ceros), formatos R32F / RG32F /
# RGBA32F-2DArray (C = 1,2,3,4,5,8,13), H != W, valores de distinta magnitud.
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my $RTOL = 1e-6;   # ruta 32F; forward es copia exacta, backward suma 4 valores

sub cmp_vals {
    my ($name, $t, $ref, $shape) = @_;
    return unless is_deeply($t->shape4d, $shape, "$name: shape");
    my $g   = $t->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref->[$_]) } 0..$#$ref;
    my $tol = $RTOL * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: valores") or diag sprintf("max|got-ref|=%.3e tol=%.1e", $err, $tol);
}

srand(20261118);
for my $hw ([3,3],[5,4],[1,7]) { my ($H,$W) = @$hw;
for my $C (1,2,3,4,5,8,13) {
for my $scale (1, 1000) {
    my $tag = sprintf "H=%d W=%d C=%d escala=%d", $H,$W,$C,$scale;

    # forward: Y[2i+a, 2j+b, c] = X[i, j, c]
    my @x = map { $scale * (2*rand() - 1) } 1..$H*$W*$C;
    my ($OH,$OW) = (2*$H, 2*$W);
    my @y;
    for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $c (0..$C-1) {
        push @y, $x[ ((int($i/2))*$W + int($j/2))*$C + $c ];
    }}}
    my $X = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([1,$H,$W,$C]);
    my $Y = eval { $X->upsample2x };
    $Y ? cmp_vals("fwd $tag", $Y, \@y, [1,$OH,$OW,$C]) : fail("fwd $tag: murió: $@");

    # backward: dX[i, j, c] = suma de dY en el bloque 2x2
    my @dy = map { $scale * (2*rand() - 1) } 1..$OH*$OW*$C;
    my @dx = (0) x ($H*$W*$C);
    for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $c (0..$C-1) {
        $dx[ ((int($i/2))*$W + int($j/2))*$C + $c ] += $dy[ ($i*$OW + $j)*$C + $c ];
    }}}
    my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape([1,$OH,$OW,$C]);
    my $dX = eval { $dY->upsample2x_backward };
    $dX ? cmp_vals("bwd $tag", $dX, \@dx, [1,$H,$W,$C]) : fail("bwd $tag: murió: $@");
}}}

# --- fase 2: ruta de buffers (sin readback) y batch N > 1 ---
{
    my ($N,$H,$W,$C) = (2,3,4,5);
    my @x = map { 2*rand() - 1 } 1..$N*$H*$W*$C;
    my ($OH,$OW) = (2*$H, 2*$W);
    my @y; for my $n (0..$N-1) { for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $c (0..$C-1) {
        push @y, $x[ (($n*$H + int($i/2))*$W + int($j/2))*$C + $c ] }}}}
    my $X = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([$N,$H,$W,$C]);
    my $Y = $X->upsample2x;
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($Y->{_native_tensor}), 'upsample2x sobre buffers -> pendiente') }
    cmp_vals("fwd N=$N", $Y, \@y, [$N,$OH,$OW,$C]);
    my @dy = map { 2*rand() - 1 } 1..$N*$OH*$OW*$C;
    my @dx = (0) x ($N*$H*$W*$C);
    for my $n (0..$N-1) { for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $c (0..$C-1) {
        $dx[ (($n*$H + int($i/2))*$W + int($j/2))*$C + $c ] += $dy[ (($n*$OH + $i)*$OW + $j)*$C + $c ] }}}}
    my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape([$N,$OH,$OW,$C]);
    cmp_vals("bwd N=$N", $dY->upsample2x_backward, \@dx, [$N,$H,$W,$C]);
}

done_testing();
