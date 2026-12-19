#!/usr/bin/env perl
# t/10-conv2d-forward.t
# Regresión conv2d forward (GPU) vs referencia en Perl puro (NHWC, pesos HWIO).
# Cubre: layout de pesos OHWI (Cin>=2 con K>1), cambios de formato de textura
# (Cin=1,2,3,4,5,8), SAME/VALID, stride 1/2, y valores justo bajo potencias de 2
# (redondeo float->half de _float_to_half).
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

# Tolerancia: ruta forward usa texturas 16F (~1e-3 relativo)
my $RTOL = 1e-3;

# Valores críticos para el redondeo float->half (mantisa que desborda al redondear)
my @EDGE = (0.49995, 0.99997, 1.99995, 0.249995, 0.124998, 0.0624995);

sub conv_ref {
    my ($x,$H,$W,$Ci,$w,$K,$Co,$s,$pad) = @_;
    my ($OH,$OW,$pT,$pL);
    if ($pad eq 'SAME') {
        $OH = int(($H+$s-1)/$s); $OW = int(($W+$s-1)/$s);
        my $nH = ($OH-1)*$s + $K - $H; my $nW = ($OW-1)*$s + $K - $W;
        $pT = $nH > 0 ? int($nH/2) : 0; $pL = $nW > 0 ? int($nW/2) : 0;
    } else {
        $OH = int(($H-$K)/$s) + 1; $OW = int(($W-$K)/$s) + 1; ($pT,$pL) = (0,0);
    }
    my @y;
    for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $o (0..$Co-1) {
        my $a = 0;
        for my $ky (0..$K-1) { my $ii = $i*$s + $ky - $pT; next if $ii<0 || $ii>=$H;
          for my $kx (0..$K-1) { my $jj = $j*$s + $kx - $pL; next if $jj<0 || $jj>=$W;
            for my $c (0..$Ci-1) {
                $a += $x->[($ii*$W+$jj)*$Ci+$c] * $w->[(($ky*$K+$kx)*$Ci+$c)*$Co+$o];
            }}}
        push @y, $a;
    }}}
    return (\@y, $OH, $OW);
}

srand(20261118);
my ($H,$W) = (7,6);   # no cuadrado: detecta H/W cruzados
for my $K (1,3) { for my $pad ('SAME','VALID') { for my $s (1,2) {
for my $Ci (1,2,3,4,5,8) { for my $Co (1,4,5) {
    my @x = map { rand() } 1..$H*$W*$Ci;
    $x[ int(rand(@x)) ] = $EDGE[$_ % @EDGE] for 0..5;      # inyecta valores críticos
    my @w = map { 0.2*rand() - 0.1 } 1..$K*$K*$Ci*$Co;
    my ($yr,$OH,$OW) = conv_ref(\@x,$H,$W,$Ci,\@w,$K,$Co,$s,$pad);
    my $name = sprintf "K=%d %-5s s=%d Cin=%d Cout=%d", $K,$pad,$s,$Ci,$Co;

    my $X  = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([1,$H,$W,$Ci]);
    my $Wt = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$Ci,$Co]);
    my $Y  = eval { $X->conv2d($Wt, stride=>[$s,$s], padding=>$pad) };
    if (!$Y) { fail("$name: conv2d murió: $@"); next }

    my $sh = $Y->shape;
    unless (is_deeply($sh, [1,$OH,$OW,$Co], "$name: shape")) { next }
    my $g   = $Y->to_array_flat;
    my $err = max map { abs($g->[$_]-$yr->[$_]) } 0..$#$yr;
    my $tol = $RTOL * max(1, map { abs } @$yr);
    ok($err <= $tol, "$name: valores") or diag sprintf("max|GPU-ref|=%.3e tol=%.1e", $err, $tol);
}}}}}

# fase 3: conv2d sobre buffers en fp32 (tolerancia 1e-5), batch N=2, bias y relu en el kernel
for my $pad ('SAME','VALID') { for my $s (1,2) {
    my ($N,$K,$Ci,$Co) = (2,3,5,4);
    my @x = map { rand() } 1..$N*$H*$W*$Ci;
    my @w = map { 0.2*rand()-0.1 } 1..$K*$K*$Ci*$Co;
    my @b = map { 0.2*rand()-0.1 } 1..$Co;
    my $per = $H*$W*$Ci; my (@ref, $OH, $OW);
    for my $n (0..$N-1) {
        my ($y,$oh,$ow) = conv_ref([ @x[$n*$per .. ($n+1)*$per-1] ],$H,$W,$Ci,\@w,$K,$Co,$s,$pad);
        ($OH,$OW) = ($oh,$ow);
        push @ref, map { my $v = $y->[$_] + $b[$_ % $Co]; $v > 0 ? $v : 0 } 0..$#$y;
    }
    my $X  = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([$N,$H,$W,$Ci]);
    my $Wt = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$Ci,$Co]);
    my $B  = AI::Telar::Tensor->from_array([@b],$ctx)->reshape([$Co]);
    my $Y  = $X->conv2d($Wt, stride=>[$s,$s], padding=>$pad, bias=>$B, activation=>'relu');
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($Y->{_native_tensor}), "fp32 N=$N $pad s=$s: pendiente") }
    is_deeply($Y->shape, [$N,$OH,$OW,$Co], "fp32 N=$N $pad s=$s: shape");
    my $g = $Y->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref[$_]) } 0..$#ref;
    ok($err <= 1e-5 * max(1, map { abs } @ref), "fp32 N=$N $pad s=$s: bias+relu, error <= 1e-5")
        or diag sprintf("max err=%.3e", $err);
}}

done_testing();
