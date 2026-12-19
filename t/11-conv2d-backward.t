#!/usr/bin/env perl
# t/11-conv2d-backward.t
# Regresión conv2d backward (dX, dW, db) GPU vs referencia en Perl puro (NHWC, HWIO).
# Cubre: SAME con pads centinela -1 en dW GPU, VALID, stride 1/2,
# cambios de formato (Cin/Cout = 1,2,3,4,5,8), H != W.
use strict; use warnings;
use Test::More;
use List::Util qw(max sum);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my %RTOL = (dX => 2e-3, dW => 1e-4, db => 1e-4);

sub geom {
    my ($H,$W,$K,$s,$pad) = @_;
    if ($pad eq 'SAME') {
        my ($OH,$OW) = (int(($H+$s-1)/$s), int(($W+$s-1)/$s));
        my $nH = ($OH-1)*$s + $K - $H; my $nW = ($OW-1)*$s + $K - $W;
        return ($OH,$OW, $nH>0 ? int($nH/2) : 0, $nW>0 ? int($nW/2) : 0);
    }
    return (int(($H-$K)/$s)+1, int(($W-$K)/$s)+1, 0, 0);
}

sub bwd_ref {
    my ($x,$H,$W,$Ci,$w,$K,$Co,$dy,$OH,$OW,$s,$pT,$pL) = @_;
    my @dx = (0) x ($H*$W*$Ci);
    my @dw = (0) x ($K*$K*$Ci*$Co);
    my @db = (0) x $Co;
    for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $o (0..$Co-1) {
        my $g = $dy->[($i*$OW+$j)*$Co+$o];
        $db[$o] += $g;
        for my $ky (0..$K-1) { my $ii = $i*$s + $ky - $pT; next if $ii<0 || $ii>=$H;
          for my $kx (0..$K-1) { my $jj = $j*$s + $kx - $pL; next if $jj<0 || $jj>=$W;
            for my $c (0..$Ci-1) {
                my $wi = (($ky*$K+$kx)*$Ci+$c)*$Co+$o;
                my $xi = ($ii*$W+$jj)*$Ci+$c;
                $dx[$xi] += $w->[$wi] * $g;
                $dw[$wi] += $x->[$xi] * $g;
            }}}
    }}}
    return (\@dx, \@dw, \@db);
}

sub check {
    my ($name, $what, $t, $ref, $shape) = @_;
    return unless is_deeply($t->shape, $shape, "$name: $what shape");
    my $g   = $t->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref->[$_]) } 0..$#$ref;
    my $tol = $RTOL{$what} * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: $what valores")
        or diag sprintf("max|GPU-ref|=%.3e tol=%.1e", $err, $tol);
}

srand(20261118);
my ($H,$W) = (7,6);
for my $K (1,3) { for my $pad ('SAME','VALID') { for my $s (1,2) {
for my $Ci (1,2,3,4,5,8) { for my $Co (1,4,5) {
    my ($OH,$OW,$pT,$pL) = geom($H,$W,$K,$s,$pad);
    my @x  = map { rand() }           1..$H*$W*$Ci;
    my @w  = map { 0.2*rand() - 0.1 } 1..$K*$K*$Ci*$Co;
    my @dy = map { 0.2*rand() - 0.1 } 1..$OH*$OW*$Co;
    my ($dxr,$dwr,$dbr) = bwd_ref(\@x,$H,$W,$Ci,\@w,$K,$Co,\@dy,$OH,$OW,$s,$pT,$pL);
    my $name = sprintf "K=%d %-5s s=%d Cin=%d Cout=%d", $K,$pad,$s,$Ci,$Co;

    my $X  = AI::Telar::Tensor->from_array([@x], $ctx)->reshape([1,$H,$W,$Ci]);
    my $Wt = AI::Telar::Tensor->from_array([@w], $ctx)->reshape([$K,$K,$Ci,$Co]);
    my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape([1,$OH,$OW,$Co]);
    my ($dX,$dW,$db) = eval { $X->conv2d_backward($Wt,$dY, stride=>[$s,$s], padding=>$pad) };
    if (!$db) { fail("$name: conv2d_backward murió: $@"); next }

    check($name, 'dX', $dX, $dxr, [1,$H,$W,$Ci]);
    check($name, 'dW', $dW, $dwr, [$K,$K,$Ci,$Co]);
    check($name, 'db', $db, $dbr, [$Co]);
}}}}}

# fase 2: dW sobre buffers con batch N=2 (suma de gradientes) y resultado pendiente
for my $pad ('SAME','VALID') { for my $s (1,2) {
    my ($N,$K,$Ci,$Co) = (2,3,3,4);
    my ($OH,$OW,$pT,$pL) = geom($H,$W,$K,$s,$pad);
    my @x  = map { rand() } 1..$N*$H*$W*$Ci;
    my @dy = map { 0.2*rand()-0.1 } 1..$N*$OH*$OW*$Co;
    my @w  = (0) x ($K*$K*$Ci*$Co);
    my @dw = (0) x ($K*$K*$Ci*$Co);
    for my $n (0..$N-1) {
        my (undef,$g) = bwd_ref([ @x[$n*$H*$W*$Ci .. ($n+1)*$H*$W*$Ci-1] ],$H,$W,$Ci,\@w,$K,$Co,
                                [ @dy[$n*$OH*$OW*$Co .. ($n+1)*$OH*$OW*$Co-1] ],$OH,$OW,$s,$pT,$pL);
        $dw[$_] += $g->[$_] for 0..$#dw;
    }
    my $X  = AI::Telar::Tensor->from_array([@x], $ctx)->reshape([$N,$H,$W,$Ci]);
    my $Wt = AI::Telar::Tensor->from_array([@w], $ctx)->reshape([$K,$K,$Ci,$Co]);
    my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape([$N,$OH,$OW,$Co]);
    my $dW = $X->conv2d_backward_dw($Wt, $dY, stride=>[$s,$s], padding=>$pad);
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($dW->{_native_tensor}), "dW buffers $pad s=$s: pendiente") }
    check("N=2 $pad s=$s", 'dW', $dW, \@dw, [$K,$K,$Ci,$Co]);
}}

done_testing();
