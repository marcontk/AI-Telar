#!/usr/bin/env perl
# t/16-conv2d-transpose.t
# Regresión conv2d_transpose (GPU desde hoy; antes caía siempre a CPU) vs referencia en Perl puro.
# Pesos [KH,KW,in,out] (convención de XS, Module y DSL). x tiene $Co canales, y tiene $Ci. Sin flip:
#   y[i*s+ky-pT, j*s+kx-pL, ci] += x[i,j,co] * w[ky,kx,co,ci]
# VALID y padding explícito: estrictos.
# SAME: estricto, regla TF (decidida 2026-11-19): OH = H*s, pT = floor(pad/2), consistente con
#       conv2d SAME (la transpuesta es su dX).
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my $RTOL = 2e-3;

sub tconv_ref {
    my ($x,$H,$W,$Co,$w,$K,$Ci,$s,$OH,$OW,$pT,$pL) = @_;
    my @y = (0) x ($OH*$OW*$Ci);
    for my $i (0..$H-1) { for my $j (0..$W-1) {
      for my $ky (0..$K-1) { my $oh = $i*$s + $ky - $pT; next if $oh<0 || $oh>=$OH;
        for my $kx (0..$K-1) { my $ow = $j*$s + $kx - $pL; next if $ow<0 || $ow>=$OW;
          for my $ci (0..$Ci-1) { my $a = 0;
            $a += $x->[($i*$W+$j)*$Co+$_] * $w->[(($ky*$K+$kx)*$Co+$_)*$Ci+$ci] for 0..$Co-1;
            $y[($oh*$OW+$ow)*$Ci+$ci] += $a;
    }}}}}
    return \@y;
}

sub check {
    my ($name, $Y, $ref, $shape) = @_;
    return unless is_deeply($Y->shape4d, $shape, "$name: shape");
    my $g   = $Y->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref->[$_]) } 0..$#$ref;
    my $tol = $RTOL * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: valores") or diag sprintf("max|GPU-ref|=%.3e tol=%.1e", $err, $tol);
}

srand(20261118);
my ($H,$W) = (5,4);
for my $K (1,2,3,4) { for my $s (1,2) {
for my $Co (1,2,3,4,5,8) { for my $Ci (1,4,5) {
    my $tag = sprintf "K=%d s=%d in=%d out=%d", $K,$s,$Co,$Ci;
    my @x = map { 2*rand() - 1 }     1..$H*$W*$Co;
    my @w = map { 0.2*rand() - 0.1 } 1..$K*$K*$Ci*$Co;
    my $X  = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([1,$H,$W,$Co]);
    my $Wt = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$Co,$Ci]);

    # VALID: OH = (H-1)*s + K
    { my ($OH,$OW) = (($H-1)*$s+$K, ($W-1)*$s+$K);
      my $Y = eval { $X->conv2d_transpose($Wt, stride=>[$s,$s], padding=>'VALID') };
      $Y ? check("VALID $tag", $Y, tconv_ref(\@x,$H,$W,$Co,\@w,$K,$Ci,$s,$OH,$OW,0,0), [1,$OH,$OW,$Ci])
         : fail("VALID $tag: murió: $@"); }

    # padding explícito asimétrico [pT,pL,pB,pR]: OH = (H-1)*s + K - pT - pB
    if ($K >= 2) {
      my @p = (1,0,0,1);
      my ($OH,$OW) = (($H-1)*$s+$K-$p[0]-$p[2], ($W-1)*$s+$K-$p[1]-$p[3]);
      my $Y = eval { $X->conv2d_transpose($Wt, stride=>[$s,$s], padding=>[@p]) };
      $Y ? check("PAD[@p] $tag", $Y, tconv_ref(\@x,$H,$W,$Co,\@w,$K,$Ci,$s,$OH,$OW,$p[0],$p[1]), [1,$OH,$OW,$Ci])
         : fail("PAD[@p] $tag: murió: $@");
    }

    # SAME: OH = H*s ; pT = floor(max(0,(H-1)*s+K-OH)/2)  (consistente con conv2d SAME / TF)
    {
      my ($OH,$OW) = ($H*$s, $W*$s);
      my $nH = max(0, ($H-1)*$s + $K - $OH); my $nW = max(0, ($W-1)*$s + $K - $OW);
      my $Y = eval { $X->conv2d_transpose($Wt, stride=>[$s,$s], padding=>'SAME') };
      $Y ? check("SAME $tag", $Y, tconv_ref(\@x,$H,$W,$Co,\@w,$K,$Ci,$s,$OH,$OW,int($nH/2),int($nW/2)), [1,$OH,$OW,$Ci])
         : fail("SAME $tag: murió: $@");
    }
}}}}

# bias + activaciones (VALID, K=3, s=2): y = act(tconv + b)
{
    my ($K,$s,$Co,$Ci) = (3,2,3,5);
    my @x = map { 2*rand() - 1 }     1..$H*$W*$Co;
    my @w = map { 0.4*rand() - 0.2 } 1..$K*$K*$Co*$Ci;
    my @b = map { 0.5*rand() - 0.25 } 1..$Ci;
    my ($OH,$OW) = (($H-1)*$s+$K, ($W-1)*$s+$K);
    my $lin = tconv_ref(\@x,$H,$W,$Co,\@w,$K,$Ci,$s,$OH,$OW,0,0);
    $lin->[$_] += $b[$_ % $Ci] for 0..$#$lin;
    my %ACT = (
        none    => sub { $_[0] },
        relu    => sub { $_[0] > 0 ? $_[0] : 0 },
        leaky   => sub { $_[0] > 0 ? $_[0] : 0.1*$_[0] },
        sigmoid => sub { 1/(1+exp(-$_[0])) },
        tanh    => sub { my $e = exp(2*$_[0]); ($e-1)/($e+1) },
    );
    my $X  = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([1,$H,$W,$Co]);
    my $Wt = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$Co,$Ci]);
    my $B  = AI::Telar::Tensor->from_array([@b],$ctx)->reshape([$Ci]);
    for my $a (sort keys %ACT) {
        my @ref = map { $ACT{$a}->($_) } @$lin;
        my $Y = eval { $X->conv2d_transpose($Wt, stride=>[$s,$s], padding=>'VALID',
                                            bias=>$B, activation=>$a, alpha=>0.1) };
        $Y ? check("bias+$a K=3 s=2", $Y, \@ref, [1,$OH,$OW,$Ci])
           : fail("bias+$a: murió: $@");
    }
}

# Consistencia: conv2d_transpose SAME == dX de conv2d SAME (mismo W con in/out intercambiados)
# conv2d W [K,K,a,b] (a->b) ; su dX va b->a ; en convención [K,K,in,out] eso es W con ejes 2<->3
for my $K (3,4) { for my $s (1,2) {
    my ($Hx,$Wx,$a,$b) = (6,4,3,5);
    my @xin = map { 2*rand()-1 } 1..$Hx*$Wx*$a;
    my @w   = map { 0.2*rand()-0.1 } 1..$K*$K*$a*$b;
    my $X  = AI::Telar::Tensor->from_array([@xin],$ctx)->reshape([1,$Hx,$Wx,$a]);
    my $Wc = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$a,$b]);
    my $Y  = $X->conv2d($Wc, stride=>[$s,$s], padding=>'SAME');
    my $sh = $Y->shape;
    my @dy = map { 2*rand()-1 } 1..($sh->[1]*$sh->[2]*$b);
    my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape($sh);
    my ($dX) = $X->conv2d_backward($Wc, $dY, stride=>[$s,$s], padding=>'SAME');
    my @ws; for my $ky (0..$K-1) { for my $kx (0..$K-1) { for my $o (0..$b-1) { for my $i (0..$a-1) {
        push @ws, $w[(($ky*$K+$kx)*$a+$i)*$b+$o] }}}}
    my $Wt = AI::Telar::Tensor->from_array([@ws],$ctx)->reshape([$K,$K,$b,$a]);
    my $T  = $dY->conv2d_transpose($Wt, stride=>[$s,$s], padding=>'SAME');
    SKIP: {
        skip "H no divisible por stride: dX y transpuesta difieren en forma por definición", 2
            if $Hx % $s || $Wx % $s;
        check("transpuesta SAME == dX conv2d (K=$K s=$s)", $T, $dX->to_array_flat, [1,$Hx,$Wx,$a]);
    }
}}

# fase 2: ruta de buffers (pendiente, sin arreglos Perl) y batch N=2
{
    my ($N,$K,$s,$Cx,$Cy) = (2,3,2,3,4);
    my @x = map { 2*rand()-1 } 1..$N*$H*$W*$Cx;
    my @w = map { 0.2*rand()-0.1 } 1..$K*$K*$Cx*$Cy;
    my $X  = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([$N,$H,$W,$Cx]);
    my $Wt = AI::Telar::Tensor->from_array([@w],$ctx)->reshape([$K,$K,$Cx,$Cy]);
    my $Y  = $X->conv2d_transpose($Wt, stride=>[$s,$s], padding=>'VALID');
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($Y->{_native_tensor}), 'conv2d_transpose sobre buffers -> pendiente') }
    my ($OH,$OW) = (($H-1)*$s+$K, ($W-1)*$s+$K);
    my $per = $H*$W*$Cx; my @ref;
    for my $n (0..$N-1) { push @ref, @{ tconv_ref([ @x[$n*$per .. ($n+1)*$per-1] ],$H,$W,$Cx,\@w,$K,$Cy,$s,$OH,$OW,0,0) } }
    check("VALID N=$N K=$K s=$s", $Y, \@ref, [$N,$OH,$OW,$Cy]);
}

done_testing();
