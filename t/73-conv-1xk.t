#!/usr/bin/env perl
# t/73-conv-1xk.t — conv2d con kernels rectangulares (1xK y Kx1): la base de Conv1D.
# Forward, dX y dW en GPU contra una referencia en Perl puro (NHWC, HWIO), con batch N > 1, stride y
# dilatación por eje, SAME / VALID, en las dos rutas: MPSGraph (conv_backend 1) y kernels propios (0;
# sin dilatación, que solo soporta MPSGraph). Además, ninguna llamada debe caer a la CPU.
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
my $M   = 'AI::Telar::Backend::XS';
my %RTOL = (y => 5e-4, dX => 2e-3, dW => 2e-4);

# salida y pads (regla SAME de TensorFlow) por eje, con dilatación
sub axis_geom {
    my ($n, $k, $s, $d, $pad) = @_;
    my $ke = ($k - 1) * $d + 1;
    if ($pad eq 'SAME') {
        my $o = int(($n + $s - 1) / $s);
        my $t = ($o - 1) * $s + $ke - $n; $t = 0 if $t < 0;
        return ($o, int($t / 2));
    }
    return (int(($n - $ke) / $s) + 1, 0);
}

# referencia: y, y (dX, dW) dado dY; índices NHWC / HWIO
sub ref_conv {
    my ($x, $w, $dy, $N, $H, $W, $Ci, $KH, $KW, $Co, $OH, $OW, $sH, $sW, $dH, $dW, $pT, $pL) = @_;
    my @y  = (0) x ($N * $OH * $OW * $Co);
    my @dx = (0) x ($N * $H * $W * $Ci);
    my @dw = (0) x ($KH * $KW * $Ci * $Co);
    for my $n (0 .. $N - 1) { for my $i (0 .. $OH - 1) { for my $j (0 .. $OW - 1) { for my $o (0 .. $Co - 1) {
        my $yi = (($n * $OH + $i) * $OW + $j) * $Co + $o;
        my $g  = $dy->[$yi];
        my $acc = 0;
        for my $ky (0 .. $KH - 1) { my $ii = $i * $sH + $ky * $dH - $pT; next if $ii < 0 || $ii >= $H;
          for my $kx (0 .. $KW - 1) { my $jj = $j * $sW + $kx * $dW - $pL; next if $jj < 0 || $jj >= $W;
            for my $c (0 .. $Ci - 1) {
                my $wi = (($ky * $KW + $kx) * $Ci + $c) * $Co + $o;
                my $xi = (($n * $H + $ii) * $W + $jj) * $Ci + $c;
                $acc     += $x->[$xi] * $w->[$wi];
                $dx[$xi] += $w->[$wi] * $g;
                $dw[$wi] += $x->[$xi] * $g;
            } } }
        $y[$yi] = $acc;
    } } } }
    return (\@y, \@dx, \@dw);
}

sub check {
    my ($name, $what, $t, $ref, $shape) = @_;
    return unless is_deeply($t->shape, $shape, "$name: $what forma");
    my $g   = $t->to_array_flat;
    my $err = max map { abs($g->[$_] - $ref->[$_]) } 0 .. $#$ref;
    my $tol = $RTOL{$what} * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: $what") or diag sprintf("max|GPU-ref| = %.3e  tol = %.1e", $err, $tol);
}

srand(73);
my $cb = $M->can('conv_backend');            # solo Metal: MPSGraph (1) o kernels propios (0)
my $orig = $cb ? $cb->() : undef;
for my $backend ($cb ? (1, 0) : (-1)) {      # -1: backend sin variantes (CPU)
    $cb->($backend) if $cb;
    $M->can('fallback_reset')->();
    for my $case (
        # [N, H, W, KH, KW] : 1xK (secuencias) y Kx1
        [1, 1, 17, 1, 1], [3, 1, 17, 1, 3], [2, 1, 32, 1, 5], [3, 1, 32, 1, 8], [2, 1, 9, 1, 9],
        [2, 16, 1, 4, 1],
    ) {
        my ($N, $H, $W, $KH, $KW) = @$case;
        for my $pad ('SAME', 'VALID') { for my $s (1, 2) { for my $d (1, 2) { for my $cc ([1, 1], [4, 8], [3, 5]) {
            next if $d > 1 && $backend == 0;                               # dilatación: solo MPSGraph
            my ($Ci, $Co) = @$cc;
            my ($sH, $sW, $dH, $dW) = $KH == 1 ? (1, $s, 1, $d) : ($s, 1, $d, 1);   # el eje largo lleva stride y dilatación
            my ($OH, $pT) = axis_geom($H, $KH, $sH, $dH, $pad);
            my ($OW, $pL) = axis_geom($W, $KW, $sW, $dW, $pad);
            next if $OH < 1 || $OW < 1;
            my @x  = map { 2 * rand() - 1 }     1 .. $N * $H * $W * $Ci;
            my @w  = map { 0.4 * rand() - 0.2 } 1 .. $KH * $KW * $Ci * $Co;
            my @dy = map { 2 * rand() - 1 }     1 .. $N * $OH * $OW * $Co;
            my ($yr, $dxr, $dwr) = ref_conv(\@x, \@w, \@dy, $N, $H, $W, $Ci, $KH, $KW, $Co, $OH, $OW, $sH, $sW, $dH, $dW, $pT, $pL);
            my $name = sprintf 'backend %d N=%d %dx%d k=%dx%d %-5s s=%d d=%d Ci=%d Co=%d', $backend, $N, $H, $W, $KH, $KW, $pad, $s, $d, $Ci, $Co;
            my %o  = (stride => [$sH, $sW], padding => $pad, dilation => [$dH, $dW]);
            my $X  = $TC->from_array([@x],  $ctx, [$N, $H, $W, $Ci]);
            my $Wt = $TC->from_array([@w],  $ctx, [$KH, $KW, $Ci, $Co]);
            my $dY = $TC->from_array([@dy], $ctx, [$N, $OH, $OW, $Co]);
            my $Y = eval { $X->conv2d($Wt, %o) };
            unless (defined $Y) { fail("$name: conv2d murió: $@"); next }
            check($name, 'y',  $Y, $yr, [$N, $OH, $OW, $Co]);
            my $dX = eval { $X->conv2d_backward_dx($Wt, $dY, %o) };
            unless (defined $dX) { fail("$name: dX murió: $@"); next }
            check($name, 'dX', $dX, $dxr, [$N, $H, $W, $Ci]);
            my $dWt = eval { $X->conv2d_backward_dw($Wt, $dY, %o) };
            unless (defined $dWt) { fail("$name: dW murió: $@"); next }
            check($name, 'dW', $dWt, $dwr, [$KH, $KW, $Ci, $Co]);
        } } } }
    }
    my $fb = $M->can('fallback_stats')->() // {};
    my @cpu = grep { /conv/ } sort keys %$fb;
    ok(!@cpu, "backend $backend: ninguna convolución cayó a la CPU") or diag(join ', ', map { "$_=$fb->{$_}" } @cpu);
}
$cb->($orig) if $cb;

done_testing;
