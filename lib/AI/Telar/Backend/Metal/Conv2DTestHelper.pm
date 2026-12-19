package AI::Telar::Backend::Metal::Conv2DTestHelper;
use strict;
use warnings;
use Exporter 'import';
our @EXPORT_OK = qw(conv2d_ref compare_gpu_vs_ref);

use List::Util qw(max);
use Scalar::Util qw(blessed);

# --- Utils: sacar shape y array plano/4D de tus objetos Tensor o AVs ---
sub _shape4d {
  my ($x) = @_;
  if (blessed($x) && $x->can('shape')) {
    my $s = $x->shape;
    die "Esperaba 4D NHWC" unless @$s == 4;
    return @$s;
  } else {
    # AV ref -> detectar dims [N][H][W][C]
    my $N = scalar(@$x);
    my $H = $N ? scalar(@{$x->[0]}) : 0;
    my $W = $H ? scalar(@{$x->[0][0]}) : 0;
    my $C = $W ? scalar(@{$x->[0][0][0]}) : 0;
    return ($N,$H,$W,$C);
  }
}

sub _as_nhwc_array {
  my ($x) = @_;
  if (blessed($x) && $x->can('to_array')) {
    return $x->to_array; # ya viene como [N][H][W][C]
  } else {
    return $x; # ya es AV
  }
}

sub _as_khwc_array {
  my ($k) = @_;
  if (blessed($k) && $k->can('to_array')) {
    return $k->to_array; # [KH][KW][Cin][Cout]
  } else {
    return $k;
  }
}

# --- CPU ref: conv2d NHWC x [KH,KW,Cin,Cout], con SAME/VALID/pad explícito, bias y ReLU opcional ---
sub conv2d_ref {
  my ($x, $k, %opt) = @_;

  my ($N,$H,$W,$C) = _shape4d($x);
  die "N debe ser 1 (NHWC)" if $N != 1;

  my $xa = _as_nhwc_array($x);
  my $ka = _as_khwc_array($k);

  # Kernel dims
  my $KH = scalar(@$ka);
  my $KW = $KH ? scalar(@{$ka->[0]}) : 0;
  my $Cin = ($KH && $KW) ? scalar(@{$ka->[0][0]}) : 0;
  my $Cout = ($KH && $KW && $Cin) ? scalar(@{$ka->[0][0][0]}) : 0;

  die "Cin mismatch" unless $Cin == $C;

  my $stride = $opt{stride} // [1,1];
  my ($sH,$sW) = @$stride;

  # Padding
  my ($pT,$pL,$pB,$pR) = (0,0,0,0);
  if (defined $opt{padding}) {
    if (!ref($opt{padding}) && uc($opt{padding}) eq 'SAME') {
      # SAME: calcular OH/OW y padAlong
      my $OH = int( ($H + $sH - 1) / $sH ); # ceil(H/sH)
      my $OW = int( ($W + $sW - 1) / $sW ); # ceil(W/sW)
      my $padAlongH = max(($OH-1)*$sH + $KH - $H, 0);
      my $padAlongW = max(($OW-1)*$sW + $KW - $W, 0);
      $pT = int($padAlongH/2);
      $pB = $padAlongH - $pT;
      $pL = int($padAlongW/2);
      $pR = $padAlongW - $pL;
    } elsif (ref($opt{padding}) eq 'ARRAY') {
      ($pT,$pL,$pB,$pR) = @{$opt{padding}};
    }
  }

  # Out dims
  my ($OH,$OW);
  if (defined $opt{padding} && !ref($opt{padding}) && uc($opt{padding}) eq 'SAME') {
    $OH = int( ($H + $sH - 1) / $sH );
    $OW = int( ($W + $sW - 1) / $sW );
  } elsif ($pT || $pL || $pB || $pR) {
    $OH = int( ($H - $KH + $pT + $pB) / $sH ) + 1;
    $OW = int( ($W - $KW + $pL + $pR) / $sW ) + 1;
  } else {
    # VALID
    $OH = int( ($H - $KH) / $sH ) + 1;
    $OW = int( ($W - $KW) / $sW ) + 1;
  }
  die "OH/OW <= 0" if $OH <= 0 || $OW <= 0;

  # bias
  my $bias;
  if (defined $opt{bias}) {
    if (blessed($opt{bias}) && $opt{bias}->can('to_array')) {
      my $arr = $opt{bias}->to_array;
      $bias = [ map { 0+$_ } @$arr ];
    } else {
      $bias = [ map { 0+$_ } @{$opt{bias}} ];
    }
    die "bias len != Cout" unless @$bias == $Cout;
  }

  my $use_relu = $opt{relu} ? 1 : 0;

  # Salida [1][OH][OW][Cout]
  my @outN;
  my @outH;
  for my $oh (0..$OH-1) {
    my @rowW;
    for my $ow (0..$OW-1) {
      my @vecC;
      for my $oc (0..$Cout-1) {
        my $acc = (defined $bias) ? $bias->[$oc] : 0.0;
        my $in_y0 = $oh*$sH - $pT;
        my $in_x0 = $ow*$sW - $pL;

        for my $kh (0..$KH-1) {
          my $ih = $in_y0 + $kh;
          for my $kw (0..$KW-1) {
            my $iw = $in_x0 + $kw;
            next if ($ih < 0 || $ih >= $H || $iw < 0 || $iw >= $W); # zero-pad
            for my $ic (0..$Cin-1) {
              $acc += $xa->[0][$ih][$iw][$ic] * $ka->[$kh][$kw][$ic][$oc];
            }
          }
        }
        $acc = 0.0 if ($use_relu && $acc < 0.0);
        push @vecC, $acc+0.0;
      }
      push @rowW, \@vecC;
    }
    push @outH, \@rowW;
  }
  push @outN, \@outH;

  return \@outN, [1,$OH,$OW,$Cout];
}

# --- Comparador GPU vs ref ---
sub compare_gpu_vs_ref {
  my ($x, $k, %opt) = @_;
  die "Se espera Tensor para GPU: x" unless (blessed($x) && $x->can('conv2d'));
  my ($ref, $shape_ref) = conv2d_ref($x, $k, %opt);

  my $gpu = $x->conv2d($k, %opt); # usa tu wrapper
  my $arr = $gpu->to_array;
  my $s   = $gpu->shape;

  my $ok = _almost_equal_4d($arr, $ref, 1e-5);
  return ($ok, $s, $shape_ref, $arr, $ref);
}

sub _almost_equal_4d {
  my ($a,$b,$eps) = @_;
  my ($N,$H,$W,$C) = (scalar(@$a), scalar(@{$a->[0]}), scalar(@{$a->[0][0]}), scalar(@{$a->[0][0][0]}));
  for my $n (0..$N-1) {
    for my $h (0..$H-1) {
      for my $w (0..$W-1) {
        for my $c (0..$C-1) {
          my $da = 0.0 + $a->[$n][$h][$w][$c];
          my $db = 0.0 + $b->[$n][$h][$w][$c];
          return 0 if abs($da - $db) > $eps;
        }
      }
    }
  }
  return 1;
}

1;
