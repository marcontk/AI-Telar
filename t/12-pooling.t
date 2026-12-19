#!/usr/bin/env perl
# t/12-pooling.t
# Regresión pooling vs referencia en Perl puro (NHWC):
#   maxpool forward  VALID (GPU) y SAME (CPU fallback)
#   avgpool forward  VALID (GPU)
#   maxpool backward VALID (GPU; antes devolvía NULL por check de status async)
# Ventanas solapadas (pool 3 / stride 2) y no solapadas; C = 1,2,3,4,5,8; H != W.
#   avgpool forward  SAME (CPU): por defecto estilo TF (divide por válidos);
#                    count_include_pad=>1 estilo PyTorch (divide por pool*pool). Decidido 2026-11-19.
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my $RTOL = 1e-4;

sub geom {
    my ($H,$W,$p,$s,$pad) = @_;
    if ($pad eq 'SAME') {
        my ($OH,$OW) = (int(($H+$s-1)/$s), int(($W+$s-1)/$s));
        my $nH = max(0, ($OH-1)*$s + $p - $H); my $nW = max(0, ($OW-1)*$s + $p - $W);
        return ($OH,$OW, int($nH/2), int($nW/2));
    }
    return (int(($H-$p)/$s)+1, int(($W-$p)/$s)+1, 0, 0);
}

# Devuelve (y, argmax) ; argmax = índice plano en x del máximo (primer máximo)
sub pool_ref {
    my ($x,$H,$W,$C,$p,$s,$pad,$mode) = @_;
    my ($OH,$OW,$pT,$pL) = geom($H,$W,$p,$s,$pad);
    my (@y, @arg);
    for my $i (0..$OH-1) { for my $j (0..$OW-1) { for my $c (0..$C-1) {
        my ($best,$bi,$sum,$n) = (undef,-1,0,0);
        for my $ky (0..$p-1) { my $ii = $i*$s + $ky - $pT; next if $ii<0 || $ii>=$H;
          for my $kx (0..$p-1) { my $jj = $j*$s + $kx - $pL; next if $jj<0 || $jj>=$W;
            my $k = ($ii*$W+$jj)*$C+$c; my $v = $x->[$k];
            ($best,$bi) = ($v,$k) if !defined($best) || $v > $best;
            $sum += $v; $n++;
          }}
        push @y,   $mode eq 'max'    ? $best
                  : $mode eq 'avgpad' ? $sum/($p*$p)    # estilo PyTorch
                  :                        $sum/$n;         # estilo TF (válidos)
        push @arg, $bi;
    }}}
    return (\@y, \@arg, $OH, $OW);
}

sub cmp_vals {
    my ($name, $t, $ref, $shape) = @_;
    return unless is_deeply($t->shape4d, $shape, "$name: shape");
    my $g   = $t->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref->[$_]) } 0..$#$ref;
    my $tol = $RTOL * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: valores") or diag sprintf("max|got-ref|=%.3e tol=%.1e", $err, $tol);
}

srand(20261118);
my ($H,$W) = (7,6);
for my $ps ([2,2],[3,2],[2,1],[3,3]) { my ($p,$s) = @$ps;
for my $C (1,2,3,4,5,8) {
    my @x = map { rand() } 1..$H*$W*$C;   # floats aleatorios: sin empates en el máximo
    my $X = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([1,$H,$W,$C]);
    my $tag = sprintf "pool=%d s=%d C=%d", $p,$s,$C;

    # maxpool forward VALID y SAME
    for my $pad ('VALID','SAME') {
        my ($yr,undef,$OH,$OW) = pool_ref(\@x,$H,$W,$C,$p,$s,$pad,'max');
        my $Y = eval { $X->max_pool2d([$p,$p], stride=>[$s,$s], padding=>$pad) };
        $Y ? cmp_vals("maxpool $pad $tag", $Y, $yr, [1,$OH,$OW,$C])
           : fail("maxpool $pad $tag: murió: $@");
    }

    # avgpool forward VALID
    { my ($yr,undef,$OH,$OW) = pool_ref(\@x,$H,$W,$C,$p,$s,'VALID','avg');
      my $Y = eval { $X->avg_pool2d([$p,$p], stride=>[$s,$s], padding=>'VALID') };
      $Y ? cmp_vals("avgpool VALID $tag", $Y, $yr, [1,$OH,$OW,$C])
         : fail("avgpool VALID $tag: murió: $@"); }

    # avgpool forward SAME: estilo TF (defecto) y estilo PyTorch (count_include_pad)
    for my $m (['avg', 0, 'TF'], ['avgpad', 1, 'PyTorch']) {
      my ($mode, $cip, $sty) = @$m;
      my ($yr,undef,$OH,$OW) = pool_ref(\@x,$H,$W,$C,$p,$s,'SAME',$mode);
      my $Y = eval { $X->avg_pool2d([$p,$p], stride=>[$s,$s], padding=>'SAME', count_include_pad=>$cip) };
      $Y ? cmp_vals("avgpool SAME $sty $tag", $Y, $yr, [1,$OH,$OW,$C])
         : fail("avgpool SAME $sty $tag: murió: $@");
    }

    # maxpool backward VALID: dX[argmax] += dY (acumula si ventanas se solapan)
    { my (undef,$arg,$OH,$OW) = pool_ref(\@x,$H,$W,$C,$p,$s,'VALID','max');
      my @dy = map { 0.2*rand() - 0.1 } 1..$OH*$OW*$C;
      my @dx = (0) x ($H*$W*$C); $dx[$arg->[$_]] += $dy[$_] for 0..$#dy;
      my $dY = AI::Telar::Tensor->from_array([@dy],$ctx)->reshape([1,$OH,$OW,$C]);
      my $dX = eval { AI::Telar::Backend::tensor_class()->maxpool2d_backward(
                         ctx=>$ctx, dY=>$dY, X=>$X, pool=>[$p,$p], stride=>[$s,$s]) };
      $dX ? cmp_vals("maxpool bwd $tag", $dX, \@dx, [1,$H,$W,$C])
          : fail("maxpool bwd $tag: murió: $@"); }
}}

done_testing();
