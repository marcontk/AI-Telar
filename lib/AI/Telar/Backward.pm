package AI::Telar::Backward;
# Backward de referencia en Perl puro (host), fase A del diseño (docs/DISENO-backward-grafo.md).
# - Sin Metal: arreglos planos NHWC y shapes como arrayref.
# - Semántica igual a los kernels del forward (SAME regla TF: pT = floor(pad/2); IN con varianza sesgada).
# - Es el oráculo contra el que se comparan los kernels GPU de la fase C.
use strict; use warnings;
use List::Util qw(max);

sub _numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }

# padding (pT,pL) de una conv directa: entrada H -> salida OH
sub conv_pads {
    my ($pad, $H, $W, $OH, $OW, $sH, $sW, $KH, $KW) = @_;
    if (!ref $pad) {
        my $p = uc($pad // 'VALID');
        return (0, 0) if $p eq 'VALID';
        die "conv_pads: padding '$pad' desconocido" unless $p eq 'SAME';
        return (int(max(0, ($OH-1)*$sH + $KH - $H)/2), int(max(0, ($OW-1)*$sW + $KW - $W)/2));
    }
    my @p = @$pad;
    return @p == 2 ? @p[0,1] : @p[0,1];
}

# padding (pT,pL) de una transpuesta: entrada H -> salida OH = H*s (SAME)
sub deconv_pads {
    my ($pad, $H, $W, $OH, $OW, $sH, $sW, $KH, $KW) = @_;
    if (!ref $pad) {
        my $p = uc($pad // 'SAME');
        return (0, 0) if $p eq 'VALID';
        die "deconv_pads: padding '$pad' desconocido" unless $p eq 'SAME';
        return (int(max(0, ($H-1)*$sH + $KH - $OH)/2), int(max(0, ($W-1)*$sW + $KW - $OW)/2));
    }
    my @p = @$pad;
    return @p[0,1];
}

# y[n,oh,ow,co] = b[co] + sum x[n, oh*s+ky-pT, ow*s+kx-pL, ci] * w[ky,kx,ci,co]
# devuelve (dx, dw, db)
sub conv2d_bwd {
    my ($x, $xs, $w, $ws, $dy, $ys, $stride, $pad, $dil) = @_;
    my ($dH,$dW) = @{ $dil // [1,1] };                 # dilatación
    my ($N,$H,$W,$C)        = @$xs;
    my ($KH,$KW,$CI,$CO)    = @$ws;
    my (undef,$OH,$OW,$CO2) = @$ys;
    die "conv2d_bwd: Cin $CI != $C"  unless $CI == $C;
    die "conv2d_bwd: Cout $CO != $CO2" unless $CO == $CO2;
    my ($sH,$sW) = @{ $stride // [1,1] };
    my ($pT,$pL) = conv_pads($pad, $H,$W,$OH,$OW,$sH,$sW,($KH-1)*$dH+1,($KW-1)*$dW+1);

    my @dx = (0) x ($N*$H*$W*$C);
    my @dw = (0) x ($KH*$KW*$CI*$CO);
    my @db = (0) x $CO;
    for my $n (0..$N-1) { for my $oh (0..$OH-1) { for my $ow (0..$OW-1) {
        my $yo = (($n*$OH+$oh)*$OW+$ow)*$CO;
        my @g = @{$dy}[$yo .. $yo+$CO-1];
        $db[$_] += $g[$_] for 0..$CO-1;
        for my $ky (0..$KH-1) { my $ih = $oh*$sH + $ky*$dH - $pT; next if $ih < 0 || $ih >= $H;
          for my $kx (0..$KW-1) { my $iw = $ow*$sW + $kx*$dW - $pL; next if $iw < 0 || $iw >= $W;
            my $xo = (($n*$H+$ih)*$W+$iw)*$C;
            for my $ci (0..$C-1) {
                my $wo = (($ky*$KW+$kx)*$CI+$ci)*$CO;
                my $xv = $x->[$xo+$ci];
                my $acc = 0;
                for my $co (0..$CO-1) {
                    $acc        += $g[$co] * $w->[$wo+$co];
                    $dw[$wo+$co] += $xv * $g[$co];
                }
                $dx[$xo+$ci] += $acc;
            }}}
    }}}
    return (\@dx, \@dw, \@db);
}

# transpuesta: y[n, i*s+ky-pT, j*s+kx-pL, co] += x[n,i,j,ci] * w[ky,kx,ci,co]   (w [KH,KW,in,out])
sub deconv2d_bwd {
    my ($x, $xs, $w, $ws, $dy, $ys, $stride, $pad) = @_;
    my ($N,$H,$W,$C)        = @$xs;
    my ($KH,$KW,$CI,$CO)    = @$ws;
    my (undef,$OH,$OW,$CO2) = @$ys;
    die "deconv2d_bwd: in $CI != $C"   unless $CI == $C;
    die "deconv2d_bwd: out $CO != $CO2" unless $CO == $CO2;
    my ($sH,$sW) = @{ $stride // [2,2] };
    my ($pT,$pL) = deconv_pads($pad, $H,$W,$OH,$OW,$sH,$sW,$KH,$KW);

    my @dx = (0) x ($N*$H*$W*$C);
    my @dw = (0) x ($KH*$KW*$CI*$CO);
    my @db = (0) x $CO;
    for my $n (0..$N-1) { for my $oh (0..$OH-1) { for my $ow (0..$OW-1) {
        my $yo = (($n*$OH+$oh)*$OW+$ow)*$CO;
        $db[$_] += $dy->[$yo+$_] for 0..$CO-1;
    }}}
    for my $n (0..$N-1) { for my $i (0..$H-1) { for my $j (0..$W-1) {
        my $xo = (($n*$H+$i)*$W+$j)*$C;
        for my $ky (0..$KH-1) { my $oh = $i*$sH + $ky - $pT; next if $oh < 0 || $oh >= $OH;
          for my $kx (0..$KW-1) { my $ow = $j*$sW + $kx - $pL; next if $ow < 0 || $ow >= $OW;
            my $yo = (($n*$OH+$oh)*$OW+$ow)*$CO;
            for my $ci (0..$C-1) {
                my $wo = (($ky*$KW+$kx)*$CI+$ci)*$CO;
                my $xv = $x->[$xo+$ci];
                my $acc = 0;
                for my $co (0..$CO-1) {
                    my $g = $dy->[$yo+$co];
                    $acc         += $g * $w->[$wo+$co];
                    $dw[$wo+$co] += $xv * $g;
                }
                $dx[$xo+$ci] += $acc;
            }}}
    }}}
    return (\@dx, \@dw, \@db);
}

# y = gamma * (x-mu)/sqrt(var+eps) + beta, por (n,c) sobre H*W; var sesgada (igual que in_stats)
# devuelve (dx, dgamma, dbeta)
sub instance_norm_bwd {
    my ($x, $xs, $dy, $gamma, $eps) = @_;
    my ($N,$H,$W,$C) = @$xs;
    my $M = $H*$W;
    $eps //= 1e-5;
    my @dx = (0) x ($N*$M*$C);
    my @dg = (0) x $C;
    my @dbt = (0) x $C;
    for my $n (0..$N-1) { for my $c (0..$C-1) {
        my @idx = map { ($n*$M + $_)*$C + $c } 0..$M-1;
        my $mu = 0; $mu += $x->[$_] for @idx; $mu /= $M;
        my $var = 0; $var += ($x->[$_]-$mu)**2 for @idx; $var /= $M;
        my $inv = 1/sqrt($var + $eps);
        my $g = ref $gamma ? $gamma->[$c] : ($gamma // 1);
        my ($s1, $s2) = (0, 0);           # mean(dxh), mean(dxh*xh)
        for my $k (@idx) {
            my $xh = ($x->[$k]-$mu)*$inv;
            $dg[$c]  += $dy->[$k]*$xh;
            $dbt[$c] += $dy->[$k];
            my $dxh = $dy->[$k]*$g;
            $s1 += $dxh; $s2 += $dxh*$xh;
        }
        $s1 /= $M; $s2 /= $M;
        for my $k (@idx) {
            my $xh = ($x->[$k]-$mu)*$inv;
            $dx[$k] = $inv * ($dy->[$k]*$g - $s1 - $xh*$s2);
        }
    }}
    return (\@dx, \@dg, \@dbt);
}

# activaciones: gradiente a partir de la SALIDA y
sub relu_bwd    { my ($d,$y) = @_; [ map { $y->[$_] > 0 ? $d->[$_] : 0 } 0..$#$d ] }
sub sigmoid_bwd { my ($d,$y) = @_; [ map { $d->[$_] * $y->[$_] * (1 - $y->[$_]) } 0..$#$d ] }
sub tanh_bwd    { my ($d,$y) = @_; [ map { $d->[$_] * (1 - $y->[$_]**2) } 0..$#$d ] }

# upsample2x nearest (NHWC) y su adjunto (suma de bloques 2x2)
sub upsample2x {
    my ($x, $xs) = @_;
    my ($N,$H,$W,$C) = @$xs;
    my @y;
    for my $n (0..$N-1) { for my $oh (0..2*$H-1) { for my $ow (0..2*$W-1) {
        my $xo = (($n*$H+int($oh/2))*$W+int($ow/2))*$C;
        push @y, @{$x}[$xo .. $xo+$C-1];
    }}}
    return (\@y, [$N,2*$H,2*$W,$C]);
}
sub upsample2x_bwd {
    my ($dy, $xs) = @_;
    my ($N,$H,$W,$C) = @$xs;
    my @dx = (0) x ($N*$H*$W*$C);
    for my $n (0..$N-1) { for my $oh (0..2*$H-1) { for my $ow (0..2*$W-1) {
        my $yo = (($n*2*$H+$oh)*2*$W+$ow)*$C;
        my $xo = (($n*$H+int($oh/2))*$W+int($ow/2))*$C;
        $dx[$xo+$_] += $dy->[$yo+$_] for 0..$C-1;
    }}}
    return \@dx;
}

# ventana desplazada con ceros (NHWC): Y[n,oy,ox,c] = X[n, oy+top, ox+left, c], 0 fuera de X. top/left < 0 rellenan,
# > 0 recortan; el adjunto es pad_crop2d con (-top, -left) y el tamaño de X.
sub pad_crop2d {
    my ($x, $xs, $top, $left, $OH, $OW) = @_;
    my ($N,$H,$W,$C) = @$xs;
    my @y = (0) x ($N*$OH*$OW*$C);
    for my $n (0..$N-1) { for my $oy (0..$OH-1) { my $iy = $oy + $top; next if $iy < 0 || $iy >= $H;
        for my $ox (0..$OW-1) { my $ix = $ox + $left; next if $ix < 0 || $ix >= $W;
            my ($yo, $xo) = ((($n*$OH+$oy)*$OW+$ox)*$C, (($n*$H+$iy)*$W+$ix)*$C);
            @y[$yo .. $yo+$C-1] = @{$x}[$xo .. $xo+$C-1];
    }}}
    return (\@y, [$N,$OH,$OW,$C]);
}

# concat por canales: parte dY en (dA, dB)
sub concat_ch_bwd {
    my ($dy, $sa, $sb) = @_;
    my ($N,$H,$W,$CA) = @$sa;
    my $CB = $sb->[3];
    my $CT = $CA + $CB;
    my (@da, @db);
    for my $p (0..$N*$H*$W-1) {
        push @da, @{$dy}[$p*$CT       .. $p*$CT+$CA-1];
        push @db, @{$dy}[$p*$CT+$CA   .. $p*$CT+$CT-1];
    }
    return (\@da, \@db);
}

# suma por canal (último eje): gradiente de un bias [C] sumado por broadcast
sub sum_channels {
    my ($d, $C) = @_;
    my @s = (0) x $C;
    $s[$_ % $C] += $d->[$_] for 0..$#$d;
    return \@s;
}

# MSE con máscara M [N,H,W,1] (broadcast a los C canales de P):
#   L = sum M*(P-T)^2 / den,  den = max(C*sum M, eps),  dP = 2*M*(P-T)/den
sub mse_mask {
    my ($P, $T, $M, $ps, $eps) = @_;
    $eps //= 1e-8;
    my $C = $ps->[3];
    my $np = _numel($ps);
    die "mse_mask: P y T de distinto tamaño" unless @$P == $np && @$T == $np;
    die "mse_mask: M debe ser [N,H,W,1]"     unless @$M * $C == $np;
    my $sm = 0; $sm += $_ for @$M;
    my $den = max($C*$sm, $eps);
    my ($L, @dP) = (0);
    for my $k (0..$np-1) {
        my $m = $M->[int($k/$C)];
        my $e = $P->[$k] - $T->[$k];
        $L += $m*$e*$e;
        push @dP, 2*$m*$e/$den;
    }
    return ($L/$den, \@dP);
}


# Pérdida combinada de MXNet (baseline_direct_mask_mse_b0p1), NHWC, M [N,H,W,1]:
#   L = Σ M e² / D0  +  β·( Σ_{x<W-1} M(x) (Δx e)² / Dx  +  Σ_{y<H-1} M(y) (Δy e)² / Dy )
#   e = P - T;  Δx e = e(x+1) - e(x);  D0 = max(1, C·ΣM), Dx = max(1, C·Σ_{x<W-1} M), Dy = max(1, C·Σ_{y<H-1} M)
# devuelve (L, dP)
sub masked_combined_loss {
    my ($P, $T, $M, $ps, $beta) = @_;
    my ($N,$H,$W,$C) = @$ps;
    $beta //= 0.1;
    my ($s0, $sx, $sy) = (0, 0, 0);
    for my $n (0..$N-1) { for my $y (0..$H-1) { for my $x (0..$W-1) {
        my $m = $M->[($n*$H + $y)*$W + $x];
        $s0 += $m; $sx += $m if $x < $W-1; $sy += $m if $y < $H-1;
    }}}
    my $D0 = max(1, $C*$s0); my $Dx = max(1, $C*$sx); my $Dy = max(1, $C*$sy);
    my $idx = sub { my ($n,$y,$x,$c) = @_; (($n*$H + $y)*$W + $x)*$C + $c };
    my @e  = map { $P->[$_] - $T->[$_] } 0..$#$P;
    my @dP = (0) x @e;
    my $L = 0;
    for my $n (0..$N-1) { for my $y (0..$H-1) { for my $x (0..$W-1) {
        my $m = $M->[($n*$H + $y)*$W + $x];
        for my $c (0..$C-1) {
            my $i = $idx->($n,$y,$x,$c);
            $L += $m * $e[$i]**2 / $D0;
            $dP[$i] += 2 * $m * $e[$i] / $D0;
            if ($x < $W-1) {
                my $j = $idx->($n,$y,$x+1,$c); my $d = $e[$j] - $e[$i];
                $L += $beta * $m * $d*$d / $Dx;
                $dP[$j] += $beta * 2 * $m * $d / $Dx;
                $dP[$i] -= $beta * 2 * $m * $d / $Dx;
            }
            if ($y < $H-1) {
                my $j = $idx->($n,$y+1,$x,$c); my $d = $e[$j] - $e[$i];
                $L += $beta * $m * $d*$d / $Dy;
                $dP[$j] += $beta * 2 * $m * $d / $Dy;
                $dP[$i] -= $beta * 2 * $m * $d / $Dy;
            }
        }
    }}}
    return ($L, \@dP);
}

# normalización L2 por píxel sobre canales: y = v / r, r = sqrt(Σ v² + eps)
sub l2norm_ch {
    my ($v, $C, $eps) = @_;
    my @y;
    for (my $o = 0; $o < @$v; $o += $C) {
        my $s = $eps // 1e-8; $s += $v->[$o+$_]**2 for 0..$C-1;
        my $r = sqrt($s);
        push @y, map { $v->[$o+$_] / $r } 0..$C-1;
    }
    return \@y;
}
# dv = (g - y·(y·g)) / r
sub l2norm_ch_bwd {
    my ($v, $g, $C, $eps) = @_;
    my @dv;
    for (my $o = 0; $o < @$v; $o += $C) {
        my $s = $eps // 1e-8; $s += $v->[$o+$_]**2 for 0..$C-1;
        my $r = sqrt($s);
        my $yg = 0; $yg += $v->[$o+$_]/$r * $g->[$o+$_] for 0..$C-1;
        push @dv, map { ($g->[$o+$_] - $v->[$o+$_]/$r * $yg) / $r } 0..$C-1;
    }
    return \@dv;
}

# ---- Pooling 2D (max / average), NHWC ----
# Geometría: (OH, OW, pT, pL) para padding 'VALID' | 'SAME' (regla TF: pT = floor(total/2)) | [t,l,b,r]
sub pool_geom {
    my ($pad, $H, $W, $kh, $kw, $sh, $sw) = @_;
    require POSIX;                                     # floor, no int(): (2-3)/2 debe dar -1, no 0
    if (ref $pad) {
        my ($t, $l, $b, $r) = @$pad;
        return (POSIX::floor(($H+$t+$b-$kh)/$sh) + 1, POSIX::floor(($W+$l+$r-$kw)/$sw) + 1, $t, $l);
    }
    my $p = uc($pad // 'VALID');
    return (POSIX::floor(($H-$kh)/$sh) + 1, POSIX::floor(($W-$kw)/$sw) + 1, 0, 0) if $p eq 'VALID';
    die "pool_geom: padding '$pad' desconocido" unless $p eq 'SAME';
    my ($OH, $OW) = (int(($H+$sh-1)/$sh), int(($W+$sw-1)/$sw));
    return ($OH, $OW, int(max(0, ($OH-1)*$sh + $kh - $H)/2), int(max(0, ($OW-1)*$sw + $kw - $W)/2));
}

# ventanas: lista de [oh, ow, [posiciones válidas (h,w)]] — el relleno no participa
sub _pool_windows {
    my ($H, $W, $OH, $OW, $kh, $kw, $sh, $sw, $pT, $pL) = @_;
    my @win;
    for my $oh (0..$OH-1) { for my $ow (0..$OW-1) {
        my @pos;
        for my $ky (0..$kh-1) { my $h = $oh*$sh + $ky - $pT; next if $h < 0 || $h >= $H;
            for my $kx (0..$kw-1) { my $w = $ow*$sw + $kx - $pL; next if $w < 0 || $w >= $W; push @pos, [$h, $w] } }
        push @win, [ $oh, $ow, \@pos ];
    } }
    return \@win;
}

# forward: devuelve (y, [N,OH,OW,C]). mode 'max' | 'avg'; incl = el relleno cuenta en el promedio
sub pool2d {
    my ($x, $xs, $mode, $k, $s, $pad, $incl) = @_;
    my ($N, $H, $W, $C) = @$xs; my ($kh, $kw) = @$k; my ($sh, $sw) = @$s;
    my ($OH, $OW, $pT, $pL) = pool_geom($pad, $H, $W, $kh, $kw, $sh, $sw);
    my $win = _pool_windows($H, $W, $OH, $OW, $kh, $kw, $sh, $sw, $pT, $pL);
    my @y;
    for my $n (0..$N-1) { for my $wd (@$win) { my $pos = $wd->[2];
        for my $c (0..$C-1) {
            my @v = map { $x->[(($n*$H + $_->[0])*$W + $_->[1])*$C + $c] } @$pos;
            if ($mode eq 'max') { push @y, @v ? max(@v) : 0 }
            else { my $sum = 0; $sum += $_ for @v; push @y, $sum / ($incl ? $kh*$kw : (@v || 1)) }
        }
    } }
    return (\@y, [ $N, $OH, $OW, $C ]);
}

# backward: dX. En max el gradiente va al primer máximo de la ventana (orden fila a fila), igual que la GPU
sub pool2d_bwd {
    my ($x, $xs, $dy, $mode, $k, $s, $pad, $incl) = @_;
    my ($N, $H, $W, $C) = @$xs; my ($kh, $kw) = @$k; my ($sh, $sw) = @$s;
    my ($OH, $OW, $pT, $pL) = pool_geom($pad, $H, $W, $kh, $kw, $sh, $sw);
    my $win = _pool_windows($H, $W, $OH, $OW, $kh, $kw, $sh, $sw, $pT, $pL);
    my @dx = (0) x ($N*$H*$W*$C);
    for my $n (0..$N-1) { for my $wd (@$win) { my ($oh, $ow, $pos) = @$wd; next unless @$pos;
        for my $c (0..$C-1) {
            my $g = $dy->[(($n*$OH + $oh)*$OW + $ow)*$C + $c];
            my @ix = map { (($n*$H + $_->[0])*$W + $_->[1])*$C + $c } @$pos;
            if ($mode eq 'max') {
                my $b = $ix[0]; for (@ix) { $b = $_ if $x->[$_] > $x->[$b] }
                $dx[$b] += $g;
            } else {
                my $d = $g / ($incl ? $kh*$kw : scalar @ix);
                $dx[$_] += $d for @ix;
            }
        }
    } }
    return \@dx;
}

# ---- Softmax por el último eje y entropía cruzada ----
sub softmax_ch {
    my ($x, $K) = @_;
    my @y;
    for (my $o = 0; $o < @$x; $o += $K) {
        my @r = @{$x}[$o .. $o+$K-1]; my $m = max(@r);
        my @e = map { exp($_ - $m) } @r; my $s = 0; $s += $_ for @e;
        push @y, map { $_ / $s } @e;
    }
    return \@y;
}
sub softmax_ch_bwd {          # dX = Y ⊙ (G - Σ G·Y)
    my ($y, $g, $K) = @_;
    my @dx;
    for (my $o = 0; $o < @$y; $o += $K) {
        my $d = 0; $d += $g->[$o+$_] * $y->[$o+$_] for 0..$K-1;
        push @dx, map { $y->[$o+$_] * ($g->[$o+$_] - $d) } 0..$K-1;
    }
    return \@dx;
}
# logits z (R filas de K); t: sparse (R clases) o densa (R·K); m: pesos por fila (o undef).
# Pérdida = Σ m·CE / Σ m ; devuelve (pérdida, dz, accuracy)
sub softmax_ce {
    my ($z, $K, $t, $sparse, $m) = @_;
    my $R = @$z / $K;
    my $den = 0; $den += ($m ? $m->[$_] : 1) for 0..$R-1; $den = 1e-8 if $den < 1e-8;
    my ($L, $acc, @dz) = (0, 0);
    for my $r (0..$R-1) {
        my $w = $m ? $m->[$r] : 1;
        my @zr = @{$z}[$r*$K .. $r*$K+$K-1];
        my $mx = max(@zr); my ($am) = grep { $zr[$_] == $mx } 0..$K-1;
        my $s = 0; $s += exp($_ - $mx) for @zr; my $lse = $mx + log($s);
        my @tr = $sparse ? (map { $_ == int($t->[$r] + 0.5) ? 1 : 0 } 0..$K-1) : @{$t}[$r*$K .. $r*$K+$K-1];
        my $st = 0; $st += $_ for @tr;
        my ($ce, $cls) = (0, 0);
        for my $k (0..$K-1) { $ce += $tr[$k] * ($lse - $zr[$k]); $cls = $k if $tr[$k] > $tr[$cls] }
        $L += $w * $ce;
        $acc += $w if $am == $cls;
        push @dz, map { $w * (exp($zr[$_] - $lse) * $st - $tr[$_]) / $den } 0..$K-1;
    }
    return ($L / $den, \@dz, $acc / $den);
}

# ---- Dropout invertido: mismo hash PCG que el kernel Metal (máscara reproducible desde la semilla) ----
sub _pcg { use integer; my $v = $_[0] & 0xFFFFFFFF;
    my $st = ($v * 747796405 + 2891336453) & 0xFFFFFFFF;
    my $w  = (((($st >> (($st >> 28) + 4)) ^ $st) & 0xFFFFFFFF) * 277803737) & 0xFFFFFFFF;
    return (($w >> 22) ^ $w) & 0xFFFFFFFF }
# máscara de conservación (1/0) para n elementos
sub dropout_keep {
    my ($n, $p, $seed) = @_;
    my $hs = _pcg($seed);
    return [ map { my $u = (_pcg(($_ ^ $hs) & 0xFFFFFFFF) >> 8) / 16777216; $u >= $p ? 1 : 0 } 0..$n-1 ];
}
# y = x·keep/(1-p)   (también es el backward: dx = dy·keep/(1-p))
sub dropout {
    my ($x, $p, $seed) = @_;
    my $k = dropout_keep(scalar @$x, $p, $seed); my $sc = 1 / (1 - $p);
    return [ map { $k->[$_] ? $x->[$_] * $sc : 0 } 0..$#$x ];
}

# ---- BatchNorm por canal (último eje) sobre todas las filas ----
# forward: (y, stats [3C] = media, varianza sesgada, invstd); relu => aplica ReLU a la salida
sub batch_norm_fwd {
    my ($x, $C, $g, $b, $eps, $relu) = @_;
    my $R = @$x / $C;
    my (@mu, @var, @is);
    for my $c (0..$C-1) {
        my ($s, $q) = (0, 0);
        for my $r (0..$R-1) { $s += $x->[$r*$C + $c] }
        $mu[$c] = $s / $R;
        for my $r (0..$R-1) { $q += ($x->[$r*$C + $c] - $mu[$c])**2 }
        $var[$c] = $q / $R; $is[$c] = 1 / sqrt($var[$c] + $eps);
    }
    my @y = map { my $c = $_ % $C; my $v = ($x->[$_] - $mu[$c]) * $is[$c] * $g->[$c] + $b->[$c]; ($relu && $v < 0) ? 0 : $v } 0..$#$x;
    return (\@y, [ @mu, @var, @is ]);
}
# backward: (dx, dgamma, dbeta). yr: salida con ReLU fusionada (o undef)
sub batch_norm_bwd {
    my ($x, $dy, $C, $g, $st, $yr) = @_;
    my $R = @$x / $C;
    my @gv = map { ($yr && $yr->[$_] <= 0) ? 0 : $dy->[$_] } 0..$#$dy;
    my (@dg, @db) = ();
    @dg = (0) x $C; @db = (0) x $C;
    for my $i (0..$#$x) { my $c = $i % $C; my $xh = ($x->[$i] - $st->[$c]) * $st->[2*$C + $c]; $db[$c] += $gv[$i]; $dg[$c] += $gv[$i] * $xh }
    my @dx = map { my $c = $_ % $C; my $xh = ($x->[$_] - $st->[$c]) * $st->[2*$C + $c];
                   $g->[$c] * $st->[2*$C + $c] * ($gv[$_] - $db[$c]/$R - $xh*$dg[$c]/$R) } 0..$#$x;
    return (\@dx, \@dg, \@db);
}

1;
