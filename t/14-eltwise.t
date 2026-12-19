#!/usr/bin/env perl
# t/14-eltwise.t
# Regresión ops elementwise y reducciones vs referencia en Perl puro.
#   binarias 4D (GPU): add sub mul div
#   unarias:            sqrt relu sigmoid tanh ; relu_backward
#   reducción:          sum (total)
#   matmul 2D:          race de readback (devolvía ceros)
# Formatos de textura: C = 1,2,3,4,5,8,13 ; H != W ; tolerancia relativa (float32).
use strict; use warnings;
use Test::More;
use List::Util qw(max sum);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my $RTOL = 1e-5;

# Compara elemento a elemento con tolerancia relativa por elemento: |g-r| <= RTOL*max(1,|r|)
sub cmp_vals {
    my ($name, $got, $ref) = @_;
    is(scalar(@$got), scalar(@$ref), "$name: tamaño") or return;
    my ($worst,$wi) = (0,0);
    for my $i (0..$#$ref) {
        my $e = abs($got->[$i]-$ref->[$i]) / max(1, abs $ref->[$i]);
        ($worst,$wi) = ($e,$i) if $e > $worst;
    }
    ok($worst <= $RTOL, "$name: valores")
        or diag sprintf("peor err rel=%.3e en i=%d got=%.9g ref=%.9g", $worst,$wi,$got->[$wi],$ref->[$wi]);
}
sub T { my ($a,$shape) = @_; AI::Telar::Tensor->from_array([@$a],$ctx)->reshape($shape) }

srand(20261118);
for my $hw ([3,3],[5,4],[16,9]) { my ($H,$W) = @$hw;
for my $C (1,2,3,4,5,8,13) {
    my $n = $H*$W*$C; my $shape = [1,$H,$W,$C];
    my $tag = sprintf "H=%d W=%d C=%d", $H,$W,$C;
    my @a  = map { 200*rand() - 100 } 1..$n;          # magnitudes ~100 (antes fallaban con tol absoluta)
    my @b  = map { 200*rand() - 100 } 1..$n;
    my @bz = map { my $v=$_; abs($v) < 0.5 ? 0.5 : $v } @b;   # divisor lejos de 0
    my @p  = map { 100*rand() } 1..$n;                # no negativos para sqrt
    my @s  = map { 8*rand() - 4 } 1..$n;              # rango útil para sigmoid/tanh
    my ($A,$B,$Bz,$P,$S) = map { T($_,$shape) } \@a,\@b,\@bz,\@p,\@s;

    cmp_vals("add $tag", $A->add($B)->to_array_flat, [ map { $a[$_]+$b[$_] } 0..$n-1 ]);
    cmp_vals("sub $tag", $A->sub($B)->to_array_flat, [ map { $a[$_]-$b[$_] } 0..$n-1 ]);
    cmp_vals("mul $tag", $A->mul($B)->to_array_flat, [ map { $a[$_]*$b[$_] } 0..$n-1 ]);
    cmp_vals("div $tag", $A->div($Bz)->to_array_flat,[ map { $a[$_]/$bz[$_] } 0..$n-1 ]);
    cmp_vals("sqrt $tag",    $P->sqrt->to_array_flat,    [ map { sqrt $_ } @p ]);
    cmp_vals("relu $tag",    $A->relu->to_array_flat,    [ map { $_ > 0 ? $_ : 0 } @a ]);
    cmp_vals("sigmoid $tag", $S->sigmoid->to_array_flat, [ map { 1/(1+exp(-$_)) } @s ]);
    cmp_vals("tanh $tag",    $S->tanh->to_array_flat,    [ map { my $e=exp(2*$_); ($e-1)/($e+1) } @s ]);
    cmp_vals("relu_backward $tag", $A->relu_backward($B)->to_array_flat,
             [ map { $a[$_] > 0 ? $b[$_] : 0 } 0..$n-1 ]);
    cmp_vals("sum $tag", [ $A->sum->to_array_flat->[0] ], [ sum(@a) ]);
}}

# matmul 2D: formas no cuadradas y K=1
for my $mkn ([2,2,2],[3,5,4],[7,1,3],[1,6,1],[16,9,5]) { my ($M,$K,$N) = @$mkn;
    my @a = map { 2*rand() - 1 } 1..$M*$K;
    my @b = map { 2*rand() - 1 } 1..$K*$N;
    my @c; for my $i (0..$M-1) { for my $j (0..$N-1) {
        push @c, sum map { $a[$i*$K+$_]*$b[$_*$N+$j] } 0..$K-1 } }
    my $Cg = T(\@a,[$M,$K])->matmul(T(\@b,[$K,$N]));
    is_deeply($Cg->shape, [$M,$N], "matmul ${M}x${K}*${K}x${N}: shape");
    cmp_vals("matmul ${M}x${K}*${K}x${N}", $Cg->to_array_flat, \@c);
}

done_testing();
