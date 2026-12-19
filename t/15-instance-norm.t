#!/usr/bin/env perl
# t/15-instance-norm.t
# Regresión InstanceNorm (NHWC) vs referencia en Perl puro.
#   forward  : API Tensor ->instance_norm(gamma,beta,eps)  y  plana instancenorm_forward_gpu
#   backward : plana instancenorm_backward_gpu -> (dx, dgamma, dbeta), dx completo (no solo muestras)
# Normaliza por (n,c) sobre H*W, varianza sesgada. N = 1,2 ; C = 1,2,3,4,5,8,13 ; H != W.
use strict; use warnings;
use Test::More;
use List::Util qw(max sum);
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');

my $RTOL = 1e-4;
my $EPS  = 1e-5;

sub cmp_vals {
    my ($name, $got, $ref) = @_;
    is(scalar(@$got), scalar(@$ref), "$name: tamaño") or return;
    my $err = max map { abs($got->[$_]-$ref->[$_]) } 0..$#$ref;
    my $tol = $RTOL * max(1, map { abs } @$ref);
    ok($err <= $tol, "$name: valores") or diag sprintf("max|got-ref|=%.3e tol=%.1e", $err, $tol);
}

# Referencia: devuelve (y, dx, dgamma, dbeta)
sub in_ref {
    my ($x,$dy,$g,$b,$N,$H,$W,$C) = @_;
    my @y  = (0) x @$x; my @dx = (0) x @$x;
    my @dg = (0) x $C;  my @db = (0) x $C;
    my $M = $H*$W;
    for my $n (0..$N-1) { for my $c (0..$C-1) {
        my @idx = map { ($n*$M + $_)*$C + $c } 0..$M-1;
        my $m  = sum(map { $x->[$_] } @idx) / $M;
        my $v  = sum(map { ($x->[$_]-$m)**2 } @idx) / $M;
        my $is = 1/sqrt($v + $EPS);
        my @xh = map { ($x->[$_]-$m)*$is } @idx;
        $y[$idx[$_]] = $g->[$c]*$xh[$_] + $b->[$c] for 0..$M-1;
        my $mdy   = sum(map { $dy->[$_] } @idx) / $M;
        my $mdyxh = sum(map { $dy->[$idx[$_]]*$xh[$_] } 0..$M-1) / $M;
        $dx[$idx[$_]] = $g->[$c]*$is*($dy->[$idx[$_]] - $mdy - $xh[$_]*$mdyxh) for 0..$M-1;
        $db[$c] += $mdy*$M;
        $dg[$c] += $mdyxh*$M;
    }}
    return (\@y, \@dx, \@dg, \@db);
}

srand(20261118);
for my $nhw ([1,5,4],[2,5,4],[1,8,8]) { my ($N,$H,$W) = @$nhw;
for my $C (1,2,3,4,5,8,13) {
    my $tag = sprintf "N=%d H=%d W=%d C=%d", $N,$H,$W,$C;
    my $n  = $N*$H*$W*$C;
    my @x  = map { 3 + 4*(2*rand() - 1) } 1..$n;     # media != 0 para probar el centrado
    my @dy = map { 2*rand() - 1 } 1..$n;
    my @g  = map { 0.5 + rand() } 1..$C;
    my @b  = map { 2*rand() - 1 } 1..$C;
    my ($yr,$dxr,$dgr,$dbr) = in_ref(\@x,\@dy,\@g,\@b,$N,$H,$W,$C);

    # forward, API Tensor
    my $X = AI::Telar::Tensor->from_array([@x],$ctx)->reshape([$N,$H,$W,$C]);
    my $Y = eval { $X->instance_norm([@g],[@b],$EPS) };
    if ($Y) {
        is_deeply($Y->shape, [$N,$H,$W,$C], "fwd tensor $tag: shape");
        cmp_vals("fwd tensor $tag", $Y->to_array_flat, $yr);
    } else { fail("fwd tensor $tag: murió: $@") }

    # forward, API plana
    my $yf = eval { AI::Telar::Backend::Native::Tensor::instance_norm_forward_flat([@x],[@g],[@b],$N,$H,$W,$C,$EPS) };
    $yf ? cmp_vals("fwd plana $tag", $yf, $yr) : fail("fwd plana $tag: murió: $@");

    # backward, API plana
    my ($dx,$dg,$db) = eval { AI::Telar::Backend::Native::Tensor::instance_norm_backward_flat(
                                  [@x],[@dy],[@g],[@b],$N,$H,$W,$C,$EPS) };
    if ($dx && $dg && $db) {
        cmp_vals("bwd dx $tag",     $dx, $dxr);
        cmp_vals("bwd dgamma $tag", $dg, $dgr);
        cmp_vals("bwd dbeta $tag",  $db, $dbr);
    } else { fail("bwd $tag: murió: $@") }
}}

# fase 2: la ruta Tensor corre sobre buffers y no espera
{
    my $X = AI::Telar::Tensor->from_array([ map { rand() } 1..2*6*5*3 ], $ctx)->reshape([2,6,5,3]);
    my $Y = $X->instance_norm([1,1,1], [0,0,0], $EPS);
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($Y->{_native_tensor}), 'instance_norm sobre buffers -> pendiente') }
}

done_testing();
