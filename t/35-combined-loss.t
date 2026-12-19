#!/usr/bin/env perl
# t/35-combined-loss.t
# Pérdida combinada de MXNet (baseline_direct_mask_mse_b0p1): MSE enmascarado + β·gradientes espaciales enmascarados.
#   - referencia host: dP por diferencias finitas (fp64); β=0 = mse_mask
#   - GPU (mt_masked_loss_buf vía Module::mse_mask_loss grad_beta=>β) = referencia host, sin fallback
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;
sub T   { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub f32 { [ unpack 'f*', pack 'f*', @{$_[0]} ] }
sub dot { my ($a,$b) = @_; sum(map { $a->[$_]*$b->[$_] } 0..$#$a) }
sub relerr { my ($a,$b) = @_; my $s = max(1e-6, map { abs } @$b); (max map { abs($a->[$_]-$b->[$_]) } 0..$#$b) / $s }
my $B = 'AI::Telar::Backward';
srand(35);

# --- referencia host: diferencias finitas ---
for my $beta (0.1, 0.7) {
    my $ps = [2,5,6,2]; my $n = 2*5*6*2;
    my ($P, $T) = (rnd($n), rnd($n));
    my $M = [ map { rand() < 0.7 ? 1 : 0 } 1..2*5*6 ];
    my (undef, $dP) = AI::Telar::Backward::masked_combined_loss($P, $T, $M, $ps, $beta);
    my $v = rnd($n); my $h = 1e-6;
    my ($Lp) = AI::Telar::Backward::masked_combined_loss([ map { $P->[$_]+$h*$v->[$_] } 0..$n-1 ], $T, $M, $ps, $beta);
    my ($Lm) = AI::Telar::Backward::masked_combined_loss([ map { $P->[$_]-$h*$v->[$_] } 0..$n-1 ], $T, $M, $ps, $beta);
    my ($num, $ana) = (($Lp-$Lm)/(2*$h), dot($dP, $v));
    ok(abs($num-$ana) <= 1e-6*max(1,abs($ana)), "referencia β=$beta: dP = diferencias finitas") or diag "num=$num ana=$ana";
}
{   # β=0: igual que mse_mask
    my $ps = [2,4,3,2]; my $n = 48;
    my ($P, $T) = (rnd($n), rnd($n)); my $M = [ map { rand() < 0.6 ? 1 : 0 } 1..24 ]; $M->[0] = 1;
    my ($L1, $d1) = AI::Telar::Backward::masked_combined_loss($P, $T, $M, $ps, 0);
    my ($L2, $d2) = AI::Telar::Backward::mse_mask($P, $T, $M, $ps);
    ok(abs($L1-$L2) < 1e-12 && relerr($d1,$d2) < 1e-12, 'referencia β=0 = mse_mask');
}

# --- GPU = referencia host ---
my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
$D->Convolution($G->Input(name=>'data', shape=>[1,4,4,2]), name=>'c', kernel=>[3,3], num_filter=>2, pad=>'SAME');
my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
$m->bind(data_shapes=>[['data',[1,4,4,2]]], for_training=>0);
for my $c ([[2,5,6,2], 0.1], [[1,128,128,2], 0.1], [[4,33,17,2], 0.5], [[3,8,8,1], 0.1]) {
    my ($ps, $beta) = @$c;
    my ($N,$H,$W,$C) = @$ps;
    my $n = $N*$H*$W*$C;
    my ($P, $T) = (f32(rnd($n)), f32(rnd($n)));
    my $M = [ map { rand() < 0.75 ? 1 : 0 } 1..$N*$H*$W ];
    my ($Lr, $dPr) = AI::Telar::Backward::masked_combined_loss($P, $T, $M, $ps, $beta);
    AI::Telar::Backend::XS::fallback_reset();
    my ($L, $dP) = $m->mse_mask_loss(T($P,$ps), T($T,$ps), T($M,[$N,$H,$W,1]), grad_beta => $beta);
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "GPU [@$ps] β=$beta: sin fallback");
    ok(Scalar::Util::blessed($dP), "GPU [@$ps] β=$beta: dP queda en GPU");
    ok(abs($L-$Lr) <= 1e-5*max(1,abs($Lr)), sprintf("GPU [@$ps] β=$beta: L = referencia (%.6g vs %.6g)", $L, $Lr));
    my $e = relerr($dP->to_array_flat, $dPr);
    ok($e <= 1e-5, "GPU [@$ps] β=$beta: dP = referencia") or diag sprintf("err rel=%.2e", $e);
}

done_testing();
