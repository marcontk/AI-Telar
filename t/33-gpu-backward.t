#!/usr/bin/env perl
# t/33-gpu-backward.t
# Fase C (docs/DISENO-backward-grafo.md §7): cada backward en GPU contra la referencia host
# (AI::Telar::Backward, validada por grad-check en t/31). Exige que el resultado quede en GPU.
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use POSIX qw(ceil floor);
use AI::Telar;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;

sub T   { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub f32 { [ unpack 'f*', pack 'f*', @{$_[0]} ] }
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }
sub relerr { my ($a,$b) = @_; my $s = max(1e-6, map { abs } @$b); (max map { abs($a->[$_]-$b->[$_]) } 0..$#$b) / $s }
sub on_gpu { AI::Telar::Backend::XS::_tensor_storage($_[0]->{_native_tensor}) == 1 }

srand(33);

# --- C.1: conv2d dX (y dW, que ya estaba en GPU) ---
#   [N, H, W, Ci, K, Co, stride, pad]
for my $c ([2,7,6,3,3,4,1,'SAME'], [2,8,8,3,3,5,2,'SAME'], [1,9,7,2,4,3,2,'SAME'],
           [2,6,6,4,3,2,1,'VALID'], [1,7,7,3,3,4,2,'VALID'], [1,5,5,3,1,6,1,'SAME'],
           [1,16,16,8,3,8,2,'SAME']) {
    my ($N,$H,$W,$Ci,$K,$Co,$s,$pad) = @$c;
    my ($OH,$OW) = $pad eq 'SAME' ? (ceil($H/$s), ceil($W/$s))
                                  : (floor(($H-$K)/$s)+1, floor(($W-$K)/$s)+1);
    my $tag = "conv dX/dW N=$N ${H}x$W Ci=$Ci K=$K Co=$Co s=$s $pad";
    my ($xs, $ws, $ys) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co], [$N,$OH,$OW,$Co]);
    my ($x, $w, $dy) = map { f32(rnd(numel($_))) } ($xs, $ws, $ys);

    my ($dxr, $dwr) = AI::Telar::Backward::conv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], $pad);
    my $X = T($x,$xs);
    my $dX = $X->conv2d_backward_dx(T($w,$ws), T($dy,$ys), stride=>[$s,$s], padding=>$pad);
    my $dW = $X->conv2d_backward_dw(T($w,$ws), T($dy,$ys), stride=>[$s,$s], padding=>$pad);

    is_deeply($dX->shape, $xs, "$tag: shape dX");
    ok(on_gpu($dX), "$tag: dX en GPU");
    my $e = relerr($dX->to_array_flat, $dxr);
    ok($e <= 1e-5, "$tag: dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dW->to_array_flat, $dwr);
    ok($e <= 1e-5, "$tag: dW = referencia") or diag sprintf("err rel=%.2e", $e);
}

# --- C.2: suma por canal (db) ---
for my $s ([2,5,7,3], [1,40,40,16], [3,1,1,5]) {
    my $x = f32(rnd(numel($s)));
    my $X = T($x, $s);
    my $ref = AI::Telar::Backward::sum_channels($x, $s->[-1]);
    AI::Telar::Backend::XS::fallback_reset();
    my $r = $X->reduce_channels;
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "reduce_channels [@$s]: sin fallback");
    ok(on_gpu($r), "reduce_channels [@$s]: en GPU");
    my $e = relerr($r->to_array_flat, $ref);
    ok($e <= 1e-5, "reduce_channels [@$s] = referencia") or diag sprintf("err rel=%.2e", $e);
    my $db = $X->conv2d_backward_db($X);
    $e = relerr($db->to_array_flat, $ref);
    ok($e <= 1e-5, "conv2d_backward_db [@$s] = referencia (GPU)") or diag sprintf("err rel=%.2e", $e);
}

# --- C.2: backward de InstanceNorm (con y sin gamma; H·W menor y mayor que 256) ---
for my $c ([2,3,3,4,1], [2,20,20,3,1], [1,6,5,2,0], [3,17,16,5,1]) {
    my ($N,$H,$W,$C,$with_g) = @$c;
    my $xs = [$N,$H,$W,$C];
    my $tag = "IN bwd [@$xs] ".($with_g ? 'con gamma' : 'sin gamma');
    my ($x, $dy) = (f32(rnd(numel($xs))), f32(rnd(numel($xs))));
    my $g = f32([ map { 1 + 0.5*(2*rand()-1) } 1..$C ]);
    my ($dxr, $dgr, $dbr) = AI::Telar::Backward::instance_norm_bwd($x, $xs, $dy, ($with_g ? $g : 1), 1e-5);
    AI::Telar::Backend::XS::fallback_reset();
    my ($dX, $dG, $dB) = T($x,$xs)->instance_norm_bwd(T($dy,$xs), ($with_g ? (gamma => T($g,[$C])) : ()), eps=>1e-5);
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "$tag: sin fallback");
    ok(on_gpu($dX) && on_gpu($dG) && on_gpu($dB), "$tag: resultados en GPU");
    my $e = relerr($dX->to_array_flat, $dxr);
    ok($e <= 1e-4, "$tag: dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dG->to_array_flat, $dgr);
    ok($e <= 1e-4, "$tag: dGamma = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dB->to_array_flat, $dbr);
    ok($e <= 1e-4, "$tag: dBeta = referencia") or diag sprintf("err rel=%.2e", $e);
}

# --- C.3: split de concat ---
for my $c ([[2,4,3,5], 0, 2], [[2,4,3,5], 2, 3], [[1,9,9,7], 3, 4]) {
    my ($s, $c0, $Cs) = @$c;
    my $x = f32(rnd(numel($s)));
    my @ref; my $C = $s->[-1];
    for (my $r = 0; $r < @$x; $r += $C) { push @ref, @{$x}[$r+$c0 .. $r+$c0+$Cs-1] }
    AI::Telar::Backend::XS::fallback_reset();
    my $y = T($x,$s)->slice_channels($c0, $Cs);
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "slice_channels [@$s] c0=$c0 Cs=$Cs: sin fallback");
    ok(on_gpu($y), "slice_channels [@$s] c0=$c0 Cs=$Cs: en GPU");
    is_deeply($y->to_array_flat, \@ref, "slice_channels [@$s] c0=$c0 Cs=$Cs = referencia (exacto)");
}

# --- C.3: backward de la deconv (dX, dW, db) ---
#   [N, H, W, Ci, K, Co, stride]  (SAME regla TF de la transpuesta: OH = H*s)
for my $c ([1,4,4,3,4,2,2], [2,5,3,2,4,3,2], [2,4,4,3,3,2,1], [1,6,5,4,2,3,2], [2,8,8,8,4,4,2]) {
    my ($N,$H,$W,$Ci,$K,$Co,$s) = @$c;
    my ($xs, $ws, $ys) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co], [$N,$H*$s,$W*$s,$Co]);
    my $tag = "deconv bwd N=$N ${H}x$W Ci=$Ci K=$K Co=$Co s=$s";
    my ($x, $w, $dy) = map { f32(rnd(numel($_))) } ($xs, $ws, $ys);
    my ($dxr, $dwr, $dbr) = AI::Telar::Backward::deconv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], 'SAME');
    AI::Telar::Backend::XS::fallback_reset();
    my ($dX, $dW, $dB) = T($x,$xs)->deconv2d_backward(T($w,$ws), T($dy,$ys), stride=>[$s,$s], padding=>'SAME');
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "$tag: sin fallback");
    ok(on_gpu($dX) && on_gpu($dW) && on_gpu($dB), "$tag: resultados en GPU");
    my $e = relerr($dX->to_array_flat, $dxr);
    ok($e <= 1e-5, "$tag: dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dW->to_array_flat, $dwr);
    ok($e <= 1e-5, "$tag: dW = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dB->to_array_flat, $dbr);
    ok($e <= 1e-5, "$tag: db = referencia") or diag sprintf("err rel=%.2e", $e);
}

# --- forward con N>1: cada muestra del batch = la misma muestra sola (N=1) ---
{
    my ($N,$H,$W,$Ci,$Co) = (3,5,4,3,2);
    my $xs = [$N,$H,$W,$Ci];
    my $x  = f32(rnd(numel($xs)));
    my $per = $H*$W*$Ci;
    my @ops = (
      [ 'deconv2d K4 s2', [4,4,$Ci,$Co], sub { $_[0]->deconv2d($_[1], stride=>[2,2], padding=>'SAME') } ],
      [ 'conv2d K3 s2',   [3,3,$Ci,$Co], sub { $_[0]->conv2d($_[1],   stride=>[2,2], padding=>'SAME') } ],
      [ 'instance_norm',  undef,         sub { $_[0]->instance_norm([ (1) x $Ci ], [ (0) x $Ci ], 1e-5) } ],
    );
    for my $op (@ops) {
        my ($tag, $ws, $f) = @$op;
        my $w = $ws ? T(f32(rnd(numel($ws))), $ws) : undef;
        AI::Telar::Backend::XS::fallback_reset();
        my $yb = $f->(T($x, $xs), $w);
        is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "$tag N=$N: sin fallback");
        my $all = $yb->to_array_flat;
        my $po  = @$all / $N;
        my $err = 0;
        for my $n (0..$N-1) {
            my $y1 = $f->(T([ @{$x}[$n*$per .. ($n+1)*$per-1] ], [1,$H,$W,$Ci]), $w)->to_array_flat;
            $err = max($err, map { abs($all->[$n*$po+$_] - $y1->[$_]) } 0..$po-1);
        }
        ok($err <= 1e-6, "$tag N=$N: cada muestra = N=1") or diag sprintf("max err=%.2e", $err);
    }
}

# --- IN bwd con ReLU fusionada (relu_y): = relu_bwd + IN bwd de referencia ---
for my $c ([2,3,3,4,1], [2,20,20,3,1], [1,6,5,2,0]) {
    my ($N,$H,$W,$C,$with_g) = @$c;
    my $xs = [$N,$H,$W,$C];
    my $tag = "IN bwd + relu fusionada [@$xs] ".($with_g ? 'con gamma' : 'sin gamma');
    my ($x, $dy) = (f32(rnd(numel($xs))), f32(rnd(numel($xs))));
    my $y = [ map { $_ > 0 ? $_ : 0 } @{ f32(rnd(numel($xs))) } ];      # salida de una ReLU (con ceros)
    my $g = f32([ map { 1 + 0.5*(2*rand()-1) } 1..$C ]);
    my $dym = AI::Telar::Backward::relu_bwd($dy, $y);
    my ($dxr, $dgr, $dbr) = AI::Telar::Backward::instance_norm_bwd($x, $xs, $dym, ($with_g ? $g : 1), 1e-5);
    AI::Telar::Backend::XS::fallback_reset();
    my ($dX, $dG, $dB) = T($x,$xs)->instance_norm_bwd(T($dy,$xs), ($with_g ? (gamma => T($g,[$C])) : ()),
                                                      eps=>1e-5, relu_y => T($y,$xs));
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "$tag: sin fallback");
    my $e = relerr($dX->to_array_flat, $dxr);
    ok($e <= 1e-4, "$tag: dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dG->to_array_flat, $dgr);
    ok($e <= 1e-4, "$tag: dGamma = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dB->to_array_flat, $dbr);
    ok($e <= 1e-4, "$tag: dBeta = referencia") or diag sprintf("err rel=%.2e", $e);
}

done_testing();
