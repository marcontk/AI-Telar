#!/usr/bin/env perl
# t/34-mpsgraph-conv.t
# conv2d con MPSGraph (forward con bias/activación, dX, dW) contra los kernels propios (conv_backend 0)
# y contra la referencia host. Comprueba con el contador que la conv pasó por MPSGraph.
use strict; use warnings;
BEGIN {   # prueba exclusiva de Metal (B3): con otro backend se omite
    require AI::Telar::Backend;   # el backend que queda activo (TELAR_BACKEND, o el primero que carga)
    if (AI::Telar::Backend::active() ne 'metal') { print "1..0 # SKIP MPSGraph es de Metal\n"; exit 0 }
}
use Test::More;
use List::Util qw(max);
use POSIX qw(ceil floor);
use AI::Telar::Backend::Metal;
use AI::Telar::Backend::Metal::Tensor;
use AI::Telar::Backend::Metal::Device;
use AI::Telar::Backend::Metal::Context;
use AI::Telar::Backward;

AI::Telar::Backend::Metal::initialize();
my $ctx = AI::Telar::Backend::Metal::Context->new(AI::Telar::Backend::Metal::Device->new());
plan skip_all => 'MPSGraph no disponible (macOS < 12): se usan los kernels propios'
    unless AI::Telar::Backend::Metal::mpsg_available();

sub T   { my ($a,$s) = @_; AI::Telar::Backend::Metal::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub f32 { [ unpack 'f*', pack 'f*', @{$_[0]} ] }
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }
sub relerr { my ($a,$b) = @_; my $s = max(1e-6, map { abs } @$b); (max map { abs($a->[$_]-$b->[$_]) } 0..$#$b) / $s }
sub hits { AI::Telar::Backend::Metal::mpsg_conv_hits() }
sub with_backend { my ($b, $code) = @_;   # conv_backend(v) devuelve el valor NUEVO: leer el actual antes
    my $old = AI::Telar::Backend::Metal::conv_backend(); AI::Telar::Backend::Metal::conv_backend($b);
    my @r = $code->(); AI::Telar::Backend::Metal::conv_backend($old); @r }

is(AI::Telar::Backend::Metal::conv_backend(), 1, 'conv_backend por defecto = 1 (MPSGraph)');
srand(34);

#   [N, H, W, Ci, K, Co, stride, pad]
for my $c ([2,7,6,3,3,4,1,'SAME'], [2,8,8,3,3,5,2,'SAME'], [1,9,7,2,4,3,2,'SAME'],
           [2,6,6,4,3,2,1,'VALID'], [1,7,7,3,3,4,2,'VALID'], [1,5,5,3,1,6,1,'SAME'],
           [4,32,32,16,3,16,1,'SAME']) {
    my ($N,$H,$W,$Ci,$K,$Co,$s,$pad) = @$c;
    my ($OH,$OW) = $pad eq 'SAME' ? (ceil($H/$s), ceil($W/$s)) : (floor(($H-$K)/$s)+1, floor(($W-$K)/$s)+1);
    my $tag = "N=$N ${H}x$W Ci=$Ci K=$K Co=$Co s=$s $pad";
    my ($xs, $ws, $ys) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co], [$N,$OH,$OW,$Co]);
    my ($x, $w, $dy, $b) = (f32(rnd(numel($xs))), f32(rnd(numel($ws))), f32(rnd(numel($ys))), f32(rnd($Co)));
    my ($X, $Wt, $DY, $B) = (T($x,$xs), T($w,$ws), T($dy,$ys), T($b,[$Co]));
    my %o = (stride => [$s,$s], padding => $pad);
    my $mm = $K == 1 && $s == 1;   # 1x1 sin stride: Native::Tensor la resuelve como matmul, no por MPSGraph

    # forward: sin act, relu, sigmoid, tanh (con bias)
    for my $act (undef, 'relu', 'sigmoid', 'tanh') {
        my $at = $act // 'none';
        my @a = (%o, bias => $B, (defined $act ? (activation => $act) : ()));
        my $h0 = hits();
        my ($yg) = map { $_->to_array_flat } $X->conv2d($Wt, @a);
        if ($mm) { ok(hits() == $h0, "$tag fwd $at: 1x1 como matmul (sin MPSGraph)") }
        else     { ok(hits() > $h0, "$tag fwd $at: pasó por MPSGraph") }
        my ($yo) = with_backend(0, sub { $X->conv2d($Wt, @a)->to_array_flat });
        my $e = relerr($yg, $yo);
        ok($e <= 1e-4, "$tag fwd $at: MPSGraph = kernels propios") or diag sprintf("err rel=%.2e", $e);
    }

    # dX y dW contra la referencia host
    my ($dxr, $dwr) = AI::Telar::Backward::conv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], $pad);
    my $h0 = hits();
    my $dX = $X->conv2d_backward_dx($Wt, $DY, %o);
    my $dW = $X->conv2d_backward_dw($Wt, $DY, %o);
    my ($gx, $gw) = ($dX->to_array_flat, $dW->to_array_flat);
    if ($mm) { ok(hits() == $h0, "$tag dX/dW: 1x1 como matmul (sin MPSGraph)") }
    else     { ok(hits() >= $h0 + 2, "$tag dX/dW: pasaron por MPSGraph") }
    is_deeply($dX->shape, $xs, "$tag dX: shape");
    is_deeply($dW->shape, $ws, "$tag dW: shape");
    my $e = relerr($gx, $dxr);
    ok($e <= 1e-4, "$tag dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($gw, $dwr);
    ok($e <= 1e-4, "$tag dW = referencia") or diag sprintf("err rel=%.2e", $e);
}

# con conv_backend(0) no se usa MPSGraph
{
    my $X = T(f32(rnd(2*6*6*3)), [2,6,6,3]); my $Wt = T(f32(rnd(3*3*3*4)), [3,3,3,4]);
    my $h0 = hits();
    with_backend(0, sub { $X->conv2d($Wt, stride=>[1,1], padding=>'SAME')->to_array_flat });
    is(hits(), $h0, 'conv_backend(0): kernels propios (MPSGraph no se usa)');
}

# --- deconv (transpuesta) con MPSGraph ---
#   [N, H, W, Ci, K, Co, stride]  (SAME de la transpuesta: OH = H*s)
for my $c ([1,4,4,3,4,2,2], [2,5,3,2,4,3,2], [2,4,4,3,3,2,1], [1,6,5,4,2,3,2], [4,16,16,32,4,16,2]) {
    my ($N,$H,$W,$Ci,$K,$Co,$s) = @$c;
    my ($xs, $ws, $ys) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co], [$N,$H*$s,$W*$s,$Co]);
    my $tag = "deconv N=$N ${H}x$W Ci=$Ci K=$K Co=$Co s=$s";
    my ($x, $w, $dy, $b) = (f32(rnd(numel($xs))), f32(rnd(numel($ws))), f32(rnd(numel($ys))), f32(rnd($Co)));
    my ($X, $Wt, $DY, $B) = (T($x,$xs), T($w,$ws), T($dy,$ys), T($b,[$Co]));

    for my $wb (0, 1) {
        my @a = (stride => [$s,$s], padding => 'SAME', ($wb ? (bias => $B) : ()));
        my $h0 = hits();
        my $yg = $X->conv2d_transpose($Wt, @a)->to_array_flat;
        ok(hits() > $h0, "$tag fwd ".($wb ? 'con' : 'sin')." bias: pasó por MPSGraph");
        my ($yo) = with_backend(0, sub { $X->conv2d_transpose($Wt, @a)->to_array_flat });
        my $e = relerr($yg, $yo);
        ok($e <= 1e-4, "$tag fwd ".($wb ? 'con' : 'sin')." bias: MPSGraph = kernels propios") or diag sprintf("err rel=%.2e", $e);
    }

    my ($dxr, $dwr, $dbr) = AI::Telar::Backward::deconv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], 'SAME');
    my $h0 = hits();
    my ($dX, $dW, $dB) = $X->deconv2d_backward($Wt, $DY, stride=>[$s,$s], padding=>'SAME');
    my ($gx, $gw) = ($dX->to_array_flat, $dW->to_array_flat);
    ok(hits() >= $h0 + 2, "$tag bwd: dX y dW pasaron por MPSGraph");
    is_deeply($dW->shape, $ws, "$tag bwd: shape dW [K,K,in,out]");
    my $e = relerr($gx, $dxr);
    ok($e <= 1e-4, "$tag bwd: dX = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($gw, $dwr);
    ok($e <= 1e-4, "$tag bwd: dW = referencia") or diag sprintf("err rel=%.2e", $e);
}

# --- backward de InstanceNorm con MPSGraph (con/sin gamma, con/sin ReLU fusionada) ---
# Desactivado por defecto (mismo tiempo que el kernel propio y +690 MB de caché); aquí se activa para probarlo.
is(AI::Telar::Backend::Metal::in_backend(), 0, 'in_backend por defecto = 0 (kernel propio)');
AI::Telar::Backend::Metal::in_backend(1);
for my $c ([2,3,3,4,1,0], [2,20,20,3,1,1], [1,6,5,2,0,1], [4,32,32,16,1,1]) {
    my ($N,$H,$W,$C,$with_g,$with_m) = @$c;
    my $xs = [$N,$H,$W,$C];
    my $tag = "IN bwd [@$xs]".($with_g ? ' gamma' : '').($with_m ? ' relu' : '');
    my ($x, $dy) = (f32(rnd(numel($xs))), f32(rnd(numel($xs))));
    my $y = [ map { $_ > 0 ? $_ : 0 } @{ f32(rnd(numel($xs))) } ];
    my $g = f32([ map { 1 + 0.5*(2*rand()-1) } 1..$C ]);
    my $dym = $with_m ? AI::Telar::Backward::relu_bwd($dy, $y) : $dy;
    my ($dxr, $dgr, $dbr) = AI::Telar::Backward::instance_norm_bwd($x, $xs, $dym, ($with_g ? $g : 1), 1e-5);
    my @a = (T($dy,$xs), ($with_g ? (gamma => T($g,[$C])) : ()), eps => 1e-5, ($with_m ? (relu_y => T($y,$xs)) : ()));
    my $X = T($x,$xs);
    my $h0 = hits();
    my ($dX, $dG, $dB) = $X->instance_norm_bwd(@a);
    my @r = map { $_->to_array_flat } ($dX, $dG, $dB);
    ok(hits() > $h0, "$tag: pasó por MPSGraph");
    my @o = with_backend(0, sub { map { $_->to_array_flat } $X->instance_norm_bwd(@a) });
    my @ref = ($dxr, $dgr, $dbr);
    for my $k (0..2) {
        my $nm = (qw(dX dGamma dBeta))[$k];
        my $e = relerr($r[$k], $ref[$k]);
        ok($e <= 1e-4, "$tag: $nm = referencia") or diag sprintf("err rel=%.2e", $e);
        $e = relerr($r[$k], $o[$k]);
        ok($e <= 1e-4, "$tag: $nm MPSGraph = kernel propio") or diag sprintf("err rel=%.2e", $e);
    }
}

AI::Telar::Backend::Metal::in_backend(0);

# --- experimento dw_nchw: dW de conv con layout NCHW/OIHW dentro del grafo = referencia ---
is(AI::Telar::Backend::Metal::dw_nchw(), 0, 'dw_nchw por defecto = 0');
for my $mode (1, 2) {
AI::Telar::Backend::Metal::dw_nchw($mode);
for my $c ([2,8,8,3,3,5,2,'SAME'], [1,9,7,2,4,3,2,'SAME'], [2,6,6,4,3,2,1,'VALID'], [4,32,32,16,3,16,1,'SAME']) {
    my ($N,$H,$W,$Ci,$K,$Co,$s,$pad) = @$c;
    my ($OH,$OW) = $pad eq 'SAME' ? (ceil($H/$s), ceil($W/$s)) : (floor(($H-$K)/$s)+1, floor(($W-$K)/$s)+1);
    my ($xs, $ws, $ys) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co], [$N,$OH,$OW,$Co]);
    my ($x, $w, $dy) = (f32(rnd(numel($xs))), f32(rnd(numel($ws))), f32(rnd(numel($ys))));
    my (undef, $dwr) = AI::Telar::Backward::conv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], $pad);
    my $h0 = hits();
    my $dW = T($x,$xs)->conv2d_backward_dw(T($w,$ws), T($dy,$ys), stride=>[$s,$s], padding=>$pad);
    my $g = $dW->to_array_flat;
    ok(hits() > $h0, "dw modo $mode N=$N ${H}x$W K=$K s=$s $pad: pasó por MPSGraph");
    my $e = relerr($g, $dwr);
    ok($e <= 1e-4, "dw modo $mode N=$N ${H}x$W K=$K s=$s $pad: dW = referencia") or diag sprintf("err rel=%.2e", $e);
}
}
AI::Telar::Backend::Metal::dw_nchw(0);

done_testing();
