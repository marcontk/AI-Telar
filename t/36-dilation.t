#!/usr/bin/env perl
# t/36-dilation.t
# Convolución dilatada (como el bottleneck de MXNet: dilate 2/4/8): forward, dX y dW en GPU (MPSGraph)
# contra referencia host; la referencia de backward se valida por diferencias finitas de la de forward.
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use POSIX qw(ceil);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;
plan skip_all => 'la dilatación requiere MPSGraph (macOS 12+)'
    if AI::Telar::Backend::XS->can('mpsg_available') && !AI::Telar::Backend::XS::mpsg_available();   # solo Metal

sub T   { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub f32 { [ unpack 'f*', pack 'f*', @{$_[0]} ] }
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }
sub dot { my ($a,$b) = @_; sum(map { $a->[$_]*$b->[$_] } 0..$#$a) }
sub relerr { my ($a,$b) = @_; my $s = max(1e-6, map { abs } @$b); (max map { abs($a->[$_]-$b->[$_]) } 0..$#$b) / $s }

# forward de referencia: y = b + Σ x[n, oh*s + ky*d - pT, ow*s + kx*d - pL, ci] w[ky,kx,ci,co]
sub conv_ref {
    my ($x,$xs,$w,$ws,$b,$s,$d,$pad) = @_;
    my ($N,$H,$W,$C) = @$xs; my ($K,undef,undef,$Co) = @$ws;
    my $Ke = ($K-1)*$d + 1;
    my ($OH,$OW,$pT,$pL);
    if (ref $pad) { ($pT,$pL) = @$pad[0,1]; $OH = int(($H + $pad->[0] + $pad->[2] - $Ke)/$s) + 1; $OW = int(($W + $pad->[1] + $pad->[3] - $Ke)/$s) + 1 }
    else { ($OH,$OW) = (ceil($H/$s), ceil($W/$s)); $pT = int(max(0,($OH-1)*$s + $Ke - $H)/2); $pL = int(max(0,($OW-1)*$s + $Ke - $W)/2) }
    my @y;
    for my $n (0..$N-1) { for my $oh (0..$OH-1) { for my $ow (0..$OW-1) { for my $co (0..$Co-1) {
        my $a = $b ? $b->[$co] : 0;
        for my $ky (0..$K-1) { my $ih = $oh*$s + $ky*$d - $pT; next if $ih < 0 || $ih >= $H;
          for my $kx (0..$K-1) { my $iw = $ow*$s + $kx*$d - $pL; next if $iw < 0 || $iw >= $W;
            $a += $x->[(($n*$H+$ih)*$W+$iw)*$C+$_] * $w->[(($ky*$K+$kx)*$C+$_)*$Co+$co] for 0..$C-1 }}
        push @y, $a }}}}
    return (\@y, [$N,$OH,$OW,$Co]);
}

srand(36);
#   [N, H, W, Ci, Co, K, stride, dilate, pad]   pad: 'SAME' o [t,l,b,r] (MXNet usa pad = d)
for my $c ([2,12,10,3,4,3,1,2,'SAME'], [1,16,16,4,3,3,1,4,[4,4,4,4]], [2,20,18,2,2,3,1,8,[8,8,8,8]],
           [1,13,11,3,2,3,2,2,'SAME']) {
    my ($N,$H,$W,$Ci,$Co,$K,$s,$d,$pad) = @$c;
    my $ptag = ref $pad ? "[@$pad]" : $pad;
    my $tag = "N=$N ${H}x$W Ci=$Ci Co=$Co K=$K s=$s d=$d pad=$ptag";
    my ($xs, $ws) = ([$N,$H,$W,$Ci], [$K,$K,$Ci,$Co]);
    my ($x, $w, $b) = (f32(rnd(numel($xs))), f32(rnd(numel($ws))), f32(rnd($Co)));
    my ($yr, $ys) = conv_ref($x,$xs,$w,$ws,$b,$s,$d,$pad);
    my $dy = f32(rnd(numel($ys)));

    # forward GPU
    my $Y = T($x,$xs)->conv2d(T($w,$ws), stride=>[$s,$s], padding=>$pad, dilation=>[$d,$d], bias=>T($b,[$Co]));
    is_deeply($Y->shape, $ys, "$tag: shape forward");
    my $e = relerr($Y->to_array_flat, $yr);
    ok($e <= 1e-4, "$tag: forward = referencia") or diag sprintf("err rel=%.2e", $e);

    # referencia de backward vs diferencias finitas del forward de referencia (L = Σ dy·y)
    my ($dxr, $dwr) = AI::Telar::Backward::conv2d_bwd($x, $xs, $w, $ws, $dy, $ys, [$s,$s], $pad, [$d,$d]);
    { my $v = rnd(scalar @$x); my $h = 1e-4;
      my ($yp) = conv_ref([ map { $x->[$_]+$h*$v->[$_] } 0..$#$x ],$xs,$w,$ws,$b,$s,$d,$pad);
      my ($ym) = conv_ref([ map { $x->[$_]-$h*$v->[$_] } 0..$#$x ],$xs,$w,$ws,$b,$s,$d,$pad);
      my $num = (dot($yp,$dy) - dot($ym,$dy))/(2*$h); my $ana = dot($dxr,$v);
      ok(abs($num-$ana) <= 1e-6*max(1,abs($ana)), "$tag: dX de referencia = diferencias finitas") or diag "num=$num ana=$ana"; }
    { my $v = rnd(scalar @$w); my $h = 1e-4;
      my ($yp) = conv_ref($x,$xs,[ map { $w->[$_]+$h*$v->[$_] } 0..$#$w ],$ws,$b,$s,$d,$pad);
      my ($ym) = conv_ref($x,$xs,[ map { $w->[$_]-$h*$v->[$_] } 0..$#$w ],$ws,$b,$s,$d,$pad);
      my $num = (dot($yp,$dy) - dot($ym,$dy))/(2*$h); my $ana = dot($dwr,$v);
      ok(abs($num-$ana) <= 1e-6*max(1,abs($ana)), "$tag: dW de referencia = diferencias finitas") or diag "num=$num ana=$ana"; }

    # backward GPU
    my %o = (stride=>[$s,$s], padding=>$pad, dilation=>[$d,$d]);
    my $dX = T($x,$xs)->conv2d_backward_dx(T($w,$ws), T($dy,$ys), %o);
    my $dW = T($x,$xs)->conv2d_backward_dw(T($w,$ws), T($dy,$ys), %o);
    $e = relerr($dX->to_array_flat, $dxr);
    ok($e <= 1e-4, "$tag: dX GPU = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($dW->to_array_flat, $dwr);
    ok($e <= 1e-4, "$tag: dW GPU = referencia") or diag sprintf("err rel=%.2e", $e);
}

# grafo con bottleneck dilatado (como MXNet): backward GPU = backward host
{
    my $xs = [2,16,16,3];
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $bn = $G->Input(name=>'data', shape=>$xs);
    for my $i (1..3) {
        my $dd = 2**$i;
        $bn = $D->Activation($D->Convolution($bn, name=>"b$i", kernel=>[3,3], num_filter=>4, pad=>[$dd,$dd,$dd,$dd], dilate=>[$dd,$dd]),
                             name=>"b${i}_r");
    }
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->bind(data_shapes=>[['data',$xs]], for_training=>1);
    my $x = rnd(numel($xs));
    my $y = $m->forward({ data => T($x,$xs) }, is_train=>1);
    is_deeply($y->shape, [2,16,16,4], 'grafo dilatado: shape de salida');
    my $R = rnd(numel($y->shape));
    my $gg = $m->backward(out_grads => $R);
    my %g = map { $_ => $gg->{$_}->to_array_flat } keys %$gg;
    $m->forward({ data => T($x,$xs) }, is_train=>1);
    my $gh = $m->backward(out_grads => $R, impl => 'host');
    for my $k (sort keys %$gh) {
        my $e = relerr($g{$k}, $gh->{$k});
        ok($e <= 1e-4, "grafo dilatado: grad $k GPU = host") or diag sprintf("err rel=%.2e", $e);
    }
}

# sin MPSGraph, la dilatación muere con un mensaje claro (no calcula algo incorrecto). Solo Metal (conv_backend).
if (AI::Telar::Backend::XS->can('conv_backend')) {
    my $old = AI::Telar::Backend::XS::conv_backend(); AI::Telar::Backend::XS::conv_backend(0);
    my $ok = eval { T(rnd(2*8*8*2),[2,8,8,2])->conv2d(T(rnd(18*2),[3,3,2,2]), padding=>'SAME', dilation=>[2,2]); 1 };
    AI::Telar::Backend::XS::conv_backend($old);
    ok(!$ok && $@ =~ /dilataci/, 'conv_backend(0) + dilatación: muere con mensaje') or diag $@;
}

done_testing();
