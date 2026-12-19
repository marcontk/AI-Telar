#!/usr/bin/env perl
# t/37-l2norm.t
# Normalización L2 por píxel sobre canales (salida del AE de MXNet): y = v / sqrt(Σ v² + eps)
#   - referencia host: backward = diferencias finitas (fp64)
#   - GPU forward y backward = referencia, sin fallback
#   - grafo Conv -> L2NormChannels: salida unitaria; backward GPU = host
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
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }
sub relerr { my ($a,$b) = @_; my $s = max(1e-6, map { abs } @$b); (max map { abs($a->[$_]-$b->[$_]) } 0..$#$b) / $s }
srand(37);

# referencia host vs diferencias finitas
for my $C (2, 3) {
    my $n = 4*5*$C; my ($v, $g) = (rnd($n), rnd($n));
    my $dv = AI::Telar::Backward::l2norm_ch_bwd($v, $g, $C, 1e-8);
    my $u = rnd($n); my $h = 1e-6;
    my $yp = AI::Telar::Backward::l2norm_ch([ map { $v->[$_]+$h*$u->[$_] } 0..$n-1 ], $C, 1e-8);
    my $ym = AI::Telar::Backward::l2norm_ch([ map { $v->[$_]-$h*$u->[$_] } 0..$n-1 ], $C, 1e-8);
    my ($num, $ana) = ((dot($yp,$g) - dot($ym,$g))/(2*$h), dot($dv,$u));
    ok(abs($num-$ana) <= 1e-6*max(1,abs($ana)), "referencia C=$C: backward = diferencias finitas") or diag "num=$num ana=$ana";
}

# GPU = referencia
for my $s ([2,5,4,2], [4,128,128,2], [1,7,3,3]) {
    my $n = numel($s); my $C = $s->[-1];
    my ($v, $g) = (f32(rnd($n)), f32(rnd($n)));
    $v->[0] = 0; $v->[1] = 0 if $C == 2;                 # un píxel en cero (eps evita la división por 0)
    AI::Telar::Backend::XS::fallback_reset();
    my $Y  = T($v,$s)->l2norm_channels(eps => 1e-8);
    my $DV = T($v,$s)->l2norm_channels_backward(T($g,$s), eps => 1e-8);
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "GPU [@$s]: sin fallback");
    my $e = relerr($Y->to_array_flat, AI::Telar::Backward::l2norm_ch($v, $C, 1e-8));
    ok($e <= 1e-5, "GPU [@$s]: forward = referencia") or diag sprintf("err rel=%.2e", $e);
    $e = relerr($DV->to_array_flat, AI::Telar::Backward::l2norm_ch_bwd($v, $g, $C, 1e-8));
    ok($e <= 1e-4, "GPU [@$s]: backward = referencia") or diag sprintf("err rel=%.2e", $e);
}

# grafo: Conv -> L2NormChannels (como la salida (cos,sin) de MXNet)
{
    my $xs = [2,8,8,2];
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $c = $D->Convolution($G->Input(name=>'data', shape=>$xs), name=>'out', kernel=>[3,3], num_filter=>2, pad=>'SAME');
    $D->L2NormChannels($c, name=>'norm');
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->bind(data_shapes=>[['data',$xs]], for_training=>1);
    my $x = rnd(numel($xs));
    my $y = $m->forward({ data => T($x,$xs) }, is_train=>1)->to_array_flat;
    # |y| = |v|/sqrt(|v|²+eps) (≈1 salvo píxeles con |v| chico): se compara con la referencia sobre la salida de la conv
    my ($cid) = map { $_->{id} } grep { ($_->{name}//'') eq 'out' } @{ $G->{nodes} };
    my $v = $m->{_tape}{vals}{$cid}->to_array_flat;
    my $e0 = relerr($y, AI::Telar::Backward::l2norm_ch($v, 2, 1e-8));
    ok($e0 <= 1e-5, 'grafo: salida = normalización L2 de la conv') or diag sprintf("err rel=%.2e", $e0);
    my $R = rnd(scalar @$y);
    my $gg = $m->backward(out_grads => $R);
    my %g = map { $_ => $gg->{$_}->to_array_flat } keys %$gg;
    my $gx = $m->{input_grads}{data}->to_array_flat;
    $m->forward({ data => T($x,$xs) }, is_train=>1);
    my $gh = $m->backward(out_grads => $R, impl => 'host');
    for my $k (sort keys %$gh) {
        my $e = relerr($g{$k}, $gh->{$k});
        ok($e <= 1e-4, "grafo: grad $k GPU = host") or diag sprintf("err rel=%.2e", $e);
    }
    my $e = relerr($gx, $m->{input_grads}{data});
    ok($e <= 1e-4, 'grafo: grad entrada GPU = host') or diag sprintf("err rel=%.2e", $e);
}

done_testing();
