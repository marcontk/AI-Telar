#!/usr/bin/env perl
# t/17-module-deconv.t
# Camino completo DSL -> Module -> Tensor::deconv2d (Deconvolution impl=>'native').
# Verifica: Module encuentra deconv2d (ya no emula con upsample+conv), valores vs referencia
# (transpuesta real, SAME regla TF), bias sumado por Module, y que corre en GPU sin fallback.
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');
ok(AI::Telar::Backend::tensor_class()->can('deconv2d'), 'Tensor::deconv2d existe (impl=>native disponible)');

sub T { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a],$ctx)->reshape($s) }

# Referencia: transpuesta real, pesos [K,K,in,out], SAME regla TF
sub tconv_same_ref {
    my ($x,$H,$W,$Ci,$w,$K,$Co,$s) = @_;
    my ($OH,$OW) = ($H*$s, $W*$s);
    my $pT = int(max(0, ($H-1)*$s + $K - $OH)/2); my $pL = int(max(0, ($W-1)*$s + $K - $OW)/2);
    my @y = (0) x ($OH*$OW*$Co);
    for my $i (0..$H-1) { for my $j (0..$W-1) { for my $ky (0..$K-1) { my $oh = $i*$s+$ky-$pT; next if $oh<0||$oh>=$OH;
      for my $kx (0..$K-1) { my $ow = $j*$s+$kx-$pL; next if $ow<0||$ow>=$OW;
        for my $o (0..$Co-1) { my $a = 0;
          $a += $x->[($i*$W+$j)*$Ci+$_] * $w->[(($ky*$K+$kx)*$Ci+$_)*$Co+$o] for 0..$Ci-1;
          $y[($oh*$OW+$ow)*$Co+$o] += $a }}}}}
    return (\@y, $OH, $OW);
}

srand(17);
# Configuración de tu DeconvUp: kernel 4x4, stride 2, SAME
for my $cfg ([8,8,4,2,0], [6,5,3,5,1], [4,4,2,1,1]) {
    my ($H,$W,$Ci,$Co,$with_bias) = @$cfg;
    my ($K,$s) = (4,2);
    my $tag = sprintf "H=%d W=%d in=%d out=%d %s", $H,$W,$Ci,$Co, $with_bias ? 'con bias' : 'sin bias';

    my @x = map { 2*rand()-1 }     1..$H*$W*$Ci;
    my @w = map { 0.2*rand()-0.1 } 1..$K*$K*$Ci*$Co;
    my @b = map { 0.5*rand()-0.25 } 1..$Co;

    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name=>'data', shape=>[1,$H,$W,$Ci]);
    my $y = $D->Deconvolution($d, name=>'up', kernel=>[$K,$K], num_filter=>$Co, stride=>[$s,$s],
                              pad=>'SAME', no_bias=>($with_bias ? 0 : 1), impl=>'native');
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->{params}{up_W} = T(\@w, [$K,$K,$Ci,$Co]);
    $m->{params}{up_b} = T(\@b, [$Co]) if $with_bias;
    $m->bind(data_shapes=>[['data',[1,$H,$W,$Ci]]], for_training=>0);

    AI::Telar::Backend::XS::fallback_reset();
    my $out = eval { $m->forward({ data => T(\@x, [1,$H,$W,$Ci]) }) };
    if (!$out) { fail("$tag: forward murió: $@"); next }
    my $fb = AI::Telar::Backend::XS::fallback_stats();

    my ($ref,$OH,$OW) = tconv_same_ref(\@x,$H,$W,$Ci,\@w,$K,$Co,$s);
    if ($with_bias) { $ref->[$_] += $b[$_ % $Co] for 0..$#$ref }

    is_deeply($out->shape, [1,$OH,$OW,$Co], "$tag: shape");
    my $g   = $out->to_array_flat;
    my $err = max map { abs($g->[$_]-$ref->[$_]) } 0..$#$ref;
    ok($err <= 1e-4, "$tag: valores (transpuesta real, SAME TF)") or diag sprintf("max err=%.3e", $err);
    is_deeply($fb, {}, "$tag: sin fallback a CPU")
        or diag "fallbacks: " . join(', ', map { "$_=$fb->{$_}" } sort keys %$fb);
}

done_testing();
