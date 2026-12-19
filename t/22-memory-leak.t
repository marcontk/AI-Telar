#!/usr/bin/env perl
# t/22-memory-leak.t — fase 0 (docs/DISENO-memoria-gpu.md)
# Antes: Module->forward creaba un MTLBuffer por entrada en cada forward y nunca lo liberaba
# (+0.125 MB/iter con entrada 64x64x8). Aquí: la memoria de Metal no debe crecer.
use strict; use warnings;
use Test::More;
use AI::Telar;
use AI::Telar::Graph; use AI::Telar::DSL; use AI::Telar::Module;

my $ctx = AI::Telar->context;
ok(AI::Telar::Backend::XS->can('_tensor_has_metal_buf'), '_tensor_has_metal_buf existe');

my ($H,$W,$Ci,$Co,$ITERS) = (32,32,8,16,40);   # con fuga: +1.25 MB
my $leak_if = $ITERS * $H*$W*$Ci*4 / 2**20;            # MB que crecería con la fuga
sub metal_mb { AI::Telar::Backend::XS::device_allocated_bytes($ctx)/2**20 }
sub T { AI::Telar::Tensor->from_array([ map { rand() } 1..$_[0] ], $ctx)->reshape($_[1]) }

my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
my $d = $G->Input(name=>'data', shape=>[1,$H,$W,$Ci]);
my $y = $D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>$Co, pad=>'SAME');
$y = $D->InstanceNorm($y, name=>'in1');
$y = $D->Activation($y, name=>'a1', act_type=>'relu');
my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
$m->bind(data_shapes=>[['data',[1,$H,$W,$Ci]]], for_training=>0);

sub growth {
    my ($step) = @_;
    $step->() for 1..5;                                 # calentamiento
    my $m0 = metal_mb(); $step->() for 1..$ITERS; return metal_mb() - $m0;
}

my $X = T($H*$W*$Ci, [1,$H,$W,$Ci]);
my $g1 = growth(sub { $m->forward({ data => $X })->to_array_flat });
ok($g1 < 0.3, sprintf("forward misma entrada: Metal crece %.2f MB en %d iter (con fuga: %.1f MB)", $g1, $ITERS, $leak_if));
ok(AI::Telar::Backend::XS::_tensor_has_metal_buf($X->{_native_tensor}), 'la entrada quedó con metal_buf (subida una sola vez)');

my $g2 = growth(sub { my $Xn = T($H*$W*$Ci, [1,$H,$W,$Ci]); $m->forward({ data => $Xn })->to_array_flat });
ok($g2 < 0.3, sprintf("forward entrada nueva: Metal crece %.2f MB en %d iter (con fuga: %.1f MB)", $g2, $ITERS, $leak_if));

done_testing();
