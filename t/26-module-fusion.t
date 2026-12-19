#!/usr/bin/env perl
# t/26-module-fusion.t
# Fusiones de Module::forward contra referencia en Perl.
# Bugs corregidos 2026-11-19:
#   - Conv -> relu calculaba relu(conv) + b   (bias se sumaba DESPUÉS de la relu)
#   - Conv -> IN -> relu y IN -> relu omitían la relu (instance_norm_named ignoraba relu=>1)
use strict; use warnings;
use Test::More;
use List::Util qw(max sum);
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;

my $ctx = AI::Telar->context;

sub T  { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a],$ctx)->reshape($s) }
sub f32 { [ unpack 'f*', pack 'f*', @{$_[0]} ] }

# conv 3x3 SAME stride 1, NHWC, N=1, pesos [K,K,Ci,Co]
sub conv_ref {
    my ($x,$H,$W,$Ci,$w,$K,$Co,$b) = @_;
    my $p = int(($K-1)/2);
    my @y;
    for my $i (0..$H-1) { for my $j (0..$W-1) { for my $o (0..$Co-1) {
        my $a = $b ? $b->[$o] : 0;
        for my $ky (0..$K-1) { my $ii = $i+$ky-$p; next if $ii<0||$ii>=$H;
          for my $kx (0..$K-1) { my $jj = $j+$kx-$p; next if $jj<0||$jj>=$W;
            $a += $x->[($ii*$W+$jj)*$Ci+$_] * $w->[(($ky*$K+$kx)*$Ci+$_)*$Co+$o] for 0..$Ci-1 }}
        $y[($i*$W+$j)*$Co+$o] = $a }}}
    return \@y;
}
sub in_ref {   # gamma=1, beta=0
    my ($x,$HW,$C,$eps) = @_;
    my @y = @$x;
    for my $c (0..$C-1) {
        my @v = map { $x->[$_*$C+$c] } 0..$HW-1;
        my $m = sum(@v)/@v; my $var = sum(map { ($_-$m)**2 } @v)/@v;
        $y[$_*$C+$c] = ($x->[$_*$C+$c]-$m)/sqrt($var+$eps) for 0..$HW-1;
    }
    return \@y;
}
sub relu_ref { [ map { $_ > 0 ? $_ : 0 } @{$_[0]} ] }

srand(26);
my ($H,$W,$Ci,$Co,$K) = (6,5,3,4,3);
my $x = f32([ map { 2*rand()-1 }     1..$H*$W*$Ci ]);
my $w = f32([ map { 0.4*rand()-0.2 } 1..$K*$K*$Ci*$Co ]);
# bias grande y de ambos signos: relu(conv)+b y relu(conv+b) difieren claramente
my $b = f32([ map { (-1)**$_ * 0.5 } 1..$Co ]);

my @cases = (
  [ 'Conv+bias',          sub { $_[0] },                                         sub { conv_ref($x,$H,$W,$Ci,$w,$K,$Co,$b) } ],
  [ 'Conv -> relu',       sub { $_[1]->Activation($_[0], name=>'a1') },          sub { relu_ref(conv_ref($x,$H,$W,$Ci,$w,$K,$Co,$b)) } ],
  [ 'Conv -> IN',         sub { $_[1]->InstanceNorm($_[0], name=>'n1') },        sub { in_ref(conv_ref($x,$H,$W,$Ci,$w,$K,$Co,$b),$H*$W,$Co,1e-5) } ],
  [ 'Conv -> IN -> relu', sub { $_[1]->Activation($_[1]->InstanceNorm($_[0], name=>'n1'), name=>'a1') },
                          sub { relu_ref(in_ref(conv_ref($x,$H,$W,$Ci,$w,$K,$Co,$b),$H*$W,$Co,1e-5)) } ],
  [ 'Conv -> sigmoid',    sub { $_[1]->Activation($_[0], name=>'a1', act_type=>'sigmoid') },
                          sub { [ map { 1/(1+exp(-$_)) } @{ conv_ref($x,$H,$W,$Ci,$w,$K,$Co,$b) } ] } ],
);

for my $c (@cases) {
    my ($tag, $build, $ref) = @$c;
    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my $d  = $G->Input(name=>'data', shape=>[1,$H,$W,$Ci]);
    my $cv = $D->Convolution($d, name=>'c1', kernel=>[$K,$K], num_filter=>$Co, pad=>'SAME');
    $build->($cv, $D);
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->{params}{c1_W} = T($w, [$K,$K,$Ci,$Co]);
    $m->{params}{c1_b} = T($b, [$Co]);
    $m->bind(data_shapes=>[['data',[1,$H,$W,$Ci]]], for_training=>0);
    my $out = eval { $m->forward({ data => T($x, [1,$H,$W,$Ci]) }) };
    if (!$out) { fail("$tag: forward murió: $@"); next }
    my $r = $ref->(); my $g = $out->to_array_flat;
    is(scalar(@$g), scalar(@$r), "$tag: tamaño");
    my $err = max map { abs($g->[$_]-$r->[$_]) } 0..$#$r;
    ok($err <= 1e-4, "$tag: valores") or diag sprintf("max err=%.3e", $err);
}

# InstanceNorm -> relu suelto (sin conv antes), vía Module
{
    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name=>'data', shape=>[1,$H,$W,$Ci]);
    $D->Activation($D->InstanceNorm($d, name=>'n0'), name=>'a0');
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->bind(data_shapes=>[['data',[1,$H,$W,$Ci]]], for_training=>0);
    my $g = $m->forward({ data => T($x, [1,$H,$W,$Ci]) })->to_array_flat;
    my $r = relu_ref(in_ref($x,$H*$W,$Ci,1e-5));
    my $err = max map { abs($g->[$_]-$r->[$_]) } 0..$#$r;
    ok($err <= 1e-4, 'IN -> relu (sin conv): valores') or diag sprintf("max err=%.3e", $err);
}

# API directa: instance_norm(gamma=>..., relu=>1) ya no ignora relu
{
    my $t = T($x, [1,$H,$W,$Ci]);
    my $g = $t->instance_norm(gamma=>1.0, beta=>0.0, eps=>1e-5, relu=>1)->to_array_flat;
    ok(!(grep { $_ < 0 } @$g), 'instance_norm(relu=>1): sin negativos');
}

done_testing();
