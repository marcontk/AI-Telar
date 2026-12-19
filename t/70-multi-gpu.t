#!/usr/bin/env perl
# t/70-multi-gpu.t — las mismas operaciones en dos GPU del mismo proceso (Mac Pro: dos FirePro D300).
# Los pipelines compilados se guardan en cachés; uno compilado para una GPU no sirve en la otra.
# Alterna GPU 0 -> 1 -> 0 y compara cada resultado contra PDL. Se salta con una sola GPU.
use strict; use warnings;
BEGIN {   # prueba exclusiva de Metal (B3): con otro backend se omite
    require AI::Telar::Backend;   # el backend que queda activo (TELAR_BACKEND, o el primero que carga)
    if (AI::Telar::Backend::active() ne 'metal') { print "1..0 # SKIP varias GPU: Metal\n"; exit 0 }
}
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Backend::Metal::Device;
use AI::Telar::Backend::Metal::Context;

my $devs = AI::Telar::list_devices();
plan skip_all => 'se necesitan dos GPU' unless ref $devs eq 'ARRAY' && @$devs >= 2;

my $TC = 'AI::Telar::Backend::Metal::Tensor';
my @ctx = map { AI::Telar::Backend::Metal::Context->new(AI::Telar::Backend::Metal::Device->new(device_id => $_)) } 0, 1;
CORE::srand(70);

sub T { my ($c, $p, @s) = @_; $TC->from_pdl_packed($p->float, $c, [@s]) }
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = $t->to_packed;
    $p->upd_data;
    return $p->double;
}

my $a  = random(double, 8, 5, 3) * 2 - 1;     # [3,5,8]
my $b  = random(double, 8) * 2 - 1;           # [8]
my $m1 = random(double, 6, 5, 3) * 2 - 1;     # [3,5,6]
my $m2 = random(double, 4, 6, 3) * 2 - 1;     # [3,6,4]

my %case = (
    'broadcast add' => [ sub { T($_[0], $a, 3, 5, 8)->add(T($_[0], $b, 8)) }, $a + $b ],
    'exp'           => [ sub { T($_[0], $a, 3, 5, 8)->exp }, exp($a) ],
    'reduce_sum'    => [ sub { T($_[0], $a, 3, 5, 8)->reduce_sum(axis => -1) }, $a->sumover ],
    'matmul lotes'  => [ sub { T($_[0], $m1, 3, 5, 6)->matmul(T($_[0], $m2, 3, 6, 4)) },
                         do { my $r = zeroes(4, 5, 3); $r->slice(":,:,($_)") .= $m1->slice(":,:,($_)") x $m2->slice(":,:,($_)") for 0 .. 2; $r } ],
    'layer_norm'    => [ sub { scalar T($_[0], $a, 3, 5, 8)->layer_norm },
                         do { my $c = $a - $a->average->dummy(0); $c / sqrt(($c * $c)->average + 1e-5)->dummy(0) } ],
);
for my $name (sort keys %case) {
    my ($code, $want) = @{ $case{$name} };
    for my $g (0, 1, 0) {
        my $err = max(abs(back($code->($ctx[$g])) - $want));
        ok($err < 1e-4, "$name en GPU $g") or diag("error máximo $err");
    }
}

# Operaciones sin referencia simple en PDL: el resultado debe ser idéntico en GPU 1, GPU 0 y GPU 1
# (un pipeline compilado para la otra GPU da valores sin sentido, no pequeñas diferencias).
{
    my $x  = random(double, 3, 6, 6, 2) * 2 - 1;      # [2,6,6,3] NHWC
    my $w  = random(double, 4, 3, 3, 3) * 0.5 - 0.25;  # [3,3,3,4] HWIO
    my $dy = random(double, 4, 6, 6, 2) * 2 - 1;      # [2,6,6,4]
    my $g  = random(double, 3) + 0.5;  my $bb = random(double, 3) - 0.5;
    my %op = (
        'instance_norm'      => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->instance_norm(gamma => T($c, $g, 3), beta => T($c, $bb, 3), eps => 1e-5) },
        'instance_norm_bwd'  => sub { my $c = shift; (T($c, $x, 2, 6, 6, 3)->instance_norm_bwd(T($c, $x, 2, 6, 6, 3), gamma => T($c, $g, 3), eps => 1e-5))[0] },
        'batch_norm_train'   => sub { my $c = shift; (T($c, $x, 2, 6, 6, 3)->batch_norm_train(T($c, $g, 3), T($c, $bb, 3)))[0] },
        'softmax_ch'         => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->softmax_ch },
        'pool2d max'         => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->pool2d(mode => 'max', kernel => [2, 2]) },
        'pool2d avg bwd'     => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->pool2d_backward(T($c, $x->slice(':,0:2,0:2,:')->sever, 2, 3, 3, 3)->mul(1), mode => 'avg', kernel => [2, 2]) },
        'conv2d'             => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->conv2d(T($c, $w, 3, 3, 3, 4), padding => 'SAME') },
        'conv2d dx'          => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->conv2d_backward_dx(T($c, $w, 3, 3, 3, 4), T($c, $dy, 2, 6, 6, 4), padding => 'SAME') },
        'conv2d dw'          => sub { my $c = shift; T($c, $x, 2, 6, 6, 3)->conv2d_backward_dw(T($c, $w, 3, 3, 3, 4), T($c, $dy, 2, 6, 6, 4), padding => 'SAME') },
    );
    for my $name (sort keys %op) {
        my @r = map { back($op{$name}->($ctx[$_])) } 1, 0, 1;
        my $d = max(abs($r[0] - $r[1])) + max(abs($r[2] - $r[1]));
        ok($d < 1e-4, "$name: igual en GPU 1, 0 y 1") or diag("diferencia $d");
    }
}

done_testing;
