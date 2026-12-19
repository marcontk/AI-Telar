#!/usr/bin/env perl
# t/20-gpu-paths.t
# Verifica QUÉ ruta se ejecuta (no los valores; eso lo cubren t/10..t/16), usando el
# contador de fallbacks del XS. Cada op que tiene ruta GPU debe correr sin fallback.
# Nota: el fallback a CPU es intencional en máquinas sin soporte; en este Mac se espera GPU.
use strict; use warnings;
use Test::More;
use AI::Telar;

my $ctx = AI::Telar->context;
ok($ctx, 'contexto Metal');
ok(AI::Telar::Backend::XS->can('fallback_stats'), 'fallback_stats disponible');

srand(7);
sub T { my ($shape) = @_; my $n = 1; $n *= $_ for @$shape;
        AI::Telar::Tensor->from_array([ map { 2*rand()-1 } 1..$n ], $ctx)->reshape($shape) }

# Corre $code y verifica que NO hubo fallback para las ops listadas
sub on_gpu {
    my ($name, $code) = @_;
    AI::Telar::Backend::XS::fallback_reset();
    my $ok = eval { $code->(); 1 };
    my $fb = AI::Telar::Backend::XS::fallback_stats();
    if (!$ok) { fail("$name: murió: $@"); return }
    is_deeply($fb, {}, "$name: sin fallback a CPU")
        or diag "fallbacks: " . join(', ', map { "$_=$fb->{$_}" } sort keys %$fb);
}
# Corre $code y verifica que SÍ cayó a CPU en $op (casos sin ruta GPU, por diseño)
sub on_cpu {
    my ($name, $op, $code) = @_;
    AI::Telar::Backend::XS::fallback_reset();
    eval { $code->(); 1 } or do { fail("$name: murió: $@"); return };
    ok((AI::Telar::Backend::XS::fallback_stats()->{$op} // 0) > 0, "$name: CPU por diseño ($op)");
}

for my $C (1, 2, 3, 5) {
    my $X  = T([1,7,6,$C]);
    my $B  = T([1,7,6,$C]);
    my $Wc = T([3,3,$C,4]);

    on_gpu("conv2d SAME C=$C",          sub { $X->conv2d($Wc, stride=>[1,1], padding=>'SAME') });
    on_gpu("conv2d VALID s=2 C=$C",     sub { $X->conv2d($Wc, stride=>[2,2], padding=>'VALID') });
    on_gpu("conv2d_backward SAME C=$C", sub {
        my $Y = $X->conv2d($Wc, stride=>[1,1], padding=>'SAME');
        $X->conv2d_backward($Wc, T($Y->shape), stride=>[1,1], padding=>'SAME') });
    on_gpu("conv2d_transpose C=$C",     sub { $X->conv2d_transpose(T([3,3,$C,4]), stride=>[2,2], padding=>'VALID') });
    on_gpu("maxpool VALID C=$C",        sub { $X->max_pool2d([2,2], stride=>[2,2], padding=>'VALID') });
    on_gpu("maxpool bwd C=$C",          sub {
        my $Y = $X->max_pool2d([2,2], stride=>[2,2], padding=>'VALID');
        AI::Telar::Backend::tensor_class()->maxpool2d_backward(ctx=>$ctx, dY=>T($Y->shape), X=>$X, pool=>[2,2], stride=>[2,2]) });
    on_gpu("avgpool VALID C=$C",        sub { $X->avg_pool2d([2,2], stride=>[2,2], padding=>'VALID') });
    on_gpu("upsample2x fwd+bwd C=$C",   sub { my $U = $X->upsample2x; T($U->shape)->upsample2x_backward });
    on_gpu("eltwise add/sub/mul/div C=$C", sub { $X->add($B); $X->sub($B); $X->mul($B); $X->div($B->add(T($B->shape))) });
    on_gpu("eltwise sqrt C=$C",        sub { $X->mul($X)->sqrt });
    on_gpu("relu / relu_backward C=$C", sub { $X->relu; $X->relu_backward($B) });
    on_gpu("instance_norm C=$C",        sub { $X->instance_norm([(1) x $C], [(0) x $C], 1e-5) });

    # (2026-11-22) max_pool2d/avg_pool2d van por pool2d sobre buffers: SAME también corre en GPU
    on_gpu("maxpool SAME C=$C",        sub { $X->max_pool2d([3,3], stride=>[2,2], padding=>'SAME') });
    on_gpu("avgpool SAME C=$C",        sub { $X->avg_pool2d([3,3], stride=>[2,2], padding=>'SAME') });
}
on_gpu("matmul 16x9*9x5", sub { T([16,9])->matmul(T([9,5])) });

done_testing();
