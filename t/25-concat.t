#!/usr/bin/env perl
# t/25-concat.t — concat por canales (eje 3, NHWC) sobre buffers (fase 3).
# Antes: concat_ch buscaba 'mt_concat_forward' (no existe en el XS) y caía a la ruta CPU,
# que sincronizaba toda la GPU (en el AE absorbía ~6.6 ms de 25 ms por forward).
use strict; use warnings;
use Test::More;
use AI::Telar;

my $ctx = AI::Telar->context;
srand(25);
for my $cfg ([1,4,3,1,1], [2,5,4,3,5], [2,7,6,16,16]) {
    my ($N,$H,$W,$CA,$CB) = @$cfg;
    my $P = $N*$H*$W;
    my @a = map { unpack 'f', pack 'f', 2*rand()-1 } 1..$P*$CA;   # float32 exacto: la copia se compara sin tolerancia
    my @b = map { unpack 'f', pack 'f', 2*rand()-1 } 1..$P*$CB;
    my @ref; for my $p (0..$P-1) { push @ref, @a[$p*$CA .. $p*$CA+$CA-1], @b[$p*$CB .. $p*$CB+$CB-1] }
    my $A = AI::Telar::Tensor->from_array([@a], $ctx)->reshape([$N,$H,$W,$CA]);
    my $B = AI::Telar::Tensor->from_array([@b], $ctx)->reshape([$N,$H,$W,$CB]);
    my $tag = "N=$N H=$H W=$W CA=$CA CB=$CB";

    AI::Telar::Backend::XS::fallback_reset();
    my $Y1 = $A->concat_ch($ctx, $B);                               # forma objeto
    SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(AI::Telar::Backend::XS::_tensor_pending($Y1->{_native_tensor}), "$tag: pendiente (no esperó)") }
    is_deeply($Y1->shape, [$N,$H,$W,$CA+$CB], "$tag: shape");
    is_deeply($Y1->to_array_flat, \@ref, "$tag: valores (copia exacta)");
    my $Y2 = AI::Telar::Backend::tensor_class()->concat_ch($ctx, $A, $B);  # forma clase
    is_deeply($Y2->to_array_flat, \@ref, "$tag: forma de clase");
    is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, "$tag: sin fallback");
}
done_testing();
