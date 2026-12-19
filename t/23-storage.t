#!/usr/bin/env perl
# t/23-storage.t — fase 1a (docs/DISENO-memoria-gpu.md): propiedad del almacenamiento.
# Vistas (view_2d_as_nhwc1 / view_nhwc1_as_2d) comparten data con su base:
#   - destruir la vista NO debe liberar la data del base (antes: free(data) -> double free)
#   - la vista mantiene vivo al base aunque el usuario suelte el base
use strict; use warnings;
use Test::More;
use AI::Telar;

my $ctx = AI::Telar->context;
my ($B,$D) = (3,5);
my @v = map { $_ * 0.5 } 1..$B*$D;

for my $round (1..20) {   # repetir: un double free / use-after-free suele aparecer tras varias vueltas
    my $A = AI::Telar::Tensor->from_array([@v], $ctx)->reshape([$B,$D]);
    {
        my $V = $A->view_2d_as_nhwc1;
        is_deeply($V->shape, [1,1,$B,$D], "ronda $round: shape de la vista") if $round == 1;
        is_deeply($V->to_array_flat, \@v, "ronda $round: la vista ve los datos del base") if $round == 1;
    }   # aquí se destruye la vista
    is_deeply($A->to_array_flat, \@v, "ronda $round: el base sigue intacto tras destruir la vista");

    my $V2 = $A->view_2d_as_nhwc1->view_nhwc1_as_2d;     # vista de vista
    undef $A;                                            # el usuario suelta el base
    is_deeply($V2->to_array_flat, \@v, "ronda $round: la vista sigue válida tras soltar el base");
}

# --- fase 1b: los constructores crean almacenamiento METAL (MTLBuffer Shared, data = alias) ---
my %S = (HOST => 0, METAL => 1, VIEW => 2);
sub st { AI::Telar::Backend::XS::_tensor_storage($_[0]->{_native_tensor}) }
my $F  = AI::Telar::Tensor->from_array([@v], $ctx)->reshape([$B,$D]);
my $Z  = AI::Telar::Tensor->zeros([$B,$D], $ctx);
is(st($F), $S{METAL}, 'from_array -> METAL');
is(st($Z), $S{METAL}, 'zeros -> METAL');
is(st($F->view_2d_as_nhwc1), $S{VIEW}, 'vista -> VIEW');
ok(AI::Telar::Backend::XS::_tensor_has_metal_buf($F->{_native_tensor}), 'from_array ya trae metal_buf');
is_deeply($F->to_array_flat, \@v, 'datos METAL legibles desde Perl');
is_deeply($Z->to_array_flat, [ (0) x ($B*$D) ], 'zeros en METAL valen 0');
# _make_gpu_buffer_from_host sobre METAL: devuelve el mismo buffer (sin copia)
my $b1 = AI::Telar::Backend::XS::_make_gpu_buffer_from_host($ctx->_get_native_context, $F->{_native_tensor});
my $b2 = AI::Telar::Backend::XS::_make_gpu_buffer_from_host($ctx->_get_native_context, $F->{_native_tensor});
is($b1, $b2, 'make_gpu_buffer sobre METAL no crea otro buffer');

done_testing();
