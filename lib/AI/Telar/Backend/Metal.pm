package AI::Telar::Backend::Metal;

use 5.020;
use strict;
use warnings;
use Carp;

our $VERSION = '0.10';   # = AI::Telar (XS_VERSION de la distribución)

# Un backend por proceso: las XSUB de todos van a AI::Telar::Backend::XS.
BEGIN {
    my $b = $AI::Telar::Backend::XS::BACKEND;
    die "AI::Telar::Backend::Metal: el backend '$b' ya está cargado en este proceso (se usa uno por proceso)\n"
        if defined $b && $b ne 'metal';
}
require XSLoader;
XSLoader::load(__PACKAGE__, $VERSION);
$AI::Telar::Backend::XS::BACKEND = 'metal';

# Las XSUB viven en AI::Telar::Backend::XS (paquete común de los backends, B2 2026-11-26). Por compatibilidad
# (t/, tools/, examples/ y código de usuario) también se ven como AI::Telar::Backend::Metal::<nombre>.
{
    no strict 'refs';
    for my $n (keys %AI::Telar::Backend::XS::) {
        next unless defined &{"AI::Telar::Backend::XS::$n"};
        next if defined &{"AI::Telar::Backend::Metal::$n"};
        *{"AI::Telar::Backend::Metal::$n"} = \&{"AI::Telar::Backend::XS::$n"};
    }
}

# Carga de clases puramente-Perl
use AI::Telar::Backend::Metal::Device;
use AI::Telar::Backend::Metal::Context;
use AI::Telar::Backend::Metal::Tensor;
use AI::Telar::Backend::Metal::IntelMacOptimizer;

=head1 NAME

AI::Telar::Backend::Metal - Telar Metal GPU acceleration for Perl

=head1 SYNOPSIS

    use AI::Telar::Backend::Metal;

    my $available = AI::Telar::Backend::Metal::is_available();
    print "Metal GPU acceleration: " . ($available ? "Available" : "Not Available") . "\n";

    my $ctx = AI::Telar::Backend::Metal::get_default_context();

    my $a = AI::Telar::Backend::Metal::Tensor->from_array([[1,2],[3,4]], $ctx);
    my $b = AI::Telar::Backend::Metal::Tensor->from_array([[5,6],[7,8]], $ctx);
    my $c = $a->matmul($b);
    my $res = $c->to_array();

=head1 DESCRIPTION

Bindings de Perl para Telar con aceleración GPU usando Metal/MPS en macOS.

=cut

# Contexto por defecto en caché (Perl-side)
our $_default_context;
our $DEVICE_ID;            # GPU elegida con AI::Telar::set_device (undef: automática)

=head2 get_default_context()

Devuelve un AI::Telar::Backend::Metal::Context inicializado. La GPU es la de
C<AI::Telar::set_device>; si no se eligió, la primera GPU que no maneja
pantalla (C<headless>, p. ej. la segunda FirePro de un Mac Pro), o la 0.

=cut

sub default_device_id {
    return $DEVICE_ID if defined $DEVICE_ID;
    my @d = @{ AI::Telar::Backend::XS::list_devices() // [] };
    for my $i (0 .. $#d) { return $i if $d[$i]{headless} }
    return 0;
}

sub get_default_context {
    unless ($_default_context) {
        # Asegura inicialización vía XSUB
        AI::Telar::Backend::XS::initialize();

        my $device  = AI::Telar::Backend::Metal::Device->new(device_id => default_device_id());
        $_default_context = AI::Telar::Backend::Metal::Context->new($device);
    }
    return $_default_context;
}

# Limpieza automática al terminar el proceso
END {
    eval { AI::Telar::Backend::XS::finalize() };
}

=head1 SEE ALSO

L<AI::Telar::Backend::Metal::Device>,
L<AI::Telar::Backend::Metal::Context>,
L<AI::Telar::Backend::Metal::Tensor>

=head1 AUTHOR

Marcelo Contreras <marcontk@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright (C) 2025

This library is free software; you can redistribute it and/or modify it
under the same terms as Perl itself.

=cut


# API plana de InstanceNorm (arrayrefs NHWC), usada por t/15. Antes era XS sobre la ruta antigua
# (instance_norm_mps_*); ahora va por los kernels sobre buffers del Tensor.
sub instancenorm_forward_gpu  { require AI::Telar::Backend::Metal::Tensor; AI::Telar::Backend::Metal::Tensor::instance_norm_forward_flat(@_) }
sub instancenorm_backward_gpu { require AI::Telar::Backend::Metal::Tensor; AI::Telar::Backend::Metal::Tensor::instance_norm_backward_flat(@_) }

1;