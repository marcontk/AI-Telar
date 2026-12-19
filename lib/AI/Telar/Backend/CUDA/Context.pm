package AI::Telar::Backend::CUDA::Context;
# Contexto del backend CUDA (C1, 2026-12-06). Lo común (contadores, get_statistics, ...) está en AI::Telar::Context.
use 5.020;
use strict;
use warnings;
use Carp;
use parent 'AI::Telar::Context';

our $VERSION = '0.10';

sub new {
    my ($class, $device_id) = @_;
    $device_id //= 0;
    my $d = AI::Telar::Backend::XS::list_devices() // [];
    croak "CUDA: dispositivo $device_id no existe" unless $d->[$device_id];
    my $native = AI::Telar::Backend::XS::_create_metal_context($device_id)   # nombre histórico del XS
        or croak "CUDA: no se pudo crear el contexto en el dispositivo $device_id";
    my $self = bless {
        device          => AI::Telar::Backend::CUDA::Device->new($device_id, $d->[$device_id]),
        _native_context => $native,
        is_active       => 1,
        tensor_count    => 0,
        memory_usage    => 0,
    }, $class;
    return $self;
}

sub synchronize { $_[0] }   # leer un tensor desde la CPU ya espera al stream (mt_tensor_in)
sub clear_cache { $_[0] }

sub DESTROY {
    my ($self) = @_;
    if ($self->{is_active} && $self->{_native_context}) {
        AI::Telar::Backend::XS::_destroy_metal_context($self->{_native_context});
        $self->{is_active} = 0;
    }
}

package AI::Telar::Backend::CUDA::Device;
# Dispositivo del backend CUDA: lo que el contexto y AI::Telar::Backend::set_device le piden.
sub new             { my ($class, $id, $info) = @_; bless { id => $id, info => $info }, $class }
sub get_id          { $_[0]{id} }
sub get_name        { $_[0]{info}{name} }
sub get_memory_size { $_[0]{info}{memory} }
sub get_info        { +{ %{ $_[0]{info} }, id => $_[0]{id} } }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Backend::CUDA::Context - compute context of the CUDA backend

=head1 DESCRIPTION

Subclass of L<AI::Telar::Context>. Created by C<AI::Telar::Backend::CUDA::get_default_context>.

=cut
