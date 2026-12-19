package AI::Telar::Backend::Metal::Context;

use 5.020;
use strict;
use warnings;
use Carp;
use Scalar::Util qw(blessed);
use parent 'AI::Telar::Context';   # clase base neutral (B2)

our $VERSION = '0.02';

=head1 NAME

AI::Telar::Backend::Metal::Context - Metal GPU Execution Context
=cut

sub new {
    my ($class, $device) = @_;

    unless ($device && blessed($device) && $device->isa('AI::Telar::Backend::Metal::Device')) {
        croak "Context requires a valid AI::Telar::Backend::Metal::Device";
    }

    my $self = {
        device          => $device,
        _native_context => undef,
        is_active       => 0,
        tensor_count    => 0,
        memory_usage    => 0,   # bytes
    };

    bless $self, $class;
    $self->_initialize();
    return $self;
}

sub _initialize {
    my ($self) = @_;
    my $native_ctx = AI::Telar::Backend::XS::_create_metal_context($self->{device}->get_id());
    unless ($native_ctx) {
        croak "Failed to create Metal context for device " . $self->{device}->get_id();
    }
    $self->{_native_context} = $native_ctx;
    $self->{is_active} = 1;
    return $self;
}

# -------- API pública (lo genérico está en AI::Telar::Context) --------

sub synchronize {
    my ($self) = @_;
    croak "Cannot synchronize inactive context" unless $self->is_active();
    # hazlo opcional si el símbolo XS no existe
    eval { AI::Telar::Backend::Metal::_synchronize_context($self->{_native_context}); 1 } // 1;
    return $self;
}

sub clear_cache {
    my ($self) = @_;
    croak "Cannot clear cache on inactive context" unless $self->is_active();
    eval { AI::Telar::Backend::Metal::_clear_kernel_cache($self->{_native_context}); 1 } // 1;
    return $self;
}

sub set_memory_fraction {
    my ($self, $fraction) = @_;
    unless (defined $fraction && $fraction > 0 && $fraction <= 1.0) {
        croak "Memory fraction must be between 0.0 and 1.0";
    }
    AI::Telar::Backend::Metal::_set_memory_fraction($self->{_native_context}, $fraction);
    return $self;
}

# -------- cleanup --------
sub DESTROY {
    my ($self) = @_;
    if ($self->{is_active} && $self->{_native_context}) {
        AI::Telar::Backend::XS::_destroy_metal_context($self->{_native_context});
        $self->{is_active} = 0;
    }
}

1;