package AI::Telar::Context;
# Clase base neutral del contexto de cómputo (B2, 2026-11-26; métodos comunes desde B3). El contexto de cada backend
# (hoy AI::Telar::Backend::Metal::Context) hereda de ella: el tensor comprueba
# $ctx->isa('AI::Telar::Context') sin depender del backend activo.
use strict;
use warnings;
use Scalar::Util qw(blessed);

our $VERSION = '0.10';

# Lo común a los contextos de los backends (B3, 2026-11-27; antes en Metal::Context). El contexto de un backend
# es un hash con: device (objeto con get_id, get_name, get_memory_size), _native_context (puntero del backend,
# que lee el XS), is_active, tensor_count y memory_usage. El backend define new, DESTROY y lo suyo.

# -------- helpers internos --------
sub _coerce_bytes {
    my ($maybe) = @_;
    # admite: número, undef, o un objeto Tensor (usará ->nbytes si existe)
    if (defined $maybe) {
        if (!ref $maybe) {
            # número/str → a entero no negativo
            my $v = 0 + $maybe;
            return $v < 0 ? 0 : $v;
        } elsif (blessed($maybe) && $maybe->can('nbytes')) {
            my $v = eval { $maybe->nbytes } // 0;
            $v = 0 if $v < 0;
            return $v;
        }
    }
    return 0;
}

sub _add_bytes {
    my ($self, $bytes) = @_;
    $bytes = _coerce_bytes($bytes);
    $self->{memory_usage} = 0 + ($self->{memory_usage} // 0);
    $self->{memory_usage} += $bytes;
}

sub _sub_bytes {
    my ($self, $bytes) = @_;
    $bytes = _coerce_bytes($bytes);
    $self->{memory_usage} = 0 + ($self->{memory_usage} // 0);
    $self->{memory_usage} -= $bytes;
    $self->{memory_usage} = 0 if $self->{memory_usage} < 0; # clamp
}




# -------- API pública --------

sub get_device        { $_[0]->{device} }
sub is_active         { $_[0]->{is_active} }
sub get_memory_usage  { 0 + ($_[0]->{memory_usage} // 0) }
sub get_tensor_count  { 0 + ($_[0]->{tensor_count} // 0) }

sub get_statistics {
    my ($self) = @_;
    my $used     = 0 + ($self->{memory_usage} // 0);
    my $total    = $self->{device}->get_memory_size() || 0;
    my $util_pct = ($total > 0) ? (100.0 * $used / $total) : 0.0;
    return {
        device_name          => $self->{device}->get_name(),
        device_id            => $self->{device}->get_id(),
        is_active            => $self->{is_active},
        tensor_count         => 0 + ($self->{tensor_count} // 0),
        memory_usage_bytes   => $used,
        memory_usage_mb      => sprintf("%.1f", $used / (1024**2)),
        device_memory_total  => $total,
        memory_utilization   => sprintf("%.1f%%", $util_pct),
    };
}

# -------- gestión de recursos (llamadas desde Tensor) --------

sub _register_tensor {
    my ($self, $tensor_or_bytes) = @_;
    $self->{tensor_count} = 0 + ($self->{tensor_count} // 0);
    $self->{tensor_count}++;
    $self->_add_bytes($tensor_or_bytes);
}

sub _unregister_tensor {
    my ($self, $tensor_or_bytes) = @_;
    $self->{tensor_count} = 0 + ($self->{tensor_count} // 0);
    $self->{tensor_count}-- if $self->{tensor_count} > 0;
    $self->_sub_bytes($tensor_or_bytes);   # <-- ya no hace resta con undef
}

sub _get_native_context { $_[0]->{_native_context} }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Context - backend-neutral base class of the compute context

=head1 SYNOPSIS

  my $ctx = AI::Telar->context;
  $ctx->isa('AI::Telar::Context');     # true for any backend's context

=head1 DESCRIPTION

Base class of the backend context (today L<AI::Telar::Backend::Metal::Context>). Tensor constructors accept
any object of this class. See F<docs/DISENO-backend-portable.md>.

=cut
