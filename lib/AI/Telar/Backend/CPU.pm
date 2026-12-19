package AI::Telar::Backend::CPU;
# Backend de CPU de Telar (fase B, B3 2026-11-27): carga el XS común compilado contra backend-cpu/cpu_impl.c.
# Es el backend de referencia y la ruta en Linux sin GPU. Se elige con TELAR_BACKEND=cpu,
# use AI::Telar backend => 'cpu' o AI::Telar::Backend::set_backend('cpu').
use 5.020;
use strict;
use warnings;

our $VERSION = '0.10';   # = AI::Telar (XS_VERSION de la distribución)

# Un backend por proceso: las XSUB de todos van a AI::Telar::Backend::XS.
BEGIN {
    my $b = $AI::Telar::Backend::XS::BACKEND;
    die "AI::Telar::Backend::CPU: el backend '$b' ya está cargado en este proceso (se usa uno por proceso)\n"
        if defined $b && $b ne 'cpu';
}
require XSLoader;
XSLoader::load(__PACKAGE__, $VERSION);
$AI::Telar::Backend::XS::BACKEND = 'cpu';

# `use` (en compilación, antes de XSLoader::load, como en Metal.pm): el tensor debe compilarse antes de que existan
# las XSUB, porque tienen prototipos y algunas llamadas les pasan listas.
use AI::Telar::Backend::CPU::Context;
use AI::Telar::Backend::Native::Tensor ();

our $_default_context;
our $DEVICE_ID;            # dispositivo elegido con AI::Telar::set_device (en CPU solo hay el 0)

sub default_device_id { defined $DEVICE_ID ? $DEVICE_ID : 0 }

sub get_default_context {
    unless ($_default_context) {
        AI::Telar::Backend::XS::initialize();
        $_default_context = AI::Telar::Backend::CPU::Context->new(default_device_id());
    }
    return $_default_context;
}

END { eval { AI::Telar::Backend::XS::finalize() } }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Backend::CPU - CPU backend of AI::Telar

=head1 SYNOPSIS

  use AI::Telar backend => 'cpu';      # or TELAR_BACKEND=cpu
  my $ctx = AI::Telar->context;        # AI::Telar::Backend::CPU::Context

=head1 DESCRIPTION

Reference backend in plain C (F<backend-cpu/cpu_impl.c>), with the same XS layer as the Metal backend. One backend
is used per process. See L<AI::Telar::Backend> and F<docs/DISENO-backend-portable.md>.

=cut
