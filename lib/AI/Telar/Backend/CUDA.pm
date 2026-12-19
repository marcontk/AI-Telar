package AI::Telar::Backend::CUDA;
# Backend CUDA de Telar (fase C, C1 2026-12-06): carga el XS común compilado contra backend-cuda/cuda_impl.cu.
# Se elige con TELAR_BACKEND=cuda, use AI::Telar backend => 'cuda' o AI::Telar::Backend::set_backend('cuda');
# sin elección, va después de Metal y antes de CPU. Ver docs/DISENO-backend-portable.md §11.
use 5.020;
use strict;
use warnings;

our $VERSION = '0.10';   # = AI::Telar (XS_VERSION de la distribución)

# Un backend por proceso: las XSUB de todos van a AI::Telar::Backend::XS.
BEGIN {
    my $b = $AI::Telar::Backend::XS::BACKEND;
    die "AI::Telar::Backend::CUDA: el backend '$b' ya está cargado en este proceso (se usa uno por proceso)\n"
        if defined $b && $b ne 'cuda';
    # Sin GPU NVIDIA no se carga el XS: así la elección automática sigue con CPU sin dejar XSUB de CUDA definidas.
    die "AI::Telar::Backend::CUDA: no hay GPU NVIDIA (/dev/nvidia*)\n" unless glob('/dev/nvidia[0-9]*');
}
require XSLoader;
XSLoader::load(__PACKAGE__, $VERSION);
AI::Telar::Backend::XS::is_available()
    or die "AI::Telar::Backend::CUDA: el runtime de CUDA no ve ninguna GPU\n";
$AI::Telar::Backend::XS::BACKEND = 'cuda';

# `use` (en compilación, antes de XSLoader::load, como en Metal.pm y CPU.pm): el tensor debe compilarse antes de que
# existan las XSUB, porque tienen prototipos y algunas llamadas les pasan listas.
use AI::Telar::Backend::CUDA::Context;
use AI::Telar::Backend::Native::Tensor ();

our $_default_context;
our $DEVICE_ID;            # dispositivo elegido con AI::Telar::set_device

sub default_device_id { defined $DEVICE_ID ? $DEVICE_ID : 0 }

sub get_default_context {
    unless ($_default_context) {
        AI::Telar::Backend::XS::initialize();
        $_default_context = AI::Telar::Backend::CUDA::Context->new(default_device_id());
    }
    return $_default_context;
}

END { eval { AI::Telar::Backend::XS::finalize() } }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Backend::CUDA - CUDA backend of AI::Telar

=head1 SYNOPSIS

  use AI::Telar backend => 'cuda';     # or TELAR_BACKEND=cuda
  my $ctx = AI::Telar->context;        # AI::Telar::Backend::CUDA::Context

=head1 DESCRIPTION

Backend for NVIDIA GPUs (F<backend-cuda/cuda_impl.cu>), with the same XS layer as the Metal and CPU backends.
One backend is used per process. See L<AI::Telar::Backend> and F<docs/DISENO-backend-portable.md>.

=cut
