package AI::Telar::Tensor;
# Nombre neutral del tensor (2026-11-22). Es la clase base del tensor del backend
# (hoy AI::Telar::Backend::Native::Tensor, que hereda de ella): $t->isa('AI::Telar::Tensor') vale para
# cualquier backend, y los constructores llamados sobre esta clase crean un tensor del backend activo.
use strict;
use warnings;
use Carp ();
use AI::Telar::Backend;

our $NO_UPLOAD = 0;   # Module->forward lo activa: prohíbe subir datos del host a la GPU dentro de un frame

for my $m (qw(new from_array from_array_flat from_pdl_packed from_packed zeros ones random scalar_tensor matmul_impl optim_step_multi)) {
    no strict 'refs';
    *{$m} = sub {
        my $class = shift;
        my $tc = AI::Telar::Backend::tensor_class();
        Carp::croak("AI::Telar::Tensor->$m: el backend no lo implementa") unless $tc->can($m) && $tc->can($m) != \&{"AI::Telar::Tensor::$m"};
        return $tc->$m(@_);
    };
}

require AI::Telar::Backend::Native::Tensor;   # clase del tensor de los backends nativos (hereda de esta)

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Tensor - backend-neutral tensor class

=head1 SYNOPSIS

  my $t = AI::Telar::Tensor->from_pdl_packed($pdl, $ctx, [$N, $H, $W, $C]);
  $t->isa('AI::Telar::Tensor');        # true for any backend's tensor

=head1 DESCRIPTION

Base class of the backend tensor (today L<AI::Telar::Backend::Native::Tensor>, used by the Metal and CPU backends). Constructors called on this
class (C<new>, C<from_array>, C<from_array_flat>, C<from_pdl_packed>, C<from_packed>, C<zeros>, C<ones>,
C<random>, C<scalar_tensor>) build a tensor of the active backend. See F<docs/DISENO-backend-portable.md>.

=cut
