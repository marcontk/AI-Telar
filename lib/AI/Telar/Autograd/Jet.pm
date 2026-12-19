package AI::Telar::Autograd::Jet;
# Modo directo de orden 2 sobre AI::Telar::Autograd: lleva (u, du/dx, d2u/dx2) a la vez.
#
# Para qué: en un PINN la pérdida contiene derivadas de la red respecto de su ENTRADA (u_x, u_xx), y además
# tiene que ser derivable respecto de los PESOS. El autograd de Telar da la primera derivada respecto de la
# entrada, pero su backward devuelve tensores sin grafo, así que no se puede derivar dos veces.
#
# La salida: en vez de derivar hacia atrás dos veces, se propagan las derivadas hacia adelante. Cada jet guarda
# tres variables del autograd —el valor y sus dos derivadas— y cada operación aplica la regla de la cadena:
#
#   y = f(z)   ->   y' = f'(z) z'   ,   y'' = f''(z) (z')^2 + f'(z) z''
#
# Las tres componentes son variables normales, así que la pérdida que las use sigue siendo derivable respecto
# de los pesos con el autograd de siempre. No toca el motor.
#
# Con una o dos coordenadas de entrada —el caso de un PINN— esto además cuesta menos que derivar dos veces
# hacia atrás: el costo del modo directo crece con el número de entradas, no con el de parámetros.
#
#   use AI::Telar::Autograd qw(var constant param);
#   use AI::Telar::Autograd::Jet;
#
#   my $x = constant($xp);                             # puntos de colocación, [N, 1]
#   my $j = AI::Telar::Autograd::Jet->seed($x);        # (x, 1, 0)
#   $j = $j->linear($W1, $b1)->tanh->linear($W2, $b2); # la red, aplicada al jet
#   my $res  = $j->d2->sub($f);                        # u'' - f(x)
#   my $loss = $res->square->mean;
#   $loss->backward;                                   # gradiente respecto de W1, b1, W2, b2
use strict;
use warnings;
use Carp;
use Scalar::Util qw(blessed);

our $VERSION = '0.01';

sub new {
    my ($class, $v, $d1, $d2) = @_;
    return bless { v => $v, d1 => $d1, d2 => $d2 }, ref($class) || $class;
}

# seed($x, $dir?): la variable independiente. $x es una variable constante [N, D]; $dir (opcional, misma forma)
# es la dirección de la derivada, por omisión todo unos. Con D = 1 eso es d/dx; con D > 1, la derivada
# direccional: para d/dx_k pasa $dir con 1 en la columna k y 0 en el resto.
sub seed {
    my ($class, $x, $dir) = @_;
    croak "Jet->seed: se espera una variable de AI::Telar::Autograd" unless blessed($x) && $x->can('mul');
    my $zero = $x->mul(0);
    return $class->new($x, defined $dir ? $dir : $zero->add(1), $zero);
}

# const($v): algo que no depende de la variable independiente (derivadas nulas)
sub const {
    my ($class, $v) = @_;
    unless (blessed($v)) { require AI::Telar::Autograd; $v = AI::Telar::Autograd::constant($v) }
    my $zero = $v->mul(0);
    return $class->new($v, $zero, $zero);
}

sub value { $_[0]{v} }
sub d1    { $_[0]{d1} }
sub d2    { $_[0]{d2} }

sub _lift { my ($self, $o) = @_; blessed($o) && $o->isa(__PACKAGE__) ? $o : ref($self)->const($o) }

# --------- afines: la derivada pasa por la misma matriz, sin el sesgo ---------
sub linear {
    my ($self, $W, $b) = @_;
    return ref($self)->new(defined $b ? $self->{v}->matmul($W)->add($b) : $self->{v}->matmul($W),
                           $self->{d1}->matmul($W), $self->{d2}->matmul($W));
}

sub scale {      # por un número
    my ($self, $k) = @_;
    return ref($self)->new(map { $self->{$_}->mul($k) } qw(v d1 d2));
}

# --------- suma y producto ---------
sub add {
    my ($self, $o) = @_; $o = $self->_lift($o);
    return ref($self)->new(map { $self->{$_}->add($o->{$_}) } qw(v d1 d2));
}
sub sub {
    my ($self, $o) = @_; $o = $self->_lift($o);
    return ref($self)->new(map { $self->{$_}->sub($o->{$_}) } qw(v d1 d2));
}
sub mul {        # (ab)'' = a'' b + 2 a' b' + a b''
    my ($self, $o) = @_; $o = $self->_lift($o);
    my ($p, $q) = ($self, $o);
    return ref($self)->new($p->{v}->mul($q->{v}),
                           $p->{d1}->mul($q->{v})->add($p->{v}->mul($q->{d1})),
                           $p->{d2}->mul($q->{v})->add($p->{v}->mul($q->{d2}))
                               ->add($p->{d1}->mul($q->{d1})->mul(2)));
}

# --------- no lineales elementales: y' = f' z', y'' = f'' (z')^2 + f' z'' ---------
sub _chain {
    my ($self, $y, $f1, $f2) = @_;                                  # f1 = f'(z), f2 = f''(z)
    return ref($self)->new($y, $f1->mul($self->{d1}),
                           $f2->mul($self->{d1}->square)->add($f1->mul($self->{d2})));
}

sub tanh {       # f' = 1 - y^2 ,  f'' = -2 y (1 - y^2)
    my ($self) = @_;
    my $y  = $self->{v}->tanh;
    my $f1 = $y->square->neg->add(1);
    return $self->_chain($y, $f1, $y->mul($f1)->mul(-2));
}

sub sigmoid {    # f' = y (1 - y) ,  f'' = f' (1 - 2 y)
    my ($self) = @_;
    my $y  = $self->{v}->sigmoid;
    my $f1 = $y->mul($y->neg->add(1));
    return $self->_chain($y, $f1, $f1->mul($y->mul(-2)->add(1)));
}

sub neg {       # -u, con sus derivadas
    my ($self) = @_;
    return ref($self)->new(map { $self->{$_}->neg } qw(v d1 d2));
}

sub sin {        # f' = cos z ,  f'' = -sin z
    my ($self) = @_;
    my $z = $self->{v};
    return $self->_chain($z->sin, $z->cos, $z->sin->neg);
}

sub cos {        # f' = -sin z ,  f'' = -cos z
    my ($self) = @_;
    my $z = $self->{v};
    my $y = $z->cos;
    return $self->_chain($y, $z->sin->neg, $y->neg);
}

sub exp {        # f' = f'' = y
    my ($self) = @_;
    my $y = $self->{v}->exp;
    return $self->_chain($y, $y, $y);
}

sub square {     # f' = 2 z ,  f'' = 2
    my ($self) = @_;
    my $z = $self->{v};
    return $self->_chain($z->square, $z->mul(2), $z->mul(0)->add(2));
}

1;

__END__

=head1 NAME

AI::Telar::Autograd::Jet - second-order forward-mode derivatives, for physics-informed networks

=head1 SYNOPSIS

  use AI::Telar::Autograd qw(constant param);
  use AI::Telar::Autograd::Jet;

  my $j = AI::Telar::Autograd::Jet->seed(constant($x));     # (x, 1, 0), x of shape [N, 1]
  $j = $j->linear($W1, $b1)->tanh->linear($W2, $b2);        # the network, applied to the jet
  my $loss = $j->d2->sub($f)->square->mean;                 # residual of  u'' = f(x)
  $loss->backward;                                          # gradients of the weights, as usual

=head1 DESCRIPTION

A physics-informed network needs derivatives of its output with respect to its B<input> inside the loss, and
that loss must still be differentiable with respect to the B<weights>. Telar's reverse-mode autograd gives the
first input derivative, but its backward pass returns plain tensors with no graph attached, so it cannot be
differentiated a second time.

This module takes the other road: instead of going backwards twice, it carries the derivatives forward. A jet
holds three ordinary autograd variables - the value and its first two derivatives with respect to one input
direction - and every operation applies the chain rule

  y = f(z)   ->   y' = f'(z) z'   ,   y'' = f''(z) (z')^2 + f'(z) z''

Because the three components are ordinary variables, a loss built from C<d2> is differentiated with respect to
the weights by the existing engine. Nothing in the autograd needs to change.

For one or two input coordinates - which is the PINN case - this is also cheaper than a double backward pass:
forward mode costs one pass per input direction, and does not grow with the number of parameters.

=head2 Methods

=over

=item AI::Telar::Autograd::Jet->seed($x, $dir?)

The independent variable: C<< ($x, $dir, 0) >>. C<$x> is a constant variable of shape C<[N, D]>; C<$dir>
defaults to all ones. With C<D = 1> that is C<d/dx>. With C<D > 1> it is the directional derivative, so pass a
C<$dir> that is 1 in column k and 0 elsewhere to get C<d/dx_k>.

=item AI::Telar::Autograd::Jet->const($v)

Something that does not depend on the independent variable: both derivatives are zero.

=item value, d1, d2

The three components, as autograd variables.

=item linear($W, $b?), scale($k), neg, add($j), sub($j), mul($j)

=item sin, cos, tanh, sigmoid, exp, square

=back

Mixed derivatives (C<d2u/dx dt>) are not available: a jet follows one direction at a time. For a PDE in x and t,
seed one jet per direction.

=head1 SEE ALSO

L<AI::Telar::Autograd>, and F<examples/pinn_poisson_1d.pl>.

=cut
