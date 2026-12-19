package AI::Telar::Ops::concat;
use strict; use warnings;

# inputs  => ['a','b']         # ambos [N,H,W,C*]
# attrs   => { axis => 3 }     # default 3 (canales)
# outputs => ['y']
sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'concat',
        arity   => 2,
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($A,$B) = @$ins;
            my $axis = defined $attrs->{axis} ? 0 + $attrs->{axis} : 3;

            die "concat: axis=$axis soporta 3 (NHWC canales) en este MVP"
                unless $axis == 3;

            my $Y = $A->concat_channels($B);   # asumiendo tienes este helper;
                                               # si no, reemplázalo por tu XS concat axis=3
            return ([$Y], { A=>$A, B=>$B, axis=>$axis });
        },
    );
}
1;
