package AI::Telar::Ops::instance_norm;
use strict; use warnings;

# inputs  => ['x','gamma','beta']
# attrs   => { eps => 1e-5 }
# outputs => ['y']
sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'instance_norm',
        arity   => 3,
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($X,$G,$B) = @$ins;
            my $eps = exists $attrs->{eps} ? 0.0 + $attrs->{eps} : 1e-5;

            # acepta G/B como [C] ARRAY/Tensor — tu Tensor.pm ya lo normaliza
            my $Y = $X->instance_norm($G, $B, eps=>$eps);

            return ([$Y], { X=>$X, gamma=>$G, beta=>$B, eps=>$eps });
        },
    );
}
1;
