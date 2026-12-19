package AI::Telar::Ops::relu;
use strict; use warnings;

sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'relu',
        arity   => 1,
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($X) = @$ins;
            my $Y = $X->relu();        # usa tu fast-path (XS/GPU)
            # Para backward necesitarás el pre-activ (X) o una máscara:
            return ([$Y], { preact => $X });
        },
    );
}
1;
