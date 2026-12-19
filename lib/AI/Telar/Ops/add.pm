package AI::Telar::Ops::add;
use strict; use warnings;

# forward(ctx, [A,B], attrs) -> ([C], cache)
sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'add',
        arity   => 2,
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($A,$B) = @$ins;
            my $C = $A->add($B);     # NHWC-safe + broadcast [C] si viene bias
            return ([$C], { });      # sin cache especial
        },
        # backward opcional, luego: dA = dC, dB = dC
    );
}
1;
