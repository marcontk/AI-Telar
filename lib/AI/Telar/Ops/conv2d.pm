package AI::Telar::Ops::conv2d;
use strict; use warnings;

# Uso (en Graph):
#   inputs  => ['x','W', 'b?']   # b es opcional
#   attrs   => { stride => [1,1], padding => 'SAME', act => 0 }
#
# Produce:
#   outputs => ['y']             # y = conv2d(x, W) [+ b]
#
sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'conv2d',
        arity   => -1,   # 2 o 3 entradas
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($X,$W,$B) = @$ins;   # B puede ser undef si no vino
            my $stride  = $attrs->{stride}  // [1,1];
            my $padding = $attrs->{padding} // 'VALID';
            my $act     = $attrs->{act}     // 0;     # 0=none, 1=relu (si quieres fusionar luego)

            my $Y = $X->conv2d($W, stride=>$stride, padding=>$padding, relu=>0);
            $Y = $Y->add($B) if defined $B;          # broadcast [Cout] sobre NHWC

            # Si quisieras fusionar ReLU aquí, cambia a relu=>1 arriba y guarda preact si hará falta
            return ([$Y], { X=>$X, W=>$W, B=>$B, stride=>$stride, padding=>$padding });
        },
    );
}
1;
