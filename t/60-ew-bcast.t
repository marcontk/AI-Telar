#!/usr/bin/env perl
# t/60-ew-bcast.t — binarios elemento a elemento con broadcast tipo NumPy (paso 1a del autograd)
# Compara la ruta GPU (_tensor_ew_bcast) y la de respaldo PDL contra PDL directo.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(60);

# tensor de forma [d0,...,dk] (fila mayor) <-> PDL con dims invertidas
sub mk {
    my @s = @_;
    my $p = (random(float, reverse @s) * 4 - 2)->float;
    return ($TC->from_pdl_packed($p, $ctx, [@s]), $p);
}
sub back {
    my ($t) = @_;
    my @d = reverse @{ $t->shape };
    my $p = zeroes(float, @d);
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}
sub ref_op {
    my ($a, $b, $op) = @_;
    return $op eq 'add' ? $a + $b : $op eq 'sub' ? $a - $b : $op eq 'mul' ? $a * $b
         : $op eq 'div' ? $a / $b : $op eq 'pow' ? abs($a) ** $b
         : $op eq 'maximum' ? ($a >= $b) * $a + ($a < $b) * $b
         : $op eq 'minimum' ? ($a <= $b) * $a + ($a > $b) * $b
         : $op eq 'gt' ? ($a > $b) : $op eq 'lt' ? ($a < $b) : ($a == $b);
}

my @cases = (
    [[2,3,4],   [2,3,4]],     # misma forma, rango 3
    [[5,7],     [7]],         # [B,D] + [D]
    [[2,3,4],   [4]],         # [B,T,D] + [D]
    [[2,3,4],   [3,1]],       # [B,T,D] + [T,1]
    [[2,1,4],   [1,3,1]],     # ambos lados se expanden
    [[2,4,4,3], [2,1,1,3]],   # NHWC + [N,1,1,C]
    [[2,4,4,3], [1]],         # escalar como tensor [1]
    [[1],       [3,5]],       # el escalar a la izquierda
    [[2,2,3,4,5], [3,1,5]],   # rango 5
    [[2,3,4],   [2,3,1]],     # ejes finales en 1 (suma por fila del softmax): atajo i / p
    [[2,3,4],   [2,1,1]],     # atajo i / p con dos ejes
    [[2,3,4],   [3,4]],       # ejes iniciales ausentes: atajo i % p
    [[2,3,1],   [2,3,4]],     # el atajo i / p en la entrada izquierda
    [[1,3,4],   [2,3,4]],     # el atajo i % p en la entrada izquierda
);
my @ops = qw(add sub mul div pow maximum minimum gt lt eq);

for my $c (@cases) {
    my ($sa, $sb) = @$c;
    my ($A, $pa) = mk(@$sa);
    my ($B, $pb) = mk(@$sb);
    $A = $A->abs_for_pow if 0;
    for my $op (@ops) {
        my ($Ax, $pax) = ($A, $pa);
        if ($op eq 'pow') {   # base positiva para pow
            $pax = abs($pa)->float;
            $Ax  = $TC->from_pdl_packed($pax, $ctx, [@$sa]);
        }
        my $want = ref_op($pax, $pb, $op)->float;
        for my $path (qw(gpu pdl)) {
            my $Y = $path eq 'gpu' ? $Ax->_ew2($B, $op) : AI::Telar::Backend::Native::Tensor::_ew2_pdl($Ax, $B, $op);
            my $got = back($Y);
            my $ok = "@{[ $got->dims ]}" eq "@{[ $want->dims ]}"
                  && max(abs($got - $want) / (abs($want) + 1)) < 1e-5;
            ok($ok, "$op [@$sa] , [@$sb] ($path)")
                or diag("dims got [@{[ $got->dims ]}] want [@{[ $want->dims ]}]");
        }
    }
}

# API pública: add/sub/mul/div con broadcast y con un número Perl
{
    my ($A, $pa) = mk(3, 4);
    my ($b, $pb) = mk(4);
    my $d = max(abs(back($A->add($b)) - ($pa + $pb)));
    ok($d < 1e-6, 'add [3,4] + [4]');
    $d = max(abs(back($A->mul(2.5)) - $pa * 2.5));
    ok($d < 1e-6, 'mul por número');
    $d = max(abs(back($A->sub(1)) - ($pa - 1)));
    ok($d < 1e-6, 'sub número');
    $d = max(abs(back($A->add_scalar(0.5)) - ($pa + 0.5)));
    ok($d < 1e-6, 'add_scalar');
    $d = max(abs(back($A->mul_scalar(-3)) - $pa * -3));
    ok($d < 1e-6, 'mul_scalar');
}

# formas incompatibles: la ruta GPU devuelve undef y PDL muere con un mensaje claro
{
    my ($A) = mk(2, 3);
    my ($B) = mk(4);
    ok(!defined AI::Telar::Backend::XS::_tensor_ew_bcast($A->{_native_tensor}, $B->{_native_tensor}, 0),
       'GPU: incompatibles => undef');
    eval { $A->add($B) };
    like($@, qr/incompatibles/, 'add incompatible muere');
}

done_testing;
