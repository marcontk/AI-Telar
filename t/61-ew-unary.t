#!/usr/bin/env perl
# t/61-ew-unary.t — unarios elemento a elemento para cualquier forma (paso 1b del autograd)
# Ruta GPU (_tensor_ew_unary) y respaldo PDL contra fórmulas en PDL (doble precisión).
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(61);

sub mk {
    my ($lo, $hi, @s) = @_;
    my $p = (random(float, reverse @s) * ($hi - $lo) + $lo)->float;
    return ($TC->from_pdl_packed($p, $ctx, [@s]), $p);
}
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}
sub th { my $x = shift; my $e = exp(2 * $x->clip(-20, 20)); ($e - 1) / ($e + 1) }

# nombre => [rango de entrada, referencia en double]
my %ref = (
    exp        => [[-5, 5],  sub { exp($_[0]) }],
    log        => [[0.01, 9], sub { log($_[0]) }],
    neg        => [[-3, 3],  sub { -$_[0] }],
    abs        => [[-3, 3],  sub { abs($_[0]) }],
    sigmoid    => [[-8, 8],  sub { 1 / (1 + exp(-$_[0])) }],
    tanh       => [[-8, 8],  sub { th($_[0]) }],
    relu       => [[-3, 3],  sub { $_[0] * ($_[0] > 0) }],
    sqrt       => [[0, 9],   sub { sqrt($_[0]) }],
    rsqrt      => [[0.1, 9], sub { 1 / sqrt($_[0]) }],
    square     => [[-3, 3],  sub { $_[0] ** 2 }],
    sign       => [[-3, 3],  sub { ($_[0] > 0) - ($_[0] < 0) }],
    leaky_relu => [[-3, 3],  sub { $_[0] * ($_[0] > 0) + 0.2 * $_[0] * ($_[0] <= 0) }],
    gelu       => [[-5, 5],  sub { 0.5 * $_[0] * (1 + th(0.7978845608 * ($_[0] + 0.044715 * $_[0] ** 3))) }],
    reciprocal => [[0.5, 4], sub { 1 / $_[0] }],
);
my @shapes = ([7], [3, 5], [2, 3, 4], [2, 4, 4, 3], [2, 1, 3, 2, 5]);

for my $name (sort keys %ref) {
    my ($rg, $f) = @{ $ref{$name} };
    for my $s (@shapes) {
        my ($X, $px) = mk(@$rg, @$s);
        my $want = $f->($px->double);
        my $alpha = $name eq 'leaky_relu' ? 0.2 : undef;
        for my $path (qw(gpu pdl)) {
            my $Y = $path eq 'gpu' ? $X->_ew1($name, $alpha)
                                   : AI::Telar::Backend::Native::Tensor::_ew1_pdl($X, $name, $alpha);
            my $got = back($Y)->double;
            my $err = max(abs($got - $want) / (abs($want) + 1));
            ok("@{[ $got->dims ]}" eq "@{[ $want->dims ]}" && $err < 1e-5, "$name [@$s] ($path)")
                or diag("err=$err");
        }
    }
}

# métodos públicos (incluye los que antes iban por CPU en C: sigmoid/tanh/log, y sqrt fuera de rango 4)
{
    my ($X, $px) = mk(0.1, 3, 3, 5);
    my $pd = $px->double;
    my %m = (
        exp        => [ sub { $X->exp },            exp($pd) ],
        sigmoid    => [ sub { $X->sigmoid },        1 / (1 + exp(-$pd)) ],
        tanh       => [ sub { $X->tanh },           th($pd) ],
        log        => [ sub { $X->log },            log($pd) ],
        sqrt       => [ sub { $X->sqrt },           sqrt($pd) ],
        neg        => [ sub { $X->neg },            -$pd ],
        leaky_relu => [ sub { $X->neg->leaky_relu }, -0.01 * $pd ],
    );
    for my $k (sort keys %m) {
        my ($code, $want) = @{ $m{$k} };
        my $err = max(abs(back($code->())->double - $want) / (abs($want) + 1));
        ok($err < 1e-5, "->$k [3,5]") or diag("err=$err");
    }
}

# tanh/sigmoid con entradas grandes no dan NaN
{
    my $p = pdl(float, -200, -50, 0, 50, 200);
    my $X = $TC->from_pdl_packed($p, $ctx, [5]);
    my $t = back($X->tanh);
    my $s = back($X->sigmoid);
    ok(!any($t != $t) && !any($s != $s), 'tanh/sigmoid sin NaN');
    ok(all(abs($t - pdl(-1, -1, 0, 1, 1)) < 1e-6), 'tanh satura en ±1');
}

done_testing;
