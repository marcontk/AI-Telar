#!/usr/bin/env perl
# t/62-reduce.t — reducciones por ejes (sum/mean/max/min) y sum_to (paso 1c del autograd)
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(62);

sub mk {
    my @s = @_;
    my $p = (random(float, reverse @s) * 4 - 2)->float;
    return ($TC->from_pdl_packed($p, $ctx, [@s]), $p);
}
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}
# referencia independiente: recorre todos los índices en Perl
sub ref_reduce {
    my ($p, $shape, $ax, $op, $keep) = @_;
    my @s = @$shape; my $nd = @s;
    my %r = map { $_ => 1 } @$ax;
    my @flat = $p->list;
    my (%acc, %cnt);
    my @idx = (0) x $nd;
    for my $i (0 .. $#flat) {
        my $key = join ',', map { $r{$_} ? 0 : $idx[$_] } 0 .. $nd - 1;
        my $v = $flat[$i];
        if (!exists $acc{$key}) { $acc{$key} = $v; $cnt{$key} = 1 }
        else {
            $acc{$key} = $op eq 'max' ? ($v > $acc{$key} ? $v : $acc{$key})
                       : $op eq 'min' ? ($v < $acc{$key} ? $v : $acc{$key}) : $acc{$key} + $v;
            $cnt{$key}++;
        }
        for (my $k = $nd - 1; $k >= 0; --$k) { last if ++$idx[$k] < $s[$k]; $idx[$k] = 0 }
    }
    my @os = map { $r{$_} ? ($keep ? (1) : ()) : ($s[$_]) } 0 .. $nd - 1;
    @os = (1) unless @os;
    # claves en orden fila mayor de la salida
    my @kept = grep { !$r{$_} } 0 .. $nd - 1;
    my @out;
    my @j = (0) x @kept;
    my $nout = 1; $nout *= $s[$_] for @kept;
    for (1 .. $nout) {
        my %c = map { $kept[$_] => $j[$_] } 0 .. $#kept;
        my $key = join ',', map { $r{$_} ? 0 : $c{$_} } 0 .. $nd - 1;
        push @out, $op eq 'mean' ? $acc{$key} / $cnt{$key} : $acc{$key};
        for (my $k = $#kept; $k >= 0; --$k) { last if ++$j[$k] < $s[$kept[$k]]; $j[$k] = 0 }
    }
    return (pdl(\@out)->reshape(reverse @os), \@os);
}

my @cases = (
    [[7],          [0]],
    [[5, 6],       [0]],
    [[5, 6],       [1]],
    [[5, 6],       [0, 1]],
    [[2, 3, 4],    [-1]],
    [[2, 3, 4],    [0, 2]],
    [[2, 3, 4],    [1]],
    [[2, 5, 5, 3], [1, 2]],       # NHWC: por canal y muestra
    [[2, 5, 5, 3], [0, 1, 2]],    # NHWC: por canal (gradiente de bias)
    [[3, 1000],    [1]],          # reducción larga (varias pasadas por hilo)
    [[2, 2, 3, 2, 5], [0, 3]],    # rango 5
);
for my $c (@cases) {
    my ($s, $ax) = @$c;
    my ($X, $px) = mk(@$s);
    my @axn = map { $_ < 0 ? $_ + @$s : $_ } @$ax;
    for my $op (qw(sum mean max min)) {
        for my $keep (0, 1) {
            my ($want, $os) = ref_reduce($px, $s, \@axn, $op, $keep);
            for my $path (qw(gpu pdl)) {
                my $Y = $path eq 'gpu'
                    ? $X->_reduce($op, axis => $ax, keepdims => $keep)
                    : AI::Telar::Backend::Native::Tensor::_reduce_pdl($X, $op, [ sort { $a <=> $b } @axn ], $keep);
                my $ok = "@{ $Y->shape }" eq "@$os"
                      && max(abs(back($Y)->double - $want) / (abs($want) + 1)) < 1e-5;
                ok($ok, "$op [@$s] axes [@$ax] keep=$keep ($path)")
                    or diag("forma [@{ $Y->shape }] esperada [@$os]");
            }
        }
    }
}

# sin axis: todos los ejes
{
    my ($X, $px) = mk(3, 4, 5);
    my $Y = $X->reduce_sum;
    is("@{ $Y->shape }", "1", 'reduce_sum sin ejes => [1]');
    ok(abs(back($Y)->sclr - $px->double->sum) < 1e-3, 'reduce_sum total');
    is("@{ $X->reduce_max(keepdims => 1)->shape }", "1 1 1", 'keepdims sin ejes => [1,1,1]');
}

# sum_to: lo que necesita el backward del broadcast
{
    my ($X, $px) = mk(2, 3, 4);
    my $Y = $X->sum_to([4]);
    is("@{ $Y->shape }", "4", 'sum_to [2,3,4]->[4]');
    ok(max(abs(back($Y)->double - (ref_reduce($px, [2, 3, 4], [0, 1], 'sum', 0))[0])) < 1e-4, 'sum_to [4] valores');
    $Y = $X->sum_to([3, 1]);
    is("@{ $Y->shape }", "3 1", 'sum_to [2,3,4]->[3,1]');
    ok(max(abs(back($Y)->double->flat - (ref_reduce($px, [2, 3, 4], [0, 2], 'sum', 0))[0]->flat)) < 1e-4, 'sum_to [3,1] valores');
    is($X->sum_to([2, 3, 4]), $X, 'sum_to a la misma forma devuelve el mismo tensor');
    my ($Z) = mk(2, 4, 4, 3);
    is("@{ $Z->sum_to([2, 1, 1, 3])->shape }", "2 1 1 3", 'sum_to NHWC [N,1,1,C]');
    eval { $X->sum_to([5]) };
    like($@, qr/no se reduce/, 'sum_to incompatible muere');
}

# sum([eje]) mantiene su contrato anterior ([B,H] -> [H] / [B])
{
    my ($X, $px) = mk(4, 6);
    is("@{ $X->sum([0])->shape }", "6", 'sum([0]) en 2D => [H]');
    is("@{ $X->sum([1])->shape }", "4", 'sum([1]) en 2D => [B]');
    ok(max(abs(back($X->sum([0]))->double - (ref_reduce($px, [4, 6], [0], 'sum', 0))[0])) < 1e-4, 'sum([0]) valores');
}

done_testing;
