#!/usr/bin/env perl
# t/63-bmm-permute.t — matmul por lotes con transpuestas y permute (paso 1d del autograd)
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(63);

sub mk {
    my @s = @_;
    my $p = (random(float, reverse @s) * 2 - 1)->float;
    return ($TC->from_pdl_packed($p, $ctx, [@s]), $p);
}
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}
# referencia: bucle explícito en Perl sobre listas (independiente de PDL matmult)
sub ref_bmm {
    my ($pa, $sa, $pb, $sb, $ta, $tb) = @_;
    my @a = $pa->list; my @b = $pb->list;
    my ($ar, $ac) = @$sa[-2, -1]; my ($br, $bc) = @$sb[-2, -1];
    my ($M, $K) = $ta ? ($ac, $ar) : ($ar, $ac);
    my $N = $tb ? $br : $bc;
    my $nbat = 1; $nbat *= $_ for @$sa[0 .. $#$sa - 2];
    my $bbat = @$sb > 2;
    my @y;
    for my $g (0 .. $nbat - 1) {
        my $oa = $g * $ar * $ac; my $ob = $bbat ? $g * $br * $bc : 0;
        for my $i (0 .. $M - 1) { for my $j (0 .. $N - 1) {
            my $s = 0;
            for my $k (0 .. $K - 1) {
                my $va = $ta ? $a[$oa + $k * $ac + $i] : $a[$oa + $i * $ac + $k];
                my $vb = $tb ? $b[$ob + $j * $bc + $k] : $b[$ob + $k * $bc + $j];
                $s += $va * $vb;
            }
            push @y, $s;
        } }
    }
    my @os = (@$sa[0 .. $#$sa - 2], $M, $N);
    return (pdl(\@y)->reshape(reverse @os), \@os);
}

# [forma A, forma B, ta, tb]
my @cases = (
    [[5, 7],       [7, 3],       0, 0],
    [[7, 5],       [7, 3],       1, 0],
    [[5, 7],       [3, 7],       0, 1],
    [[7, 5],       [3, 7],       1, 1],
    [[4, 5, 7],    [4, 7, 3],    0, 0],   # lote
    [[2, 3, 6, 8], [2, 3, 6, 8], 0, 1],   # atención: Q x K^T  [B,H,T,d]
    [[2, 3, 6, 6], [2, 3, 6, 8], 0, 0],   # atención: P x V
    [[2, 3, 6, 8], [2, 3, 6, 6], 1, 0],   # backward: Q^T x dS
    [[4, 5, 7],    [7, 3],       0, 0],   # lineal: [B,T,D] x [D,E]
    [[4, 5, 7],    [3, 7],       0, 1],   # lineal con W^T
    [[33, 65],     [65, 17],     0, 0],   # tamaños no múltiplos de 4/16
);
for my $c (@cases) {
    my ($sa, $sb, $ta, $tb) = @$c;
    my ($A, $pa) = mk(@$sa);
    my ($B, $pb) = mk(@$sb);
    my ($want, $os) = ref_bmm($pa, $sa, $pb, $sb, $ta, $tb);
    for my $path (qw(gpu pdl)) {
        my $Y = $path eq 'gpu' ? $A->matmul($B, transpose_a => $ta, transpose_b => $tb)
                               : AI::Telar::Backend::Native::Tensor::_bmm_pdl($A, $B, $ta, $tb);
        my $ok = "@{ $Y->shape }" eq "@$os" && max(abs(back($Y)->double - $want)) < 1e-4;
        ok($ok, "matmul [@$sa]x[@$sb] ta=$ta tb=$tb ($path)") or diag("forma [@{ $Y->shape }] esperada [@$os]");
    }
}

# la ruta GPU no aplica (B con lote, A sin lote): cae a PDL con broadcast
{
    my ($A, $pa) = mk(5, 7);
    my ($B, $pb) = mk(3, 7, 2);
    ok(!defined AI::Telar::Backend::XS::_tensor_bmm($A->{_native_tensor}, $B->{_native_tensor}, 0, 0), 'GPU: A sin lote x B con lote => undef');
    my $Y = $A->matmul($B);
    is("@{ $Y->shape }", "3 5 2", 'matmul [5,7]x[3,7,2] por PDL => [3,5,2]');
    eval { $A->matmul((mk(6, 2))[0]) };
    like($@, qr/interiores|Incompatible/, 'dimensiones interiores distintas muere');
}

# permute
sub ref_permute {
    my ($p, $s, $perm) = @_;
    my @v = $p->list; my $nd = @$s;
    my @st; my $n = 1; for (my $k = $nd - 1; $k >= 0; --$k) { $st[$k] = $n; $n *= $s->[$k] }
    my @os = map { $s->[$_] } @$perm;
    my @idx = (0) x $nd; my @y;
    for (1 .. $n) {
        my $off = 0; $off += $idx[$_] * $st[$perm->[$_]] for 0 .. $nd - 1;
        push @y, $v[$off];
        for (my $k = $nd - 1; $k >= 0; --$k) { last if ++$idx[$k] < $os[$k]; $idx[$k] = 0 }
    }
    return (pdl(\@y)->reshape(reverse @os), \@os);
}
for my $c ([[3, 5], [1, 0]], [[2, 3, 4], [2, 0, 1]], [[2, 3, 4], [0, 2, 1]],
           [[2, 6, 3, 4], [0, 2, 1, 3]],          # [B,T,H,d] -> [B,H,T,d]
           [[2, 3, 1, 4, 5], [4, 3, 2, 1, 0]]) {
    my ($s, $perm) = @$c;
    my ($X, $px) = mk(@$s);
    my ($want, $os) = ref_permute($px, $s, $perm);
    my $Y = $X->permute(@$perm);
    ok("@{ $Y->shape }" eq "@$os" && max(abs(back($Y) - $want)) == 0, "permute [@$s] -> [@$perm]");
}
{
    my ($X, $px) = mk(3, 5);
    my $T = $X->transpose;
    is("@{ $T->shape }", "5 3", 'transpose 2D');
    ok(max(abs(back($T) - $px->xchg(0, 1))) == 0, 'transpose 2D valores');
    is($X->permute(0, 1), $X, 'permute identidad devuelve el mismo tensor');
    eval { $X->permute(0, 0) };
    like($@, qr/no es una permutación/, 'permute inválido muere');
}

done_testing;
