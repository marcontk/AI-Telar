#!/usr/bin/env perl
# t/68-matmul-kernel.t — matmul por lotes: kernel propio (bloques 16x16) y MPS dan lo mismo que un bucle
# en Perl; el kernel además acepta B sin lote con A transpuesta. Informa el tiempo de cada implementación.
use strict; use warnings;
use Test::More;
use PDL;
use Time::HiRes qw(time);
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(68);

sub mk { my @s = @_; my $p = (random(float, reverse @s) * 2 - 1)->float; ($TC->from_pdl_packed($p, $ctx, [@s]), $p) }
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}
sub ref_bmm {   # bucle explícito; B de rango 2 se comparte entre lotes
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
                $s += ($ta ? $a[$oa + $k * $ac + $i] : $a[$oa + $i * $ac + $k])
                    * ($tb ? $b[$ob + $j * $bc + $k] : $b[$ob + $k * $bc + $j]);
            }
            push @y, $s;
        } }
    }
    my @os = (@$sa[0 .. $#$sa - 2], $M, $N);
    return (pdl(\@y)->reshape(reverse @os), \@os);
}

my @cases = (
    [[5, 7],        [7, 3],        0, 0],
    [[7, 5],        [7, 3],        1, 0],
    [[5, 7],        [3, 7],        0, 1],
    [[7, 5],        [3, 7],        1, 1],
    [[4, 5, 7],     [4, 7, 3],     0, 0],
    [[2, 3, 6, 8],  [2, 3, 6, 8],  0, 1],
    [[2, 3, 6, 6],  [2, 3, 6, 8],  0, 0],
    [[2, 3, 8, 6],  [2, 3, 8, 6],  1, 0],
    [[4, 5, 7],     [7, 3],        0, 0],
    [[4, 5, 7],     [3, 7],        0, 1],
    [[33, 65],      [65, 17],      0, 0],    # no múltiplos de 16
    [[3, 40, 70],   [3, 70, 50],   0, 0],    # varios bloques en las tres dimensiones
);
my @kernel_only = (
    [[4, 7, 5],     [7, 3],        1, 0],    # A con lote transpuesta, B compartida (MPS no lo hace)
    [[2, 3, 7, 5],  [3, 7],        1, 1],
);

my $orig = $TC->matmul_impl;
for my $impl (qw(mps kernel)) {
    $TC->matmul_impl($impl);
    is($TC->matmul_impl, $impl, "matmul_impl('$impl')");
    AI::Telar::Backend::XS::fallback_reset();
    for my $c (@cases, ($impl eq 'kernel' ? @kernel_only : ())) {
        my ($sa, $sb, $ta, $tb) = @$c;
        my ($A, $pa) = mk(@$sa);
        my ($B, $pb) = mk(@$sb);
        my ($want, $os) = ref_bmm($pa, $sa, $pb, $sb, $ta, $tb);
        my $Y = $A->matmul($B, transpose_a => $ta, transpose_b => $tb);
        ok("@{ $Y->shape }" eq "@$os" && max(abs(back($Y)->double - $want)) < 1e-4,
           "$impl: [@$sa]x[@$sb] ta=$ta tb=$tb") or diag("forma [@{ $Y->shape }] esperada [@$os]");
    }
    my $fb = AI::Telar::Backend::XS::fallback_stats()->{bmm} // 0;
    is($fb, 0, "$impl: ningún matmul cayó al respaldo PDL") if $impl eq 'kernel';
}

# tiempo: lote de 256 matrices 8x8 (atención del transformer de t/66) y una 512x512
for my $c ([[256, 8, 8], [256, 8, 8], 'lote 256 de 8x8'], [[512, 512], [512, 512], '512x512']) {
    my ($sa, $sb, $name) = @$c;
    my ($A) = mk(@$sa); my ($B) = mk(@$sb);
    my %t;
    for my $impl (qw(mps kernel)) {
        $TC->matmul_impl($impl);
        back($A->matmul($B));                                  # calentamiento
        my $t0 = time;
        my $Y; $Y = $A->matmul($B) for 1 .. 20;
        back($Y);
        $t{$impl} = 1000 * (time - $t0) / 20;
    }
    diag(sprintf("%-16s MPS %.3f ms, kernel %.3f ms por llamada", $name, $t{mps}, $t{kernel}));
}
$TC->matmul_impl($orig);
is($TC->matmul_impl, $orig, "matmul_impl restaurado ('$orig')");
eval { $TC->matmul_impl('cuda') };
like($@, qr/auto/, 'matmul_impl inválido muere');

done_testing;
