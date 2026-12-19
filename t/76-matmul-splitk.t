#!/usr/bin/env perl
# t/76-matmul-splitk.t — matmul 2D con K largo y salida chica (split-K, mf_bmm_splitk): el caso de los gradientes de
# pesos (dW = X^T dY, K = lote·T). Contra una referencia en PDL (doble precisión), con las cuatro combinaciones de
# transpuestas, salidas que no son múltiplo de 16 y K que no es potencia de 2; también contra la ruta sin split-K.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
my $M_  = 'AI::Telar::Backend::XS';
CORE::srand(76); PDL::srandom(76);

sub T { my ($p) = @_; $TC->from_pdl_packed($p->float, $ctx, [ reverse $p->dims ]) }
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p->double;
}
sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

for my $c ([32, 32, 2048], [40, 24, 1536], [128, 128, 4096], [32, 128, 2048], [7, 5, 3000]) {
    my ($M, $N, $K) = @$c;
    for my $ta (0, 1) { for my $tb (0, 1) {
        my $Ap = random(double, $ta ? ($M, $K) : ($K, $M)) - 0.5;   # PDL (cols, filas): tensor [K, M] si ta
        my $Bp = random(double, $tb ? ($K, $N) : ($N, $K)) - 0.5;
        my $ref = ($ta ? $Ap->transpose : $Ap) x ($tb ? $Bp->transpose : $Bp);   # PDL (N, M) = [M, N]
        my ($A, $B) = (T($Ap), T($Bp));
        $M_->can('matmul_splitk')->(1);
        my $y1 = back($A->matmul($B, transpose_a => $ta, transpose_b => $tb));
        $M_->can('matmul_splitk')->(0);
        my $y0 = back($A->matmul($B, transpose_a => $ta, transpose_b => $tb));
        $M_->can('matmul_splitk')->(1);
        my $tag = "[$M x $N], K=$K, ta=$ta tb=$tb";
        is("@{[ $y1->dims ]}", "$N $M", "forma $tag");
        ok(relerr($y1, $ref) < 1e-4, "split-K contra PDL $tag") or diag relerr($y1, $ref);
        ok(relerr($y1, $y0) < 1e-4, "split-K contra la ruta sin split-K $tag") or diag relerr($y1, $y0);
    } }
}
is($M_->can('matmul_splitk')->(), 1, 'split-K activo por omisión');
done_testing;
