#!/usr/bin/env perl
# t/65-embed-layernorm.t — paso 3a: embedding (gather/scatter por índice), LayerNorm y dropout,
# en Tensor y en el autograd.
use strict; use warnings;
use Test::More;
use Scalar::Util ();
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var constant no_grad embedding);

my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();
CORE::srand(65); PDL::srandom(65);

sub u { my ($lo, $hi, @s) = @_; (random(double, reverse @s) * ($hi - $lo) + $lo) }
sub T { my ($p, @s) = @_; $TC->from_pdl_packed($p->float, $ctx, [ @s ? @s : reverse $p->dims ]) }
sub back {
    my ($t) = @_;
    my $p = zeroes(float, reverse @{ $t->shape });
    ${ $p->get_dataref } = AI::Telar::Backend::XS::_tensor_to_packed_f32($t->{_native_tensor});
    $p->upd_data;
    return $p;
}

# --- gather / scatter ---
{
    my ($V, $D) = (7, 5);
    my $W = u(-1, 1, $V, $D);                       # PDL (D, V) = tabla [V, D]
    my @idx = (3, 0, 6, 3, 3, 1, 0);                # repetidos; 2, 4 y 5 sin usar
    my $Y = T($W)->gather_rows(\@idx);
    is("@{ $Y->shape }", "7 5", 'gather_rows forma [n, D]');
    my $want = $W->dice_axis(1, pdl(long, \@idx));
    ok(max(abs(back($Y)->double - $want)) < 1e-6, 'gather_rows valores');

    my $G = u(-1, 1, scalar @idx, $D);
    my $dT = T($G)->scatter_rows($V, \@idx);
    is("@{ $dT->shape }", "$V $D", 'scatter_rows forma [V, D]');
    my $ref = zeroes(double, $D, $V);
    for my $n (0 .. $#idx) { my $r = $ref->slice(":,($idx[$n])"); $r += $G->slice(":,($n)") }
    ok(max(abs(back($dT)->double - $ref)) < 1e-5, 'scatter_rows suma por índice (con repetidos y filas sin usar)');

    eval { T($W)->gather_rows([0, $V]) };
    like($@, qr/fuera de/, 'gather_rows índice fuera de rango muere');

    # tabla grande y muchos índices
    my ($V2, $D2, $n2) = (1000, 64, 4096);
    my $W2 = u(-1, 1, $V2, $D2);
    my @i2 = map { int rand $V2 } 1 .. $n2;
    ok(max(abs(back(T($W2)->gather_rows(\@i2))->double - $W2->dice_axis(1, pdl(long, \@i2)))) < 1e-6, "gather_rows V=$V2 n=$n2");
}

# --- LayerNorm (Tensor) contra PDL ---
sub ln_ref {   # x PDL (D, rows...) en double
    my ($x, $g, $b, $eps) = @_;
    my $m = $x->average;
    my $c = $x - $m->dummy(0);
    my $v = ($c * $c)->average;
    my $y = $c / sqrt($v + $eps)->dummy(0);
    return defined $g ? $y * $g + $b : $y;
}
for my $c ([[4, 6], 1], [[2, 3, 8], 1], [[5, 300], 1], [[3, 1000], 0], [[64, 32], 0]) {
    my ($s, $aff) = @$c;
    my $x = u(-2, 3, @$s);
    my $D = $s->[-1];
    my ($g, $b) = $aff ? (u(0.5, 1.5, $D), u(-0.5, 0.5, $D)) : ();
    my $Y = T($x)->layer_norm($aff ? (gamma => T($g), beta => T($b)) : (), eps => 1e-5);
    my $want = ln_ref($x, $g, $b, 1e-5);
    ok("@{ $Y->shape }" eq "@$s" && max(abs(back($Y)->double - $want)) < 1e-4,
       "layer_norm [@$s] " . ($aff ? 'con gamma/beta' : 'sin afín'));
}

# --- gradcheck (mismo procedimiento que t/64) ---
sub gradcheck {
    my ($name, $f, @in) = @_;
    my $eps = 1e-2;
    my @v = map { var($_->float) } @in;
    my $out = $f->(@v);
    my $R = random(double, reverse @{ $out->shape }) * 2 - 1;
    my $Rv = constant($R->float);
    ($out * $Rv)->sum->backward;
    my $evalf = sub { my @p = @_; no_grad { ($f->(map { var($_->float) } @p) * $Rv)->sum->item } };
    my $worst = 0;
    for my $i (0 .. $#in) {
        my $ga = $v[$i]->grad_pdl;
        unless (defined $ga) { fail("$name: sin gradiente para la entrada $i"); return }
        $ga = $ga->double->flat;
        for my $j (0 .. $in[$i]->nelem - 1) {
            my @pp = map { $_->copy } @in; my @pm = map { $_->copy } @in;
            $pp[$i]->flat->set($j, $pp[$i]->flat->at($j) + $eps);
            $pm[$i]->flat->set($j, $pm[$i]->flat->at($j) - $eps);
            my $num = ($evalf->(@pp) - $evalf->(@pm)) / (2 * $eps);
            my $err = abs($ga->at($j) - $num) / (abs($ga->at($j)) + abs($num) + 1);
            $worst = $err if $err > $worst;
        }
    }
    ok($worst < 5e-3, "gradcheck $name") or diag("error relativo máximo $worst");
}

{
    my $idx = pdl(long, [[1, 4, 4], [0, 2, 1]]);    # PDL (3, 2) => [2, 3] tokens
    gradcheck('embedding [2,3] de tabla [5,4]', sub { embedding($_[0], $idx) }, u(-1, 1, 5, 4));
    my $e = embedding(var(u(-1, 1, 5, 4)->float), $idx);
    is("@{ $e->shape }", "2 3 4", 'embedding con PDL (3,2) => [2,3,D]');
    gradcheck('layer_norm con gamma/beta', sub { $_[0]->layer_norm($_[1], $_[2]) },
              u(-2, 2, 2, 3, 6), u(0.5, 1.5, 6), u(-0.5, 0.5, 6));
    gradcheck('layer_norm sin afín',       sub { $_[0]->layer_norm(undef, undef) }, u(-2, 2, 4, 5));
    gradcheck('embedding -> layer_norm -> matmul',
              sub { embedding($_[0], [0, 2, 2, 1])->layer_norm($_[1], $_[2])->matmul($_[3]) },
              u(-1, 1, 3, 5), u(0.5, 1.5, 5), u(-0.5, 0.5, 5), u(-1, 1, 5, 2));
}

# --- dropout ---
{
    my $x = var(ones(float, 1000, 4));                # [4, 1000]
    my $y = $x->dropout(0.3, seed => 7);
    my $yp = $y->pdl;
    my $frac = ($yp == 0)->sum / $yp->nelem;
    ok(abs($frac - 0.3) < 0.03, sprintf('dropout apaga ~30%% (%.3f)', $frac));
    ok(max(abs($yp->where($yp != 0) - 1 / 0.7)) < 1e-5, 'dropout escala por 1/(1-p)');
    $y->sum->backward;
    ok(max(abs($x->grad_pdl - $yp)) < 1e-6, 'dropout backward usa la misma máscara');
    ok(Scalar::Util::refaddr($x->dropout(0.3, training => 0)) == Scalar::Util::refaddr($x), 'dropout fuera de entrenamiento es la identidad');
    my $y2 = $x->dropout(0.3);
    ok(any($y2->pdl != $yp), 'sin seed, cada llamada usa otra máscara');
}

done_testing;
