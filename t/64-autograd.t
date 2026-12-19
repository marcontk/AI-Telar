#!/usr/bin/env perl
# t/64-autograd.t — autograd: gradientes contra diferencias finitas, acumulación, no_grad,
# optimizadores y un entrenamiento pequeño.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var param constant no_grad mse cross_entropy);

CORE::srand(64); PDL::srandom(64);

# tensor [d0..dk] <-> PDL con dims invertidas; u(lo, hi, forma...)
sub u { my ($lo, $hi, @s) = @_; (random(double, reverse @s) * ($hi - $lo) + $lo) }
sub away0 { my $p = u(@_); $p + 0.3 * (($p >= 0) * 2 - 1) }    # lejos de 0 (relu/abs/kinks)

# gradcheck: f(@vars) -> Var; pérdida = sum(f * R) con R fijo; compara grad analítico y numérico
sub gradcheck {
    my ($name, $f, @in) = @_;
    my $eps = 1e-2;
    my @v = map { var($_->float) } @in;
    my $out = $f->(@v);
    my $R = random(double, reverse @{ $out->shape }) * 2 - 1;
    my $Rv = constant($R->float);
    my $loss = ($out * $Rv)->sum;
    $loss->backward;
    my $evalf = sub {
        my @p = @_;
        no_grad { ($f->(map { var($_->float) } @p) * $Rv)->sum->item };
    };
    my $worst = 0;
    for my $i (0 .. $#in) {
        my $ga = $v[$i]->grad_pdl;
        unless (defined $ga) { fail("$name: sin gradiente para la entrada $i"); return }
        my $ga_f = $ga->double->flat;
        my $n = $in[$i]->nelem;
        for my $j (0 .. $n - 1) {
            my @pp = map { $_->copy } @in; my @pm = map { $_->copy } @in;
            $pp[$i]->flat->set($j, $pp[$i]->flat->at($j) + $eps);
            $pm[$i]->flat->set($j, $pm[$i]->flat->at($j) - $eps);
            my $num = ($evalf->(@pp) - $evalf->(@pm)) / (2 * $eps);
            my $ana = $ga_f->at($j);
            my $err = abs($ana - $num) / (abs($ana) + abs($num) + 1);
            $worst = $err if $err > $worst;
        }
    }
    ok($worst < 5e-3, "gradcheck $name") or diag("error relativo máximo $worst");
}

# --- binarios con broadcast ---
gradcheck('add [2,3,4]+[4]',     sub { $_[0] + $_[1] }, u(-1, 1, 2, 3, 4), u(-1, 1, 4));
gradcheck('add [2,3,4]+[3,1]',   sub { $_[0] + $_[1] }, u(-1, 1, 2, 3, 4), u(-1, 1, 3, 1));
gradcheck('sub [3,4]-[1,4]',     sub { $_[0] - $_[1] }, u(-1, 1, 3, 4), u(-1, 1, 1, 4));
gradcheck('mul [2,3]*[2,1]',     sub { $_[0] * $_[1] }, u(-1, 1, 2, 3), u(-1, 1, 2, 1));
gradcheck('div [3,4]/[4]',       sub { $_[0] / $_[1] }, u(-1, 1, 3, 4), u(0.5, 2, 4));
gradcheck('número - x, 2 / x',   sub { (3 - $_[0]) + 2 / $_[0] }, u(0.5, 2, 3, 2));
gradcheck('maximum',             sub { $_[0]->maximum($_[1]) }, u(-1, 0, 3, 4), u(0.1, 1, 3, 4));
gradcheck('pow 3',               sub { $_[0] ** 3 }, u(0.3, 1.5, 2, 3));
gradcheck('pow 0.5',             sub { $_[0]->pow(0.5) }, u(0.3, 2, 2, 3));
gradcheck('x usada dos veces',   sub { $_[0] * $_[1] + $_[0] }, u(-1, 1, 3, 3), u(-1, 1, 3, 3));

# --- unarios ---
gradcheck('neg',        sub { -$_[0] },              u(-1, 1, 2, 5));
gradcheck('exp',        sub { $_[0]->exp },          u(-1, 1, 2, 5));
gradcheck('log',        sub { $_[0]->log },          u(0.5, 3, 2, 5));
gradcheck('sqrt',       sub { $_[0]->sqrt },         u(0.5, 3, 2, 5));
gradcheck('square',     sub { $_[0]->square },       u(-1, 1, 2, 5));
gradcheck('abs',        sub { $_[0]->abs },          away0(-1, 1, 2, 5));
gradcheck('tanh',       sub { $_[0]->tanh },         u(-2, 2, 2, 5));
gradcheck('sigmoid',    sub { $_[0]->sigmoid },      u(-3, 3, 2, 5));
gradcheck('relu',       sub { $_[0]->relu },         away0(-1, 1, 2, 5));
gradcheck('leaky_relu', sub { $_[0]->leaky_relu(0.1) }, away0(-1, 1, 2, 5));
gradcheck('gelu',       sub { $_[0]->gelu },         u(-3, 3, 2, 5));

# --- reducciones ---
gradcheck('sum total',            sub { $_[0]->sum },                                 u(-1, 1, 2, 3, 4));
gradcheck('sum axis 1',           sub { $_[0]->sum(axis => 1) },                      u(-1, 1, 2, 3, 4));
gradcheck('mean [0,2] keepdims',  sub { $_[0]->mean(axis => [0, 2], keepdims => 1) }, u(-1, 1, 2, 3, 4));
gradcheck('max axis -1',          sub { $_[0]->max(axis => -1) },                     u(-1, 1, 3, 5));
gradcheck('min axis 0',           sub { $_[0]->min(axis => 0) },                      u(-1, 1, 3, 5));
gradcheck('softmax axis -1',      sub { $_[0]->softmax },                             u(-2, 2, 3, 5));
gradcheck('log_softmax axis 1',   sub { $_[0]->log_softmax(axis => 1) },              u(-2, 2, 2, 4, 3));

# --- forma ---
gradcheck('reshape [2,6]->[3,-1]', sub { $_[0]->reshape(3, -1) * $_[0]->reshape(3, 4) }, u(-1, 1, 2, 6));
gradcheck('permute',               sub { $_[0]->permute(2, 0, 1) },                       u(-1, 1, 2, 3, 4));
gradcheck('transpose (últimos 2)', sub { $_[0]->transpose },                              u(-1, 1, 2, 3, 4));

# --- matmul ---
gradcheck('matmul 2D',          sub { $_[0]->matmul($_[1]) },                    u(-1, 1, 3, 4), u(-1, 1, 4, 2));
gradcheck('matmul ta',          sub { $_[0]->matmul($_[1], transpose_a => 1) },  u(-1, 1, 4, 3), u(-1, 1, 4, 2));
gradcheck('matmul tb',          sub { $_[0]->matmul($_[1], transpose_b => 1) },  u(-1, 1, 3, 4), u(-1, 1, 2, 4));
gradcheck('matmul ta tb',       sub { $_[0]->matmul($_[1], transpose_a => 1, transpose_b => 1) }, u(-1, 1, 4, 3), u(-1, 1, 2, 4));
gradcheck('matmul por lotes',   sub { $_[0]->matmul($_[1]) },                    u(-1, 1, 2, 3, 4), u(-1, 1, 2, 4, 2));
gradcheck('linear [2,3,4]x[4,5]+b', sub { $_[0]->linear($_[1], $_[2]) },         u(-1, 1, 2, 3, 4), u(-1, 1, 4, 5), u(-1, 1, 5));
gradcheck('linear W^T',         sub { $_[0]->matmul($_[1], transpose_b => 1) },  u(-1, 1, 2, 3, 4), u(-1, 1, 5, 4));
gradcheck('atención Q K^T',     sub { $_[0]->matmul($_[1], transpose_b => 1)->softmax->matmul($_[2]) },
          u(-1, 1, 2, 3, 4), u(-1, 1, 2, 3, 4), u(-1, 1, 2, 3, 2));

# --- convolución y pooling (NHWC, HWIO) ---
gradcheck('conv2d SAME + bias', sub { $_[0]->conv2d($_[1], $_[2], padding => 'SAME') },
          u(-1, 1, 1, 4, 4, 2), u(-0.5, 0.5, 3, 3, 2, 3), u(-1, 1, 3));
gradcheck('conv2d stride 2',    sub { $_[0]->conv2d($_[1], undef, stride => [2, 2], padding => 'VALID') },
          u(-1, 1, 2, 5, 5, 2), u(-0.5, 0.5, 3, 3, 2, 2));
gradcheck('pool2d max',         sub { $_[0]->pool2d(mode => 'max', kernel => [2, 2]) }, u(-1, 1, 1, 4, 4, 2));
gradcheck('pool2d avg',         sub { $_[0]->pool2d(mode => 'avg', kernel => [2, 2]) }, u(-1, 1, 1, 4, 4, 2));

# --- pérdidas ---
{
    my @y = (2, 0, 1, 2);
    gradcheck('cross_entropy', sub { cross_entropy($_[0], \@y) }, u(-2, 2, 4, 3));
    gradcheck('mse',           sub { mse($_[0], $_[1]) },         u(-1, 1, 3, 4), u(-1, 1, 3, 4));
    # valor: CE con logits iguales = log(K)
    my $ce = cross_entropy(var(zeroes(float, 3, 4)), \@y)->item;
    ok(abs($ce - log(3)) < 1e-5, 'cross_entropy de logits iguales = log K');
}

# --- semántica ---
{
    my $x = var(u(-1, 1, 3)->float);
    ($x * 2)->sum->backward;
    ($x * 3)->sum->backward;
    ok(max(abs($x->grad_pdl - 5)) < 1e-6, 'los gradientes se acumulan entre backward (2+3)');
    $x->zero_grad;
    ok(!defined $x->grad, 'zero_grad');
    my $y = no_grad { $x * 2 };
    ok(!$y->requires_grad, 'no_grad no graba');
    my $c = constant(u(-1, 1, 3)->float);
    ok(!($c * 2)->requires_grad, 'constante * número no requiere gradiente');
    my $d = $x->detach;
    ok(!$d->requires_grad && $d->is_leaf, 'detach');
    eval { ($x * 2)->backward };
    like($@, qr/no escalar/, 'backward de una salida no escalar pide gradiente');
}

# --- entrenamiento: MLP 2-8-2 sobre XOR (Adam) ---
{
    my $X = pdl(float, [[0,0],[0,1],[1,0],[1,1]]);   # dims PDL (2,4) => tensor [4,2]
    my @y = (0, 1, 1, 0);
    my $W1 = param([2, 8], init => 'he');   my $b1 = param([8], init => 'zeros');
    my $W2 = param([8, 2]);                 my $b2 = param([2], init => 'zeros');
    my $opt = AI::Telar::Autograd::Optim->new(params => [$W1, $b1, $W2, $b2], type => 'adam', lr => 0.05);
    my $x = constant($X);
    my ($l0, $l);
    for my $it (1 .. 300) {
        my $loss = cross_entropy($x->linear($W1, $b1)->tanh->linear($W2, $b2), \@y);
        $l0 //= $loss->item;
        $opt->zero_grad;
        $loss->backward;
        $opt->step;
        $l = $loss->item;
    }
    ok($l < 0.05 && $l < $l0 / 10, sprintf('XOR: pérdida %.4f -> %.4f', $l0, $l));
    my $p = no_grad { $x->linear($W1, $b1)->tanh->linear($W2, $b2)->softmax };
    my @pred = $p->pdl->maximum_ind->list;
    is("@pred", "@y", 'XOR: predicciones correctas');
}

# --- SGD con momentum y AdamW bajan una cuadrática ---
for my $type (qw(sgd adamw)) {
    my $w = var(pdl(float, 3, -2, 1));
    my $opt = AI::Telar::Autograd::Optim->new(params => [$w], type => $type, lr => ($type eq 'sgd' ? 0.1 : 0.05),
                                                  momentum => 0.9, weight_decay => ($type eq 'adamw' ? 0.01 : 0));
    for (1 .. 400) { $opt->zero_grad; ($w->square)->sum->backward; $opt->step }
    ok(max(abs($w->pdl)) < 0.1, "$type minimiza sum(w²)") or diag($w->pdl);
}

done_testing;
