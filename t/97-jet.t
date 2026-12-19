#!/usr/bin/perl
# Modo directo de orden 2 (AI::Telar::Autograd::Jet): las derivadas respecto de la entrada contra las
# analíticas, y que la pérdida que las usa siga siendo derivable respecto de los pesos.
use strict;
use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var constant param no_grad);
use AI::Telar::Autograd::Jet;

AI::Telar::set_random_seed(11);
my $PI = 4 * atan2(1, 1);
sub maxabs { my ($a, $b) = @_; max(abs($a - $b)) }

# ---------------------------------------------------------------- 1. tanh(3x + 1)
# u   = tanh(z),  z = 3x + 1
# u'  = 3 (1 - u^2)
# u'' = -18 u (1 - u^2)
{
    my $xp = pdl(float, [ [-1.2], [-0.3], [0.0], [0.4], [1.7] ]);          # [5, 1]
    my $j  = AI::Telar::Autograd::Jet->seed(constant($xp))->scale(3)->add(1)->tanh;
    my $u  = tanh(3 * $xp + 1);
    cmp_ok maxabs($j->value->pdl, $u),                       '<', 2e-6, 'tanh(3x+1): valor';
    cmp_ok maxabs($j->d1->pdl,    3 * (1 - $u ** 2)),        '<', 2e-6, 'tanh(3x+1): primera derivada';
    cmp_ok maxabs($j->d2->pdl,  -18 * $u * (1 - $u ** 2)),   '<', 2e-5, 'tanh(3x+1): segunda derivada';
}

# ---------------------------------------------------------------- 2. producto y cuadrado
# a = exp(x), b = tanh(x);  (ab)'' = a'' b + 2 a' b' + a b''
{
    my $xp = pdl(float, [ [-0.7], [0.2], [0.9] ]);
    my $x  = AI::Telar::Autograd::Jet->seed(constant($xp));
    my $ab = $x->exp->mul($x->tanh);
    my ($e, $t) = (exp($xp), tanh($xp));
    my ($t1, $t2) = (1 - $t ** 2, -2 * $t * (1 - $t ** 2));
    cmp_ok maxabs($ab->value->pdl, $e * $t),                               '<', 2e-6, 'exp*tanh: valor';
    cmp_ok maxabs($ab->d1->pdl,    $e * $t + $e * $t1),                    '<', 2e-6, 'exp*tanh: primera';
    cmp_ok maxabs($ab->d2->pdl,    $e * $t + 2 * $e * $t1 + $e * $t2),     '<', 2e-5, 'exp*tanh: segunda';
    my $sq = $x->exp->square;                                              # (e^2x)'' = 4 e^2x
    cmp_ok maxabs($sq->d2->pdl, 4 * exp(2 * $xp)), '<', 1e-4, 'square: segunda derivada';
}

# ---------------------------------------------------------------- 3. una red, contra diferencias finitas
{
    my $H = 8;
    my @p = (param([1, $H]), param([$H], init => 'zeros'),
             param([$H, 1]), param([1],  init => 'zeros'));
    my $net = sub { $_[0]->linear(@p[0, 1])->tanh->linear(@p[2, 3]) };
    my $xp = pdl(float, [ [-0.6], [0.1], [0.8] ]);
    my $h  = 1e-2;
    my $j  = no_grad { $net->(AI::Telar::Autograd::Jet->seed(constant($xp))) };
    my @u  = map { (no_grad { $net->(constant($xp + $_ * $h)) })->pdl } -1, 0, 1;
    cmp_ok maxabs($j->value->pdl, $u[1]),                            '<', 2e-6, 'red: valor';
    cmp_ok maxabs($j->d1->pdl, ($u[2] - $u[0]) / (2 * $h)),          '<', 2e-3, 'red: primera (dif. finitas)';
    cmp_ok maxabs($j->d2->pdl, ($u[2] - 2 * $u[1] + $u[0]) / $h**2), '<', 5e-2, 'red: segunda (dif. finitas)';
}

# ---------------------------------------------------------------- 4. la pérdida con u'' es derivable en los pesos
# Lo que hace falta para un PINN: d/dW de una pérdida que contiene la segunda derivada respecto de la entrada.
{
    my $H  = 6;
    my $xp = pdl(float, [ [0.2], [0.5], [0.8] ]);
    my $X  = constant($xp);
    my @w0 = (grandom($H, 1)->float * 0.6, zeroes(float, $H),
              grandom(1, $H)->float * 0.6, zeroes(float, 1));     # dims de PDL = inversas de la forma Telar
    my $build = sub {                                             # (pérdida, parámetros) para unos pesos dados
        my @p = map { var($_) } @_;
        my $net = sub { $_[0]->linear(@p[0, 1])->tanh->linear(@p[2, 3]) };
        return ($net->(AI::Telar::Autograd::Jet->seed($X))->d2->square->mean, \@p);
    };

    my ($l, $p) = $build->(@w0);
    $l->backward;
    ok defined($p->[0]->grad), 'la pérdida con la segunda derivada da gradiente en los pesos';
    my $g = $p->[0]->grad_pdl->flat->at(0);

    my $eps = 2e-3;                                               # diferencia finita en un peso
    my @f;
    for my $d (-1, 1) {
        my $w = $w0[0]->copy;
        $w->flat->set(0, $w0[0]->flat->at(0) + $d * $eps);
        push @f, (no_grad { ($build->($w, @w0[ 1 .. 3 ]))[0] })->item;
    }
    my $fd = ($f[1] - $f[0]) / (2 * $eps);
    cmp_ok abs($g - $fd), '<', 5e-2 * (1 + abs $fd), 'el gradiente coincide con la diferencia finita';
}

done_testing;
