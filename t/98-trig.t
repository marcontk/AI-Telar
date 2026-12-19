#!/usr/bin/perl
# sin y cos: tensor, autograd (primera derivada) y jet (segunda derivada).
# Agregadas para las características de Fourier, la mitigación estándar del sesgo espectral en PINNs.
use strict;
use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var constant);
use AI::Telar::Autograd::Jet;

my $xp = pdl(float, [ [-2.3], [-0.7], [0.0], [0.4], [1.1], [3.0] ]);     # [6, 1]
sub maxabs { max(abs($_[0] - $_[1])) }

# ---------------------------------------------------------------- 1. la operación
# (por la variable, no por el tensor: ->pdl devuelve las dimensiones en el orden de PDL, como $xp)
{
    my $x = constant($xp);
    cmp_ok maxabs($x->sin->pdl, sin($xp)), '<', 2e-6, 'sin';
    cmp_ok maxabs($x->cos->pdl, cos($xp)), '<', 2e-6, 'cos';
    cmp_ok maxabs($x->sin->square->add($x->cos->square)->pdl, $xp * 0 + 1), '<', 4e-6, 'sin^2 + cos^2 = 1';
}

# ---------------------------------------------------------------- 2. autograd: d/dx
{
    for my $c ([ 'sin', sub { $_[0]->sin }, sub { cos($_[0]) } ],
               [ 'cos', sub { $_[0]->cos }, sub { -sin($_[0]) } ]) {
        my ($nombre, $f, $df) = @$c;
        my $x = var($xp);
        $f->($x)->sum->backward;
        cmp_ok maxabs($x->grad_pdl, $df->($xp)), '<', 2e-6, "autograd: d/dx $nombre";
    }
}

# ---------------------------------------------------------------- 3. jet: d2/dx2, y una composición
{
    my $j = AI::Telar::Autograd::Jet->seed(constant($xp));
    my $s = $j->sin;
    cmp_ok maxabs($s->value->pdl,  sin($xp)), '<', 2e-6, 'jet: sin, valor';
    cmp_ok maxabs($s->d1->pdl,     cos($xp)), '<', 2e-6, 'jet: sin, primera';
    cmp_ok maxabs($s->d2->pdl,    -sin($xp)), '<', 4e-6, 'jet: sin, segunda';
    my $c = $j->cos;
    cmp_ok maxabs($c->d1->pdl,    -sin($xp)), '<', 2e-6, 'jet: cos, primera';
    cmp_ok maxabs($c->d2->pdl,    -cos($xp)), '<', 4e-6, 'jet: cos, segunda';

    # u = sin(3x + 1):  u'' = -9 sin(3x + 1)
    my $u = $j->scale(3)->add(1)->sin;
    cmp_ok maxabs($u->d2->pdl, -9 * sin(3 * $xp + 1)), '<', 5e-5, 'jet: sin(3x+1), segunda';
}

# ---------------------------------------------------------------- 4. características de Fourier
# gamma(x) = [sin(x B), cos(x B)] con B fijo: la entrada que se usa para mitigar el sesgo espectral.
# Se comprueba que la segunda derivada del bloque completo es la analítica, -B^2 [sin, cos].
{
    my $B  = pdl(float, [ [ 1, 4, 16 ] ]);                 # [1, 3]: tres frecuencias
    my $j  = AI::Telar::Autograd::Jet->seed(constant($xp))->linear(constant($B));
    my $s  = $j->sin;
    my $b2 = pdl(float, [ [ 1, 16, 256 ] ]);
    cmp_ok maxabs($s->d2->pdl, -$b2 * sin($xp * $B)), '<', 2e-3, 'Fourier: segunda derivada de sin(xB)';
}

done_testing;
