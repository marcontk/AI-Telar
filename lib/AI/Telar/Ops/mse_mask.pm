package AI::Telar::Ops::mse_mask;
use strict; use warnings;

# Calcula MSE enmascarado entre PRED y LABEL con MASK (1 canal o Cout)
# outs: [loss_scalar]
sub register {
    require AI::Telar::OpRegistry;
    AI::Telar::OpRegistry->register_op(
        name    => 'mse_mask',
        arity   => 3,   # PRED, LABEL, MASK
        forward => sub {
            my ($ctx, $ins, $attrs) = @_;
            my ($P, $T, $M) = @$ins;     # NHWC
            my $eps   = exists $attrs->{eps} ? 0.0 + $attrs->{eps} : 1e-8;

            # Si M es [N,H,W,1], expándelo a canales de P/T (si hace falta)
            my ($n,$h,$w,$c) = @{ $P->shape };
            my $Mexp = $M;
            if ($M->shape->[3] == 1 && $c > 1) {
                # truco: repite por canales con mul por vector unos [1,1,1,C]
                require AI::Telar::Tensor;
                my $onesC = AI::Telar::Tensor->ones([$c], $ctx);
                $Mexp = $M->mul($onesC); # broadcasting 1->C
            }

            my $E   = $P->sub($T);         # error
            my $E2m = $E->mul($E)->mul($Mexp);
            my $num = $E2m->sum();         # suma total
            my $den = $Mexp->sum()->add_scalar($eps); # #pix válidos
            # pérdida media por elemento válido y por canal
            my $loss = $num->div($den);
            return ([$loss], { P=>$P, T=>$T, M=>$Mexp, E=>$E, den=>$den });
        },
        # backward (más adelante): dP = 2*(P-T)*M / den ; dT = -dP ; dM = (P-T)^2 / den
    );
}
1;
