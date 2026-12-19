package AI::Telar::Peras::Augment;
# Aumentación de datos lista para usar (2026-12-07), como las capas Random* de Keras, pero aplicada a los batches de
# entrenamiento de fit (no forma parte del modelo, así que no llega a predict, al guardado ni a ONNX):
#
#   $model->fit($x, $y, augment => [ RandomCrop(padding => 4), RandomFlip('horizontal') ], ...);
#
# Segmentación: si la etiqueta (o sample_weight) es una imagen del mismo alto y ancho que x, recibe la misma
# transformación que su imagen; una etiqueta de clasificación (N) no se toca.
use strict;
use AI::Telar::RNG;
use warnings;
use PDL;
use Scalar::Util qw(blessed);

# ¿t es una imagen del mismo alto y ancho que x? (PDL (B, C, H, W))
sub _spatial { my ($x, $t) = @_; defined $t && $t->ndims == 4 && ($t->dims)[2] == ($x->dims)[2] && ($t->dims)[3] == ($x->dims)[3] }

# Una aumentación (objeto con apply, o sub), o una lista de ellas -> un sub para fit / PDLIter.
# Cada paso recibe (x, y, mask) del batch como PDL (B, C, H, W) y devuelve x, o (x, y[, mask]).
sub compose {
    my ($a) = @_;
    return $a if ref $a eq 'CODE';
    my @ops = ref $a eq 'ARRAY' ? @$a : ($a);
    for (@ops) {
        die "augment: se esperaba RandomFlip(...), RandomCrop(...) o un sub, llegó '" . (ref($_) || $_) . "'\n"
            unless ref $_ eq 'CODE' || (blessed($_) && $_->can('apply'));
    }
    return sub {
        my @t = @_;
        for my $op (@ops) {
            my @r = ref $op eq 'CODE' ? $op->(@t) : $op->apply(@t);
            $t[$_] = $r[$_] for grep { defined $r[$_] } 0 .. $#r;
        }
        return @t;
    };
}

# =====================================================================
package AI::Telar::Peras::Augment::RandomFlip;
# Voltea cada imagen con probabilidad 1/2: 'horizontal' (izquierda <-> derecha), 'vertical' o 'horizontal_and_vertical'
# (cada eje por separado).
use PDL;
sub new {
    my ($class, %a) = @_;
    my $m = $a{mode} // 'horizontal';
    die "RandomFlip: mode 'horizontal', 'vertical' o 'horizontal_and_vertical' (llegó '$m')\n"
        unless $m =~ /^(horizontal|vertical|horizontal_and_vertical)$/;
    return bless { mode => $m }, $class;
}
sub apply {
    my ($self, $x, $y, $m) = @_;
    my @in  = ($x, (AI::Telar::Peras::Augment::_spatial($x, $y) ? $y : undef), (AI::Telar::Peras::Augment::_spatial($x, $m) ? $m : undef));
    my @out = map { defined $_ ? $_->copy : undef } @in;
    my @axes = ($self->{mode} =~ /horizontal/ ? (':,:,-1:0') : (), $self->{mode} =~ /vertical/ ? (':,-1:0,:') : ());
    for my $i (0 .. ($x->dims)[0] - 1) {
        for my $spec (@axes) {
            next if AI::Telar::RNG::below(2);                                      # mitad de las veces
            for my $o (grep { defined } @out) { my $s = $o->slice("($i)"); $s .= $s->slice($spec)->copy }   # (C, H, W)
        }
    }
    return ($out[0], $out[1] // $y, $out[2] // $m);
}

# =====================================================================
package AI::Telar::Peras::Augment::RandomCrop;
# Desplaza cada imagen al azar hasta `padding` píxeles en alto y ancho (como recortar al tamaño original una copia
# rellenada con `padding` píxeles por lado). El borde que entra se rellena con 0 en la imagen y en sample_weight (el
# relleno no cuenta en la pérdida) y repitiendo el borde en una máscara de clases (no inventa una clase).
use PDL;
sub new {
    my ($class, %a) = @_;
    my $p = $a{padding} // 4;
    die "RandomCrop: padding debe ser un entero >= 1 (llegó '$p')\n" unless $p =~ /^\d+$/ && $p >= 1;
    return bless { padding => $p }, $class;
}
sub apply {
    my ($self, $x, $y, $m) = @_;
    my $p = $self->{padding};
    my (undef, undef, $H, $W) = $x->dims;
    my @in   = ($x, (AI::Telar::Peras::Augment::_spatial($x, $y) ? $y : undef), (AI::Telar::Peras::Augment::_spatial($x, $m) ? $m : undef));
    my @fill = ('zero', 'edge', 'zero');                                         # imagen, máscara de clases, pesos
    my @out  = map { defined $_ ? zeroes($_->type, $_->dims) : undef } @in;
    for my $i (0 .. ($x->dims)[0] - 1) {
        my ($oy, $ox) = map { AI::Telar::RNG::below(2 * $p + 1) - $p } 1, 2;     # origen de la ventana
        my ($r, $c) = (sequence(long, $H) + $oy, sequence(long, $W) + $ox);
        my $valid = ((($r >= 0) & ($r < $H))->dummy(1, $W) * (($c >= 0) & ($c < $W))->dummy(0, $H));   # (H, W)
        for my $k (grep { defined $in[$_] } 0 .. 2) {
            my $v = $in[$k]->slice("($i)")->dice_axis(1, $r->clip(0, $H - 1))->dice_axis(2, $c->clip(0, $W - 1));   # (C, H, W)
            $v = $v * $valid->dummy(0, ($in[$k]->dims)[1]) if $fill[$k] eq 'zero';
            $out[$k]->slice("($i)") .= $v;
        }
    }
    return ($out[0], $out[1] // $y, $out[2] // $m);
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Peras::Augment - ready-made data augmentation for Peras' fit (RandomFlip, RandomCrop)

=head1 SYNOPSIS

  use AI::Telar::Peras qw(:all);
  $model->fit($x, $y, augment => [ RandomCrop(padding => 4), RandomFlip('horizontal') ], ...);

=head1 DESCRIPTION

Applied to training batches only (not part of the model: C<predict>, saving and ONNX are unaffected). When the label
or C<sample_weight> is an image of the same height and width as the input (segmentation), it gets the same transform
as its image; classification labels are left alone. See L<AI::Telar::Peras>.

=cut
