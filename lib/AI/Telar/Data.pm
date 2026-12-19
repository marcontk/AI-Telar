package AI::Telar::Data;
# Conversión PDL <-> Tensor de Telar, con el layout resuelto en un solo lugar.
#
#   Convención de usuario (la de MXNet y la de InterfDataLoaderMF): PDL con dims (N, C, H, W).
#   Telar guarda NHWC en orden de fila (C más rápido), que en PDL son dims (C, W, H, N)
#   y la shape del Tensor es la inversa: [N, H, W, C].   (verificado en tools/check_pdl_layout.pl)
use strict;
use warnings;
use PDL;
use Exporter 'import';
our @EXPORT_OK = qw(pdl_to_tensor tensor_to_pdl imagenet_normalize);

# PDL (N, C, H, W) -> Tensor NHWC [N, H, W, C]
sub pdl_to_tensor {
    my ($pdl, $ctx) = @_;
    die "pdl_to_tensor: se espera un PDL con dims (N,C,H,W)\n"
        unless ref($pdl) && $pdl->isa('PDL') && $pdl->ndims == 4;
    require AI::Telar::Backend;
    require AI::Telar::Tensor;
    $ctx //= AI::Telar::Backend::context();
    my $p = $pdl->reorder(1, 3, 2, 0)->float->sever;                  # (C, W, H, N)
    return AI::Telar::Tensor->from_pdl_packed($p, $ctx, [ reverse $p->dims ]);
}

# Normalización de ImageNet (la que esperan los modelos preentrenados en ImageNet: ResNet, VGG, ...):
#   imagenet_normalize($x)   $x: PDL (N, 3, H, W) RGB en [0, 1]  ->  (x - media) / desviación por canal
#   media (0.485, 0.456, 0.406), desviación (0.229, 0.224, 0.225)
sub imagenet_normalize {
    my ($x, %o) = @_;
    die "imagenet_normalize: se espera un PDL (N, 3, H, W)\n" unless ref($x) && $x->isa('PDL') && $x->ndims == 4 && $x->dim(1) == 3;
    my $mean = PDL->pdl($o{mean} // [0.485, 0.456, 0.406])->float->dummy(0, 1);   # (1, 3): canal en el eje 1
    my $std  = PDL->pdl($o{std}  // [0.229, 0.224, 0.225])->float->dummy(0, 1);
    return (($x->float - $mean) / $std)->sever;
}

# Tensor NHWC [N, H, W, C] -> PDL (N, C, H, W)
sub tensor_to_pdl {
    my ($t) = @_;
    my @s = @{ $t->shape };
    die "tensor_to_pdl: se espera un Tensor 4D [N,H,W,C], recibido [@s]\n" unless @s == 4;
    my $buf = $t->to_packed;   # espera a la GPU
    my $p = zeroes(float, reverse @s);                                  # (C, W, H, N)
    ${ $p->get_dataref } = $buf;
    $p->upd_data;
    return $p->reorder(3, 0, 2, 1)->sever;                             # (N, C, H, W)
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Data - conversión PDL (N,C,H,W) <-> Tensor de Telar

=head1 SYNOPSIS

  use AI::Telar::Data qw(pdl_to_tensor tensor_to_pdl imagenet_normalize);
  my $t   = pdl_to_tensor($stack);       # PDL (N,C,H,W) -> Tensor
  my $pdl = tensor_to_pdl($t);           # Tensor -> PDL (N,C,H,W)
  my $xn  = imagenet_normalize($x);      # RGB en [0,1] (N,3,H,W) -> normalizado como ImageNet

=cut
