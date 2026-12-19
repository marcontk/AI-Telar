package AI::Telar::Data::PDLIter;
# Iterador de datos en memoria sobre pilas PDL (N, C, H, W), con el protocolo de MXNet
# (reset, next_batch, get_data, get_label), el mismo que usa InterfDataLoaderMF.
#
#   my $it = AI::Telar::Data::PDLIter->new(
#       data  => $input_stack,     # PDL (N, C, H, W)
#       label => $label_stack,     # PDL (N, C', H', W') (opcional; p. ej. (N, D, 1, 1) para vectores)
#       mask  => $mask_stack,      # PDL (N, 1, H', W')  (opcional; mismo H', W' que label)
#       batch_size => 32,
#       shuffle    => 0,           # 1: baraja en cada reset
#       last_batch => 'discard',   # 'discard' (como el entrenamiento MXNet) | 'keep'
#       augment    => sub { ... },  # opcional: recibe (data, label, mask) del batch como PDL (B, C, H, W) y devuelve
#                                   # data de la misma forma, o (data, label[, mask]) si cambia también las etiquetas
#                                   # (segmentación: el mismo volteo para la imagen y su máscara); se aplica en cada batch
#   );
#   get_data  -> [ data_tensor, mask_tensor ]   (sin mask: [ data_tensor ])
#   get_label -> [ label_tensor ]
use strict;
use warnings;
use PDL;
use AI::Telar::RNG;

sub new {
    my ($class, %a) = @_;
    my $data = $a{data} // die "PDLIter: data requerido (PDL (N,C,H,W))\n";
    die "PDLIter: data debe ser un PDL 4D (N,C,H,W)\n" unless ref($data) && $data->isa('PDL') && $data->ndims == 4;
    my ($N, undef, $H, $W) = $data->dims;
    for my $k (qw(label mask)) {
        next unless defined $a{$k};
        my $p = $a{$k};
        die "PDLIter: $k debe ser un PDL 4D (N,C,H,W)\n" unless ref($p) && $p->isa('PDL') && $p->ndims == 4;
        my @d = $p->dims;
        die "PDLIter: $k tiene $d[0] muestras y data $N\n" unless $d[0] == $N;
    }
    # la etiqueta puede tener otra forma que la entrada (clasificar, regresión); la máscara pondera la salida:
    # mismo H, W que la etiqueta (o que data si no hay etiqueta)
    if (defined $a{mask}) {
        my (undef, undef, $mh, $mw) = $a{mask}->dims;
        my (undef, undef, $rh, $rw) = (defined $a{label} ? $a{label} : $data)->dims;
        die "PDLIter: mask (H=$mh, W=$mw) no calza con " . (defined $a{label} ? 'label' : 'data') . " (H=$rh, W=$rw)\n"
            unless $mh == $rh && $mw == $rw;
    }
    die "PDLIter: mask debe tener 1 canal\n" if defined $a{mask} && ($a{mask}->dims)[1] != 1;
    my $bs = $a{batch_size} // 32;
    my $lb = $a{last_batch} // 'discard';
    die "PDLIter: last_batch debe ser 'discard' o 'keep'\n" unless $lb eq 'discard' || $lb eq 'keep';
    # Se guarda todo en NHWC contiguo, PDL (C, W, H, N): cada muestra es un bloque contiguo de memoria y un
    # batch (barajado o no) se arma juntando bloques, sin transponer en cada batch. Si llega una vista
    # (p. ej. desde Peras::fit), esta es la única copia.
    my %nhwc = map { $_ => $a{$_}->reorder(1, 3, 2, 0)->float->sever } grep { defined $a{$_} } qw(data label mask);
    my $self = bless {
        data => $nhwc{data}, label => $nhwc{label}, mask => $nhwc{mask},
        batch_size => $bs, shuffle => ($a{shuffle} ? 1 : 0), last_batch => $lb, augment => $a{augment},
        context => $a{context}, N => $N, _cursor => 0, _order => [ 0 .. $N-1 ], _cache => [],
    }, $class;
    $self->{_nb} = $lb eq 'discard' ? int($N / $bs) : int(($N + $bs - 1) / $bs);
    die "PDLIter: $N muestras no alcanzan para un batch de $bs (last_batch => 'discard')\n" unless $self->{_nb};
    return $self;
}

sub num_samples { $_[0]{N} }
sub batch_size  { $_[0]{batch_size} }
sub num_batches { $_[0]{_nb} }

sub reset {
    my ($self) = @_;
    $self->{_cursor} = 0;
    $self->{_order} = [ AI::Telar::RNG::shuffle(0 .. $self->{N}-1) ] if $self->{shuffle};   # generador de PDL (set_random_seed)
}

sub next_batch {
    my ($self) = @_;
    my $b = $self->{_cursor};
    return 0 if $b >= $self->{_nb};
    $self->{_cursor}++;
    # sin barajar, los batches son fijos: se convierten una sola vez y se reutilizan
    my $fixed = !$self->{shuffle} && !$self->{augment};
    if ($fixed && $self->{_cache}[$b]) { $self->{_cur} = $self->{_cache}[$b]; return 1 }
    my $bs = $self->{batch_size};
    my $i0 = $b * $bs;
    my $i1 = $i0 + $bs - 1; $i1 = $self->{N} - 1 if $i1 > $self->{N} - 1;
    my $take = $self->{shuffle}
        ? do { my $idx = pdl(long, [ @{ $self->{_order} }[$i0 .. $i1] ]); sub { $_[0]->dice_axis(3, $idx) } }
        : sub { $_[0]->slice(":,:,:,$i0:$i1") };
    require AI::Telar::Backend; require AI::Telar::Tensor;               # en tiempo de ejecución, como pdl_to_tensor
    my $ctx = $self->{context} // AI::Telar::Backend::context();
    my (%cur, %p);
    $p{$_} = $take->($self->{$_})->sever for grep { defined $self->{$_} } qw(data label mask);   # (C, W, H, B) = NHWC
    if ($self->{augment}) {
        # augment recibe (data, label, mask) del batch como (B, C, H, W) y devuelve data, o (data, label[, mask]) si
        # transforma también las etiquetas (segmentación: el mismo volteo para la imagen y su máscara)
        my @r = $self->{augment}->(map { defined $p{$_} ? $p{$_}->reorder(3, 0, 2, 1) : undef } qw(data label mask));
        my @k = qw(data label mask);
        for my $j (0 .. $#r) {
            next unless defined $r[$j] && defined $p{ $k[$j] };
            $p{ $k[$j] } = $r[$j]->reorder(1, 3, 2, 0)->float->sever;
        }
    }
    $cur{$_} = AI::Telar::Tensor->from_pdl_packed($p{$_}, $ctx, [ reverse $p{$_}->dims ]) for keys %p;
    $self->{_cur} = \%cur;
    $self->{_cache}[$b] = \%cur if $fixed;
    return 1;
}

sub get_data  { my $c = $_[0]{_cur} or die "PDLIter: llama next_batch antes\n"; [ $c->{data}, (defined $c->{mask} ? $c->{mask} : ()) ] }
sub get_label { my $c = $_[0]{_cur} or die "PDLIter: llama next_batch antes\n"; [ (defined $c->{label} ? $c->{label} : ()) ] }

1;
