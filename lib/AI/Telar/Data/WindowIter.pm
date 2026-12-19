package AI::Telar::Data::WindowIter;
# Ventanas de una serie de tiempo como lotes (2026-12-13), como keras.utils.timeseries_dataset_from_array: la
# ventana i toma las filas i, i + r, ..., i + r·(L - 1) de data (r = sampling_rate, L = sequence_length) y su
# objetivo es targets[i]. Las ventanas se arman lote a lote (no se apilan en memoria). Mismo protocolo que PDLIter
# (reset, next_batch, get_data, get_label): sirve para Peras Model->fit($iter, ...) y validation_data => $iter.
use strict;
use warnings;
use PDL;
use Scalar::Util qw(blessed);
use AI::Telar::Data qw(pdl_to_tensor);

our $VERSION = '0.10';

sub new {
    my ($class, %a) = @_;
    my $X = $a{data} // die "WindowIter: data requerido (PDL (T, F) o (T))\n";
    die "WindowIter: data debe ser un PDL (T, F) o (T)\n" unless blessed($X) && $X->isa('PDL') && $X->ndims >= 1 && $X->ndims <= 2;
    $X = $X->dummy(1, 1) if $X->ndims == 1;                                    # (T) -> (T, 1)
    my $L  = $a{sequence_length} // die "WindowIter: sequence_length requerido\n";
    my $r  = $a{sampling_rate}   // 1;
    my $st = $a{sequence_stride} // 1;
    my $bs = $a{batch_size}      // 128;
    die "WindowIter: sequence_length, sampling_rate, sequence_stride y batch_size deben ser > 0\n" unless $L > 0 && $r > 0 && $st > 0 && $bs > 0;
    my $T = $X->dim(0);
    my $n = $T - ($L - 1) * $r;                                                # ventanas que caben
    my $Y;
    if (defined $a{targets}) {
        $Y = $a{targets};
        die "WindowIter: targets debe ser un PDL (T) o (T, K)\n" unless blessed($Y) && $Y->isa('PDL') && $Y->ndims >= 1 && $Y->ndims <= 2;
        $Y = $Y->dummy(1, 1) if $Y->ndims == 1;
        $n = $Y->dim(0) if $Y->dim(0) < $n;
    }
    die "WindowIter: la serie ($T filas) no alcanza para una ventana de $L pasos cada $r\n" if $n < 1;
    my $self = bless { X => $X->float, Y => (defined $Y ? $Y->float : undef), L => $L, r => $r, batch_size => $bs,
                       starts => [ grep { $_ % $st == 0 } 0 .. $n - 1 ], shuffle => $a{shuffle} ? 1 : 0, seed => $a{seed},
                       last_batch => $a{last_batch} // 'keep', context => $a{context}, _epoch => -1, _cursor => 0 }, $class;
    die "WindowIter: last_batch debe ser 'discard' o 'keep'\n" unless $self->{last_batch} =~ /^(discard|keep)$/;
    $self->{_order} = $self->{starts};
    return $self;
}

sub num_samples { scalar @{ $_[0]{starts} } }
sub batch_size  { $_[0]{batch_size} }
sub num_batches {
    my ($s) = @_; my $n = $s->num_samples; my $b = $s->{batch_size};
    return $s->{last_batch} eq 'discard' ? int($n / $b) : int(($n + $b - 1) / $b);
}
sub epoch { $_[0]{_epoch} }

sub reset {
    my ($self) = @_;
    $self->{_epoch}++;
    my @o = @{ $self->{starts} };
    if ($self->{shuffle} && defined $self->{seed}) {                           # orden propio: hash(índice, semilla, época)
        require AI::Telar::Backward;
        my $h  = \&AI::Telar::Backward::_pcg;
        my $hs = $h->(($h->($self->{seed}) ^ ($self->{_epoch} * 0x9E3779B9)) & 0xFFFFFFFF);
        @o = map { $_->[1] } sort { $a->[0] <=> $b->[0] || $a->[1] <=> $b->[1] } map { [ $h->(($_ ^ $hs) & 0xFFFFFFFF), $_ ] } @o;
    } elsif ($self->{shuffle}) {                                               # generador de PDL (set_random_seed)
        require AI::Telar::RNG; @o = AI::Telar::RNG::shuffle(@o);
    }
    $self->{_order} = \@o;
    $self->{_cursor} = 0;
}

# las ventanas de los inicios @i como PDL (B, L, F) y sus objetivos (B, K)
sub windows {
    my ($self, @i) = @_;
    my ($L, $r, $B) = ($self->{L}, $self->{r}, scalar @i);
    my $idx = pdl(long, \@i)->dummy(1, $L) + $r * sequence(long, $L)->dummy(0, $B);   # (B, L): b el eje rápido
    my $x = $self->{X}->dice_axis(0, $idx->flat)->reshape($B, $L, $self->{X}->dim(1));
    my $y = defined $self->{Y} ? $self->{Y}->dice_axis(0, pdl(long, \@i))->sever : undef;
    return ($x->sever, $y);
}

sub next_batch {
    my ($self) = @_;
    $self->reset if $self->{_epoch} < 0;
    my $o = $self->{_order}; my $c = $self->{_cursor}; my $bs = $self->{batch_size};
    my $rest = @$o - $c;
    return 0 if $rest <= 0 || ($rest < $bs && $self->{last_batch} eq 'discard');
    my @i = @$o[ $c .. $c + ($rest < $bs ? $rest : $bs) - 1 ];
    $self->{_cursor} += @i;
    my ($x, $y) = $self->windows(@i);
    $self->{_cur} = { data  => pdl_to_tensor($x->reorder(0, 2, 1)->dummy(2, 1), $self->{context}),          # (B, F, 1, L) = [B,1,L,F]
                      (defined $y ? (label => pdl_to_tensor($y->dummy(2, 1)->dummy(3, 1), $self->{context})) : ()) };   # (B, K, 1, 1)
    return 1;
}

sub get_data  { my $c = $_[0]{_cur} or die "WindowIter: llama next_batch antes\n"; [ $c->{data} ] }
sub get_label { my $c = $_[0]{_cur} or die "WindowIter: llama next_batch antes\n"; [ (defined $c->{label} ? $c->{label} : ()) ] }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Data::WindowIter - batches of windows over a time series (like Keras timeseries_dataset_from_array)

=head1 SYNOPSIS

  use AI::Telar::Data::WindowIter;

  # X: PDL (T, F) features, one row per time step; y: PDL (T) targets
  my $it = AI::Telar::Data::WindowIter->new(data => $X, targets => $y, sequence_length => 120,
                                             sampling_rate => 6, batch_size => 256);
  $model->fit($it, epochs => 10, validation_data => $val_it);     # Peras, inputs (N, 120, F)

=head1 DESCRIPTION

Window C<i> takes rows C<i, i + r, ..., i + r(L - 1)> of C<data> (C<r = sampling_rate>, C<L = sequence_length>),
and its target is C<targets[i]>; windows start every C<sequence_stride> rows, and as many as fit (and, with
targets, no more than their rows), as in C<keras.utils.timeseries_dataset_from_array>. Batches are built one at a
time, so the windows are never stacked in memory. Options: C<batch_size> (128), C<shuffle> (0, as Keras), C<seed>,
C<last_batch> (C<keep>, as Keras, or C<discard>), C<context>. C<windows(@starts)> returns the PDL windows
C<(B, L, F)> and targets C<(B, K)>.

=cut
