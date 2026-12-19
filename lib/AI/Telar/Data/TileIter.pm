package AI::Telar::Data::TileIter;
# Iterador de teselas (parches) sobre imágenes grandes, para entrenar sin apilar todo en memoria.
# Mismo protocolo que PDLIter (reset, next_batch, get_data, get_label): sirve para
# Peras Model->fit($iter, ...) y Module->fit(train_data => $iter).
use strict;
use warnings;
use PDL;
use Scalar::Util qw(blessed);
use AI::Telar::Data qw(pdl_to_tensor);

our $VERSION = '0.10';

sub new {
    my ($class, %a) = @_;
    my $src = $a{sources} // die "TileIter: sources requerido (lista de hashes o de subs)\n";
    die "TileIter: sources debe ser un arrayref no vacío\n" unless ref $src eq 'ARRAY' && @$src;
    my $P  = $a{patch_size} // die "TileIter: patch_size requerido\n";
    my $S  = $a{stride}     // $P;
    my $bs = $a{batch_size} // 32;
    die "TileIter: patch_size, stride y batch_size deben ser > 0\n" unless $P > 0 && $S > 0 && $bs > 0;
    my $self = bless {
        P => $P, S => $S, batch_size => $bs,
        max_tiles  => $a{max_tiles_per_epoch},
        shuffle    => ($a{shuffle} // (defined $a{max_tiles_per_epoch} ? 1 : 0)) ? 1 : 0,
        seed       => $a{seed},
        last_batch => $a{last_batch} // 'discard',
        context    => $a{context},
        _src => [], _all => [], _epoch => -1, _cursor => 0,
    }, $class;
    die "TileIter: last_batch debe ser 'discard' o 'keep'\n" unless $self->{last_batch} =~ /^(discard|keep)$/;

    # cargar cada fuente una vez (se guarda en memoria) e indexar sus teselas
    for my $i (0 .. $#$src) {
        my $s = ref $src->[$i] eq 'CODE' ? $src->[$i]->() : $src->[$i];
        die "TileIter: la fuente $i debe ser un hash { data, label, mask } (o una sub que lo devuelva)\n" unless ref $s eq 'HASH';
        my $d = $s->{data} // die "TileIter: fuente $i sin data\n";
        my %f;
        for my $k (qw(data label mask)) {
            next unless defined $s->{$k};
            my $p = $s->{$k};
            die "TileIter: fuente $i: $k debe ser un PDL\n" unless blessed($p) && $p->isa('PDL');
            $p = $p->dummy(0, 1) if $p->ndims == 2;                     # (H, W) -> (1, H, W)
            die "TileIter: fuente $i: $k debe ser (C, H, W) o (H, W)\n" unless $p->ndims == 3;
            $f{$k} = $p->float->sever;
        }
        my (undef, $H, $W) = $f{data}->dims;
        for my $k (grep { $_ ne 'data' } keys %f) {
            my (undef, $h, $w) = $f{$k}->dims;
            die "TileIter: fuente $i: $k ($h x $w) no calza con data ($H x $W)\n" unless $h == $H && $w == $W;
        }
        die "TileIter: fuente $i: mask debe tener 1 canal\n" if defined $f{mask} && $f{mask}->dim(0) != 1;
        die "TileIter: fuente $i ($H x $W) es menor que patch_size $P\n" if $H < $P || $W < $P;
        push @{ $self->{_src} }, \%f;
        for (my $y = 0; $y + $P <= $H; $y += $S) {
            for (my $x = 0; $x + $P <= $W; $x += $S) { push @{ $self->{_all} }, [ $i, $y, $x ] }
        }
    }
    my $nt = $self->num_samples;
    die "TileIter: $nt teselas no alcanzan para un batch de $bs\n" if $self->{last_batch} eq 'discard' && $nt < $bs;
    $self->{_tiles} = $self->{_all};
    return $self;
}

sub total_tiles { scalar @{ $_[0]{_all} } }
sub num_samples {                                   # teselas por época
    my ($s) = @_;
    my $n = @{ $s->{_all} };
    return defined $s->{max_tiles} && $s->{max_tiles} < $n ? $s->{max_tiles} : $n;
}
sub batch_size  { $_[0]{batch_size} }
sub num_batches {
    my ($s) = @_; my $n = $s->num_samples;
    return $s->{last_batch} eq 'discard' ? int($n / $s->{batch_size}) : int(($n + $s->{batch_size} - 1) / $s->{batch_size});
}
sub epoch { $_[0]{_epoch} }

# orden determinista por hash(índice, semilla, época): no toca srand
sub _order {
    my ($self) = @_;
    my @idx = 0 .. $#{ $self->{_all} };
    return \@idx unless $self->{shuffle};
    if (!defined $self->{seed}) { require AI::Telar::RNG; return [ AI::Telar::RNG::shuffle(@idx) ] }
    require AI::Telar::Backward;
    my $h  = \&AI::Telar::Backward::_pcg;
    my $hs = $h->(($h->($self->{seed}) ^ ($self->{_epoch} * 0x9E3779B9)) & 0xFFFFFFFF);
    return [ map { $_->[1] } sort { $a->[0] <=> $b->[0] || $a->[1] <=> $b->[1] }
             map { [ $h->(($_ ^ $hs) & 0xFFFFFFFF), $_ ] } @idx ];
}

# cada reset es una época nueva: con max_tiles_per_epoch se sortea otro subconjunto
sub reset {
    my ($self) = @_;
    $self->{_epoch}++;
    my $o = $self->_order;
    my $n = $self->num_samples;
    $self->{_tiles}  = [ @{ $self->{_all} }[ @$o[0 .. $n-1] ] ];
    $self->{_cursor} = 0;
}

sub next_batch {
    my ($self) = @_;
    $self->reset if $self->{_epoch} < 0;
    my $bs = $self->{batch_size};
    my $t  = $self->{_tiles};
    my $c  = $self->{_cursor};
    my $rest = @$t - $c;
    return 0 if $rest <= 0 || ($rest < $bs && $self->{last_batch} eq 'discard');
    my @b = @$t[ $c .. ($c + ($rest < $bs ? $rest : $bs) - 1) ];
    $self->{_cursor} += @b;
    my $P1 = $self->{P} - 1;
    my %cur;
    for my $k (qw(data label mask)) {
        next unless defined $self->{_src}[0]{$k};
        my $stk = cat(map { my ($i, $y, $x) = @$_;
                            $self->{_src}[$i]{$k}->slice(':,' . "$y:" . ($y+$P1) . ',' . "$x:" . ($x+$P1)) } @b);  # (C,P,P,B)
        $cur{$k} = pdl_to_tensor($stk->reorder(3, 0, 1, 2)->sever, $self->{context});                       # (B,C,P,P)
    }
    $self->{_cur} = \%cur;
    return 1;
}

sub get_data  { my $c = $_[0]{_cur} or die "TileIter: llama next_batch antes\n"; [ $c->{data}, (defined $c->{mask} ? $c->{mask} : ()) ] }
sub get_label { my $c = $_[0]{_cur} or die "TileIter: llama next_batch antes\n"; [ (defined $c->{label} ? $c->{label} : ()) ] }

1;

__END__

=head1 NAME

AI::Telar::Data::TileIter - batches of patches cut from large images

=head1 SYNOPSIS

  use AI::Telar::Data::TileIter;

  my $it = AI::Telar::Data::TileIter->new(
      sources => [ map { my $f = $_; sub { load_pair($f) } } @files ],  # or hashes
      patch_size          => 128,
      stride              => 64,
      batch_size          => 64,
      max_tiles_per_epoch => 10000,   # optional: a new random subset every epoch
      seed                => 42,      # reproducible order (does not touch srand)
  );
  $model->fit($it, epochs => 50, callbacks => [ ... ]);       # Peras

  # each source: { data => PDL (C,H,W), label => PDL (C',H,W), mask => PDL (1,H,W) }
  # (H,W) PDLs are taken as one channel.

=head1 DESCRIPTION

Indexes every C<patch_size> x C<patch_size> tile on a regular grid with step
C<stride> over each source image, and serves them in batches with the same
protocol as L<AI::Telar::Data::PDLIter> (C<reset>, C<next_batch>,
C<get_data> = C<[data, mask]>, C<get_label> = C<[label]>). Only the batch being
served is converted to a GPU tensor; the source images stay in memory as PDLs
(each source is loaded once, so a sub can read it from disk).

Each C<reset> starts a new epoch. With C<max_tiles_per_epoch>, every epoch uses
a different subset of that size; with C<shuffle> (default on when
C<max_tiles_per_epoch> is set) the order changes every epoch. With C<seed> the
sequence of subsets is reproducible. C<last_batch> is C<'discard'> (default) or
C<'keep'>.

Methods: C<num_samples> (tiles per epoch), C<total_tiles>, C<num_batches>,
C<batch_size>, C<epoch>.

=cut
