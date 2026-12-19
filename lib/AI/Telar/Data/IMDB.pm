package AI::Telar::Data::IMDB;
# IMDB (reseñas de películas, sentimiento positivo / negativo) directo a PDL, como keras.datasets.imdb (2026-12-08).
#
#   use AI::Telar::Data::IMDB qw(load_data);
#   my ($x_train, $y_train, $x_test, $y_test) = load_data('data/aclImdb', num_words => 20000, maxlen => 200);
#   # x: PDL float (N, maxlen) con ids de palabras; y: PDL float (N): 0 negativa, 1 positiva
#
# Lee las reseñas originales (aclImdb_v1.tar.gz de https://ai.stanford.edu/~amaas/data/sentiment/ descomprimido:
# train/{pos,neg}/*.txt y test/{pos,neg}/*.txt, 25000 + 25000) y arma los ids como Keras: 0 relleno, 1 inicio de
# la reseña, 2 palabra fuera del vocabulario, y las palabras de train por frecuencia desde 4 (index_from = 3); con
# num_words solo quedan los ids < num_words. Con maxlen, rellena y corta por delante (como pad_sequences, que deja
# las últimas maxlen palabras). El orden se baraja con una semilla fija (113, como Keras).
# La tokenización (minúsculas, sin <br />, palabras [a-z0-9] con apóstrofo interno) no es idéntica a la del .npz
# de Keras, que no se puede leer sin pickle de Python: los ids no coinciden uno a uno, los textos sí.
# Caché: $dir/telar_cache_imdb_<parte>_<num_words>_<maxlen>_{x,y} (PDL::IO::FastRaw).
use strict;
use warnings;
use Exporter 'import';
use List::Util qw(shuffle);
use PDL;
use PDL::IO::FastRaw;
our @EXPORT_OK = qw(load_data tokenize);

sub tokenize {
    my ($t) = @_;
    $t = lc $t;
    $t =~ s{<br\s*/?>}{ }g;
    return $t =~ /([a-z0-9]+(?:'[a-z]+)?)/g;
}

sub _read_part {                                     # ([[palabras], ...], [etiquetas]) de train o test
    my ($dir, $part, $verbose) = @_;
    my (@docs, @lab);
    for my $c ([ neg => 0 ], [ pos => 1 ]) {
        my $d = "$dir/$part/$c->[0]";
        opendir my $dh, $d or die "IMDB: falta $d (descomprimir aclImdb_v1.tar.gz en $dir/..)\n";
        my @f = sort grep { /\.txt$/ } readdir $dh;
        closedir $dh;
        die "IMDB: $d no tiene reseñas\n" unless @f;
        for my $f (@f) {
            open my $fh, '<:raw', "$d/$f" or die "IMDB: $d/$f: $!\n";
            local $/; my $t = <$fh>; close $fh;
            push @docs, [ tokenize($t) ]; push @lab, $c->[1];
        }
        printf STDERR "IMDB %s/%s: %d reseñas\n", $part, $c->[0], scalar @f if $verbose;
    }
    return (\@docs, \@lab);
}

sub load_data {
    my ($dir, %o) = @_;
    $dir //= 'data/aclImdb';
    my ($nw, $ml) = ($o{num_words} // 0, $o{maxlen} // 0);
    die "IMDB: hace falta maxlen para entregar una matriz (N, maxlen)\n" unless $ml > 0;
    my $tag = "$dir/telar_cache_imdb_%s_${nw}_${ml}";
    my @parts = qw(train test);
    if (($o{cache} // 1) && !grep { !-e sprintf($tag, $_) . '_x' || !-e sprintf($tag, $_) . '_y' } @parts) {
        return map { (readfraw(sprintf($tag, $_) . '_x'), readfraw(sprintf($tag, $_) . '_y')) } @parts;
    }
    my %data = map { $_ => [ _read_part($dir, $_, $o{verbose}) ] } @parts;
    # vocabulario: frecuencia en train (desempate alfabético), id = rango + 3
    my %cnt; for my $d (@{ $data{train}[0] }) { $cnt{$_}++ for @$d }
    my @w = sort { $cnt{$b} <=> $cnt{$a} || $a cmp $b } keys %cnt;
    my %id; $id{ $w[$_] } = $_ + 4 for 0 .. $#w;
    my @out;
    for my $part (@parts) {
        my ($docs, $lab) = @{ $data{$part} };
        my @ord = do { local $_; srand(113); shuffle 0 .. $#$docs };
        srand();
        my $x = zeroes(float, scalar @ord, $ml);
        my $y = float([ @{$lab}[@ord] ]);
        for my $r (0 .. $#ord) {
            my @s = (1, map { my $i = $id{$_} // 2; $nw && $i >= $nw ? 2 : $i } @{ $docs->[ $ord[$r] ] });
            @s = @s[ -$ml .. -1 ] if @s > $ml;                # deja las últimas maxlen (truncating 'pre')
            $x->slice("($r)," . ($ml - @s) . ':' . ($ml - 1)) .= float(\@s) if @s;   # relleno 0 al comienzo
        }
        if ($o{cache} // 1) { writefraw($x, sprintf($tag, $part) . '_x'); writefraw($y, sprintf($tag, $part) . '_y') }
        push @out, $x, $y;
    }
    return @out;
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Data::IMDB - the IMDB movie review sentiment dataset as PDL arrays, indexed like keras.datasets.imdb

=head1 SYNOPSIS

  use AI::Telar::Data::IMDB qw(load_data);
  my ($x_train, $y_train, $x_test, $y_test) = load_data('data/aclImdb', num_words => 20000, maxlen => 200);
  # x: float (N, maxlen) word ids; y: float (N), 0 negative, 1 positive

=head1 DESCRIPTION

Reads the original reviews (Maas et al. 2011): download C<aclImdb_v1.tar.gz> from
L<https://ai.stanford.edu/~amaas/data/sentiment/> and extract it (25000 train and 25000 test reviews). Ids follow
Keras: 0 padding, 1 start of review, 2 out of vocabulary, training-set words by frequency from 4; C<num_words>
keeps ids below it; C<maxlen> pads and truncates at the front (C<pad_sequences>). The order is shuffled with a
fixed seed. Tokenization (lowercase, C<< <br /> >> removed, C<[a-z0-9]> words with an inner apostrophe) is not
identical to Keras' pickled C<.npz>, so ids do not match one to one; the texts do. Results are cached as
C<telar_cache_imdb_*> files in the directory (C<< cache => 0 >> to skip). C<tokenize($text)> returns the words.

=cut
