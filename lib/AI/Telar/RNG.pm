package AI::Telar::RNG;
# Números aleatorios de Telar (2026-12-14). Todo lo aleatorio del framework (inicialización de pesos, barajado de
# lotes, máscaras de Dropout, aumentación) sale del generador de PDL (random / grandom), que set_random_seed fija con
# PDL::srandom. No se usa rand() de Perl: cualquier otro código puede consumirlo sin avisar (p. ej. el kernel de IPerl
# entre celdas de un notebook), y entonces la misma semilla daba resultados distintos en un script y en un notebook.
# Con este generador basta una semilla al inicio.
use strict;
use warnings;
use PDL::Lite;

sub uniform {                                       # $n valores en [0, 1)
    my ($n) = @_;
    return () unless $n > 0;
    return PDL->random($n)->list;
}
sub normal {                                        # $n valores normales (media $mu, desviación $sd)
    my ($n, $mu, $sd) = @_;
    return () unless $n > 0;
    return (PDL->grandom($n) * ($sd // 1) + ($mu // 0))->list;
}
sub shuffle {                                       # la lista en un orden al azar
    my @l = @_;
    return @l if @l < 2;
    return @l[ PDL->random(scalar @l)->qsorti->list ];
}
sub below { my ($k) = @_; int(PDL->random(1)->sclr * $k) }    # entero en [0, $k)
sub int32 { below(4294967296) }                                 # semilla de 32 bits (Dropout)

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::RNG - the random numbers of AI::Telar, from PDL's generator

=head1 SYNOPSIS

  use AI::Telar;
  AI::Telar->set_random_seed(42);       # one seed, at the start: weights, shuffling, Dropout, augmentation

  my @u = AI::Telar::RNG::uniform(10);  # [0, 1)
  my @g = AI::Telar::RNG::normal(10, 0, 0.1);
  my @o = AI::Telar::RNG::shuffle(0 .. 9);

=head1 DESCRIPTION

Everything random in Telar (weight initialization, batch shuffling, Dropout masks, data augmentation) draws from
PDL's generator (C<random>, C<grandom>), which C<set_random_seed> seeds. Perl's C<rand()> is not used: other code
can consume it without notice (for instance the IPerl kernel between notebook cells), which made the same seed give
different results in a script and in a notebook. With this generator, one seed at the start is enough.

=cut
