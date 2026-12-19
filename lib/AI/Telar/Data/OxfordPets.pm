package AI::Telar::Data::OxfordPets;
# Oxford-IIIT Pet (segmentación) directo a PDL, con la división oficial trainval / test (2026-12-07).
#
#   use AI::Telar::Data::OxfordPets qw(load_data class_names);
#   my ($x_tv, $y_tv, $x_test, $y_test) = load_data('data/oxford-pets', image_size => [160, 160]);
#   # x: PDL float (N, 3, H, W) en [0,1]; y: PDL float (N, 1, H, W) con la clase por píxel: 0 mascota, 1 fondo, 2 borde
#
# $dir debe tener images/*.jpg y annotations/{trainval,test}.txt y annotations/trimaps/*.png (los dos .tar.gz de
# https://www.robots.ox.ac.uk/~vgg/data/pets/ descomprimidos). Los trimaps valen 1 (mascota), 2 (fondo) y 3 (borde);
# aquí se les resta 1, como en el ejemplo de Keras. Las máscaras se redimensionan con el vecino más cercano.
# Caché: los bytes redimensionados se guardan en $dir/telar_cache_<parte>_<H>x<W>_{x,y} (PDL::IO::FastRaw).
use strict;
use warnings;
use Exporter 'import';
use PDL;
use PDL::IO::FastRaw;
use AI::Telar::Data::ImageFolder qw(read_image);
our @EXPORT_OK = qw(load_data load_split class_names);

my @CLASSES = qw(pet background border);
sub class_names { @CLASSES }

sub _names {                                         # primera columna de trainval.txt / test.txt
    my ($file) = @_;
    open my $fh, '<', $file or die "OxfordPets: no puedo abrir $file: $!\n";
    my @n = map { /^(\S+)/ ? $1 : () } grep { !/^\s*#/ } <$fh>;
    close $fh;
    die "OxfordPets: $file no tiene nombres\n" unless @n;
    return @n;
}

# ($x, $y, \@nombres) de una parte ('trainval' o 'test')
sub load_split {
    my ($dir, $part, %o) = @_;
    my ($H, $W) = @{ $o{image_size} // [ 160, 160 ] };
    my @names = _names("$dir/annotations/$part.txt");
    splice(@names, $o{limit}) if $o{limit} && @names > $o{limit};
    my $use_cache = ($o{cache} // 1) && !$o{limit};
    my $cx = "$dir/telar_cache_${part}_${H}x${W}_x";
    my ($xb, $yb, @ok);
    if ($use_cache && -e $cx && -e "$cx.hdr" && -e "$dir/telar_cache_${part}_${H}x${W}_names") {
        $xb = readfraw($cx);
        $yb = readfraw("$dir/telar_cache_${part}_${H}x${W}_y");
        open my $fh, '<', "$dir/telar_cache_${part}_${H}x${W}_names" or die "OxfordPets: $!\n";
        chomp(@ok = <$fh>); close $fh;
    } else {
        my (@bx, @by, @bad);
        for my $i (0 .. $#names) {
            my $n = $names[$i];
            my ($bx, $by) = eval {
                my ($b1) = read_image("$dir/images/$n.jpg", image_size => [ $H, $W ]);
                my ($b2) = read_image("$dir/annotations/trimaps/$n.png", image_size => [ $H, $W ], color_mode => 'grayscale',
                                      interpolation => 'nearest');
                ($b1, $b2) };
            if (defined $by) {
                die sprintf("OxfordPets: %s: la foto trae %d bytes y la máscara %d (se esperaban %d y %d)\n",
                            $n, length $bx, length $by, 3 * $H * $W, $H * $W)
                    unless length($bx) == 3 * $H * $W && length($by) == $H * $W;
                if ($by =~ /[^\x01-\x03]/) {
                    my %c; $c{$_}++ for unpack 'C*', $by;
                    die "OxfordPets: la máscara de $n trae valores fuera de 1..3: " . join(' ', map { "$_=$c{$_}" } sort { $a <=> $b } keys %c) . "\n";
                }
                push @bx, $bx; push @by, $by; push @ok, $n;
            }
            else             { push @bad, $n; warn "OxfordPets: se omite $n: $@" }
            print STDERR "OxfordPets $part: ", $i + 1, " / ", scalar(@names), "\n" if $o{verbose} && ($i + 1) % 500 == 0;
        }
        die "OxfordPets: ninguna imagen legible en $dir/images\n" unless @ok;
        $xb = zeroes(byte, 3, $W, $H, scalar @ok); ${ $xb->get_dataref } = join '', @bx; $xb->upd_data; @bx = ();
        $yb = zeroes(byte, 1, $W, $H, scalar @ok); ${ $yb->get_dataref } = join '', @by; $yb->upd_data; @by = ();
        if ($use_cache) {
            writefraw($xb, $cx);
            writefraw($yb, "$dir/telar_cache_${part}_${H}x${W}_y");
            open my $fh, '>', "$dir/telar_cache_${part}_${H}x${W}_names" or die "OxfordPets: $!\n";
            print $fh map { "$_\n" } @ok; close $fh;
        }
    }
    my ($mn, $mx) = ($yb->min, $yb->max);
    die "OxfordPets: los trimaps deberían valer 1..3 y van de $mn a $mx\n" unless $mn >= 1 && $mx <= 3;
    my $x = $xb->float->reorder(3, 0, 2, 1);                                  # (N, C, H, W)
    $x = $x / 255 if $o{scale} // 1;          # sin /=: en PDL 2.085 un /= sobre la vista reordenada no surte efecto
    my $y = ($yb->float - 1)->reorder(3, 0, 2, 1);                            # (N, 1, H, W): 0 mascota, 1 fondo, 2 borde
    return ($x->sever, $y->sever, \@ok);
}

# ($x_trainval, $y_trainval, $x_test, $y_test [, \@nombres_trainval, \@nombres_test])
sub load_data {
    my ($dir, %o) = @_;
    $dir //= 'data/oxford-pets';
    die "OxfordPets: falta $dir/images o $dir/annotations (descomprimir images.tar.gz y annotations.tar.gz)\n"
        unless -d "$dir/images" && -d "$dir/annotations/trimaps";
    my ($xt, $yt, $nt) = load_split($dir, 'trainval', %o);
    my ($xs, $ys, $ns) = load_split($dir, 'test', %o);
    return ($xt, $yt, $xs, $ys, $nt, $ns);
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Data::OxfordPets - the Oxford-IIIT Pet segmentation dataset as PDL arrays

=head1 SYNOPSIS

  use AI::Telar::Data::OxfordPets qw(load_data class_names);
  my ($x_trainval, $y_trainval, $x_test, $y_test) = load_data('data/oxford-pets', image_size => [160, 160]);
  # x: float (N, 3, H, W) in [0,1]; y: float (N, 1, H, W), per-pixel class 0 pet, 1 background, 2 border

=head1 DESCRIPTION

Oxford-IIIT Pet (Parkhi et al. 2012), the dataset of Keras' U-Net segmentation example: photos of 37 cat and dog
breeds with a per-pixel trimap. It is not bundled: download C<images.tar.gz> and C<annotations.tar.gz> from
L<https://www.robots.ox.ac.uk/~vgg/data/pets/> and extract them into the directory (CC BY-SA 4.0).

C<load_data> returns the official split, trainval (3680 images) and test (3669), plus the image names of each
part as fifth and sixth values. Photos are resized bilinearly and masks with nearest neighbour. Options:
C<< image_size => [H, W] >> (default 160x160), C<< limit => $n >> (first C<$n> of each part, no cache),
C<< cache => 1 >> (stores the resized bytes as C<telar_cache_*> files in the directory, so later loads skip JPEG
decoding), C<< scale => 1 >>, C<< verbose => 1 >>. Unreadable files are skipped with a warning.
C<load_split($dir, 'trainval' | 'test', %options)> loads one part. See L<AI::Telar::Data::ES> (Spanish).

=cut
