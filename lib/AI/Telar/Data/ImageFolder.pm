package AI::Telar::Data::ImageFolder;
# Carpeta de imágenes (una subcarpeta por clase) directo a PDL, como keras.utils.image_dataset_from_directory,
# y división train/val/test determinista y estratificada.
use strict;
use warnings;
use Exporter 'import';
use File::Find ();
use File::Spec;
use List::Util ();                         # nombres completos: PDL exporta su propio sum
use PDL;
our @EXPORT_OK = qw(load_image_folder split_dataset read_image);

my @EXT = qw(png jpg jpeg bmp gif tif tiff);

# Lee una imagen como bytes 8 bits fila a fila (RGB intercalado, o gris), con el tamaño pedido.
sub read_image {
    my ($path, %o) = @_;
    require Imager;
    my $img = Imager->new(file => $path)
        or die "ImageFolder: no se pudo leer $path: " . Imager->errstr . "\n";
    my $gray = ($o{color_mode} // 'rgb') eq 'grayscale';
    my $ch = $img->getchannels;
    if ($gray) { $img = $img->convert(preset => 'gray') if $ch >= 3; }
    else       { $img = $img->convert(preset => 'rgb')  if $ch <= 2; }     # gris (con o sin alfa) -> RGB
    my ($H0, $W0) = ($img->getheight, $img->getwidth);
    my ($H, $W) = @{ $o{image_size} // [ $H0, $W0 ] };
    my $interp = $o{interpolation} // 'bilinear';
    die "read_image: interpolation 'bilinear' o 'nearest'\n" unless $interp =~ /^(bilinear|nearest)$/;
    my $chans = $gray ? [0] : [0, 1, 2];                                       # sin canal alfa
    my $C = @$chans;
    if ($interp eq 'nearest' && ($W != $W0 || $H != $H0)) {
        # vecino más cercano exacto (máscaras de clases: no inventa valores): fila floor((i+0.5)·H0/H), ídem columnas.
        # No se usa Imager (qtype 'preview'): redondea el tamaño y puede entregar una fila menos.
        my $all = join '', map { scalar $img->getsamples(y => $_, type => '8bit', channels => $chans) } 0 .. $H0 - 1;
        my $p = zeroes(byte, $C, $W0, $H0); ${ $p->get_dataref } = $all; $p->upd_data;
        my $yi = long(floor((sequence($H) + 0.5) * $H0 / $H))->clip(0, $H0 - 1);
        my $xi = long(floor((sequence($W) + 0.5) * $W0 / $W))->clip(0, $W0 - 1);
        my $q = $p->dice_axis(2, $yi)->dice_axis(1, $xi)->sever;
        return (${ $q->get_dataref }, $H, $W);
    }
    if ($W != $W0 || $H != $H0) {
        $img = $img->scale(xpixels => $W, ypixels => $H, type => 'nonprop');
        die "read_image: $path: Imager redimensionó a " . $img->getheight . 'x' . $img->getwidth . " en vez de ${H}x$W\n"
            if $img->getwidth != $W || $img->getheight != $H;
    }
    my $buf = join '', map { scalar $img->getsamples(y => $_, type => '8bit', channels => $chans) } 0 .. $H - 1;
    die "read_image: $path: " . length($buf) . " bytes en vez de " . $C * $H * $W . "\n" unless length($buf) == $C * $H * $W;
    return ($buf, $H, $W);
}

# ($x, $y, \@class_names, \@paths) = load_image_folder($dir, image_size => [H, W], ...)
#   x: PDL float (N, C, H, W) en [0,1] (C = 3, o 1 con color_mode => 'grayscale'); y: PDL float (N)
#   La clase de una imagen es la primera subcarpeta bajo $dir (las subcarpetas más profundas cuentan
#   para esa clase); clases y archivos en orden alfabético: misma carpeta, mismo resultado.
sub load_image_folder {
    my ($dir, %o) = @_;
    die "load_image_folder: no existe la carpeta '$dir'\n" unless defined $dir && -d $dir;
    my %ext = map { lc($_) => 1 } @{ $o{extensions} // \@EXT };
    my @classes = $o{class_names} ? @{ $o{class_names} } : do {
        opendir(my $dh, $dir) or die "load_image_folder: no puedo abrir '$dir': $!\n";
        my @d = sort grep { !/^\./ && -d File::Spec->catdir($dir, $_) } readdir $dh;
        closedir $dh; @d };
    die "load_image_folder: '$dir' no tiene subcarpetas de clase\n" unless @classes;

    my (@paths, @labels);
    for my $k (0 .. $#classes) {
        my $cdir = File::Spec->catdir($dir, $classes[$k]);
        die "load_image_folder: no existe la clase '$classes[$k]' en '$dir'\n" unless -d $cdir;
        my @f;
        File::Find::find({ no_chdir => 1, wanted => sub {
            return unless -f $_ && /\.([^.\/]+)$/ && $ext{ lc $1 };
            push @f, $_ } }, $cdir);
        @f = sort @f;
        splice(@f, $o{limit_per_class}) if $o{limit_per_class} && @f > $o{limit_per_class};
        push @paths, @f; push @labels, ($k) x @f;
    }
    die "load_image_folder: no hay imágenes en '$dir'\n" unless @paths;

    my $mode = $o{color_mode} // 'rgb';
    die "load_image_folder: color_mode 'rgb' o 'grayscale'\n" unless $mode =~ /^(rgb|grayscale)$/;
    my $C = $mode eq 'rgb' ? 3 : 1;
    my $size = $o{image_size};
    my @buf;
    for my $i (0 .. $#paths) {
        my ($b, $H, $W) = read_image($paths[$i], image_size => $o{image_size}, color_mode => $mode);   # sin image_size: tamaño original
        $size //= [ $H, $W ];                     # sin image_size: todas deben medir como la primera
        die "load_image_folder: $paths[$i] mide ${H}x$W y las anteriores $size->[0]x$size->[1] (usa image_size)\n"
            if $H != $size->[0] || $W != $size->[1];
        push @buf, $b;
    }
    my ($H, $W) = @$size;
    my $x = zeroes(byte, $C, $W, $H, scalar @paths);                      # mismo orden que los bytes
    ${ $x->get_dataref } = join '', @buf; @buf = (); $x->upd_data;
    $x = $x->float->reorder(3, 0, 2, 1);                                    # (N, C, H, W)
    $x = $x / 255 if $o{scale} // 1;          # sin /=: en PDL 2.085 un /= sobre la vista reordenada no surte efecto
    return ($x->sever, pdl(float, \@labels), \@classes, \@paths);
}

# Mezcla determinista: orden por hash(índice, semilla), sin tocar el generador global de Perl.
sub _perm {
    my ($idx, $seed) = @_;
    unless (defined $seed) { require AI::Telar::RNG; return [ AI::Telar::RNG::shuffle(@$idx) ] }
    require AI::Telar::Backward;
    my $h  = \&AI::Telar::Backward::_pcg;
    my $hs = $h->($seed);
    return [ map { $_->[1] } sort { $a->[0] <=> $b->[0] || $a->[1] <=> $b->[1] } map { [ $h->(($_ ^ $hs) & 0xFFFFFFFF), $_ ] } @$idx ];
}

# %parts = split_dataset($x, $y, train => 0.7, val => 0.15, test => 0.15, seed => 42, stratify => 1)
#   Devuelve train => { x, y, index }, val => {...}, test => {...} (index: posiciones en los datos
#   originales, p. ej. para recuperar las rutas). stratify: misma proporción de cada clase en cada parte.
#   Con la misma semilla, la misma división (no depende de srand).
#   groups => \@g (un valor por muestra, p. ej. la escena): los grupos no se parten; cada grupo entero va a una
#   sola parte, hasta acercarse a las proporciones en número de muestras. Con groups no se estratifica.
#   shuffle => 0: tramos consecutivos en el orden original (series de tiempo: entrenamiento, después validación,
#   después prueba). No baraja ni estratifica; $y puede ser undef (entonces las partes no llevan y).
sub split_dataset {
    my ($x, $y, %o) = @_;
    my $shuffle = $o{shuffle} // 1;
    die "split_dataset: y es obligatorio salvo con shuffle => 0\n" if !defined $y && $shuffle;
    die "split_dataset: shuffle => 0 no se combina con groups\n" if !$shuffle && $o{groups};
    my $N = ($x->dims)[0];
    die "split_dataset: x tiene $N muestras e y " . ($y->dims)[0] . "\n" if defined $y && ($y->dims)[0] != $N;
    my %r = (train => $o{train} // 0.7, val => $o{val} // 0.15);
    $r{test} = $o{test} // (1 - $r{train} - $r{val});
    die "split_dataset: las proporciones deben ser >= 0 y sumar 1\n"
        if grep({ $_ < 0 } values %r) || abs(List::Util::sum(values %r) - 1) > 1e-6;
    my %idx = map { $_ => [] } qw(train val test);
    if (!$shuffle) {                                                # tramos consecutivos, sin mezclar
        my $nt = int($r{train} * $N + 1e-9); my $nv = int($r{val} * $N + 1e-9);
        my %out;
        for ([ train => 0, $nt - 1 ], [ val => $nt, $nt + $nv - 1 ], [ test => $nt + $nv, $N - 1 ]) {
            my ($k, $a, $b) = @$_;
            next if $b < $a;
            my $ii = sequence(indx, $b - $a + 1) + $a;
            $out{$k} = { x => $x->slice("$a:$b")->sever, index => $ii };
            $out{$k}{y} = $y->slice("$a:$b")->sever if defined $y;
        }
        return %out;
    }
    if (my $grp = $o{groups}) {                                     # división por grupos (p. ej. escenas)
        $grp = [ $grp->list ] if ref($grp) ne 'ARRAY';
        die "split_dataset: groups tiene " . scalar(@$grp) . " valores y hay $N muestras\n" unless @$grp == $N;
        my (%members, @keys);
        for my $i (0 .. $N - 1) { push @keys, $grp->[$i] unless $members{ $grp->[$i] }; push @{ $members{ $grp->[$i] } }, $i }
        @keys = sort @keys;
        my $order = _perm([ 0 .. $#keys ], $o{seed});              # orden de los grupos, determinista con seed
        my ($cum, @cut) = (0, $r{train} * $N, ($r{train} + $r{val}) * $N);
        for my $k (@$order) {
            my $m = $members{ $keys[$k] };
            # el grupo va a la parte donde cae su punto medio acumulado
            my $mid  = $cum + @$m / 2;
            my $part = $mid < $cut[0] ? 'train' : $mid < $cut[1] ? 'val' : 'test';
            push @{ $idx{$part} }, @$m;
            $cum += @$m;
        }
    } else {                                                        # división por muestras, estratificada
        my $strat = $o{stratify} // 1;
        my @groups = $strat ? do { my %g; push @{ $g{ $y->at($_) } }, $_ for 0 .. $N - 1; map { $g{$_} } sort { $a <=> $b } keys %g }
                            : ([ 0 .. $N - 1 ]);
        my $gi = 0;
        for my $g (@groups) {
            my $p = _perm($g, defined $o{seed} ? $o{seed} + 7919 * $gi++ : undef);
            my $n = @$p;
            my $nt = int($r{train} * $n + 1e-9); my $nv = int($r{val} * $n + 1e-9);
            push @{ $idx{train} }, @$p[0 .. $nt - 1];
            push @{ $idx{val} },   @$p[$nt .. $nt + $nv - 1];
            push @{ $idx{test} },  @$p[$nt + $nv .. $n - 1];
        }
    }
    my %out;
    for my $k (qw(train val test)) {
        next unless @{ $idx{$k} };
        my $ii = pdl(indx, _perm($idx{$k}, defined $o{seed} ? $o{seed} + 104729 : undef));   # mezcla las clases
        $out{$k} = { x => $x->dice_axis(0, $ii)->sever, y => $y->dice_axis(0, $ii)->sever, index => $ii };
    }
    return %out;
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Data::ImageFolder - load a folder of images (one subfolder per class) into PDL, and split it

=head1 SYNOPSIS

  use AI::Telar::Data::ImageFolder qw(load_image_folder split_dataset);

  # MiDataset/shipsnet/class_0/*.png, MiDataset/shipsnet/class_1/*.png
  my ($x, $y, $classes, $paths) = load_image_folder('MiDataset/shipsnet', image_size => [80, 80]);
  # x: PDL float (N, 3, 80, 80) in [0,1]; y: PDL float (N); $classes = ['class_0', 'class_1']

  my %d = split_dataset($x, $y, train => 0.7, val => 0.15, test => 0.15, seed => 42, stratify => 1);
  $model->fit($d{train}{x}, $d{train}{y}, validation_data => [ $d{val}{x}, $d{val}{y} ], ...);
  my @test_paths = map { $paths->[$_] } $d{test}{index}->list;

=head1 DESCRIPTION

Like C<keras.utils.image_dataset_from_directory>, but returning PDL ndarrays ready for
L<AI::Telar::Peras> C<fit>. Images are read once with L<Imager> (PNG, JPEG, BMP, GIF, TIFF; Imager must
have been built with the corresponding libraries).

=head1 FUNCTIONS

=head2 load_image_folder($dir, %options)

Returns C<($x, $y, \@class_names, \@paths)>. The class of an image is the first-level subfolder under
C<$dir> (deeper subfolders count for that class); classes and files are sorted, so the same folder always
gives the same arrays. Options:

  image_size      => [H, W]       # resize (bilinear); without it all images must have the same size
  color_mode      => 'rgb'        # or 'grayscale' (C = 1); alpha channels are dropped
  class_names     => [...]        # choose and order the classes
  extensions      => [...]        # default png jpg jpeg bmp gif tif tiff
  scale           => 1            # 0 keeps pixels as 0..255
  limit_per_class => $n

Unreadable files die with their path.

=head2 split_dataset($x, $y, train => 0.7, val => 0.15, test => 0.15, seed => 42, stratify => 1)

Returns C<< (train => { x, y, index }, val => {...}, test => {...}) >>; empty parts are omitted. C<index> holds
the positions in the original arrays. With C<stratify> each class is split separately, so every part keeps
the class proportions. With C<< groups => \@g >> (one value per sample, e.g. the scene an image was cut from),
whole groups are assigned to a single part, so near-duplicates never end up on both sides; part sizes
approximate the ratios and stratification is not applied (check the class counts). With a C<seed>, the split is deterministic and does not depend on (or change) Perl's
global random generator.

With C<< shuffle => 0 >> the parts are consecutive blocks in the original order: the first C<train> fraction,
then C<val>, then C<test>. Use it for time series, where shuffling before splitting would let the model train on
data that comes after the data it is validated or tested on. It neither shuffles nor stratifies, cannot be
combined with C<groups>, and C<$y> may be C<undef> (the parts then carry only C<x> and C<index>):

  my %d = split_dataset($X, undef, train => 0.7, val => 0.15, test => 0.15, shuffle => 0);   # $X: (T, F)

=head2 read_image($path, image_size => [H, W], color_mode => 'rgb', interpolation => 'bilinear')

Returns C<($bytes, $H, $W)>: 8-bit samples, row by row (RGB interleaved). C<< interpolation => 'nearest' >>
resizes by copying the nearest pixel, as needed for class masks.

=head1 SEE ALSO

L<AI::Telar::Peras>, L<AI::Telar::Data::ES> (Spanish).

=cut
