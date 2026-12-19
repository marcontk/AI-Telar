package AI::Telar::Data::MNIST;
# MNIST (formato IDX de LeCun) directo a PDL, como keras.datasets.mnist.load_data().
#
#   use AI::Telar::Data::MNIST qw(load_data);
#   my ($x_train, $y_train, $x_test, $y_test) = load_data('data/mnist');
#   # x: PDL float (N, 1, 28, 28) en [0,1]  (channels_first, como fit de Peras)
#   # y: PDL float (N) con la clase 0..9
#
# Lee los archivos sin comprimir o, si no están, los .gz. Opciones: scale => 0 deja los píxeles en 0..255;
# limit => n carga solo las primeras n muestras (pruebas rápidas).
# (Reemplaza a examples/MNIST.pm, que armaba arreglos Perl anidados: lento y con mucha memoria.)
use strict;
use warnings;
use Exporter 'import';
use PDL;
our @EXPORT_OK = qw(load_data load_mnist);

sub _slurp {
    my ($path) = @_;
    my $buf;
    if (-e $path) {
        open my $fh, '<:raw', $path or die "MNIST: no puedo abrir $path: $!\n";
        local $/; $buf = <$fh>; close $fh;
    } elsif (-e "$path.gz") {
        require IO::Uncompress::Gunzip;
        IO::Uncompress::Gunzip::gunzip("$path.gz" => \$buf)
            or die "MNIST: no puedo descomprimir $path.gz: $IO::Uncompress::Gunzip::GunzipError\n";
    } else {
        die "MNIST: no encuentro $path ni $path.gz\n";
    }
    return \$buf;
}

# ($x, $y) de un split: train => 1 (60000) o 0 (10000)
sub load_mnist {
    my ($dir, %o) = @_;
    $dir //= 'data/mnist';
    my $pre = ($o{train} // 1) ? 'train' : 't10k';
    my $img = _slurp("$dir/$pre-images-idx3-ubyte");
    my $lab = _slurp("$dir/$pre-labels-idx1-ubyte");

    my ($mi, $N, $H, $W) = unpack('N4', substr($$img, 0, 16));
    die "MNIST: número mágico de imágenes $mi (se espera 2051)\n" unless $mi == 2051;
    my ($ml, $NL) = unpack('N2', substr($$lab, 0, 8));
    die "MNIST: número mágico de etiquetas $ml (se espera 2049)\n" unless $ml == 2049;
    die "MNIST: $N imágenes y $NL etiquetas\n" unless $N == $NL;
    die "MNIST: archivo de imágenes truncado\n" unless length($$img) >= 16 + $N*$H*$W;
    my $n = $o{limit} && $o{limit} < $N ? $o{limit} : $N;

    my $x = zeroes(byte, $W, $H, $n);                      # dims PDL (W, H, N): mismo orden que los bytes
    ${ $x->get_dataref } = substr($$img, 16, $n*$H*$W); $x->upd_data;
    my $y = zeroes(byte, $n);
    ${ $y->get_dataref } = substr($$lab, 8, $n); $y->upd_data;

    $x = $x->float; $x = $x / 255 if $o{scale} // 1;   # sin /= (PDL 2.085, ver OxfordPets.pm)
    return ($x->reorder(2, 1, 0)->dummy(1, 1)->sever, $y->float);   # (N, 1, H, W), (N)
}

# ($x_train, $y_train, $x_test, $y_test)
sub load_data {
    my ($dir, %o) = @_;
    return (load_mnist($dir, %o, train => 1), load_mnist($dir, %o, train => 0, limit => $o{limit_test} // $o{limit}));
}

1;
