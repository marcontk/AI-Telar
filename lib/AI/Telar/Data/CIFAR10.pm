package AI::Telar::Data::CIFAR10;
# CIFAR-10 (versión binaria) directo a PDL, como keras.datasets.cifar10.load_data().
#
#   use AI::Telar::Data::CIFAR10 qw(load_data class_names);
#   my ($x_train, $y_train, $x_test, $y_test) = load_data('data/cifar-10-batches-bin');
#   # x: PDL float (N, 3, 32, 32) en [0,1] (channels_first, como fit de Peras); y: PDL float (N) clase 0..9
#
# Archivos: data_batch_1.bin .. data_batch_5.bin (50000) y test_batch.bin (10000); cada registro es
# 1 byte de etiqueta + 3072 bytes (planos R, G, B de 32x32, fila a fila).
# Opciones: scale => 0 deja los píxeles en 0..255; limit => n carga solo las primeras n muestras.
use strict;
use warnings;
use Exporter 'import';
use PDL;
our @EXPORT_OK = qw(load_data load_batches class_names);

my @CLASSES = qw(airplane automobile bird cat deer dog frog horse ship truck);
sub class_names { @CLASSES }

sub _read {
    my ($path) = @_;
    open my $fh, '<:raw', $path or die "CIFAR10: no puedo abrir $path: $!\n";
    local $/; my $buf = <$fh>; close $fh;
    die "CIFAR10: $path no tiene registros de 3073 bytes\n" if !length($buf) || length($buf) % 3073;
    return \$buf;
}

# ($x, $y) de una lista de archivos .bin
sub load_batches {
    my ($files, %o) = @_;
    my (@x, @y, $n);
    for my $f (@$files) {
        my $buf = _read($f);
        my $k = length($$buf) / 3073;
        my $r = zeroes(byte, 3073, $k);                         # dims PDL (3073, N): mismo orden que el archivo
        ${ $r->get_dataref } = $$buf; $r->upd_data;
        push @y, $r->slice('(0),:')->sever;
        push @x, $r->slice('1:3072,:')->reshape(32, 32, 3, $k)->sever;   # (W, H, C, N)
        $n += $k;
        last if $o{limit} && $n >= $o{limit};
    }
    my $x = @x > 1 ? $x[0]->glue(3, @x[1..$#x]) : $x[0];
    my $y = @y > 1 ? $y[0]->glue(0, @y[1..$#y]) : $y[0];
    if ($o{limit} && $o{limit} < ($y->dims)[0]) {
        my $l = $o{limit} - 1;
        ($x, $y) = ($x->slice(":,:,:,0:$l"), $y->slice("0:$l"));
    }
    $x = $x->float; $x = $x / 255 if $o{scale} // 1;   # sin /= (PDL 2.085, ver OxfordPets.pm)
    return ($x->reorder(3, 2, 1, 0)->sever, $y->float->sever);   # (N, C, H, W), (N)
}

# ($x_train, $y_train, $x_test, $y_test)
sub load_data {
    my ($dir, %o) = @_;
    $dir //= 'data/cifar-10-batches-bin';
    my @tr = map { "$dir/data_batch_$_.bin" } 1..5;
    return (load_batches(\@tr, %o), load_batches([ "$dir/test_batch.bin" ], %o, limit => $o{limit_test} // $o{limit}));
}

1;
