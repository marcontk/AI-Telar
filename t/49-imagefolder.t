#!/usr/bin/env perl
# t/49-imagefolder.t — load_image_folder (valores de píxel exactos, clases, gris/alfa, redimensionado,
# orden determinista) y split_dataset (tamaños, estratificación, semilla, partes disjuntas)
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use File::Path qw(make_path);
use PDL;
BEGIN {
    plan skip_all => 'requiere Imager con soporte PNG'
        unless eval { require Imager; 1 } && $Imager::formats{png};
}
use AI::Telar::Data::ImageFolder qw(load_image_folder split_dataset);

my $dir = tempdir(CLEANUP => 1);
# imagen W=4 x H=3 RGB con píxel (x, y) = (10x+y, 50+x, 100+y) + desplazamiento por imagen
sub mkimg {
    my ($path, $off, %o) = @_;
    my $ch = $o{channels} // 3;
    my $img = Imager->new(xsize => $o{w} // 4, ysize => $o{h} // 3, channels => $ch);
    for my $y (0 .. ($o{h} // 3) - 1) { for my $x (0 .. ($o{w} // 4) - 1) {
        my @c = (10*$x + $y + $off, 50 + $x + $off, 100 + $y + $off);
        $img->setpixel(x => $x, y => $y, color => Imager::Color->new($ch <= 2 ? ($c[0]) x 3 : @c, ($ch == 4 || $ch == 2) ? 128 : 255));
    } }
    $img->write(file => $path) or die $img->errstr;
}
make_path("$dir/barco/sub", "$dir/agua");
mkimg("$dir/barco/b1.png", 0);
mkimg("$dir/barco/sub/b2.png", 5);                       # subcarpeta más profunda: cuenta como 'barco'
mkimg("$dir/barco/b3.png", 7, channels => 4);            # con alfa
mkimg("$dir/agua/a1.png", 1);
mkimg("$dir/agua/a2.png", 2, channels => 1);             # gris
open my $fh, '>', "$dir/agua/notas.txt"; close $fh;      # no es imagen: se ignora

my ($x, $y, $cls, $paths) = load_image_folder($dir);
is_deeply($cls, [qw(agua barco)], "clases: subcarpetas en orden alfabético");
is_deeply([ $x->dims ], [5, 3, 3, 4], "x: (N, C, H, W)");
is_deeply([ $y->list ], [0, 0, 1, 1, 1], "etiquetas por clase");
is_deeply([ map { s{^\Q$dir\E/}{}r } @$paths ], [qw(agua/a1.png agua/a2.png barco/b1.png barco/b3.png barco/sub/b2.png)],
          "rutas en orden determinista; subcarpeta profunda en su clase");
# píxel (x=2, y=1) de barco/b1.png (índice 2): R=10*2+1=21, G=52, B=101
is_deeply([ map { sprintf '%.0f', $_ * 255 } $x->slice('(2),:,(1),(2)')->list ], [21, 52, 101], "valores de píxel exactos (R, G, B)");
is_deeply([ map { sprintf '%.0f', $_ * 255 } $x->slice('(3),:,(1),(2)')->list ], [28, 59, 108], "imagen con alfa: RGB sin el alfa");
my @g = map { sprintf '%.0f', $_ * 255 } $x->slice('(1),:,(1),(2)')->list;
ok($g[0] == $g[1] && $g[1] == $g[2] && $g[0] == 23, "imagen gris: replicada en RGB");

my ($xg) = load_image_folder($dir, color_mode => 'grayscale');
is(($xg->dims)[1], 1, "color_mode grayscale: 1 canal");
my ($xr) = load_image_folder($dir, image_size => [6, 8]);
is_deeply([ $xr->dims ], [5, 3, 6, 8], "image_size: redimensiona");
my ($x2, undef, undef, $p2) = load_image_folder($dir);
ok(max(abs($x2 - $x)) == 0 && "@$p2" eq "@$paths", "misma carpeta, mismo resultado");
my (undef, $yc, $cc) = load_image_folder($dir, class_names => [qw(barco)]);
is_deeply([ $cc, [ $yc->list ] ], [ [qw(barco)], [0, 0, 0] ], "class_names elige las clases");

mkimg("$dir/agua/grande.png", 3, w => 8, h => 6);
ok(!eval { load_image_folder($dir); 1 } && $@ =~ /image_size/, "tamaños distintos sin image_size: error claro");
unlink "$dir/agua/grande.png";
ok(!eval { load_image_folder("$dir/no_existe"); 1 }, "carpeta inexistente: error claro");

# --- split_dataset ---
my $N = 400;
my $X = sequence(float, $N, 1, 2, 2);
my $Y = pdl(float, [ (0) x 300, (1) x 100 ]);
my %d = split_dataset($X, $Y, train => 0.7, val => 0.15, test => 0.15, seed => 42);
is_deeply([ map { ($d{$_}{y}->dims)[0] } qw(train val test) ], [280, 60, 60], "tamaños 70/15/15");
is_deeply([ map { $d{$_}{y}->sum->sclr } qw(train val test) ], [70, 15, 15], "estratificado: 25% de clase 1 en cada parte");
my @all = sort { $a <=> $b } map { $d{$_}{index}->list } qw(train val test);
is_deeply(\@all, [ 0 .. $N - 1 ], "partes disjuntas que cubren todo");
ok(max(abs($d{test}{x}->slice(':,(0),(0),(0)') - $X->slice(':,(0),(0),(0)')->dice_axis(0, $d{test}{index}))) == 0, "x e y siguen a index");
CORE::srand(1); my $r1 = rand();
CORE::srand(1);
my %d2 = split_dataset($X, $Y, seed => 42);
is(rand(), $r1, "split_dataset con semilla no toca el generador global");
is_deeply([ $d2{test}{index}->list ], [ $d{test}{index}->list ], "misma semilla, misma división");
my %d3 = split_dataset($X, $Y, seed => 43);
ok("@{[ $d3{test}{index}->list ]}" ne "@{[ $d{test}{index}->list ]}", "otra semilla, otra división");
ok(!eval { split_dataset($X, $Y, train => 0.8, val => 0.3); 1 }, "proporciones que no suman 1: error claro");

# --- split por grupos (p. ej. escenas): ningún grupo en dos partes ---
{
    my @grp = map { 'escena_' . int($_ / 7) } 0 .. $N - 1;          # 58 grupos de 7 (el último de 1)
    my %g = split_dataset($X, $Y, train => 0.7, val => 0.15, test => 0.15, seed => 42, groups => \@grp);
    my %donde;
    for my $part (qw(train val test)) { $donde{ $grp[$_] }{$part} = 1 for $g{$part}{index}->list }
    is(scalar(grep { keys %{ $donde{$_} } > 1 } keys %donde), 0, "groups: ningún grupo en dos partes");
    my @n = map { ($g{$_}{y}->dims)[0] } qw(train val test);
    is($n[0] + $n[1] + $n[2], $N, "groups: se usan todas las muestras");
    ok(abs($n[0] - 280) <= 7 && abs($n[1] - 60) <= 7 && abs($n[2] - 60) <= 7, "groups: tamaños cerca de 70/15/15 (@n)");
    my %g2 = split_dataset($X, $Y, seed => 42, groups => \@grp);
    is_deeply([ $g2{test}{index}->list ], [ $g{test}{index}->list ], "groups: misma semilla, misma división");
    ok(!eval { split_dataset($X, $Y, groups => [1, 2]); 1 }, "groups de largo distinto: error claro");
}

# --- shuffle => 0: tramos consecutivos en orden (series de tiempo) ---
{
    my $S = sequence(float, 1000, 3);                               # serie (T, F): la fila t vale t en la columna 0
    my %c = split_dataset($S, undef, train => 0.7, val => 0.15, test => 0.15, shuffle => 0);
    is_deeply([ map { ($c{$_}{x}->dims)[0] } qw(train val test) ], [700, 150, 150], "shuffle 0: tamaños 70/15/15");
    is_deeply([ map { [ $c{$_}{index}->at(0), $c{$_}{index}->at(-1) ] } qw(train val test) ],
              [ [0, 699], [700, 849], [850, 999] ], "shuffle 0: tramos consecutivos en orden");
    ok(max(abs($c{val}{x}->slice(':,(0)') - (sequence(150) + 700))) == 0, "shuffle 0: x conserva el orden original");
    ok(!exists $c{train}{y}, "shuffle 0 sin y: las partes no llevan y");
    my %cy = split_dataset($X, $Y, shuffle => 0);
    is_deeply([ $cy{train}{y}->sum->sclr, $cy{test}{y}->sum->sclr ], [0, 60], "shuffle 0 con y: no estratifica (y sigue a x)");
    my $Tn = 420551;                                                # tamaños de Jena Climate
    my %j = split_dataset(zeroes(byte, $Tn), undef, train => 0.7, val => 0.15, test => 0.15, shuffle => 0);
    is_deeply([ map { ($j{$_}{x}->dims)[0] } qw(train val test) ], [294385, 63082, 63084], "shuffle 0: misma cuenta que int(0.70 * T)");
    ok(!eval { split_dataset($X, undef); 1 } && $@ =~ /shuffle => 0/, "sin y y con mezcla: error claro");
    ok(!eval { split_dataset($X, $Y, shuffle => 0, groups => [ (1) x $N ]); 1 }, "shuffle 0 con groups: error claro");
}

done_testing();
