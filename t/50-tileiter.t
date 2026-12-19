#!/usr/bin/env perl
# t/50-tileiter.t — TileIter: teselas de imágenes grandes y Peras fit($iter)
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Data qw(tensor_to_pdl);
use AI::Telar::Data::TileIter;

PDL::srandom(50);
my ($P, $S, $B) = (16, 8, 4);
# dos imágenes (C,H,W) = (2,40,50); etiqueta 2 canales, máscara (H,W)
my @src = map { {
    data  => random(float, 2, 40, 50) * 2 - 1,
    label => random(float, 2, 40, 50) * 2 - 1,
    mask  => (random(float, 40, 50) > 0.2)->float,
} } 1 .. 2;
my $ny = int((40 - $P) / $S) + 1; my $nx = int((50 - $P) / $S) + 1;     # 4 x 5

# orden fijo (fila por fila, fuente por fuente) = la pila PDL equivalente
my @pos; for my $i (0, 1) { for my $y (map { $_ * $S } 0 .. $ny-1) { for my $x (map { $_ * $S } 0 .. $nx-1) { push @pos, [$i, $y, $x] } } }
my $stack = sub { my ($k) = @_; my $P1 = $P - 1;
    my $s = cat(map { my ($i, $y, $x) = @$_; my $p = $src[$i]{$k}; $p = $p->dummy(0, 1) if $p->ndims == 2;
                      $p->slice(":,$y:" . ($y+$P1) . ",$x:" . ($x+$P1)) } @pos);
    $s->reorder(3, 0, 1, 2)->float->sever };                            # (N, C, P, P)
my ($X, $Y, $M) = map { $stack->($_) } qw(data label mask);

# --- conteo y contenido ---
{
    my $it = AI::Telar::Data::TileIter->new(sources => \@src, patch_size => $P, stride => $S, batch_size => $B);
    is($it->total_tiles, 2 * $ny * $nx, "total de teselas: 2 x $ny x $nx");
    is($it->num_batches, int(2 * $ny * $nx / $B), "num_batches");
    $it->reset;
    my $n = 0; my $ok = 1;
    while ($it->next_batch) {
        my ($xt, $mt) = @{ $it->get_data }; my ($yt) = @{ $it->get_label };
        my $sl = sprintf "%d:%d,:,:,:", $n * $B, $n * $B + $B - 1;
        $ok &&= abs(tensor_to_pdl($xt) - $X->slice($sl))->max < 1e-6
             && abs(tensor_to_pdl($yt) - $Y->slice($sl))->max < 1e-6
             && abs(tensor_to_pdl($mt) - $M->slice($sl))->max < 1e-6;
        $n++;
    }
    is($n, $it->num_batches, "recorre todos los batches");
    ok($ok, "data, label y mask iguales a cortar las imágenes");
    ok(!eval { AI::Telar::Data::TileIter->new(sources => [ { data => zeroes(2, 10, 10) } ], patch_size => 16); 1 },
       "imagen menor que el parche: error claro");
    ok(!eval { AI::Telar::Data::TileIter->new(sources => [ { data => zeroes(2, 40, 50), mask => zeroes(30, 50) } ], patch_size => 16); 1 },
       "máscara de otro tamaño: error claro");
}

# --- subconjunto por época, reproducible con seed ---
{
    my %o = (sources => \@src, patch_size => $P, stride => $S, batch_size => $B, max_tiles_per_epoch => 12, seed => 7);
    my $sig = sub { my ($it) = @_; $it->reset; join ';', map { join ',', @$_ } @{ $it->{_tiles} } };
    my $a = AI::Telar::Data::TileIter->new(%o);
    my $b = AI::Telar::Data::TileIter->new(%o);
    is($a->num_samples, 12, "max_tiles_per_epoch: 12 teselas por época");
    my @ea = map { $sig->($a) } 1 .. 3;
    my @eb = map { $sig->($b) } 1 .. 3;
    is_deeply(\@ea, \@eb, "misma semilla: mismos subconjuntos");
    isnt($ea[0], $ea[1], "otra época: otro subconjunto");
    my $c = AI::Telar::Data::TileIter->new(%o, seed => 8);
    isnt($sig->($c), $ea[0], "otra semilla: otro subconjunto");
}

# --- Peras: fit($iter) == fit($X, $Y, sample_weight => $M) con el mismo orden ---
{
    my $run = sub {
        my ($use_iter) = @_;
        set_random_seed(50);
        my $inp = Input(shape => [$P, $P, 2], name => 'data');
        my $out = UnitNormalization()->(Conv2D(2, 3, padding => 'same')->(ReLU()->(Conv2D(4, 3, padding => 'same')->($inp))));
        my $m = Model(inputs => $inp, outputs => $out);
        $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => MaskedMSE(grad_beta => 0.1), metrics => ['mse']);
        my $h = $use_iter
            ? $m->fit(AI::Telar::Data::TileIter->new(sources => \@src, patch_size => $P, stride => $S, batch_size => $B),
                      epochs => 3, verbose => 0)
            : $m->fit($X, $Y, sample_weight => $M, batch_size => $B, epochs => 3, shuffle => 0, verbose => 0);
        return $h->history;
    };
    my $hi = $run->(1);
    my $hp = $run->(0);
    is(scalar @{ $hi->{loss} }, 3, "fit(\$iter): 3 épocas");
    my $d = 0; $d = abs($hi->{loss}[$_] - $hp->{loss}[$_]) > $d ? abs($hi->{loss}[$_] - $hp->{loss}[$_]) : $d for 0 .. 2;
    cmp_ok($d, '<', 1e-6, "fit(\$iter) da el mismo historial que fit con la pila PDL");
    cmp_ok($hi->{loss}[2], '<', $hi->{loss}[0], "la pérdida baja");
    ok(!eval { my $inp = Input(shape => [$P, $P, 2]); my $m = Model(inputs => $inp, outputs => Conv2D(2, 1)->($inp));
               $m->compile(optimizer => Adam(), loss => MaskedMSE());
               $m->fit(AI::Telar::Data::TileIter->new(sources => \@src, patch_size => $P, stride => $S, batch_size => $B),
                       batch_size => 8, epochs => 1, verbose => 0); 1 },
       "batch_size distinto del iterador: error claro");
}

done_testing;
