#!/usr/bin/env perl
# t/95-window-iter.t — AI::Telar::Data::WindowIter (2026-12-13): ventanas como timeseries_dataset_from_array de
# Keras (filas i + r·k, objetivo targets[i], cuántas caben), lotes armados al vuelo, y fit con el iterador igual a
# fit con las ventanas apiladas.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Data::WindowIter;

CORE::srand(95); PDL::srandom(95); set_random_seed(95);

# 1. contenido de las ventanas y número de ventanas
{
    my $X = sequence(float, 50)->dummy(1, 3) + 1000 * sequence(float, 3)->dummy(0, 50);   # fila t, columna f: t + 1000 f
    my $y = sequence(float, 50) * 10;
    my $it = AI::Telar::Data::WindowIter->new(data => $X, targets => $y, sequence_length => 5, sampling_rate => 3, batch_size => 4);
    is($it->num_samples, 50 - 4 * 3, 'ventanas: T - (L - 1)·r');
    is($it->num_batches, 10, 'lotes: el último incompleto se conserva (como Keras)');
    my ($w, $t) = $it->windows(0, 7, 37);
    is_deeply([ $w->dims ], [ 3, 5, 3 ], 'windows: (B, L, F)');
    is_deeply([ $w->slice('(1),:,(2)')->list ], [ map { 2000 + 7 + 3 * $_ } 0 .. 4 ], 'ventana 7: filas 7, 10, ..., 19 (columna 2)');
    is_deeply([ $t->flat->list ], [ 0, 70, 370 ], 'objetivo de la ventana i: targets[i]');
    my $short = AI::Telar::Data::WindowIter->new(data => $X, targets => $y->slice('0:19'), sequence_length => 5, sampling_rate => 3);
    is($short->num_samples, 20, 'con targets más cortos: tantas ventanas como objetivos');
    my $n = 0; $n++ while $it->next_batch;
    is($n, 10, 'next_batch recorre todos los lotes');
    is_deeply($it->get_data->[0]->shape, [ 2, 1, 5, 3 ], 'último lote [B,1,L,F] con B = 2');
}

# 2. fit con el iterador = fit con las ventanas apiladas
{
    my ($T, $L, $r) = (120, 8, 2);
    my $X = random(float, $T, 3) - 0.5;
    my $y = random(float, $T);
    my $it = AI::Telar::Data::WindowIter->new(data => $X, targets => $y, sequence_length => $L, sampling_rate => $r, batch_size => 16);
    my ($Xw, $yw) = $it->windows(0 .. $it->num_samples - 1);
    my @loss;
    for my $mode (0, 1) {
        set_random_seed(7);
        my $in = Input(shape => [ $L, 3 ]);
        my $m = Model(inputs => $in, outputs => Dense(1, name => 'o')->(LSTM(4, name => 'l')->($in)));
        $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
        my $h = $mode ? $m->fit($it, epochs => 2, verbose => 0)
                      : $m->fit($Xw, $yw, batch_size => 16, epochs => 2, shuffle => 0, verbose => 0);
        push @loss, $h->history->{loss}[-1];
    }
    ok(abs($loss[0] - $loss[1]) < 1e-5 * abs($loss[0]) + 1e-7, sprintf('fit con el iterador = fit con las ventanas (%.6f vs %.6f)', @loss));
}

done_testing;
