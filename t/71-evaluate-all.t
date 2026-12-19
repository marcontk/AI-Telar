#!/usr/bin/env perl
# t/71-evaluate-all.t — Peras evaluate cuenta todas las muestras aunque N no sea múltiplo de batch_size:
# compara con la pérdida y la exactitud calculadas en PDL a partir de predict, y entre tamaños de batch.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);

set_random_seed(71);
my $N = 53;                                                     # primo: ningún batch_size lo divide

# --- clasificación (sparse_categorical_crossentropy) ---
{
    my $x = random(float, $N, 1, 6, 6);
    my $y = (random($N) * 3)->floor->float;
    my $inp = Input(shape => [6, 6, 1]);
    my $out = Dense(3, activation => 'softmax')->(Flatten()->(Conv2D(4, 3, activation => 'relu')->($inp)));
    my $m = Model(inputs => $inp, outputs => $out);
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    $m->fit($x, $y, batch_size => 8, epochs => 2, verbose => 0);

    my $p = $m->predict($x, batch_size => 16);                   # (N, 3)
    is(($p->dims)[0], $N, 'predict devuelve las N muestras');
    my $pred = $p->xchg(0, 1)->maximum_ind;
    my $acc  = avg(($pred == $y->long)->float);
    my $ce   = avg(-log($p->xchg(0, 1)->index($y->long)));      # -log p(clase real), media sobre N
    for my $bs (16, 10, 53) {
        my $r = $m->evaluate($x, $y, batch_size => $bs);
        ok(abs($r->{accuracy} - $acc) < 1e-6, "accuracy con batch_size $bs = predict sobre las $N muestras")
            or diag("evaluate $r->{accuracy}, predict $acc");
        ok(abs($r->{loss} - $ce) < 1e-4 * (1 + $ce), "loss con batch_size $bs = entropía cruzada sobre las $N")
            or diag("evaluate $r->{loss}, PDL $ce");
    }
}

# --- regresión (mse, con métricas mae y mse) ---
{
    my $x = random(float, $N, 1, 4, 4);
    my $y = random(float, $N, 2, 4, 4);
    my $inp = Input(shape => [4, 4, 1]);
    my $m = Model(inputs => $inp, outputs => Conv2D(2, 3, padding => 'same')->($inp));
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse', metrics => ['mae', 'mse']);
    $m->fit($x, $y, batch_size => 8, epochs => 1, verbose => 0);
    my $d   = $m->predict($x, batch_size => 16) - $y;
    my ($mse, $mae) = (avg($d * $d), avg(abs($d)));
    for my $bs (16, 53) {
        my $r = $m->evaluate($x, $y, batch_size => $bs);
        ok(abs($r->{loss} - $mse) < 1e-5 * (1 + $mse), "mse (loss) con batch_size $bs") or diag("evaluate $r->{loss}, PDL $mse");
        ok(abs($r->{mse}  - $mse) < 1e-5 * (1 + $mse), "métrica mse con batch_size $bs") or diag("evaluate $r->{mse}, PDL $mse");
        ok(abs($r->{mae}  - $mae) < 1e-5 * (1 + $mae), "métrica mae con batch_size $bs") or diag("evaluate $r->{mae}, PDL $mae");
    }
}

# --- validación dentro de fit: mismas cifras que evaluate sobre las N muestras ---
{
    my $x  = random(float, 64, 1, 6, 6);  my $y  = (random(64) * 3)->floor->float;
    my $xv = random(float, $N, 1, 6, 6);  my $yv = (random($N) * 3)->floor->float;
    my $inp = Input(shape => [6, 6, 1]);
    my $m = Model(inputs => $inp, outputs => Dense(3, activation => 'softmax')->(Flatten()->($inp)));
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $h = $m->fit($x, $y, batch_size => 16, epochs => 1, verbose => 0, validation_data => [ $xv, $yv ])->history;
    my $r = $m->evaluate($xv, $yv, batch_size => 16);
    ok(abs($h->{val_accuracy}[0] - $r->{accuracy}) < 1e-6, 'fit: val_accuracy cuenta las 53 muestras')
        or diag("fit $h->{val_accuracy}[0], evaluate $r->{accuracy}");
    ok(abs($h->{val_loss}[0] - $r->{loss}) < 1e-5, 'fit: val_loss cuenta las 53 muestras')
        or diag("fit $h->{val_loss}[0], evaluate $r->{loss}");
}
{
    my $x  = random(float, 64, 1, 4, 4);  my $y  = random(float, 64, 2, 4, 4);
    my $xv = random(float, $N, 1, 4, 4);  my $yv = random(float, $N, 2, 4, 4);
    my $inp = Input(shape => [4, 4, 1]);
    my $m = Model(inputs => $inp, outputs => Conv2D(2, 3, padding => 'same')->($inp));
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse', metrics => ['mae']);
    my $h = $m->fit($x, $y, batch_size => 16, epochs => 1, verbose => 0, validation_data => [ $xv, $yv ])->history;
    my $r = $m->evaluate($xv, $yv, batch_size => 16);
    ok(abs($h->{val_loss}[0] - $r->{loss}) < 1e-5, 'fit: val_loss (mse) cuenta las 53 muestras') or diag("fit $h->{val_loss}[0], evaluate $r->{loss}");
    ok(abs($h->{val_mae}[0]  - $r->{mae})  < 1e-5, 'fit: val_mae cuenta las 53 muestras')        or diag("fit $h->{val_mae}[0], evaluate $r->{mae}");
}

done_testing;
