#!/usr/bin/env perl
# t/45-seed.t — set_random_seed: misma semilla => mismos pesos iniciales y mismo entrenamiento
# (barajado, Dropout, BatchNorm), aunque las capas tengan otros nombres; otra semilla => otro resultado
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Peras qw(:all);

sub data { set_random_seed(7); (random(float, 96, 1, 10, 10) * 2 - 1, (random(96) * 3)->floor->float) }
my ($X, $Y) = data();
my ($X2) = data();
ok(max(abs($X - $X2)) == 0, "PDL random reproducible con set_random_seed");

sub run {
    my ($seed) = @_;
    set_random_seed($seed);
    my $i = Input(shape => [10, 10, 1]);
    my $h = MaxPooling2D()->(ReLU()->(BatchNormalization()->(Conv2D(8, 3, padding => 'same', use_bias => 0)->($i))));
    my $o = Dense(3, activation => 'softmax')->(Dropout(0.3)->(Flatten()->($h)));
    my $m = Model(inputs => $i, outputs => $o);
    my $w0 = $m->predict($X, batch_size => 32);                      # antes de entrenar: pesos iniciales
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $H = $m->fit($X, $Y, batch_size => 32, epochs => 3, shuffle => 1, verbose => 0)->history;
    return ($w0, $m->predict($X, batch_size => 32), $H->{loss});
}
my ($i1, $p1, $l1) = run(42);
my ($i2, $p2, $l2) = run(42);
my ($i3, $p3, $l3) = run(43);
ok(max(abs($i1 - $i2)) == 0, "misma semilla: mismos pesos iniciales (aunque las capas se llamen distinto)");
is_deeply($l1, $l2, "misma semilla: misma curva de pérdida (barajado, Dropout y BatchNorm incluidos)");
ok(max(abs($p1 - $p2)) == 0, "misma semilla: mismo modelo entrenado");
ok(max(abs($i1 - $i3)) > 1e-3, "otra semilla: otros pesos iniciales");
ok(max(abs($p1 - $p3)) > 1e-3, "otra semilla: otro modelo entrenado");
ok(!eval { set_random_seed('x'); 1 }, "set_random_seed: semilla no entera, error claro");

done_testing();
