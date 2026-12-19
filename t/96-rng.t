#!/usr/bin/env perl
# t/96-rng.t — AI::Telar::RNG (2026-12-14): todo lo aleatorio de Telar sale del generador de PDL, así que consumir
# rand() de Perl entre set_random_seed y fit (como hace el kernel de IPerl entre celdas) no cambia los pesos iniciales,
# el barajado, Dropout ni la aumentación: una semilla al inicio basta.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::RNG;

# entrenamiento corto con todo lo aleatorio: pesos, barajado, Dropout y RandomFlip; devuelve los pesos finales
sub corrida {
    my ($ensuciar) = @_;
    set_random_seed(7);
    my $X = random(float, 32, 1, 6, 6); my $Y = (random(float, 32) * 2)->floor;   # datos con la misma semilla
    rand() for 1 .. $ensuciar;                                                  # otro código consume rand() de Perl
    my $in = Input(shape => [ 6, 6, 1 ]);
    my $x = Dropout(0.3)->(Flatten()->(Conv2D(3, 3, name => 'c')->($in)));
    my $m = Model(inputs => $in, outputs => Dense(2, activation => 'softmax', name => 'd')->($x));
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy');
    rand() for 1 .. $ensuciar;
    $m->fit($X, $Y, batch_size => 8, epochs => 2, shuffle => 1, augment => [ RandomFlip('horizontal') ], verbose => 0);
    return pdl(map { @{ $m->module->{params}{$_}->to_array_flat } } sort keys %{ $m->module->{params} });
}

my $w1 = corrida(0);
my $w2 = corrida(0);
my $w3 = corrida(1000);
ok(max(abs($w1 - $w2)) == 0, 'misma semilla: los mismos pesos finales');
ok(max(abs($w1 - $w3)) == 0, 'consumir rand() de Perl entre la semilla y fit no cambia nada');

# las funciones del generador
set_random_seed(3); my @u1 = AI::Telar::RNG::uniform(5); my @s1 = AI::Telar::RNG::shuffle(0 .. 9);
set_random_seed(3); my @u2 = AI::Telar::RNG::uniform(5); my @s2 = AI::Telar::RNG::shuffle(0 .. 9);
is_deeply(\@u2, \@u1, 'uniform: reproducible con la semilla');
is_deeply(\@s2, \@s1, 'shuffle: reproducible con la semilla');
is_deeply([ sort { $a <=> $b } @s1 ], [ 0 .. 9 ], 'shuffle: es una permutación');
ok(!grep({ $_ < 0 || $_ >= 1 } @u1), 'uniform: en [0, 1)');
my @n = AI::Telar::RNG::normal(20000, 2, 0.5);
my $np = pdl(\@n);
ok(abs($np->avg - 2) < 0.02 && abs(sqrt((($np - $np->avg)**2)->avg) - 0.5) < 0.02, 'normal: media y desviación');

done_testing;
