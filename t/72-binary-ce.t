#!/usr/bin/env perl
# t/72-binary-ce.t — entropía cruzada binaria (binary_crossentropy / BinaryCrossentropy):
# 1) el núcleo sobre logits (pérdida y gradiente) contra PDL, con máscara y con logits grandes;
# 2) Peras: evaluate contra la BCE calculada en PDL desde predict; validación de fit; un modelo que aprende.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Peras qw(:all);

set_random_seed(72);
my $ctx = AI::Telar->context;
my $TC  = AI::Telar::Backend::tensor_class();

# --- 1. núcleo: _bce_logits ---
{
    my ($N, $H, $W, $C) = (3, 2, 4, 2);
    my $z = (random(float, $C, $W, $H, $N) * 40 - 20)->float;          # logits en [-20, 20]: prueba la estabilidad
    my $t = random(float, $C, $W, $H, $N)->float;
    my $m = (random(float, 1, $W, $H, $N) > 0.3)->float;               # máscara por píxel
    my ($L, $dZ) = AI::Telar::Module::_bce_logits(
        $TC->from_pdl_packed($z, $ctx, [$N, $H, $W, $C]), $TC->from_pdl_packed($t, $ctx, [$N, $H, $W, $C]),
        $TC->from_pdl_packed($m, $ctx, [$N, $H, $W, 1]), $ctx);
    my ($zd, $td, $md) = map { $_->double } $z, $t, $m;
    my $den  = $C * $md->sum;
    my $per  = $zd * ($zd > 0) - $zd * $td + log(1 + exp(-abs($zd)));
    my $Lref = sum($per * $md) / $den;
    my $gref = (1 / (1 + exp(-$zd)) - $td) * $md / $den;
    ok(abs($L - $Lref) < 1e-5 * (1 + abs($Lref)), sprintf('pérdida = PDL (%.6f)', $Lref)) or diag("Telar $L, PDL $Lref");
    my $g = zeroes(float, $C, $W, $H, $N); ${ $g->get_dataref } = $dZ->to_packed; $g->upd_data;
    ok(max(abs($g - $gref)) < 1e-6, 'gradiente = m·(σ(z) − t)/(C·Σm)') or diag('error ' . max(abs($g - $gref)));
}

# --- 2. Peras ---
my $N = 53;
my $x = random(float, $N, 1, 6, 6);
my $y = ($x > 0.5)->float;                                              # objetivo binario por píxel, aprendible
my $inp = Input(shape => [6, 6, 1]);
my $h   = Conv2D(8, 3, padding => 'same', activation => 'relu')->($inp);
my $out = Conv2D(1, 3, padding => 'same', activation => 'sigmoid')->($h);
my $m   = Model(inputs => $inp, outputs => $out);
$m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'binary_crossentropy', metrics => ['mae']);
my $r0 = $m->evaluate($x, $y, batch_size => 16);
my $hi = $m->fit($x, $y, batch_size => 16, epochs => 30, verbose => 0, validation_data => [ $x, $y ])->history;
my $r  = $m->evaluate($x, $y, batch_size => 16);
my $p  = $m->predict($x, batch_size => 16)->double->clip(1e-7, 1 - 1e-7);
my $bce = avg(-($y * log($p) + (1 - $y) * log(1 - $p)));
ok(abs($r->{loss} - $bce) < 1e-4 * (1 + $bce), sprintf('evaluate = BCE de PDL sobre las %d muestras', $N)) or diag("evaluate $r->{loss}, PDL $bce");
ok(abs($r->{mae} - avg(abs($p - $y))) < 1e-4, 'métrica mae sobre las probabilidades');
ok(abs($hi->{val_loss}[-1] - $r->{loss}) < 1e-5, 'val_loss de fit = evaluate') or diag("fit $hi->{val_loss}[-1], evaluate $r->{loss}");
ok($r->{loss} < 0.8 * $r0->{loss}, sprintf('aprende: %.4f -> %.4f', $r0->{loss}, $r->{loss}));
my $m2 = Model(inputs => $inp, outputs => $out);
$m2->compile(optimizer => 'adam', loss => BinaryCrossentropy());
is($m2->{loss}{type}, 'binary_crossentropy', 'BinaryCrossentropy() como objeto');

done_testing;
