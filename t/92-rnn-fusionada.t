#!/usr/bin/env perl
# t/92-rnn-fusionada.t — LSTM / GRU fusionadas en el backend (2026-12-11): la operación rnn_seq (toda la recurrencia
# en una llamada) debe dar la misma salida y los mismos gradientes que la versión desenrollada en el tiempo
# ($AI::Telar::Module::RNN_FUSED = 0), con último estado y con secuencia, hacia adelante y hacia atrás
# (Bidirectional). Se salta si el backend activo no tiene la operación.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);
use AI::Telar::Module;

CORE::srand(92); PDL::srandom(92); set_random_seed(92);
my ($N, $L, $C) = (5, 7, 3);
my $X = random(float, $N, $L, $C) - 0.5;

# ¿el backend tiene la operación? (prueba mínima con H = 1)
{
    my $in = Input(shape => [ 2, 1 ]);
    my $m = Model(inputs => $in, outputs => GRU(1, name => 'p')->($in));
    $m->_build(1);
    my $U = $m->module->{params}{p_recurrent_kernel};
    my $Xp = AI::Telar::Tensor->from_array([ (0) x 6 ], $U->{context}, [ 1, 1, 2, 3 ]);
    my $bh = AI::Telar::Tensor->from_array([ (0) x 3 ], $U->{context}, [ 3 ]);
    my @r = $Xp->rnn_seq(U => $U, bh => $bh, cell => 'gru', reverse => 0, N => 1, L => 2, H => 1);
    plan skip_all => 'el backend ' . AI::Telar::Backend::name() . ' no tiene la RNN fusionada' unless @r == 2;
}

sub relerr { my ($a, $b) = @_; max(abs($a - $b)) / (max(abs($b)) || 1) }

# salida y gradientes (un paso de SGD con lr = 1 desde los mismos pesos), fusionada o desenrollada
sub run {
    my ($mk, $fused, $T) = @_;
    local $AI::Telar::Module::RNN_FUSED = $fused;
    set_random_seed(7);
    my $m = $mk->();
    $m->compile(optimizer => SGD(learning_rate => 1.0), loss => 'mse');
    $m->_build($N);
    my $P = $m->module->{params};
    my %w0 = map { $_ => pdl(float, $P->{$_}->to_array_flat) } keys %$P;
    my $Y = $m->predict($X, batch_size => $N);
    $m->fit($X, $T, batch_size => $N, epochs => 1, shuffle => 0, verbose => 0);
    my %g = map { $_ => $w0{$_} - pdl(float, $P->{$_}->to_array_flat) } keys %w0;
    return ($Y, \%g);
}

my @casos = (
    [ 'LSTM último estado',        sub { LSTM(6, name => 'r') },                                   2 ],
    [ 'GRU último estado',         sub { GRU(5, name => 'r') },                                    2 ],
    [ 'LSTM secuencia',            sub { LSTM(4, return_sequences => 1, name => 'r') },           [ $L, 2 ] ],
    [ 'GRU secuencia',             sub { GRU(4, return_sequences => 1, name => 'r') },            [ $L, 2 ] ],
    [ 'Bidirectional(LSTM)',       sub { Bidirectional(LSTM(3, return_sequences => 1), name => 'r') }, [ $L, 2 ] ],
    [ 'Bidirectional(GRU)',        sub { Bidirectional(GRU(3), name => 'r') },                     2 ],
);
for my $c (@casos) {
    my ($tag, $layer, $oshape) = @$c;
    my $mk = sub {
        my $in = Input(shape => [ $L, $C ]);
        Model(inputs => $in, outputs => Dense(2, name => 'out')->($layer->()->($in)));
    };
    my $T = ref $oshape ? random(float, $N, @$oshape) - 0.5 : random(float, $N, $oshape) - 0.5;
    my ($Yf, $gf) = run($mk, 1, $T);
    my ($Yu, $gu) = run($mk, 0, $T);
    my $e = relerr($Yf, $Yu);
    ok($e < 1e-5, sprintf('%s: salida fusionada = desenrollada (error relativo %.1e)', $tag, $e));
    my $eg = 0;
    is(join(',', sort keys %$gf), join(',', sort keys %$gu), "$tag: mismos parámetros");
    for my $p (keys %$gu) { my $v = relerr($gf->{$p}, $gu->{$p}); $eg = $v if $v > $eg }
    ok($eg < 1e-4, sprintf('%s: gradientes de los %d parámetros iguales (peor error relativo %.1e)', $tag, scalar keys %$gu, $eg));
}

done_testing;
