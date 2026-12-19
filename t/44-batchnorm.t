#!/usr/bin/env perl
# t/44-batchnorm.t — BatchNorm: entrenamiento (= IN sobre [1, N·H, W, C]) contra una referencia directa,
# backward GPU = host y contra diferencias finitas, medias móviles, inferencia, y BatchNormalization de Peras
use strict; use warnings;
use Test::More;
use List::Util ();
use PDL;
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Peras qw(:all);

CORE::srand(44); PDL::srandom(44);
my $ctx = AI::Telar->context;
sub T { AI::Telar::Tensor->from_array([ @{$_[0]} ], $ctx, [ @{$_[1]} ]) }
sub maxdif { my ($a, $b) = @_; List::Util::max(map { abs($a->[$_] - $b->[$_]) } 0..$#$b) }
AI::Telar::Backend::XS::fallback_reset();

my @xs = (4, 3, 5, 6); my ($N, $H, $W, $C) = @xs; my $n = $N*$H*$W*$C;
sub model {
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name => 'data', shape => [@xs]);
    $D->BatchNorm($d, name => 'bn', eps => 1e-3, momentum => 0.9);
    my $m = AI::Telar::Module->new(graph => $G, context => $ctx);
    $m->bind(data_shapes => [['data', [@xs]]], for_training => 1);
    $m->set_param('bn_gamma', [ map { 1 + 0.5*(2*rand()-1) } 1..$C ]);
    $m->set_param('bn_beta',  [ map { 0.5*(2*rand()-1) } 1..$C ]);
    return $m;
}
my $x = [ map { 3 + 2*(2*rand()-1) + ($_ % $C) } 0..$n-1 ];           # media distinta por canal
my $m = model();
my ($g, $b) = map { $m->{params}{$_}->to_array_flat } qw(bn_gamma bn_beta);

# referencia directa: estadísticas por canal sobre (N, H, W)
my (@mu, @var);
for my $c (0..$C-1) {
    my @v = map { $x->[$_] } grep { $_ % $C == $c } 0..$n-1;
    my $s = 0; $s += $_ for @v; $mu[$c] = $s/@v;
    my $q = 0; $q += ($_ - $mu[$c])**2 for @v; $var[$c] = $q/@v;
}
my $yref = [ map { my $c = $_ % $C; $g->[$c] * ($x->[$_] - $mu[$c]) / sqrt($var[$c] + 1e-3) + $b->[$c] } 0..$n-1 ];

# --- entrenamiento: estadísticas del batch ---
my $Y = $m->forward({ data => T($x, \@xs) }, is_train => 1)->to_array_flat;
ok(maxdif($Y, $yref) < 1e-4, "BN entrenamiento = referencia (media/varianza por canal sobre N,H,W)");

# --- backward: GPU = host ---
my $R = [ map { 2*rand()-1 } 1..$n ];
my $gG = $m->backward(out_grads => $R);
my %gpu = map { $_ => $gG->{$_}->to_array_flat } keys %$gG;
my $dxG = $m->{input_grads}{data}->to_array_flat;
$m->forward({ data => T($x, \@xs) }, is_train => 1);
my $gH = $m->backward(out_grads => $R, impl => 'host');
is_deeply([ sort keys %gpu ], [ qw(bn_beta bn_gamma) ], "gradientes solo para gamma y beta (no para las medias móviles)");
ok(maxdif($gpu{$_}, $gH->{$_}) < 1e-4, "grad $_ GPU = host") for qw(bn_gamma bn_beta);
ok(maxdif($dxG, $m->{input_grads}{data}) < 1e-4, "grad entrada GPU = host");

# --- derivada numérica (dirección aleatoria) de L = Σ R·Y ---
{
    my $L = sub { my $y = $m->forward({ data => T($_[0], \@xs) }, is_train => 1)->to_array_flat; delete $m->{_tape};
                  my $s = 0; $s += $y->[$_]*$R->[$_] for 0..$#$R; $s };
    my $v = [ map { 2*rand()-1 } 1..$n ]; my $h = 1e-2;
    my $num = ($L->([ map { $x->[$_] + $h*$v->[$_] } 0..$n-1 ]) - $L->([ map { $x->[$_] - $h*$v->[$_] } 0..$n-1 ])) / (2*$h);
    my $ana = 0; $ana += $dxG->[$_]*$v->[$_] for 0..$n-1;
    ok(abs($num-$ana) <= 2e-2*List::Util::max(abs $num, abs $ana) + 1e-2, "d/d entrada analítico = numérico") or diag "ana=$ana num=$num";
}

# --- medias móviles: un paso con momentum 0.9 desde (0, 1) ---
{
    my $m2 = model();
    $m2->forward({ data => T($x, \@xs) }, is_train => 1); delete $m2->{_tape};
    $m2->_bn_commit;
    my ($mm, $mv) = map { $m2->{params}{$_}->to_array_flat } qw(bn_moving_mean bn_moving_var);
    ok(maxdif($mm, [ map { 0.1*$_ } @mu ]) < 1e-4, "moving_mean = 0.9·0 + 0.1·media");
    ok(maxdif($mv, [ map { 0.9 + 0.1*$_ } @var ]) < 1e-3, "moving_var = 0.9·1 + 0.1·varianza");
    # inferencia: usa las medias móviles
    my ($g2, $b2) = map { $m2->{params}{$_}->to_array_flat } qw(bn_gamma bn_beta);
    my $yi = $m2->forward({ data => T($x, \@xs) })->to_array_flat;
    my $yir = [ map { my $c = $_ % $C; $g2->[$c] * ($x->[$_] - $mm->[$c]) / sqrt($mv->[$c] + 1e-3) + $b2->[$c] } 0..$n-1 ];
    ok(maxdif($yi, $yir) < 1e-4, "inferencia = gamma·(x - moving_mean)/sqrt(moving_var + eps) + beta");
}
# --- BN -> ReLU (fusionada en el kernel): GPU = host ---
{
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name => 'data', shape => [@xs]);
    $D->Activation($D->BatchNorm($d, name => 'bn', eps => 1e-3), name => 'r', act_type => 'relu');
    my $m3 = AI::Telar::Module->new(graph => $G, context => $ctx);
    $m3->bind(data_shapes => [['data', [@xs]]], for_training => 1);
    $m3->set_param('bn_beta', [ map { 0.5*(2*rand()-1) } 1..$C ]);
    my ($g3, $b3) = map { $m3->{params}{$_}->to_array_flat } qw(bn_gamma bn_beta);
    my $y3 = $m3->forward({ data => T($x, \@xs) }, is_train => 1)->to_array_flat;
    my $yr = [ map { my $c = $_ % $C; my $v = $g3->[$c] * ($x->[$_] - $mu[$c]) / sqrt($var[$c] + 1e-3) + $b3->[$c]; $v > 0 ? $v : 0 } 0..$n-1 ];
    ok(maxdif($y3, $yr) < 1e-4, "BN+ReLU fusionada = referencia");
    ok($m3->{_tape}{skip}{ (grep { $_->{type} eq 'Activation' } @{ $G->{nodes} })[0]{id} }, "la ReLU se fusionó en la BN");
    my $gG3 = $m3->backward(out_grads => $R);
    my %g3 = map { $_ => $gG3->{$_}->to_array_flat } keys %$gG3; my $dx3 = $m3->{input_grads}{data}->to_array_flat;
    $m3->forward({ data => T($x, \@xs) }, is_train => 1);
    my $gH3 = $m3->backward(out_grads => $R, impl => 'host');
    ok(maxdif($g3{$_}, $gH3->{$_}) < 1e-4, "BN+ReLU: grad $_ GPU = host") for qw(bn_gamma bn_beta);
    ok(maxdif($dx3, $m3->{input_grads}{data}) < 1e-4, "BN+ReLU: grad entrada GPU = host");
}

# --- reduce_channels con reducción paralela: tensor grande ---
{
    my ($r, $c) = (128*26*26, 32);
    my @v = map { ($_ % 7) - 3 + 0.25 } 0..$r*$c-1;
    my $s = T(\@v, [128, 26, 26, $c])->reduce_channels->to_array_flat;
    my @ref = (0) x $c; $ref[$_ % $c] += $v[$_] for 0..$#v;
    ok(maxdif($s, \@ref) < 1e-2, "reduce_channels [128,26,26,32] = suma exacta");
}
{
    my $fb = AI::Telar::Backend::XS::fallback_stats();
    is(($fb->{batch_norm} // 0) + ($fb->{batch_norm_bwd} // 0) + ($fb->{affine_ch} // 0) + ($fb->{reduce_ch} // 0), 0,
       "BN y reduce_channels sin caída a CPU");
}

# --- Peras: BatchNormalization en una CNN chica, con save / load_model ---
{
    my $mk = sub { my $i = Input(shape => [8, 8, 2]);
        my $h = ReLU()->(BatchNormalization()->(Conv2D(8, 3, padding => 'same', use_bias => 0)->($i)));
        my $o = Dense(3)->(GlobalAveragePooling2D()->(MaxPooling2D()->($h)));
        Model(inputs => $i, outputs => $o) };
    my $teacher = $mk->();
    is($teacher->summary, (3*3*2*8) + 4*8 + (8*3+3), "summary: BatchNormalization cuenta 4·C (gamma, beta y medias móviles)");
    my $X = random(float, 64, 2, 8, 8) * 4 + 3;                     # media 5: BN tiene trabajo que hacer
    my $Y = $teacher->predict($X, batch_size => 16);
    my $s = $mk->();
    $s->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'mse');
    my $H = $s->fit($X, $Y, batch_size => 16, epochs => 60, verbose => 0)->history;
    ok($H->{loss}[-1] < $H->{loss}[0] / 5, sprintf("fit con BatchNormalization: la pérdida baja >= 5x (%.4g -> %.4g)", $H->{loss}[0], $H->{loss}[-1]));
    my $mm = (grep { /moving_mean$/ } keys %{ $s->module->{params} })[0];
    ok(List::Util::max(map { abs } @{ $s->module->{params}{$mm}->to_array_flat }) > 0.1, "las medias móviles se actualizaron");
    my $P1 = $s->predict($X, batch_size => 16);
    ok(max(abs($P1 - $s->predict($X, batch_size => 16))) == 0, "predict determinista (medias móviles)");
    require File::Temp; my $dir = File::Temp::tempdir(CLEANUP => 1);
    $s->save("$dir/bn");
    ok(max(abs(load_model("$dir/bn")->predict($X, batch_size => 16) - $P1)) < 1e-5, "load_model: incluye las medias móviles");
}

done_testing();
