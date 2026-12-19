#!/usr/bin/env perl
# t/38-highlevel.t
# Capa de alto nivel: AI::Telar::Data (layout), PDLIter, Module::fit / predict / save_params / load_params.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar;

my $ctx = AI::Telar->context;
CORE::srand(38); PDL::srandom(38);

# --- pdl_to_tensor / tensor_to_pdl: layout NHWC verificado posición por posición ---
{
    my ($N,$C,$H,$W) = (2,3,4,5);
    my $p = zeroes(float, $N,$C,$H,$W);
    for my $n (0..$N-1) { for my $c (0..$C-1) { for my $h (0..$H-1) { for my $w (0..$W-1) {
        $p->set($n,$c,$h,$w, 1000*$n + 100*$c + 10*$h + $w) }}}}
    my $t = AI::Telar::pdl_to_tensor($p, $ctx);
    is_deeply($t->shape, [$N,$H,$W,$C], 'pdl_to_tensor: shape [N,H,W,C]');
    my $v = $t->to_array_flat; my $bad = 0;
    for my $n (0..$N-1) { for my $h (0..$H-1) { for my $w (0..$W-1) { for my $c (0..$C-1) {
        $bad++ if $v->[(($n*$H+$h)*$W+$w)*$C+$c] != 1000*$n + 100*$c + 10*$h + $w }}}}
    is($bad, 0, 'pdl_to_tensor: cada valor en su posición NHWC');
    my $back = AI::Telar::tensor_to_pdl($t);
    is_deeply([ $back->dims ], [$N,$C,$H,$W], 'tensor_to_pdl: dims (N,C,H,W)');
    ok(all($back == $p), 'tensor_to_pdl(pdl_to_tensor(p)) = p');
}

# --- PDLIter ---
my ($NS, $H, $W) = (10, 8, 8);
my $X = (random(float, $NS, 2, $H, $W) * 2 - 1);
my $Mk = ones(float, $NS, 1, $H, $W); $Mk->slice("0,:,:,:") .= 0;          # una muestra con máscara vacía
{
    my $it = AI::Telar::Data::PDLIter->new(data => $X, label => $X, mask => $Mk, batch_size => 4);
    is($it->num_batches, 2, 'PDLIter discard: 10 muestras, batch 4 -> 2 batches');
    $it->reset; my $n = 0; $n++ while $it->next_batch;
    is($n, 2, 'PDLIter: recorre 2 batches');
    $it->reset; $it->next_batch; $it->next_batch;
    my ($d, $m) = @{ $it->get_data };
    ok(all(AI::Telar::tensor_to_pdl($d) == $X->slice("4:7,:,:,:")), 'PDLIter: el batch 1 son las muestras 4..7');
    is_deeply($m->shape, [4,$H,$W,1], 'PDLIter: máscara [N,H,W,1]');
    my $k = AI::Telar::Data::PDLIter->new(data => $X, batch_size => 4, last_batch => 'keep');
    is($k->num_batches, 3, 'PDLIter keep: 3 batches');
}

# --- modelo chico: alumno aprende a imitar a un maestro fijo ---
sub build {
    my $G = AI::Telar::Graph->new; my $D = AI::Telar::DSL->new($G);
    my $x = $G->Input(name => 'data', shape => [4, $H, $W, 2]);
    my $e = $D->Activation($D->Convolution($x, name => 'c1', kernel => [3,3], num_filter => 8, pad => 'SAME'), name => 'a1');
    $D->Convolution($e, name => 'c2', kernel => [3,3], num_filter => 2, pad => 'SAME');
    return AI::Telar::Module->new(graph => $G, context => $ctx);
}
my $teacher = build();
my $Y = $teacher->predict($X);
is_deeply([ $Y->dims ], [$NS, 2, $H, $W], 'predict: PDL (N,C,H,W), 10 muestras con batch 4 (último rellenado)');
{
    my $y0 = AI::Telar::tensor_to_pdl($teacher->forward({ data => AI::Telar::pdl_to_tensor($X->slice("0:3,:,:,:")->sever, $ctx) }));
    ok(max(abs($Y->slice("0:3,:,:,:") - $y0)) < 1e-6, 'predict = forward en el primer batch');
}

my $dir = tempdir(CLEANUP => 1);
my $student = build();
my $train = AI::Telar::Data::PDLIter->new(data => $X->slice("0:7,:,:,:")->sever, label => $Y->slice("0:7,:,:,:")->sever,
                                              mask => $Mk->slice("0:7,:,:,:")->sever, batch_size => 4);
my @seen;
my $hist = $student->fit(
    train_data => $train, num_epoch => 60,
    optimizer => 'adam', optimizer_params => { learning_rate => 1e-2 },
    loss => 'masked_mse', loss_params => { grad_beta => 0.1 },
    eval_metric => ['mse', 'mae'],
    early_stopping => { monitor => 'mse', patience => 10 },
    checkpoint => "$dir/alumno",
    epoch_end_callback => sub { push @seen, $_[0] },
    verbose => 0,
);
ok(ref $hist->{loss} eq 'ARRAY' && @{ $hist->{loss} } >= 2, 'fit: historial de pérdida');
ok($hist->{loss}[-1] < $hist->{loss}[0] / 5, sprintf('fit: la pérdida baja >= 5x (%.4g -> %.4g)', $hist->{loss}[0], $hist->{loss}[-1]));
ok(exists $hist->{mse} && exists $hist->{mae}, 'fit: métricas mse y mae');
is(scalar @seen, scalar @{ $hist->{loss} }, 'fit: epoch_end_callback una vez por época');
ok(-s "$dir/alumno-best.params" && -s "$dir/alumno-metrics.txt", 'fit: checkpoint y métricas en disco');

# --- save / load: otro modelo con el mismo grafo da la misma predicción ---
$student->save_params("$dir/final.params");
my $p1 = $student->predict($X);
my $clone = build();
$clone->load_params("$dir/final.params");
ok(max(abs($clone->predict($X) - $p1)) < 1e-6, 'load_params: misma predicción que el modelo guardado');
ok(!eval { build()->load_params("$dir/alumno-metrics.txt"); 1 }, 'load_params: rechaza un archivo que no es de parámetros');

done_testing();
