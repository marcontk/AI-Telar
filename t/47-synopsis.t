#!/usr/bin/env perl
# t/47-synopsis.t — las SINOPSIS de AI::Telar (alto y bajo nivel) corren tal como están escritas
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Peras qw(:all);

set_random_seed(47);
my $x_train = random(float, 64, 1, 28, 28);
my $y_train = (random(64) * 10)->floor->float;

# --- alto nivel (Peras) ---
{
    my $inp = Input(shape => [28, 28, 1]);
    my $x   = MaxPooling2D(2)->(Conv2D(32, 3, activation => 'relu')->($inp));
    my $out = Dense(10, activation => 'softmax')->(Flatten()->($x));
    my $model = Model(inputs => $inp, outputs => $out);
    $model->compile(optimizer => Adam(learning_rate => 1e-3),
                    loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $h = $model->fit($x_train, $y_train, batch_size => 32, epochs => 2, verbose => 0);
    ok(@{ $h->history->{loss} } == 2 && exists $h->history->{accuracy}, "sinopsis Peras: fit");
}

# --- bajo nivel (DSL + Module) ---
{
    my $G   = AI::Telar::Graph->new;
    my $DSL = AI::Telar::DSL->new($G);
    my $d   = $G->Input(name => 'data', shape => [32, 28, 28, 1]);
    my $c   = $DSL->Activation($DSL->Convolution($d, name => 'c1', kernel => [3,3], num_filter => 32),
                               name => 'r1', act_type => 'relu');
    my $p   = $DSL->Pooling($c, name => 'p1', pool_type => 'max', kernel => [2,2]);
    $DSL->Activation($DSL->FullyConnected($p, name => 'fc', num_hidden => 10), name => 'sm', act_type => 'softmax');

    my $m = AI::Telar::Module->new(graph => $G, context => AI::Telar->context);
    $m->bind(data_shapes => [[ 'data', [32, 28, 28, 1] ]], for_training => 1);
    $m->init_optimizer(optimizer => 'adam', lr => 1e-3);

    my $it = AI::Telar::Data::PDLIter->new(data  => $x_train,
                                               label => $y_train->dummy(1,1)->dummy(2,1)->dummy(3,1),
                                               batch_size => 32, shuffle => 1);
    my @L;
    for my $ep (1 .. 5) {
        $it->reset;
        while ($it->next_batch) {
            my ($x) = @{ $it->get_data }; my ($y) = @{ $it->get_label };
            my $P = $m->forward({ data => $x }, is_train => 1);
            my ($loss, $dZ, $acc, $logits) = $m->softmax_ce_loss($P, $y, undef, sparse => 1);
            $m->backward(seed => { $logits => $dZ });
            $m->update;
            push @L, $loss;
        }
    }
    is(scalar @L, 10, "sinopsis bajo nivel: 2 batches x 5 épocas");
    ok($L[-1] < $L[0], sprintf("sinopsis bajo nivel: la pérdida baja (%.3f -> %.3f)", $L[0], $L[-1]));
}

done_testing();
