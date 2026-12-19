#!/usr/bin/env perl
# t/48-tutorial.t — el código de AI::Telar::Peras::Tutorial corre tal como está escrito
# (secciones 1, 2, 4 y 5, con datos sintéticos pequeños en vez de MNIST/CIFAR-10)
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Peras qw(:all);

my $dir = tempdir(CLEANUP => 1);
set_random_seed(1);

# --- 1 y 2: primer modelo, evaluate, predict, save/load ---
{
    my ($x_train, $y_train) = (random(float, 256, 1, 28, 28), (random(256) * 10)->floor->float);
    my ($x_test,  $y_test)  = (random(float, 128, 1, 28, 28), (random(128) * 10)->floor->float);
    my $inp = Input(shape => [28, 28, 1]);
    my $x   = MaxPooling2D(2)->(Conv2D(32, 3, activation => 'relu')->($inp));
    $x      = MaxPooling2D(2)->(Conv2D(64, 3, activation => 'relu')->($x));
    my $out = Dense(10, activation => 'softmax')->(Flatten()->($x));
    my $model = Model(inputs => $inp, outputs => $out);
    $model->compile(optimizer => Adam(learning_rate => 1e-3),
                    loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    $model->fit($x_train, $y_train, batch_size => 128, epochs => 1, verbose => 0,
                validation_data => [ $x_test, $y_test ]);
    my $r = $model->evaluate($x_test, $y_test);
    ok(defined $r->{loss} && defined $r->{accuracy}, "tutorial 2: evaluate");
    my $p    = $model->predict($x_test->slice('0:9'));
    my $pred = $p->xchg(0, 1)->maximum_ind;
    is_deeply([ $p->dims ], [10, 10], "tutorial 2: predict de 10 imágenes (10, 10)");
    is_deeply([ $pred->dims ], [10], "tutorial 2: clases predichas (10)");
    $model->save("$dir/mnist");
    my $same = load_model("$dir/mnist");
    ok(max(abs($same->predict($x_test->slice('0:9')) - $p)) < 1e-6, "tutorial 2: load_model");
}

# --- 4: red con BatchNorm, Dropout, AdamW + CosineDecay, callbacks ---
{
    my ($x_train, $y_train) = (random(float, 256, 3, 32, 32), (random(256) * 10)->floor->float);
    my ($x_test,  $y_test)  = (random(float, 128, 3, 32, 32), (random(128) * 10)->floor->float);
    my $block = sub {
        my ($x, $filters, $drop) = @_;
        for (1, 2) {
            $x = Conv2D($filters, 3, padding => 'same', use_bias => 0)->($x);
            $x = ReLU()->(BatchNormalization()->($x));
        }
        return Dropout($drop)->(MaxPooling2D(2)->($x));
    };
    my $inp = Input(shape => [32, 32, 3]);
    my $x   = $block->($block->($block->($inp, 32, 0.2), 64, 0.3), 128, 0.4);
    my $out = Dense(10, activation => 'softmax')->(GlobalAveragePooling2D()->($x));
    my $model = Model(inputs => $inp, outputs => $out);
    my $steps = int(256 / 128) * 2;
    $model->compile(
        optimizer => AdamW(learning_rate => CosineDecay(initial_learning_rate => 1e-4, warmup_target => 3e-3,
                                                        warmup_steps => int($steps / 2), decay_steps => $steps),
                           weight_decay => 5e-4),
        loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    my $h = $model->fit($x_train, $y_train, batch_size => 128, epochs => 2, verbose => 0, validation_data => [ $x_test, $y_test ],
                callbacks => [ ModelCheckpoint("$dir/best.params", monitor => 'val_accuracy'),
                               EarlyStopping(monitor => 'val_accuracy', patience => 5, restore_best_weights => 1) ]);
    ok(@{ $h->history->{val_accuracy} } == 2 && -s "$dir/best.params", "tutorial 4: fit con BN, Dropout, AdamW, CosineDecay y callbacks");
}

# --- 5: encoder-decoder con máscara ---
{
    my $noisy = random(float, 32, 2, 128, 128) * 2 - 1;
    my $clean = $noisy->copy;
    my $mask  = ones(float, 32, 1, 128, 128);
    my $inp = Input(shape => [128, 128, 2]);
    my $e1  = Conv2D(16, 3, padding => 'same', activation => 'relu')->($inp);
    my $e2  = Conv2D(32, 3, strides => 2, padding => 'same', activation => 'relu')->($e1);
    my $up  = Conv2DTranspose(16, 4, strides => 2, padding => 'same')->($e2);
    my $d1  = Conv2D(16, 3, padding => 'same', activation => 'relu')->(Concatenate()->($up, $e1));
    my $out = UnitNormalization()->(Conv2D(2, 3, padding => 'same')->($d1));
    my $model = Model(inputs => $inp, outputs => $out);
    $model->compile(optimizer => Adam(learning_rate => 1e-3), loss => MaskedMSE(grad_beta => 0.1),
                    metrics => ['mse', 'mae']);
    my $h = $model->fit($noisy, $clean, sample_weight => $mask, batch_size => 32, epochs => 2, verbose => 0,
                        callbacks => [ EarlyStopping(monitor => 'mse', patience => 5) ]);
    ok(exists $h->history->{mse} && exists $h->history->{mae}, "tutorial 5: regresión con máscara");
}

done_testing();
