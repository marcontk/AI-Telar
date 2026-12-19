package AI::Telar::Peras;
# API de alto nivel al estilo Keras para AI::Telar.
#
#   use AI::Telar::Peras qw(:all);
#   my $inp = Input(shape => [128, 128, 2]);
#   my $x   = Conv2D(16, 3, padding => 'same', activation => 'relu')->($inp);
#   my $out = UnitNormalization()->(Conv2D(2, 3, padding => 'same')->($x));
#   my $model = Model(inputs => $inp, outputs => $out);
#   $model->compile(optimizer => Adam(learning_rate => 1e-3), loss => 'mse', metrics => ['mae']);
#   $model->fit($x_pdl, $y_pdl, batch_size => 32, epochs => 10);
use strict;
use warnings;
use Exporter 'import';
use AI::Telar;
use AI::Telar::Peras::Layers;
use AI::Telar::Peras::Model;

my @LAYERS    = qw(Input Conv2D SeparableConv2D DepthwiseConv2D Conv2DTranspose Dense Flatten Reshape MaxPooling2D AveragePooling2D
                   GlobalAveragePooling2D GlobalMaxPooling2D Conv1D MaxPooling1D AveragePooling1D GlobalAveragePooling1D GlobalMaxPooling1D BatchNormalization InstanceNormalization Dropout Activation ReLU Softmax Add
                   Concatenate UnitNormalization UpSampling2D ZeroPadding2D Cropping2D
                   Embedding PositionEmbedding LayerNormalization MultiHeadAttention LSTM GRU Bidirectional);
my @MODELS    = qw(Model Sequential load_model);
my @OPTIM     = qw(Adam AdamW SGD RMSprop ExponentialDecay CosineDecay PiecewiseConstantDecay);
my @LOSSES    = qw(MaskedMSE MeanSquaredError MeanAbsoluteError Huber BinaryCrossentropy SparseCategoricalCrossentropy CategoricalCrossentropy);
my @CALLBACKS = qw(EarlyStopping ModelCheckpoint LambdaCallback LearningRateScheduler ReduceLROnPlateau);
my @AUGMENT  = qw(RandomFlip RandomCrop);
my @UTILS     = qw(set_random_seed set_device);
our @EXPORT_OK   = (@LAYERS, @MODELS, @OPTIM, @LOSSES, @CALLBACKS, @AUGMENT, @UTILS);
our %EXPORT_TAGS = (layers => \@LAYERS, models => \@MODELS, optimizers => \@OPTIM, losses => \@LOSSES,
                    callbacks => \@CALLBACKS, augment => \@AUGMENT, utils => \@UTILS, all => \@EXPORT_OK);

my $NS = 'AI::Telar::Peras::Layers';

# argumentos posicionales al estilo Keras (filters, kernel_size, ...) o con nombre
sub _fk { my @a = @_; return @a if !@a || $a[0] =~ /^[a-z_]+$/; my ($f, $k, @r) = @a; (filters => $f, kernel_size => $k, @r) }

sub Input {
    my %a = @_;
    my $s = $a{shape} // die "Input: shape requerido, sin el batch (p. ej. [128,128,2])\n";
    die "Input: shape debe ser [H, W, C], [L, C] o [D]\n" unless ref($s) eq 'ARRAY' && @$s >= 1 && @$s <= 3;
    my $L = "${NS}::InputLayer"->new(shape => [ @$s ], (defined $a{name} ? (name => $a{name}) : ()));
    return AI::Telar::Peras::SymbolicTensor->new(shape => [ @$s ], layer => $L);
}
sub Conv2D                { "${NS}::Conv2D"->new(_fk(@_)) }
sub DepthwiseConv2D       { my @a = @_; @a = (kernel_size => @a) if @a % 2; "${NS}::DepthwiseConv2D"->new(@a) }
sub SeparableConv2D       { "${NS}::SeparableConv2D"->new(_fk(@_)) }
sub Conv2DTranspose       { "${NS}::Conv2DTranspose"->new(_fk(@_)) }
sub Dense                 { my @a = @_; @a = (units => @a) if @a % 2; "${NS}::Dense"->new(@a) }
sub Flatten               { "${NS}::Flatten"->new(@_) }
sub Dropout               { my @a = @_; @a = (rate => @a) if @a % 2; "${NS}::Dropout"->new(@a) }
sub MaxPooling2D          { my @a = @_; @a = (pool_size => @a) if @a % 2; "${NS}::MaxPooling2D"->new(@a) }
sub AveragePooling2D      { my @a = @_; @a = (pool_size => @a) if @a % 2; "${NS}::AveragePooling2D"->new(@a) }
sub GlobalAveragePooling2D { "${NS}::GlobalAveragePooling2D"->new(@_) }
sub GlobalMaxPooling2D    { "${NS}::GlobalMaxPooling2D"->new(@_) }
sub Conv1D                { "${NS}::Conv1D"->new(_fk(@_)) }
sub MaxPooling1D          { my @a = @_; @a = (pool_size => @a) if @a % 2; "${NS}::MaxPooling1D"->new(@a) }
sub AveragePooling1D      { my @a = @_; @a = (pool_size => @a) if @a % 2; "${NS}::AveragePooling1D"->new(@a) }
sub GlobalAveragePooling1D { "${NS}::GlobalAveragePooling1D"->new(@_) }
sub GlobalMaxPooling1D    { "${NS}::GlobalMaxPooling1D"->new(@_) }
sub Reshape               { my @a = @_; @a = (target_shape => @a) if @a % 2; "${NS}::Reshape"->new(@a) }
sub InstanceNormalization { "${NS}::InstanceNormalization"->new(@_) }
sub BatchNormalization    { "${NS}::BatchNormalization"->new(@_) }
sub Activation            { my @a = @_; @a = (activation => @a) if @a % 2; "${NS}::Activation"->new(@a) }
sub ReLU                  { "${NS}::ReLU"->new(@_) }
sub Softmax               { "${NS}::Softmax"->new(@_) }
sub Add                   { "${NS}::Add"->new(@_) }
sub Concatenate           { "${NS}::Concatenate"->new(@_) }
sub UnitNormalization     { "${NS}::UnitNormalization"->new(@_) }
sub UpSampling2D          { my @a = @_; @a = (size => @a) if @a % 2; "${NS}::UpSampling2D"->new(@a) }
sub ZeroPadding2D         { my @a = @_; @a = (padding => @a) if @a % 2; "${NS}::ZeroPadding2D"->new(@a) }
sub Embedding             { my @a = @_; @a = (input_dim => $a[0], output_dim => $a[1], @a[2 .. $#a]) if @a % 2 == 0 && @a && $a[0] =~ /^\d+$/; "${NS}::Embedding"->new(@a) }
sub PositionEmbedding     { my @a = @_; @a = (sequence_length => @a) if @a % 2; "${NS}::PositionEmbedding"->new(@a) }
sub LayerNormalization    { "${NS}::LayerNormalization"->new(@_) }
sub MultiHeadAttention    { "${NS}::MultiHeadAttention"->new(@_) }
sub LSTM                  { my @a = @_; @a = (units => @a) if @a % 2; "${NS}::LSTM"->new(@a) }
sub GRU                   { my @a = @_; @a = (units => @a) if @a % 2; "${NS}::GRU"->new(@a) }
sub Bidirectional         { my ($l, @a) = @_; "${NS}::Bidirectional"->new(layer => $l, @a) }
sub Cropping2D            { my @a = @_; @a = (cropping => @a) if @a % 2; "${NS}::Cropping2D"->new(@a) }

sub set_random_seed { AI::Telar::set_random_seed(@_) }
sub set_device      { AI::Telar::set_device(@_) }   # como keras.utils.set_random_seed

sub Model      { AI::Telar::Peras::Model->new(@_) }
sub Sequential { AI::Telar::Peras::Sequential->new(@_) }
sub load_model { AI::Telar::Peras::Model::load_model(@_) }

sub Adam      { AI::Telar::Peras::Optimizer->new(type => 'adam', @_) }
sub SGD       { AI::Telar::Peras::Optimizer->new(type => 'sgd',  @_) }
sub AdamW     { AI::Telar::Peras::Optimizer->new(type => 'adamw', weight_decay => 0.004, @_) }   # como Keras
sub ExponentialDecay       { AI::Telar::Peras::Schedule::ExponentialDecay->new(@_) }
sub CosineDecay            { AI::Telar::Peras::Schedule::CosineDecay->new(@_) }
sub PiecewiseConstantDecay { AI::Telar::Peras::Schedule::PiecewiseConstantDecay->new(@_) }
sub RMSprop   { AI::Telar::Peras::Optimizer->new(type => 'rmsprop', @_) }   # rho 0.9, epsilon 1e-7 (Keras)
sub MeanSquaredError  { AI::Telar::Peras::Loss->new(type => 'mse', @_) }
sub MeanAbsoluteError { AI::Telar::Peras::Loss->new(type => 'mae', @_) }
sub Huber             { my %a = @_; AI::Telar::Peras::Loss->new(type => 'huber', delta => $a{delta} // 1.0) }   # delta 1 (Keras)
sub MaskedMSE { AI::Telar::Peras::Loss->new(type => 'masked_mse', @_) }   # MSE con máscara (+ grad_beta)
sub BinaryCrossentropy { AI::Telar::Peras::Loss->new(type => 'binary_crossentropy', @_) }  # from_logits => 0; salida sigmoid
sub SparseCategoricalCrossentropy { AI::Telar::Peras::Loss->new(type => 'sparse_categorical_crossentropy', @_) }  # from_logits => 0
sub CategoricalCrossentropy       { AI::Telar::Peras::Loss->new(type => 'categorical_crossentropy', @_) }

sub EarlyStopping   { AI::Telar::Peras::Callback::EarlyStopping->new(@_) }
sub ModelCheckpoint { my @a = @_; @a = (filepath => @a) if @a % 2; AI::Telar::Peras::Callback::ModelCheckpoint->new(@a) }
sub LambdaCallback  { AI::Telar::Peras::Callback::LambdaCallback->new(@_) }
sub LearningRateScheduler { my @a = @_; @a = (schedule => @a) if @a % 2; AI::Telar::Peras::Callback::LearningRateScheduler->new(@a) }
sub ReduceLROnPlateau     { AI::Telar::Peras::Callback::ReduceLROnPlateau->new(@_) }

# aumentación (AI::Telar::Peras::Augment): RandomFlip('horizontal'), RandomCrop(padding => 4)
sub RandomFlip { require AI::Telar::Peras::Augment; my @a = @_; @a = (mode => @a) if @a % 2; AI::Telar::Peras::Augment::RandomFlip->new(@a) }
sub RandomCrop { require AI::Telar::Peras::Augment; my @a = @_; @a = (padding => @a) if @a % 2; AI::Telar::Peras::Augment::RandomCrop->new(@a) }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Peras - Keras-style high-level API for deep learning on the GPU (Apple Metal) from Perl

=head1 SYNOPSIS

  use PDL;
  use AI::Telar::Peras qw(:all);
  use AI::Telar::Data::MNIST qw(load_data);

  set_random_seed(42);
  my ($x_train, $y_train, $x_test, $y_test) = load_data('data/mnist');   # x: (N,1,28,28), y: (N)

  my $inp = Input(shape => [28, 28, 1]);
  my $x   = MaxPooling2D(2)->(Conv2D(32, 3, activation => 'relu')->($inp));
  $x      = MaxPooling2D(2)->(Conv2D(64, 3, activation => 'relu')->($x));
  $x      = Dropout(0.5)->(Flatten()->($x));
  my $out = Dense(10, activation => 'softmax')->($x);

  my $model = Model(inputs => $inp, outputs => $out, name => 'mnist_cnn');
  $model->summary;
  $model->compile(optimizer => Adam(learning_rate => 1e-3),
                  loss      => 'sparse_categorical_crossentropy',
                  metrics   => ['accuracy']);
  my $history = $model->fit($x_train, $y_train, batch_size => 128, epochs => 5,
                            validation_data => [ $x_test, $y_test ]);

  my $r     = $model->evaluate($x_test, $y_test);       # { loss => ..., accuracy => ... }
  my $probs = $model->predict($x_test);                 # PDL (N, 10)
  $model->save('mnist_cnn');                            # mnist_cnn.json + mnist_cnn.params
  my $again = load_model('mnist_cnn');

=head1 DESCRIPTION

Peras ("Perl + Keras"; also Spanish for I<pears>) is the high-level layer of L<AI::Telar>. It follows the
Keras functional API: layers are objects, calling a layer on a symbolic tensor connects it, and a C<Model>
is defined by its inputs and outputs. Everything runs on the GPU through Metal: forward, backward,
losses and optimizer updates. Data goes in and out as L<PDL> ndarrays.

Under the hood each layer emits nodes of the lower-level graph (L<AI::Telar::DSL>, MXNet-style), and the
model trains with L<AI::Telar::Module>. Both levels remain available; C<< $model->module >> gives
access to the underlying module.

Peras is not affiliated with Keras; it borrows its well-known API so that models read the same way.

=head2 Tensors, shapes and data

=over 4

=item * Shapes passed to layers exclude the batch: C<(H, W, C)> for images, C<(D)> for vectors.
Images are channels-last internally (NHWC), as in Keras.

=item * Data for C<fit>, C<evaluate> and C<predict> are PDL ndarrays. By default
(C<< data_format => 'channels_first' >>) images are PDL dims C<(N, C, H, W)>, vectors C<(N, D)>, and class
labels C<(N)>; sequences are C<(N, L, C)>. With C<< data_format => 'channels_last' >> images are PDL dims
C<(C, W, H, N)>, sequences C<(C, L, N)> and vectors C<(D, N)>: the same memory order as a Keras/NumPy array.

=item * C<predict> returns the same layout: C<(N, C, H, W)> for image outputs, C<(N, L, C)> for sequence outputs,
C<(N, D)> for vector outputs.

=back

=head2 Calling layers

Every layer constructor returns a layer object that can be called like a function:

  my $conv = Conv2D(16, 3, padding => 'same');
  my $y = $conv->($x);          # connect
  my $z = $conv->($y);          # calling the same layer again shares its weights

Constructors accept Keras-style positional arguments for the main options (C<Conv2D(16, 3)> means
C<< filters => 16, kernel_size => 3 >>) and named arguments for the rest. Every layer accepts
C<< name => '...' >>; otherwise names are generated as in Keras (C<conv2d>, C<conv2d_1>, ...).

=head1 LAYERS

=over 4

=item Input(shape => [H, W, C] | [L, C] | [D], name => ...)

Model input. Returns a symbolic tensor (not a layer).

=item Conv2D(filters, kernel_size, strides => 1, padding => 'valid', dilation_rate => 1, activation => undef, use_bias => 1)

2D convolution. C<kernel_size>, C<strides> and C<dilation_rate> are a number or C<[h, w]>. C<padding> is
C<'valid'>, C<'same'> (TensorFlow rule) or explicit C<[top, left, bottom, right]>.

=item SeparableConv2D(filters, kernel_size, strides => 1, padding => 'valid', dilation_rate => 1, activation => undef, use_bias => 1)

Depthwise convolution (one kh x kw filter per channel, no bias) followed by a 1x1 convolution, as in Keras.
Only C<< depth_multiplier => 1 >>. The depthwise kernel is stored as a C -> C convolution whose kernel is zero off
the channel diagonal (kept at zero during training), so it runs on every backend and exports to ONNX as a plain
Conv; it costs C times the arithmetic of a dedicated depthwise kernel.

=item DepthwiseConv2D(kernel_size, strides => 1, padding => 'valid', dilation_rate => 1, activation => undef, use_bias => 1)

One kh x kw filter per channel (the output keeps the channel count), as in Keras. Only
C<< depth_multiplier => 1 >>; stored like the depthwise part of SeparableConv2D.

=item Conv2DTranspose(filters, kernel_size, strides => 1, padding => 'valid', activation => undef, use_bias => 1)

Transposed convolution.

=item Dense(units, activation => undef, use_bias => 1)

Fully connected layer on the last axis (on an image it acts per pixel, as in Keras).

=item Flatten()

C<(H, W, C)> to C<(H*W*C)>, in channels-last order. Free: it is a view, no copy.

=item Reshape([D] | [H, W, C])

Reshape without the batch; one dimension may be C<-1>.

=item MaxPooling2D(pool_size = 2, strides => pool_size, padding => 'valid')

=item AveragePooling2D(pool_size = 2, strides => pool_size, padding => 'valid')

Padding does not count in the average (Keras behaviour).

=item GlobalAveragePooling2D(), GlobalMaxPooling2D()

C<(H, W, C)> to C<(C)>.

=item Conv1D(filters, kernel_size, strides => 1, padding => 'valid', dilation_rate => 1, activation => undef, use_bias => 1)

1D convolution over sequences C<(L, C)> (for example one-hot DNA, C = 4). C<kernel_size>, C<strides> and
C<dilation_rate> are numbers. C<padding> is C<'valid'>, C<'same'> or C<'causal'> (padding only on the left,
C<(kernel_size - 1) * dilation_rate>, so the output at position t sees only inputs up to t).

=item MaxPooling1D(pool_size = 2, strides => pool_size, padding => 'valid'), AveragePooling1D(...)

=item GlobalAveragePooling1D(), GlobalMaxPooling1D()

C<(L, C)> to C<(C)>. C<GlobalMaxPooling1D> after a C<Conv1D> answers "does the pattern appear anywhere in the
sequence", which is the usual way to detect motifs.

=item BatchNormalization(momentum => 0.99, epsilon => 1e-3)

Per channel. Uses batch statistics in training and moving averages in inference
(C<predict>, C<evaluate>, validation). Counts C<4*C> parameters (gamma, beta and the two moving averages).
A following C<ReLU> is fused into the same GPU kernel.

=item InstanceNormalization(epsilon => 1e-3)

Per sample and channel.

=item Dropout(rate)

Inverted dropout, active only while training. The mask is derived from a per-step seed on the GPU, so it
costs no memory and is reproducible with C<set_random_seed>.

=item Activation(name), ReLU(), Softmax()

C<name> is one of C<relu>, C<sigmoid>, C<tanh>, C<softmax> (over the last axis). Layers with an
C<activation> option accept the same names.

=item Embedding(input_dim, output_dim)

Integer ids (L) to vectors (L, output_dim), uniform init in [-0.05, 0.05] as in Keras. Ids outside
0..input_dim-1 are an error.

=item PositionEmbedding(sequence_length)

As keras_hub.layers.PositionEmbedding: for an input (L, D) returns the learned embedding of positions 0..L-1,
(L, D); add it to the input with Add.

=item LayerNormalization(epsilon => 1e-3)

Normalizes the last axis, with gamma and beta.

=item MultiHeadAttention(num_heads, key_dim, value_dim => key_dim, dropout => 0, use_bias => 1, output_shape => query dim, use_causal_mask => 0)

As Keras: C<< $mha->($query, $value [, $key]) >>, self-attention C<< $mha->($x, $x) >>. Same parameters and layout
(query, key, value and output projections). C<< use_causal_mask => 1 >> (a layer option here; a call argument in
Keras) lets each position attend only to itself and earlier positions, for causal decoders.

=item LSTM(units, return_sequences => 0), GRU(units, return_sequences => 0)

Recurrent layers as in Keras (same gate order, parameter layout and initialization: Glorot kernel, orthogonal
recurrent kernel, LSTM forget-gate bias 1; GRU with C<< reset_after => 1 >>). A sequence (L, C) gives (L, units) with
C<return_sequences>, otherwise the last state (units). Unrolled over time with tensor ops (backpropagation through
time); fine for sequences of hundreds of steps.

=item Bidirectional(layer, merge_mode => 'concat')

Runs an LSTM or GRU forwards and backwards (the backward outputs are kept at their original time positions, as in
Keras) and concatenates both along the last axis.

=item Add(), Concatenate()

Element-wise sum of two tensors of equal shape; concatenation of two tensors along the last axis.
Called with two tensors: C<< Add()->($a, $b) >>.

=item UnitNormalization(epsilon => 1e-8)

C<x / sqrt(sum(x**2) + epsilon)> over the last axis.

=item UpSampling2D(size => 2)

Nearest-neighbour upsampling of images by 2 in height and width (only C<size =E<gt> 2> for now).

=item ZeroPadding2D(padding), Cropping2D(cropping)

Pad images with zeros, or crop them, in height and width. The amount is C<n> (all four sides), C<[nh, nw]>
(symmetric) or C<[[top, bottom], [left, right]]>, as in Keras. Both run on the GPU; their gradients are each other.

=back

=head1 MODEL

=head2 Model(inputs => $input, outputs => $output, name => 'model')

Currently one input and one output.

=head2 Sequential(Input(shape => [...]), layer, layer, ..., name => 'sequential')

A straight-line model, like C<keras.Sequential>: each layer takes the previous one's output. It is an ordinary
C<Model> (C<compile>, C<fit>, C<evaluate>, C<predict>, C<summary>, C<save>, C<save_onnx>); only how it is built
differs. Start with C<Input(shape =E<gt> [...])> or pass C<input_shape =E<gt> [...]>; layers can also come in an
array (C<Sequential([ ... ], name =E<gt> 'cnn')>) or be added one by one with C<add>:

  my $m = Sequential(Input(shape => [28, 28, 1]),
                     Conv2D(32, 3, activation => 'relu'), MaxPooling2D(2),
                     Flatten(), Dense(10, activation => 'softmax'));

  my $m = Sequential(input_shape => [28, 28, 1], name => 'cnn');
  $m->add(Conv2D(32, 3, activation => 'relu'));

C<add> must come before training or predicting (afterwards the weights exist and it dies). Multi-input layers
(C<Add>, C<Concatenate>) need the functional API. C<load_model> returns a model saved from a C<Sequential> as a
C<Model>, which behaves the same.

=head2 compile(optimizer => ..., loss => ..., metrics => [...])

=over 4

=item optimizer

C<Adam(...)>, C<AdamW(...)>, C<SGD(...)>, or the strings C<'adam'> / C<'sgd'>. See L</OPTIMIZERS>.

=item loss

C<'mse'>, C<'binary_crossentropy'>, C<'sparse_categorical_crossentropy'>, C<'categorical_crossentropy'>, or a loss object
(see L</LOSSES>).

=item metrics

C<'mse'> and C<'mae'> for regression losses; C<'accuracy'> (or C<'acc'>) for cross-entropy.

=back

=head2 fit($x, $y, %options)

Trains and returns a history object; C<< $h->history >> is a hash of per-epoch arrays (C<loss>, metrics,
C<val_*>, C<learning_rate>, C<time>). Options:

  batch_size      => 32
  epochs          => 1
  shuffle         => 1
  validation_data => [ $x_val, $y_val ]     # or validation_split => 0.2 (the last samples)
  sample_weight   => $w                     # per-sample/pixel weights, PDL (N, 1, H, W)
  callbacks       => [ ... ]
  augment         => [ RandomFlip('horizontal'), ... ]   # training batches only; see AUGMENTATION
  data_format     => 'channels_first'
  verbose         => 1

Training skips the last incomplete batch; validation counts every sample.

=head2 evaluate($x, $y, batch_size => ..., sample_weight => ...)

Returns C<< { loss => ..., <metric> => ... } >> in inference mode (no dropout, BatchNorm moving averages).

Every sample counts: when C<N> is not a multiple of C<batch_size>, the last batch is padded and the padding is
left out of the loss and the metrics.

=head2 predict($x, batch_size => ..., data_format => ...)

Returns a PDL; for a softmax output, class probabilities C<(N, K)>.

=head2 summary

Prints layers, output shapes, parameter counts and connections; returns the total parameter count.
C<summary_pretty> prints the underlying graph nodes instead.

=head2 save($path), load_model($path)

C<save> writes the architecture to C<$path.json> and the weights (including BatchNorm moving averages) to
C<$path.params>. C<load_model> rebuilds the model from both. Both formats (JSON keys, parameter names and shapes,
byte order) are described in F<docs/FORMATO.md> (Spanish).

=head2 save_onnx($file, batch_size => N)

Exports the model to ONNX (opset 13, NCHW, weights included) for other runtimes; see L<AI::Telar::Export::ONNX>.

=head2 module

The underlying L<AI::Telar::Module> (available after the first C<fit>, C<evaluate> or C<predict>).

=head1 OPTIMIZERS

=over 4

=item Adam(learning_rate => 1e-3, beta_1 => 0.9, beta_2 => 0.999, epsilon => 1e-8)

=item AdamW(learning_rate => 1e-3, weight_decay => 0.004, ...)

Adam with decoupled weight decay (C<< theta <- theta * (1 - lr * wd) >> before the Adam step).

=item RMSprop(learning_rate => 1e-3, rho => 0.9, epsilon => 1e-7)

As Keras (no momentum, not centered): C<< v = rho·v + (1 - rho)·g² >>, C<< w -= lr·g / (sqrt(v) + epsilon) >>.

=item SGD(learning_rate => ...)

=back

C<learning_rate> may be a number or a schedule, evaluated at every optimizer step:

=over 4

=item ExponentialDecay(initial_learning_rate, decay_steps, decay_rate, staircase => 0)

=item CosineDecay(initial_learning_rate, decay_steps, alpha => 0, warmup_target => undef, warmup_steps => 0)

Optional linear warm-up from C<initial_learning_rate> to C<warmup_target>, then cosine decay down to
C<alpha> times the peak.

=item PiecewiseConstantDecay(boundaries => [...], values => [...])

=back

=head1 LOSSES

=over 4

=item C<'mse'>

=item MeanSquaredError(), MeanAbsoluteError(), Huber(delta => 1)

Regression losses, also by name: C<'mse'> (C<'mean_squared_error'>), C<'mae'> (C<'mean_absolute_error'>),
C<'huber'>. Huber is quadratic for errors up to C<delta> and linear beyond, so outliers weigh less than with MSE.
All are means over every output value; C<sample_weight> is not applied to them (as with C<'mse'>).

=item MaskedMSE(grad_beta => 0)

Mean squared error weighted by C<sample_weight> (a per-pixel mask), plus C<grad_beta> times the masked
error of the spatial gradients.

=item BinaryCrossentropy(from_logits => 0)

Binary cross-entropy for targets in [0, 1] (one or more independent outputs, or images). With
C<< from_logits => 0 >> the model output must be a sigmoid; the loss is computed on its input logits, which is
numerically stable and keeps the gradient from vanishing when the sigmoid saturates (with C<'mse'> and a sigmoid
output the gradient is multiplied by y(1-y), and a model can get stuck predicting 0). Also C<'binary_crossentropy'>.
Combines with C<sample_weight> and the C<mse> / C<mae> metrics.

=item SparseCategoricalCrossentropy(from_logits => 0)

Labels are class indices C<(N)>. With C<< from_logits => 0 >> the model output must be a softmax; the loss is
computed from its input logits in a fused, numerically stable GPU kernel.

=item CategoricalCrossentropy(from_logits => 0)

One-hot (or soft) labels C<(N, K)>.

=back

=head1 CALLBACKS

=over 4

=item EarlyStopping(monitor => 'loss', patience => 5, mode => 'auto', restore_best_weights => 0)

C<mode> C<'auto'> maximizes monitors containing C<acc> and minimizes the rest.

=item ModelCheckpoint($filepath, monitor => 'loss', save_best_only => 1, mode => 'auto')

C<{epoch}> in C<$filepath> is replaced by the epoch number.

=item LearningRateScheduler(sub { my ($epoch, $lr) = @_; ... })

Sets the learning rate at the start of every epoch.

=item ReduceLROnPlateau(monitor => 'val_loss', factor => 0.1, patience => 10, min_delta => 1e-4, cooldown => 0, min_lr => 0)

=item LambdaCallback(on_epoch_end => sub { my ($epoch, $logs, $model) = @_; ... })

=back

=head1 AUGMENTATION

Passed to C<fit> as C<< augment => [ ... ] >> (one or a list, applied in order) and used on training batches only:
they are not part of the model, so C<predict>, C<save> and C<save_onnx> are unaffected. For segmentation, when the
label (or C<sample_weight>) is an image of the same height and width as the input, it gets the same transform as its
image; classification labels are left alone.

=over

=item RandomFlip(mode = 'horizontal')

Flips each image with probability 1/2: C<'horizontal'> (left-right), C<'vertical'> or C<'horizontal_and_vertical'>.

=item RandomCrop(padding => 4)

Shifts each image by up to C<padding> pixels in height and width, as cropping a padded copy back to the original
size (the CIFAR recipe). Incoming borders are 0 in the image and in C<sample_weight> (so they do not count in the
loss) and repeat the edge in a class mask.

=item a sub

C<< sub { my ($xb, $yb, $mb) = @_; ...; return $xb } >> receives the batch as PDL C<(B, C, H, W)> and returns the
transformed input, or C<($xb, $yb)> to transform the labels too. It can be mixed with the above in the list.

=back

=head1 FUNCTIONS

=head2 set_random_seed($seed)

Seeds Perl's and PDL's generators: weight initialization, dropout masks, shuffling and PDL C<random>.
GPU kernels are deterministic, so the same seed reproduces training bit for bit.

=head1 EXPORTS

Nothing by default. Tags: C<:layers>, C<:models>, C<:optimizers> (including schedules), C<:losses>,
C<:callbacks>, C<:utils>, C<:all>.

=head1 EXAMPLES

=over 4

=item F<examples/train_mnist_peras.pl>

CNN on MNIST; about 99% test accuracy in a few epochs (variant C<bn> with BatchNorm and Dropout).

=item F<examples/train_cifar10_peras.pl>

Small VGG on CIFAR-10 with BatchNorm, Dropout, AdamW and cosine decay; about 86% test accuracy in 15 epochs.

=back

=head1 REQUIREMENTS

macOS with a Metal GPU (Apple Silicon recommended); macOS 12 or later for the MPSGraph convolution path.

=head1 SEE ALSO

L<AI::Telar>, L<AI::Telar::DSL>, L<AI::Telar::Module>, L<AI::Telar::Data::MNIST>,
L<AI::Telar::Data::CIFAR10>, L<AI::Telar::Peras::ES> (Spanish translation of this document).

=head1 AUTHOR

Marcelo

=head1 LICENSE

Same terms as Perl itself.

=cut
