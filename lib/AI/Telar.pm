package AI::Telar;
# Punto de entrada: un solo `use AI::Telar;` carga todo lo necesario para definir,
# entrenar y usar un modelo, e inicializa el backend (hoy Metal; ver AI::Telar::Backend).
# El backend se carga en import (use), no al compilar este archivo: así `backend => ...` llega a tiempo.
use strict;
use warnings;
our $VERSION = '0.10';

use AI::Telar::Backend;
use AI::Telar::Tensor;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Data qw(pdl_to_tensor tensor_to_pdl);
use AI::Telar::Data::PDLIter;

# Compatibilidad con PDL anteriores (p. ej. 2.085, el de Ubuntu 24.04): tienen PDL::srand pero no PDL::srandom,
# que usan Telar, los tests y los ejemplos. Se define srandom como alias de srand (mismo propósito: semilla de PDL).
BEGIN {
    require PDL;
    no strict 'refs';
    *PDL::srandom = \&PDL::srand if !defined &PDL::srandom && defined &PDL::srand;
}

# use AI::Telar;                    carga el backend por omisión (o el de TELAR_BACKEND)
# use AI::Telar backend => 'metal';  elige el backend (B2, 2026-11-26)
sub import {
    my ($class, %o) = @_;
    for my $k (keys %o) { die "use AI::Telar: opción desconocida '$k' (hay: backend)\n" unless $k eq 'backend' }
    AI::Telar::Backend::set_backend($o{backend}) if defined $o{backend};
    AI::Telar::Backend::active();
}

# contexto por defecto del backend (inicializa la primera vez)
sub context { AI::Telar::Backend::context() }

# GPU a usar (índice de list_devices). Antes de crear tensores o modelos:
# una vez creado el contexto por defecto, no se puede cambiar.
sub set_device { my $id = pop; AI::Telar::Backend::set_device($id) }

# Lista de GPUs: [ { name, memory, is_discrete, headless, unified_memory }, ... ]
sub list_devices { AI::Telar::Backend::list_devices() }

# Semilla global (como keras.utils.set_random_seed / mx.random.seed): fija el generador de Perl
# (inicialización de pesos, semillas de Dropout, barajado de PDLIter) y el de PDL (random, grandom).
# Los kernels de GPU no tienen azar propio y son deterministas: misma semilla => mismo entrenamiento.
sub set_random_seed {
    my $seed = pop;                                  # AI::Telar->set_random_seed(42) o set_random_seed(42)
    die "set_random_seed: se espera un entero\n" unless defined $seed && $seed =~ /^\d+$/;
    srand($seed);
    require PDL; PDL::srandom($seed);
    return $seed;
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar - deep learning on the GPU (Apple Metal) for Perl and PDL

=head1 SYNOPSIS

High level, Keras style (L<AI::Telar::Peras>):

  use AI::Telar::Peras qw(:all);

  my $inp = Input(shape => [28, 28, 1]);
  my $x   = MaxPooling2D(2)->(Conv2D(32, 3, activation => 'relu')->($inp));
  my $out = Dense(10, activation => 'softmax')->(Flatten()->($x));
  my $model = Model(inputs => $inp, outputs => $out);
  $model->compile(optimizer => Adam(learning_rate => 1e-3),
                  loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
  $model->fit($x_train, $y_train, batch_size => 128, epochs => 5);     # PDL in, PDL out

Pretrained models from ONNX: semantic search with C<all-MiniLM-L6-v2> (sentence-transformers), no Python
(L<AI::Telar::Text::SentenceEncoder>; the model is downloaded once and cached):

  use AI::Telar::Text::SentenceEncoder;

  my $enc  = AI::Telar::Text::SentenceEncoder->new;
  my @docs = ("A man is eating food.", "A man is riding a horse.", "A cheetah is running behind its prey.");
  for my $hit ($enc->search("A fast big cat chases an animal", \@docs, top_k => 2)) {
      printf "%.3f  %s\n", $hit->[1], $docs[ $hit->[0] ];          # the cheetah first
  }

Low level, MXNet style (L<AI::Telar::DSL> and L<AI::Telar::Module>):

  use AI::Telar;

  my $G   = AI::Telar::Graph->new;
  my $DSL = AI::Telar::DSL->new($G);
  my $d   = $G->Input(name => 'data', shape => [32, 28, 28, 1]);        # N, H, W, C
  my $c   = $DSL->Activation($DSL->Convolution($d, name => 'c1', kernel => [3,3], num_filter => 32),
                             name => 'r1', act_type => 'relu');
  my $p   = $DSL->Pooling($c, name => 'p1', pool_type => 'max', kernel => [2,2]);
  $DSL->Activation($DSL->FullyConnected($p, name => 'fc', num_hidden => 10), name => 'sm', act_type => 'softmax');

  my $m = AI::Telar::Module->new(graph => $G, context => AI::Telar->context);
  $m->bind(data_shapes => [[ 'data', [32, 28, 28, 1] ]], for_training => 1);
  $m->init_optimizer(optimizer => 'adam', lr => 1e-3);

  my $it = AI::Telar::Data::PDLIter->new(data  => $x_train,                       # PDL (N,1,28,28)
                                             label => $y_train->dummy(1,1)->dummy(2,1)->dummy(3,1),   # classes (N) -> (N,1,1,1)
                                             batch_size => 32, shuffle => 1);
  $it->reset;
  while ($it->next_batch) {
      my ($x) = @{ $it->get_data }; my ($y) = @{ $it->get_label };                # Tensors on the GPU
      my $P = $m->forward({ data => $x }, is_train => 1);
      my ($loss, $dZ, $acc, $logits) = $m->softmax_ce_loss($P, $y, undef, sparse => 1);
      $m->backward(seed => { $logits => $dZ });
      $m->update;
  }

=head1 DESCRIPTION

Telar stands for I<Tensor Execution Library for Accelerated Research> (and is Spanish for a loom).

AI::Telar trains and runs neural networks in Perl, with data exchanged as L<PDL> ndarrays. Three backends
share one contract: Metal (macOS: MPS and its own Metal kernels), CUDA (Linux with an NVIDIA GPU: its own
kernels and cuBLAS) and CPU (plain C); the same Perl code runs on any of them. Forward, backward, losses and
optimizer steps run on the device; a pure-Perl reference implementation of every backward rule serves as
the test oracle.

There are two levels. Peras is an optional layer on top of the engine, not a dependency: the engine and the
ONNX import (L<AI::Telar::Import::ONNX>) work without it; ONNX export starts from a Peras model.

=over 4

=item L<AI::Telar::Peras>

The Keras-style API: layers, C<Model>, C<compile>/C<fit>/C<evaluate>/C<predict>, optimizers with learning
rate schedules, callbacks, save/load. This is where most users should start.
Spanish translation: L<AI::Telar::Peras::ES>.

=item L<AI::Telar::DSL>, L<AI::Telar::Graph>, L<AI::Telar::Module>

The graph level: named nodes (C<Convolution>, C<Pooling>, C<FullyConnected>, C<BatchNorm>, ...), explicit
binding, and step-by-step C<forward>/C<backward>/C<update>, plus profiling hooks. Useful for custom
training loops, custom losses and new operations. Peras builds this graph internally.

=back

=head2 What is available

=over 4

=item Layers

Convolution (strided, dilated, explicit padding), transposed convolution, dense, flatten/reshape,
max/average/global pooling, batch and instance normalization, dropout, ReLU/sigmoid/tanh/softmax,
add, concatenate, unit (L2) normalization.

=item Training

Adam, AdamW, SGD; exponential, cosine (with warm-up) and piecewise-constant schedules; MSE (optionally
masked), sparse and categorical cross-entropy with accuracy; early stopping, checkpoints, learning rate
callbacks; reproducible training with C<set_random_seed>.

=item Data

L<AI::Telar::Data::PDLIter> (batch iterator over PDL), L<AI::Telar::Data::TileIter> (batches
of patches cut from large images), L<AI::Telar::Data::ImageFolder> (a folder of images per class)
and the L<AI::Telar::Data::MNIST> and L<AI::Telar::Data::CIFAR10> loaders.

=item Pretrained models

L<AI::Telar::Import::ONNX> reads ONNX models exported from PyTorch, TensorFlow, MXNet and others
(pure Perl, no Python) and runs them on the GPU; classic CNNs such as ResNet are supported.

=back

On an Apple Silicon Mac, the examples train a CNN on MNIST to about 99% test accuracy in a few epochs
(about 4 s per epoch) and a small VGG on CIFAR-10 to about 86% in 15 epochs (about 15 s per epoch).

=head1 DATA LAYOUT

Tensors are NHWC internally. PDL data uses dims C<(N, C, H, W)> by default (C<< data_format =>
'channels_first' >>); C<'channels_last'> takes dims C<(C, W, H, N)>, the same memory order as a NumPy
C<(N, H, W, C)> array. Conversion is automatic; see L<AI::Telar::Data>.

=head1 FUNCTIONS

=head2 AI::Telar->context

The default Metal context (initialized on first use).

=head2 AI::Telar::set_device($index)

Selects the GPU (an index into C<list_devices>). Call it before creating any
tensor or model. By default Telar uses the first I<headless> GPU (one that
does not drive a display, e.g. the second FirePro of a 2013 Mac Pro), so that
training does not slow down the desktop; on a machine with a single GPU, that
GPU.

=head2 AI::Telar::list_devices()

Returns C<[ { name, memory, is_discrete, headless, unified_memory }, ... ]>.

=head2 AI::Telar::set_random_seed($seed)

Seeds Perl's and PDL's random generators. GPU kernels are deterministic, so the same seed reproduces
training bit for bit. Also exported by L<AI::Telar::Peras>.

=head1 REQUIREMENTS

L<PDL> and a C compiler. Metal backend: macOS with a Metal GPU (Apple Silicon recommended) and the Xcode
Command Line Tools; macOS 12 or later for the MPSGraph convolution path. CUDA backend: Linux with an NVIDIA GPU
and the CUDA Toolkit 12 or 13 (C<nvcc>). The CPU backend is always built.

=head1 SEE ALSO

L<AI::Telar::Peras>, L<AI::Telar::DSL>, L<AI::Telar::Module>, L<AI::Telar::Data::PDLIter>,
L<AI::Telar::Import::ONNX>,
L<AI::Telar::ES> (Spanish translation of this document).

=head1 OTHER PROJECTS' NAMES

Keras, PyTorch, MXNet, ONNX, Hugging Face and sentence-transformers are named only to describe compatibility
(layer and argument names, file formats) and to compare results with published examples. AI::Telar is an
independent project, not affiliated with or endorsed by those projects or their owners.

=head1 AUTHOR

Marcelo A. Contreras Kohl

=head1 LICENSE

Copyright (c) 2025-2026 Marcelo A. Contreras Kohl.

This library is free software; you can redistribute it and/or modify it under the same terms as
Perl itself (the Artistic License 1.0, or the GNU General Public License version 1 or later).

=cut
