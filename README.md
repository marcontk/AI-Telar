# AI::Telar

**Telar** — *Tensor Execution Library for Accelerated Research*.

A deep learning framework in **Perl**, with GPU tensors and PDL as the bridge to your data.
Three backends behind one contract: **Metal** (macOS, MPS plus hand-written MSL
kernels), **CUDA** (Linux with an NVIDIA GPU, hand-written kernels plus cuBLAS) and **CPU** (plain C).
The same Perl code runs on any of them.

- **Peras** (optional): a high-level, Keras-style API (`Input`, layers, `Model`, `compile`, `fit`,
  `evaluate`, `predict`, callbacks) on top of a graph whose forward and backward passes run on the GPU.
  It is a layer above the engine, not a dependency: the engine and ONNX import work without Peras
  (ONNX export starts from a Peras model).
- **ONNX** in pure Perl: export (opset 17) and import, third-party transformers included
  (for instance Hugging Face models exported by PyTorch).
- Underneath: tensors (`AI::Telar::Tensor`), an MXNet-style graph and DSL (`AI::Telar::Graph`, `::DSL`,
  `::Module`) and dynamic autograd (`AI::Telar::Autograd`).

## An example

```perl
use PDL;
use AI::Telar::Peras qw(:all);

my $in  = Input(shape => [ 28, 28, 1 ]);
my $x   = Conv2D(32, 3, padding => 'same', activation => 'relu')->($in);
$x      = MaxPooling2D(2)->($x);
$x      = Dense(64, activation => 'relu')->(Flatten()->($x));
my $out = Dense(10, activation => 'softmax')->($x);

my $model = Model(inputs => $in, outputs => $out);
$model->compile(optimizer => Adam(learning_rate => 1e-3),
                loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
$model->fit($x_train, $y_train, batch_size => 64, epochs => 5,
            validation_data => [ $x_val, $y_val ]);          # one line per epoch
my $P = $model->predict($x_test);
$model->save_onnx('mnist.onnx');
```

Data are PDL piddles; `channels_first` by default: images `(N, C, H, W)`, sequences `(N, L, C)`,
vectors `(N, D)`.

## What is in it

**Layers (Peras).** Conv2D, SeparableConv2D, DepthwiseConv2D, Conv2DTranspose, Conv1D (with
dilation and `causal`), Dense, MaxPooling/AveragePooling 1D and 2D and their global versions,
BatchNormalization, InstanceNormalization, LayerNormalization, UnitNormalization, Dropout,
Activation (relu, relu6, sigmoid, tanh, softmax, exact gelu), Add, Concatenate, Flatten, Reshape,
UpSampling2D, ZeroPadding2D, Cropping2D, Embedding, PositionEmbedding, MultiHeadAttention (with a
causal mask), LSTM, GRU and Bidirectional. Same names, arguments, weight layout and initialization
as Keras. LSTM and GRU are **fused**: the whole recurrence in a single backend call, with
hand-written kernels on Metal, CUDA and CPU (timings below).

**Training.** Adam, AdamW, SGD and RMSprop optimizers, with schedules (ExponentialDecay,
CosineDecay, PiecewiseConstantDecay). MSE, MAE, Huber, cross-entropy (binary, categorical, sparse)
and masked MSE losses. EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, LearningRateScheduler and
LambdaCallback callbacks. `RandomFlip` and `RandomCrop` augmentation, which transform segmentation
masks as well.

**ONNX.** `save_onnx` exports **every Peras layer**, with images (NCHW) and sequences (`(N, L, C)` or
int64 ids): convolutions (depthwise and separable ones as grouped `Conv`, and Conv1D), normalizations,
attention, LSTM/GRU, Reshape, GELU and so on. `AI::Telar::Import::ONNX::load_model` imports classic
CNNs (ResNet, MobileNet with its depthwise convolutions and ReLU6), sequence models and third-party
transformers: it folds the subgraphs that compute shapes (`simplify`), turns `attention_mask` into an
input, and recognizes decomposed LayerNorm and GELU (`fuse_patterns`). A reference executor in pure
PDL (`run_reference`) lets you verify each conversion without a GPU.

**Data and text.** Loaders for MNIST, CIFAR-10, image folders, Oxford-IIIT Pet and IMDB
(`AI::Telar::Data::*`), batch iterators, a BERT WordPiece tokenizer in Perl
(`AI::Telar::Text::WordPiece`) and biological sequences (`AI::Telar::Bio`: DNA, RNA and proteins to
one-hot or to k-mer ids, FASTA reading; it uses BioPerl objects when BioPerl is installed, but does
not need it).

## Semantic search in Perl, without Python

`all-MiniLM-L6-v2` (sentence-transformers), imported from ONNX and run on Telar. The first run
downloads the model (90 MB) to `~/.cache/telar/models`:

```perl
use AI::Telar::Text::SentenceEncoder;

my $enc  = AI::Telar::Text::SentenceEncoder->new;
my @docs = ("A man is eating food.", "A man is riding a horse.", "A monkey is playing drums.",
            "A cheetah is running behind its prey.");
for my $hit ($enc->search("A fast big cat chases an animal", \@docs, top_k => 2)) {
    printf "%.3f  %s\n", $hit->[1], $docs[ $hit->[0] ];          # by meaning: the cheetah first
}

my $E = $enc->encode([ "The weather is lovely today.", "It's so sunny outside!" ]);   # PDL (N, 384)
my $S = $enc->similarity($E, $E);                                                     # cosines
```

It searches by meaning, not by words: the query shares none with the cheetah sentence
(`busqueda_semantica.pl`). It works with other sentence-transformers models that use a
WordPiece tokenizer (`->new('org/name')`) or with a local folder holding `model.onnx` and `vocab.txt`.

## Verified results

Replications of published examples, same network and same protocol. The scripts and notebooks live in a separate repository,
[AI-Telar-examples](https://github.com/marcontk/AI-Telar-examples):

| Example | Published | Telar, M5 (Metal) | Telar, RTX 5090 (CUDA) |
|---|---|---|---|
| Keras, *Image segmentation with a U-Net-like architecture* (Oxford-IIIT Pet, 2,058,979 parameters) | best `val_loss` 0.7986 | 0.7070 (test mIoU 0.505) | 0.7092 (test mIoU 0.502) |
| Keras, *Timeseries forecasting for weather prediction* (Jena Climate, LSTM, 5,153 parameters) | best `val_loss` 0.1267 (epoch 10) | 0.1250 / 0.1336 / 0.1377 (3 seeds, 10 epochs) | — |
| Keras, *Text classification with Transformer* (IMDB, 657,758 parameters) | `val_accuracy` 0.8444 / 0.8745 (epochs 1 / 2) | 0.8738 / 0.8664 | 0.8748 / 0.8333 |
| sentence-transformers, `all-MiniLM-L6-v2` (official ONNX, exported by PyTorch) | similarities from the quickstart and the semantic similarity guide | equal to 4 decimals | — |
| PyTorch Hub, *MobileNet v2* (ImageNet, exported to ONNX by PyTorch; `mobilenet_v2_imagenet.pl`) | PyTorch: Samoyed 0.83031, Pomeranian 0.06989, ... | identical logits (relative error 1e-6); same top 5 | — |

The training replications are a single run on each side; MiniLM and MobileNet v2 are inference and
match exactly. For MobileNet v2 the reference is PyTorch running the example from its page,
with the same preprocessed input; with preprocessing done in Perl
(Imager) the top 5 holds the same classes with somewhat different probabilities, since the resizing
is not PIL's.

Timings:

| | M5 (Metal) | RTX 5090 (CUDA) |
|---|---|---|
| Epoch of `train_cifar10_resnet18.pl` | ~140 s | 82.7 s |
| Epoch of the Keras U-Net (1000 images of 160×160) | — | 9.8 s |
| Epoch of the IMDB transformer (25,000 sequences of 200) | — | 3.5 s |
| LSTM(64), batch 32: training, per time step (before, unrolled) | 0.058 ms (0.37) | 0.042 ms (0.25) |
| GRU(64), batch 32: training, per time step (before, unrolled) | — | 0.027 ms (0.245) |

Other examples: training on MNIST and CIFAR-10, transfer learning with an imported ResNet18
(`ship_detection_resnet18_transfer.ipynb`, an IPerl notebook) and a U-Net of its
own (`train_oxford_pets_unet.pl` and its notebook). Inference with third-party models: semantic
search (`busqueda_semantica.pl`) and ImageNet classification with MobileNet v2
(`mobilenet_v2_imagenet.pl`).

## Requirements

- **macOS** (Metal backend): Apple Silicon, or an Intel Mac with a Metal-capable GPU; Xcode or the
  Command Line Tools (`xcrun -sdk macosx metal --version`).
- **Linux** (CUDA backend): an NVIDIA GPU and CUDA Toolkit 12 or 13 with `nvcc` (on the `PATH`, in
  `CUDA_HOME` or in `/usr/local/cuda`); cudart and cuBLAS are used. Without `nvcc` only the CPU
  backend is built.
- Perl 5.20+ (tested with 5.34) and **PDL** (tested with 2.085, the one in Ubuntu 24.04, and 2.100).
  `Test::More` and `Test::Exception` for the suite.

## Building

**Without conda** (the build must not use conda's Perl or Python):

```bash
conda deactivate 2>/dev/null
perl Makefile.PL                  # on Linux: perl Makefile.PL CUDA_ARCH=sm_120 (defaults to the local GPU)
make
prove -b t/
```

One backend per process: the first of `metal`, `cuda`, `cpu` that loads, or the one you ask for with
`TELAR_BACKEND=cpu`, `use AI::Telar backend => 'cpu'` or `AI::Telar::Backend::set_backend('cpu')`.
`AI::Telar::Backend::name()` tells you which one is running.

Every operation in the backend contract has its own CUDA kernel. A kernel can still decline a
particular case, most often when the GPU runs out of memory, and the CPU backend then computes
that step instead of the run failing. This path is counted, not silent: with
`TELAR_CUDA_BRIDGE=1` the process reports on exit each bridged operation by name and a total,
so you can tell whether any part of your own workload left the GPU. The full test suite on an
RTX 5090 reports `bridge: TOTAL 0`: nothing was bridged in 6,340 tests.

## Tests

`t/` holds about 7,000 tests in 83 files (~25 s on an M5). Every operation is compared against an
independent reference (pure Perl or PDL); gradients against finite differences; the Peras layers
against the Keras equations; and the ONNX files against the reference executor. Tests that need
external data (`data/minilm`, for instance) are skipped when the data is not found. With another
backend: `TELAR_BACKEND=cpu prove -b t/`. The full suite passes on:

| Device | Backend |
|---|---|
| MacBook Air M5 (Apple Silicon, unified memory) | Metal |
| Mac Pro 2013 (Xeon E5-2697 v2, 2 GB AMD FirePro D300, discrete GPU) | Metal |
| NVIDIA RTX 5090 (Linux, CUDA 13.2 and 13.3) | CUDA |
| NVIDIA RTX 4090 (Linux, CUDA 13.4) | CUDA |
| any of the above | CPU |

## Documentation

- POD in English in every module, and in Spanish in the `ES.pod` files (`perldoc AI::Telar::Peras`,
  `perldoc AI::Telar::Peras::ES`).
- [AI-Telar-examples](https://github.com/marcontk/AI-Telar-examples): runnable scripts and IPerl
  notebooks, including a tutorial that goes from tensors to performance.

## Licence

Copyright 2025-2026 Marcelo C.K..

This library is free software; you may redistribute it and/or modify it under the same terms as Perl
itself, that is, at your option, either the GNU General Public License version 1 or any later
version, or the Artistic License 1.0. See the `LICENSE` file for the full text and the links.

## Author

Marcelo C.K.
