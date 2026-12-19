package AI::Telar::Peras::Layers;
# Capas al estilo Keras (API funcional). Una capa es un objeto con su configuración y sus pesos;
# aplicarla a un tensor simbólico ( $capa->($x) ) registra la conexión y deduce la forma de salida.
# Los pesos se crean al construir el Model; llamar dos veces a la misma capa comparte sus pesos.
# Formas sin batch, en canales al final (H, W, C), como Keras.
use strict;
use warnings;
use Scalar::Util qw(blessed);
use POSIX qw(ceil floor);

# =====================================================================
package AI::Telar::Peras::SymbolicTensor;
# Tensor simbólico: forma (H,W,C) y quién lo produjo.
my $TID = 0;
sub new {
    my ($class, %a) = @_;
    return bless { id => ++$TID, shape => $a{shape}, layer => $a{layer}, inputs => $a{inputs} // [] }, $class;
}
sub shape  { [ @{ $_[0]{shape} } ] }
sub layer  { $_[0]{layer} }
sub inputs { $_[0]{inputs} }

# =====================================================================
package AI::Telar::Peras::Layer;
use overload '&{}' => sub { my $self = shift; sub { $self->call(@_) } }, fallback => 1;
my %COUNT;
sub _snake { my $c = shift; $c =~ s/.*:://; $c =~ s/([a-z0-9])([A-Z])/$1_$2/g; $c =~ s/([A-Z]+)([A-Z][a-z])/$1_$2/g; lc $c }
sub new {
    my ($class, %cfg) = @_;
    my $base = _snake($class);
    $base =~ s/(\d)_d(?=_|$)/${1}d/g;                         # conv2_d -> conv2d, max_pooling2_d -> max_pooling2d
    my $n = $COUNT{$base}++;
    my $name = delete $cfg{name} // ($n ? "${base}_$n" : $base);
    my $self = bless { name => $name, config => { %cfg }, calls => 0 }, $class;
    $self->_validate;
    return $self;
}
sub name   { $_[0]{name} }
sub config { +{ %{ $_[0]{config} } } }
sub _validate {}
sub call {
    my ($self, @in) = @_;
    @in = @{ $in[0] } if @in == 1 && ref($in[0]) eq 'ARRAY';           # Add()->([$a,$b]) o Add()->($a,$b)
    for (@in) { die $self->name . ": se esperaba un tensor simbólico (Input o salida de otra capa)\n"
                    unless Scalar::Util::blessed($_) && $_->isa('AI::Telar::Peras::SymbolicTensor') }
    my $shape = $self->output_shape(map { $_->shape } @in);
    return AI::Telar::Peras::SymbolicTensor->new(shape => $shape, layer => $self, inputs => \@in);
}
sub param_count { 0 }
sub class_name  { my $c = ref($_[0]); $c =~ s/.*:://; $c }
# nombre único del nodo para la llamada k (los pesos usan siempre el nombre de la capa: se comparten)
sub _node_name { my ($self) = @_; my $k = $self->{calls}++; $k ? $self->{name} . "__call$k" : $self->{name} }

sub _pair { my $v = shift; ref($v) ? [ @$v ] : [ $v, $v ] }
# forma Keras sin batch -> (H,W,C) interna: un vector (D) es [1,1,D] y una secuencia (L, C) es [1,L,C]
# (el grafo trabaja en NHWC; una secuencia es una imagen de una fila)
sub _hwc  { my $s = shift; @$s == 1 ? [ 1, 1, $s->[0] ] : @$s == 2 ? [ 1, @$s ] : [ @$s ] }
sub _need_seq { my ($self, $in) = @_;
    die $self->name . ": se espera una secuencia (L, C), llegó (" . join(', ', @$in) . ")\n" unless @$in == 2 }
sub _need_image { my ($self, $in) = @_;
    die $self->name . ": se espera una entrada de imagen (H, W, C), llegó (" . join(', ', @$in) . ")\n" unless @$in == 3 }
sub _act  { my ($self, $DSL, $sym, $nm) = @_;               # activación opcional (activation => 'relu' ...)
    my $a = $self->{config}{activation};
    return $sym unless defined $a && $a ne 'linear';
    return $DSL->Activation($sym, name => "${nm}_act", act_type => $a);
}

# =====================================================================
package AI::Telar::Peras::Layers::InputLayer;
our @ISA = ('AI::Telar::Peras::Layer');
sub output_shape { [ @{ $_[0]{config}{shape} } ] }
sub emit { my ($self, $DSL, $G, $syms, $batch) = @_;
    return $G->Input(name => $self->name, shape => [ $batch, @{ AI::Telar::Peras::Layer::_hwc($self->{config}{shape}) } ]) }

# =====================================================================
package AI::Telar::Peras::Layers::Conv2D;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate {
    my $c = $_[0]{config};
    die "Conv2D: filters requerido\n"     unless $c->{filters};
    die "Conv2D: kernel_size requerido\n" unless $c->{kernel_size};
    $c->{strides} //= 1; $c->{padding} //= 'valid'; $c->{dilation_rate} //= 1; $c->{use_bias} //= 1;
    die "Conv2D: padding debe ser 'valid', 'same' o [t,l,b,r]\n"
        unless ref($c->{padding}) eq 'ARRAY' || $c->{padding} =~ /^(valid|same)$/i;
}
sub _keff { my ($k, $d) = @_; ($k - 1) * $d + 1 }
sub output_shape {
    my ($self, $in) = @_;
    $self->_need_image($in);
    my ($H, $W, $C) = @$in;
    my $c = $self->{config};
    my ($kh, $kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) }; my ($sh, $sw) = @{ AI::Telar::Peras::Layer::_pair($c->{strides}) };
    my ($dh, $dw) = @{ AI::Telar::Peras::Layer::_pair($c->{dilation_rate}) };
    my ($keh, $kew) = (_keff($kh, $dh), _keff($kw, $dw));
    my $p = $c->{padding};
    my ($Ho, $Wo);
    if (ref $p)            { ($Ho, $Wo) = (POSIX::floor(($H + $p->[0] + $p->[2] - $keh)/$sh) + 1, POSIX::floor(($W + $p->[1] + $p->[3] - $kew)/$sw) + 1) }
    elsif (lc $p eq 'same') { ($Ho, $Wo) = (POSIX::ceil($H/$sh), POSIX::ceil($W/$sw)) }
    else                    { ($Ho, $Wo) = (POSIX::floor(($H - $keh)/$sh) + 1, POSIX::floor(($W - $kew)/$sw) + 1) }
    die $self->name . ": la salida queda vacía (${Ho}x$Wo)\n" if $Ho < 1 || $Wo < 1;
    $self->{_cin} = $C;
    return [ $Ho, $Wo, $c->{filters} ];
}
sub param_count { my $c = $_[0]{config}; my ($kh,$kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) };
    $kh*$kw*$_[0]{_cin}*$c->{filters} + ($c->{use_bias} ? $c->{filters} : 0) }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name;
    my $p = $c->{padding};
    my $sym = $DSL->Convolution($syms->[0], name => $nm, num_filter => $c->{filters},
        kernel => AI::Telar::Peras::Layer::_pair($c->{kernel_size}), stride => AI::Telar::Peras::Layer::_pair($c->{strides}), dilate => AI::Telar::Peras::Layer::_pair($c->{dilation_rate}),
        pad => (ref $p ? [ @$p ] : uc $p),
        weight => $self->name . '_W', bias => $self->name . '_b', ($c->{use_bias} ? () : (no_bias => 1)));
    return $self->_act($DSL, $sym, $nm);
}

# =====================================================================
# SeparableConv2D (como Keras): convolución por canal (depthwise, kh x kw, sin bias) seguida de una 1x1 (pointwise,
# con bias). La depthwise se guarda como una convolución C -> C cuyo kernel solo tiene la diagonal canal-canal
# (init 'depthwise', gradiente enmascarado: ver Module::_mask_grads): mismo resultado y mismos parámetros libres que
# Keras, sin kernels nuevos en los backends; cuesta C veces el cálculo de una depthwise dedicada.
package AI::Telar::Peras::Layers::SeparableConv2D;
our @ISA = ('AI::Telar::Peras::Layers::Conv2D');
sub _validate {
    my $c = $_[0]{config};
    $c->{depth_multiplier} //= 1;
    die "SeparableConv2D: por ahora solo depth_multiplier => 1\n" unless $c->{depth_multiplier} == 1;
    die "SeparableConv2D: padding debe ser 'valid' o 'same'\n" if ref $c->{padding};
    $_[0]->SUPER::_validate;
}
sub param_count { my $c = $_[0]{config}; my ($kh,$kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) };
    my $C = $_[0]{_cin}; $kh*$kw*$C + $C*$c->{filters} + ($c->{use_bias} ? $c->{filters} : 0) }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name;
    my $C = AI::Telar::DSL::_shape_of($syms->[0])->[3];
    my $k = AI::Telar::Peras::Layer::_pair($c->{kernel_size});
    my $dwW = $self->name . '_dw_W';
    $G->param($dwW, role => 'weight', shape => [ @$k, $C, $C ], init => 'depthwise', mask => 'diag')
        unless $G->has_param($dwW);
    my $d = $DSL->Convolution($syms->[0], name => "${nm}_dw", num_filter => $C, kernel => $k,
        stride => AI::Telar::Peras::Layer::_pair($c->{strides}), dilate => AI::Telar::Peras::Layer::_pair($c->{dilation_rate}),
        pad => uc $c->{padding}, weight => $dwW, no_bias => 1);
    my $sym = $DSL->Convolution($d, name => $nm, num_filter => $c->{filters}, kernel => [1, 1], pad => 'VALID',
        weight => $self->name . '_pw_W', bias => $self->name . '_b', ($c->{use_bias} ? () : (no_bias => 1)));
    return $self->_act($DSL, $sym, $nm);
}

# =====================================================================
# DepthwiseConv2D (como Keras): un filtro kh x kw por canal, con bias opcional; la salida tiene los mismos canales.
# Mismo mecanismo que la parte depthwise de SeparableConv2D (kernel C -> C diagonal, gradiente enmascarado).
package AI::Telar::Peras::Layers::DepthwiseConv2D;
our @ISA = ('AI::Telar::Peras::Layers::Conv2D');
sub _validate {
    my $c = $_[0]{config};
    die "DepthwiseConv2D: kernel_size requerido\n" unless $c->{kernel_size};
    $c->{depth_multiplier} //= 1;
    die "DepthwiseConv2D: por ahora solo depth_multiplier => 1\n" unless $c->{depth_multiplier} == 1;
    die "DepthwiseConv2D: padding debe ser 'valid' o 'same'\n" if ref $c->{padding};
    $c->{filters} = 1;                                   # solo para pasar la validación de Conv2D
    $_[0]->SUPER::_validate;
    delete $c->{filters};
}
sub output_shape {
    my ($self, $in) = @_;
    local $self->{config}{filters} = $in->[-1];
    return $self->SUPER::output_shape($in);
}
sub param_count { my $c = $_[0]{config}; my ($kh,$kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) };
    my $C = $_[0]{_cin}; $kh*$kw*$C + ($c->{use_bias} ? $C : 0) }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name;
    my $C = AI::Telar::DSL::_shape_of($syms->[0])->[3];
    my $k = AI::Telar::Peras::Layer::_pair($c->{kernel_size});
    my $W = $self->name . '_W';
    $G->param($W, role => 'weight', shape => [ @$k, $C, $C ], init => 'depthwise', mask => 'diag')
        unless $G->has_param($W);
    my $sym = $DSL->Convolution($syms->[0], name => $nm, num_filter => $C, kernel => $k,
        stride => AI::Telar::Peras::Layer::_pair($c->{strides}), dilate => AI::Telar::Peras::Layer::_pair($c->{dilation_rate}),
        pad => uc $c->{padding}, weight => $W, bias => $self->name . '_b', ($c->{use_bias} ? () : (no_bias => 1)));
    return $self->_act($DSL, $sym, $nm);
}

# =====================================================================
package AI::Telar::Peras::Layers::Conv2DTranspose;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate {
    my $c = $_[0]{config};
    die "Conv2DTranspose: filters y kernel_size requeridos\n" unless $c->{filters} && $c->{kernel_size};
    $c->{strides} //= 1; $c->{padding} //= 'valid'; $c->{use_bias} //= 1;
    die "Conv2DTranspose: padding debe ser 'valid' o 'same'\n" unless $c->{padding} =~ /^(valid|same)$/i;
}
sub output_shape {
    my ($self, $in) = @_;
    $self->_need_image($in);
    my ($H, $W, $C) = @$in; my $c = $self->{config};
    my ($kh, $kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) }; my ($sh, $sw) = @{ AI::Telar::Peras::Layer::_pair($c->{strides}) };
    $self->{_cin} = $C;
    return lc $c->{padding} eq 'same' ? [ $H*$sh, $W*$sw, $c->{filters} ]
                                      : [ ($H-1)*$sh + $kh, ($W-1)*$sw + $kw, $c->{filters} ];
}
sub param_count { my $c = $_[0]{config}; my ($kh,$kw) = @{ AI::Telar::Peras::Layer::_pair($c->{kernel_size}) };
    $kh*$kw*$_[0]{_cin}*$c->{filters} + ($c->{use_bias} ? $c->{filters} : 0) }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name;
    my $sym = $DSL->Deconvolution($syms->[0], name => $nm, num_filter => $c->{filters},
        kernel => AI::Telar::Peras::Layer::_pair($c->{kernel_size}), stride => AI::Telar::Peras::Layer::_pair($c->{strides}), pad => uc $c->{padding},
        weight => $self->name . '_W', bias => $self->name . '_b', ($c->{use_bias} ? () : (no_bias => 1)), impl => 'native');
    return $self->_act($DSL, $sym, $nm);
}

# =====================================================================
# Capas 1D (secuencias (L, C), canales al final, como Keras). Por dentro una secuencia es una imagen de una
# fila [1, L, C] y cada capa 1D es su versión 2D con kernel, stride y dilatación [1, k] (ver t/73).
package AI::Telar::Peras::Layers::Conv1D;
# filters, kernel_size, strides => 1, padding => 'valid' | 'same' | 'causal', dilation_rate => 1, activation, use_bias
our @ISA = ('AI::Telar::Peras::Layers::Conv2D');
sub _validate {
    my $c = $_[0]{config};
    die "Conv1D: filters requerido\n"     unless $c->{filters};
    die "Conv1D: kernel_size requerido\n" unless $c->{kernel_size};
    $c->{strides} //= 1; $c->{padding} //= 'valid'; $c->{dilation_rate} //= 1; $c->{use_bias} //= 1;
    for (qw(kernel_size strides dilation_rate)) { die "Conv1D: $_ debe ser un número\n" if ref $c->{$_} }
    die "Conv1D: padding debe ser 'valid', 'same' o 'causal'\n" unless $c->{padding} =~ /^(valid|same|causal)$/i;
}
# configuración 2D equivalente: kernel [1,k], stride [1,s], dilatación [1,d];
# causal = relleno solo a la izquierda, (k-1)·d, para que la salida t vea solo entradas <= t
sub _cfg2d {
    my $c = $_[0]{config};
    my $p = lc $c->{padding};
    return { %$c, kernel_size => [ 1, $c->{kernel_size} ], strides => [ 1, $c->{strides} ], dilation_rate => [ 1, $c->{dilation_rate} ],
             padding => ($p eq 'causal' ? [ 0, ($c->{kernel_size} - 1) * $c->{dilation_rate}, 0, 0 ] : $p) };
}
sub _as2d { my ($self, $code) = @_; local $self->{config} = $self->_cfg2d; $code->() }
sub output_shape {
    my ($self, $in) = @_;
    $self->_need_seq($in);
    my $o = $self->_as2d(sub { $self->SUPER::output_shape([ 1, @$in ]) });
    return [ @{$o}[1, 2] ];
}
sub param_count { my ($self) = @_; $self->_as2d(sub { $self->SUPER::param_count }) }
sub emit        { my ($self, @a) = @_; $self->_as2d(sub { $self->SUPER::emit(@a) }) }

package AI::Telar::Peras::Layers::MaxPooling1D;
# pool_size => 2, strides => pool_size, padding => 'valid' | 'same'
our @ISA = ('AI::Telar::Peras::Layers::MaxPooling2D');
sub _validate {
    my $c = $_[0]{config};
    $c->{pool_size} //= 2; $c->{strides} //= $c->{pool_size}; $c->{padding} //= 'valid';
    die ref($_[0]) =~ s/.*:://r . ": pool_size y strides deben ser números\n" if ref $c->{pool_size} || ref $c->{strides};
    die ref($_[0]) =~ s/.*:://r . ": padding debe ser 'valid' o 'same'\n" unless $c->{padding} =~ /^(valid|same)$/i;
}
sub _as2d { my ($self, $code) = @_; my $c = $self->{config};
    local $self->{config} = { %$c, pool_size => [ 1, $c->{pool_size} ], strides => [ 1, $c->{strides} ] }; $code->() }
sub output_shape {
    my ($self, $in) = @_;
    $self->_need_seq($in);
    my $o = $self->_as2d(sub { $self->SUPER::output_shape([ 1, @$in ]) });
    return [ @{$o}[1, 2] ];
}
sub emit { my ($self, @a) = @_; $self->_as2d(sub { $self->SUPER::emit(@a) }) }

package AI::Telar::Peras::Layers::AveragePooling1D;     # el relleno no cuenta en el promedio (como Keras)
our @ISA = ('AI::Telar::Peras::Layers::MaxPooling1D');
sub _mode { 'avg' }

package AI::Telar::Peras::Layers::GlobalAveragePooling1D;   # (L, C) -> (C)
our @ISA = ('AI::Telar::Peras::Layers::GlobalAveragePooling2D');
sub output_shape { my ($self, $in) = @_; $self->_need_seq($in); [ $in->[1] ] }

package AI::Telar::Peras::Layers::GlobalMaxPooling1D;
our @ISA = ('AI::Telar::Peras::Layers::GlobalAveragePooling1D');
sub _mode { 'max' }

# =====================================================================
package AI::Telar::Peras::Layers::Dense;
# y = activation(x·W + b) sobre el último eje (como Keras). Por dentro: FullyConnected = conv 1x1 en GPU.
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate {
    my $c = $_[0]{config};
    die "Dense: units requerido\n" unless $c->{units} && $c->{units} =~ /^\d+$/;
    $c->{use_bias} //= 1;
}
sub output_shape { my ($self, $in) = @_; $self->{_din} = $in->[-1]; [ @{$in}[0..$#$in-1], $self->{config}{units} ] }
sub param_count  { my $c = $_[0]{config}; $_[0]{_din} * $c->{units} + ($c->{use_bias} ? $c->{units} : 0) }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name;
    my $sym = $DSL->FullyConnected($syms->[0], name => $nm, num_hidden => $c->{units}, flatten => 0,
        weight => $self->name . '_W', bias => $self->name . '_b', ($c->{use_bias} ? () : (no_bias => 1)));
    return $self->_act($DSL, $sym, $nm);
}

# =====================================================================
package AI::Telar::Peras::Layers::MaxPooling2D;
# pool_size => 2 (o [kh,kw]), strides => pool_size, padding => 'valid' | 'same' (como Keras)
our @ISA = ('AI::Telar::Peras::Layer');
sub _mode { 'max' }
sub _validate {
    my $c = $_[0]{config};
    $c->{pool_size} //= 2; $c->{strides} //= $c->{pool_size}; $c->{padding} //= 'valid';
    die ref($_[0]) =~ s/.*:://r . ": padding debe ser 'valid' o 'same'\n" unless $c->{padding} =~ /^(valid|same)$/i;
}
sub output_shape {
    my ($self, $in) = @_;
    $self->_need_image($in);
    require AI::Telar::Backward;
    my $c = $self->{config};
    my ($Ho, $Wo) = AI::Telar::Backward::pool_geom(uc $c->{padding}, $in->[0], $in->[1],
        @{ AI::Telar::Peras::Layer::_pair($c->{pool_size}) }, @{ AI::Telar::Peras::Layer::_pair($c->{strides}) });
    die $self->name . ": la salida queda vacía (${Ho}x$Wo)\n" if $Ho < 1 || $Wo < 1;
    return [ $Ho, $Wo, $in->[2] ];
}
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config};
    $DSL->Pooling($syms->[0], name => $self->_node_name, pool_type => $self->_mode,
        kernel => AI::Telar::Peras::Layer::_pair($c->{pool_size}), stride => AI::Telar::Peras::Layer::_pair($c->{strides}),
        pad => uc $c->{padding});
}

package AI::Telar::Peras::Layers::AveragePooling2D;     # el relleno no cuenta en el promedio (como Keras)
our @ISA = ('AI::Telar::Peras::Layers::MaxPooling2D');
sub _mode { 'avg' }

# =====================================================================
package AI::Telar::Peras::Layers::GlobalAveragePooling2D;   # (H, W, C) -> (C)
our @ISA = ('AI::Telar::Peras::Layer');
sub _mode { 'avg' }
sub output_shape { my ($self, $in) = @_; $self->_need_image($in); [ $in->[2] ] }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    $DSL->Pooling($syms->[0], name => $self->_node_name, pool_type => $self->_mode, global_pool => 1) }

package AI::Telar::Peras::Layers::GlobalMaxPooling2D;
our @ISA = ('AI::Telar::Peras::Layers::GlobalAveragePooling2D');
sub _mode { 'max' }

# =====================================================================
package AI::Telar::Peras::Layers::Dropout;
# rate: fracción que se apaga en entrenamiento (escala 1/(1-rate)); en predict/evaluate es la identidad
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $r = $_[0]{config}{rate}; die "Dropout: rate en [0, 1) requerido\n" unless defined $r && $r >= 0 && $r < 1 }
sub output_shape { [ @{ $_[1] } ] }
sub emit { my ($self, $DSL, $G, $syms) = @_; $DSL->Dropout($syms->[0], name => $self->_node_name, p => $self->{config}{rate}) }

# =====================================================================
package AI::Telar::Peras::Layers::Flatten;
our @ISA = ('AI::Telar::Peras::Layer');
sub output_shape { my ($self, $in) = @_; my $n = 1; $n *= $_ for @$in; [ $n ] }
sub emit { my ($self, $DSL, $G, $syms) = @_; $DSL->Flatten($syms->[0], name => $self->_node_name) }

# =====================================================================
package AI::Telar::Peras::Layers::Reshape;
# target_shape sin el batch: (D) o (H, W, C); admite un -1
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $t = $_[0]{config}{target_shape};
    die "Reshape: target_shape debe ser [D], [L, C] o [H, W, C]\n" unless ref($t) eq 'ARRAY' && @$t >= 1 && @$t <= 3 }
sub output_shape {
    my ($self, $in) = @_;
    my $n = 1; $n *= $_ for @$in;
    my @t = @{ $self->{config}{target_shape} };
    my @neg = grep { $t[$_] == -1 } 0..$#t;
    die "Reshape: a lo más un -1\n" if @neg > 1;
    if (@neg) { my $k = 1; $k *= $_ for grep { $_ != -1 } @t; die "Reshape: $n no es divisible por $k\n" if $n % $k; $t[$neg[0]] = $n / $k }
    my $m = 1; $m *= $_ for @t;
    die $self->name . ": (" . join(', ', @$in) . ") tiene $n elementos y (" . join(', ', @t) . ") tiene $m\n" unless $m == $n;
    return \@t;
}
sub emit { my ($self, $DSL, $G, $syms) = @_;
    my $out = $self->output_shape([ @{ AI::Telar::DSL::_shape_of($syms->[0]) }[1..3] ]);
    $DSL->Reshape($syms->[0], name => $self->_node_name, shape => AI::Telar::Peras::Layer::_hwc($out)) }

# =====================================================================
package AI::Telar::Peras::Layers::BatchNormalization;
# por canal (último eje) sobre el batch y el espacio; momentum => 0.99, epsilon => 1e-3 (como Keras).
# Parámetros: gamma, beta (entrenables) + moving_mean, moving_var (no entrenables) = 4·C
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $c = $_[0]{config}; $c->{momentum} //= 0.99; $c->{epsilon} //= 1e-3;
    die "BatchNormalization: momentum en [0, 1)\n" unless $c->{momentum} >= 0 && $c->{momentum} < 1 }
sub output_shape { $_[0]{_c} = $_[1][-1]; [ @{ $_[1] } ] }
sub param_count  { 4 * $_[0]{_c} }
sub emit { my ($self, $DSL, $G, $syms) = @_; my $nm = $self->name;
    $DSL->BatchNorm($syms->[0], name => $self->_node_name, eps => $self->{config}{epsilon}, momentum => $self->{config}{momentum},
                    gamma => "${nm}_gamma", beta => "${nm}_beta", moving_mean => "${nm}_moving_mean", moving_var => "${nm}_moving_var") }

# =====================================================================
package AI::Telar::Peras::Layers::InstanceNormalization;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { $_[0]{config}{epsilon} //= 1e-3 }
sub output_shape { $_[0]->_need_image($_[1]); $_[0]{_c} = $_[1][2]; [ @{ $_[1] } ] }
sub param_count { 2 * $_[0]{_c} }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    $DSL->InstanceNorm($syms->[0], name => $self->_node_name, eps => $self->{config}{epsilon},
                       gamma => $self->name . '_gamma', beta => $self->name . '_beta') }

# =====================================================================
package AI::Telar::Peras::Layers::Activation;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $a = $_[0]{config}{activation} // die "Activation: activation requerido\n";
    die "Activation: '$a' no soportada (relu | relu6 | sigmoid | tanh | softmax | gelu)\n" unless $a =~ /^(relu|relu6|sigmoid|tanh|softmax|gelu)$/ }
sub output_shape { [ @{ $_[1] } ] }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    $DSL->Activation($syms->[0], name => $self->_node_name, act_type => $self->{config}{activation}) }

package AI::Telar::Peras::Layers::ReLU;
our @ISA = ('AI::Telar::Peras::Layers::Activation');
sub _validate { $_[0]{config}{activation} = 'relu' }

package AI::Telar::Peras::Layers::Softmax;          # por el último eje (axis => -1)
our @ISA = ('AI::Telar::Peras::Layers::Activation');
sub _validate { $_[0]{config}{activation} = 'softmax' }

# =====================================================================
# Capas para transformers (2026-12-08), como Keras. Una secuencia (L, D) es por dentro [N, 1, L, D].

# Embedding(input_dim, output_dim): ids enteros (L) -> vectores (L, output_dim)
package AI::Telar::Peras::Layers::Embedding;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $c = $_[0]{config};
    die "Embedding: input_dim y output_dim requeridos\n" unless $c->{input_dim} && $c->{output_dim} }
sub output_shape { my ($self, $in) = @_;
    die $self->name . ": se espera una secuencia de ids (L), llegó (" . join(', ', @$in) . ")\n" unless @$in == 1;
    [ $in->[0], $self->{config}{output_dim} ] }
sub param_count { $_[0]{config}{input_dim} * $_[0]{config}{output_dim} }
sub emit { my ($self, $DSL, $G, $syms) = @_; my $c = $self->{config};
    $DSL->Embedding($syms->[0], name => $self->_node_name, input_dim => $c->{input_dim}, output_dim => $c->{output_dim},
                    weight => $self->name . '_W') }

# PositionEmbedding(sequence_length): como keras_hub.layers.PositionEmbedding; entrada (L, D) -> embedding de las
# posiciones 0..L-1, (L, D), que se suma a la entrada con Add
package AI::Telar::Peras::Layers::PositionEmbedding;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { die "PositionEmbedding: sequence_length requerido\n" unless $_[0]{config}{sequence_length} }
sub output_shape { my ($self, $in) = @_; $self->_need_seq($in);
    die $self->name . ": la secuencia ($in->[0]) es más larga que sequence_length\n" if $in->[0] > $self->{config}{sequence_length};
    $self->{_d} = $in->[1]; [ @$in ] }
sub param_count { $_[0]{config}{sequence_length} * $_[0]{_d} }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    my $s = AI::Telar::DSL::_shape_of($syms->[0]);
    $DSL->Embedding($syms->[0], name => $self->_node_name, input_dim => $self->{config}{sequence_length}, output_dim => $s->[3],
                    length => $s->[2], positions => 1, weight => $self->name . '_W') }

# LayerNormalization(epsilon => 1e-3): normaliza el último eje, con gamma y beta
package AI::Telar::Peras::Layers::LayerNormalization;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { $_[0]{config}{epsilon} //= 1e-3 }
sub output_shape { my ($self, $in) = @_; $self->{_d} = $in->[-1]; [ @$in ] }
sub param_count { 2 * $_[0]{_d} }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    $DSL->LayerNorm($syms->[0], name => $self->_node_name, eps => $self->{config}{epsilon},
                    gamma => $self->name . '_gamma', beta => $self->name . '_beta') }

# MultiHeadAttention(num_heads, key_dim, value_dim => key_dim, dropout => 0, use_bias => 1, output_shape => dim de query,
#                    use_causal_mask => 0)   (en Keras use_causal_mask va en la llamada; aquí es una opción de la capa)
# Llamada: mha->($query, $value [, $key]) o ->([$query, $value]); autoatención: ->($x, $x). Como Keras:
#   Q = query·Wq, K = key·Wk, V = value·Wv (h cabezas), A = softmax(Q·Kᵀ / sqrt(key_dim)), salida = concat(A·V)·Wo
package AI::Telar::Peras::Layers::MultiHeadAttention;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $c = $_[0]{config};
    die "MultiHeadAttention: num_heads y key_dim requeridos\n" unless $c->{num_heads} && $c->{key_dim};
    $c->{value_dim} //= $c->{key_dim}; $c->{dropout} //= 0; $c->{use_bias} //= 1; $c->{use_causal_mask} = $c->{use_causal_mask} ? 1 : 0;
    die "MultiHeadAttention: dropout en [0, 1)\n" unless $c->{dropout} >= 0 && $c->{dropout} < 1 }
sub output_shape { my ($self, $q, $v, $k) = @_;
    die $self->name . ": se esperan query y value (y opcionalmente key)\n" unless $q && $v;
    $k //= $v;
    for ($q, $v, $k) { $self->_need_seq($_) }
    die $self->name . ": key y value deben tener el mismo largo\n" unless $k->[0] == $v->[0];
    @{$self}{qw(_dq _dk _dv)} = ($q->[1], $k->[1], $v->[1]);
    [ $q->[0], $self->{config}{output_shape} // $q->[1] ] }
sub param_count { my $s = $_[0]; my $c = $s->{config}; my ($h, $dk, $dv) = @{$c}{qw(num_heads key_dim value_dim)};
    my $do = $c->{output_shape} // $s->{_dq}; my $b = $c->{use_bias} ? 1 : 0;
    ($s->{_dq} + $b) * $h * $dk + ($s->{_dk} + $b) * $h * $dk + ($s->{_dv} + $b) * $h * $dv + $h * $dv * $do + $b * $do }
sub emit {
    my ($self, $DSL, $G, $syms) = @_;
    my $c = $self->{config}; my $nm = $self->_node_name; my $w = $self->name;
    my ($h, $dk, $dv) = @{$c}{qw(num_heads key_dim value_dim)};
    my ($q, $v, $k) = @$syms; $k //= $v;
    my @nb = $c->{use_bias} ? () : (no_bias => 1);
    my $proj = sub { my ($x, $tag, $d) = @_;                       # [N,1,L,D] -> [N,h,L,d]
        my $L = AI::Telar::DSL::_shape_of($x)->[2];
        my $y = $DSL->FullyConnected($x, name => "${nm}_$tag", num_hidden => $h * $d, flatten => 0,
                                     weight => "${w}_${tag}_W", bias => "${w}_${tag}_b", @nb);
        $y = $DSL->Reshape($y, name => "${nm}_${tag}_heads", shape => [ $L, $h, $d ]);
        $DSL->Permute($y, name => "${nm}_${tag}_perm", perm => [ 0, 2, 1, 3 ]) };
    my ($Q, $K, $V) = ($proj->($q, 'query', $dk), $proj->($k, 'key', $dk), $proj->($v, 'value', $dv));
    my $S = $DSL->BatchMatMul($Q, $K, name => "${nm}_scores", transpose_b => 1, alpha => 1 / sqrt($dk),
                              ($c->{use_causal_mask} ? (causal => 1) : ()));
    my $A = $DSL->Activation($S, name => "${nm}_softmax", act_type => 'softmax');
    $A = $DSL->Dropout($A, name => "${nm}_dropout", p => $c->{dropout}) if $c->{dropout} > 0;
    my $O = $DSL->BatchMatMul($A, $V, name => "${nm}_context");                  # [N,h,Lq,dv]
    my $Lq = AI::Telar::DSL::_shape_of($O)->[2];
    $O = $DSL->Permute($O, name => "${nm}_merge_perm", perm => [ 0, 2, 1, 3 ]);    # [N,Lq,h,dv]
    $O = $DSL->Reshape($O, name => "${nm}_merge", shape => [ 1, $Lq, $h * $dv ]);
    return $DSL->FullyConnected($O, name => "${nm}_attention_output", num_hidden => $c->{output_shape} // $self->{_dq},
                                flatten => 0, weight => "${w}_attention_output_W", bias => "${w}_attention_output_b", @nb);
}

# =====================================================================
# Capas recurrentes (2026-12-08), como Keras: LSTM(units), GRU(units) (reset_after), Bidirectional(capa)
# Secuencia (L, C) -> (L, units) con return_sequences => 1, o el último estado (units).
package AI::Telar::Peras::Layers::LSTM;
our @ISA = ('AI::Telar::Peras::Layer');
sub _cell { 'lstm' }
sub _gates { 4 }
sub _validate { my $c = $_[0]{config};
    die ref($_[0]) =~ s/.*:://r . ": units requerido\n" unless $c->{units} && $c->{units} =~ /^\d+$/;
    $c->{return_sequences} = $c->{return_sequences} ? 1 : 0;
    return unless $_[0]->_cell eq 'gru';
    $c->{reset_after} //= 1;
    die "GRU: solo reset_after => 1 (el valor por defecto de Keras)\n" unless $c->{reset_after} }
sub output_shape { my ($self, $in) = @_; $self->_need_seq($in); $self->{_cin} = $in->[1];
    $self->{config}{return_sequences} ? [ $in->[0], $self->{config}{units} ] : [ $self->{config}{units} ] }
sub param_count { my $s = $_[0]; my $H = $s->{config}{units}; my $G = $s->_gates;
    $G * ($s->{_cin} * $H + $H * $H + $H) + ($s->_cell eq 'gru' ? $G * $H : 0) }
sub _emit_rnn { my ($self, $DSL, $x, $prefix, $reverse) = @_;
    $DSL->RNN($x, name => $prefix, cell => $self->_cell, units => $self->{config}{units},
              return_sequences => $self->{config}{return_sequences}, reverse => $reverse,
              kernel => "${prefix}_kernel", recurrent_kernel => "${prefix}_recurrent_kernel", bias => "${prefix}_bias") }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    my $nm = $self->_node_name;
    $DSL->RNN($syms->[0], name => $nm, cell => $self->_cell, units => $self->{config}{units},
              return_sequences => $self->{config}{return_sequences},
              kernel => $self->name . '_kernel', recurrent_kernel => $self->name . '_recurrent_kernel', bias => $self->name . '_bias') }

package AI::Telar::Peras::Layers::GRU;
our @ISA = ('AI::Telar::Peras::Layers::LSTM');
sub _cell { 'gru' }
sub _gates { 3 }

# Bidirectional(capa, merge_mode => 'concat'): la capa recurrente en los dos sentidos; la mitad hacia atrás deja cada
# salida en su posición original (como Keras) y se concatenan por el último eje
package AI::Telar::Peras::Layers::Bidirectional;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate {
    my $self = shift; my $c = $self->{config};
    my $l = $c->{layer} or die "Bidirectional: falta la capa recurrente\n";
    if (Scalar::Util::blessed($l)) {
        die "Bidirectional: se espera LSTM o GRU\n" unless $l->isa('AI::Telar::Peras::Layers::LSTM');
        $self->{_inner} = $l;
        $c->{layer} = { class => $l->class_name, config => $l->config };
    } else {
        my $cls = "AI::Telar::Peras::Layers::$l->{class}";
        $self->{_inner} = $cls->new(%{ $l->{config} });
    }
    $c->{merge_mode} //= 'concat';
    die "Bidirectional: por ahora solo merge_mode => 'concat'\n" unless $c->{merge_mode} eq 'concat';
}
sub output_shape { my ($self, $in) = @_; my $o = $self->{_inner}->output_shape($in); $o->[-1] *= 2; $o }
sub param_count { 2 * $_[0]{_inner}->param_count }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    my $nm = $self->_node_name; my $w = $self->name; my $in = $self->{_inner};
    my $f = $in->_emit_rnn($DSL, $syms->[0], "${w}_forward", 0);
    my $b = $in->_emit_rnn($DSL, $syms->[0], "${w}_backward", 1);
    $DSL->ConcatCh($f, $b, name => $nm) }

# =====================================================================
package AI::Telar::Peras::Layers::Add;
our @ISA = ('AI::Telar::Peras::Layer');
sub output_shape { my ($self, @s) = @_;
    die "Add: se esperan 2 tensores\n" unless @s == 2;
    die "Add: formas distintas [@{$s[0]}] y [@{$s[1]}]\n" unless "@{$s[0]}" eq "@{$s[1]}";
    [ @{ $s[0] } ] }
sub emit { my ($self, $DSL, $G, $syms) = @_; $DSL->ElemwiseAdd($syms->[0], $syms->[1], name => $self->_node_name) }

# =====================================================================
package AI::Telar::Peras::Layers::Concatenate;
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $ax = $_[0]{config}{axis} //= -1; die "Concatenate: solo axis => -1 (canales)\n" unless $ax == -1 || $ax == 3 }
sub output_shape { my ($self, @s) = @_;
    die "Concatenate: se esperan 2 tensores\n" unless @s == 2;
    my ($a, $b) = @s;
    die "Concatenate: formas incompatibles [@$a] y [@$b]\n"
        unless @$a == @$b && "@{$a}[0..$#$a-1]" eq "@{$b}[0..$#$b-1]";
    [ @{$a}[0..$#$a-1], $a->[-1] + $b->[-1] ] }
sub emit { my ($self, $DSL, $G, $syms) = @_; $DSL->Concat($syms->[0], $syms->[1], name => $self->_node_name, axis => 3) }

# =====================================================================
package AI::Telar::Peras::Layers::UpSampling2D;
# vecino más cercano (Keras: UpSampling2D(size=2, interpolation='nearest')); por ahora solo size 2
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { my $c = $_[0]{config};
    $c->{size} = AI::Telar::Peras::Layer::_pair($c->{size} // 2);
    die "UpSampling2D: por ahora solo size => 2 (llegó [@{ $c->{size} }])\n" unless "@{ $c->{size} }" eq '2 2';
    $c->{interpolation} //= 'nearest';
    die "UpSampling2D: solo interpolation => 'nearest'\n" unless $c->{interpolation} eq 'nearest' }
sub output_shape { my ($self, $in) = @_; $self->_need_image($in); [ 2 * $in->[0], 2 * $in->[1], $in->[2] ] }
sub emit { my ($self, $DSL, $G, $syms) = @_; $DSL->UpSampling2x($syms->[0], name => $self->_node_name) }

# =====================================================================
package AI::Telar::Peras::Layers::ZeroPadding2D;
# padding como en Keras: p (los cuatro lados), [ph, pw] (simétrico) o [[top, bottom], [left, right]]
our @ISA = ('AI::Telar::Peras::Layer');
sub _key { 'padding' }
sub _validate { my ($self) = @_; my $k = $self->_key; my $c = $self->{config};
    my $v = $c->{$k} // ($k eq 'padding' ? 1 : 0);
    my $tblr = !ref($v) ? [ [ $v, $v ], [ $v, $v ] ]
             : (@$v == 2 && !ref($v->[0]) && !ref($v->[1])) ? [ [ $v->[0], $v->[0] ], [ $v->[1], $v->[1] ] ]
             : (@$v == 2 && ref($v->[0]) eq 'ARRAY' && ref($v->[1]) eq 'ARRAY' && @{ $v->[0] } == 2 && @{ $v->[1] } == 2) ? [ [ @{ $v->[0] } ], [ @{ $v->[1] } ] ]
             : die ref($self) =~ s/.*:://r . ": $k debe ser n, [nh, nw] o [[arriba, abajo], [izquierda, derecha]]\n";
    for (map { @$_ } @$tblr) { die ref($self) =~ s/.*:://r . ": $k debe ser entero >= 0\n" unless /^\d+$/ }
    $c->{$k} = $tblr }
sub _sign { -1 }                                            # relleno: la ventana empieza antes de la imagen
sub output_shape { my ($self, $in) = @_; $self->_need_image($in);
    my ($v, $s) = ($self->{config}{ $self->_key }, -$self->_sign);
    my ($h, $w) = ($in->[0] + $s * ($v->[0][0] + $v->[0][1]), $in->[1] + $s * ($v->[1][0] + $v->[1][1]));
    die $self->name . ": la salida queda vacía (${h}x$w)\n" unless $h >= 1 && $w >= 1;
    [ $h, $w, $in->[2] ] }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    my $v = $self->{config}{ $self->_key };
    my $o = $self->output_shape([ @{ AI::Telar::DSL::_shape_of($syms->[0]) }[1..3] ]);   # Concat no adjunta la forma
    $DSL->PadCrop2D($syms->[0], name => $self->_node_name, top => $self->_sign * $v->[0][0], left => $self->_sign * $v->[1][0],
                    OH => $o->[0], OW => $o->[1]) }

# =====================================================================
package AI::Telar::Peras::Layers::Cropping2D;
# cropping como en Keras: n, [nh, nw] o [[top, bottom], [left, right]]
our @ISA = ('AI::Telar::Peras::Layers::ZeroPadding2D');
sub _key  { 'cropping' }
sub _sign { 1 }                                             # recorte: la ventana empieza dentro de la imagen

# =====================================================================
package AI::Telar::Peras::Layers::UnitNormalization;
# x / sqrt(Σ_canales x² + epsilon)   (Keras: UnitNormalization(axis=-1))
our @ISA = ('AI::Telar::Peras::Layer');
sub _validate { $_[0]{config}{epsilon} //= 1e-8 }
sub output_shape { [ @{ $_[1] } ] }
sub emit { my ($self, $DSL, $G, $syms) = @_;
    $DSL->L2NormChannels($syms->[0], name => $self->_node_name, eps => $self->{config}{epsilon}) }

1;
