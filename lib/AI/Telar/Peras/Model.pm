package AI::Telar::Peras::Model;
# Model al estilo Keras: Model(inputs => $in, outputs => $out), compile, fit, evaluate, predict,
# summary, save / load_model. Por dentro arma el grafo con el DSL y entrena con Module::fit.
# Datos: PDL; por defecto data_format => 'channels_first' = dims (N, C, H, W) (como MXNet e InterfDataLoaderMF);
#        'channels_last' = dims PDL (C, W, H, N) (el arreglo NHWC de Keras/numpy, mismo orden en memoria).
use strict;
use warnings;
use Scalar::Util qw(blessed);
use JSON::PP ();
use PDL;
use AI::Telar;
use AI::Telar::Peras::Layers;

sub new {
    my ($class, %a) = @_;
    my $in  = $a{inputs}  // die "Model: inputs requerido\n";
    my $out = $a{outputs} // die "Model: outputs requerido\n";
    $in  = [$in]  unless ref($in)  eq 'ARRAY';
    $out = [$out] unless ref($out) eq 'ARRAY';
    die "Model: por ahora una entrada y una salida\n" unless @$in == 1 && @$out == 1;
    my $self = bless { name => $a{name} // 'model', inputs => $in, outputs => $out }, $class;
    $self->{topo} = $self->_topo;
    my %ok = map { $_->{id} => 1 } @{ $self->{topo} };
    die "Model: la salida no depende de la entrada indicada\n" unless grep { $_->{id} == $in->[0]{id} } @{ $self->{topo} };
    return $self;
}

# tensores en orden topológico (entrada primero)
sub _topo {
    my ($self) = @_;
    my (%seen, @order);
    my $visit; $visit = sub { my $t = shift; return if $seen{$t->{id}}++; $visit->($_) for @{ $t->inputs }; push @order, $t };
    $visit->($_) for @{ $self->{outputs} };
    return \@order;
}
sub layers { my ($self) = @_; my (%s, @l); for (@{ $self->{topo} }) { push @l, $_->layer unless $s{ $_->layer->name }++ } \@l }

# ---- construir el grafo / Module para un tamaño de batch ----
sub _build {
    my ($self, $bs) = @_;
    return $self->{module} if $self->{module} && $self->{batch_size} == $bs;
    my $old = $self->{module};
    $_->{calls} = 0 for @{ $self->layers };
    my $G   = AI::Telar::Graph->new;
    my $DSL = AI::Telar::DSL->new($G);
    my %sym;
    for my $t (@{ $self->{topo} }) {
        $sym{ $t->{id} } = $t->layer->emit($DSL, $G, [ map { $sym{ $_->{id} } } @{ $t->inputs } ], $bs);
    }
    my $in = $self->{inputs}[0];
    my $m = AI::Telar::Module->new(graph => $G, context => AI::Telar->context,
                                       outputs => [ $sym{ $self->{outputs}[0]{id} } ]);
    $m->bind(data_shapes => [[ $in->layer->name, [ $bs, @{ AI::Telar::Peras::Layer::_hwc($in->shape) } ] ]], for_training => 1);
    if ($old) {                                                     # otro batch: se conservan los pesos
        for my $p (keys %{ $old->{params} }) { $m->set_param($p, $old->{params}{$p}->to_array_flat) if $m->{params}{$p} }
    }
    @{$self}{qw(module batch_size)} = ($m, $bs);
    return $m;
}
sub module { $_[0]{module} }

# ---- datos ----
sub _nchw {
    my ($self, $p, $fmt, $what, %o) = @_;   # lazy => 1: devuelve la vista sin copiar (predict copia una sola vez)
    return undef unless defined $p;
    die "$what: se espera un PDL 4D (imágenes), 3D (secuencias), 2D (vectores) o 1D (clases)\n"
        unless blessed($p) && $p->isa('PDL') && $p->ndims >= 1 && $p->ndims <= 4;
    return $p->float->dummy(1, 1)->dummy(2, 1)->dummy(3, 1)->sever if $p->ndims == 1;   # clases (N) -> (N,1,1,1)
    $fmt //= 'channels_first';
    die "data_format debe ser 'channels_first' o 'channels_last'\n" unless $fmt =~ /^channels_(first|last)$/;
    if ($p->ndims == 3) {                                           # secuencias: (N,L,C) [(C,L,N) en channels_last]
        $p = $p->reorder(2, 1, 0) if $fmt eq 'channels_last';
        my $v = $p->reorder(0, 2, 1)->dummy(2, 1)->float;            # -> (N, C, 1, L) = NHWC [N,1,L,C]
        return $o{lazy} ? $v : $v->sever;
    }
    if ($p->ndims == 2) {                                           # vectores: (N,D) [(D,N) en channels_last]
        $p = $p->reorder(1, 0) if $fmt eq 'channels_last';
        my $v = $p->dummy(2, 1)->dummy(3, 1);                        # -> (N, D, 1, 1) = NHWC [N,1,1,D]
        return $o{lazy} ? $v : $v->sever;
    }
    return $p if $fmt eq 'channels_first';
    return $p->reorder(3, 0, 2, 1);                                 # (C,W,H,N) -> (N,C,H,W)
}

# ---- compile ----
sub compile {
    my ($self, %a) = @_;
    my $opt = $a{optimizer} // 'adam';
    $opt = AI::Telar::Peras::Optimizer->new(type => lc $opt) unless blessed($opt);
    my $loss = $a{loss} // 'mse';
    $loss = AI::Telar::Peras::Loss->new(type => lc $loss) unless blessed($loss);
    $loss->{type} = { mean_squared_error => 'mse', mean_absolute_error => 'mae' }->{ $loss->{type} } // $loss->{type};   # nombres largos de Keras
    die "compile: loss '$loss->{type}' no soportada (mse | mae | huber | masked_mse | binary_crossentropy | sparse_categorical_crossentropy | categorical_crossentropy)\n"
        unless $loss->{type} =~ /^(mse|mae|huber|masked_mse|binary_crossentropy|sparse_categorical_crossentropy|categorical_crossentropy)$/;
    my $ce = $loss->{type} =~ /categorical_crossentropy$/;
    my @met = map { my $m = lc; $m eq 'acc' ? 'accuracy' : $m } @{ $a{metrics} // [] };
    for (@met) {
        die "compile: métrica '$_' no soportada (mse | mae | accuracy)\n" unless /^(mse|mae|accuracy)$/;
        die "compile: 'accuracy' requiere una pérdida de entropía cruzada\n" if $_ eq 'accuracy' && !$ce;
        die "compile: '$_' no aplica con entropía cruzada (usa 'accuracy')\n" if $_ ne 'accuracy' && $ce;
    }
    @{$self}{qw(optimizer loss metrics)} = ($opt, $loss, \@met);
    delete $self->{_opt_applied};
    return $self;
}

sub _apply_optimizer {
    my ($self, $m) = @_;
    return if $self->{_opt_applied} && $m->{_opt};
    my $o = $self->{optimizer};
    $m->init_optimizer(optimizer => $o->{type}, lr => $o->{learning_rate}, weight_decay => $o->{weight_decay},
                       beta1 => $o->{beta_1}, beta2 => $o->{beta_2}, eps => $o->{epsilon});
    $self->{_opt_applied} = 1;
}

# ---- fit ----
sub _is_iter { my ($p) = @_; blessed($p) && !$p->isa('PDL') && $p->can('next_batch') && $p->can('reset') }

# fit($x, $y, %a) con PDLs, o fit($iter, %a) con un iterador (PDLIter, TileIter, ...), como Keras fit(dataset)
sub fit {
    my ($self, $x, @r) = @_;
    die "fit: llama compile antes\n" unless $self->{loss};
    my $iter = _is_iter($x) ? $x : undef;
    shift @r if $iter && @r % 2;                                       # fit($iter, undef, ...)
    my ($y, %a) = $iter ? (undef, @r) : @r;
    my $fmt = $a{data_format};
    my ($sw, $bs);
    if ($iter) {
        die "fit: con un iterador, augment va en el iterador\n" if $a{augment};
        die "fit: con un iterador, sample_weight va en el iterador (mask)\n" if defined $a{sample_weight};
        die "fit: con un iterador no se usa validation_split (pasa validation_data)\n" if $a{validation_split};
        $bs = $iter->can('batch_size') ? $iter->batch_size : ($a{batch_size} // 32);
        die "fit: batch_size $a{batch_size} distinto del iterador ($bs)\n" if defined $a{batch_size} && $a{batch_size} != $bs;
    } else {
        ($x, $y) = map { $self->_nchw($_, $fmt, 'fit', lazy => 1) } ($x, $y);   # PDLIter hace la única copia
        $sw = $self->_nchw($a{sample_weight}, $fmt, 'fit: sample_weight', lazy => 1);
        $bs = $a{batch_size} // 32;
    }
    my ($xv, $yv, $swv, $val_iter);
    if (_is_iter($a{validation_data})) {
        $val_iter = $a{validation_data};
        die "fit: validation_data tiene batch_size " . $val_iter->batch_size . " y el entrenamiento $bs\n"
            if $val_iter->can('batch_size') && $val_iter->batch_size != $bs;
    } elsif (my $vd = $a{validation_data}) {
        ($xv, $yv, $swv) = map { $self->_nchw($_, $fmt, 'validation_data', lazy => 1) } @$vd;
    } elsif (my $vs = $a{validation_split}) {                       # como Keras: las últimas muestras
        my $n = ($x->dims)[0]; my $nv = int($n * $vs); my $nt = $n - $nv;
        die "fit: validation_split deja $nt muestras de entrenamiento\n" if $nt < $bs;
        my $cut = sub { my $p = shift; defined $p ? ($p->slice("0:" . ($nt-1) . ",:,:,:")->sever, $p->slice("$nt:" . ($n-1) . ",:,:,:")->sever) : () };
        my ($sw_t, $sw_v);
        ($x, $xv) = $cut->($x); ($y, $yv) = $cut->($y); ($sw_t, $sw_v) = $cut->($sw) if defined $sw;
        ($sw, $swv) = ($sw_t, $sw_v);
    }
    my $m = $self->_build($bs);
    $self->_apply_optimizer($m);
    my $train = $iter // AI::Telar::Data::PDLIter->new(data => $x, label => $y, (defined $sw ? (mask => $sw) : ()),
                                                  batch_size => $bs, shuffle => ($a{shuffle} // 1),
                                                  augment => (defined $a{augment} ? do { require AI::Telar::Peras::Augment;
                                                                                         AI::Telar::Peras::Augment::compose($a{augment}) } : undef));
    my $val = $val_iter // (defined $xv ? AI::Telar::Data::PDLIter->new(data => $xv, label => $yv, (defined $swv ? (mask => $swv) : ()),
                                                              batch_size => $bs, last_batch => 'keep') : undef);
    my @cbs = @{ $a{callbacks} // [] };
    my ($es) = grep { $_->isa('AI::Telar::Peras::Callback::EarlyStopping') } @cbs;
    $_->on_train_begin($self) for grep { $_->can('on_train_begin') } @cbs;
    my $L = $self->{loss};
    my $hist = $m->fit(
        train_data => $train, ($val ? (eval_data => $val) : ()),
        num_epoch  => $a{epochs} // 1,
        loss       => $L->{type}, loss_params => { grad_beta => $L->{grad_beta}, from_logits => $L->{from_logits}, delta => $L->{delta} },
        eval_metric => $self->{metrics},
        ($es ? (early_stopping => { monitor => $es->{monitor}, patience => $es->{patience}, mode => $es->{mode} }) : ()),
        epoch_begin_callback => sub { my ($ep) = @_; $_->on_epoch_begin($ep, $self) for grep { $_->can('on_epoch_begin') } @cbs },
        epoch_end_callback => sub { my ($ep, $logs) = @_; $_->on_epoch_end($ep, $logs, $self) for grep { $_->can('on_epoch_end') } @cbs },
        verbose    => $a{verbose} // 1,
    );
    $_->on_train_end($self) for grep { $_->can('on_train_end') } @cbs;
    delete $hist->{best_epoch};
    return bless { history => $hist, epoch => [ 0 .. $#{ $hist->{loss} } ] }, 'AI::Telar::Peras::History';
}

# ---- evaluate ----
sub evaluate {
    my ($self, $x, $y, %a) = @_;
    die "evaluate: llama compile antes\n" unless $self->{loss};
    my $fmt = $a{data_format};
    ($x, $y) = map { $self->_nchw($_, $fmt, 'evaluate') } ($x, $y);
    my $sw = $self->_nchw($a{sample_weight}, $fmt, 'evaluate: sample_weight');
    my $bs = $a{batch_size} // $self->{batch_size} // 32;
    my $m  = $self->_build($bs);
    my $L  = $self->{loss};
    my $ce = $L->{type} =~ /categorical_crossentropy$/;
    my $want_acc = grep { $_ eq 'accuracy' } @{ $self->{metrics} };
    my $ctx = AI::Telar->context;
    my $T   = 'AI::Telar::Tensor';
    my $n   = ($x->dims)[0];
    # Todas las muestras cuentan: el último batch incompleto se rellena con ceros hasta $bs y el relleno
    # lleva peso 0 en la máscara de la pérdida. Cada batch se pondera por su denominador (suma de la
    # máscara), así el resultado es la media sobre las N muestras y no la media de las medias por batch.
    my (%sum, $D, %msum, $mcnt);
    for (my $i = 0; $i < $n; $i += $bs) {
        my $j = $i + $bs - 1; $j = $n - 1 if $j > $n - 1;
        my $k = $j - $i + 1;
        my $pad = sub {
            my $p = $_[0]->slice("$i:$j,:,:,:");
            ($k < $bs ? $p->glue(0, zeroes(float, $bs - $k, ($p->dims)[1 .. 3])) : $p)->float->sever;
        };
        my $valid = (sequence(long, $bs) < $k)->float;                     # (bs): 1 muestra real, 0 relleno
        my $xt = AI::Telar::Data::pdl_to_tensor($pad->($x), $ctx);
        my $yt = AI::Telar::Data::pdl_to_tensor($pad->($y), $ctx);
        if ($ce) {
            $m->forward({ $self->{inputs}[0]->layer->name => $xt }, is_train => 1, training => 0);
            my $out = $m->{_last_outputs}[0];
            my @zs  = @{ $out->shape };
            my $r = 1; $r *= $zs[$_] for 1 .. $#zs - 1;                       # filas de la pérdida por muestra
            my ($mask, $den);
            if (defined $sw) {
                my $w = $pad->($sw) * $valid;
                ($mask, $den) = (AI::Telar::Data::pdl_to_tensor($w->sever, $ctx), $w->sum->sclr);
            } elsif ($k < $bs) {
                ($mask, $den) = ($T->from_array([ (1) x ($k * $r), (0) x (($bs - $k) * $r) ], $ctx, [ $bs * $r, 1 ]), $k * $r);
            } else {
                $den = $bs * $r;                                                # sin máscara: media sobre las filas
            }
            my ($l, undef, $acc) = $m->softmax_ce_loss($out, $yt, $mask,
                                    sparse => ($L->{type} =~ /^sparse/ ? 1 : 0), from_logits => $L->{from_logits});
            delete $m->{_tape};
            $sum{loss} += $l * $den;
            $sum{accuracy} += $acc * $den if $want_acc;
            $D += $den;
            next;
        }
        my @s = @{ $yt->shape };                                               # [bs, H, W, C]
        my $per = $s[1] * $s[2];
        my ($mask, $sm);
        if (defined $sw && $L->{type} !~ /^(mse|mae|huber)$/) {                # la máscara pondera la salida
            my $w = $pad->($sw) * $valid;
            ($mask, $sm) = (AI::Telar::Data::pdl_to_tensor($w->sever, $ctx), $w->sum->sclr);
        } else {
            $mask = $T->from_array([ (1) x ($k * $per), (0) x (($bs - $k) * $per) ], $ctx, [ @s[0 .. 2], 1 ]);
            $sm   = $k * $per;
        }
        my ($P, $l);
        if ($L->{type} eq 'binary_crossentropy') {
            $P = $m->forward({ $self->{inputs}[0]->layer->name => $xt }, is_train => 1, training => 0);   # cinta: logits
            ($l) = $m->sigmoid_bce_loss($P, $yt, $mask, from_logits => $L->{from_logits});
            delete $m->{_tape};
        } elsif ($L->{type} eq 'mae' || $L->{type} eq 'huber') {
            $P = $m->forward({ $self->{inputs}[0]->layer->name => $xt });
            ($l) = $m->reg_loss($P, $yt, $mask, type => $L->{type}, delta => $L->{delta});
        } else {
            $P = $m->forward({ $self->{inputs}[0]->layer->name => $xt });
            ($l) = $m->mse_mask_loss($P, $yt, $mask, ($L->{grad_beta} ? (grad_beta => $L->{grad_beta}) : ()));
        }
        my $den = $s[3] * $sm;                                                  # el mismo denominador que la pérdida (C·Σm)
        $sum{loss} += $l * $den;
        $D += $den;
        if (@{ $self->{metrics} }) {
            my $d = (AI::Telar::tensor_to_pdl($P) - AI::Telar::tensor_to_pdl($yt))->slice('0:' . ($k - 1));
            $msum{mse} += ($d * $d)->sum->sclr;
            $msum{mae} += $d->abs->sum->sclr;
            $mcnt += $d->nelem;
        }
    }
    my %r = (loss => $sum{loss} / $D);
    $r{accuracy} = $sum{accuracy} / $D if exists $sum{accuracy};
    for (@{ $self->{metrics} }) { $r{$_} = $msum{$_ eq 'mse' ? 'mse' : 'mae'} / $mcnt if $mcnt }
    return \%r;
}

sub predict {
    my ($self, $x, %a) = @_;
    my $fmt = $a{data_format} // 'channels_first';
    $x = $self->_nchw($x, $fmt, 'predict', lazy => 1);
    my $m = $self->_build($a{batch_size} // $self->{batch_size} // 32);
    my $y = $m->predict($x);                                        # (N, C, H, W)
    if (@{ $self->{outputs}[0]->shape } == 1) {                     # salida vector: (N, D) [(D, N) en channels_last]
        $y = $y->slice(':,:,(0),(0)')->sever;
        return $fmt eq 'channels_last' ? $y->reorder(1, 0)->sever : $y;
    }
    if (@{ $self->{outputs}[0]->shape } == 2) {                     # salida secuencia: (N, L, C) [(C, L, N) en channels_last]
        $y = $y->slice(':,:,(0),:')->reorder(0, 2, 1)->sever;      # (N, C, 1, L) -> (N, L, C)
        return $fmt eq 'channels_last' ? $y->reorder(2, 1, 0)->sever : $y;
    }
    return $fmt eq 'channels_last' ? $y->reorder(1, 3, 2, 0)->sever : $y;
}

# ---- summary ----
sub _fmt_shape { '(None, ' . join(', ', @{ $_[0] }) . ')' }
sub summary {
    my ($self) = @_;
    my (%counted, $total, @rows);
    for my $t (@{ $self->{topo} }) {
        my $L = $t->layer;
        my $pc = $counted{ $L->name }++ ? 0 : $L->param_count;
        $total += $pc;
        push @rows, [ $L->name . ' (' . $L->class_name . ')', _fmt_shape($t->shape), $pc,
                      join(', ', map { $_->layer->name } @{ $t->inputs }) ];
    }
    my ($w1, $w2) = (12, 12);                                       # anchos según el contenido
    for (@rows) { $w1 = length $_->[0] if length $_->[0] > $w1; $w2 = length $_->[1] if length $_->[1] > $w2 }
    my $fmt  = "%-${w1}s  %-${w2}s  %10s   %s\n";
    # solo ASCII (estilo Keras clásico): se ve igual en la terminal y en IPerl/Jupyter
    my ($thin, $thick) = map { $_ x ($w1 + $w2 + 30) } '_', '=';
    printf "Model: \"%s\"\n%s\n", $self->{name}, $thin;
    printf $fmt, 'Layer (type)', 'Output Shape', 'Param #', 'Connected to';
    print "$thick\n";
    printf $fmt, @$_ for @rows;
    printf "%s\nTotal params: %d\n%s\n", $thick, $total, $thin;
    return $total;
}

# ---- resumen del grafo de bajo nivel (estilo AI::Telar::Graph) ----
sub summary_pretty {
    my ($self) = @_;
    return $self->_build($self->{batch_size} // 32)->{graph}->summary_pretty;
}

# ---- save / load_model: arquitectura (JSON) + pesos ----
sub save {
    my ($self, $path) = @_;
    my $m = $self->_build($self->{batch_size} // 32);
    my %idx; my $i = 0; $idx{ $_->{id} } = $i++ for @{ $self->{topo} };
    my %lay;
    for my $L (@{ $self->layers }) { $lay{ $L->name } = { class => $L->class_name, config => $L->config } }
    my $cfg = {
        format => 'Telar-Peras', version => 1, name => $self->{name}, batch_size => $self->{batch_size},
        layers => [ map { { name => $_->name, %{ $lay{ $_->name } } } } @{ $self->layers } ],
        nodes  => [ map { { layer => $_->layer->name, inputs => [ map { $idx{ $_->{id} } } @{ $_->inputs } ] } } @{ $self->{topo} } ],
        inputs => [ $idx{ $self->{inputs}[0]{id} } ], outputs => [ $idx{ $self->{outputs}[0]{id} } ],
    };
    open my $fh, '>', "$path.json" or die "save: no puedo escribir $path.json: $!\n";
    print $fh JSON::PP->new->canonical->pretty->encode($cfg); close $fh;
    $m->save_params("$path.params");
    return $self;
}

# ---- exportación a ONNX (opset 13, NCHW): ver AI::Telar::Export::ONNX ----
sub save_onnx { my ($self, $file, %o) = @_; require AI::Telar::Export::ONNX; AI::Telar::Export::ONNX::save_onnx($self, $file, %o) }

sub load_model {
    my ($path) = @_;
    open my $fh, '<', "$path.json" or die "load_model: no puedo leer $path.json: $!\n";
    my $cfg = JSON::PP->new->decode(do { local $/; <$fh> }); close $fh;
    die "load_model: $path.json no es un modelo de Telar\n" unless ($cfg->{format} // '') =~ /^(?:Telar|XFlow|MetalFlow)-(?:Peras|Keras)$/;   # XFlow, MetalFlow, Keras: nombres anteriores
    my %L;
    for my $l (@{ $cfg->{layers} }) {
        my $class = "AI::Telar::Peras::Layers::$l->{class}";
        die "load_model: capa desconocida $l->{class}\n" unless $class->can('emit');
        $L{ $l->{name} } = $class->new(name => $l->{name}, %{ $l->{config} });
    }
    my @T;
    for my $n (@{ $cfg->{nodes} }) {
        my $layer = $L{ $n->{layer} };
        push @T, $layer->isa('AI::Telar::Peras::Layers::InputLayer')
            ? AI::Telar::Peras::SymbolicTensor->new(shape => $layer->output_shape, layer => $layer)
            : $layer->call(map { $T[$_] } @{ $n->{inputs} });
    }
    my $model = __PACKAGE__->new(inputs => $T[ $cfg->{inputs}[0] ], outputs => $T[ $cfg->{outputs}[0] ], name => $cfg->{name});
    $model->_build($cfg->{batch_size} // 32)->load_params("$path.params");
    return $model;
}

# =====================================================================
package AI::Telar::Peras::Sequential;
# Modelo en línea recta, como keras.Sequential: cada capa recibe la salida de la anterior. Es un Model común
# (compile, fit, evaluate, predict, summary, save, save_onnx); solo cambia cómo se arma:
#   Sequential(Input(shape => [28, 28, 1]), Conv2D(32, 3, activation => 'relu'), Flatten(), Dense(10))
#   Sequential([ Input(...), ... ], name => 'cnn')
#   my $m = Sequential(input_shape => [28, 28, 1]); $m->add(Conv2D(32, 3)); ...
# save guarda el grafo como cualquier modelo: load_model lo devuelve como Model (se comporta igual).
our @ISA = ('AI::Telar::Peras::Model');
use Scalar::Util qw(blessed);
sub new {
    my ($class, @a) = @_;
    my @items;
    if (@a && ref($a[0]) eq 'ARRAY') { @items = @{ shift @a } }
    else { push @items, shift @a while @a && blessed($a[0]) }
    die "Sequential: después de las capas se esperan opciones con nombre (name => ..., input_shape => ...)\n" if @a % 2;
    my %o = @a;
    my $self = bless { name => $o{name} // 'sequential', topo => [] }, $class;
    if ($o{input_shape}) { require AI::Telar::Peras; $self->add(AI::Telar::Peras::Input(shape => $o{input_shape})) }
    $self->add($_) for @items;
    return $self;
}
sub add {
    my ($self, $l) = @_;
    die "Sequential: add después de construir el modelo (fit, evaluate, predict o save ya crearon los pesos)\n" if $self->{module};
    if (blessed($l) && $l->isa('AI::Telar::Peras::SymbolicTensor')) {      # Input(shape => ...)
        die "Sequential: la entrada ya está definida; Input va una sola vez y primero\n" if $self->{inputs};
        die "Sequential: se espera Input(shape => ...), no la salida de otra capa\n"
            unless $l->layer && $l->layer->isa('AI::Telar::Peras::Layers::InputLayer');
        @{$self}{qw(inputs outputs)} = ([$l], [$l]);
    } elsif (blessed($l) && $l->isa('AI::Telar::Peras::Layer')) {
        die "Sequential: falta la entrada; empieza con Input(shape => [...]) o usa input_shape => [...]\n" unless $self->{inputs};
        die "Sequential: " . $l->name . " recibe varias entradas; en un modelo en línea recta usa la API funcional\n"
            if $l->isa('AI::Telar::Peras::Layers::Add') || $l->isa('AI::Telar::Peras::Layers::Concatenate');
        $self->{outputs} = [ $l->call($self->{outputs}[0]) ];
    } else { die "Sequential: se espera una capa de Peras o Input(shape => ...)\n" }
    $self->{topo} = $self->_topo;
    return $self;
}
sub _build {
    my ($self, @a) = @_;
    die "Sequential: el modelo no tiene entrada (Input(shape => ...) o input_shape)\n" unless $self->{inputs};
    die "Sequential: el modelo no tiene capas\n" if $self->{outputs}[0] == $self->{inputs}[0];
    return $self->SUPER::_build(@a);
}

# =====================================================================
package AI::Telar::Peras::History;
sub history { $_[0]{history} }

package AI::Telar::Peras::Optimizer;
# learning_rate: número o un schedule (ExponentialDecay, CosineDecay, PiecewiseConstantDecay)
sub new { my ($c, %a) = @_; my $t = $a{type} // 'adam';
    die "optimizer '$t' no soportado (adam | adamw | sgd | rmsprop)\n" unless $t =~ /^(adam|adamw|sgd|rmsprop)$/;
    die "RMSprop: por ahora sin momentum ni centered\n" if $t eq 'rmsprop' && ($a{momentum} || $a{centered});
    bless { type => $t, learning_rate => $a{learning_rate} // 1e-3, weight_decay => $a{weight_decay},
            beta_1 => $a{beta_1}, beta_2 => ($t eq 'rmsprop' ? $a{rho} // 0.9 : $a{beta_2}), epsilon => $a{epsilon} }, $c }

# ---- schedules de learning rate (por paso de optimización, como keras.optimizers.schedules) ----
package AI::Telar::Peras::Schedule;
sub new { my ($c, %a) = @_; my $s = bless { %a }, $c; $s->_validate; $s }
sub _validate {}

package AI::Telar::Peras::Schedule::ExponentialDecay;
# lr = initial · decay_rate^(paso / decay_steps)   (staircase: exponente entero)
our @ISA = ('AI::Telar::Peras::Schedule');
sub _validate { my $s = shift; die "ExponentialDecay: initial_learning_rate, decay_steps y decay_rate requeridos\n"
    unless defined $s->{initial_learning_rate} && $s->{decay_steps} && defined $s->{decay_rate} }
sub at { my ($s, $t) = @_; my $p = $t / $s->{decay_steps}; $p = int($p) if $s->{staircase};
    $s->{initial_learning_rate} * $s->{decay_rate} ** $p }

package AI::Telar::Peras::Schedule::CosineDecay;
# warmup lineal de initial a warmup_target en warmup_steps (opcional); luego coseno hasta alpha·pico en decay_steps
our @ISA = ('AI::Telar::Peras::Schedule');
sub _validate { my $s = shift; die "CosineDecay: initial_learning_rate y decay_steps requeridos\n"
    unless defined $s->{initial_learning_rate} && $s->{decay_steps}; $s->{alpha} //= 0; $s->{warmup_steps} //= 0 }
sub at {
    my ($s, $t) = @_;
    my $peak = $s->{warmup_target} // $s->{initial_learning_rate};
    if ($s->{warmup_steps} && $t < $s->{warmup_steps}) {
        return $s->{initial_learning_rate} + ($peak - $s->{initial_learning_rate}) * $t / $s->{warmup_steps};
    }
    my $k = ($t - $s->{warmup_steps}) / $s->{decay_steps}; $k = 1 if $k > 1;
    my $cos = 0.5 * (1 + cos(3.14159265358979 * $k));
    return $peak * ((1 - $s->{alpha}) * $cos + $s->{alpha});
}

package AI::Telar::Peras::Schedule::PiecewiseConstantDecay;
# boundaries => [b0, b1, ...], values => [v0, v1, ..., vn]: v0 hasta b0, v1 hasta b1, ...
our @ISA = ('AI::Telar::Peras::Schedule');
sub _validate { my $s = shift; die "PiecewiseConstantDecay: values debe tener un elemento más que boundaries\n"
    unless ref $s->{boundaries} eq 'ARRAY' && ref $s->{values} eq 'ARRAY' && @{ $s->{values} } == @{ $s->{boundaries} } + 1 }
sub at { my ($s, $t) = @_; my $i = 0; $i++ while $i < @{ $s->{boundaries} } && $t > $s->{boundaries}[$i]; $s->{values}[$i] }

package AI::Telar::Peras::Loss;
sub new { my ($c, %a) = @_; bless { type => $a{type}, grad_beta => $a{grad_beta}, from_logits => ($a{from_logits} ? 1 : 0),
                                    delta => $a{delta} }, $c }

package AI::Telar::Peras::Callback;
# ¿mejoró? mode 'min' | 'max' | 'auto' (auto: max si el monitor es una accuracy, como Keras)
sub better { my ($monitor, $mode, $v, $best) = @_;
    return 1 unless defined $best;
    $mode = ($monitor =~ /acc/ ? 'max' : 'min') if !$mode || $mode eq 'auto';
    return $mode eq 'max' ? $v > $best : $v < $best }

package AI::Telar::Peras::Callback::EarlyStopping;
sub new { my ($c, %a) = @_; bless { monitor => $a{monitor} // 'loss', patience => $a{patience} // 5, mode => $a{mode} // 'auto',
                                    restore_best_weights => $a{restore_best_weights} // 0 }, $c }
sub on_train_begin { $_[0]{best} = undef; $_[0]{weights} = undef }
sub on_epoch_end {
    my ($self, $ep, $logs, $model) = @_;
    return unless $self->{restore_best_weights};
    my $v = $logs->{ $self->{monitor} } // return;
    if (AI::Telar::Peras::Callback::better($self->{monitor}, $self->{mode}, $v, $self->{best})) {
        $self->{best} = $v;
        my $p = $model->module->{params};
        $self->{weights} = { map { $_ => $p->{$_}->to_array_flat } keys %$p };
    }
}
sub on_train_end {
    my ($self, $model) = @_;
    return unless $self->{restore_best_weights} && $self->{weights};
    $model->module->set_param($_, $self->{weights}{$_}) for keys %{ $self->{weights} };
}

package AI::Telar::Peras::Callback::ModelCheckpoint;
# guarda los pesos (filepath) cuando mejora el monitor (save_best_only) o en cada época
sub new { my ($c, %a) = @_; bless { filepath => $a{filepath} // die("ModelCheckpoint: filepath requerido\n"),
                                    monitor => $a{monitor} // 'loss', save_best_only => $a{save_best_only} // 1,
                                    mode => $a{mode} // 'auto' }, $c }
sub on_train_begin { $_[0]{best} = undef }
sub on_epoch_end {
    my ($self, $ep, $logs, $model) = @_;
    my $v = $logs->{ $self->{monitor} };
    die "ModelCheckpoint: monitor '$self->{monitor}' no existe\n" unless defined $v;
    my $imp = AI::Telar::Peras::Callback::better($self->{monitor}, $self->{mode}, $v, $self->{best});
    return if $self->{save_best_only} && !$imp;
    $self->{best} = $v if $imp;
    (my $f = $self->{filepath}) =~ s/\{epoch\}/sprintf('%03d', $ep)/ge;
    $model->module->save_params($f);
}

package AI::Telar::Peras::Callback::LearningRateScheduler;
# schedule => sub { my ($epoch, $lr) = @_; return $nuevo_lr }   (al comienzo de cada época, como Keras)
sub new { my ($c, %a) = @_; bless { schedule => $a{schedule} // die("LearningRateScheduler: schedule requerido\n"),
                                    verbose => $a{verbose} // 0 }, $c }
sub on_epoch_begin {
    my ($self, $ep, $model) = @_;
    my $o = $model->module->{_opt} or return;
    die "LearningRateScheduler: el optimizador ya tiene un schedule de learning_rate\n" if $o->{sched};
    my $lr = $self->{schedule}->($ep, $o->{lr});
    printf "Epoch %d: LearningRateScheduler setting learning_rate to %g\n", $ep, $lr if $self->{verbose};
    $o->{lr} = $lr;
}

package AI::Telar::Peras::Callback::ReduceLROnPlateau;
# multiplica el learning rate por factor si el monitor no mejora en patience épocas (como Keras)
sub new { my ($c, %a) = @_; bless { monitor => $a{monitor} // 'val_loss', factor => $a{factor} // 0.1, patience => $a{patience} // 10,
                                    min_delta => $a{min_delta} // 1e-4, cooldown => $a{cooldown} // 0, min_lr => $a{min_lr} // 0,
                                    mode => $a{mode} // 'auto', verbose => $a{verbose} // 0 }, $c }
sub on_train_begin { @{$_[0]}{qw(best wait cool)} = (undef, 0, 0) }
sub on_epoch_end {
    my ($self, $ep, $logs, $model) = @_;
    my $v = $logs->{ $self->{monitor} };
    die "ReduceLROnPlateau: monitor '$self->{monitor}' no existe\n" unless defined $v;
    my $o = $model->module->{_opt} or return;
    die "ReduceLROnPlateau: el optimizador ya tiene un schedule de learning_rate\n" if $o->{sched};
    my $max = ($self->{mode} eq 'max') || ($self->{mode} eq 'auto' && $self->{monitor} =~ /acc/);
    my $better = !defined $self->{best} || ($max ? $v > $self->{best} + $self->{min_delta} : $v < $self->{best} - $self->{min_delta});
    if ($self->{cool} > 0) { $self->{cool}--; $self->{wait} = 0 }
    if ($better) { $self->{best} = $v; $self->{wait} = 0; return }
    return if $self->{cool} > 0;
    if (++$self->{wait} >= $self->{patience} && $o->{lr} > $self->{min_lr}) {
        my $new = $o->{lr} * $self->{factor}; $new = $self->{min_lr} if $new < $self->{min_lr};
        printf "Epoch %d: ReduceLROnPlateau reducing learning_rate to %g\n", $ep, $new if $self->{verbose};
        $o->{lr} = $new; $self->{wait} = 0; $self->{cool} = $self->{cooldown};
    }
}

package AI::Telar::Peras::Callback::LambdaCallback;
sub new { my ($c, %a) = @_; bless { %a }, $c }
sub on_epoch_end { my $s = shift; $s->{on_epoch_end}->(@_) if $s->{on_epoch_end} }

1;
