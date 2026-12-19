package AI::Telar::Module;
use strict; use warnings;
use Scalar::Util qw(blessed);
use AI::Telar::Tensor ();  # tensor del backend activo (hoy Metal)
use AI::Telar::Backend;
use Time::HiRes qw(time);
use AI::Telar::RNG;

# =============================
# Constructor flexible
# - Acepta symbol => $sym  (única salida)
# - o outputs => [ $sym1, $sym2, ... ]
# - graph puede inferirse desde el/los símbolos
# - context requerido
# =============================

our $SHOW_PERF = 0;
our $PROF = $ENV{MF_PROF} ? 1 : 0;   # habilita perfil simple por env
our $PROF_NODE = $ENV{MF_PROF_NODE} ? 1 : 0;   # perfil por-nodo (Perl enqueue)

sub new {
    my ($class, %args) = @_;

    my $self = bless {}, $class;

    $self->{graph}   = $args{graph}   or die "graph required";
    $self->{context} = $args{context} || AI::Telar::Backend::context();

    # Determine output IDs (store as integers for executor)
    my @out_ids;
    if (defined $args{outputs}) {
        die "outputs must be ARRAY"
          unless ref($args{outputs}) eq 'ARRAY' && @{$args{outputs}};
        for my $o (@{$args{outputs}}) {
            if (blessed($o) && $o->can('id')) {
                push @out_ids, $o->id;
            } elsif (!ref($o) && $o =~ /^\d+$/) {
                push @out_ids, 0 + $o;
            } else {
                die "each output must be AI::Telar::Symbol or node id";
            }
        }
    } elsif (defined $args{symbol}) {
        die "symbol must be AI::Telar::Symbol"
          unless blessed($args{symbol}) && $args{symbol}->isa('AI::Telar::Symbol');
        push @out_ids, $args{symbol}->id;
    } else {
        # Try to infer from graph (supports list OR arrayref returns)
        my $ret = $self->{graph}->get_output_node_ids();
        my @tmp = ref($ret) eq 'ARRAY' ? @$ret : ($ret);
        die "Unable to infer outputs from graph" unless @tmp;
        @out_ids = @tmp;
    }

    $self->{outputs} = \@out_ids;

    $self->{data_names}  = $args{data_names}  || ['data'];
    $self->{label_names} = $args{label_names} || [];
    $self->{params}      = {};
    $self->{_cache}      = {};
    $self->{_shapes}     = {};

    return $self;
}

# =============================
# Enlazado/Inicialización
# =============================
sub bind {
    my ($self, %a) = @_;
    $self->{data_shapes}  = $a{data_shapes}  || [];
    $self->{label_shapes} = $a{label_shapes} || [];
    $self->{for_training} = $a{for_training} // 0;

    # 1) Asegurar que el grafo tenga out_shape propagado
    $self->_infer_graph_shapes();

    # 2) Registrar automáticamente todos los parámetros que hagan falta
    $self->_ensure_param_registry();

    # 2.b) Parámetros dados (params => { nombre => PDL | Tensor }): se cargan tal cual y no se inicializan
    #      (p. ej. pesos importados de otro framework). PDL: valores en orden row-major de la forma del parámetro.
    if (my $pp = $a{params}) {
        for my $name (sort keys %$pp) {
            my $spec = $self->{graph}{params}{$name} or die "bind: params: '$name' no es un parámetro del grafo\n";
            my $shape = $spec->{shape};
            my $n = 1; $n *= $_ for @$shape;
            my $v = $pp->{$name};
            if (blessed($v) && $v->isa('PDL')) {
                die "bind: params: '$name' espera $n valores, recibió " . $v->nelem . "\n" unless $v->nelem == $n;
                $v = AI::Telar::Tensor->from_pdl_packed($v, $self->{context}, $shape);
            }
            die "bind: params: '$name' debe ser un PDL o un AI::Telar::Tensor\n"
                unless blessed($v) && $v->isa('AI::Telar::Tensor');
            $self->{params}{$name} = $v;
        }
    }

    # 3) Inicializar parámetros (Xavier por defecto) que falten
    $self->_init_params_xavier();

    # 4)
    $self->_materialize_params_on_gpu();   # ← pesos a GPU una sola vez

    # === Precompute fast maps & hoist immutable attrs to cut forward-time lookups ===
    my $g = $self->{graph};

    # 4.a) Build id -> node and children map once (used by lookahead/fusion)
    my %id2node = map { $_->{id} => $_ } @{ $g->{nodes} };
    my %children;
    for my $n (@{ $g->{nodes} }) {
        for my $in (@{ $n->{inputs} || [] }) {
            push @{ $children{$in} }, $n->{id};
        }
    }
    $self->{_id2node}  = \%id2node;
    $self->{_children} = \%children;

    # 4.b) Hoist params & normalized attrs into nodes (avoid repeated hash/regex/lc in forward)
    for my $n (@{ $g->{nodes} }) {
        my $ty = $n->{type} // '';
        my $a  = ($n->{attrs} ||= {});
        my $name = $n->{name} // $ty;

        if ($ty eq 'Convolution' or $ty eq 'Deconvolution') {
            my $wname = $a->{weight} ||= "${name}_W";
            my $bname = $a->{bias}   ||= "${name}_b";
            # Cache tensors (already on GPU after _materialize_params_on_gpu)
            $n->{_W} = $self->{params}{$wname};
            $n->{_B} = $self->{params}{$bname};   # puede ser undef si no_bias
            # Normalize common attrs
            $n->{_stride} = $a->{stride} // [ ($ty eq 'Convolution') ? (1,1) : (2,2) ];
            $n->{_pad}    = $a->{pad}    // ( ($ty eq 'Convolution') ? 'VALID' : 'SAME' );
            $n->{_dilate} = $a->{dilate} // [1,1];
        }
        elsif ($ty eq 'InstanceNorm') {
            my $gname = $a->{gamma} ||= "${name}_gamma";
            my $bname = $a->{beta}  ||= "${name}_beta";
            $n->{_G}   = $self->{params}{$gname};
            $n->{_BETA}= $self->{params}{$bname};
            $n->{_eps} = defined $a->{eps} ? $a->{eps} : 1e-5;
        }
        elsif ($ty eq 'L2NormCh') {
            $n->{_eps} = defined $a->{eps} ? $a->{eps} : 1e-8;
        }
        elsif ($ty eq 'BatchNorm') {
            $n->{_eps} = $a->{eps} // 1e-3;
            $n->{_mom} = $a->{momentum} // 0.9;
        }
        elsif ($ty eq 'Pooling') {
            $n->{_pool} = { mode => $a->{pool_type} // 'max', kernel => $a->{kernel}, stride => $a->{stride},
                            padding => $a->{pad} // 'VALID', count_include_pad => $a->{count_include_pad} // 0 };
        }
        elsif ($ty eq 'Activation') {
            my $act = lc($a->{act_type} // 'relu');
            $n->{_act} = $act;  # 'relu' | 'sigmoid' | 'tanh'
        }
    }

    if ($PROF) {
        my $nn = scalar @{ $g->{nodes} };
        my $np = scalar keys %{ $g->{params} };
        printf "[MF_PROF] bind: nodes=%d params=%d | maps/attrs hoisted\n", $nn, $np;
    }
    return $self;
}

# Forzar inferencia de shapes en el grafo (usa el helper interno del Graph)
sub _infer_graph_shapes {
    my ($self) = @_;
    my $g = $self->{graph};
    # Si la clase Graph tiene _infer_out_shapes, la llamamos.
    if ($g->can('_infer_out_shapes')) {
        $g->_infer_out_shapes();
    }
}

# Recorre nodos y asegura que Graph->params tenga shapes y nombres esperados
sub _ensure_param_registry {
    my ($self) = @_;
    my $g = $self->{graph};

    for my $n (@{ $g->{nodes} }) {
        my $ty = $n->{type};
        my $a  = $n->{attrs} || {};
        my $name = $n->{name} || $a->{name} || $ty;

        if ($ty eq 'Convolution') {
            # nombres por defecto
            my $wname = $a->{weight} || ($a->{weight} = "${name}_W");
            my $bname = $a->{bias}   || ($a->{bias}   = "${name}_b");

            # shape del peso: [KH,KW,Cin,Cout]
            my ($KH,$KW) = @{ $a->{kernel} || [3,3] };
            my $Cout     = $a->{num_filter} or die "Convolution num_filter missing for $name";
            my ($in_id)  = @{ $n->{inputs} };
            my $in_sh    = _shape_of_id($g,$in_id) or die "Convolution input shape unknown for $name";
            my $Cin      = $in_sh->[3];

            _register_param_if_missing($g, $wname, role=>'weight', shape=>[$KH,$KW,$Cin,$Cout], init=>'xavier');
            _register_param_if_missing($g, $bname, role=>'bias',   shape=>[$Cout],             init=>'zeros')
              unless ($a->{no_bias});
        }
        elsif ($ty eq 'Deconvolution') {
            my $wname = $a->{weight} || ($a->{weight} = "${name}_W");
            my $bname = $a->{bias}   || ($a->{bias}   = "${name}_b");

            my ($KH,$KW) = @{ $a->{kernel} || [4,4] };
            my $Cout     = $a->{num_filter} or die "Deconvolution num_filter missing for $name";
            my ($in_id)  = @{ $n->{inputs} };
            my $in_sh    = _shape_of_id($g,$in_id) or die "Deconvolution input shape unknown for $name";
            my $Cin      = $in_sh->[3];

            _register_param_if_missing($g, $wname, role=>'weight', shape=>[$KH,$KW,$Cin,$Cout], init=>'xavier');
            _register_param_if_missing($g, $bname, role=>'bias',   shape=>[$Cout],             init=>'zeros')
              unless ($a->{no_bias});
        }
        elsif ($ty eq 'InstanceNorm') {
            my $gname = $a->{gamma} || ($a->{gamma} = "${name}_gamma");
            my $bname = $a->{beta}  || ($a->{beta}  = "${name}_beta");
            my ($in_id)  = @{ $n->{inputs} };
            my $in_sh    = _shape_of_id($g,$in_id) or die "InstanceNorm input shape unknown for $name";
            my $C        = $in_sh->[3];
            _register_param_if_missing($g, $gname, role=>'gamma', shape=>[$C], init=>'ones');
            _register_param_if_missing($g, $bname, role=>'beta',  shape=>[$C], init=>'zeros');
        }
    }
}

# helper para mirar shape de un node id
sub _shape_of_id {
    my ($g,$id) = @_;
    my ($n) = grep { $_->{id} == $id } @{ $g->{nodes} };
    return $n && $n->{out_shape};
}

# si no existe el parámetro, lo crea en Graph->params
sub _register_param_if_missing {
    my ($g,$name,%spec) = @_;
    $g->{params}{$name} ||= { %spec };
}

# =============================
# Inicialización Xavier
# =============================
sub _init_params_xavier {
    my ($self) = @_;
    my $ctx    = $self->{context};
    my $params = $self->{graph}->{params};

    # orden de los nodos del grafo (no alfabético): con la misma semilla, el mismo modelo recibe los mismos
    # pesos aunque sus capas se llamen distinto (p. ej. dense_3 en vez de dense en el mismo proceso)
    my (%seen, @order);
    for my $n (@{ $self->{graph}{nodes} }) {
        my $a = $n->{attrs} || {};
        for my $k (qw(weight bias gamma beta moving_mean moving_var)) {
            my $nm = $a->{$k}; push @order, $nm if defined $nm && exists $params->{$nm} && !$seen{$nm}++;
        }
    }
    push @order, grep { !$seen{$_} } sort keys %$params;
    for my $name (@order) {
        next if $self->{params}{$name};  # ya inicializado
        my $spec  = $params->{$name};
        my $shape = $spec->{shape} || die "param '$name' missing shape (Graph->params)";
        # Respeta el init declarado (zeros / ones / xavier). Antes todo era Xavier aleatorio,
        # incluidos bias, gamma y beta de InstanceNorm (corregido 2026-11-19).
        my $init = lc($spec->{init} // 'xavier');
        my $data;
        if    ($init eq 'zeros') { $data = _const($shape, 0.0) }
        elsif ($init eq 'ones')  { $data = _const($shape, 1.0) }
        elsif ($init eq 'xavier') {
            my ($fan_in,$fan_out) = _fan_in_out($shape);
            my $std = sqrt(2.0 / (($fan_in||1) + ($fan_out||1)));
            $data = _randn($shape, 0.0, $std);
        }
        elsif ($init eq 'orthogonal') {                  # como Keras: filas (o columnas) ortonormales, Gram-Schmidt
            my ($r, $c) = (1, $shape->[-1]); $r *= $shape->[$_] for 0 .. $#$shape - 1;
            my ($k, $len) = $r <= $c ? ($r, $c) : ($c, $r);   # k vectores ortonormales de largo len
            my @v;
            for my $i (0 .. $k - 1) {
                my $w = _randn([ $len ], 0.0, 1.0);
                for my $u (@v) { my $p = 0; $p += $w->[$_] * $u->[$_] for 0 .. $len - 1; $w->[$_] -= $p * $u->[$_] for 0 .. $len - 1 }
                my $nn = 0; $nn += $_ * $_ for @$w; $nn = sqrt($nn) || 1;
                push @v, [ map { $_ / $nn } @$w ];
            }
            my @flat = $r <= $c ? (map { @$_ } @v)                                    # filas ortonormales
                                : (map { my $i = $_; map { $_->[$i] } @v } 0 .. $r - 1); # columnas ortonormales
            $self->{params}{$name} = AI::Telar::Tensor->from_array(\@flat, $ctx, [ @$shape ]);
            next;
        }
        elsif ($init eq 'lstm_bias') {                   # ceros, y 1 en la compuerta de olvido (unit_forget_bias de Keras)
            my $H = $shape->[0] / 4;
            $self->{params}{$name} = AI::Telar::Tensor->from_array([ (0.0) x $H, (1.0) x $H, (0.0) x (2 * $H) ], $ctx, [ @$shape ]);
            next;
        }
        elsif ($init eq 'uniform005') {                  # como keras.layers.Embedding: uniforme en [-0.05, 0.05]
            my $n = 1; $n *= $_ for @$shape;
            $self->{params}{$name} = AI::Telar::Tensor->from_array([ map { 0.1 * $_ - 0.05 } AI::Telar::RNG::uniform($n) ], $ctx, [ @$shape ]);
            next;
        }
        elsif ($init eq 'depthwise') {
            # kernel depthwise guardado como convolución C -> C con solo la diagonal (SeparableConv2D): los fans son los
            # del kernel Keras (kh, kw, C, 1), fuera de la diagonal queda 0 y _mask_grads lo mantiene en 0
            my ($kh,$kw,$ci,$co) = @$shape;
            die "param '$name': init 'depthwise' requiere [kh, kw, C, C]\n" unless @$shape == 4 && $ci == $co;
            my $std = sqrt(2.0 / ($kh*$kw*$ci + $kh*$kw));
            my $d = _randn([ $kh*$kw*$ci ], 0.0, $std);
            my @flat = (0.0) x ($kh*$kw*$ci*$co);
            for my $k (0 .. $kh*$kw - 1) { $flat[($k*$ci + $_)*$co + $_] = $d->[$k*$ci + $_] for 0 .. $ci - 1 }
            $self->{params}{$name} = AI::Telar::Tensor->from_array(\@flat, $ctx, [ @$shape ]);
            next;
        }
        else { die "param '$name': init '$init' no soportado (zeros|ones|xavier|depthwise|uniform005|orthogonal|lstm_bias)" }
        $self->{params}{$name} = AI::Telar::Tensor->from_array($data, $ctx);
    }
}

# Parámetros con mask => 'diag' (kernel depthwise de SeparableConv2D, [kh, kw, C, C]): el gradiente fuera de la
# diagonal canal-canal se anula, así esos pesos siguen en 0 con cualquier optimizador. Gradientes Tensor (GPU) o
# arrayref plano (host).
sub _mask_grads {
    my ($self, $pg) = @_;
    my $P = $self->{graph}{params};
    for my $name (grep { ($P->{$_}{mask} // '') eq 'diag' } keys %$pg) {
        my ($kh,$kw,$ci,$co) = @{ $P->{$name}{shape} };
        my $g = $pg->{$name} or next;
        if (ref $g eq 'ARRAY') {
            for my $k (0 .. $kh*$kw - 1) { for my $i (0 .. $ci - 1) { for my $o (0 .. $co - 1) {
                $g->[($k*$ci + $i)*$co + $o] = 0.0 unless $i == $o } } }
        } else {
            my $m = $self->{_grad_mask}{$name} //= do {
                my @f = (0.0) x ($kh*$kw*$ci*$co);
                for my $k (0 .. $kh*$kw - 1) { $f[($k*$ci + $_)*$co + $_] = 1.0 for 0 .. $ci - 1 }
                AI::Telar::Tensor->from_array(\@f, $self->{context}, [ $kh, $kw, $ci, $co ]) };
            $pg->{$name} = $g->mul($m);
        }
    }
}

sub _const {
    my ($shape,$v) = @_;
    my $gen; $gen = sub { my ($i) = @_; return $v if $i >= @$shape; [ map { $gen->($i+1) } 1..$shape->[$i] ] };
    return $gen->(0);
}

sub _fan_in_out {
    my ($shape) = @_;
    if (@$shape==4) { my ($kh,$kw,$ci,$co)=@$shape; return ($kh*$kw*$ci, $kh*$kw*$co) }
    if (@$shape==2) { return ($shape->[0], $shape->[1]) }
    return ($shape->[0]||1, $shape->[0]||1);
}

sub _randn {                                        # arreglo anidado con la forma $shape, valores normales (AI::Telar::RNG)
    my ($shape,$mu,$sd)=@_; $mu//=0; $sd//=1;
    my $n = 1; $n *= $_ for @$shape;
    my @v = AI::Telar::RNG::normal($n, $mu, $sd); my $k = 0;
    my $gen; $gen=sub{ my ($i)=@_; return $v[$k++] if $i>=@$shape; [ map { $gen->($i+1) } 1..$shape->[$i] ] };
    $gen->(0);
}

# =============================
# Forward (ejecutor)
# =============================
sub forward {
    my ($self, $feeds, %opt) = @_;
    # is_train=>1: guarda la cinta para backward (docs/DISENO-backward-grafo.md §3)
    # training (por defecto = is_train): modo entrenamiento (Dropout activo). La validación usa is_train => 1
    # (para leer los logits de la cinta) con training => 0.
    my $is_train = $opt{is_train} ? 1 : 0;
    my $training = exists $opt{training} ? ($opt{training} ? 1 : 0) : $is_train;
    my (%tape_fuse, %tape_z, %tape_seed);
    delete $self->{_tape};
    $self->_bn_commit unless $training;      # inferencia: medias móviles al día
    my $ctx  = $self->{context};
    my $g    = $self->{graph};

    # --- Perfil total (opcional) ---
    my $t_total_0 = time();

    # Per-node and per-type profiling stats
    my %_node_ms;     # acumulado por nodo (ms)
    my %_type_ms;     # acumulado por tipo (ms)
    my %_node_cnt;    # conteo por nodo
    my %_type_cnt;    # conteo por tipo

    # === PREFLIGHT GPU-SAFETY ===
    # Garantiza que TODOS los parámetros ya estén materializados en GPU
    # antes de encolar cualquier kernel. Si alguno no lo está, aborta
    # aquí (fuera de forward()) para no disparar Host→GPU dentro del CB.
    $self->_materialize_params_on_gpu();
    for my $pname (keys %{ $self->{params} }) {
        my $pt = $self->{params}{$pname} or next;
        die "[GPU-PREFLIGHT] param '$pname' not on GPU (call bind() before forward)" unless $pt->has_device_buffer;
    }

    # === PREPARE FEEDS (fuera del CB) ===
    # Construimos feed_map y subimos los inputs a GPU ANTES de abrir el command buffer
    my %feed_map;
    if (ref($feeds) eq 'ARRAY' && ref($feeds->[0]) eq 'ARRAY') {
        %feed_map = map { $_->[0] => $_->[1] } @$feeds;
    } elsif (ref($feeds) eq 'HASH') {
        %feed_map = %{$feeds};
    } elsif (ref($feeds) eq 'ARRAY') {
        my @names = @{ $self->{data_names} };
        for my $i (0..$#$feeds) { $feed_map{$names[$i]} = $feeds->[$i] }
    } else {
        die "feeds must be ARRAY(\n[name,val]...) , HASH, or ARRAY aligned with data_names";
    }

    # Pre-subir tensores de entrada a GPU y guardarlos por id de nodo Input
    my %pre_inputs;  # id_nodo_input -> Tensor
    for my $n (@{ $g->{nodes} }) {
        next unless $n->{type} eq 'Input';
        my $nm = (exists $n->{attrs}{name} && defined $n->{attrs}{name} && $n->{attrs}{name} ne '')
            ? $n->{attrs}{name}
            : (defined $n->{name} && $n->{name} ne '' ? $n->{name} : 'data');
        my $feed_val;
        if (exists $feed_map{$nm}) {
            $feed_val = $feed_map{$nm};
        } elsif (ref($self->{data_names}) eq 'ARRAY' && @{$self->{data_names}}) {
            my $fallback = $self->{data_names}[0];
            $feed_val = $feed_map{$fallback} if exists $feed_map{$fallback};
        }
        die "Missing feed for input '$nm'" unless defined $feed_val;
        my $ten = _as_tensor($feed_val, $ctx);
        # Sube a GPU **antes** del CB
        $self->_ensure_gpu_for_feed($ten);
        $pre_inputs{$n->{id}} = $ten;
    }

    # Marca final de 'prep' (todo lo que ocurre antes de encolar en GPU)
    my $t_prep_done = time();

    # Cada op se envía a la GPU sola o dentro de un lote (AI::Telar::Backend::Metal::batch); aquí no hay frame.
    # El cuerpo corre en contexto escalar, como antes: forward devuelve la primera salida.
    my $ret = sub {
        my $gpu_commit_ms;                    # sin frame que esperar: undef ("async") en el perfil

        # ---- GUARD: prohibir Host→GPU dentro del CB (sólo en este scope) ----
        local $AI::Telar::Tensor::NO_UPLOAD = 1;      # Tensor->to_device muere si se intenta
        # ----------------------------------------------------------------------

        # 1) Inputs ya preparados fuera del CB (evita Host→GPU dentro del forward)
        my %id2ten = (%pre_inputs);

        # marca inicio de sección de encolado/encode en GPU
        my $t_encode_0 = time();

        # Use precomputed maps from bind()
        my $children  = $self->{_children};
        my $id2node   = $self->{_id2node};
        my %skip_activation;  # activations que se convertirán en no-op por fusión previa

        # 2) Evaluar resto de nodos
        for my $n (@{ $g->{nodes} }) {
            next if $n->{type} eq 'Input';
            my @ins = map { $id2ten{$_} } @{ $n->{inputs} };
            my $out;
            # gpuprof => 1: etiqueta el perfil de GPU real (gpu_prof) con el tipo de cada nodo
            AI::Telar::Backend::prof_label('fwd: ' . ($n->{attrs}{display} // $n->{type})
                . ($n->{type} eq 'Activation' ? '(' . ($n->{_act} // 'relu') . ')' : '')
                . ($n->{type} eq 'BatchNorm' ? ($training ? '(train)' : '(inferencia)') : '')) if $opt{gpuprof};

            my $t0op = ($PROF_NODE || $SHOW_PERF || $opt{cpuprof}) ? time() : undef;

            
             if ($n->{type} eq 'Convolution') {
                 my ($x) = @ins;
                 my $w      = $n->{_W} // die "Conv missing hoisted weight for '$n->{name}'";
                 my $b      = $n->{_B};
                 my $stride = $n->{_stride};
                 my $pad    = $n->{_pad};

                 my $do_in   = 0;
                 my $do_relu = 0;
                 my ($in_gamma, $in_beta, $in_eps);
                 my $in_id;

                 if (my $kids = $children->{ $n->{id} }) {
                     if (@$kids == 1) {
                         my $kid_id   = $kids->[0];
                         my $kid_node = $id2node->{ $kid_id };

                         # Caso A: Conv -> Activation(relu)
                         if ($kid_node && $kid_node->{type} eq 'Activation') {
                             my $act = $kid_node->{_act} // 'relu';
                             if ($act eq 'relu') {
                                 $do_relu = 1;
                                 $skip_activation{$kid_id} = 1;
                             }
                         }
                         # Caso B: Conv -> InstanceNorm -> (Activation)
                         elsif ($kid_node && $kid_node->{type} eq 'InstanceNorm') {
                             $do_in = 1;
                             $in_id = $kid_id;
                             $in_gamma = $kid_node->{_G}   // die "IN missing hoisted gamma for '$kid_node->{name}'";
                             $in_beta  = $kid_node->{_BETA}// die "IN missing hoisted beta for '$kid_node->{name}'";
                             $in_eps   = $kid_node->{_eps};
                             $skip_activation{$kid_id} = 1;

                             # mirar si después del IN hay ReLU
                             if (my $kids2 = $children->{ $kid_id }) {
                                 if (@$kids2 == 1) {
                                     my $act_id   = $kids2->[0];
                                     my $act_node = $id2node->{ $act_id };
                                     if ($act_node && $act_node->{type} eq 'Activation') {
                                         my $act = $act_node->{_act} // 'relu';
                                         if ($act eq 'relu') {
                                             $do_relu = 1;
                                             $skip_activation{$act_id} = 1;
                                         }
                                     }
                                 }
                             }
                         }
                     }
                 }

                 # Conv2d con bias dentro del kernel: relu(conv + b), no relu(conv) + b.
                 # La ReLU se fusiona en la conv solo si NO hay IN intermedio.
                 $out = $x->conv2d($w,
                     stride  => $stride,
                     padding => $pad,
                     dilation => $n->{_dilate},
                     (defined $b ? (bias => $b) : ()),
                     ($do_in ? () : ($do_relu ? (relu=>1) : ())),
                 );

                 # InstanceNorm y luego ReLU explícita: relu(IN(conv + b))
                 if ($do_in) {
                     $tape_z{$n->{id}} = $out if $is_train;   # conv+b, antes de IN
                     $out = $out->instance_norm(
                         gamma => $in_gamma,
                         beta  => $in_beta,
                         eps   => $in_eps,
                     );
                     $out = $out->relu if $do_relu;
                 }
                 $tape_fuse{$n->{id}} = { in => $in_id, relu => $do_relu } if $is_train;
             }

            elsif ($n->{type} eq 'Activation') {
                my ($x) = @ins;
                if ($skip_activation{ $n->{id} }) {
                    # no-op: ya hicimos ReLU en la conv anterior
                    $out = $x;
                } else {
                    my $t = $n->{_act} // 'relu';
                    $out = $t eq 'relu'    ? $x->relu()
                        : $t eq 'sigmoid' ? $x->sigmoid()
                        : $t eq 'tanh'    ? $x->tanh()
                        : $t eq 'softmax' ? $x->softmax_ch
                        : $t eq 'gelu'    ? _gelu($x)
                        : $t eq 'relu6'   ? $x->relu->sub($x->add_scalar(-6)->relu)       # min(max(x, 0), 6)
                        : die "Activation act_type='$t' no soportada";
                }
            }
            elsif ($n->{type} eq 'InstanceNorm' && $skip_activation{ $n->{id} }) {
                # no-op: la IN (y su ReLU) ya se aplicó en la Convolution anterior
                $out = $ins[0];
            }
            elsif ($n->{type} eq 'InstanceNorm') {
                my ($x)   = @ins;
                my $gmm   = $n->{_G}   // die "IN missing hoisted gamma for '$n->{name}'";
                my $bet   = $n->{_BETA}// die "IN missing hoisted beta for '$n->{name}'";
                my $eps   = $n->{_eps};

                # --- SANITY: no Host→GPU creation here. Params must be pre-materialized on GPU in bind().
                die "InstanceNorm param for '$n->{name}' not on GPU (bind/materialize before forward)"
                    unless $gmm->has_device_buffer && $bet->has_device_buffer;

                # --- Lookahead: si el ÚNICO hijo es Activation(relu), fusionar ---
                my $do_relu = 0;
                if (my $kids = $children->{ $n->{id} }) {
                    if (@$kids == 1) {
                        my $kid_id   = $kids->[0];
                        my $act_node = $id2node->{ $kid_id };   # usar índice rápido
                        if ($act_node && $act_node->{type} eq 'Activation') {
                            my $act = $act_node->{_act} // 'relu';
                            if ($act eq 'relu') {
                                $do_relu = 1;
                                $skip_activation{$kid_id} = 1;  # esa Activation será no-op
                            }
                        }
                    }
                }

                $out = $x->instance_norm(
                    gamma => $gmm,
                    beta  => $bet,
                    eps   => $eps,
                );
                $out = $out->relu if $do_relu;
                $tape_fuse{$n->{id}} = { relu => $do_relu } if $is_train;
            }
            elsif ($n->{type} eq 'L2NormCh') {
                $out = $ins[0]->l2norm_channels(eps => $n->{_eps});
            }
            elsif ($n->{type} eq 'Pooling') {
                $out = $ins[0]->pool2d(%{ $n->{_pool} });
            }
            elsif ($n->{type} eq 'BatchNorm') {
                my ($x) = @ins;
                my ($N, $H, $W, $C) = @{ $x->shape };
                my $a = $n->{attrs}; my $P = $self->{params};
                if ($training) {
                    # ReLU fusionada si la única hija es Activation(relu)
                    my $do_relu = 0;
                    if (my $kids = $children->{ $n->{id} }) {
                        if (@$kids == 1) {
                            my $k = $id2node->{ $kids->[0] };
                            if ($k && $k->{type} eq 'Activation' && ($k->{_act} // 'relu') eq 'relu') { $do_relu = 1; $skip_activation{ $kids->[0] } = 1 }
                        }
                    }
                    my $St;
                    ($out, $St) = $x->batch_norm_train($P->{ $a->{gamma} }, $P->{ $a->{beta} }, eps => $n->{_eps}, relu => $do_relu);
                    $tape_fuse{ $n->{id} } = { relu => $do_relu, stats => $St } if $is_train;
                    # media y varianza del batch para las medias móviles (se aplican en _bn_commit, sin frenar la GPU)
                    $self->{_bn_pending}{ $n->{id} } = [ $n, $St ];
                } else {                  # inferencia: y = x·s + t con las medias móviles
                    my ($gm, $bt, $mm, $mv) = map { $P->{ $a->{$_} }->to_array_flat } qw(gamma beta moving_mean moving_var);
                    my @s = map { $gm->[$_] / sqrt($mv->[$_] + $n->{_eps}) } 0..$C-1;
                    my @t = map { $bt->[$_] - $mm->[$_] * $s[$_] } 0..$C-1;
                    $out = $x->affine_ch(AI::Telar::Tensor->from_array(\@s, $ctx, [$C]),
                                         AI::Telar::Tensor->from_array(\@t, $ctx, [$C]));
                }
            }
            elsif ($n->{type} eq 'Dropout') {
                my $p = $n->{attrs}{p} // 0.5;
                if ($training && $p > 0) {
                    my $seed = $self->{dropout_seed} // AI::Telar::RNG::int32();   # dropout_seed: fija la máscara (tests)
                    $out = $ins[0]->dropout($p, $seed);
                    $tape_seed{ $n->{id} } = $seed;
                } else {
                    $out = $ins[0];                                  # inferencia: identidad
                }
            }
            elsif ($n->{type} eq 'UpSampling2x') {
                $out = $ins[0]->upsample2x;
            }
            elsif ($n->{type} eq 'PadCrop2D') {
                my $a = $n->{attrs};
                $out = $ins[0]->pad_crop2d($a->{top}, $a->{left}, $a->{OH}, $a->{OW});
            }
            elsif ($n->{type} eq 'Reshape') {                     # vista: comparte el buffer de GPU
                my ($x) = @ins;
                $out = $x->view_as([ $x->shape->[0], @{ $n->{attrs}{shape} } ]);
            }
            elsif ($n->{type} eq 'Embedding') {                   # filas de la tabla; ids de la entrada o posiciones
                my $a = $n->{attrs};
                my $T = $self->{params}{ $a->{weight} };
                my ($V, $D) = @{ $T->shape };
                my $N = $ins[0]->shape->[0];
                my $ip;
                if ($a->{positions}) { $ip = pack('l*', (0 .. $a->{length} - 1) x $N) }
                else {
                    my $f = $ins[0]->to_array_flat;
                    die "Embedding '$n->{name}': se esperaban $a->{length} ids por muestra\n" unless @$f == $N * $a->{length};
                    for (@$f) { die "Embedding '$n->{name}': id $_ fuera de 0..", $V - 1, "\n" if $_ < 0 || $_ >= $V || $_ != int $_ }
                    $ip = pack('l*', map { int } @$f);
                }
                $out = $T->gather_rows($ip)->view_as([ $N, 1, $a->{length}, $D ]);
                $tape_fuse{ $n->{id} } = { idx => $ip, V => $V } if $is_train;
            }
            elsif ($n->{type} eq 'LayerNorm') {
                my $a = $n->{attrs}; my $P = $self->{params};
                my ($y, $mu, $ri) = $ins[0]->layer_norm(gamma => $P->{ $a->{gamma} }, beta => $P->{ $a->{beta} }, eps => $a->{eps} // 1e-3);
                $out = $y->view_as([ @{ $ins[0]->shape } ]);
                $tape_fuse{ $n->{id} } = { mu => $mu, ri => $ri } if $is_train;
            }
            elsif ($n->{type} eq 'Permute') {
                $out = $ins[0]->permute($n->{attrs}{perm});
            }
            elsif ($n->{type} eq 'AttentionMask') {               # puntajes + (1 - m)·value, con difusión
                my ($S, $M) = @ins;
                $out = $S->add($M->mul_scalar(-1)->add_scalar(1)->mul_scalar($n->{attrs}{value} // -1e9));
            }
            elsif ($n->{type} eq 'RNN') {                         # LSTM / GRU desenrollada en el tiempo
                my $cache;
                ($out, $cache) = $self->_rnn_forward($n, $ins[0], $is_train);
                $tape_fuse{ $n->{id} } = $cache if $is_train;
            }
            elsif ($n->{type} eq 'BatchMatMul') {
                my $a = $n->{attrs};
                $out = $ins[0]->matmul($ins[1], transpose_b => $a->{transpose_b} ? 1 : 0);
                $out = $out->mul_scalar($a->{alpha}) if ($a->{alpha} // 1) != 1;
                if ($a->{causal}) {                               # -1e9 donde la key es posterior a la query (j > i)
                    my $s = $out->shape; my $k = "@$s";
                    $n->{_mask}{$k} //= do {
                        my ($M, $Pc) = @{$s}[2, 3]; my $rep = $s->[0] * $s->[1];
                        my @one = map { my $i = $_; map { $_ > $i ? -1e9 : 0.0 } 0 .. $Pc - 1 } 0 .. $M - 1;
                        AI::Telar::Tensor->from_array([ (@one) x $rep ], $ctx, [ @$s ]) };
                    $out = $out->add($n->{_mask}{$k});             # constante: el backward no cambia
                }
            }
            elsif ($n->{type} eq 'ElemwiseAdd') {
                my ($a,$b)=@ins;
                $out = $a->add($b);
            }
            elsif ($n->{type} eq 'ConcatCh') {
                my ($a,$b) = @ins;
                my $sa = $a->shape; my $sb = $b->shape;

                # Verificaciones básicas NHWC
                die sprintf("ConcatCh: mismatch at dim 0 (N) %d vs %d", $sa->[0], $sb->[0]) unless $sa->[0] == $sb->[0];

                # Auto-alinear H/W si difieren levemente (≤2): recorte centrado del mayor al menor
                for my $k (1,2) {  # dims H(1), W(2)
                    next if $sa->[$k] == $sb->[$k];
                    my $diff = abs($sa->[$k] - $sb->[$k]);
                    if ($diff <= 2) {
                        if ($sa->[$k] > $sb->[$k]) { $a = $a->_nhwc_center_crop_to($sb->[1], $sb->[2]); }
                        else                       { $b = $b->_nhwc_center_crop_to($sa->[1], $sa->[2]); }
                        $sa = $a->shape; $sb = $b->shape;
                        next if $sa->[$k] == $sb->[$k];
                    }
                    die sprintf("ConcatCh: mismatch at dim %d (%d vs %d)", $k, $sa->[$k], $sb->[$k]);
                }

                # Ejecutar concat por canales en GPU (axis=3 implícito)
                $out = $a->concat_ch($self->{context}, $b);
            }
            elsif ($n->{type} eq 'Concat') {
                my ($a,$b) = @ins; my $axis = defined $n->{attrs}{axis} ? $n->{attrs}{axis} : 3;
                $out = $a->concat($b, axis=>$axis);
            }
            elsif ($n->{type} eq 'Deconvolution') {
                my ($x) = @ins;
                my $w      = $n->{_W} // die "Deconv missing hoisted weight for '$n->{name}'";
                my $b      = $n->{_B};
                my $stride = $n->{_stride};
                my $pad    = $n->{_pad};
                my $impl   = lc($n->{attrs}{impl} // 'auto');

                if ($impl eq 'native' && $x->can('deconv2d')) {
                    $out = $x->deconv2d($w, stride=>$stride, padding=>$pad);
                } else {
                    my ($sH,$sW) = @$stride; die "Deconv emulada requiere stride 2x2" unless $sH==2 && $sW==2;
                    my $shape = $x->shape;  # [N,H,W,C]
                    my $N = $shape->[0] // 1;
                    if ($N != 1) {
                        die "Deconvolution emulada (upsample2x) solo soporta N=1 por ahora (got N=$N) en node '$n->{name}'";
                    }
                    my $up = $x->upsample2x();
                    $out = $up->conv2d($w, stride=>[1,1], padding=>'SAME');
                }
                $out = $out->add($b) if defined $b;
            }
            else {
                die "Op '$n->{type}' no implementada en executor";
            }

            # cpuprof => \%h: tiempo de CPU (Perl + encolar) por tipo de nodo, acumulado en %h
            $opt{cpuprof}{ 'fwd: ' . ($n->{attrs}{display} // $n->{type}) } += (time() - $t0op) * 1000.0 if $opt{cpuprof};
            # Nota: $dt mide overhead CPU (enqueue/Perl), no compute puro en GPU.
            if ($PROF_NODE || $SHOW_PERF) {
                my $dt = (time() - $t0op) * 1000.0;
                if ($PROF_NODE) {
                    my $nm = $n->{name} // $n->{type};
                    $_node_ms{$nm}  += $dt;
                    $_node_cnt{$nm} += 1;
                    $_type_ms{$n->{type}}  += $dt;
                    $_type_cnt{$n->{type}} += 1;
                }
                # warn sprintf("[perf] %-14s %-18s %8.3f ms\n", $n->{type}, ($n->{name}//""), $dt);
            }

            $id2ten{$n->{id}} = $out;
        }

        # tiempo empleado en encode (sin incluir commit/wait)
        my $encode_ms = (time() - $t_encode_0) * 1000.0;

        # 3) salidas
        my @outs = map { $id2ten{$_} // die "Missing output tensor for node $_" } @{ $self->{outputs} };
        $self->{_last_outputs} = \@outs;
        $self->{_tape} = { vals => { %id2ten }, fuse => \%tape_fuse, z => \%tape_z,
                          skip => { %skip_activation }, seed => \%tape_seed } if $is_train;

        my $prep_ms  = ($t_prep_done - $t_total_0) * 1000.0;
        my $total_ms = (time() - $t_total_0) * 1000.0;

        if ($PROF) {
            my $gc = defined $gpu_commit_ms ? sprintf('%.3f', $gpu_commit_ms) : 'async';
            printf "[MF_PROF] prep=%.3f ms | encode=%.3f ms | commit=%s ms | total=%.3f ms\n",
                   $prep_ms, $encode_ms, $gc, $total_ms;
        }

        $self->{_last_profile} = {
            prep_ms       => $prep_ms,
            encode_ms     => $encode_ms,
            gpu_commit_ms => $gpu_commit_ms,   # undef si async
            total_ms      => $total_ms,
            note => 'prep: preparación de entradas; encode: encolado CPU -> GPU; gpu_commit_ms: undef (sin frame); total: todo el forward',
        };

        if ($PROF_NODE) {
            my @top_nodes = sort { $_node_ms{$b} <=> $_node_ms{$a} } keys %_node_ms;
            splice(@top_nodes, 10) if @top_nodes > 10;  # top 10
            print "[MF_PROF_NODE] --- per-node enqueue (ms) ---\n";
            for my $nm (@top_nodes) {
                printf "  %-20s  total=%8.3f  avg=%8.3f  n=%d\n",
                    $nm, $_node_ms{$nm}, $_node_ms{$nm} / ($_node_cnt{$nm}||1), $_node_cnt{$nm};
            }
            my @top_types = sort { $_type_ms{$b} <=> $_type_ms{$a} } keys %_type_ms;
            print "[MF_PROF_NODE] --- per-op-type enqueue (ms) ---\n";
            for my $ty (@top_types) {
                printf "  %-14s  total=%8.3f  avg=%8.3f  n=%d\n",
                    $ty, $_type_ms{$ty}, $_type_ms{$ty} / ($_type_cnt{$ty}||1), $_type_cnt{$ty};
            }
        }
        return wantarray ? @outs : $outs[0];
    }->();
    return $ret;
}

# =============================
# Backward del grafo — fase A (docs/DISENO-backward-grafo.md)
# Gradiente correcto con el backward de referencia en host (AI::Telar::Backward).
# La fase C reemplaza cada regla por su kernel GPU, comparando contra esta.
# =============================


# $m->backward(out_grads => [...], impl => 'gpu'|'host')
#   gpu (por defecto): gradientes como Tensor en GPU, cada op con su kernel (fase C); en máquinas sin la
#                      ruta de buffers cada método de Tensor cae solo a CPU.
#   host: referencia en Perl puro (fase A), oráculo para los tests.
sub backward {
    my ($self, %a) = @_;
    my $impl = lc($a{impl} // 'gpu');
    die "backward: impl '$impl' desconocido (gpu|host)" unless $impl eq 'gpu' || $impl eq 'host';
    return $impl eq 'host' ? $self->_backward_host(%a) : $self->_backward_gpu(%a);
}

# Backward de los nodos de secuencias (Embedding, LayerNorm, Permute, BatchMatMul), con Tensores; lo usan el
# backward GPU y el de referencia host. Devuelve ([[id_entrada, dX], ...], [[parámetro, dP], ...]).
sub _seq_node_bwd {
    my ($self, $n, $d, $val, $fu) = @_;
    my $ty = $n->{type}; my $a = $n->{attrs}; my @in = @{ $n->{inputs} };
    if ($ty eq 'Embedding') {                                       # dW: suma de dY en las filas usadas
        my $D = $d->shape->[-1]; my $k = length($fu->{idx}) / 4;
        return ([], [ [ $a->{weight}, $d->view_as([ $k, $D ])->scatter_rows($fu->{V}, $fu->{idx}) ] ]);
    }
    if ($ty eq 'LayerNorm') {
        my $x  = $val->($in[0]); my $s = $x->shape;
        my $gm = $self->{params}{ $a->{gamma} };
        my $D  = $s->[-1]; my $rows = $fu->{mu}->shape->[0];
        my $xr = $x->view_as([ $rows, $D ]);
        my $dx = $xr->layer_norm_backward($d->view_as([ $rows, $D ]), $gm, $fu->{mu}, $fu->{ri})->view_as([ @$s ]);
        my $h  = $xr->sub($fu->{mu}->view_as([ $rows, 1 ]))->mul($fu->{ri}->view_as([ $rows, 1 ]));
        my $d2 = $d->view_as([ $rows, $D ]);
        return ([ [ $in[0], $dx ] ], [ [ $a->{gamma}, $d2->mul($h)->reduce_sum(axis => 0) ], [ $a->{beta}, $d2->reduce_sum(axis => 0) ] ]);
    }
    if ($ty eq 'Permute') {                                         # permutación inversa
        my @p = @{ $a->{perm} }; my @inv; $inv[ $p[$_] ] = $_ for 0 .. $#p;
        return ([ [ $in[0], $d->permute(\@inv) ] ], []);
    }
    if ($ty eq 'BatchMatMul') {                                     # Y = α·A·B: dA = α·dY·Bᵀ, dB = α·Aᵀ·dY
        my ($A, $B) = ($val->($in[0]), $val->($in[1]));             # Y = α·A·Bᵀ: dA = α·dY·B, dB = α·dYᵀ·A
        my $ds = ($a->{alpha} // 1) != 1 ? $d->mul_scalar($a->{alpha}) : $d;
        my ($dA, $dB) = $a->{transpose_b}
            ? ($ds->matmul($B), $ds->matmul($A, transpose_a => 1))
            : ($ds->matmul($B, transpose_b => 1), $A->matmul($ds, transpose_a => 1));
        return ([ [ $in[0], $dA ], [ $in[1], $dB ] ], []);
    }
    return $self->_rnn_backward($n, $d, $val->($in[0]), $fu) if $ty eq 'RNN';
    return ([ [ $in[0], $d ] ], []) if $ty eq 'AttentionMask';       # la máscara es una entrada: sin gradiente
    die "_seq_node_bwd: tipo '$ty'";
}

# ---- capas recurrentes (2026-12-08): LSTM y GRU como Keras, desenrolladas con ops de tensores ----
# concatena por canales una lista de [N,1,1,k] en orden (en árbol: L·log L copias en vez de L²)
sub _cat_ch {
    my ($self, @t) = @_;
    my $ctx = $self->{context};
    while (@t > 1) {
        my @n;
        while (@t) { my $a = shift @t; push @n, @t ? $a->concat_ch($ctx, shift @t) : $a }
        @t = @n;
    }
    return $t[0];
}
sub _zeros4 { my ($self, @s) = @_; my $n = 1; $n *= $_ for @s; AI::Telar::Tensor->from_array([ (0.0) x $n ], $self->{context}, [ @s ]) }
sub _one_minus    { $_[0]->mul_scalar(-1)->add_scalar(1) }                  # 1 - y
sub _dsigmoid     { $_[0]->mul(_one_minus($_[0])) }                         # y (1 - y)
sub _dtanh        { _one_minus($_[0]->mul($_[0])) }                         # 1 - y²

# Paso a paso (con x [N,1,L,C]): Xp = x·W + b_x para todos los pasos de una vez; en cada paso t
#   LSTM: z = Xp_t + h·U; i,f,o = σ, g = tanh; c = f·c + i·g; h = o·tanh(c)
#   GRU (reset_after, Keras): hr = h·U + b_h; z = σ(x_z + hr_z); r = σ(x_r + hr_r); ĥ = tanh(x_h + r·hr_h);
#        h = z·h + (1 - z)·ĥ
# Con la operación fusionada del backend (rnn_seq) toda la recurrencia va en una llamada; si el backend no la
# tiene, o con $AI::Telar::Module::RNN_FUSED = 0, se desenrolla en el tiempo aquí.
our $RNN_FUSED = 1;
sub _rnn_forward {
    my ($self, $n, $x, $train) = @_;
    my $a = $n->{attrs}; my $P = $self->{params};
    my ($N, undef, $L, $C) = @{ $x->shape };
    my $H = $a->{units}; my $lstm = $a->{cell} eq 'lstm'; my $G = $lstm ? 4 : 3; my $GH = $G * $H;
    my ($W, $U, $b) = map { $P->{ $a->{$_} } } qw(kernel recurrent_kernel bias);
    my ($bx, $bh) = $lstm ? ($b, undef)
                          : map { $b->view_as([ 1, 1, 1, 2 * $GH ])->slice_channels($_ * $GH, $GH)->view_as([ $GH ]) } 0, 1;
    my $Xp = $x->view_as([ $N * $L, $C ])->matmul($W)->add($bx)->view_as([ $N, 1, $L, $GH ]);
    if ($RNN_FUSED) {
        my ($Hs, $Ca) = $Xp->rnn_seq(U => $U, bh => $bh, cell => $a->{cell}, reverse => $a->{reverse}, N => $N, L => $L, H => $H);
        if ($Hs) {
            my $out = $a->{return_sequences} ? $Hs : $Hs->pad_crop2d(0, $a->{reverse} ? 0 : $L - 1, 1, 1);
            return ($out, $train ? { fused => 1, cache => $Ca } : undef);
        }
    }
    my $h = $self->_zeros4($N, 1, 1, $H);
    my $c = $lstm ? $self->_zeros4($N, 1, 1, $H) : undef;
    my (@hs, @steps);
    for my $t ($a->{reverse} ? reverse(0 .. $L - 1) : (0 .. $L - 1)) {
        my $xt = $Xp->pad_crop2d(0, $t, 1, 1);                                  # [N,1,1,GH]
        my $hU = $h->view_as([ $N, $H ])->matmul($U)->view_as([ $N, 1, 1, $GH ]);
        my %s = (t => $t, h_prev => $h);
        if ($lstm) {
            my $z = $xt->add($hU);
            my ($i, $f, $o) = map { $z->slice_channels($_ * $H, $H)->sigmoid } 0, 1, 3;
            my $g = $z->slice_channels(2 * $H, $H)->tanh;
            my $cn = $f->mul($c)->add($i->mul($g));
            my $th = $cn->tanh;
            @s{qw(i f g o c_prev th)} = ($i, $f, $g, $o, $c, $th);
            ($c, $h) = ($cn, $o->mul($th));
        } else {
            my $hr  = $hU->add($bh);
            my $zg  = $xt->slice_channels(0, $H)->add($hr->slice_channels(0, $H))->sigmoid;
            my $r   = $xt->slice_channels($H, $H)->add($hr->slice_channels($H, $H))->sigmoid;
            my $hrh = $hr->slice_channels(2 * $H, $H);
            my $hh  = $xt->slice_channels(2 * $H, $H)->add($r->mul($hrh))->tanh;
            @s{qw(z r hh hrh)} = ($zg, $r, $hh, $hrh);
            $h = $hh->add($zg->mul($h->sub($hh)));
        }
        $hs[$t] = $h;
        push @steps, \%s if $train;
    }
    my $out = $a->{return_sequences} ? $self->_cat_ch(@hs)->view_as([ $N, 1, $L, $H ]) : $h;
    return ($out, $train ? { steps => \@steps } : undef);
}

# Retropropagación en el tiempo, en el orden inverso al del forward.
sub _rnn_backward {
    my ($self, $n, $d, $x, $fu) = @_;
    my $a = $n->{attrs}; my $P = $self->{params};
    my ($N, undef, $L, $C) = @{ $x->shape };
    my $H = $a->{units}; my $lstm = $a->{cell} eq 'lstm'; my $G = $lstm ? 4 : 3; my $GH = $G * $H;
    my ($W, $U) = map { $P->{ $a->{$_} } } qw(kernel recurrent_kernel);
    my ($dU, $dbh, $dXp);
    if ($fu->{fused}) {                                                          # dXp, dZh del backend; dU = Σ h_prevᵀ·dZh
        my ($dX1, $dZh) = $d->rnn_seq_backward(cache => $fu->{cache}, U => $U, cell => $a->{cell}, reverse => $a->{reverse},
                                                N => $N, L => $L, H => $H);
        die "RNN: el backend hizo el forward fusionado pero no el backward\n" unless $dX1;
        my $Hp  = $fu->{cache}->slice_channels(($G + 1) * $H, $H)->view_as([ $N * $L, $H ]);
        my $dZ2 = $dZh->view_as([ $N * $L, $GH ]);
        $dU  = $Hp->matmul($dZ2, transpose_a => 1);
        $dbh = $dZ2->reduce_sum(axis => 0) unless $lstm;
        $dXp = $dX1->view_as([ $N * $L, $GH ]);
    } else {
        my @steps = @{ $fu->{steps} };
        my $dh_next = $self->_zeros4($N, 1, 1, $H);
        my $dc_next = $lstm ? $self->_zeros4($N, 1, 1, $H) : undef;
        my @dxp;
        for my $k (reverse 0 .. $#steps) {
            my $s = $steps[$k]; my $t = $s->{t};
            my $dh = $dh_next;
            if    ($a->{return_sequences}) { $dh = $dh->add($d->pad_crop2d(0, $t, 1, 1)) }
            elsif ($k == $#steps)          { $dh = $dh->add($d) }
            my ($dz_x, $dz_h, $dh_direct);
            if ($lstm) {
                my ($i, $f, $g, $o, $cp, $th) = @{$s}{qw(i f g o c_prev th)};
                my $dc = $dh->mul($o)->mul(_dtanh($th))->add($dc_next);
                $dc_next = $dc->mul($f);
                $dz_x = $dz_h = $self->_cat_ch($dc->mul($g)->mul(_dsigmoid($i)), $dc->mul($cp)->mul(_dsigmoid($f)),
                                               $dc->mul($i)->mul(_dtanh($g)), $dh->mul($th)->mul(_dsigmoid($o)));
            } else {
                my ($zg, $r, $hh, $hrh, $hp) = @{$s}{qw(z r hh hrh h_prev)};
                my $daz  = $dh->mul($hp->sub($hh))->mul(_dsigmoid($zg));
                my $dahh = $dh->mul(_one_minus($zg))->mul(_dtanh($hh));
                my $dar  = $dahh->mul($hrh)->mul(_dsigmoid($r));
                $dz_x = $self->_cat_ch($daz, $dar, $dahh);
                $dz_h = $self->_cat_ch($daz, $dar, $dahh->mul($r));
                $dh_direct = $dh->mul($zg);
            }
            my $dz2 = $dz_h->view_as([ $N, $GH ]);
            my $gU = $s->{h_prev}->view_as([ $N, $H ])->matmul($dz2, transpose_a => 1);
            $dU = $dU ? $dU->add($gU) : $gU;
            unless ($lstm) { my $gb = $dz2->reduce_sum(axis => 0); $dbh = $dbh ? $dbh->add($gb) : $gb }
            my $dhp = $dz2->matmul($U, transpose_b => 1)->view_as([ $N, 1, 1, $H ]);
            $dh_next = $lstm ? $dhp : $dhp->add($dh_direct);
            $dxp[$t] = $dz_x;
        }
        $dXp = $self->_cat_ch(@dxp)->view_as([ $N * $L, $GH ]);               # filas n·L + t, como x
    }
    my $dW  = $x->view_as([ $N * $L, $C ])->matmul($dXp, transpose_a => 1);
    my $dbx = $dXp->reduce_sum(axis => 0);
    my $dX  = $dXp->matmul($W, transpose_b => 1)->view_as([ $N, 1, $L, $C ]);
    my $db  = $lstm ? $dbx : $self->_cat_ch(map { $_->view_as([ 1, 1, 1, $GH ]) } $dbx, $dbh)->view_as([ 2, $GH ]);
    return ([ [ $n->{inputs}[0], $dX ] ], [ [ $a->{kernel}, $dW ], [ $a->{recurrent_kernel}, $dU ], [ $a->{bias}, $db ] ]);
}

# GELU exacta (como Keras gelu y BERT): x·Φ(x), Φ(x) = ½(1 + erf(x/√2)); derivada Φ(x) + x·φ(x), φ = e^(-x²/2)/√(2π)
sub _gelu { my ($x) = @_; $x->mul_scalar(0.7071067811865476)->erf->add_scalar(1)->mul($x)->mul_scalar(0.5) }
sub _gelu_backward {
    my ($x, $d) = @_;
    my $Phi = $x->mul_scalar(0.7071067811865476)->erf->add_scalar(1)->mul_scalar(0.5);
    my $phi = $x->mul($x)->mul_scalar(-0.5)->exp->mul_scalar(0.3989422804014327);
    return $d->mul($Phi->add($x->mul($phi)));
}

sub _backward_gpu {
    my ($self, %a) = @_;
    my $tape = $self->{_tape} or die "backward: llama forward(..., is_train=>1) antes";
    my $ctx  = $self->{context};
    my $TC   = 'AI::Telar::Tensor';

    # seed => { id_nodo => gradiente }: el gradiente entra en un nodo interno (p. ej. los logits antes del
    # softmax, con la entropía cruzada fusionada); out_grads puede omitirse
    my $seed = $a{seed} // {};
    my $og = $a{out_grads} // (%$seed ? [] : die "backward: out_grads requerido");
    $og = [ $og ] unless ref($og) eq 'ARRAY' && (!@$og || ref($og->[0]));
    die sprintf("backward: %d out_grads para %d salidas", scalar @$og, scalar @{ $self->{outputs} })
        unless @$og == @{ $self->{outputs} } || (!@$og && %$seed);

    # profile=>1: mide cada kernel (sincroniza tras cada llamada); profile=>2: solo el tiempo de CPU de cada llamada
    # (encolado; si una op bloquea esperando a la GPU, aparece aquí). Deja $m->{_last_bwd_profile}
    my (%prof, %pcnt);
    # profile=>3: perfil de GPU real (gpu_prof): etiqueta cada llamada, sin sincronizar
    my $P = ($a{profile} // 0) == 3
        ? sub { my ($k, $code) = @_; AI::Telar::Backend::prof_label("bwd: $k");
                my @r = $code->(); AI::Telar::Backend::prof_label('bwd: (otros)'); wantarray ? @r : $r[0] }
        : $a{profile}
        ? sub { my ($k, $code) = @_; my $t0 = time; my @r = $code->();
                $r[0]->reduce_channels->to_array_flat if blessed($r[0]) && $a{profile} != 2;   # 2: solo CPU (sin sincronizar)
                $prof{$k} += 1000*(time-$t0); $pcnt{$k}++; wantarray ? @r : $r[0] }
        : sub { $_[1]->() };
    my $vals = $tape->{vals};
    my $val  = sub { $vals->{$_[0]} // die "backward: falta valor del nodo $_[0]" };
    my (%g, %pg);
    my $acc = sub { my ($h, $k, $d) = @_; $h->{$k} = exists $h->{$k} ? $P->('acumular (add)', sub { $h->{$k}->add($d) }) : $d };

    for my $i (0..$#$og) {
        my $id = $self->{outputs}[$i];
        my $y  = $val->($id);
        my $d  = $og->[$i];
        $d = $TC->from_array($d, $ctx, [ @{ $y->shape } ]) unless blessed($d);
        die "backward: out_grad $i con shape [@{$d->shape}], salida [@{$y->shape}]"
            unless "@{$d->shape}" eq "@{$y->shape}";
        $acc->(\%g, $id, $d);
    }
    for my $id (keys %$seed) {
        my $d = $seed->{$id};
        $d = $TC->from_array($d, $ctx, [ @{ $val->($id)->shape } ]) unless blessed($d);
        $acc->(\%g, $id, $d);
    }

    my $id2node = $self->{_id2node};
    # Con parámetros congelados: solo los nodos que llevan a un parámetro entrenable necesitan gradiente
    # (need); la entrada no lo necesita. Sin congelados, todo como antes (incluido el gradiente de la entrada).
    # input_grad => 0 (lo pide train_step): la misma poda sin congelados; en entrenamiento nadie usa el
    # gradiente de la entrada y calcularlo en la primera capa es un dX completo.
    my ($need, $wantw);
    my $fr = $self->{frozen} // {};
    if (%$fr || (exists $a{input_grad} && !$a{input_grad})) {
        my %nd;
        for my $n (@{ $self->{graph}{nodes} }) {
            my $at = $n->{attrs} // {};
            my $own = grep { defined $_ && exists $self->{params}{$_} && !$fr->{$_} } @$at{qw(weight bias gamma beta)};
            $nd{ $n->{id} } = ($own || grep { $nd{$_} } @{ $n->{inputs} || [] }) ? 1 : 0;
        }
        $need  = \%nd;
        $wantw = sub { defined $_[0] && !$fr->{ $_[0] } } if %$fr;
    }
    for my $n (reverse @{ $self->{graph}{nodes} }) {
        my $id = $n->{id};
        my $ty = $n->{type};
        my $d  = delete $g{$id} or next;
        next if $need && !$need->{$id};
        my @in = @{ $n->{inputs} || [] };

        if ($ty eq 'Input') {
            my $nm = $n->{attrs}{name} // $n->{name} // 'data';
            $self->{input_grads}{$nm} = $d;
            next;
        }
        if ($tape->{skip}{$id}) { $acc->(\%g, $in[0], $d); next }

        if ($ty eq 'Convolution') {
            my $fu = $tape->{fuse}{$id} // {};
            # ReLU: máscara de la salida (y>0 ⇔ pre>0). Si hay IN, va fusionada en el backward de IN (relu_y).
            $d = $P->('relu bwd', sub { $val->($id)->relu_backward($d) }) if $fu->{relu} && !defined $fu->{in};
            if (defined $fu->{in}) {
                my $inn = $id2node->{ $fu->{in} };
                my $z   = $tape->{z}{$id} // die "backward: falta z de '$n->{name}'";
                my ($dz, $dgm, $dbt) = $P->('IN bwd', sub { $z->instance_norm_bwd($d, gamma => $inn->{_G}, eps => $inn->{_eps},
                                                                             ($fu->{relu} ? (relu_y => $val->($id)) : ())) });
                $acc->(\%pg, $inn->{attrs}{gamma}, $dgm);
                $acc->(\%pg, $inn->{attrs}{beta},  $dbt);
                $d = $dz;
            }
            my $x = $val->($in[0]);
            my %so = (stride => $n->{_stride}, padding => $n->{_pad}, dilation => $n->{_dilate});
            my $K = join("x", @{ $n->{_W}->shape }[0,1]);
            $acc->(\%g,  $in[0],             $P->("conv dX $K", sub { $x->conv2d_backward_dx($n->{_W}, $d, %so) }))
                unless $need && !$need->{ $in[0] };
            $acc->(\%pg, $n->{attrs}{weight}, $P->("conv dW $K", sub { $x->conv2d_backward_dw($n->{_W}, $d, %so) }))
                unless $wantw && !$wantw->($n->{attrs}{weight});
            $acc->(\%pg, $n->{attrs}{bias},   $P->('db (reduce)', sub { $d->reduce_channels }))
                if defined $n->{_B} && !($wantw && !$wantw->($n->{attrs}{bias}));
        }
        elsif ($ty eq 'InstanceNorm') {
            my $fu = $tape->{fuse}{$id} // {};
            my ($dx, $dgm, $dbt) = $P->('IN bwd', sub { $val->($in[0])->instance_norm_bwd($d, gamma => $n->{_G}, eps => $n->{_eps},
                                                              ($fu->{relu} ? (relu_y => $val->($id)) : ())) });   # ReLU fusionada
            $acc->(\%pg, $n->{attrs}{gamma}, $dgm);
            $acc->(\%pg, $n->{attrs}{beta},  $dbt);
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'Activation') {
            my $t = $n->{_act} // 'relu';
            my $y = $val->($id);
            my $dx;
            if    ($t eq 'relu')    { $dx = $P->('relu bwd', sub { $y->relu_backward($d) }) }
            elsif ($t eq 'sigmoid') { my $dy = $d->mul($y); $dx = $dy->sub($dy->mul($y)) }   # d·y(1-y)
            elsif ($t eq 'tanh')    { $dx = $d->sub($d->mul($y)->mul($y)) }                  # d·(1-y²)
            elsif ($t eq 'softmax') { $dx = $P->('softmax bwd', sub { $y->softmax_ch_backward($d) }) }
            elsif ($t eq 'gelu')    { $dx = $P->('gelu bwd', sub { _gelu_backward($val->($in[0]), $d) }) }
            elsif ($t eq 'relu6')   { $dx = $y->mul_scalar(-1)->add_scalar(6)->relu_backward($y->relu_backward($d)) }   # d si 0 < y < 6
            else  { die "backward: Activation '$t' sin backward" }
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'L2NormCh') {
            $acc->(\%g, $in[0], $P->('l2norm bwd', sub { $val->($in[0])->l2norm_channels_backward($d, eps => $n->{_eps}) }));
        }
        elsif ($ty eq 'Pooling') {
            $acc->(\%g, $in[0], $P->('pool bwd', sub { $val->($in[0])->pool2d_backward($d, %{ $n->{_pool} }) }));
        }
        elsif ($ty eq 'BatchNorm') {
            my $fu = $tape->{fuse}{$id} // {};
            my ($dx, $dgm, $dbt) = $P->('BN bwd', sub { $val->($in[0])->batch_norm_backward($d,
                gamma => $self->{params}{ $n->{attrs}{gamma} }, stats => $fu->{stats},
                ($fu->{relu} ? (relu_y => $val->($id)) : ())) });
            $acc->(\%pg, $n->{attrs}{gamma}, $dgm);
            $acc->(\%pg, $n->{attrs}{beta},  $dbt);
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'Dropout') {                                  # misma máscara (misma semilla) sobre dY
            my $seed = $tape->{seed}{$id};
            $acc->(\%g, $in[0], defined $seed ? $P->('dropout bwd', sub { $d->dropout($n->{attrs}{p}, $seed) }) : $d);
        }
        elsif ($ty =~ /^(Embedding|LayerNorm|Permute|BatchMatMul|RNN|AttentionMask)$/) {
            my ($gi, $gp) = $P->("$ty bwd", sub { $self->_seq_node_bwd($n, $d, $val, $tape->{fuse}{$id}) });
            $acc->(\%g,  @$_) for @$gi;
            $acc->(\%pg, @$_) for @$gp;
        }
        elsif ($ty eq 'UpSampling2x') {                             # adjunto: suma de cada bloque 2x2
            $acc->(\%g, $in[0], $P->('upsample bwd', sub { $d->upsample2x_backward }));
        }
        elsif ($ty eq 'PadCrop2D') {                                # adjunto: la misma ventana con (-top, -left)
            my ($a, $xs) = ($n->{attrs}, $val->($in[0])->shape);
            $acc->(\%g, $in[0], $P->('pad_crop bwd', sub { $d->pad_crop2d(-$a->{top}, -$a->{left}, $xs->[1], $xs->[2]) }));
        }
        elsif ($ty eq 'Reshape') {                                  # el gradiente vuelve a la forma de la entrada
            $acc->(\%g, $in[0], $d->view_as($val->($in[0])->shape));
        }
        elsif ($ty eq 'ElemwiseAdd') {
            my $ny = 1; $ny *= $_ for @{ $d->shape };
            for my $k (@in) {
                my $s = $val->($k)->shape; my $nk = 1; $nk *= $_ for @$s;
                if    ($nk == $ny)      { $acc->(\%g, $k, $d) }
                elsif ($nk == $s->[-1]) { $acc->(\%g, $k, $d->reduce_channels) }                # bias [C]
                else  { die "backward: ElemwiseAdd con broadcast [@$s] no soportado" }
            }
        }
        elsif ($ty eq 'ConcatCh' || $ty eq 'Concat') {
            my $axis = $n->{attrs}{axis} // 3;
            die "backward: $ty axis=$axis no soportado (solo 3)" unless $axis == 3;
            my ($sa, $sb, $ys) = map { $val->($_)->shape } ($in[0], $in[1], $id);
            for my $s ($sa, $sb) {
                die "backward: $ty '$n->{name}' recortó H/W en el forward; backward del recorte no soportado"
                    unless $s->[1] == $ys->[1] && $s->[2] == $ys->[2];
            }
            $acc->(\%g, $in[0], $P->('split concat', sub { $d->slice_channels(0,        $sa->[3]) }));
            $acc->(\%g, $in[1], $P->('split concat', sub { $d->slice_channels($sa->[3], $sb->[3]) }));
        }
        elsif ($ty eq 'Deconvolution') {
            my $impl = lc($n->{attrs}{impl} // 'auto');
            my $x = $val->($in[0]);
            my ($dx, $dw, $db);
            if ($impl eq 'native' && $x->can('deconv2d')) {
                ($dx, $dw, $db) = $P->('deconv bwd (dX+dW+db)', sub { $x->deconv2d_backward($n->{_W}, $d, stride => $n->{_stride}, padding => $n->{_pad}) });
            } else {   # emulada: upsample2x + conv SAME stride 1
                my $up = $x->upsample2x;
                my %so = (stride => [1,1], padding => 'SAME');
                my $dup = $up->conv2d_backward_dx($n->{_W}, $d, %so);
                $dw = $up->conv2d_backward_dw($n->{_W}, $d, %so);
                $db = $d->reduce_channels;
                $dx = $dup->upsample2x_backward;
            }
            $acc->(\%pg, $n->{attrs}{weight}, $dw);
            $acc->(\%pg, $n->{attrs}{bias},   $db) if defined $n->{_B};
            $acc->(\%g, $in[0], $dx);
        }
        else {
            die "backward: op '$ty' sin backward";
        }
    }

    delete $self->{_tape};
    $self->{_last_bwd_profile} = { ms => \%prof, n => \%pcnt } if $a{profile} && $a{profile} != 3;
    $self->_mask_grads(\%pg);
    $self->{grads} = \%pg;
    return \%pg;
}

# Referencia host (fase A): out_grads Tensor o arrayref plano, alineados con outputs.
# Devuelve { param => arrayref plano } y deja también $m->{grads} y $m->{input_grads}.
sub _backward_host {
    my ($self, %a) = @_;
    my $tape = $self->{_tape} or die "backward: llama forward(..., is_train=>1) antes";
    require AI::Telar::Backward;
    my $B = 'AI::Telar::Backward';

    my $seed = $a{seed} // {};
    my $og = $a{out_grads} // (%$seed ? [] : die "backward: out_grads requerido");
    $og = [ $og ] unless ref($og) eq 'ARRAY' && (!@$og || ref($og->[0]));
    die sprintf("backward: %d out_grads para %d salidas", scalar @$og, scalar @{ $self->{outputs} })
        unless @$og == @{ $self->{outputs} } || (!@$og && %$seed);

    my $vals = $tape->{vals};
    my %H;   # caché host de los valores de la cinta
    my $val   = sub { my $id = shift; $H{$id} //= ($vals->{$id} // die "backward: falta valor del nodo $id")->to_array_flat };
    my $shape = sub { [ @{ $vals->{$_[0]}->shape } ] };
    my $flat  = sub { my $v = shift; blessed($v) ? $v->to_array_flat : [ @$v ] };

    my (%g, %pg);   # gradientes por nodo y por parámetro
    my $acc = sub {
        my ($h, $k, $d) = @_;
        if (my $e = $h->{$k}) { $e->[$_] += $d->[$_] for 0..$#$d } else { $h->{$k} = [ @$d ] }
    };

    for my $i (0..$#$og) {
        my $id = $self->{outputs}[$i];
        my $d  = $flat->($og->[$i]);
        my $n  = scalar @{ $val->($id) };
        die "backward: out_grad $i tiene ".scalar(@$d)." elementos, salida $n" unless @$d == $n;
        $acc->(\%g, $id, $d);
    }
    $acc->(\%g, $_, $flat->($seed->{$_})) for keys %$seed;

    my $id2node = $self->{_id2node};
    for my $n (reverse @{ $self->{graph}{nodes} }) {
        my $id = $n->{id};
        my $ty = $n->{type};
        my $d  = delete $g{$id} or next;     # a este nodo no llega gradiente
        my @in = @{ $n->{inputs} || [] };

        if ($ty eq 'Input') {
            my $nm = $n->{attrs}{name} // $n->{name} // 'data';
            $self->{input_grads}{$nm} = $d;
            next;
        }
        # nodos absorbidos por una fusión: identidad (el nodo cabeza hace todo el backward)
        if ($tape->{skip}{$id}) { $acc->(\%g, $in[0], $d); next }

        if ($ty eq 'Convolution') {
            my $fu = $tape->{fuse}{$id} // {};
            $d = $B->can('relu_bwd')->($d, $val->($id)) if $fu->{relu};
            if (defined $fu->{in}) {
                my $inn = $id2node->{ $fu->{in} };
                my $z   = $tape->{z}{$id} // die "backward: falta z de '$n->{name}'";
                my ($dz, $dgm, $dbt) = $B->can('instance_norm_bwd')->(
                    $z->to_array_flat, [ @{ $z->shape } ], $d, $inn->{_G}->to_array_flat, $inn->{_eps});
                $acc->(\%pg, $inn->{attrs}{gamma}, $dgm);
                $acc->(\%pg, $inn->{attrs}{beta},  $dbt);
                $d = $dz;
            }
            my ($dx, $dw, $db) = $B->can('conv2d_bwd')->(
                $val->($in[0]), $shape->($in[0]), $n->{_W}->to_array_flat, [ @{ $n->{_W}->shape } ],
                $d, $shape->($id), $n->{_stride}, $n->{_pad}, $n->{_dilate});
            $acc->(\%pg, $n->{attrs}{weight}, $dw);
            $acc->(\%pg, $n->{attrs}{bias},   $db) if defined $n->{_B};
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'InstanceNorm') {
            my $fu = $tape->{fuse}{$id} // {};
            $d = $B->can('relu_bwd')->($d, $val->($id)) if $fu->{relu};
            my ($dx, $dgm, $dbt) = $B->can('instance_norm_bwd')->(
                $val->($in[0]), $shape->($in[0]), $d, $n->{_G}->to_array_flat, $n->{_eps});
            $acc->(\%pg, $n->{attrs}{gamma}, $dgm);
            $acc->(\%pg, $n->{attrs}{beta},  $dbt);
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'Activation') {
            my $t = $n->{_act} // 'relu';
            if ($t eq 'softmax') { $acc->(\%g, $in[0], $B->can('softmax_ch_bwd')->($val->($id), $d, $shape->($id)->[-1])); next }
            if ($t eq 'gelu') {                                    # con Tensores (las mismas ops que la GPU)
                my $X = $vals->{ $in[0] };
                my $dT = AI::Telar::Tensor->from_array($d, $self->{context}, $shape->($id));
                $acc->(\%g, $in[0], _gelu_backward($X, $dT)->to_array_flat); next;
            }
            if ($t eq 'relu6') { my $y = $val->($id); $acc->(\%g, $in[0], [ map { $y->[$_] > 0 && $y->[$_] < 6 ? $d->[$_] : 0 } 0 .. $#$d ]); next }
            my $fn = { relu => 'relu_bwd', sigmoid => 'sigmoid_bwd', tanh => 'tanh_bwd' }->{$t}
                // die "backward: Activation '$t' sin backward";
            $acc->(\%g, $in[0], $B->can($fn)->($d, $val->($id)));
        }
        elsif ($ty eq 'L2NormCh') {
            $acc->(\%g, $in[0], $B->can('l2norm_ch_bwd')->($val->($in[0]), $d, $shape->($in[0])->[-1], $n->{_eps}));
        }
        elsif ($ty eq 'Dropout') {
            my $seed = $tape->{seed}{$id};
            $acc->(\%g, $in[0], defined $seed ? $B->can('dropout')->($d, $n->{attrs}{p}, $seed) : $d);
        }
        elsif ($ty eq 'BatchNorm') {
            my ($N, $H, $W, $C) = @{ $shape->($in[0]) };
            $d = $B->can('relu_bwd')->($d, $val->($id)) if ($tape->{fuse}{$id} // {})->{relu};
            my ($dx, $dgm, $dbt) = $B->can('instance_norm_bwd')->($val->($in[0]), [1, $N*$H, $W, $C], $d,
                                       $self->{params}{ $n->{attrs}{gamma} }->to_array_flat, $n->{_eps});
            $acc->(\%pg, $n->{attrs}{gamma}, $dgm);
            $acc->(\%pg, $n->{attrs}{beta},  $dbt);
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'Pooling') {
            my $p = $n->{_pool};
            $acc->(\%g, $in[0], $B->can('pool2d_bwd')->($val->($in[0]), $shape->($in[0]), $d, $p->{mode},
                                                       $p->{kernel}, $p->{stride}, $p->{padding}, $p->{count_include_pad}));
        }
        elsif ($ty =~ /^(Embedding|LayerNorm|Permute|BatchMatMul|RNN|AttentionMask)$/) {   # con Tensores (mismas ops que la GPU)
            my $dT = AI::Telar::Tensor->from_array($d, $self->{context}, $shape->($id));
            my ($gi, $gp) = $self->_seq_node_bwd($n, $dT, sub { $vals->{$_[0]} }, $tape->{fuse}{$id});
            $acc->(\%g,  $_->[0], $_->[1]->to_array_flat) for @$gi;
            $acc->(\%pg, $_->[0], $_->[1]->to_array_flat) for @$gp;
        }
        elsif ($ty eq 'UpSampling2x') {
            $acc->(\%g, $in[0], $B->can('upsample2x_bwd')->($d, $shape->($in[0])));
        }
        elsif ($ty eq 'PadCrop2D') {
            my ($a, $xs) = ($n->{attrs}, $shape->($in[0]));
            my ($dx) = $B->can('pad_crop2d')->($d, $shape->($id), -$a->{top}, -$a->{left}, $xs->[1], $xs->[2]);
            $acc->(\%g, $in[0], $dx);
        }
        elsif ($ty eq 'Reshape') {                                  # arreglos planos: mismo orden, identidad
            $acc->(\%g, $in[0], $d);
        }
        elsif ($ty eq 'ElemwiseAdd') {
            my $ny = scalar @$d;
            for my $k (@in) {
                my $s = $shape->($k); my $nk = 1; $nk *= $_ for @$s;
                if    ($nk == $ny)        { $acc->(\%g, $k, $d) }
                elsif ($nk == $s->[-1])   { $acc->(\%g, $k, $B->can('sum_channels')->($d, $nk)) }   # bias [C]
                else  { die "backward: ElemwiseAdd con broadcast [@$s] no soportado" }
            }
        }
        elsif ($ty eq 'ConcatCh' || $ty eq 'Concat') {
            my $axis = $n->{attrs}{axis} // 3;
            die "backward: $ty axis=$axis no soportado (solo 3)" unless $axis == 3;
            my ($sa, $sb, $ys) = ($shape->($in[0]), $shape->($in[1]), $shape->($id));
            for my $s ($sa, $sb) {
                die "backward: $ty '$n->{name}' recortó H/W en el forward; backward del recorte no soportado"
                    unless $s->[1] == $ys->[1] && $s->[2] == $ys->[2];
            }
            my ($da, $db) = $B->can('concat_ch_bwd')->($d, $sa, $sb);
            $acc->(\%g, $in[0], $da);
            $acc->(\%g, $in[1], $db);
        }
        elsif ($ty eq 'Deconvolution') {
            my $impl = lc($n->{attrs}{impl} // 'auto');
            my ($xs, $ws) = ($shape->($in[0]), [ @{ $n->{_W}->shape } ]);
            my ($dx, $dw, $db);
            if ($impl eq 'native' && AI::Telar::Backend::tensor_class()->can('deconv2d')) {
                ($dx, $dw, $db) = $B->can('deconv2d_bwd')->(
                    $val->($in[0]), $xs, $n->{_W}->to_array_flat, $ws, $d, $shape->($id), $n->{_stride}, $n->{_pad});
            } else {   # emulada: upsample2x + conv SAME stride 1
                my ($up, $us) = $B->can('upsample2x')->($val->($in[0]), $xs);
                my $dup;
                ($dup, $dw, $db) = $B->can('conv2d_bwd')->(
                    $up, $us, $n->{_W}->to_array_flat, $ws, $d, $shape->($id), [1,1], 'SAME');
                $dx = $B->can('upsample2x_bwd')->($dup, $xs);
            }
            $acc->(\%pg, $n->{attrs}{weight}, $dw);
            $acc->(\%pg, $n->{attrs}{bias},   $db) if defined $n->{_B};
            $acc->(\%g, $in[0], $dx);
        }
        else {
            die "backward: op '$ty' sin backward";
        }
    }

    delete $self->{_tape};    # libera la cinta (mt_tensor_free vía refcount)
    $self->_mask_grads(\%pg);
    $self->{grads} = \%pg;
    return \%pg;
}

# SGD simple (fase A, host): theta -= lr * grad
sub update_sgd {
    my ($self, %a) = @_;
    my $lr = $a{lr} // die "update_sgd: lr requerido";
    my $gr = $self->{grads} or die "update_sgd: no hay gradientes (llama backward antes)";
    for my $name (sort keys %$gr) {
        next if $self->{frozen}{$name};
        my $th = $self->{params}{$name} or die "update_sgd: parámetro '$name' no existe";
        my $v  = $th->to_array_flat;
        my $gv = blessed($gr->{$name}) ? $gr->{$name}->to_array_flat : $gr->{$name};
        $self->set_param($name, [ map { $v->[$_] - $lr*$gv->[$_] } 0..$#$v ]);
    }
    return $self;
}

# Reemplaza los valores de un parámetro (arrayref plano), lo deja en GPU y actualiza los nodos.
# set_param($name, \@valores) o set_param($name, $pdl): valores en orden row-major de la forma del parámetro
# (p. ej. [KH, KW, Cin, Cout] para una convolución). Con un PDL los bytes se copian directo, sin lista de Perl.
sub set_param {
    my ($self, $name, $flat) = @_;
    my $old = $self->{params}{$name} or die "set_param: parámetro '$name' no existe";
    my $shape = [ @{ $old->shape } ];
    my $n = 1; $n *= $_ for @$shape;
    my $t;
    if (blessed($flat) && $flat->isa('PDL')) {
        die "set_param: '$name' espera $n valores, recibió " . $flat->nelem . "\n" unless $flat->nelem == $n;
        $t = AI::Telar::Tensor->from_pdl_packed($flat, $self->{context}, $shape);
    } else {
        die "set_param: '$name' espera $n valores, recibió ".scalar(@$flat) unless @$flat == $n;
        $t = AI::Telar::Tensor->from_array($flat, $self->{context}, $shape);
    }
    $t->to_device;
    $self->{params}{$name} = $t;
    for my $nd (@{ $self->{graph}{nodes} }) {
        my $at = $nd->{attrs} or next;
        my $ty = $nd->{type} // '';
        if ($ty eq 'Convolution' || $ty eq 'Deconvolution') {
            $nd->{_W} = $t if ($at->{weight} // '') eq $name;
            $nd->{_B} = $t if ($at->{bias}   // '') eq $name;
        } elsif ($ty eq 'InstanceNorm') {
            $nd->{_G}    = $t if ($at->{gamma} // '') eq $name;
            $nd->{_BETA} = $t if ($at->{beta}  // '') eq $name;
        }
    }
    return $t;
}


# =============================
# Fase B (docs/DISENO-backward-grafo.md §5–6): pérdida MSE con máscara y Adam en GPU, train_step.
# Cada ruta GPU cae a host si no aplica (Intel/legacy) y lo registra en fallback_stats.
# =============================

sub _as_tensor_shaped {
    my ($v, $ctx, $shape) = @_;
    return $v if blessed($v) && $v->isa('AI::Telar::Tensor');
    die "se esperaba Tensor o arrayref plano" unless ref($v) eq 'ARRAY';
    return AI::Telar::Tensor->from_array($v, $ctx, $shape);
}

# ($L, $dP) = $m->mse_mask_loss($P, $T, $M, no_loss=>0)
#   P Tensor [N,H,W,C]; T [N,H,W,C] y M [N,H,W,1] como Tensor o arrayref plano.
#   L = Σ M(P-T)² / (C·ΣM);  dP Tensor GPU (o arrayref si cayó a host). no_loss=>1 no lee L (sin sincronizar).
#   grad_beta=>β: + β·(gradientes espaciales enmascarados), igual que la pérdida combinada de MXNet.
# Pérdidas de regresión con máscara, con ops de tensores (2026-12-08); mismo denominador que mse_mask_loss (C·Σm):
#   mae:   L = Σ m·|d| / den,                         dP = m·sign(d) / den
#   huber: L = Σ m·(½q² + δ(|d| - q)) / den, q = min(|d|, δ);   dP = m·clip(d, -δ, δ) / den   (δ = 1, como Keras)
sub reg_loss {
    my ($self, $P, $T, $M, %o) = @_;
    my $ctx = $self->{context};
    my $ps  = [ @{ $P->shape } ];
    my ($N, $H, $W, $C) = @$ps;
    my $Tt = _as_tensor_shaped($T, $ctx, $ps);
    my $Mt = _as_tensor_shaped($M, $ctx, [ $N, $H, $W, 1 ]);
    my $sm = ref($M) eq 'ARRAY' ? do { my $x = 0; $x += $_ for @$M; $x } : $Mt->reduce_channels->to_array_flat->[0];
    my $den = $C * $sm; $den = 1e-8 if $den < 1e-8;
    my $d = $P->sub($Tt);
    my ($e, $g);
    if ($o{type} eq 'mae') { ($e, $g) = ($d->abs, $d->sign) }
    else {
        my $dl = $o{delta} // 1.0;
        my $a  = $d->abs; my $q = $a->minimum($dl);
        $e = $q->mul($q)->mul_scalar(0.5)->add($a->sub($q)->mul_scalar($dl));
        $g = $d->minimum($dl)->maximum(-$dl);
    }
    my $L = $e->mul($Mt)->reduce_sum->to_array_flat->[0] / $den;
    return ($L, $g->mul($Mt)->mul_scalar(1 / $den));
}

sub mse_mask_loss {
    my ($self, $P, $T, $M, %o) = @_;
    my $ctx = $self->{context};
    my $ps  = [ @{ $P->shape } ];
    my ($N,$H,$W,$C) = @$ps;
    my $Tt = _as_tensor_shaped($T, $ctx, $ps);
    my $Mt = _as_tensor_shaped($M, $ctx, [$N,$H,$W,1]);
    # grad_beta => β: pérdida combinada de MXNet (MSE enmascarado + β·gradientes espaciales enmascarados)
    if (my $beta = $o{grad_beta}) {
        if (my ($dP, $pt) = $P->masked_loss_gpu($Tt, $Mt, $beta)) {
            my $L;
            unless ($o{no_loss}) { $L = 0; $L += $_ for @{ $pt->to_array_flat } }
            return ($L, $dP);
        }
        AI::Telar::Backend::fallback_hit('masked_loss');
        require AI::Telar::Backward;
        return AI::Telar::Backward::masked_combined_loss(
            $P->to_array_flat, $Tt->to_array_flat, (ref($M) eq 'ARRAY' ? $M : $Mt->to_array_flat), $ps, $beta);
    }
    # ΣM: en host si M es arrayref; si es Tensor, reducción en GPU (no copia la máscara a Perl)
    my $mflat = ref($M) eq 'ARRAY' ? $M : undef;
    my $sm = 0;
    if ($mflat) { $sm += $_ for @$mflat } else { $sm = $Mt->reduce_channels->to_array_flat->[0] }
    my $den = $C*$sm; $den = 1e-8 if $den < 1e-8;

    if (my ($dP, $pt) = $P->mse_mask_gpu($Tt, $Mt, 1/$den)) {
        my $L;
        unless ($o{no_loss}) { my $s = 0; $s += $_ for @{ $pt->to_array_flat }; $L = $s/$den }
        return ($L, $dP);
    }
    AI::Telar::Backend::fallback_hit('mse_mask');
    require AI::Telar::Backward;
    return AI::Telar::Backward::mse_mask($P->to_array_flat, $Tt->to_array_flat, ($mflat // $Mt->to_array_flat), $ps);
}

# Entropía cruzada fusionada con softmax, sobre los logits (estable: dZ = (softmax - y)/Σm).
#   ($L, $dZ, $acc, $id_logits) = $m->softmax_ce_loss($P, $T, $M, sparse => 1, from_logits => 0)
# $P: salida del forward. Si from_logits => 0, la salida debe ser Activation(softmax) y los logits son su
# entrada (de la cinta: forward con is_train => 1); el gradiente se inyecta ahí con backward(seed => ...).
# $T: sparse => [..,1] con el índice de clase; si no, one-hot [..,K]. $M: pesos por fila [..,1] (o undef).
# pérdida y exactitud de una entropía cruzada pendiente: pares (pérdida, acierto) por muestra en la GPU
sub _ce_read {
    my ($p) = @_;
    my @pv = unpack 'f*', $p->{pt}->to_packed;                     # espera a la GPU
    my ($L, $acc) = (0, 0);
    for (my $i = 0; $i < @pv; $i += 2) { $L += $pv[$i]; $acc += $pv[$i+1] }
    return ($L / $p->{den}, $acc / $p->{den});
}

sub softmax_ce_loss {
    my ($self, $P, $T, $M, %o) = @_;
    my $ctx    = $self->{context};
    my $sparse = $o{sparse} // 1;
    my ($Z, $zid) = ($P, $self->{outputs}[0]);
    unless ($o{from_logits}) {
        my $on = $self->{_id2node}{ $zid };
        die "softmax_ce_loss: la salida no es Activation(softmax); usa from_logits => 1 si entrega logits\n"
            unless $on && $on->{type} eq 'Activation' && ($on->{_act} // '') eq 'softmax';
        my $tape = $self->{_tape} or die "softmax_ce_loss: falta la cinta (forward con is_train => 1)\n";
        $zid = $on->{inputs}[0];
        $Z   = $tape->{vals}{$zid} // die "softmax_ce_loss: falta el valor de los logits\n";
    }
    my $zs = [ @{ $Z->shape } ];
    my $K  = $zs->[-1];
    my $tsh = [ @{$zs}[0..$#$zs-1], ($sparse ? 1 : $K) ];
    my $Tt = _as_tensor_shaped($T, $ctx, $tsh);
    my $Mt = defined $M ? _as_tensor_shaped($M, $ctx, [ @{$zs}[0..$#$zs-1], 1 ]) : undef;
    my $R  = 1; $R *= $zs->[$_] for 0..$#$zs-1;
    my $den = $Mt ? $Mt->reduce_channels->to_array_flat->[0] : $R;
    $den = 1e-8 if $den < 1e-8;
    if (my ($dZ, $pt) = $Z->softmax_ce_gpu($Tt, $Mt, $sparse, 1/$den)) {
        # defer => 1: no se lee la pérdida (leerla espera a la GPU); se devuelve pendiente y se lee con
        # _ce_read cuando convenga, p. ej. al final de la época. Así la CPU sigue encolando pasos.
        return ({ pt => $pt, den => $den }, $dZ, undef, $zid) if $o{defer};
        my ($L, $acc) = _ce_read({ pt => $pt, den => $den });
        return ($L, $dZ, $acc, $zid);
    }
    AI::Telar::Backend::fallback_hit('softmax_ce');
    require AI::Telar::Backward;
    my ($L, $dz, $acc) = AI::Telar::Backward::softmax_ce($Z->to_array_flat, $K, $Tt->to_array_flat, $sparse,
                                                             ($Mt ? $Mt->to_array_flat : undef));
    return ($L, AI::Telar::Tensor->from_array($dz, $ctx, $zs), $acc, $zid);
}

# Entropía cruzada binaria. Con from_logits => 0 la salida del modelo debe ser Activation(sigmoid): la pérdida
# se calcula sobre su entrada (los logits z), de forma estable, y el gradiente se inyecta ahí:
#   L = Σ m·(max(z,0) − z·t + log(1 + e^(−|z|))) / (C·Σm)        dL/dz = m·(σ(z) − t) / (C·Σm)
# $M: pesos [N,H,W,1] (por píxel/fila), se aplican a los C canales. Devuelve (L, dZ, id del nodo de los logits).
sub sigmoid_bce_loss {
    my ($self, $P, $T, $M, %o) = @_;
    my ($Z, $zid) = ($P, $self->{outputs}[0]);
    unless ($o{from_logits}) {
        my $on = $self->{_id2node}{ $zid };
        die "sigmoid_bce_loss: la salida no es Activation(sigmoid); usa from_logits => 1 si entrega logits\n"
            unless $on && $on->{type} eq 'Activation' && ($on->{_act} // '') eq 'sigmoid';
        my $tape = $self->{_tape} or die "sigmoid_bce_loss: falta la cinta (forward con is_train => 1)\n";
        $zid = $on->{inputs}[0];
        $Z   = $tape->{vals}{$zid} // die "sigmoid_bce_loss: falta el valor de los logits\n";
    }
    my ($L, $dZ) = _bce_logits($Z, $T, $M, $self->{context});
    return ($L, $dZ, $zid);
}

# núcleo de sigmoid_bce_loss sobre tensores (también lo usa t/72): ($L, $dZ)
sub _bce_logits {
    my ($Z, $T, $M, $ctx) = @_;
    my $zs = [ @{ $Z->shape } ];
    my $C  = $zs->[-1];
    my $Tt = _as_tensor_shaped($T, $ctx, $zs);
    my $Mt = _as_tensor_shaped($M, $ctx, [ @{$zs}[0 .. $#$zs - 1], 1 ]);
    my $sm = $Mt->reduce_sum->to_packed; $sm = unpack('f', $sm);
    my $den = $C * $sm; $den = 1e-8 if $den < 1e-8;
    my $Mw  = $Mt->_ew2(1 / $den, 'mul');                                        # m / (C·Σm)
    my $dZ  = $Z->_ew1('sigmoid')->_ew2($Tt, 'sub')->_ew2($Mw, 'mul');          # broadcast [..,1] sobre C
    my $soft = $Z->_ew1('abs')->_ew1('neg')->_ew1('exp')->_ew2(1, 'add')->_ew1('log');   # log(1 + e^-|z|)
    my $per  = $Z->_ew1('relu')->_ew2($Z->_ew2($Tt, 'mul'), 'sub')->_ew2($soft, 'add');
    my $L    = unpack('f', $per->_ew2($Mw, 'mul')->reduce_sum->to_packed);
    return ($L, $dZ);
}

# $m->init_optimizer(optimizer=>'adam', lr=>1e-3, beta1=>0.9, beta2=>0.999, eps=>1e-8)   o   optimizer=>'sgd'
# lr: número, o un scheduler (objeto con ->at($paso), o sub { my $paso = shift; ... }) evaluado en cada update.
# adamw: weight_decay desacoplado (θ ← θ·(1 - lr·wd) antes del paso de Adam), como Keras/PyTorch AdamW.
sub init_optimizer {
    my ($self, %a) = @_;
    my $type = lc($a{optimizer} // 'adam');
    die "init_optimizer: optimizador '$type' no soportado (adam|adamw|sgd|rmsprop)" unless $type =~ /^(adam|adamw|sgd|rmsprop)$/;
    # RMSprop (Keras, momentum 0, sin centrar) = el paso de Adam con beta1 = 0, beta2 = rho y sin corrección de sesgo:
    #   v = rho·v + (1 - rho)·g²;  θ -= lr·g / (sqrt(v) + eps)
    %a = (%a, beta1 => 0, beta2 => $a{beta2} // 0.9, eps => $a{eps} // 1e-7) if $type eq 'rmsprop';
    my $lr = $a{lr} // 1e-3;
    my $sched = ref($lr) eq 'CODE' ? $lr : (blessed($lr) && $lr->can('at')) ? sub { $lr->at(@_) } : undef;
    my %o = (type => $type, lr => ($sched ? $sched->(0) : $lr), sched => $sched,
             wd => ($type eq 'adamw' ? ($a{weight_decay} // 0.004) : 0),
             b1 => $a{beta1} // 0.9, b2 => $a{beta2} // 0.999,
             eps => $a{eps} // 1e-8, t => 0, m => {}, v => {});
    if ($type ne 'sgd') {
        for my $name (sort keys %{ $self->{params} }) {
            next if $self->{frozen}{$name};                         # congelado: sin estados de Adam
            $self->_adam_slots(\%o, $name);
        }
    }
    $self->{_opt} = \%o;
    return $self;
}

# Copia propia del parámetro en GPU (no vista; Adam lo actualiza en el lugar) y sus estados m, v en cero.
# Con PDL: sin listas de Perl (ResNet-18 tiene 11,7 M de valores).
sub _adam_slots {
    my ($self, $o, $name) = @_;
    require PDL::Lite;                                              # carga PDL sin importar símbolos (require PDL no basta)
    my $ctx = $self->{context};
    my $th0 = $self->{params}{$name};
    my $shape = [ @{ $th0->shape } ];
    my $n = 1; $n *= $_ for @$shape;
    my $p = PDL->zeroes($n)->float;                                # sin PDL::float(): require PDL no lo define
    ${ $p->get_dataref } = $th0->to_packed;
    $p->upd_data;
    $self->set_param($name, $p);
    for my $k (qw(m v)) {
        $o->{$k}{$name} = AI::Telar::Tensor->from_pdl_packed(PDL->zeroes($n)->float, $ctx, $shape)->to_device;
    }
}

# Congelar parámetros (transfer learning): el optimizador no los cambia y, si hay alguno congelado, el
# backward solo calcula los gradientes que llevan a un parámetro entrenable.
#   $m->freeze(@nombres); $m->unfreeze(@nombres); $m->unfreeze;  (sin nombres: todos)
#   $m->frozen_params  -> lista ordenada;  $m->trainable_params -> lista ordenada
sub freeze {
    my ($self, @names) = @_;
    for (@names) { die "freeze: parámetro '$_' no existe\n" unless exists $self->{params}{$_}; $self->{frozen}{$_} = 1 }
    return $self;
}
sub unfreeze {
    my ($self, @names) = @_;
    @names = keys %{ $self->{frozen} // {} } unless @names;
    delete $self->{frozen}{$_} for @names;
    return $self;
}
sub frozen_params    { my ($self) = @_; my @l = sort grep { $self->{frozen}{$_} } keys %{ $self->{params} }; @l }    # escalar: cantidad
sub trainable_params { my ($self) = @_; my @l = sort grep { !$self->{frozen}{$_} } keys %{ $self->{params} }; @l }

# Aplica el optimizador con $m->{grads} (de backward). lr=> opcional para cambiarlo en caliente.
sub update {
    my ($self, %a) = @_;
    my $o  = $self->{_opt} or die "update: llama init_optimizer antes";
    $o->{lr} = $o->{sched}->($o->{t}) if $o->{sched};                  # scheduler: lr del paso actual
    $o->{lr} = $a{lr} if defined $a{lr};
    if ($o->{type} eq 'sgd') { $o->{t}++; return $self->update_sgd(lr => $o->{lr}) }

    my $gr = $self->{grads} or die "update: no hay gradientes (llama backward antes)";
    my $t  = ++$o->{t};
    my $wd = $o->{wd} // 0;
    my ($lr, $b1, $b2, $eps) = @{$o}{qw(lr b1 b2 eps)};
    my $ctx = $self->{context};
    for my $name (sort keys %$gr) {
        next if $self->{frozen}{$name};
        $self->_adam_slots($o, $name) unless $o->{m}{$name};
        # contador de pasos propio de cada parámetro: uno descongelado a mitad del entrenamiento empieza en 1
        # (corrección de sesgo de Adam correcta); si todos se actualizan siempre, es igual al contador global.
        my $tp = ++$o->{tp}{$name};
        my ($c1, $c2) = $o->{type} eq 'rmsprop' ? (1, 1) : (1/(1 - $b1**$tp), 1/(1 - $b2**$tp));
        my $th = $self->{params}{$name} or die "update: parámetro '$name' no existe";
        my $g  = $gr->{$name};
        my $G  = blessed($g) ? $g : AI::Telar::Tensor->from_array($g, $ctx, [ @{ $th->shape } ]);
        my ($M, $V) = ($o->{m}{$name}, $o->{v}{$name});
        next if $th->adam_step_gpu($G, $M, $V, $lr, $b1, $b2, $eps, $c1, $c2, $wd);

        # host (Intel/legacy o tensores que no están en la GPU)
        AI::Telar::Backend::fallback_hit('adam_step');
        my ($tv, $gv, $mv, $vv) = map { $_->to_array_flat } ($th, $G, $M, $V);
        for my $i (0..$#$tv) {
            $mv->[$i] = $b1*$mv->[$i] + (1-$b1)*$gv->[$i];
            $vv->[$i] = $b2*$vv->[$i] + (1-$b2)*$gv->[$i]**2;
            $tv->[$i] -= $lr * $wd * $tv->[$i];
            $tv->[$i] -= $lr * ($mv->[$i]*$c1) / (sqrt($vv->[$i]*$c2) + $eps);
        }
        $self->set_param($name, $tv);
        my $shape = [ @{ $th->shape } ];
        $o->{m}{$name} = AI::Telar::Tensor->from_array($mv, $ctx, $shape);
        $o->{v}{$name} = AI::Telar::Tensor->from_array($vv, $ctx, $shape);
    }
    return $self;
}

# $L = $m->train_step(feeds=>{data=>$x}, label=>$T, mask=>$M, want_loss=>1)
#   forward(is_train) + MSE con máscara + backward + update. Devuelve la pérdida (undef con want_loss=>0).
sub train_step {
    my ($self, %a) = @_;
    my $feeds = $a{feeds} // { data => ($a{data} // die "train_step: feeds o data requerido") };
    my $P = $self->forward($feeds, is_train => 1);
    my $lt = lc($a{loss} // 'mse');
    if ($lt eq 'sigmoid_bce') {                     # entropía cruzada binaria (from_logits)
        my ($L, $dZ, $zid) = $self->sigmoid_bce_loss($P, $a{label} // die("train_step: label requerido"),
                                                     $a{mask} // die("train_step: mask requerido"), from_logits => $a{from_logits});
        $self->_bn_commit;
        $self->backward(seed => { $zid => $dZ }, input_grad => 0);
        $self->update;
        $self->{last_loss} = $L;
        return $L;
    }
    if ($lt eq 'softmax_ce') {                      # entropía cruzada (loss_params: sparse, from_logits)
        my ($L, $dZ, $acc, $zid) = $self->softmax_ce_loss($P, $a{label} // die("train_step: label requerido"), $a{mask},
                                                          sparse => $a{sparse} // 1, from_logits => $a{from_logits},
                                                          defer => $a{defer});   # defer: $L queda pendiente (ver _ce_read)
        $self->_bn_commit;                          # la pérdida ya sincronizó: leer las sumas de BN no frena
        $self->backward(seed => { $zid => $dZ }, input_grad => 0);
        $self->update;
        @{$self}{qw(last_loss last_acc)} = ($L, $acc);
        return wantarray ? ($L, $acc) : $L;
    }
    if ($lt eq 'mae' || $lt eq 'huber') {
        my ($L, $dP) = $self->reg_loss($P, $a{label} // die("train_step: label requerido"),
                                       $a{mask} // die("train_step: mask requerido"), type => $lt, delta => $a{delta});
        $self->_bn_commit;
        $self->backward(out_grads => [ $dP ], input_grad => 0);
        $self->update;
        $self->{last_loss} = $L;
        return $L;
    }
    my ($L, $dP) = $self->mse_mask_loss($P, $a{label} // die("train_step: label requerido"),
                                        $a{mask} // die("train_step: mask requerido"),
                                        no_loss => (exists $a{want_loss} && !$a{want_loss}),
                                        ($a{grad_beta} ? (grad_beta => $a{grad_beta}) : ()));
    $self->_bn_commit;
    $self->backward(out_grads => [ $dP ], input_grad => 0);
    $self->update;
    $self->{last_loss} = $L;
    return $L;
}

# Aplica las medias móviles de BatchNorm pendientes del último forward de entrenamiento:
#   mm = momentum·mm + (1-momentum)·media ;  mv = momentum·mv + (1-momentum)·varianza  (sesgada, como Keras)
sub _bn_commit {
    my ($self) = @_;
    my $pend = delete $self->{_bn_pending} or return;
    for my $e (values %$pend) {
        my ($n, $St) = @$e;
        my $st = $St->to_array_flat;                              # [media (C), varianza (C), invstd (C)]
        my $C  = @$st / 3;
        my $a = $n->{attrs}; my $mo = $n->{_mom};
        my ($mm, $mv) = map { $self->{params}{ $a->{$_} }->to_array_flat } qw(moving_mean moving_var);
        for my $c (0..$C-1) {
            $mm->[$c] = $mo*$mm->[$c] + (1-$mo)*$st->[$c];
            $mv->[$c] = $mo*$mv->[$c] + (1-$mo)*$st->[$C + $c];
        }
        $self->set_param($a->{moving_mean}, $mm);
        $self->set_param($a->{moving_var},  $mv);
    }
}

sub get_outputs { $_[0]->{_last_outputs} }

sub get_last_profile { $_[0]->{_last_profile} }

# =============================
# Utils
# =============================


# Sube TODOS los params a GPU una única vez (si aún no tienen metal_buf)
sub _materialize_params_on_gpu {
    my ($self) = @_;
    return if $self->{_params_gpu_ready};

    for my $name (keys %{ $self->{params} }) {
        my $t = $self->{params}{$name} or next;
        $t->to_device;
    }
    $self->{_params_gpu_ready} = 1;
}

# Asegura que un tensor de entrada tenga metal_buf (sin descargar)
sub _ensure_gpu_for_feed {
    my ($self, $tensor) = @_;
    $tensor->to_device;
}



sub _as_tensor {
    my ($v,$ctx)=@_;
    return $v if blessed($v) && $v->isa('AI::Telar::Tensor');
    return AI::Telar::Tensor->from_array($v,$ctx) if ref($v) eq 'ARRAY';
    die "feed debe ser Tensor o ARRAY";
}



# capa de alto nivel: fit, predict, save_params, load_params (estilo MXNet)
require AI::Telar::Module::HighLevel;

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Module - execute, differentiate and train an AI::Telar graph on the GPU

=head1 SYNOPSIS

  my $m = AI::Telar::Module->new(graph => $G, context => AI::Telar->context);
  $m->bind(data_shapes => [[ 'data', [32, 28, 28, 1] ]], for_training => 1);

  # high level: fit / predict with a data iterator (MXNet style)
  my $hist = $m->fit(train_data => $iter, eval_data => $iter_val, num_epoch => 10,
                     optimizer => 'adamw', optimizer_params => { learning_rate => 1e-3, weight_decay => 1e-4 },
                     loss => 'sparse_categorical_crossentropy', eval_metric => ['accuracy']);
  my $pred = $m->predict($x_pdl);                     # PDL (N, C, H, W)

  # step by step
  $m->init_optimizer(optimizer => 'adam', lr => 1e-3);
  my $P = $m->forward({ data => $x }, is_train => 1);
  my ($loss, $dZ, $acc, $logits) = $m->softmax_ce_loss($P, $y, undef, sparse => 1);
  $m->backward(seed => { $logits => $dZ });
  $m->update;

=head1 DESCRIPTION

A module binds a graph to input shapes, creates and initializes its parameters on the GPU, and runs the
forward pass, the backward pass (every operation has a GPU kernel and a pure-Perl reference) and the
optimizer. Tensors are L<AI::Telar::Tensor> objects in NHWC layout.

=head1 METHODS

=head2 new(graph => $G, context => $ctx, outputs => [...])

C<outputs> defaults to the nodes without consumers.

=head2 bind(data_shapes => [[ $name, [N, H, W, C] ], ...], for_training => 1)

Infers shapes, registers and initializes parameters (Xavier for weights, in graph order, so
C<set_random_seed> makes it reproducible) and uploads them to the GPU.

C<< params => { $name => $pdl_or_tensor, ... } >> loads those parameters as given (values in row-major
order of the parameter shape, e.g. C<[KH, KW, Cin, Cout]> for a convolution) and skips their
initialization: for weights imported from another framework (see L<AI::Telar::Import::ONNX>).

=head2 forward(\%feeds, is_train => 0, training => is_train)

Feeds map input names to Tensors. Returns the output Tensor (a list in list context with several outputs).
C<is_train> keeps the tape needed by C<backward>; C<training> enables training behaviour (dropout, batch
statistics). Profiling: C<< gpuprof => 1 >> labels GPU time per node for
C<AI::Telar::Backend::prof_report>; C<< cpuprof => \%h >> accumulates CPU time per node type.

=head2 backward(out_grads => [...] | seed => { $node_id => $grad }, impl => 'gpu' | 'host', profile => 0)

Back-propagates from the output gradients, or from gradients injected at inner nodes with C<seed>. Returns
C<< { $param => $grad } >> and also sets C<< $m->{grads} >> and C<< $m->{input_grads} >>. C<< impl => 'host' >> uses
the pure-Perl reference (for testing). C<profile> 1/2/3 records per-operation time (synchronous, CPU only,
or GPU labels).

=head2 mse_mask_loss($P, $T, $M, grad_beta => 0)

Masked MSE. Returns C<($loss, $dP)>; C<$M> is C<[N, H, W, 1]>. C<grad_beta> adds the masked error of the
spatial gradients.

=head2 softmax_ce_loss($P, $T, $M, sparse => 1, from_logits => 0)

Fused softmax cross-entropy. Returns C<($loss, $dZ, $accuracy, $logits_id)>. Unless C<from_logits>, the output
must be an C<Activation(softmax)> and the loss uses its input; pass the gradient with
C<< backward(seed => { $logits_id => $dZ }) >>. C<$T> holds class indices (C<[..., 1]>) or one-hot rows; C<$M> are
optional per-row weights.

=head2 init_optimizer(optimizer => 'adam' | 'adamw' | 'sgd', lr => 1e-3, beta1, beta2, eps, weight_decay)

C<lr> may be a number, a schedule object with an C<at($step)> method or a code reference.

=head2 update(lr => ...)

Applies the optimizer to C<< $m->{grads} >>.

=head2 train_step(feeds => {...}, label => $T, mask => $M, loss => 'mse' | 'softmax_ce', ...)

C<forward> + loss + C<backward> + C<update>; returns the loss (and the accuracy for C<softmax_ce> in list context).

=head2 fit(%options)

  train_data         => $iter        # reset / next_batch / get_data / get_label (e.g. PDLIter)
  eval_data          => $iter_val    # optional: val_* metrics each epoch
  num_epoch          => 10
  optimizer          => 'adam'       # 'adam' | 'adamw' | 'sgd'
  optimizer_params   => { learning_rate => 1e-3, beta1, beta2, epsilon, weight_decay }
  loss               => 'masked_mse' # 'masked_mse' | 'mse' | 'sparse_categorical_crossentropy' | 'categorical_crossentropy'
  loss_params        => { grad_beta => 0.1, from_logits => 0 }
  eval_metric        => ['mse', 'mae']   # or ['accuracy'] with cross-entropy
  early_stopping     => { monitor => 'loss', patience => 5, mode => 'auto' }
  checkpoint         => 'prefix'     # writes prefix-best.params and prefix-metrics.txt
  epoch_begin_callback => sub { my ($epoch) = @_; ... }
  epoch_end_callback   => sub { my ($epoch, $metrics) = @_; ... }
  verbose            => 1

Returns a hash of per-epoch arrays (C<loss>, metrics, C<val_*>, C<learning_rate>, C<time>) and C<best_epoch>.

=head2 predict($pdl | $iter)

Inference over a PDL C<(N, C, H, W)> (the last batch is padded) or an iterator; returns a PDL C<(N, C, H, W)>.

=head2 save_params($file), load_params($file)

All parameters, including BatchNorm moving averages. Format: a C<Telar-params 1> header, then per
parameter a line C<name d0 d1 ...> followed by raw float32 data (details in F<docs/FORMATO.md>, Spanish).

=head2 set_param($name, \@values)

Replaces a parameter (flat array, same size).

=head1 ATTRIBUTES

C<< $m->{params} >> (name to Tensor), C<< $m->{grads} >>, C<< $m->{input_grads} >>, and C<< $m->{dropout_seed} >>
(fixes the dropout mask, for tests).

=head1 SEE ALSO

L<AI::Telar::DSL>, L<AI::Telar::Data::PDLIter>, L<AI::Telar::Peras>,
L<AI::Telar::Module::ES> (Spanish).

=cut
