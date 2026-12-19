package AI::Telar::DSL;
use strict;
use warnings;

sub new {
    my ($class, $graph) = @_;
    die "DSL->new: se requiere un grafo" unless $graph;
    return bless { g => $graph }, $class;
}

# ============ Helpers internos de forma ============

# Obtiene la shape del símbolo:
# 1) del propio símbolo ($sym->{shape})
# 2) del grafo: node->{out_shape} o node->{attrs}{shape}
sub _shape_of {
    my ($sym) = @_;
    die "_shape_of: símbolo indefinido" unless $sym;

    # 1) shape adjunta al símbolo
    if (exists $sym->{shape} && ref($sym->{shape}) eq 'ARRAY') {
        return $sym->{shape};
    }

    # 2) fallback: mirar en el grafo
    my $g  = $sym->{g} or die "_shape_of: símbolo sin grafo asociado";
    my $id = $sym->{id};

    my $n = $g->{nodes}[$id];

    # ⚙️ si no hay out_shape aún, inferir todas las shapes del grafo
    if ($n && ! $n->{out_shape}) {
        $g->_infer_out_shapes();           # usa el helper del Graph
        $n = $g->{nodes}[$id];             # refresca referencia
    }

    if ($n) {
        return $n->{out_shape}     if $n->{out_shape} && ref($n->{out_shape}) eq 'ARRAY';
        return $n->{attrs}{shape}  if $n->{attrs} && ref($n->{attrs}{shape}) eq 'ARRAY';
    }

    die "No hay shape en el símbolo de entrada (id=$id, type=" .
        ($n ? $n->{type} : '???') . "). Asegúrate de crear el Input con shape.";
}

# Conv salida H/W
sub _out_hw_conv {
    my ($H,$W,$kh,$kw,$sh,$sw,$pad) = @_;
    if (!defined $pad || $pad eq 'VALID') {
        return ( int(($H - $kh)/$sh) + 1, int(($W - $kw)/$sw) + 1 );
    }
    if ($pad eq 'SAME') {
        return ( int( ($H + $sh - 1)/$sh ), int( ($W + $sw - 1)/$sw ) );
    }
    my ($pt,$pl,$pb,$pr) = @$pad;
    return ( int( ($H + $pt + $pb - $kh)/$sh + 1 ),
             int( ($W + $pl + $pr - $kw)/$sw + 1 ) );
}

# Deconv salida H/W
sub _out_hw_deconv {
    my ($H,$W,$kh,$kw,$sh,$sw,$pad) = @_;
    if (!defined $pad || $pad eq 'SAME') {
        return ($H*$sh, $W*$sw);
    }
    if ($pad eq 'VALID') {
        return ( ($H-1)*$sh + $kh, ($W-1)*$sw + $kw );
    }
    my ($pt,$pl,$pb,$pr) = @$pad;
    return ( ($H-1)*$sh - $pt - $pb + $kh, ($W-1)*$sw - $pl - $pr + $kw );
}

# Propaga la shape calculada al símbolo y al nodo del grafo
sub _attach_shape {
    my ($self, $sym, $shape_aref) = @_;
    $sym->{shape} = [ @$shape_aref ];
    my $g = $self->{g};
    my $node = $g->{nodes}[ $sym->{id} ];
    $node->{out_shape} = [ @$shape_aref ] if $node;
    return $sym;
}

# ============ Operaciones “legibles” ============

sub Convolution {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};

    my ($N,$H,$W,$Cin) = @{ _shape_of($x) };        # NHWC
    my ($kh,$kw)       = @{ $a{kernel} || [3,3] };
    my ($sh,$sw)       = @{ $a{stride} || [1,1] };
    my $Cout           = $a{num_filter} or die "Convolution requiere num_filter";
    my $pad            = exists $a{pad} ? $a{pad} : 'VALID';
    my $name           = $a{name} || 'conv';
    my ($dh,$dw)       = @{ $a{dilate} || [1,1] };        # dilatación (como MXNet)

    # Nombres de parámetros (auto)
    my $Wname = ($a{weight} ||= "${name}_W");
    my $Bname = ($a{bias}   ||= "${name}_b");

    # Auto-declaración de parámetros si no existen
    $g->param($Wname, role=>'weight', shape=>[$kh,$kw,$Cin,$Cout], init=>'xavier')
        unless $g->has_param($Wname);
    $g->param($Bname, role=>'bias',   shape=>[$Cout],             init=>'zeros')
        unless $a{no_bias} || $g->has_param($Bname);

    # Nodo
    my $sym = $g->Convolution($x,
        name=>$name, kernel=>[$kh,$kw], num_filter=>$Cout,
        stride=>[$sh,$sw], pad=>$pad, dilate=>[$dh,$dw],
        weight=>$Wname, bias=>$Bname, ($a{no_bias} ? (no_bias=>1) : ()),
    );

    my ($Ho,$Wo) = _out_hw_conv($H,$W,($kh-1)*$dh+1,($kw-1)*$dw+1,$sh,$sw,$pad);   # kernel efectivo
    return _attach_shape($self, $sym, [$N,$Ho,$Wo,$Cout]);
}

sub InstanceNorm {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};

    my $xin  = _shape_of($x);
    my $C    = $xin->[3];
    my $name = $a{name} || 'in';
    my $gmm  = ($a{gamma} //= "${name}_gmm");
    my $bet  = ($a{beta}  //= "${name}_bet");

    $g->param($gmm, role=>'gamma', shape=>[$C], init=>'ones')  unless $g->has_param($gmm);
    $g->param($bet, role=>'beta',  shape=>[$C], init=>'zeros') unless $g->has_param($bet);

    my $sym = $g->InstanceNorm($x,
        name=>$name, gamma=>$gmm, beta=>$bet,
        eps=>$a{eps} // 1e-5,
    );

    return _attach_shape($self, $sym, $xin);  # misma shape
}

# Normalización L2 por píxel sobre los canales: y = x / sqrt(Σ_c x² + eps)   (salida (cos,sin) unitaria)
sub L2NormChannels {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my $xin = _shape_of($x);
    my $sym = $g->L2NormCh($x, name => ($a{name} || 'l2norm'), eps => ($a{eps} // 1e-8));
    return _attach_shape($self, $sym, $xin);
}

sub Activation {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my $name = $a{name} || 'act';

    my $sym = $g->Activation($x, name=>$name, act_type=>($a{act_type}//'relu'));
    return _attach_shape($self, $sym, _shape_of($x));
}

sub ElemwiseAdd {
    my ($self, $a, $b, %o) = @_;
    my $g = $self->{g};

    my $sa = _shape_of($a);
    my $sb = _shape_of($b);
    die "ElemwiseAdd: shapes distintas [@$sa] vs [@$sb]" unless "@$sa" eq "@$sb";

    my $sym = $g->ElemwiseAdd($a, $b, name=>($o{name}//'add'));
    return _attach_shape($self, $sym, $sa);
}


sub Concat {
    my ($self, @args) = @_;
    return $self->ConcatCh(@args);
}

# New: channel-wise concat node (NHWC, axis=3) con flag opcional de autocrop
sub ConcatCh {
    my ($self, $a, $b, %opt) = @_;
    my $axis     = exists $opt{axis}     ? $opt{axis}     : 3;   # sintaxis actual por defecto
    my $name     = exists $opt{name}     ? $opt{name}     : 'concat';
    my $autocrop = exists $opt{autocrop} ? $opt{autocrop} : 1;   # informativo; Tensor->concat ya auto-recorta

    my $g = $self->{g};
    return $g->_add_node(
        'ConcatCh',
        [ $a->{id}, $b->{id} ],
        { name => $name, axis => $axis, autocrop => $autocrop }
    );
}

# Reshape por muestra: shape => [H,W,C] (NHWC sin el batch); un -1 se deduce. Es una vista: no copia.
sub Reshape {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my ($N, @s) = @{ _shape_of($x) };
    my $n = 1; $n *= $_ for @s;
    my @t = @{ $a{shape} || die "Reshape requiere shape => [H,W,C]" };
    die "Reshape: shape debe tener 3 elementos [H,W,C] (NHWC sin batch)" unless @t == 3;
    my @neg = grep { $t[$_] == -1 } 0..2;
    die "Reshape: a lo más un -1 en shape" if @neg > 1;
    if (@neg) { my $k = 1; $k *= $_ for grep { $_ != -1 } @t; die "Reshape: $n no es divisible por $k" if $n % $k; $t[$neg[0]] = $n / $k }
    my $m = 1; $m *= $_ for @t;
    die "Reshape: [@s] ($n elementos) no cabe en [@t] ($m)" unless $m == $n;
    my $sym = $g->Reshape($x, name => ($a{name} || 'reshape'), shape => [ @t ]);
    return _attach_shape($self, $sym, [ $N, @t ]);
}

# Pooling (MXNet): pool_type => 'max' | 'avg', kernel => [kh,kw], stride => kernel, pad => 'VALID' | 'SAME' | [t,l,b,r],
# count_include_pad => 0 (Keras/TF), global_pool => 1 (ventana = toda la imagen, salida 1x1)
sub Pooling {
    my ($self, $x, %a) = @_;
    require AI::Telar::Backward;
    my ($N, $H, $W, $C) = @{ _shape_of($x) };
    my $pt = lc($a{pool_type} // 'max');
    die "Pooling: pool_type '$pt' no soportado (max | avg)" unless $pt eq 'max' || $pt eq 'avg';
    my ($k, $s, $pad);
    if ($a{global_pool}) { ($k, $s, $pad) = ([$H, $W], [$H, $W], 'VALID') }
    else {
        $k = $a{kernel} || die "Pooling requiere kernel => [kh,kw] (o global_pool => 1)";
        $s = $a{stride} || [ @$k ];
        $pad = $a{pad} // 'VALID';
        $pad = uc $pad unless ref $pad;
    }
    my ($OH, $OW) = AI::Telar::Backward::pool_geom($pad, $H, $W, @$k, @$s);
    die "Pooling: salida vacía (${OH}x$OW) para entrada ${H}x$W" if $OH < 1 || $OW < 1;
    my $sym = $self->{g}->Pooling($x, name => ($a{name} || 'pool'), pool_type => $pt, kernel => [ @$k ], stride => [ @$s ],
                                  pad => $pad, count_include_pad => ($a{count_include_pad} ? 1 : 0));
    return _attach_shape($self, $sym, [ $N, $OH, $OW, $C ]);
}

# UpSampling2x: vecino más cercano x2 en H y W (NHWC).
sub UpSampling2x {
    my ($self, $x, %a) = @_;
    my ($N, $H, $W, $C) = @{ _shape_of($x) };
    my $sym = $self->{g}->UpSampling2x($x, name => ($a{name} || 'upsampling'));
    return _attach_shape($self, $sym, [ $N, 2 * $H, 2 * $W, $C ]);
}

# PadCrop2D: ventana desplazada con ceros, Y[n,oy,ox,c] = X[n, oy+top, ox+left, c] (0 fuera de X), salida OH x OW.
# top/left < 0 rellenan (ZeroPadding2D), > 0 recortan (Cropping2D).
sub PadCrop2D {
    my ($self, $x, %a) = @_;
    my ($N, $H, $W, $C) = @{ _shape_of($x) };
    for (qw(top left OH OW)) { die "PadCrop2D requiere $_" unless defined $a{$_} }
    die "PadCrop2D: salida vacía ($a{OH}x$a{OW})" unless $a{OH} >= 1 && $a{OW} >= 1;
    my $sym = $self->{g}->PadCrop2D($x, name => ($a{name} || 'pad_crop'), map { $_ => int $a{$_} } qw(top left OH OW));
    return _attach_shape($self, $sym, [ $N, $a{OH}, $a{OW}, $C ]);
}

# Dropout (MXNet): p => 0.5. Solo en entrenamiento (forward con training); en inferencia es la identidad.
sub Dropout {
    my ($self, $x, %a) = @_;
    my $p = $a{p} // 0.5;
    die "Dropout: p debe estar en [0, 1)" unless $p >= 0 && $p < 1;
    my $sym = $self->{g}->Dropout($x, name => ($a{name} || 'dropout'), p => $p);
    return _attach_shape($self, $sym, _shape_of($x));
}

# BatchNorm (MXNet): normaliza cada canal sobre (N, H, W). eps => 1e-3, momentum => 0.9 (MXNet; Keras usa 0.99).
# Entrenamiento: estadísticas del batch y actualiza las medias móviles; inferencia: medias móviles.
# Parámetros: <name>_gamma, <name>_beta (entrenables), <name>_moving_mean, <name>_moving_var (role 'moving').
sub BatchNorm {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my $xin = _shape_of($x);
    my $C = $xin->[3];
    my $name = $a{name} || 'bn';
    my %pn = (gamma => $a{gamma} // "${name}_gamma", beta => $a{beta} // "${name}_beta",
              moving_mean => $a{moving_mean} // "${name}_moving_mean", moving_var => $a{moving_var} // "${name}_moving_var");
    $g->param($pn{gamma},       role => 'gamma',  shape => [$C], init => 'ones')  unless $g->has_param($pn{gamma});
    $g->param($pn{beta},        role => 'beta',   shape => [$C], init => 'zeros') unless $g->has_param($pn{beta});
    $g->param($pn{moving_mean}, role => 'moving', shape => [$C], init => 'zeros') unless $g->has_param($pn{moving_mean});
    $g->param($pn{moving_var},  role => 'moving', shape => [$C], init => 'ones')  unless $g->has_param($pn{moving_var});
    my $sym = $g->BatchNorm($x, name => $name, %pn, eps => $a{eps} // 1e-3, momentum => $a{momentum} // 0.9);
    return _attach_shape($self, $sym, $xin);
}

# ---- secuencias / transformers (2026-12-08). Una secuencia es [N, 1, L, D] (imagen de una fila). ----

# Embedding: tabla [V, D]; los ids son todos los valores de la entrada de cada muestra (L = cantidad por muestra),
# o, con positions => 1, las posiciones 0..length-1 (la entrada solo da el tamaño del batch). Salida [N, 1, L, D].
sub Embedding {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my $s = _shape_of($x);
    my ($V, $D) = ($a{input_dim} // die("Embedding requiere input_dim\n"), $a{output_dim} // die("Embedding requiere output_dim\n"));
    my $L = $a{length} // do { my $n = 1; $n *= $s->[$_] for 1 .. $#$s; $n };
    my $name = $a{name} || 'embedding';
    my $W = $a{weight} // "${name}_W";
    $g->param($W, role => 'weight', shape => [ $V, $D ], init => 'uniform005') unless $g->has_param($W);
    my $sym = $g->Embedding($x, name => $name, weight => $W, length => $L, dim => $D, input_dim => $V,
                            ($a{positions} ? (positions => 1) : ()));
    return _attach_shape($self, $sym, [ $s->[0], 1, $L, $D ]);
}

# LayerNorm sobre el último eje, con gamma y beta [D] (como keras.layers.LayerNormalization; eps 1e-3 por defecto).
sub LayerNorm {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my $s = _shape_of($x);
    my $name = $a{name} || 'layer_norm';
    my %pn = (gamma => $a{gamma} // "${name}_gamma", beta => $a{beta} // "${name}_beta");
    $g->param($pn{gamma}, role => 'gamma', shape => [ $s->[-1] ], init => 'ones')  unless $g->has_param($pn{gamma});
    $g->param($pn{beta},  role => 'beta',  shape => [ $s->[-1] ], init => 'zeros') unless $g->has_param($pn{beta});
    my $sym = $g->LayerNorm($x, name => $name, %pn, eps => $a{eps} // 1e-3);
    return _attach_shape($self, $sym, $s);
}

# Permute de los ejes de [N, a, b, c]; perm[0] debe ser 0 (el batch no se mueve).
sub Permute {
    my ($self, $x, %a) = @_;
    my $s = _shape_of($x);
    my $p = $a{perm} or die "Permute requiere perm\n";
    die "Permute: perm [@$p] debe ser una permutación de 0..3 con perm[0] = 0\n"
        unless @$p == 4 && $p->[0] == 0 && join(',', sort @$p) eq '0,1,2,3';
    my $sym = $self->{g}->Permute($x, name => ($a{name} || 'permute'), perm => [ @$p ]);
    return _attach_shape($self, $sym, [ map { $s->[$_] } @$p ]);
}

# BatchMatMul: Y = alpha · A · B (o A · B^T con transpose_b => 1) sobre los dos últimos ejes; los primeros son lotes.
# causal => 1 suma -1e9 donde la columna es posterior a la fila (máscara causal de la atención).
sub BatchMatMul {
    my ($self, $A, $B, %a) = @_;
    my ($sa, $sb) = (_shape_of($A), _shape_of($B));
    my $tb = $a{transpose_b} ? 1 : 0;
    my $K  = $tb ? $sb->[-1] : $sb->[-2];
    die "BatchMatMul: [@$sa] x [@$sb]" . ($tb ? "^T" : '') . " no calzan\n"
        unless @$sa == 4 && @$sb == 4 && $sa->[-1] == $K && "@{$sa}[0,1]" eq "@{$sb}[0,1]";
    my $sym = $self->{g}->BatchMatMul($A, $B, name => ($a{name} || 'matmul'), transpose_b => $tb, alpha => $a{alpha} // 1,
                                      ($a{causal} ? (causal => 1) : ()));
    return _attach_shape($self, $sym, [ @{$sa}[0 .. 2], $tb ? $sb->[-2] : $sb->[-1] ]);
}

# RNN: LSTM o GRU (cell => 'lstm' | 'gru', units => H) sobre una secuencia [N, 1, L, C], desenrollada en el tiempo.
# Parámetros como Keras: kernel [C, G·H], recurrent_kernel [H, G·H] (G = 4 LSTM: i,f,c,o; 3 GRU: z,r,h), bias [G·H]
# (LSTM, compuerta de olvido en 1) o [2, 3H] (GRU con reset_after: bias de la entrada y de la recurrencia).
# return_sequences => 1: [N, 1, L, H]; si no, el último estado [N, 1, 1, H]. reverse => 1 recorre la secuencia desde
# el final y deja cada salida en su posición original (la mitad hacia atrás de Bidirectional).
sub RNN {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};
    my ($N, $Hh, $L, $C) = @{ _shape_of($x) };
    die "RNN: se espera una secuencia [N, 1, L, C]\n" unless $Hh == 1;
    my $cell = lc($a{cell} // 'lstm');
    die "RNN: cell 'lstm' o 'gru'\n" unless $cell =~ /^(lstm|gru)$/;
    my $H = $a{units} or die "RNN requiere units\n";
    my $G = $cell eq 'lstm' ? 4 : 3;
    my $name = $a{name} || $cell;
    my %pn = (kernel => $a{kernel} // "${name}_kernel", recurrent_kernel => $a{recurrent_kernel} // "${name}_recurrent_kernel",
              bias => $a{bias} // "${name}_bias");
    $g->param($pn{kernel}, role => 'weight', shape => [ $C, $G * $H ], init => 'xavier') unless $g->has_param($pn{kernel});
    $g->param($pn{recurrent_kernel}, role => 'weight', shape => [ $H, $G * $H ], init => 'orthogonal')
        unless $g->has_param($pn{recurrent_kernel});
    $g->param($pn{bias}, role => 'bias', shape => ($cell eq 'lstm' ? [ $G * $H ] : [ 2, $G * $H ]),
              init => ($cell eq 'lstm' ? 'lstm_bias' : 'zeros')) unless $g->has_param($pn{bias});
    my $rs = $a{return_sequences} ? 1 : 0;
    my $sym = $g->RNN($x, name => $name, cell => $cell, units => $H, return_sequences => $rs, reverse => ($a{reverse} ? 1 : 0), %pn);
    return _attach_shape($self, $sym, [ $N, 1, $rs ? $L : 1, $H ]);
}

# AttentionMask: puntajes [N, h, Lq, Lk] + (1 - m)·value, con m [N, 1, 1, Lk] (1 = token, 0 = relleno) sumado con
# difusión sobre las cabezas y las filas; value muy negativo (-1e9): el softmax da 0 a las posiciones de relleno.
sub AttentionMask {
    my ($self, $S, $M, %a) = @_;
    my ($ss, $ms) = (_shape_of($S), _shape_of($M));
    die "AttentionMask: puntajes [@$ss] y máscara [@$ms] no calzan (se espera [N,1,1,Lk])\n"
        unless @$ss == 4 && @$ms == 4 && $ms->[0] == $ss->[0] && $ms->[1] == 1 && $ms->[2] == 1 && $ms->[3] == $ss->[3];
    my $sym = $self->{g}->AttentionMask($S, $M, name => ($a{name} || 'attention_mask'), value => $a{value} // -1e9);
    return _attach_shape($self, $sym, $ss);
}

# Flatten: [N,H,W,C] -> [N,1,1,H*W*C] (orden h,w,c, igual que Keras con canales al final)
sub Flatten {
    my ($self, $x, %a) = @_;
    my (undef, $H, $W, $C) = @{ _shape_of($x) };
    return $self->Reshape($x, name => ($a{name} || 'flatten'), shape => [ 1, 1, $H*$W*$C ]);
}

# FullyConnected (MXNet): y = x·W + b. Se arma como convolución 1x1 sobre [N,1,1,D] (o sobre cada píxel si
# flatten => 0, como Dense de Keras sobre el último eje): reutiliza los kernels de conv en GPU.
# Pesos [1,1,Din,num_hidden]. flatten => 1 (por defecto, como MXNet) aplana la entrada si hace falta.
sub FullyConnected {
    my ($self, $x, %a) = @_;
    my $nh   = $a{num_hidden} or die "FullyConnected requiere num_hidden";
    my $name = $a{name} || 'fc';
    my (undef, $H, $W) = @{ _shape_of($x) };
    $x = $self->Flatten($x, name => "${name}_flatten") if ($a{flatten} // 1) && ($H != 1 || $W != 1);
    my $sym = $self->Convolution($x, name => $name, num_filter => $nh, kernel => [1,1], stride => [1,1], pad => 'VALID',
        (defined $a{weight} ? (weight => $a{weight}) : ()), (defined $a{bias} ? (bias => $a{bias}) : ()),
        ($a{no_bias} ? (no_bias => 1) : ()));
    $self->{g}{nodes}[ $sym->{id} ]{attrs}{display} = 'FullyConnected';
    return $sym;
}

sub Deconvolution {
    my ($self, $x, %a) = @_;
    my $g = $self->{g};

    my ($N,$H,$W,$Cin) = @{ _shape_of($x) };
    my ($kh,$kw)       = @{ $a{kernel} || [4,4] };
    my ($sh,$sw)       = @{ $a{stride} || [2,2] };
    my $Cout           = $a{num_filter} or die "Deconvolution requiere num_filter";
    my $pad            = $a{pad} // 'SAME';
    my $name           = $a{name} || 'deconv';

    my $Wname = ($a{weight} ||= "${name}_W");
    my $Bname = ($a{bias}   ||= "${name}_b");

    $g->param($Wname, role=>'weight', shape=>[$kh,$kw,$Cin,$Cout], init=>'xavier')
        unless $g->has_param($Wname);

    unless ($a{no_bias}) {
        $g->param($Bname, role=>'bias', shape=>[$Cout], init=>'zeros')
            unless $g->has_param($Bname);
    }

    my $sym = $g->Deconvolution($x,
        name=>$name, kernel=>[$kh,$kw], num_filter=>$Cout,
        stride=>[$sh,$sw], pad=>$pad,
        weight=>$Wname, bias=>($a{no_bias} ? undef : $Bname),
        no_bias=>($a{no_bias} ? 1 : 0),            # Module lo usa para no registrar bias
        (defined $a{impl} ? (impl=>$a{impl}) : ()),  # 'native' => Tensor::deconv2d ; si no, emulación
    );

    my ($Ho,$Wo) = _out_hw_deconv($H,$W,$kh,$kw,$sh,$sw,$pad);
    return _attach_shape($self, $sym, [$N,$Ho,$Wo,$Cout]);
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::DSL - build AI::Telar graphs with named operations (MXNet style)

=head1 SYNOPSIS

  use AI::Telar;

  my $G   = AI::Telar::Graph->new;
  my $DSL = AI::Telar::DSL->new($G);

  my $x  = $G->Input(name => 'data', shape => [32, 28, 28, 1]);      # N, H, W, C
  my $c  = $DSL->Convolution($x, name => 'c1', kernel => [3,3], num_filter => 32, pad => 'SAME', no_bias => 1);
  my $b  = $DSL->Activation($DSL->BatchNorm($c, name => 'bn1'), name => 'r1', act_type => 'relu');
  my $p  = $DSL->Pooling($b, name => 'p1', pool_type => 'max', kernel => [2,2]);
  my $f  = $DSL->FullyConnected($DSL->Dropout($p, name => 'do', p => 0.5), name => 'fc', num_hidden => 10);
  my $y  = $DSL->Activation($f, name => 'sm', act_type => 'softmax');

  my $m = AI::Telar::Module->new(graph => $G, context => AI::Telar->context);

=head1 DESCRIPTION

Each method adds a node to an L<AI::Telar::Graph>, registers its parameters (with their initializer)
and returns a symbol carrying the output shape, so shapes are checked as the graph is built. Shapes are
NHWC with the batch: C<[N, H, W, C]>. Execution, gradients and training are done by
L<AI::Telar::Module>. L<AI::Telar::Peras> layers emit these same operations.

Every operation takes C<< name => ... >>; parameter names derive from it (C<< <name>_W >>, C<< <name>_b >>,
C<< <name>_gamma >>, ...) unless given explicitly, and two nodes using the same parameter names share weights.

The graph is executed on the GPU with some fusions: a ReLU right after a convolution, an InstanceNorm or a
BatchNorm (as its only consumer) is folded into the same kernel.

=head1 OPERATIONS

=over 4

=item Convolution($x, num_filter => C, kernel => [3,3], stride => [1,1], pad => 'VALID', dilate => [1,1], no_bias => 0, weight => ..., bias => ...)

C<pad>: C<'VALID'>, C<'SAME'> (TensorFlow rule: extra padding at the bottom/right) or C<[top, left, bottom, right]>.
Weights are C<[KH, KW, C_in, C_out]>, Xavier initialized; bias zeros.

=item Deconvolution($x, num_filter => C, kernel => [4,4], stride => [2,2], pad => 'SAME', no_bias => 0, impl => 'native')

Transposed convolution. Without C<< impl => 'native' >> it is emulated as a nearest 2x upsampling followed by
a convolution.

=item FullyConnected($x, num_hidden => D, flatten => 1, no_bias => 0)

C<y = x W + b>. With C<< flatten => 1 >> (default, as MXNet) the input is flattened first; with
C<< flatten => 0 >> it acts on the last axis of every pixel. Implemented as a 1x1 convolution, weights
C<[1, 1, D_in, D]>.

=item Pooling($x, pool_type => 'max' | 'avg', kernel => [kh,kw], stride => kernel, pad => 'VALID', count_include_pad => 0, global_pool => 0)

C<< global_pool => 1 >> pools the whole image to C<[N, 1, 1, C]>.

=item BatchNorm($x, eps => 1e-3, momentum => 0.9)

Per channel over C<(N, H, W)>. Parameters C<< <name>_gamma >>, C<< <name>_beta >> and the moving averages
C<< <name>_moving_mean >>, C<< <name>_moving_var >> (role C<moving>, not trained). Batch statistics in
training mode, moving averages otherwise.

=item InstanceNorm($x, eps => 1e-5)

Per sample and channel over C<(H, W)>, with C<gamma> and C<beta>.

=item Activation($x, act_type => 'relu' | 'sigmoid' | 'tanh' | 'softmax')

C<softmax> is over the last axis.

=item Dropout($x, p => 0.5)

Inverted dropout, only in training mode.

=item ElemwiseAdd($a, $b), Concat($a, $b, axis => 3)

Sum of equal shapes; concatenation along channels (C<ConcatCh> is an alias).

=item Reshape($x, shape => [H, W, C]), Flatten($x)

Per-sample reshape (one C<-1> allowed) and C<[N, H, W, C]> to C<[N, 1, 1, H*W*C]>. Both are views (no copy).

=item L2NormChannels($x, eps => 1e-8)

C<x / sqrt(sum_c x**2 + eps)> per pixel.

=back

=head1 SEE ALSO

L<AI::Telar::Module>, L<AI::Telar::Graph>, L<AI::Telar::Peras>, L<AI::Telar::DSL::ES> (Spanish).

=cut
