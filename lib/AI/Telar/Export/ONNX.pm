package AI::Telar::Export::ONNX;
# Exportación de modelos de Peras a ONNX (opset 17), en Perl puro: codificador protobuf propio, sin dependencias.
#   AI::Telar::Export::ONNX::save_onnx($model, 'modelo.onnx');      # o $model->save_onnx('modelo.onnx')
# Telar trabaja en NHWC con pesos HWIO; ONNX en NCHW con pesos OIHW. El grafo exportado es NCHW estándar:
#   - Conv2D: pesos [kh,kw,Cin,Cout] -> [Cout,Cin,kh,kw]; padding 'same' como pads explícitos (regla de TensorFlow,
#     la misma de Telar); la activación va como un nodo aparte.
#   - Flatten: Telar aplana en orden (H, W, C); ONNX Flatten sobre NCHW, en (C, H, W). Si todo lo que consume el
#     Flatten son Dense, se exporta un Flatten simple y se permutan las filas de esos pesos (lo que espera cualquier
#     lector de ONNX); si no, se antepone un Transpose a NHWC para conservar el orden exacto.
#   - Conv2DTranspose: ConvTranspose con pesos [kh,kw,Cin,Cout] -> [Cin,Cout,kh,kw]; 'same' como pads explícitos
#     (regla de TensorFlow) y, si kernel < stride, output_padding.
#   - Dense sobre un vector: Gemm; sobre una imagen (H, W, C): Conv 1x1 (Dense actúa por píxel sobre el último eje).
#   - BatchNormalization: BatchNormalization de ONNX con las medias móviles (modo inferencia).
#   - InstanceNormalization: InstanceNormalization de ONNX (misma definición: por (n, c) sobre H*W, varianza sesgada).
#   - UnitNormalization: x / Sqrt(ReduceSumSquare(x, canales) + eps), exacta con el epsilon de Telar.
#   - Dropout: se omite (en inferencia es la identidad).
#   - UpSampling2D: Resize nearest con escalas (1,1,2,2), asymmetric + floor (fila de origen = floor(oy/2), como Telar).
#   - ZeroPadding2D: Pad constante (0); Cropping2D: Slice sobre los ejes 2 y 3 (H, W).
#   - Secuencias (2026-12-08, opset 17): entrada (N, L, C), o ids int64 (N, L) si la consume un Embedding; vector
#     (N, D). Embedding: Gather; PositionEmbedding: constante [L, D] que se suma con difusión; LayerNormalization
#     nativa; Dense por paso: MatMul + Add; GlobalAverage/MaxPooling1D: ReduceMean/ReduceMax; MultiHeadAttention:
#     MatMul, Reshape [0,0,h,d], Transpose, Mul por 1/sqrt(key_dim), Add de la máscara causal (-1e9), Softmax;
#     LSTM / GRU / Bidirectional: operaciones LSTM y GRU de ONNX (compuertas de Keras reordenadas, GRU con
#     linear_before_reset = 1, entrada transpuesta a [L, N, C]).
#   - 2026-12-11: Conv1D, MaxPooling1D y AveragePooling1D (Transpose a (N, C, L), operación 1D, Transpose de vuelta;
#     'causal' como relleno solo a la izquierda); Reshape en el orden de memoria de Telar (H, W, C) (las imágenes
#     pasan por NHWC); GELU exacta como Div(√2), Erf, Add(1), Mul(x), Mul(½) (opset 17 no tiene Gelu).
#   - DepthwiseConv2D y SeparableConv2D: Conv con group = C (el kernel diagonal C -> C de Telar como [C, 1, kh, kw]);
#     la parte pointwise de SeparableConv2D, Conv 1x1.
#   - Flatten de una secuencia (L, C): Flatten con axis = 1 (el orden (N, L, C) ya es el de Telar).
# Cualquier capa sin exportación muere con su nombre.
use strict;
use warnings;
use Carp;

our $VERSION = '0.10';
our $OPSET = 17;                                    # 17: LayerNormalization nativa (2026-12-08; antes 13)
our $IR_VERSION = 8;                                # IR 8 = ONNX 1.12, la de opset 17

# --- protobuf: escritura ---
sub _vint {                                         # varint; los negativos van como int64 en complemento a 2
    my ($v) = @_;
    $v = unpack 'Q<', pack 'q<', $v if $v < 0;
    my $o = '';
    while ($v >= 0x80) { $o .= chr(($v & 0x7f) | 0x80); $v >>= 7 }
    return $o . chr($v);
}
sub _key  { _vint(($_[0] << 3) | $_[1]) }
sub _fint { _key($_[0], 0) . _vint($_[1]) }                                  # campo varint
sub _fbytes { _key($_[0], 2) . _vint(length $_[1]) . $_[1] }               # campo de bytes / mensaje
sub _ff32 { _key($_[0], 5) . pack('f<', $_[1]) }                            # campo float

# --- mensajes ONNX ---
my %ATYPE = (FLOAT => 1, INT => 2, STRING => 3, FLOATS => 6, INTS => 7);
sub _attr {                                         # AttributeProto
    my ($name, $type, $v) = @_;
    my $b = _fbytes(1, $name) . _fint(20, $ATYPE{$type});
    if    ($type eq 'FLOAT')  { $b .= _ff32(2, $v) }
    elsif ($type eq 'INT')    { $b .= _fint(3, $v) }
    elsif ($type eq 'STRING') { $b .= _fbytes(4, $v) }
    elsif ($type eq 'INTS')   { $b .= _fint(8, $_) for @$v }
    elsif ($type eq 'FLOATS') { $b .= _ff32(7, $_) for @$v }
    return $b;
}
sub _node {                                         # NodeProto
    my ($op, $name, $in, $out, @attrs) = @_;
    my $b = '';
    $b .= _fbytes(1, $_) for @$in;
    $b .= _fbytes(2, $_) for @$out;
    $b .= _fbytes(3, $name) . _fbytes(4, $op);
    $b .= _fbytes(5, _attr(@$_)) for @attrs;
    return $b;
}
sub _tensor_f32 {                                   # TensorProto float32 con raw_data (little-endian)
    my ($name, $dims, $raw) = @_;
    my $n = 1; $n *= $_ for @$dims;
    croak "ONNX export: '$name' tiene " . length($raw) . " bytes y la forma [@$dims] pide " . 4 * $n if length $raw != 4 * $n;
    my $b = '';
    $b .= _fint(1, $_) for @$dims;
    return $b . _fint(2, 1) . _fbytes(8, $name) . _fbytes(9, $raw);
}
sub _tensor_i64 {                                   # TensorProto int64 con raw_data (índices: pads, starts, ends, ejes)
    my ($name, $dims, $vals) = @_;
    my $b = '';
    $b .= _fint(1, $_) for @$dims;
    return $b . _fint(2, 7) . _fbytes(8, $name) . _fbytes(9, pack('q<*', @$vals));
}
sub _value_info {                                   # ValueInfoProto con forma (un 'N' simbólico o números); tipo 1 float, 7 int64
    my ($name, $shape, $et) = @_;
    my $sh = join '', map { _fbytes(1, /^\d+$/ ? _fint(1, $_) : _fbytes(2, $_)) } @$shape;
    return _fbytes(1, $name) . _fbytes(2, _fbytes(1, _fint(1, $et // 1) . _fbytes(2, $sh)));
}

# --- ayuda geométrica (la misma regla 'same' de TensorFlow que usa Telar) ---
sub _pair { ref $_[0] ? [ @{ $_[0] } ] : [ $_[0], $_[0] ] }
sub _same_pads {                                    # -> [top, left, bottom, right]
    my ($H, $W, $kh, $kw, $sh, $sw) = @_;
    my ($oh, $ow) = (int(($H + $sh - 1) / $sh), int(($W + $sw - 1) / $sw));
    my $th = ($oh - 1) * $sh + $kh - $H; $th = 0 if $th < 0;
    my $tw = ($ow - 1) * $sw + $kw - $W; $tw = 0 if $tw < 0;
    return [ int($th / 2), int($tw / 2), $th - int($th / 2), $tw - int($tw / 2) ];
}

# pesos del modelo como PDL float con dims de PDL = forma de Telar invertida
sub _param_pdl {
    my ($m, $name) = @_;
    require PDL::Lite;
    my $t = $m->{params}{$name} or croak "ONNX export: el modelo no tiene el parámetro '$name'";
    my $p = PDL->zeroes(PDL::float(), reverse @{ $t->shape });
    ${ $p->get_dataref } = $t->to_packed; $p->upd_data;
    return $p;
}
sub _raw { my $p = $_[0]->float->sever; ${ $p->get_dataref } }            # bytes nativos (little-endian en los Mac)

sub save_onnx {
    my ($model, $file, %o) = @_;
    croak "save_onnx: se espera un AI::Telar::Peras::Model" unless ref $model && $model->isa('AI::Telar::Peras::Model');
    croak "save_onnx: falta el nombre del archivo" unless defined $file;
    croak "save_onnx: el formato de los pesos supone una máquina little-endian" unless pack('L', 1) eq pack('V', 1);
    my $bytes = to_onnx_bytes($model, %o);
    open my $fh, '>:raw', $file or croak "save_onnx: no puedo escribir $file: $!";
    print $fh $bytes;
    close $fh or croak "save_onnx: error al cerrar $file: $!";
    return $model;
}

sub to_onnx_bytes {
    my ($model, %o) = @_;
    my $m = $model->_build($model->{batch_size} // 32);
    $m->_bn_commit if $m->can('_bn_commit');                                # medias móviles de BatchNorm al día
    my $batch = $o{batch_size} // 'N';                                     # lote simbólico por omisión
    my (@nodes, @inits, %init_done);
    my %oname;                                      # id del tensor simbólico -> nombre del tensor ONNX
    my %flat;                                       # id -> [C, H, W] si es un Flatten simple de NCHW (orden C,H,W)
    my %used = ();                                  # nombres de nodos ONNX ya usados
    my $uniq = sub { my $n = shift; my $k = $n; my $i = 1; $k = "${n}_" . $i++ while $used{$k}++; $k };
    my $init = sub {                                # inicializador (una vez por nombre: pesos compartidos)
        my ($name, $dims, $raw) = @_;
        push @inits, _tensor_f32($name, $dims, $raw) unless $init_done{$name}++;
        return $name;
    };
    my $init_i64 = sub {                            # inicializador int64
        my ($name, $dims, $vals) = @_;
        push @inits, _tensor_i64($name, $dims, $vals) unless $init_done{$name}++;
        return $name;
    };
    my $consumers = sub { my $id = shift; grep { grep { $_->{id} == $id } @{ $_->inputs } } @{ $model->{topo} } };
    my $act = sub {                                 # activación de la capa (activation => ...) como nodo aparte
        my ($L, $x, $nm, $rank) = @_;
        my $a = $L->{config}{activation};
        return $x if !defined $a || $a eq 'linear';
        if ($a eq 'relu6') {                        # Clip con min y max escalares (entradas desde opset 11)
            push @nodes, _node('Clip', $uniq->("${nm}_relu6"), [ $x, $init->('_const_zero_s', [], pack('f<', 0)),
                               $init->('_const_six_s', [], pack('f<', 6)) ], [ "${nm}_relu6" ]);
            return "${nm}_relu6";
        }
        if ($a eq 'gelu') {                         # exacta: x · ½ (1 + erf(x / √2)); opset 17 no tiene Gelu
            my $k = sub { my ($n, $v) = @_; $init->("_const_$n", [ 1 ], pack('f<', $v)) };
            my @t = map { "${nm}_gelu_$_" } qw(s erf 1p xh);
            push @nodes, _node('Div', $uniq->($t[0]), [ $x, $k->('sqrt2', sqrt 2) ], [ $t[0] ]);
            push @nodes, _node('Erf', $uniq->($t[1]), [ $t[0] ], [ $t[1] ]);
            push @nodes, _node('Add', $uniq->($t[2]), [ $t[1], $k->('one', 1) ], [ $t[2] ]);
            push @nodes, _node('Mul', $uniq->($t[3]), [ $x, $t[2] ], [ $t[3] ]);
            push @nodes, _node('Mul', $uniq->("${nm}_gelu"), [ $t[3], $k->('half', 0.5) ], [ "${nm}_gelu" ]);
            return "${nm}_gelu";
        }
        my %op = (relu => 'Relu', sigmoid => 'Sigmoid', tanh => 'Tanh', softmax => 'Softmax');
        my $op = $op{$a} or croak "save_onnx: capa '" . $L->name . "': activación '$a' aún no soportada en ONNX";
        my $out = "${nm}_$a";
        push @nodes, _node($op, $uniq->("${nm}_$a"), [ $x ], [ $out ], ($op eq 'Softmax' ? ([ 'axis', 'INT', $rank == 3 ? 2 : 1 ]) : ()));
        return $out;
    };

    my $in_t = $model->{inputs}[0];
    my $in_shape = $in_t->shape;
    # entrada: imagen (N, C, H, W); secuencia (N, L, C); ids enteros (N, L) si la consume un Embedding; vector (N, D)
    my $in_ids = @$in_shape == 1 && grep { $_->layer->class_name eq 'Embedding' } $consumers->($in_t->{id});
    my @in_vi = @$in_shape == 3 ? ([ $batch, $in_shape->[2], @{$in_shape}[0, 1] ], 1)
              : ([ $batch, @$in_shape ], $in_ids ? 7 : 1);
    for my $t (@{ $model->{topo} }) {
        my $L   = $t->layer;
        my $cls = $L->class_name;
        my $c   = $L->{config};
        my @x   = map { $oname{ $_->{id} } } @{ $t->inputs };
        my @xs  = map { $_->shape } @{ $t->inputs };
        my $nm  = $uniq->($L->name);
        my $out = $nm;
        if ($cls eq 'InputLayer') {
            $out = $L->name;
        }
        elsif ($cls eq 'Conv2D') {
            my ($H, $W, $Cin) = @{ $xs[0] };
            my ($kh, $kw) = @{ _pair($c->{kernel_size}) };
            my ($sh, $sw) = @{ _pair($c->{strides}) };
            my ($dh, $dw) = @{ _pair($c->{dilation_rate}) };
            my $p = $c->{padding};
            my $pads = ref $p ? [ @$p ] : lc $p eq 'same' ? _same_pads($H, $W, ($kh - 1) * $dh + 1, ($kw - 1) * $dw + 1, $sh, $sw)
                     : [ 0, 0, 0, 0 ];
            my $Wt = _param_pdl($m, $L->name . '_W');                        # dims PDL (Cout, Cin, kw, kh)
            my $wn = $init->($L->name . '_W', [ $c->{filters}, $Cin, $kh, $kw ], _raw($Wt->reorder(2, 3, 1, 0)));
            my @in = ($x[0], $wn);
            push @in, $init->($L->name . '_b', [ $c->{filters} ], _raw(_param_pdl($m, $L->name . '_b'))) if $c->{use_bias};
            my $lin = defined $c->{activation} && $c->{activation} ne 'linear' ? "${nm}_lin" : $nm;
            push @nodes, _node('Conv', $nm, \@in, [ $lin ], [ 'kernel_shape', 'INTS', [ $kh, $kw ] ],
                               [ 'strides', 'INTS', [ $sh, $sw ] ], [ 'dilations', 'INTS', [ $dh, $dw ] ], [ 'pads', 'INTS', $pads ]);
            $out = $act->($L, $lin, $nm, 4);
        }
        elsif ($cls eq 'Conv1D' || $cls eq 'MaxPooling1D' || $cls eq 'AveragePooling1D') {
            # secuencia (N, L, C): Transpose a (N, C, L), Conv / pool 1D de ONNX, Transpose de vuelta
            my ($Ls) = @{ $xs[0] };
            my $conv = $cls eq 'Conv1D';
            my ($k, $s, $d) = $conv ? @{$c}{qw(kernel_size strides dilation_rate)} : (@{$c}{qw(pool_size strides)}, 1);
            my $p = lc $c->{padding};
            my $pads = $p eq 'causal' ? [ ($k - 1) * $d, 0 ]
                     : $p eq 'same'   ? [ @{ _same_pads(1, $Ls, 1, ($k - 1) * $d + 1, 1, $s) }[1, 3] ] : [ 0, 0 ];
            push @nodes, _node('Transpose', $uniq->("${nm}_ncl"), [ $x[0] ], [ "${nm}_ncl" ], [ 'perm', 'INTS', [ 0, 2, 1 ] ]);
            my $y = "${nm}_y";
            if ($conv) {
                my $Wt = _param_pdl($m, $L->name . '_W');                    # dims PDL (Cout, Cin, k, 1)
                my $wn = $init->($L->name . '_W', [ $c->{filters}, $xs[0][1], $k ], _raw($Wt->reorder(2, 3, 1, 0)));
                my @in = ("${nm}_ncl", $wn);
                push @in, $init->($L->name . '_b', [ $c->{filters} ], _raw(_param_pdl($m, $L->name . '_b'))) if $c->{use_bias};
                push @nodes, _node('Conv', $nm, \@in, [ $y ], [ 'kernel_shape', 'INTS', [ $k ] ], [ 'strides', 'INTS', [ $s ] ],
                                   [ 'dilations', 'INTS', [ $d ] ], [ 'pads', 'INTS', $pads ]);
            } else {
                push @nodes, _node($cls eq 'MaxPooling1D' ? 'MaxPool' : 'AveragePool', $nm, [ "${nm}_ncl" ], [ $y ],
                                   [ 'kernel_shape', 'INTS', [ $k ] ], [ 'strides', 'INTS', [ $s ] ], [ 'pads', 'INTS', $pads ],
                                   ($cls eq 'AveragePooling1D' ? ([ 'count_include_pad', 'INT', 0 ]) : ()));
            }
            my $lin = $conv && defined $c->{activation} && $c->{activation} ne 'linear' ? "${nm}_lin" : $out;
            push @nodes, _node('Transpose', $uniq->("${nm}_nlc"), [ $y ], [ $lin ], [ 'perm', 'INTS', [ 0, 2, 1 ] ]);
            $out = $conv ? $act->($L, $lin, $nm, 3) : $lin;
        }
        elsif ($cls eq 'DepthwiseConv2D' || $cls eq 'SeparableConv2D') {
            # parte depthwise: Telar guarda un kernel C -> C diagonal; ONNX, Conv con group = C y pesos [C, 1, kh, kw]
            my ($H, $W, $C) = @{ $xs[0] };
            my ($kh, $kw) = @{ _pair($c->{kernel_size}) };
            my ($sh, $sw) = @{ _pair($c->{strides}) };
            my ($dh, $dw) = @{ _pair($c->{dilation_rate}) };
            my $pads = lc $c->{padding} eq 'same' ? _same_pads($H, $W, ($kh - 1) * $dh + 1, ($kw - 1) * $dw + 1, $sh, $sw) : [ 0, 0, 0, 0 ];
            my $sep = $cls eq 'SeparableConv2D';
            my $wname = $L->name . ($sep ? '_dw_W' : '_W');
            my $D = _param_pdl($m, $wname)->diagonal(0, 1);                  # dims PDL (C, kw, kh)
            my $wn = $init->($wname, [ $C, 1, $kh, $kw ], _raw($D->reorder(1, 2, 0)));
            my @in = ($x[0], $wn);
            push @in, $init->($L->name . '_b', [ $C ], _raw(_param_pdl($m, $L->name . '_b'))) if !$sep && $c->{use_bias};
            my $act_on = defined $c->{activation} && $c->{activation} ne 'linear';
            my $dwo = $sep ? "${nm}_dw" : $act_on ? "${nm}_lin" : $nm;
            push @nodes, _node('Conv', $sep ? $uniq->("${nm}_dw") : $nm, \@in, [ $dwo ], [ 'kernel_shape', 'INTS', [ $kh, $kw ] ],
                               [ 'strides', 'INTS', [ $sh, $sw ] ], [ 'dilations', 'INTS', [ $dh, $dw ] ], [ 'pads', 'INTS', $pads ],
                               [ 'group', 'INT', $C ]);
            my $lin = $dwo;
            if ($sep) {                                                       # parte pointwise: Conv 1x1
                my $pw = $init->($L->name . '_pw_W', [ $c->{filters}, $C, 1, 1 ], _raw(_param_pdl($m, $L->name . '_pw_W')->reorder(2, 3, 1, 0)));
                my @pin = ($dwo, $pw);
                push @pin, $init->($L->name . '_b', [ $c->{filters} ], _raw(_param_pdl($m, $L->name . '_b'))) if $c->{use_bias};
                $lin = $act_on ? "${nm}_lin" : $nm;
                push @nodes, _node('Conv', $nm, \@pin, [ $lin ], [ 'kernel_shape', 'INTS', [ 1, 1 ] ]);
            }
            $out = $act->($L, $lin, $nm, 4);
        }
        elsif ($cls eq 'Conv2DTranspose') {
            # Telar (sin flip): y[i*s + k - pT] += x[i] * W[k, ci, co], pesos [kh,kw,Cin,Cout]; es la semántica de
            # ConvTranspose de ONNX con pesos [Cin, Cout, kh, kw]. 'same' (regla TF, OH = H*s): relleno total
            # max(0, k - s), pT = floor(total/2); si k < s faltan s - k filas al final, que van como output_padding.
            my $Cin = $xs[0][2];
            my ($kh, $kw) = @{ _pair($c->{kernel_size}) };
            my ($sh, $sw) = @{ _pair($c->{strides}) };
            my ($pads, $opad) = ([ 0, 0, 0, 0 ], [ 0, 0 ]);
            if (lc $c->{padding} eq 'same') {
                my ($th, $tw) = map { $_ > 0 ? $_ : 0 } ($kh - $sh, $kw - $sw);
                $pads = [ int($th / 2), int($tw / 2), $th - int($th / 2), $tw - int($tw / 2) ];
                $opad = [ map { $_ > 0 ? $_ : 0 } ($sh - $kh, $sw - $kw) ];
            }
            my $Wt = _param_pdl($m, $L->name . '_W');                        # dims PDL (Cout, Cin, kw, kh)
            my $wn = $init->($L->name . '_W', [ $Cin, $c->{filters}, $kh, $kw ], _raw($Wt->reorder(2, 3, 0, 1)));
            my @in = ($x[0], $wn);
            push @in, $init->($L->name . '_b', [ $c->{filters} ], _raw(_param_pdl($m, $L->name . '_b'))) if $c->{use_bias};
            my $lin = defined $c->{activation} && $c->{activation} ne 'linear' ? "${nm}_lin" : $nm;
            push @nodes, _node('ConvTranspose', $nm, \@in, [ $lin ], [ 'kernel_shape', 'INTS', [ $kh, $kw ] ],
                               [ 'strides', 'INTS', [ $sh, $sw ] ], [ 'pads', 'INTS', $pads ],
                               ($opad->[0] || $opad->[1] ? ([ 'output_padding', 'INTS', $opad ]) : ()));
            $out = $act->($L, $lin, $nm, 4);
        }
        elsif ($cls eq 'Dense') {
            my $din = $xs[0][-1];
            my $Wt  = _param_pdl($m, $L->name . '_W');                       # dims PDL (units, Din, 1, 1)
            my $u   = $c->{units};
            my $lin = defined $c->{activation} && $c->{activation} ne 'linear' ? "${nm}_lin" : $nm;
            my $bn  = $c->{use_bias} ? $init->($L->name . '_b', [ $u ], _raw(_param_pdl($m, $L->name . '_b'))) : undef;
            if (@{ $xs[0] } == 1) {                                           # vector (N, Din): Gemm
                my $B = $Wt->reshape($u, $din);
                if (my $f = $flat{ $t->inputs->[0]{id} }) {                  # filas en orden (H,W,C) -> (C,H,W)
                    my ($C, $H, $W) = @$f;
                    $B = $B->reshape($u, $C, $W, $H)->reorder(0, 2, 3, 1)->clump(1, 2, 3);
                }
                my $wn = $init->($L->name . '_W' . ($flat{ $t->inputs->[0]{id} } ? '_chw' : ''), [ $din, $u ], _raw($B));
                push @nodes, _node('Gemm', $nm, [ $x[0], $wn, (defined $bn ? $bn : ()) ], [ $lin ]);
                $out = $act->($L, $lin, $nm, 2);
            } elsif (@{ $xs[0] } == 3) {                                      # imagen: Conv 1x1 por píxel
                my $wn = $init->($L->name . '_W', [ $u, $din, 1, 1 ], _raw($Wt->reorder(2, 3, 1, 0)));
                push @nodes, _node('Conv', $nm, [ $x[0], $wn, (defined $bn ? $bn : ()) ], [ $lin ], [ 'kernel_shape', 'INTS', [ 1, 1 ] ]);
                $out = $act->($L, $lin, $nm, 4);
            } else {                                                          # secuencia (N, L, Din): MatMul + Add
                my $wn = $init->($L->name . '_W', [ $din, $u ], _raw($Wt));
                my $mm = defined $bn ? "${nm}_mm" : $lin;
                push @nodes, _node('MatMul', $uniq->("${nm}_mm"), [ $x[0], $wn ], [ $mm ]);
                push @nodes, _node('Add', $nm, [ $mm, $bn ], [ $lin ]) if defined $bn;
                $out = $act->($L, $lin, $nm, 3);
            }
        }
        elsif ($cls eq 'BatchNormalization') {
            my @p = map { $init->($L->name . "_$_", [ $xs[0][-1] ], _raw(_param_pdl($m, $L->name . "_$_"))) }
                    qw(gamma beta moving_mean moving_var);
            push @nodes, _node('BatchNormalization', $nm, [ $x[0], @p ], [ $out ], [ 'epsilon', 'FLOAT', $c->{epsilon} ]);
        }
        elsif ($cls eq 'InstanceNormalization') {                              # por (n, c) sobre H*W, varianza sesgada
            my @p = map { $init->($L->name . "_$_", [ $xs[0][-1] ], _raw(_param_pdl($m, $L->name . "_$_"))) } qw(gamma beta);
            push @nodes, _node('InstanceNormalization', $nm, [ $x[0], @p ], [ $out ], [ 'epsilon', 'FLOAT', $c->{epsilon} ]);
        }
        elsif ($cls eq 'UnitNormalization') {
            # x / sqrt(Σ_canales x² + eps), exacta con epsilon (LpNormalization de ONNX no lo tiene): los canales son el
            # eje 1 tanto en NCHW como en (N, D)
            my $en = $init->($L->name . '_eps', [ 1 ], pack('f<', $c->{epsilon}));
            push @nodes, _node('ReduceSumSquare', $uniq->("${nm}_ss"), [ $x[0] ], [ "${nm}_ss" ],
                               [ 'axes', 'INTS', [ 1 ] ], [ 'keepdims', 'INT', 1 ]);
            push @nodes, _node('Add',  $uniq->("${nm}_sse"),  [ "${nm}_ss", $en ], [ "${nm}_sse" ]);
            push @nodes, _node('Sqrt', $uniq->("${nm}_norm"), [ "${nm}_sse" ],     [ "${nm}_norm" ]);
            push @nodes, _node('Div',  $nm, [ $x[0], "${nm}_norm" ], [ $out ]);
        }
        elsif ($cls eq 'MaxPooling2D' || $cls eq 'AveragePooling2D') {
            my ($H, $W) = @{ $xs[0] };
            my ($kh, $kw) = @{ _pair($c->{pool_size}) };
            my ($sh, $sw) = @{ _pair($c->{strides}) };
            my $pads = lc $c->{padding} eq 'same' ? _same_pads($H, $W, $kh, $kw, $sh, $sw) : [ 0, 0, 0, 0 ];
            push @nodes, _node($cls eq 'MaxPooling2D' ? 'MaxPool' : 'AveragePool', $nm, [ $x[0] ], [ $out ],
                               [ 'kernel_shape', 'INTS', [ $kh, $kw ] ], [ 'strides', 'INTS', [ $sh, $sw ] ], [ 'pads', 'INTS', $pads ],
                               ($cls eq 'AveragePooling2D' ? ([ 'count_include_pad', 'INT', 0 ]) : ()));   # como Keras
        }
        elsif ($cls eq 'GlobalAveragePooling2D' || $cls eq 'GlobalMaxPooling2D') {   # (H,W,C) -> (C): pool + Flatten
            push @nodes, _node($cls =~ /Average/ ? 'GlobalAveragePool' : 'GlobalMaxPool', $nm, [ $x[0] ], [ "${nm}_pool" ]);
            push @nodes, _node('Flatten', $uniq->("${nm}_flat"), [ "${nm}_pool" ], [ $out ], [ 'axis', 'INT', 1 ]);
        }
        elsif ($cls eq 'Flatten') {
            my $s = $xs[0];
            if (@$s == 1) { $out = $x[0] }                                    # ya es un vector
            elsif (@$s == 3 && $s->[0] * $s->[1] == 1) {                       # (1,1,C): el orden no cambia
                push @nodes, _node('Flatten', $nm, [ $x[0] ], [ $out ], [ 'axis', 'INT', 1 ]);
            }
            elsif (@$s == 3) {
                # consumidores efectivos (atravesando Dropout); la salida del modelo cuenta como un consumidor no Dense
                my %is_out = map { $_->{id} => 1 } @{ $model->{outputs} };
                my $eff; $eff = sub { my $id = shift; ($is_out{$id} ? ('salida') : ()),
                    map { $_->layer->class_name eq 'Dropout' ? $eff->($_->{id}) : $_ } $consumers->($id) };
                my @cons = $eff->($t->{id});
                my $all_dense = @cons && !grep { !ref $_ || $_->layer->class_name ne 'Dense' } @cons;
                if ($all_dense) {                                              # Flatten simple: orden (C, H, W)
                    push @nodes, _node('Flatten', $nm, [ $x[0] ], [ $out ], [ 'axis', 'INT', 1 ]);
                    $flat{ $t->{id} } = [ $s->[2], $s->[0], $s->[1] ];
                } else {                                                       # orden exacto de Telar: (H, W, C)
                    push @nodes, _node('Transpose', $uniq->("${nm}_nhwc"), [ $x[0] ], [ "${nm}_nhwc" ], [ 'perm', 'INTS', [ 0, 2, 3, 1 ] ]);
                    push @nodes, _node('Flatten', $nm, [ "${nm}_nhwc" ], [ $out ], [ 'axis', 'INT', 1 ]);
                }
            }
            else {                                                             # secuencia (L, C): mismo orden en ONNX
                push @nodes, _node('Flatten', $nm, [ $x[0] ], [ $out ], [ 'axis', 'INT', 1 ]);
            }
        }
        elsif ($cls eq 'Reshape') {
            # Telar reordena en su orden de memoria (H, W, C) / (L, C) / (D): las imágenes pasan por NHWC y vuelven a NCHW
            my $to = $L->output_shape($xs[0]);
            my $src = $x[0];
            if (@{ $xs[0] } == 3) {
                push @nodes, _node('Transpose', $uniq->("${nm}_nhwc"), [ $src ], [ "${nm}_nhwc" ], [ 'perm', 'INTS', [ 0, 2, 3, 1 ] ]);
                $src = "${nm}_nhwc";
            }
            my $sh = $init_i64->("${nm}_shape", [ 1 + @$to ], [ 0, @$to ]);
            my $r = @$to == 3 ? "${nm}_hwc" : $out;
            push @nodes, _node('Reshape', $uniq->("${nm}_r"), [ $src, $sh ], [ $r ]);
            push @nodes, _node('Transpose', $uniq->("${nm}_nchw"), [ $r ], [ $out ], [ 'perm', 'INTS', [ 0, 3, 1, 2 ] ]) if @$to == 3;
        }
        elsif ($cls eq 'Dropout') { $out = $x[0]; $flat{ $t->{id} } = $flat{ $t->inputs->[0]{id} } if $flat{ $t->inputs->[0]{id} } }
        elsif ($cls eq 'Activation' || $cls eq 'ReLU' || $cls eq 'Softmax') {
            $out = $act->($L, $x[0], $nm, scalar(@{ $xs[0] }) + 1);
        }
        elsif ($cls eq 'Add') {
            push @nodes, _node('Add', $nm, [ @x[0, 1] ], [ $out ]);
        }
        elsif ($cls eq 'Concatenate') {                                        # canales: eje 1 en NCHW y en (N, D); 2 en (N, L, C)
            push @nodes, _node('Concat', $nm, [ @x[0, 1] ], [ $out ], [ 'axis', 'INT', @{ $xs[0] } == 2 ? 2 : 1 ]);
        }
        elsif ($cls eq 'UpSampling2D') {                                       # vecino más cercano x2: fila = floor(oy/2)
            my $sc = $init->("${nm}_scales", [ 4 ], pack('f<*', 1, 1, 2, 2));
            push @nodes, _node('Resize', $nm, [ $x[0], '', $sc ], [ $out ], [ 'mode', 'STRING', 'nearest' ],
                               [ 'coordinate_transformation_mode', 'STRING', 'asymmetric' ], [ 'nearest_mode', 'STRING', 'floor' ]);
        }
        elsif ($cls eq 'ZeroPadding2D') {                                      # pads: inicios (N,C,H,W) y luego finales
            my ($tb, $lr) = @{ $c->{padding} };
            my $pn = $init_i64->("${nm}_pads", [ 8 ], [ 0, 0, $tb->[0], $lr->[0], 0, 0, $tb->[1], $lr->[1] ]);
            push @nodes, _node('Pad', $nm, [ $x[0], $pn ], [ $out ]);
        }
        elsif ($cls eq 'Cropping2D') {
            my ($H, $W) = @{ $xs[0] };
            my ($tb, $lr) = @{ $c->{cropping} };
            my @sl = ($init_i64->("${nm}_starts", [ 2 ], [ $tb->[0], $lr->[0] ]),
                      $init_i64->("${nm}_ends",   [ 2 ], [ $H - $tb->[1], $W - $lr->[1] ]),
                      $init_i64->("${nm}_axes",   [ 2 ], [ 2, 3 ]));
            push @nodes, _node('Slice', $nm, [ $x[0], @sl ], [ $out ]);
        }
        elsif ($cls eq 'Embedding') {                                          # Gather de la tabla [V, D] con ids int64
            my ($V, $Dm) = @{$c}{qw(input_dim output_dim)};
            my $wn = $init->($L->name . '_W', [ $V, $Dm ], _raw(_param_pdl($m, $L->name . '_W')));
            push @nodes, _node('Gather', $nm, [ $wn, $x[0] ], [ $out ], [ 'axis', 'INT', 0 ]);
        }
        elsif ($cls eq 'PositionEmbedding') {                                  # constante: las filas 0..L-1 de la tabla
            my ($Ls, $Dm) = @{ $xs[0] };
            my $T = _param_pdl($m, $L->name . '_W')->slice(':,0:' . ($Ls - 1));   # PDL (D, L)
            $out = $init->($L->name . "_pos$Ls", [ $Ls, $Dm ], _raw($T));       # [L, D]: se suma con difusión
        }
        elsif ($cls eq 'LayerNormalization') {
            my @p = map { $init->($L->name . "_$_", [ $xs[0][-1] ], _raw(_param_pdl($m, $L->name . "_$_"))) } qw(gamma beta);
            push @nodes, _node('LayerNormalization', $nm, [ $x[0], @p ], [ $out ], [ 'axis', 'INT', -1 ], [ 'epsilon', 'FLOAT', $c->{epsilon} ]);
        }
        elsif ($cls eq 'GlobalAveragePooling1D' || $cls eq 'GlobalMaxPooling1D') {   # (N, L, C) -> (N, C)
            push @nodes, _node($cls =~ /Average/ ? 'ReduceMean' : 'ReduceMax', $nm, [ $x[0] ], [ $out ],
                               [ 'axes', 'INTS', [ 1 ] ], [ 'keepdims', 'INT', 0 ]);
        }
        elsif ($cls eq 'MultiHeadAttention') {
            # proyecciones por MatMul + Add, cabezas con Reshape [0, 0, h, d] + Transpose, softmax(Q·Kᵀ·escala [+ máscara])
            my ($h, $dk, $dv) = @{$c}{qw(num_heads key_dim value_dim)};
            my $w = $L->name;
            my ($qx, $vx, $kx) = (@x[0, 1], $x[2] // $x[1]);
            my ($qs, $vs, $ks) = (@xs[0, 1], $xs[2] // $xs[1]);
            my $mmb = sub { my ($in, $wname, $bname, $din, $dout, $o) = @_;
                my $wn = $init->($wname, [ $din, $dout ], _raw(_param_pdl($m, $wname)));
                if ($c->{use_bias}) {
                    push @nodes, _node('MatMul', $uniq->("${o}_mm"), [ $in, $wn ], [ "${o}_mm" ]);
                    push @nodes, _node('Add', $uniq->($o), [ "${o}_mm", $init->($bname, [ $dout ], _raw(_param_pdl($m, $bname))) ], [ $o ]);
                } else { push @nodes, _node('MatMul', $uniq->($o), [ $in, $wn ], [ $o ]) }
                return $o };
            my $heads = sub { my ($in, $tag, $din, $d, $perm) = @_;
                my $o = $mmb->($in, "${w}_${tag}_W", "${w}_${tag}_b", $din, $h * $d, "${nm}_$tag");
                push @nodes, _node('Reshape', $uniq->("${o}_heads"), [ $o, $init_i64->("${nm}_${tag}_shape", [ 4 ], [ 0, 0, $h, $d ]) ], [ "${o}_heads" ]);
                push @nodes, _node('Transpose', $uniq->("${o}_t"), [ "${o}_heads" ], [ "${o}_t" ], [ 'perm', 'INTS', $perm ]);
                return "${o}_t" };
            my $Q = $heads->($qx, 'query', $qs->[1], $dk, [ 0, 2, 1, 3 ]);         # (N, h, Lq, dk)
            my $K = $heads->($kx, 'key',   $ks->[1], $dk, [ 0, 2, 3, 1 ]);         # (N, h, dk, Lk)
            my $V = $heads->($vx, 'value', $vs->[1], $dv, [ 0, 2, 1, 3 ]);         # (N, h, Lk, dv)
            push @nodes, _node('MatMul', $uniq->("${nm}_qk"), [ $Q, $K ], [ "${nm}_qk" ]);
            push @nodes, _node('Mul', $uniq->("${nm}_scores"), [ "${nm}_qk", $init->("${nm}_scale", [], pack('f<', 1 / sqrt($dk))) ], [ "${nm}_scores" ]);
            my $S = "${nm}_scores";
            if ($c->{use_causal_mask}) {                                          # -1e9 donde la key es posterior a la query
                my ($Lq, $Lk) = ($qs->[0], $ks->[0]);
                my $mk = $init->("${nm}_causal", [ $Lq, $Lk ], pack('f<*', map { my $i = $_; map { $_ > $i ? -1e9 : 0 } 0 .. $Lk - 1 } 0 .. $Lq - 1));
                push @nodes, _node('Add', $uniq->("${nm}_masked"), [ $S, $mk ], [ "${nm}_masked" ]);
                $S = "${nm}_masked";
            }
            push @nodes, _node('Softmax', $uniq->("${nm}_att"), [ $S ], [ "${nm}_att" ], [ 'axis', 'INT', -1 ]);
            push @nodes, _node('MatMul', $uniq->("${nm}_ctx"), [ "${nm}_att", $V ], [ "${nm}_ctx" ]);
            push @nodes, _node('Transpose', $uniq->("${nm}_ctx_t"), [ "${nm}_ctx" ], [ "${nm}_ctx_t" ], [ 'perm', 'INTS', [ 0, 2, 1, 3 ] ]);
            push @nodes, _node('Reshape', $uniq->("${nm}_merge"), [ "${nm}_ctx_t", $init_i64->("${nm}_merge_shape", [ 3 ], [ 0, 0, $h * $dv ]) ], [ "${nm}_merge" ]);
            $out = $mmb->("${nm}_merge", "${w}_attention_output_W", "${w}_attention_output_b", $h * $dv,
                          $c->{output_shape} // $qs->[1], $nm);
        }
        elsif ($cls eq 'LSTM' || $cls eq 'GRU' || $cls eq 'Bidirectional') {
            # operaciones LSTM / GRU de ONNX: X [L, N, C]; W [dir, G·H, C], R [dir, G·H, H], B [dir, 2·G·H] (Wb, Rb).
            # Compuertas: Keras LSTM i,f,c,o -> ONNX i,o,f,c; GRU z,r,h en ambos (reset_after = linear_before_reset 1)
            require PDL::Lite;
            my $in = $cls eq 'Bidirectional' ? $L->{_inner} : $L;
            my ($cell, $G, $Hh, $rs) = ($in->_cell, $in->_gates, $in->{config}{units}, $in->{config}{return_sequences});
            my @pref = $cls eq 'Bidirectional' ? ($L->name . '_forward', $L->name . '_backward') : ($L->name);
            my $ord = PDL->pdl($cell eq 'lstm' ? [ 0, 3, 1, 2 ] : [ 0, 1, 2 ]);
            my $Cin = $xs[0][1];
            my $gates = sub { my ($t) = @_; my $X = ($t->dims)[0];             # PDL (X, G·H): reordena los bloques
                $t->reshape($X, $Hh, $G)->dice_axis(2, $ord)->reshape($X, $G * $Hh) };
            my ($Wr, $Rr, $Br) = ('', '', '');
            for my $p (@pref) {
                $Wr .= _raw($gates->(_param_pdl($m, "${p}_kernel")->xchg(0, 1)));             # [G·H, C]
                $Rr .= _raw($gates->(_param_pdl($m, "${p}_recurrent_kernel")->xchg(0, 1)));   # [G·H, H]
                my $b = _param_pdl($m, "${p}_bias");
                my ($bx, $bh) = $cell eq 'lstm' ? ($b, PDL->zeroes(PDL::float(), $G * $Hh)) : ($b->slice(':,(0)'), $b->slice(':,(1)'));
                $Br .= _raw($gates->($bx->dummy(0, 1))) . _raw($gates->($bh->dummy(0, 1)));
            }
            my $nd = @pref;
            push @nodes, _node('Transpose', $uniq->("${nm}_x_lnc"), [ $x[0] ], [ "${nm}_x_lnc" ], [ 'perm', 'INTS', [ 1, 0, 2 ] ]);
            push @nodes, _node(uc $cell, $nm, [ "${nm}_x_lnc", $init->("${nm}_W", [ $nd, $G * $Hh, $Cin ], $Wr),
                                                $init->("${nm}_R", [ $nd, $G * $Hh, $Hh ], $Rr), $init->("${nm}_B", [ $nd, 2 * $G * $Hh ], $Br) ],
                               [ "${nm}_Y", "${nm}_Yh" ], [ 'hidden_size', 'INT', $Hh ],
                               [ 'direction', 'STRING', $nd == 2 ? 'bidirectional' : 'forward' ],
                               ($cell eq 'gru' ? ([ 'linear_before_reset', 'INT', 1 ]) : ()));
            if ($rs) {                                                            # Y [L, dir, N, H] -> (N, L, dir·H)
                push @nodes, _node('Transpose', $uniq->("${nm}_Y_t"), [ "${nm}_Y" ], [ "${nm}_Y_t" ], [ 'perm', 'INTS', [ 2, 0, 1, 3 ] ]);
                push @nodes, _node('Reshape', $uniq->("${nm}_seq"), [ "${nm}_Y_t", $init_i64->("${nm}_seq_shape", [ 3 ], [ 0, 0, $nd * $Hh ]) ], [ $out ]);
            } else {                                                              # Y_h [dir, N, H] -> (N, dir·H)
                push @nodes, _node('Transpose', $uniq->("${nm}_Yh_t"), [ "${nm}_Yh" ], [ "${nm}_Yh_t" ], [ 'perm', 'INTS', [ 1, 0, 2 ] ]);
                push @nodes, _node('Reshape', $uniq->("${nm}_last"), [ "${nm}_Yh_t", $init_i64->("${nm}_last_shape", [ 2 ], [ 0, $nd * $Hh ]) ], [ $out ]);
            }
        }
        else { croak "save_onnx: capa '" . $L->name . "' ($cls) aún no soportada en la exportación a ONNX" }
        $oname{ $t->{id} } = $out;
    }

    my $out_t = $model->{outputs}[0];
    my $os = $out_t->shape;
    my $out_name = $oname{ $out_t->{id} };
    if ($out_name eq $in_t->layer->name) {                                    # modelo identidad: ONNX pide nodos
        push @nodes, _node('Identity', $uniq->('output'), [ $out_name ], [ 'output' ]); $out_name = 'output';
    }
    my @oshape = @$os <= 2 ? ($batch, @$os) : ($batch, $os->[2], $os->[0], $os->[1]);   # vector, secuencia (N,L,C) o NCHW
    my $graph = '';
    $graph .= _fbytes(1, $_) for @nodes;
    $graph .= _fbytes(2, $model->{name} // 'telar');
    $graph .= _fbytes(5, $_) for @inits;
    $graph .= _fbytes(11, _value_info($in_t->layer->name, @in_vi));
    $graph .= _fbytes(12, _value_info($out_name, \@oshape));
    require AI::Telar;
    return _fint(1, $IR_VERSION)
         . _fbytes(2, 'AI::Telar') . _fbytes(3, $AI::Telar::VERSION // '0')
         . _fbytes(7, $graph)
         . _fbytes(8, _fbytes(1, '') . _fint(2, $OPSET));
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Export::ONNX - export Peras models to ONNX (opset 17), in pure Perl

=head1 SYNOPSIS

  $model->save_onnx('detecta_buque.onnx');
  # or
  use AI::Telar::Export::ONNX;
  AI::Telar::Export::ONNX::save_onnx($model, 'detecta_buque.onnx', batch_size => 1);

=head1 DESCRIPTION

Writes a standard ONNX graph (opset 17, IR version 8; images in NCHW, sequences in (N, L, C)) with the model's weights, for inference in other
runtimes (onnxruntime, PyTorch, OpenCV, ...). The input is C<(N, C, H, W)> and the batch dimension is symbolic
(C<N>) unless C<batch_size> is given. Telar's NHWC layout and HWIO weights are converted: convolution weights to
OIHW (transposed convolutions to IOHW, as C<ConvTranspose>), C<same> padding to explicit C<pads> (the TensorFlow rule that Telar uses), and the rows of a Dense layer that
follows a C<Flatten> are permuted from (H, W, C) to ONNX's (C, H, W) order. A Dense layer on an image is exported as
a 1x1 convolution; Dropout is omitted; BatchNormalization keeps its moving averages (inference mode); InstanceNormalization maps to the ONNX operator of
the same name; UnitNormalization is written as x / Sqrt(ReduceSumSquare(x) + epsilon), keeping its epsilon.

UpSampling2D becomes C<Resize> (nearest, scales 1,1,2,2, asymmetric coordinates with floor: the same rows and
columns Telar copies), ZeroPadding2D a constant C<Pad> and Cropping2D a C<Slice> on the H and W axes.

Supported layers: InputLayer (images), Conv2D, DepthwiseConv2D and SeparableConv2D (C<Conv> with C<group> = channels,
plus a 1x1 C<Conv> for the pointwise part), Conv2DTranspose, Dense, BatchNormalization, InstanceNormalization, MaxPooling2D, AveragePooling2D,
GlobalAveragePooling2D, GlobalMaxPooling2D, Flatten, Dropout, Activation, ReLU, Softmax, Add, Concatenate,
UnitNormalization, UpSampling2D, ZeroPadding2D, Cropping2D, and for sequences Embedding (C<Gather>, int64 ids
input), PositionEmbedding (a constant added by broadcasting), LayerNormalization, MultiHeadAttention (MatMul,
Reshape, Transpose, Softmax, with the causal mask as an added constant), Dense on a sequence (MatMul + Add),
GlobalAveragePooling1D, GlobalMaxPooling1D, LSTM, GRU and Bidirectional (ONNX C<LSTM> / C<GRU> with the Keras gates
reordered; GRU with C<linear_before_reset>), Conv1D (including C<causal> padding), MaxPooling1D and AveragePooling1D
(1D ONNX operators between two C<Transpose> nodes), Reshape (in Telar's (H, W, C) memory order), Flatten of a sequence; activations relu,
sigmoid, tanh, softmax and gelu (exact, as C<Erf> and arithmetic, since opset 17 has no C<Gelu>). Anything else dies naming the layer. The format is described in
F<docs/FORMATO.md> (Spanish).

=cut
