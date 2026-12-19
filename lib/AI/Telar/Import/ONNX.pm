package AI::Telar::Import::ONNX;
# Lector de modelos ONNX en Perl puro (decodificador protobuf propio, sin dependencias).
#   my $m = AI::Telar::Import::ONNX::read_onnx('resnet18-v1-7.onnx');
#   $m->{graph}{nodes}        [ { op, name, inputs => [..], outputs => [..], attrs => { .. } }, ... ]
#   $m->{graph}{initializers} { nombre => { dims => [..], data_type => n, raw => bytes | data => [..] } }
#   $m->{graph}{inputs}/{outputs}  [ { name, elem_type, shape => [ n | 'N' ] } ]
#   tensor_to_pdl($tensor)    PDL con dims en orden ONNX invertido (como guarda PDL: el último eje primero)
use strict;
use warnings;

our $VERSION = '0.10';

# --- protobuf: lectura de bajo nivel sobre (\$buf, \$pos, $end) ---
sub _varint {
    my ($b, $p) = @_;
    my ($v, $s) = (0, 0);
    while (1) {
        die "ONNX: varint truncado\n" if $$p >= length $$b;
        my $c = ord substr($$b, $$p++, 1);
        $v |= ($c & 0x7f) << $s;
        return $v unless $c & 0x80;
        $s += 7;
        die "ONNX: varint demasiado largo\n" if $s > 63;
    }
}
sub _s64 { unpack 'q<', pack 'Q<', $_[0] }      # int64 con signo (p. ej. axis = -1)

# recorre los campos de un mensaje; $cb->($campo, $tipo, $valor) — tipo 0 varint, 1 fixed64, 2 bytes, 5 fixed32
sub _fields {
    my ($buf, $cb) = @_;
    my $p = 0; my $end = length $buf;
    while ($p < $end) {
        my $key = _varint(\$buf, \$p);
        my ($f, $t) = ($key >> 3, $key & 7);
        my $v;
        if    ($t == 0) { $v = _varint(\$buf, \$p) }
        elsif ($t == 1) { $v = substr($buf, $p, 8); $p += 8 }
        elsif ($t == 2) { my $n = _varint(\$buf, \$p); $v = substr($buf, $p, $n); $p += $n }
        elsif ($t == 5) { $v = substr($buf, $p, 4); $p += 4 }
        else  { die "ONNX: tipo de campo protobuf $t no soportado\n" }
        die "ONNX: mensaje truncado\n" if $p > $end;
        $cb->($f, $t, $v);
    }
}
sub _packed_varints { my ($v) = @_; my @o; my $p = 0; push @o, _s64(_varint(\$v, \$p)) while $p < length $v; @o }

# --- mensajes ONNX ---
sub _tensor {                                   # TensorProto
    my ($buf) = @_;
    my %t = (dims => [], data_type => 0);
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if    ($f == 1) { push @{ $t{dims} }, $t == 2 ? _packed_varints($v) : _s64($v) }
        elsif ($f == 2) { $t{data_type} = $v }
        elsif ($f == 8) { $t{name} = $v }
        elsif ($f == 9) { $t{raw} = $v }
        elsif ($f == 4) { push @{ $t{data} }, $t == 2 ? unpack('f<*', $v) : unpack('f<', $v) }   # float_data
        elsif ($f == 5) { push @{ $t{data} }, $t == 2 ? _packed_varints($v) : _s64($v) }         # int32_data
        elsif ($f == 7) { push @{ $t{data} }, $t == 2 ? _packed_varints($v) : _s64($v) }         # int64_data
        elsif ($f == 10){ push @{ $t{data} }, $t == 2 ? unpack('d<*', $v) : unpack('d<', $v) }   # double_data
        elsif ($f == 13){ $t{external} = 1 }
    });
    return \%t;
}
sub _attribute {                                # AttributeProto
    my ($buf) = @_;
    my (%a, @floats, @ints, @strings, $have);
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if    ($f == 1)  { $a{name} = $v }
        elsif ($f == 20) { $a{type} = $v }
        elsif ($f == 2)  { $a{value} = unpack 'f<', $v }
        elsif ($f == 3)  { $a{value} = _s64($v) }
        elsif ($f == 4)  { $a{value} = $v }
        elsif ($f == 5)  { $a{value} = _tensor($v) }
        elsif ($f == 6)  { $a{value} = _graph($v) }
        elsif ($f == 7)  { push @floats, $t == 2 ? unpack('f<*', $v) : unpack('f<', $v); $have = \@floats }
        elsif ($f == 8)  { push @ints, $t == 2 ? _packed_varints($v) : _s64($v); $have = \@ints }
        elsif ($f == 9)  { push @strings, $v; $have = \@strings }
    });
    $a{value} = $have if !exists $a{value} && $have;
    $a{value} = [] if !exists $a{value} && ($a{type} // 0) >= 6;   # lista vacía
    return \%a;
}
sub _node {                                     # NodeProto
    my ($buf) = @_;
    my %n = (inputs => [], outputs => [], attrs => {});
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if    ($f == 1) { push @{ $n{inputs} },  $v }
        elsif ($f == 2) { push @{ $n{outputs} }, $v }
        elsif ($f == 3) { $n{name} = $v }
        elsif ($f == 4) { $n{op} = $v }
        elsif ($f == 7) { $n{domain} = $v }
        elsif ($f == 5) { my $a = _attribute($v); $n{attrs}{ $a->{name} } = $a->{value} }
    });
    return \%n;
}
sub _value_info {                               # ValueInfoProto -> { name, elem_type, shape }
    my ($buf) = @_;
    my %vi = (shape => []);
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if ($f == 1) { $vi{name} = $v }
        elsif ($f == 2) {                       # TypeProto
            _fields($v, sub { my ($f2, $t2, $v2) = @_; return unless $f2 == 1;          # tensor_type
                _fields($v2, sub { my ($f3, $t3, $v3) = @_;
                    if ($f3 == 1) { $vi{elem_type} = $v3 }
                    elsif ($f3 == 2) {          # TensorShapeProto
                        _fields($v3, sub { my ($f4, $t4, $v4) = @_; return unless $f4 == 1;
                            my $d;
                            _fields($v4, sub { my ($f5, $t5, $v5) = @_; $d = $f5 == 1 ? _s64($v5) : $v5 });
                            push @{ $vi{shape} }, $d // '?';
                        });
                    }
                });
            });
        }
    });
    return \%vi;
}
sub _graph {                                    # GraphProto
    my ($buf) = @_;
    my %g = (nodes => [], initializers => {}, init_order => [], inputs => [], outputs => []);
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if    ($f == 1)  { push @{ $g{nodes} }, _node($v) }
        elsif ($f == 2)  { $g{name} = $v }
        elsif ($f == 5)  { my $x = _tensor($v); $g{initializers}{ $x->{name} } = $x; push @{ $g{init_order} }, $x->{name} }
        elsif ($f == 11) { push @{ $g{inputs} },  _value_info($v) }
        elsif ($f == 12) { push @{ $g{outputs} }, _value_info($v) }
    });
    # las entradas "de verdad" son las que no son pesos
    $g{data_inputs} = [ grep { !exists $g{initializers}{ $_->{name} } } @{ $g{inputs} } ];
    return \%g;
}

sub read_onnx {
    my ($file) = @_;
    open my $fh, '<:raw', $file or die "ONNX: no puedo abrir $file: $!\n";
    local $/; my $buf = <$fh>; close $fh;
    my %m = (opset => {});
    _fields($buf, sub {
        my ($f, $t, $v) = @_;
        if    ($f == 1) { $m{ir_version} = $v }
        elsif ($f == 2) { $m{producer_name} = $v }
        elsif ($f == 3) { $m{producer_version} = $v }
        elsif ($f == 7) { $m{graph} = _graph($v) }
        elsif ($f == 8) { my ($d, $ver) = ('', 0);
                          _fields($v, sub { my ($f2, $t2, $v2) = @_; $f2 == 1 ? ($d = $v2) : $f2 == 2 ? ($ver = $v2) : () });
                          $m{opset}{ $d eq '' ? 'ai.onnx' : $d } = $ver }
    });
    die "ONNX: $file no tiene grafo\n" unless $m{graph};
    my @ext = grep { $m{graph}{initializers}{$_}{external} } keys %{ $m{graph}{initializers} };
    die "ONNX: pesos en archivos externos (external_data) no soportados: @ext[0..($#ext < 2 ? $#ext : 2)]\n" if @ext;
    return \%m;
}

# tipos ONNX: 1 float, 6 int32, 7 int64, 11 double
my %PACK = (1 => 'f<', 6 => 'l<', 7 => 'q<', 11 => 'd<');
sub tensor_values {                             # lista Perl plana (para tensores chicos: shapes, ejes)
    my ($t) = @_;
    return @{ $t->{data} } if $t->{data};
    my $pk = $PACK{ $t->{data_type} } // die "ONNX: data_type $t->{data_type} no soportado\n";
    return unpack "$pk*", $t->{raw} // '';
}
sub tensor_to_pdl {                             # PDL float; dims de PDL = reverse(dims ONNX)
    my ($t) = @_;
    require PDL::Lite;
    my @d = reverse @{ $t->{dims} };
    @d = (1) unless @d;
    my $p = PDL->zeroes(@d)->float;
    if (defined $t->{raw} && $t->{data_type} == 1) {
        ${ $p->get_dataref } = $t->{raw};
        $p->upd_data;
    } else {
        my @v = tensor_values($t);
        $p .= PDL->pdl(\@v)->float->reshape(@d);
    }
    return $p;
}

# resumen: operaciones usadas, opset, entradas/salidas
sub summary {
    my ($m) = @_;
    my $g = $m->{graph};
    my %ops; $ops{ $_->{op} }++ for @{ $g->{nodes} };
    my $np = 0;
    for (values %{ $g->{initializers} }) { my $n = 1; $n *= $_ for @{ $_->{dims} }; $np += $n }
    return {
        producer => join(' ', grep { defined } @$m{qw(producer_name producer_version)}),
        ir_version => $m->{ir_version}, opset => $m->{opset},
        inputs  => [ map { "$_->{name} [" . join(',', @{ $_->{shape} }) . "]" } @{ $g->{data_inputs} } ],
        outputs => [ map { "$_->{name} [" . join(',', @{ $_->{shape} }) . "]" } @{ $g->{outputs} } ],
        nodes => scalar @{ $g->{nodes} }, params => $np, ops => \%ops,
    };
}

# ============================================================================
# Referencia en PDL puro (CPU): ejecuta el grafo ONNX tal cual, en NCHW.
# Sirve para validar la conversión a Telar sin otro framework.
# Los tensores se guardan con las dims de PDL = reverse(dims ONNX): NCHW -> (W, H, C, N).
# ============================================================================
sub _attr { my ($n, $k, $d) = @_; exists $n->{attrs}{$k} ? $n->{attrs}{$k} : $d }

sub _onnx_shape_reshape {                       # aplica la semántica de Reshape (0 = copia, -1 = infiere)
    my ($in_dims, $shape) = @_;                 # dims en orden ONNX
    my @s = @$shape; my $tot = 1; $tot *= $_ for @$in_dims;
    # modelos exportados con lote fijo 1 (p. ej. [1, 256]): se conserva el lote real
    if (@s && $s[0] == 1 && @$in_dims && $in_dims->[0] > 1) {
        my $k = 1; $k *= $_ for grep { $_ > 0 } @s;
        $s[0] = $in_dims->[0] if $k != $tot && !grep { $_ == -1 } @s;
    }
    for my $i (0 .. $#s) { $s[$i] = $in_dims->[$i] if $s[$i] == 0 }
    my ($neg) = grep { $s[$_] == -1 } 0 .. $#s;
    if (defined $neg) { my $k = 1; $k *= $_ for grep { $_ != -1 } @s; $s[$neg] = $tot / $k }
    return \@s;
}

# Resize / Upsample: escalas por eje (orden ONNX) desde scales o sizes. $cv->(nombre) da la constante (PDL) o undef.
sub _resize_scales {
    my ($n, $cv, $xdims) = @_;
    my $mode = _attr($n, 'mode', 'nearest');
    die "ONNX: $n->{op} '" . ($n->{name} // '') . "' con mode '$mode': solo 'nearest'\n" unless $mode eq 'nearest';
    my ($sc, $sz) = $n->{op} eq 'Upsample' ? ($n->{inputs}[1], undef) : (@{ $n->{inputs} }[2, 3]);
    my $S = defined $sc && length $sc ? $cv->($sc) : undef;
    return [ $S->list ] if defined $S && $S->nelem;
    my $Z = defined $sz && length $sz ? $cv->($sz) : undef;
    die "ONNX: $n->{op} sin scales ni sizes constantes\n" unless defined $Z && $Z->nelem;
    my @z = $Z->list;
    return [ map { $z[$_] / $xdims->[$_] } 0 .. $#z ];
}
# Pad (modo constante) y Slice como ventana por eje (orden ONNX): [inicio en la entrada, tamaño de salida], de modo que
# Y[i] = X[i + inicio] y 0 fuera de X (inicio < 0: relleno).
sub _pad_window {
    my ($n, $cv, $xdims) = @_;
    my $mode = _attr($n, 'mode', 'constant');
    die "ONNX: Pad con mode '$mode': solo 'constant'\n" unless $mode eq 'constant';
    my $P = $cv->($n->{inputs}[1]) // die "ONNX: Pad con pads no constantes\n";
    my @p = $P->list; my $nd = @$xdims;
    die "ONNX: Pad: se esperaban " . 2 * $nd . " pads y hay " . scalar(@p) . "\n" unless @p == 2 * $nd;
    my $v = defined $n->{inputs}[2] && length $n->{inputs}[2] ? ($cv->($n->{inputs}[2]) // die "ONNX: Pad con valor no constante\n")->sclr : 0;
    return ([ map { [ -$p[$_], $xdims->[$_] + $p[$_] + $p[$_ + $nd] ] } 0 .. $nd - 1 ], $v);
}
sub _slice_window {
    my ($n, $cv, $xdims) = @_;
    my $nd = @$xdims;
    my @c = map { my $k = $n->{inputs}[$_]; defined $k && length $k ? ($cv->($k) // die "ONNX: Slice con entradas no constantes\n") : undef } 1 .. 4;
    my @st = $c[0]->list; my @en = $c[1]->list;
    my @ax = defined $c[2] ? $c[2]->list : 0 .. $#st;
    my @sp = defined $c[3] ? $c[3]->list : (1) x @st;
    my @w = map { [ 0, $xdims->[$_] ] } 0 .. $nd - 1;
    for my $k (0 .. $#ax) {
        die "ONNX: Slice con step != 1 no soportado\n" unless $sp[$k] == 1;
        my $a = $ax[$k] < 0 ? $ax[$k] + $nd : $ax[$k];
        my $d = $xdims->[$a];
        my ($s, $e) = map { my $v = $_ < 0 ? $_ + $d : $_; $v < 0 ? 0 : $v > $d ? $d : $v } ($st[$k], $en[$k]);
        $w[$a] = [ $s, $e > $s ? $e - $s : 0 ];
    }
    return \@w;
}

sub _t2p {                                       # TensorProto -> PDL con dims ONNX invertidas (rango 0: escalar de PDL)
    my ($t) = @_;
    require PDL::Lite;
    my @d = reverse @{ $t->{dims} };
    return @d ? tensor_to_pdl($t) : PDL->pdl((tensor_values($t))[0]) if $t->{data_type} == 1;
    my @v = tensor_values($t);
    return PDL->pdl($v[0] // 0) unless @d;
    my $n = 1; $n *= $_ for @d;
    return PDL->zeroes(@d) unless $n;
    return PDL->pdl(\@v)->reshape(@d);
}
sub _bcast_dims {                               # dims de PDL de la difusión (como numpy, alineando el final de ONNX)
    my @p = @_;
    my $nd = 0; for (@p) { $nd = $_->ndims if $_->ndims > $nd }
    my @o = (1) x $nd;
    for my $q (@p) { my @d = $q->dims; for my $k (0 .. $#d) { $o[$k] = $d[$k] if $d[$k] != 1 } }
    return @o;
}

# Una operación ONNX en PDL (semántica de ONNX; dims de PDL = dims ONNX invertidas). Devuelve las salidas.
sub _ref_op {
    my ($n, $inr, $get) = @_;
    my @in = @$inr; my $op = $n->{op};
    my $odims = sub { [ reverse $_[0]->dims ] };   # dims en orden ONNX
    my ($y, @extra);
    if (($op eq 'Conv' || $op eq 'MaxPool' || $op eq 'AveragePool') && $in[0]->ndims == 3) {
        # 1D, (N, C, L): se resuelve como 2D con H = 1 (kernel [1, k], pads [0, l, 0, r]) y se quita el eje H
        my %a = %{ $n->{attrs} // {} };
        for my $k (qw(kernel_shape strides dilations)) { $a{$k} = [ 1, @{ $a{$k} } ] if $a{$k} }
        $a{pads} = [ 0, $a{pads}[0], 0, $a{pads}[1] ] if $a{pads};
        my @i2 = ($in[0]->dummy(1, 1), (defined $in[1] ? $in[1]->dummy(1, 1) : ()), @in[2 .. $#in]);
        my ($r) = _ref_op({ %$n, attrs => \%a }, \@i2, $get);
        return $r->slice(':,(0)');
    }
    if ($op eq 'Conv' && (my $g = _attr($n, 'group', 1)) != 1) {
        # convolución por grupos (depthwise: group = C): cada grupo de canales con sus filtros, y se concatenan
        my ($X, $W, $B) = @in;
        my ($ci, $co) = (($X->dims)[2] / $g, ($W->dims)[3] / $g);
        die "ONNX ref: Conv con group = $g y pesos de " . ($W->dims)[2] . " canales de entrada (se esperan $ci)\n" if ($W->dims)[2] != $ci;
        my %a = %{ $n->{attrs} }; delete $a{group};
        my $rg = sub { my ($k, $i) = @_; ($i * $k) . ':' . (($i + 1) * $k - 1) };
        my @y = map { (_ref_op({ %$n, attrs => \%a }, [ $X->slice(':,:,' . $rg->($ci, $_)), $W->slice(':,:,:,' . $rg->($co, $_)),
                                                       (defined $B ? $B->slice($rg->($co, $_)) : ()) ], $get))[0] } 0 .. $g - 1;
        return $y[0]->glue(2, @y[1 .. $#y]);
    }
        if ($op eq 'Conv') {
            my ($X, $W, $B) = @in;
            my ($KW, $KH, $I, $O) = $W->dims;
            my ($sh, $sw) = @{ _attr($n, 'strides', [1,1]) };
            my ($dh, $dw) = @{ _attr($n, 'dilations', [1,1]) };
            my ($Wd, $Hd) = $X->dims;
            my ($pt, $pl, $pb, $pr) = @{ _attr($n, 'pads', [0,0,0,0]) };
            my $ap = _attr($n, 'auto_pad', 'NOTSET');
            if ($ap =~ /^SAME/) {
                my ($oh, $ow) = (int(($Hd + $sh - 1) / $sh), int(($Wd + $sw - 1) / $sw));
                my $ph = ($oh - 1) * $sh + ($KH - 1) * $dh + 1 - $Hd; $ph = 0 if $ph < 0;
                my $pw = ($ow - 1) * $sw + ($KW - 1) * $dw + 1 - $Wd; $pw = 0 if $pw < 0;
                ($pt, $pb) = $ap eq 'SAME_UPPER' ? (int($ph/2), $ph - int($ph/2)) : ($ph - int($ph/2), int($ph/2));
                ($pl, $pr) = $ap eq 'SAME_UPPER' ? (int($pw/2), $pw - int($pw/2)) : ($pw - int($pw/2), int($pw/2));
            }
            my ($xw, $xh, $xc, $xn) = $X->dims;
            my $Xp = PDL->zeroes($xw + $pl + $pr, $xh + $pt + $pb, $xc, $xn)->float;
            $Xp->slice($pl . ':' . ($pl + $xw - 1) . ',' . $pt . ':' . ($pt + $xh - 1)) .= $X;
            my $OH = int(($xh + $pt + $pb - (($KH-1)*$dh + 1)) / $sh) + 1;
            my $OW = int(($xw + $pl + $pr - (($KW-1)*$dw + 1)) / $sw) + 1;
            $y = PDL->zeroes($OW * $OH, $O, $xn)->float;
            for my $kh (0 .. $KH-1) { for my $kw (0 .. $KW-1) {
                my ($h0, $w0) = ($kh * $dh, $kw * $dw);
                my $xs = $Xp->slice($w0 . ':' . ($w0 + ($OW-1)*$sw) . ":$sw," . $h0 . ':' . ($h0 + ($OH-1)*$sh) . ":$sh")
                            ->clump(0, 1)->xchg(0, 1);                                   # (C, P, N)
                my $wk = $W->slice("($kw),($kh),:,:")->xchg(0, 1);                       # (O, C)
                $y += ($xs x $wk)->xchg(0, 1);                                           # (P, O, N)
            } }
            $y = $y->reshape($OW, $OH, $O, $xn);
            $y += $B->dummy(0, 1)->dummy(0, 1) if defined $B;
        }
        elsif ($op eq 'ConvTranspose') {                                                 # y[i*s + k - pT] += x[i] * W[ci, co, k]
            die "ONNX ref: ConvTranspose con group != 1\n" if _attr($n, 'group', 1) != 1;
            die "ONNX ref: ConvTranspose con dilations != 1\n" if grep { $_ != 1 } @{ _attr($n, 'dilations', [1,1]) };
            die "ONNX ref: ConvTranspose con auto_pad u output_shape no soportado\n"
                if _attr($n, 'auto_pad', 'NOTSET') ne 'NOTSET' || exists $n->{attrs}{output_shape};
            my ($X, $W, $B) = @in;
            my ($KW, $KH, $O, $I) = $W->dims;                                            # ONNX [I, O, KH, KW]
            my ($sh, $sw) = @{ _attr($n, 'strides', [1,1]) };
            my ($pt, $pl, $pb, $pr) = @{ _attr($n, 'pads', [0,0,0,0]) };
            my ($oph, $opw) = @{ _attr($n, 'output_padding', [0,0]) };
            my ($xw, $xh, $xc, $xn) = $X->dims;
            die "ONNX ref: ConvTranspose: la entrada tiene $xc canales y los pesos esperan $I\n" unless $xc == $I;
            my ($FH, $FW) = (($xh - 1) * $sh + $KH + $oph, ($xw - 1) * $sw + $KW + $opw);   # salida sin recortar
            my $F = PDL->zeroes($FW, $FH, $O, $xn)->float;
            my $xs = $X->clump(0, 1)->xchg(0, 1);                                        # (C, P, N)
            for my $kh (0 .. $KH-1) { for my $kw (0 .. $KW-1) {
                my $wk = $W->slice("($kw),($kh),:,:");                                   # (O, C)
                my $c  = ($xs x $wk)->xchg(0, 1)->splitdim(0, $xw);                      # (xw, xh, O, N)
                my $sl = $F->slice($kw . ':' . ($kw + ($xw-1)*$sw) . ":$sw," . $kh . ':' . ($kh + ($xh-1)*$sh) . ":$sh");
                $sl .= $sl + $c;
            } }
            $y = $F->slice($pl . ':' . ($FW - $pr - 1) . ',' . $pt . ':' . ($FH - $pb - 1))->copy;
            $y += $B->dummy(0, 1)->dummy(0, 1) if defined $B;
        }
        elsif ($op eq 'BatchNormalization') {
            my ($X, $s, $b, $mu, $var) = @in;
            my $eps = _attr($n, 'epsilon', 1e-5);
            my $k = $s / sqrt($var + $eps);
            my $c = sub { $_[0]->dummy(0, 1)->dummy(0, 1) };                             # (C) -> (1,1,C)
            $y = ($X - $c->($mu)) * $c->($k) + $c->($b);
        }
        elsif ($op eq 'InstanceNormalization') {                                         # por (n, c) sobre H*W, varianza sesgada
            my ($X, $s, $b) = @in;
            my $eps = _attr($n, 'epsilon', 1e-5);
            my $f  = $X->clump(0, 1);                                                    # (P, C, N)
            my $mu = $f->average;                                                        # (C, N)
            my $var = (($f - $mu->dummy(0, 1)) ** 2)->average;
            my $c = sub { $_[0]->dummy(0, 1)->dummy(0, 1) };
            $y = ($X - $c->($mu)) / sqrt($c->($var) + $eps) * $c->($s) + $c->($b);
        }
        elsif ($op eq 'ReduceSumSquare') {                                               # opset 13: ejes como atributo
            my $nd = $in[0]->ndims;
            my @ax = map { $_ < 0 ? $_ + $nd : $_ } @{ _attr($n, 'axes', [ 0 .. $nd - 1 ]) };
            my $keep = _attr($n, 'keepdims', 1);
            $y = $in[0] ** 2;
            for my $d (sort { $b <=> $a } map { $nd - 1 - $_ } @ax) {                    # ejes de PDL, de mayor a menor
                $y = $y->mv($d, 0)->sumover;
                $y = $y->dummy(0, 1)->mv(0, $d) if $keep;
            }
        }
        elsif ($op eq 'Sqrt') { $y = sqrt($in[0]) }
        elsif ($op eq 'Div')  { $y = $in[0] / $in[1] }
        elsif ($op eq 'Relu') { $y = $in[0] * ($in[0] > 0) }
        elsif ($op eq 'Clip') {                                                          # min / max: entradas (opset 11+) o atributos
            my ($lo, $hi) = (defined $in[1] ? $in[1]->sclr : _attr($n, 'min', undef), defined $in[2] ? $in[2]->sclr : _attr($n, 'max', undef));
            $y = $in[0]->copy; $y = $y * ($y >= $lo) + $lo * ($y < $lo) if defined $lo; $y = $y * ($y <= $hi) + $hi * ($y > $hi) if defined $hi;
        }
        elsif ($op eq 'Add' || $op eq 'Sum') { $y = $in[0] + $in[1] }
        elsif ($op eq 'Mul') { $y = $in[0] * $in[1] }
        elsif ($op eq 'MaxPool' || $op eq 'AveragePool') {
            my ($kh, $kw) = @{ _attr($n, 'kernel_shape') };
            my ($sh, $sw) = @{ _attr($n, 'strides', [1,1]) };
            my ($pt, $pl, $pb, $pr) = @{ _attr($n, 'pads', [0,0,0,0]) };
            die "ONNX ref: $op con ceil_mode no soportado\n" if _attr($n, 'ceil_mode', 0);
            die "ONNX ref: $op con auto_pad no soportado\n" if _attr($n, 'auto_pad', 'NOTSET') !~ /^(NOTSET|VALID)$/;
            my ($xw, $xh, $xc, $xn) = $in[0]->dims;
            my $max = $op eq 'MaxPool';
            my $Xp = PDL->zeroes($xw + $pl + $pr, $xh + $pt + $pb, $xc, $xn)->float + ($max ? -3.0e38 : 0);
            $Xp->slice($pl . ':' . ($pl + $xw - 1) . ',' . $pt . ':' . ($pt + $xh - 1)) .= $in[0];
            my $Mk = PDL->zeroes($xw + $pl + $pr, $xh + $pt + $pb)->float;       # celdas válidas (para avg)
            $Mk->slice($pl . ':' . ($pl + $xw - 1) . ',' . $pt . ':' . ($pt + $xh - 1)) .= 1;
            my $OH = int(($xh + $pt + $pb - $kh) / $sh) + 1;
            my $OW = int(($xw + $pl + $pr - $kw) / $sw) + 1;
            my ($acc, $cnt);
            for my $i (0 .. $kh-1) { for my $j (0 .. $kw-1) {
                my $sl = $j . ':' . ($j + ($OW-1)*$sw) . ":$sw," . $i . ':' . ($i + ($OH-1)*$sh) . ":$sh";
                my $xs = $Xp->slice($sl);
                if ($max) { $acc = defined $acc ? ($acc * ($acc >= $xs) + $xs * ($xs > $acc)) : $xs->copy }
                else      { $acc = defined $acc ? $acc + $xs : $xs->copy; my $c = $Mk->slice($sl); $cnt = defined $cnt ? $cnt + $c : $c->copy }
            } }
            $y = $max ? $acc : $acc / (_attr($n, 'count_include_pad', 0) ? $kh * $kw : $cnt->dummy(2, 1)->dummy(3, 1));
        }
        elsif ($op eq 'GlobalAveragePool') { $y = $in[0]->clump(0, 1)->average->dummy(0, 1)->dummy(0, 1) }
        elsif ($op eq 'GlobalMaxPool')     { $y = $in[0]->clump(0, 1)->maximum->dummy(0, 1)->dummy(0, 1) }
        elsif ($op eq 'Flatten') {
            my $ax = _attr($n, 'axis', 1); my @d = @{ $odims->($in[0]) };
            my ($a, $b) = (1, 1); $a *= $_ for @d[0 .. $ax-1]; $b *= $_ for @d[$ax .. $#d];
            $y = $in[0]->copy->reshape($b, $a);
        }
        elsif ($op eq 'Reshape') {
            my @sh = $in[1]->list;
            my $s = _onnx_shape_reshape($odims->($in[0]), \@sh);
            $y = $in[0]->copy->reshape(reverse @$s);
        }
        elsif ($op eq 'Gemm') {
            my ($A, $B, $C) = @in;
            $A = $A->xchg(0, 1) if _attr($n, 'transA', 0);
            $B = _attr($n, 'transB', 0) ? $B->xchg(0, 1) : $B;                           # -> (O, I)
            $y = ($A x $B) * _attr($n, 'alpha', 1.0);
            $y += $C * _attr($n, 'beta', 1.0) if defined $C;
        }
        elsif ($op eq 'MatMul') { $y = $in[0] x $in[1] }
        elsif ($op eq 'Softmax') {                                                       # opset >= 13: un eje (por omisión, el último)
            my $nd = $in[0]->ndims; my $ax = _attr($n, 'axis', -1); $ax += $nd if $ax < 0;
            my $d = $nd - 1 - $ax;                                                       # eje de PDL
            my $x = $in[0]->mv($d, 0);
            my $e = exp($x - $x->maximum->dummy(0, 1)); $y = ($e / $e->sumover->dummy(0, 1))->mv(0, $d);
        }
        elsif ($op eq 'Sigmoid') { $y = 1 / (1 + exp(-$in[0])) }
        elsif ($op eq 'Tanh')    { my $e = exp($in[0]->clip(-20, 20) * 2); $y = ($e - 1) / ($e + 1) }   # sin PDL::Math
        elsif ($op eq 'Concat') {
            my $nd = $in[0]->ndims; my $ax = _attr($n, 'axis'); $ax += $nd if $ax < 0;
            my $d = $nd - 1 - $ax;
            $y = $in[0]->glue($d, @in[1 .. $#in]);
        }
        elsif ($op eq 'Transpose') {                                                     # Y.shape[k] = X.shape[perm[k]]
            my $nd = $in[0]->ndims; my @p = @{ _attr($n, 'perm', [ reverse 0 .. $nd - 1 ]) };
            $y = $in[0]->reorder(map { $nd - 1 - $p[$nd - 1 - $_] } 0 .. $nd - 1);
        }
        elsif ($op eq 'Resize' || $op eq 'Upsample') {                                   # nearest con factores enteros
            my $sc = _resize_scales($n, sub { $get->($_[0]) }, $odims->($in[0]));
            $y = $in[0];
            for my $ax (0 .. $#$sc) {
                my $f = $sc->[$ax];
                next if $f == 1;
                die "ONNX ref: $op con escala $f: solo factores enteros\n" unless $f == int $f && $f > 1;
                my $d = $#$sc - $ax;                                                     # eje de PDL
                $y = $y->dummy($d, $f)->clump($d, $d + 1);                               # cada elemento f veces seguidas
            }
        }
        elsif ($op eq 'Pad' || $op eq 'Slice') {
            my $xd = $odims->($in[0]);
            my ($w, $v) = $op eq 'Pad' ? _pad_window($n, sub { $get->($_[0]) }, $xd) : (_slice_window($n, sub { $get->($_[0]) }, $xd), 0);
            $y = PDL->zeroes(map { $_->[1] } reverse @$w)->float + $v;
            my (@src, @dst, $empty);
            for my $ax (reverse 0 .. $#$w) {                                             # orden de PDL
                my ($o, $len) = @{ $w->[$ax] };
                my $s0 = $o < 0 ? 0 : $o;                                                # primera posición de X que entra
                my $d0 = $s0 - $o;                                                       # su posición en Y
                my $m  = $xd->[$ax] - $s0; $m = $len - $d0 if $len - $d0 < $m;
                $empty = 1 if $m <= 0;
                push @src, $s0 . ':' . ($s0 + $m - 1); push @dst, $d0 . ':' . ($d0 + $m - 1);
            }
            $y->slice(join ',', @dst) .= $in[0]->slice(join ',', @src) unless $empty;
        }
        elsif ($op eq 'Constant') {
            my $a = $n->{attrs};
            $y = exists $a->{value}       ? _t2p($a->{value})
               : exists $a->{value_float} ? PDL->pdl($a->{value_float})
               : exists $a->{value_int}   ? PDL->pdl($a->{value_int})
               : exists $a->{value_ints}  ? PDL->pdl($a->{value_ints})
               : exists $a->{value_floats}? PDL->pdl($a->{value_floats})
               : die "ONNX ref: Constant sin valor soportado\n";
        }
        elsif ($op eq 'Shape') { $y = PDL->pdl([ reverse $in[0]->dims ]) }               # 1D; vacío si es un escalar
        elsif ($op eq 'Unsqueeze' || $op eq 'Squeeze') {                                 # opset >= 13: ejes como entrada
            my @d = reverse $in[0]->dims;
            my @ax = defined $in[1] ? $in[1]->list : @{ _attr($n, 'axes', []) };
            if ($op eq 'Unsqueeze') {
                my $r = @d + @ax; my %u = map { ($_ < 0 ? $_ + $r : $_) => 1 } @ax;
                my @o; for my $k (0 .. $r - 1) { push @o, $u{$k} ? 1 : shift @d }
                @d = @o;
            } else {
                my %u = map { ($_ < 0 ? $_ + @d : $_) => 1 } @ax;
                @d = @ax ? map({ $u{$_} ? () : $d[$_] } 0 .. $#d) : grep { $_ != 1 } @d;
            }
            $y = @d ? $in[0]->copy->reshape(reverse @d) : PDL->pdl($in[0]->sclr);
        }
        elsif ($op eq 'Cast') {
            my $to = _attr($n, 'to', 1);
            $y = $to == 9 ? ($in[0] != 0) : $to =~ /^(2|3|4|5|6|7|12|13)$/ ? $in[0]->long : $in[0];   # bool, enteros, flotantes
        }
        elsif ($op eq 'Equal')   { $y = $in[0] == $in[1] }
        elsif ($op eq 'Greater') { $y = $in[0] > $in[1] }
        elsif ($op eq 'Less')    { $y = $in[0] < $in[1] }
        elsif ($op eq 'Not')     { $y = !$in[0] }
        elsif ($op eq 'Neg')     { $y = -$in[0] }
        elsif ($op eq 'Where') {                                                         # sin multiplicar por la máscara
            my @bd = _bcast_dims(@in);                                                   # (-inf · 0 daría NaN)
            my $c = ($in[0] + PDL->zeroes(@bd)) != 0;
            $y = $in[2] + PDL->zeroes(@bd);
            my $A = $in[1] + PDL->zeroes(@bd);
            $y->where($c) .= $A->where($c) if $c->sum > 0;
        }
        elsif ($op eq 'Expand') { $y = $in[0] + PDL->zeroes(_bcast_dims($in[0], PDL->zeroes(reverse $in[1]->list))) }
        elsif ($op eq 'ConstantOfShape') {
            my $v = exists $n->{attrs}{value} ? (tensor_values($n->{attrs}{value}))[0] : 0;
            my @d = reverse $in[0]->list;
            $y = @d ? PDL->zeroes(@d) + $v : PDL->pdl($v);
        }
        elsif ($op eq 'AttentionMask') {                                                 # de fuse_attention_mask (no es de ONNX)
            my ($S, $M) = @in;                                                           # S (Lk,Lq,h,N); M (Lk,N) de la entrada [N, Lk]
            $y = $S + ((1 - $M) * _attr($n, 'value', -1e9))->dummy(1, 1)->dummy(2, 1);
        }
        elsif ($op eq 'Erf') { require PDL::Math; $y = PDL::Math::erf($in[0]) }
        elsif ($op eq 'Gelu') {                                                          # opset 20; exacta salvo approximate=tanh
            require PDL::Math; my $x = $in[0];
            $y = _attr($n, 'approximate', 'none') eq 'tanh'
               ? do { my $u = (0.7978845608 * ($x + 0.044715 * $x ** 3))->clip(-20, 20); my $e = exp(2 * $u); 0.5 * $x * (1 + ($e - 1) / ($e + 1)) }
               : 0.5 * $x * (1 + PDL::Math::erf($x * 0.7071067811865476));
        }
        elsif ($op eq 'Range') { my ($s0, $l, $d) = map { $_->sclr } @in; my @r; for (my $v = $s0; $d > 0 ? $v < $l : $v > $l; $v += $d) { push @r, $v } $y = PDL->pdl(\@r) }
        elsif ($op eq 'Dropout' || $op eq 'Identity') { $y = $in[0] }
        elsif ($op eq 'Sub') { $y = $in[0] - $in[1] }
        elsif ($op eq 'Pow') { $y = $in[0] ** $in[1] }
        elsif ($op eq 'Gather') {                                                        # cualquier eje; índices de cualquier rango
            my ($T, $I) = @in;
            my $r = $T->ndims; my $a = _attr($n, 'axis', 0); $a += $r if $a < 0;
            my $d = $r - 1 - $a;                                                         # eje de PDL
            my @td = $T->dims; my $sz = $td[$d];
            my $id = $I->long->copy; $id->where($id < 0) += $sz if ($id < 0)->sum;
            my $g = $T->dice_axis($d, $id->flat);
            my @od = (@td[0 .. $d - 1], $I->dims, @td[$d + 1 .. $#td]);
            $y = @od ? $g->reshape(@od) : PDL->pdl($g->sclr);
        }
        elsif ($op eq 'LayerNormalization') {                                            # sobre los últimos ejes desde axis
            my $nd = $in[0]->ndims; my $ax = _attr($n, 'axis', -1); $ax += $nd if $ax < 0;
            my $k = $nd - $ax;                                                           # ejes de PDL 0..k-1
            my $x = $k > 1 ? $in[0]->clump(0 .. $k - 1) : $in[0];
            my $mu = $x->average->dummy(0, 1); my $xc = $x - $mu;
            my $va = ($xc * $xc)->average->dummy(0, 1);
            $y = ($xc / sqrt($va + _attr($n, 'epsilon', 1e-5)))->reshape($in[0]->dims) * $in[1];
            $y += $in[2] if defined $in[2];
        }
        elsif ($op eq 'ReduceMean' || $op eq 'ReduceMax') {                               # opset < 18: ejes como atributo
            my $nd = $in[0]->ndims; my $kd = _attr($n, 'keepdims', 1);
            my @ax = map { $_ < 0 ? $_ + $nd : $_ } @{ _attr($n, 'axes', [ 0 .. $nd - 1 ]) };
            $y = $in[0];
            for my $a (sort { $b <=> $a } @ax) {                                         # de atrás hacia adelante (ONNX)
                my $d = $nd - 1 - $a;
                my $r = $y->mv($d, 0); $r = $op eq 'ReduceMean' ? $r->average : $r->maximum;
                $y = $kd ? $r->dummy(0, 1)->mv(0, $d) : $r;
                $nd-- unless $kd;
            }
        }
        elsif ($op eq 'LSTM' || $op eq 'GRU') {
            # X [L,N,C] (PDL (C,N,L)), W [dir,G·H,C], R [dir,G·H,H], B [dir,2·G·H]; compuertas ONNX: LSTM i,o,f,c; GRU z,r,h
            my ($X, $W, $R, $B) = @in;
            my $H = _attr($n, 'hidden_size'); my $dir = _attr($n, 'direction', 'forward');
            my $lstm = $op eq 'LSTM'; my $G = $lstm ? 4 : 3; my $GH = $G * $H;
            my $lbr = _attr($n, 'linear_before_reset', 0);
            die "ONNX ref: GRU con linear_before_reset 0 no soportado\n" if !$lstm && !$lbr;
            my (undef, $N, $L) = $X->dims;
            my $nd = $dir eq 'bidirectional' ? 2 : 1;
            my $Y  = PDL->zeroes(PDL::float(), $H, $N, $nd, $L);
            my $Yh = PDL->zeroes(PDL::float(), $H, $N, $nd);
            my $sig = sub { 1 / (1 + exp(-$_[0])) };
            my $th  = sub { my $e = exp($_[0]->clip(-20, 20) * 2); ($e - 1) / ($e + 1) };
            for my $d (0 .. $nd - 1) {
                my $rev = $dir eq 'reverse' || $d == 1;
                my ($Wt, $Rt) = ($W->slice(":,:,($d)")->xchg(0, 1), $R->slice(":,:,($d)")->xchg(0, 1));   # (G·H, C), (G·H, H)
                my $Bd = defined $B ? $B->slice(":,($d)") : PDL->zeroes(PDL::float(), 2 * $GH);
                my ($Wb, $Rb) = ($Bd->slice('0:' . ($GH - 1)), $Bd->slice("$GH:" . (2 * $GH - 1)));
                my $h = PDL->zeroes(PDL::float(), $H, $N); my $c = $h->copy;
                my $blk = sub { $_[0]->slice(($_[1] * $H) . ':' . (($_[1] + 1) * $H - 1)) };
                for my $t ($rev ? reverse(0 .. $L - 1) : (0 .. $L - 1)) {
                    my $xw = ($X->slice(":,:,($t)") x $Wt) + $Wb;                        # (G·H, N)
                    my $hr = ($h x $Rt) + $Rb;
                    if ($lstm) {
                        my ($i, $o, $f) = map { $sig->($blk->($xw, $_) + $blk->($hr, $_)) } 0, 1, 2;
                        my $gg = $th->($blk->($xw, 3) + $blk->($hr, 3));
                        $c = $f * $c + $i * $gg; $h = $o * $th->($c);
                    } else {
                        my ($z, $r) = map { $sig->($blk->($xw, $_) + $blk->($hr, $_)) } 0, 1;
                        my $hh = $th->($blk->($xw, 2) + $r * $blk->($hr, 2));
                        $h = (1 - $z) * $hh + $z * $h;
                    }
                    $Y->slice(":,:,($d),($t)") .= $h;
                }
                $Yh->slice(":,:,($d)") .= $h;
            }
            @extra = ($Yh);
            $y = $Y;
        }
        else { die "ONNX ref: operación '$op' no soportada\n" }
    return ($y, @extra);
}

# run_reference($m, $x) o run_reference($m, { nombre => $x, ... }): ejecuta el grafo completo en PDL puro. Cada $x va
# en el orden de ONNX ((N,C,H,W), (N,L,C), (N,L)...). Devuelve la primera salida (dims ONNX invertidas); con
# all => 1, el hash de todos los tensores calculados.
sub run_reference {
    my ($m, $x, %o) = @_;
    require PDL::Lite;
    my $g = $m->{graph};
    my %v;                                      # nombre -> PDL (dims ONNX invertidas)
    my %feed = ref $x eq 'HASH' ? %$x : ($g->{data_inputs}[0]{name} => $x);
    for my $k (keys %feed) { my $p = $feed{$k}; $v{$k} = $p->reorder(reverse 0 .. $p->ndims - 1)->float->sever }
    my $get = sub { my ($k) = @_;
        return $v{$k} if exists $v{$k};
        my $t = $g->{initializers}{$k} or die "ONNX ref: tensor '$k' no encontrado\n";
        return $v{$k} = _t2p($t);
    };
    for my $n (@{ $g->{nodes} }) {
        my @in = map { length($_) ? $get->($_) : undef } @{ $n->{inputs} };
        my @out = _ref_op($n, \@in, $get);
        for my $k (0 .. $#out) {
            my $name = $n->{outputs}[$k];
            $v{$name} = $out[$k]->float->sever if defined $name && length $name && defined $out[$k];
        }
    }
    return \%v if $o{all};
    return $v{ $g->{outputs}[0]{name} };       # dims ONNX invertidas, p. ej. (1000, N)
}

# simplify($m, shapes => { entrada => [dims ONNX] }, values => { entrada => valor }): plegado de constantes con formas
# fijas (2026-12-08). Ejecuta el grafo una vez en PDL con entradas de esas formas y reemplaza por inicializadores todo
# lo que no depende de los datos: nodos Constant, cada Shape (la forma ya se conoce), los subgrafos que calculan
# formas (Gather, Unsqueeze, Concat, ...) y lo que solo depende de las entradas fijadas con values (p. ej.
# attention_mask => 1, token_type_ids => 0, que dejan de ser entradas). Devuelve un modelo nuevo con el grafo reducido.
sub simplify {
    my ($m, %o) = @_;
    require PDL::Lite;
    my $g = $m->{graph};
    my %shp = %{ $o{shapes} // {} }; my %val = %{ $o{values} // {} };
    my (%feed, %dims, %symd);
    for my $in (@{ $g->{data_inputs} }) {                                              # dims simbólicas ya fijadas
        my $s = $shp{ $in->{name} } or next;                                           # (batch_size, sequence_length...)
        for my $i (0 .. $#{ $in->{shape} }) { my $d = $in->{shape}[$i]; $symd{$d} = $s->[$i] if $d !~ /^\d+$/ }
    }
    for my $in (@{ $g->{data_inputs} }) {
        my $k = $in->{name};
        my @d = @{ $shp{$k} // [ map { /^\d+$/ ? $_ : $symd{$_} // $_ } @{ $in->{shape} } ] };
        die "simplify: forma de '$k' no definida ([@d]); pasa shapes => { $k => [...] }\n" if grep { !/^\d+$/ } @d;
        $feed{$k} = PDL->zeroes(@d) + ($val{$k} // 0);                                  # dims en orden ONNX
        $dims{$k} = \@d;
    }
    my $v = run_reference($m, \%feed, all => 1);
    my %const = map { $_ => 1 } keys %{ $g->{initializers} };
    $const{$_} = 1 for grep { exists $val{$_} } keys %feed;
    my @keep;
    for my $n (@{ $g->{nodes} }) {
        my @ins = grep { length } @{ $n->{inputs} };
        if ($n->{op} eq 'Shape' || !grep { !$const{$_} } @ins) { $const{$_} = 1 for grep { length } @{ $n->{outputs} }; next }
        push @keep, $n;
    }
    my %init = %{ $g->{initializers} };
    for my $n (@keep) {
        for my $k (grep { length && $const{$_} && !exists $init{$_} } @{ $n->{inputs} }) {
            my $p = $v->{$k} // die "simplify: falta el valor de '$k'\n";
            my $f = $p->float->sever;
            $init{$k} = { name => $k, dims => [ reverse $f->dims ], data_type => 1, raw => ${ $f->get_dataref } };
        }
    }
    for my $out (@{ $g->{outputs} }) { die "simplify: la salida '$out->{name}' quedó constante\n" if $const{ $out->{name} } }
    my @din = map { +{ %$_, shape => $dims{ $_->{name} } } } grep { !exists $val{ $_->{name} } } @{ $g->{data_inputs} };
    my %ng = (%$g, nodes => \@keep, initializers => \%init, init_order => [ sort keys %init ],
              inputs => [ @din ], data_inputs => [ @din ]);
    return { %$m, graph => \%ng, simplified_from => scalar @{ $g->{nodes} } };
}

# fuse_patterns($m): reconoce dos patrones de los exportadores (PyTorch, opset < 17) y los cambia por una operación:
#   LayerNorm:  m = ReduceMean(x, -1); d = x - m; v = ReduceMean(d^2, -1); y = d / Sqrt(v + eps) * gamma + beta
#               -> LayerNormalization(x, gamma, beta, axis = -1, epsilon = eps)
#   GELU (erf): y = x · ½ (1 + Erf(x / √2))   (Div por √2 o Mul por 1/√2; los Mul en cualquier orden) -> Gelu(x)
# Las constantes deben ser inicializadores (después de simplify). Devuelve un modelo nuevo y cuántos de cada uno.
sub fuse_patterns {
    my ($m) = @_;
    require PDL::Lite;
    my $g = $m->{graph};
    my %init = %{ $g->{initializers} };
    my @nodes = @{ $g->{nodes} };
    my %prod; my %cons;
    for my $i (0 .. $#nodes) {
        $prod{$_} = $i for grep { length } @{ $nodes[$i]{outputs} };
        push @{ $cons{$_} }, $i for grep { length } @{ $nodes[$i]{inputs} };
    }
    my %outs = map { $_->{name} => 1 } @{ $g->{outputs} };
    my $cval = sub { my $t = $init{ $_[0] } or return undef; my $p = _t2p($t); $p->nelem == 1 ? $p->sclr : undef };
    my $only = sub { my ($t) = @_; my $c = $cons{$t} // []; @$c == 1 && !$outs{$t} ? $nodes[ $c->[0] ] : undef };
    my $other = sub { my ($n, $t) = @_; my @i = @{ $n->{inputs} }; $i[0] eq $t ? $i[1] : $i[1] eq $t ? $i[0] : undef };
    my $axes_last = sub { my ($n) = @_; my @a = @{ _attr($n, 'axes', []) }; @a == 1 && $a[0] == -1 && _attr($n, 'keepdims', 1) };
    my (%drop, %repl, %cnt);
    for my $i (0 .. $#nodes) {
        my $n = $nodes[$i];
        next if $drop{$i};
        if ($n->{op} eq 'ReduceMean' && $axes_last->($n)) {                              # ---- LayerNorm ----
            my $x = $n->{inputs}[0]; my $mu = $n->{outputs}[0];
            my $sub = $only->($mu) or next;
            next unless $sub->{op} eq 'Sub' && $sub->{inputs}[0] eq $x && $sub->{inputs}[1] eq $mu;
            my $dd = $sub->{outputs}[0];
            my @c = map { $nodes[$_] } @{ $cons{$dd} // [] };
            next unless @c == 2;
            my ($pw) = grep { $_->{op} eq 'Pow' } @c; my ($dv) = grep { $_->{op} eq 'Div' } @c;
            next unless $pw && $dv && ($cval->($pw->{inputs}[1]) // 0) == 2 && $dv->{inputs}[0] eq $dd;
            my $rm = $only->($pw->{outputs}[0]) or next;
            next unless $rm->{op} eq 'ReduceMean' && $axes_last->($rm);
            my $ad = $only->($rm->{outputs}[0]) or next;
            next unless $ad->{op} eq 'Add';
            my $eps = $cval->($other->($ad, $rm->{outputs}[0])); next unless defined $eps;
            my $sq = $only->($ad->{outputs}[0]) or next;
            next unless $sq->{op} eq 'Sqrt' && $dv->{inputs}[1] eq $sq->{outputs}[0];
            my $mu2 = $only->($dv->{outputs}[0]) or next;
            next unless $mu2->{op} eq 'Mul';
            my $gm = $other->($mu2, $dv->{outputs}[0]); next unless defined $gm && $init{$gm};
            my $bb = $only->($mu2->{outputs}[0]);
            my ($bt, $yo) = $bb && $bb->{op} eq 'Add' && defined($other->($bb, $mu2->{outputs}[0])) && $init{ $other->($bb, $mu2->{outputs}[0]) }
                          ? ($other->($bb, $mu2->{outputs}[0]), $bb->{outputs}[0]) : ('', $mu2->{outputs}[0]);
            $drop{ $prod{$_} } = 1 for grep { defined $prod{$_} } map { @{ $_->{outputs} } } $sub, $pw, $rm, $ad, $sq, $dv, $mu2, ($bt ne '' ? $bb : ());
            $repl{$i} = { op => 'LayerNormalization', name => ($n->{name} // 'ln') . '_fused', inputs => [ $x, $gm, (length $bt ? $bt : ()) ],
                          outputs => [ $yo ], attrs => { axis => -1, epsilon => $eps } };
            $cnt{LayerNormalization}++;
        }
        elsif ($n->{op} eq 'Erf') {                                                     # ---- GELU ----
            my $pre = defined $prod{ $n->{inputs}[0] } ? $nodes[ $prod{ $n->{inputs}[0] } ] : undef;
            next unless $pre && ($cons{ $n->{inputs}[0] } // [])->@* == 1;
            my ($x, $k);
            if ($pre->{op} eq 'Div') { ($x, $k) = ($pre->{inputs}[0], $cval->($pre->{inputs}[1])); $k = 1 / $k if $k }
            elsif ($pre->{op} eq 'Mul') { $x = $pre->{inputs}[0]; $k = $cval->($pre->{inputs}[1]);
                                          ($x, $k) = ($pre->{inputs}[1], $cval->($pre->{inputs}[0])) unless defined $k }
            next unless defined $k && abs($k - 0.7071067811865476) < 1e-5;
            my $a1 = $only->($n->{outputs}[0]) or next;
            next unless $a1->{op} eq 'Add' && abs(($cval->($other->($a1, $n->{outputs}[0])) // 0) - 1) < 1e-7;
            my $m1 = $only->($a1->{outputs}[0]) or next;
            next unless $m1->{op} eq 'Mul';
            my $o1 = $other->($m1, $a1->{outputs}[0]);
            my ($last, @chain);
            if ($o1 eq $x) {                                                             # (x · (1 + erf)) · ½
                my $m2 = $only->($m1->{outputs}[0]) or next;
                next unless $m2->{op} eq 'Mul' && abs(($cval->($other->($m2, $m1->{outputs}[0])) // 0) - 0.5) < 1e-7;
                ($last, @chain) = ($m2, $m1, $m2);
            } else {                                                                     # (x · ½) · (1 + erf)
                my $h = defined $prod{$o1} ? $nodes[ $prod{$o1} ] : undef;
                next unless $h && $h->{op} eq 'Mul' && ($cons{$o1} // [])->@* == 1 && defined($other->($h, $x))
                         && abs(($cval->($other->($h, $x)) // 0) - 0.5) < 1e-7;
                ($last, @chain) = ($m1, $h, $m1);
            }
            $drop{ $prod{$_} } = 1 for map { @{ $_->{outputs} } } $pre, $a1, @chain;
            $repl{$i} = { op => 'Gelu', name => ($n->{name} // 'gelu') . '_fused', inputs => [ $x ], outputs => [ $last->{outputs}[0] ], attrs => {} };
            $cnt{Gelu}++;
        }
    }
    my @new = map { $repl{$_} // ($drop{$_} ? () : $nodes[$_]) } 0 .. $#nodes;
    # orden topológico: un nodo nuevo va donde estaba su primer nodo, pero su salida es la del último del patrón
    my %have = map { $_ => 1 } (keys %init, map { $_->{name} } @{ $g->{data_inputs} });
    my (@ord, @pend) = ();
    my @queue = @new;
    while (@queue) {
        my $progress = 0; my @rest;
        for my $n (@queue) {
            if (grep { length && !$have{$_} } @{ $n->{inputs} }) { push @rest, $n } else { push @ord, $n; $have{$_} = 1 for @{ $n->{outputs} }; $progress = 1 }
        }
        die "fuse_patterns: el grafo quedó con dependencias sin resolver\n" unless $progress || !@rest;
        @queue = @rest;
    }
    return ({ %$m, graph => { %$g, nodes => \@ord } }, \%cnt);
}

# fuse_attention_mask($m, 'attention_mask', value => -1e9): reemplaza el subgrafo que convierte la máscara de entrada
# [N, L] (1 = token, 0 = relleno) en el término que se suma a los puntajes de la atención por una operación
# AttentionMask(puntajes, máscara). Antes comprueba con una máscara de prueba que ese término sea (1 - m)·c en
# [N, 1, 1, L] (c muy negativo, p. ej. el mínimo de float32); si no, muere. value reemplaza a c (mismo softmax).
sub fuse_attention_mask {
    my ($m, $mname, %o) = @_;
    require PDL::Lite;
    $mname //= 'attention_mask';
    my $g = $m->{graph};
    my ($min) = grep { $_->{name} eq $mname } @{ $g->{data_inputs} } or die "fuse_attention_mask: no hay una entrada '$mname'\n";
    my %init = %{ $g->{initializers} };
    my %der = ($mname => 1);                        # tensores que dependen solo de la máscara (y constantes)
    my @nodes = @{ $g->{nodes} };
    for my $n (@nodes) {
        my @nc = grep { length && !exists $init{$_} } @{ $n->{inputs} };
        $der{$_} = 1 for grep { @nc && !grep({ !$der{$_} } @nc) } @{ $n->{outputs} };
    }
    my @adds = grep { $_->{op} eq 'Add' && (grep { $der{$_} } @{ $_->{inputs} }) == 1 && !(grep { $der{$_} } @{ $_->{outputs} }) } @nodes;
    die "fuse_attention_mask: la máscara '$mname' no llega a ningún Add de los puntajes\n" unless @adds;
    my %term = map { (grep { $der{$_} } @{ $_->{inputs} })[0] => 1 } @adds;
    # comprobar: máscara de prueba con 1 y 0 alternados (el primero 1), el resto de las entradas en 0
    my %feed;
    for my $in (@{ $g->{data_inputs} }) {
        my @d = @{ $in->{shape} };
        die "fuse_attention_mask: forma de '$in->{name}' no fija ([@d]); llama antes a simplify\n" if grep { !/^\d+$/ } @d;
        $feed{ $in->{name} } = PDL->zeroes(@d);
    }
    my ($N, $L) = @{ $min->{shape} };
    my $mk = PDL->zeroes($N, $L); $mk->slice(':,0:-1:2') .= 1;
    $feed{$mname} = $mk;
    my $v = run_reference($m, \%feed, all => 1);
    my $c;
    for my $t (keys %term) {
        my $T = $v->{$t};
        my @td = reverse $T->dims;
        # [N, 1, 1, L] o, ya expandido a las filas de query (como en Hugging Face), [N, 1, L, L]: cada fila igual
        die "fuse_attention_mask: el término '$t' tiene forma [@td], se esperaba [$N, 1, 1, $L] o [$N, 1, $L, $L]\n"
            unless @td == 4 && $td[0] == $N && $td[1] == 1 && ($td[2] == 1 || $td[2] == $L) && $td[3] == $L;
        my $Q = $td[2];
        my $Tm = $T->reshape($L, $Q, $N);                                  # (L, Q, N)
        my $mp = $mk->xchg(0, 1)->dummy(1, $Q);                            # (L, Q, N): la misma máscara en cada fila
        my $on = $Tm->where($mp == 1); my $off = $Tm->where($mp == 0);
        die "fuse_attention_mask: el término '$t' no es 0 donde la máscara es 1\n" if $on->abs->max != 0;
        my ($lo, $hi) = ($off->min, $off->max);
        die "fuse_attention_mask: el término '$t' no es una constante muy negativa donde la máscara es 0\n" unless $hi < -1e4 && $lo == $hi;
        $c //= $hi;
    }
    my %repl;
    for my $a (@adds) {
        my ($s) = grep { !$der{$_} } @{ $a->{inputs} };
        $repl{$a} = { op => 'AttentionMask', name => ($a->{name} // 'mask') . '_attn_mask', inputs => [ $s, $mname ],
                      outputs => [ @{ $a->{outputs} } ], attrs => { value => $o{value} // -1e9, onnx_value => $c } };
    }
    my @new = map { $repl{$_} // ((grep { $der{$_} } @{ $_->{outputs} }) ? () : $_) } @nodes;
    return { %$m, graph => { %$g, nodes => \@new } };
}

# ============================================================================
# Conversión a un AI::Telar::Module (NHWC, pesos HWIO)
#   my $net = AI::Telar::Import::ONNX::load_model('resnet18-v1-7.onnx', batch_size => 8);
#   my $y   = $net->predict($x);        # $x PDL (N, C, H, W); $y PDL (N, D) o (N, C, H, W)
# BatchNormalization después de Conv y Add de constantes (sesgos) se pliegan en la convolución o la capa densa.
# ============================================================================
sub _ident { my $s = $_[0] // ''; $s =~ s/[^A-Za-z0-9_]/_/g; $s =~ s/^(\d)/n$1/; $s }

# load_model($archivo, batch_size => N, seq_length => L, values => { token_type_ids => 0 }, attention_mask => 1)
# Si el grafo calcula formas (Shape, Constant...) o tiene dimensiones simbólicas, se pliega con simplify para
# (batch_size, seq_length) (o shapes => {...}); si tiene una entrada attention_mask no fijada en values, se convierte
# en la entrada de máscara (fuse_attention_mask; attention_mask => 0 lo evita); y siempre se reconocen LayerNorm
# descompuesta y GELU con Erf (fuse_patterns). Después, to_module.
sub load_model {
    my ($src, %o) = @_;
    my $m = ref $src ? $src : read_onnx($src);
    my $g = $m->{graph};
    my %val = %{ $o{values} // {} };
    my $needs = (grep { $_->{op} =~ /^(Shape|Constant|ConstantOfShape|Unsqueeze|Squeeze|Expand|Where|Cast|Equal)$/ } @{ $g->{nodes} })
             || (grep { grep { !/^\d+$/ } @{ $_->{shape} } } @{ $g->{data_inputs} }) || %val || $o{shapes};
    if ($needs) {
        my %shp = %{ $o{shapes} // {} };
        unless (%shp) {                                     # entradas de rango 2 (N, L): batch_size y seq_length
            for my $in (@{ $g->{data_inputs} }) {
                next if exists $val{ $in->{name} };
                my @d = @{ $in->{shape} };
                my @f = map { $d[$_] =~ /^\d+$/ ? $d[$_] : $_ == 0 ? ($o{batch_size} // 1) : $_ == 1 ? $o{seq_length} : undef } 0 .. $#d;
                die "load_model: la entrada '$in->{name}' tiene dimensiones no fijas ([@d]); pasa seq_length => L o shapes => {...}\n"
                    if grep { !defined } @f;
                $shp{ $in->{name} } = \@f;
            }
        }
        $m = simplify($m, shapes => \%shp, values => \%val);
    }
    my ($am) = grep { $_->{name} eq 'attention_mask' } @{ $m->{graph}{data_inputs} };
    $m = fuse_attention_mask($m, 'attention_mask') if $am && ($o{attention_mask} // 1);
    ($m) = fuse_patterns($m);
    return to_module($m, %o);
}

sub to_module {
    my ($m, %o) = @_;
    require PDL::Lite;
    require AI::Telar;
    require AI::Telar::Graph;
    require AI::Telar::DSL;
    require AI::Telar::Module;
    my $g  = $m->{graph};
    my $bs = $o{batch_size} // 1;
    my $K  = $o{num_classes};                     # transfer learning: nueva capa de salida con K clases
    my $train = $o{train} // (defined $K ? 1 : 0);
    # entradas: una de datos y, opcionalmente, máscaras que solo consumen nodos AttentionMask (fuse_attention_mask)
    my %amask = map { $_->{inputs}[1] => 1 } grep { $_->{op} eq 'AttentionMask' } @{ $g->{nodes} };
    my @dins = grep { !$amask{ $_->{name} } } @{ $g->{data_inputs} };
    my @mins = grep {  $amask{ $_->{name} } } @{ $g->{data_inputs} };
    my ($in) = @dins;
    my $head_k;                                   # índice del nodo que se reemplaza (la última densa)
    if (defined $K) {
        die "ONNX: num_classes debe ser un entero > 0\n" unless $K =~ /^\d+$/ && $K > 0;
        ($head_k) = grep { $g->{nodes}[$_]{op} =~ /^(Gemm|MatMul)$/ } reverse 0 .. $#{ $g->{nodes} };
        die "ONNX: num_classes: el modelo no tiene una capa densa final (Gemm/MatMul) que reemplazar\n" unless defined $head_k;
        for my $n (@{ $g->{nodes} }[ $head_k+1 .. $#{ $g->{nodes} } ]) {
            die "ONNX: num_classes: después de la capa densa final hay '$n->{op}' (solo se admiten sesgo, Softmax, Identity, Dropout)\n"
                unless $n->{op} =~ /^(Add|Softmax|Identity|Dropout)$/;
        }
    }
    die "ONNX: se espera una sola entrada de datos (hay " . scalar(@dins) . ": " . join(', ', map { $_->{name} } @dins) . ")\n" unless @dins == 1;
    die "ONNX: a lo más una máscara de atención (hay " . scalar(@mins) . ")\n" if @mins > 1;
    # Entrada: imagen (N,C,H,W) -> NHWC; o, en modo directo (secuencias, 2026-12-08), (N,L,C) -> [N,1,L,C] y
    # (N,D) -> [N,1,1,D] (ids int64 si la consume un Gather). En modo directo los tensores conservan el orden de ONNX
    # rellenando con 1 después del lote; %rank guarda el rango ONNX de cada tensor directo.
    my $irank = @{ $in->{shape} };
    die "ONNX: la entrada '$in->{name}' tiene rango $irank (se esperan 2, 3 o 4)\n" unless $irank >= 2 && $irank <= 4;
    my ($C0, $H0, $W0, $in_kind);
    if ($irank == 4) {
        (undef, $C0, $H0, $W0) = @{ $in->{shape} };
        if (my $is = $o{image_size}) {            # otro tamaño de imagen (las capas convolucionales lo admiten)
            ($H0, $W0) = ref $is ? @$is : ($is, $is);
        }
        die "ONNX: tamaño de entrada no definido en el modelo ([$H0, $W0]); usa image_size => [H, W]\n"
            unless $H0 =~ /^\d+$/ && $W0 =~ /^\d+$/;
        $in_kind = 'image';
    } else {
        my @d = @{ $in->{shape} }[ 1 .. $irank - 1 ];
        @d = @{ $o{input_shape} } if $o{input_shape};
        die "ONNX: forma de entrada no definida ([@d]); usa input_shape => [...] (sin el lote)\n" if grep { !/^\d+$/ } @d;
        ($H0, $W0, $C0) = $irank == 3 ? (1, @d) : (1, 1, @d);
        $in_kind = $irank == 3 ? 'seq' : ($in->{elem_type} // 1) == 7 ? 'ids' : 'vector';
    }

    my %uses; for my $n (@{ $g->{nodes} }) { $uses{$_}++ for grep { length } @{ $n->{inputs} } }
    my %init = %{ $g->{initializers} };
    my %const;                                    # constantes (PDL, dims ONNX invertidas)
    my $cget = sub { my ($k) = @_; return $const{$k} if exists $const{$k}; my $t = $init{$k} or return undef;
                     return $const{$k} = ($t->{data_type} == 1 ? tensor_to_pdl($t)
                                          : PDL->pdl([ tensor_values($t) ])->reshape(reverse(@{ $t->{dims} }) || 1)) };
    my $is_const = sub { exists $const{$_[0]} || exists $init{$_[0]} };

    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my %sym  = ($in->{name} => $G->Input(name => 'data', shape => [ $bs, $H0, $W0, $C0 ]));
    my %rank = $irank == 4 ? () : ($in->{name} => $irank);
    my $mask_len;
    if (my $mi = $mins[0]) {                                           # máscara (N, Lk) -> [N, 1, 1, Lk]
        my (undef, $Lk) = @{ $mi->{shape} };
        die "ONNX: forma de la máscara '$mi->{name}' no fija; usa simplify con shapes\n" unless defined $Lk && $Lk =~ /^\d+$/;
        $sym{ $mi->{name} } = $G->Input(name => 'mask', shape => [ $bs, 1, 1, $Lk ]); $rank{ $mi->{name} } = 2; $mask_len = $Lk;
    }
    my (%tm, %rnn, %bmm, %psc);                   # vista [L,N,C]; salidas de LSTM/GRU y de BatchMatMul; escalas pendientes
    my $t2o = sub { my ($s, $r) = @_; $r == 4 ? [ @$s ] : $r == 3 ? [ @{$s}[0, 2, 3] ] : [ @{$s}[0, 3] ] };   # Telar -> ONNX
    my %flat;                                     # tensor aplanado desde NCHW: [C, H, W]
    my %lin;                                      # tensor = salida de una conv/densa: { W, B } (para plegar)
    my %P;                                        # pesos Telar: nombre -> PDL en orden de memoria final
    my $HEAD;                                     # [W, b] de la cabeza nueva
    my $k = 0;
    my %newhead;                                  # tensores que son la salida de la cabeza nueva
    for my $n (@{ $g->{nodes} }) {
        my $op = $n->{op};
        my $is_head = defined $head_k && $k == $head_k;
        my $after_head = defined $head_k && $k > $head_k;
        my ($i0, $i1, $i2) = @{ $n->{inputs} };
        my $out = $n->{outputs}[0];
        my $nm  = _ident($n->{name} // '') || sprintf('%s_%d', lc $op, $k);
        $nm = sprintf('%s_%d', $nm, $k) if $G->can('has_node') && $G->has_node($nm);
        $k++;
        my $sh = sub { AI::Telar::DSL::_shape_of($sym{$_[0]}) };
        if ($after_head) {
            my ($x) = grep { length && exists $sym{$_} } @{ $n->{inputs} };
            die "ONNX: num_classes: '$op' después de la cabeza sin entrada calculada\n" unless defined $x;
            $sym{$out} = $sym{$x}; $newhead{$out} = 1 if $newhead{$x};
            next;
        }
        my ($dx) = grep { length && defined $rank{$_} } @{ $n->{inputs} };       # entrada en modo directo
        if ($op eq 'Gather' && defined $rank{$i1} && $is_const->($i0)) {        # tabla constante [V, D], ids
            die "ONNX: Gather '$nm' con axis != 0\n" if _attr($n, 'axis', 0) != 0;
            my $T = $cget->($i0); my ($Dm, $V) = $T->dims;
            $sym{$out} = $D->Embedding($sym{$i1}, name => $nm, input_dim => $V, output_dim => $Dm, weight => "${nm}_W");
            $P{"${nm}_W"} = $T->float->sever; $rank{$out} = $rank{$i1} + 1;
            next;
        }
        if (defined $dx) {
            my $r = $rank{$dx};
            # escala pendiente (Mul/Div por un escalar antes de un MatMul entre activaciones, como reparte PyTorch
            # d^(-1/4) entre Q y Kᵀ): solo la pueden atravesar Transpose/Reshape y la toma el MatMul como alpha
            if (my @ps = grep { length && defined $psc{$_} } @{ $n->{inputs} }) {
                die "ONNX: '$op' ('$nm') recibe un tensor escalado: solo se pliega en un MatMul entre activaciones\n"
                    unless $op =~ /^(Transpose|Reshape|MatMul|Mul|Div)$/ && !($op eq 'MatMul' && $is_const->($i1));
            }
            if ($op eq 'Add' || $op eq 'Sum') {
                my ($ca, $cb) = ($is_const->($i0), $is_const->($i1));
                if (!$ca && !$cb) { $sym{$out} = $D->ElemwiseAdd($sym{$i0}, $sym{$i1}, name => $nm); $rank{$out} = $r; next }
                my ($x, $c) = $ca ? ($i1, $cget->($i0)) : ($i0, $cget->($i1));
                my @cd = reverse $c->dims;                                       # dims ONNX de la constante
                if (!$c->abs->max) { $sym{$out} = $sym{$x}; $rank{$out} = $r; $lin{$out} = $lin{$x} if $lin{$x}; $bmm{$out} = 1 if $bmm{$x}; next }   # + 0 (p. ej. máscara sin relleno)
                if (@cd == 3 && $cd[0] > 1) {                                    # [N, L, D] igual en cada muestra
                    my $c0 = $c->slice(':,:,(0)');                               # (p. ej. token_type plegado con un lote)
                    die "ONNX: Add '$nm' de una constante [@cd] que cambia entre las muestras del lote: no soportado\n"
                        if grep { ($c->slice(":,:,($_)") - $c0)->abs->max != 0 } 1 .. $cd[0] - 1;
                    $c = $c0->sever; shift @cd;
                }
                shift @cd while @cd > 2 && $cd[0] == 1;                          # [1, L, D] -> [L, D]
                if (my $L = $lin{$x} and $uses{$x} == 1 and @cd == 1) {          # sesgo de la densa anterior
                    $P{ $L->{B} } = ($P{ $L->{B} } + $c->flat->float)->sever;
                    $sym{$out} = $sym{$x}; $lin{$out} = $L; $rank{$out} = $r; next;
                }
                if (my $bn = $bmm{$x} and $uses{$x} == 1 and @cd == 2) {           # ¿máscara causal sobre Q·Kᵀ?
                    my ($Lq, $Lk) = @cd; my $ok = 1;
                    for my $i (0 .. $Lq - 1) { for my $j (0 .. $Lk - 1) {
                        my $v = $c->at($j, $i); $ok = 0 if $j > $i ? $v > -1e4 : $v != 0 } }
                    die "ONNX: Add '$nm' de una máscara constante que no es causal: aún no soportado\n" unless $ok;
                    $G->{nodes}[ $sym{$x}{id} ]{attrs}{causal} = 1;
                    $sym{$out} = $sym{$x}; $rank{$out} = $r; next;
                }
                if (@cd == 2 && $r == 3) {                                       # tabla [L, D]: embedding de posiciones
                    my ($Ls, $Dm) = @cd;
                    my $pe = $D->Embedding($sym{$x}, name => "${nm}_const", input_dim => $Ls, output_dim => $Dm,
                                           length => $Ls, positions => 1, weight => "${nm}_const_W");
                    $P{"${nm}_const_W"} = $c->float->reshape($Dm, $Ls)->sever;
                    $sym{$out} = $D->ElemwiseAdd($sym{$x}, $pe, name => $nm); $rank{$out} = $r; next;
                }
                die "ONNX: Add '$nm' de una constante [@cd] sobre un tensor de rango $r: aún no soportado\n";
            }
            if ($op eq 'AttentionMask') {
                $sym{$out} = $D->AttentionMask($sym{$i0}, $sym{$i1}, name => $nm, value => _attr($n, 'value', -1e9));
                $rank{$out} = 4; $bmm{$out} = 1 if $bmm{$i0};
                next;
            }
            if ($op eq 'MatMul') {
                if ($is_const->($i1)) {                                          # pesos [Din, Dout]: densa por el último eje
                    my $B = $cget->($i1); my ($O) = $B->dims;
                    die "ONNX: MatMul '$nm' con pesos de rango " . $B->ndims . "\n" unless $B->ndims == 2;
                    $sym{$out} = $D->FullyConnected($sym{$i0}, name => $nm, num_hidden => $O, flatten => 0);
                    $P{"${nm}_W"} = $B->float->sever; $P{"${nm}_b"} = PDL->zeroes($O)->float;
                    $lin{$out} = { W => "${nm}_W", B => "${nm}_b" }; $rank{$out} = $r;
                } else {                                                         # entre activaciones: por lotes
                    die "ONNX: MatMul '$nm' entre tensores de rango $rank{$i0} y $rank{$i1}: solo 4D\n" unless $rank{$i0} == 4 && $rank{$i1} == 4;
                    my $al = ($psc{$i0} // 1) * ($psc{$i1} // 1);
                    $sym{$out} = $D->BatchMatMul($sym{$i0}, $sym{$i1}, name => $nm, ($al != 1 ? (alpha => $al) : ()));
                    $bmm{$out} = 1; $rank{$out} = 4;
                }
                next;
            }
            if ($op eq 'Mul' || $op eq 'Div') {                                  # escala de un BatchMatMul
                my ($x, $c) = $is_const->($i1) ? ($i0, $cget->($i1)) : ($i1, $cget->($i0));
                die "ONNX: $op '$nm': solo por una constante escalar (escala de la atención)\n"
                    unless defined $c && $c->nelem == 1 && ($op eq 'Mul' || $x eq $i0);
                my $f = $op eq 'Mul' ? $c->sclr : 1 / $c->sclr;
                unless ($bmm{$x} && $uses{$x} == 1) {                              # antes del MatMul: queda pendiente
                    $psc{$out} = ($psc{$x} // 1) * $f; $sym{$out} = $sym{$x}; $rank{$out} = $r;
                    next;
                }
                my $a = $G->{nodes}[ $sym{$x}{id} ]{attrs};
                $a->{alpha} = ($a->{alpha} // 1) * $f;
                $sym{$out} = $sym{$x}; $bmm{$out} = 1; $rank{$out} = $r;
                next;
            }
            if ($op eq 'Transpose') {
                my @p = @{ _attr($n, 'perm', [ reverse 0 .. $r - 1 ]) };
                if ($rnn{$i0}) { $rnn{$out} = $rnn{$i0}; $rank{$out} = $r; next }  # Y / Y_h de LSTM / GRU: se arma en el Reshape
                if ($r == 3 && "@p" eq '1 0 2') { $tm{$out} = $i0; next }          # [L, N, C] para LSTM / GRU
                my $t = sub { $_[0] == 0 ? 0 : $_[0] + 4 - $r };
                my @p4 = (0 .. 3); $p4[ $t->($_) ] = $t->($p[$_]) for 0 .. $r - 1;
                die "ONNX: Transpose '$nm' con perm [@p] mueve el lote: no soportado\n" unless $p4[0] == 0;
                $sym{$out} = $D->Permute($sym{$i0}, name => $nm, perm => \@p4); $rank{$out} = $r;
                $psc{$out} = $psc{$i0} if defined $psc{$i0};
                next;
            }
            if ($op eq 'Reshape') {
                if (my $q = $rnn{$i0}) {                                         # salida de LSTM / GRU: (N, L, dir·H) o (N, dir·H)
                    my @s = @{ $q->{syms} };
                    my $y = $s[0];
                    $y = $D->ConcatCh($y, $s[1], name => $nm, axis => 3) if @s == 2;
                    $sym{$out} = $y; $rank{$out} = $q->{seq} ? 3 : 2;
                    next;
                }
                my $od = _onnx_shape_reshape($t2o->(AI::Telar::DSL::_shape_of($sym{$i0}), $r), [ $cget->($i1)->list ]);
                my @ps = @{$od}[ 1 .. $#$od ]; unshift @ps, 1 while @ps < 3;
                die "ONNX: Reshape '$nm' a rango " . scalar(@$od) . ": no soportado\n" if @ps > 3;
                $sym{$out} = $D->Reshape($sym{$i0}, name => $nm, shape => \@ps); $rank{$out} = scalar @$od;
                $psc{$out} = $psc{$i0} if defined $psc{$i0};
                next;
            }
            if ($op eq 'Softmax') {
                my $ax = _attr($n, 'axis', -1); $ax += $r if $ax < 0;
                die "ONNX: Softmax '$nm' con axis $ax: Telar normaliza el último eje\n" unless $ax == $r - 1;
                $sym{$out} = $D->Activation($sym{$i0}, name => $nm, act_type => 'softmax'); $rank{$out} = $r;
                next;
            }
            if ($op eq 'LayerNormalization') {
                my $ax = _attr($n, 'axis', -1); $ax += $r if $ax < 0;
                die "ONNX: LayerNormalization '$nm' con axis $ax: solo el último eje\n" unless $ax == $r - 1;
                $sym{$out} = $D->LayerNorm($sym{$i0}, name => $nm, eps => _attr($n, 'epsilon', 1e-5));
                $P{"${nm}_gamma"} = $cget->($i1)->float->sever;
                $P{"${nm}_beta"}  = defined $i2 && length $i2 ? $cget->($i2)->float->sever : PDL->zeroes($cget->($i1)->nelem)->float;
                $rank{$out} = $r;
                next;
            }
            if ($op eq 'ReduceMean' || $op eq 'ReduceMax') {                     # (N, L, C) -> (N, C) por los pasos
                my @ax = map { $_ < 0 ? $_ + $r : $_ } @{ _attr($n, 'axes', []) };
                die "ONNX: $op '$nm': solo sobre el eje 1 de (N, L, C) sin keepdims\n"
                    unless $r == 3 && "@ax" eq '1' && !_attr($n, 'keepdims', 1);
                $sym{$out} = $D->Pooling($sym{$i0}, name => $nm, pool_type => ($op eq 'ReduceMean' ? 'avg' : 'max'), global_pool => 1);
                $rank{$out} = 2;
                next;
            }
            if ($op eq 'Concat') {
                my $ax = _attr($n, 'axis'); $ax += $r if $ax < 0;
                die "ONNX: Concat '$nm' con axis $ax: en secuencias solo el último eje\n" unless $ax == $r - 1;
                my @xs = grep { length } @{ $n->{inputs} };
                my $acc = $sym{ shift @xs }; my $j = 0;
                $acc = $D->ConcatCh($acc, $sym{$_}, name => (@xs > 1 ? $nm . '_' . $j++ : $nm), axis => 3) for @xs;
                $sym{$out} = $acc; $rank{$out} = $r;
                next;
            }
            if ($op eq 'Relu' || $op eq 'Sigmoid' || $op eq 'Tanh' || $op eq 'Gelu') {
                die "ONNX: Gelu '$nm' con approximate='tanh': Telar usa la exacta (erf)\n" if $op eq 'Gelu' && _attr($n, 'approximate', 'none') ne 'none';
                $sym{$out} = $D->Activation($sym{$i0}, name => $nm, act_type => lc $op); $rank{$out} = $r;
                next;
            }
            if ($op eq 'Dropout' || $op eq 'Identity') {
                $sym{$out} = $sym{$i0}; $rank{$out} = $r; $lin{$out} = $lin{$i0} if $lin{$i0};
                next;
            }
            if ($op eq 'Gemm') {
                die "ONNX: Gemm '$nm' sobre un tensor de rango $r\n" unless $r == 2;
                $rank{$out} = 2;                                                 # sigue abajo como densa de vectores
            }
            elsif ($op ne 'LSTM' && $op ne 'GRU') { die "ONNX: operación '$op' ('$nm') aún no soportada sobre secuencias\n" }
        }
        if (($op eq 'LSTM' || $op eq 'GRU') && defined $tm{$i0}) {
            # X [L,N,C] (Transpose de una secuencia); compuertas ONNX -> Keras: LSTM i,o,f,c -> i,f,c,o; GRU igual
            my $xin = $tm{$i0};
            my $lstm = $op eq 'LSTM'; my $Gn = $lstm ? 4 : 3;
            my $Hh = _attr($n, 'hidden_size'); my $dir = _attr($n, 'direction', 'forward');
            die "ONNX: $op '$nm' con direction '$dir' no soportado\n" unless $dir =~ /^(forward|bidirectional)$/;
            die "ONNX: GRU '$nm' con linear_before_reset 0: Telar sigue a Keras (reset_after)\n" if !$lstm && !_attr($n, 'linear_before_reset', 0);
            die "ONNX: $op '$nm' con activaciones no estándar o clip: no soportado\n" if exists $n->{attrs}{activations} || exists $n->{attrs}{clip};
            die "ONNX: $op '$nm' con estado inicial o largos por muestra: no soportado\n" if grep { defined $_ && length } @{ $n->{inputs} }[ 4 .. 7 ];
            my ($Wc, $Rc, $Bc) = map { $cget->($_) } $i1, $i2, $n->{inputs}[3];
            my $nd = $dir eq 'bidirectional' ? 2 : 1;
            my $ord = PDL->pdl($lstm ? [ 0, 2, 3, 1 ] : [ 0, 1, 2 ]);           # bloque Keras k <- bloque ONNX ord[k]
            my $gk = sub { my ($t) = @_; my $X = ($t->dims)[1];                 # PDL (G·H, X) -> compuertas de Keras
                $t->reshape($Hh, $Gn, $X)->dice_axis(1, $ord)->reshape($Gn * $Hh, $X) };
            my @pref;
            for my $d (0 .. $nd - 1) {
                my $p = $nd == 2 ? ($d ? "${nm}_backward" : "${nm}_forward") : $nm;
                push @pref, $p;
                $P{"${p}_kernel"}           = $gk->($Wc->slice(":,:,($d)")->xchg(0, 1))->float->sever;   # [C, G·H]
                $P{"${p}_recurrent_kernel"} = $gk->($Rc->slice(":,:,($d)")->xchg(0, 1))->float->sever;   # [H, G·H]
                my $GH = $Gn * $Hh;
                my $Bd = defined $Bc ? $Bc->slice(":,($d)") : PDL->zeroes(2 * $GH)->float;
                my ($wb, $rb) = map { $gk->($_->dummy(1, 1))->flat } $Bd->slice('0:' . ($GH - 1)), $Bd->slice("$GH:" . (2 * $GH - 1));
                $P{"${p}_bias"} = ($lstm ? $wb + $rb : $wb->append($rb))->float->sever;   # LSTM: suma; GRU: [2, G·H]
            }
            my ($Y, $Yh) = @{ $n->{outputs} };
            for my $k ([ $Y, 1 ], [ $Yh, 0 ]) {
                my ($t, $seq) = @$k;
                next unless defined $t && length $t && $uses{$t};
                my @s = map { $D->RNN($sym{$xin}, name => "$pref[$_]" . ($seq ? '' : '_last'), cell => lc $op, units => $Hh,
                                      return_sequences => $seq, reverse => $_, kernel => "$pref[$_]_kernel",
                                      recurrent_kernel => "$pref[$_]_recurrent_kernel", bias => "$pref[$_]_bias") } 0 .. $nd - 1;
                $rnn{$t} = { syms => \@s, seq => $seq }; $rank{$t} = $seq ? 4 : 3;   # Y [L,dir,N,H], Y_h [dir,N,H]
            }
            next;
        }
        if ($op eq 'Conv') {
            my $W = $cget->($i1) // die "ONNX: Conv '$nm': pesos no constantes\n";
            my ($KW, $KH, $I, $O) = $W->dims;
            my $grp = _attr($n, 'group', 1);
            if ($grp != 1) {
                # depthwise (group = canales, un filtro por canal): Telar usa un kernel C -> C diagonal, con el gradiente
                # enmascarado (como DepthwiseConv2D); otros grupos aún no
                die "ONNX: Conv '$nm' con group = $grp: solo depthwise (group = canales de entrada, una salida por canal)\n"
                    unless $I == 1 && $O == $grp;
                my $F = PDL->zeroes($KW, $KH, $O, $O)->float;
                $F->diagonal(2, 3) .= $W->slice(':,:,(0),:');                     # (KW, KH, C): el filtro del canal c en (c, c)
                ($W, $I) = ($F, $O);
                $G->param("${nm}_W", role => 'weight', shape => [ $KH, $KW, $O, $O ], init => 'depthwise', mask => 'diag');
            }
            my @st = @{ _attr($n, 'strides', [1,1]) };
            my @dl = @{ _attr($n, 'dilations', [1,1]) };
            my $ap = _attr($n, 'auto_pad', 'NOTSET');
            my $pad;
            if    ($ap eq 'SAME_UPPER') { $pad = 'SAME' }
            elsif ($ap eq 'VALID')      { $pad = 'VALID' }
            elsif ($ap eq 'SAME_LOWER') { die "ONNX: Conv '$nm': auto_pad SAME_LOWER no soportado\n" }
            else { my @p = @{ _attr($n, 'pads', [0,0,0,0]) }; $pad = (grep { $_ } @p) ? [ @p ] : 'VALID' }
            $sym{$out} = $D->Convolution($sym{$i0}, name => $nm, kernel => [ $KH, $KW ], num_filter => $O,
                                         stride => [ @st ], pad => $pad, dilate => [ @dl ]);
            $P{"${nm}_W"} = $W->reorder(3, 2, 0, 1)->sever;                  # (KW,KH,I,O) -> (O,I,KW,KH) = HWIO en memoria
            $P{"${nm}_b"} = defined $i2 && length $i2 ? $cget->($i2)->float->sever : PDL->zeroes($O)->float;
            $lin{$out} = { W => "${nm}_W", B => "${nm}_b", conv => 1 };
        }
        elsif ($op eq 'BatchNormalization') {
            my $L = $lin{$i0};
            die "ONNX: BatchNormalization '$nm' sin Conv previa exclusiva (aún no soportado)\n" unless $L && $L->{conv} && $uses{$i0} == 1;
            my ($s, $b, $mu, $var) = map { $cget->($_)->float } @{ $n->{inputs} }[1..4];
            my $kk = $s / sqrt($var + _attr($n, 'epsilon', 1e-5));
            $P{ $L->{W} } = ($P{ $L->{W} } * $kk)->sever;                         # dim 0 = O
            $P{ $L->{B} } = (($P{ $L->{B} } - $mu) * $kk + $b)->sever;
            $sym{$out} = $sym{$i0}; $lin{$out} = $L;
        }
        elsif ($op eq 'Relu') {
            $sym{$out} = $D->Activation($sym{$i0}, name => $nm, act_type => 'relu');
        }
        elsif ($op eq 'Clip') {                                                  # ReLU6 (MobileNet) o ReLU
            my ($lo, $hi) = map { my $k = $n->{inputs}[$_]; defined $k && length $k ? $cget->($k)->sclr : undef } 1, 2;
            $lo //= _attr($n, 'min', undef); $hi //= _attr($n, 'max', undef);
            my $t = (defined $lo && $lo == 0) ? (!defined $hi ? 'relu' : $hi == 6 ? 'relu6' : undef) : undef;
            die "ONNX: Clip '$nm' con [" . ($lo // '-inf') . ', ' . ($hi // 'inf') . "]: solo [0, 6] (ReLU6) o [0, inf) (ReLU)\n" unless $t;
            $sym{$out} = $D->Activation($sym{$i0}, name => $nm, act_type => $t);
        }
        elsif ($op eq 'Sigmoid' || $op eq 'Tanh' || $op eq 'Softmax') {
            $sym{$out} = $D->Activation($sym{$i0}, name => $nm, act_type => lc $op);
        }
        elsif ($op eq 'Add' || $op eq 'Sum') {
            my ($ca, $cb) = ($is_const->($i0), $is_const->($i1));
            if ($ca && $cb) { $const{$out} = $cget->($i0) + $cget->($i1); next }
            if ($ca || $cb) {
                my ($x, $c) = $ca ? ($i1, $cget->($i0)) : ($i0, $cget->($i1));
                my $L = $lin{$x};
                die "ONNX: Add '$nm' de una constante sin Conv/densa previa exclusiva (aún no soportado)\n" unless $L && $uses{$x} == 1;
                $P{ $L->{B} } = ($P{ $L->{B} } + $c->flat->float)->sever;           # [C,1,1], [C], [1,C] -> C
                $sym{$out} = $sym{$x}; $lin{$out} = $L; $flat{$out} = $flat{$x} if $flat{$x};
            } else {
                $sym{$out} = $D->ElemwiseAdd($sym{$i0}, $sym{$i1}, name => $nm);
            }
        }
        elsif ($op eq 'MaxPool' || $op eq 'AveragePool') {
            die "ONNX: $op '$nm' con ceil_mode no soportado\n" if _attr($n, 'ceil_mode', 0);
            my $ap = _attr($n, 'auto_pad', 'NOTSET');
            my @p = @{ _attr($n, 'pads', [0,0,0,0]) };
            my $pad = $ap eq 'SAME_UPPER' ? 'SAME' : (grep { $_ } @p) ? [ @p ] : 'VALID';
            $sym{$out} = $D->Pooling($sym{$i0}, name => $nm, pool_type => ($op eq 'MaxPool' ? 'max' : 'avg'),
                                     kernel => _attr($n, 'kernel_shape'), stride => _attr($n, 'strides', [1,1]), pad => $pad,
                                     count_include_pad => _attr($n, 'count_include_pad', 0));
        }
        elsif ($op eq 'GlobalAveragePool' || $op eq 'GlobalMaxPool') {
            $sym{$out} = $D->Pooling($sym{$i0}, name => $nm, pool_type => ($op =~ /Average/ ? 'avg' : 'max'), global_pool => 1);
        }
        elsif ($op eq 'Flatten' || $op eq 'Reshape') {
            if ($is_const->($i0)) {                                               # plegado de constantes
                my $c = $cget->($i0);
                my $s = $op eq 'Flatten'
                      ? do { my @d = reverse $c->dims; my $ax = _attr($n, 'axis', 1); my ($a, $b) = (1, 1);
                             $a *= $_ for @d[0 .. $ax-1]; $b *= $_ for @d[$ax .. $#d]; [ $a, $b ] }
                      : _onnx_shape_reshape([ reverse $c->dims ], [ $cget->($i1)->list ]);
                $const{$out} = $c->copy->reshape(reverse @$s); next;
            }
            my ($N1, $H, $W, $C) = @{ $sh->($i0) };
            if ($op eq 'Reshape') {
                my @t = $cget->($i1)->list;
                die "ONNX: Reshape '$nm' a [@t]: solo se soporta aplanar a 2D [N, -1]\n" unless @t == 2;
            } elsif (_attr($n, 'axis', 1) != 1) { die "ONNX: Flatten '$nm' con axis != 1 no soportado\n" }
            $sym{$out} = $H * $W > 1 ? $D->Flatten($sym{$i0}, name => $nm) : $sym{$i0};
            $flat{$out} = [ $C, $H, $W ] if $H * $W > 1;
        }
        elsif ($op eq 'Gemm' || $op eq 'MatMul') {
            die "ONNX: Gemm '$nm' con transA no soportado\n" if _attr($n, 'transA', 0);
            my $B = $cget->($i1) // die "ONNX: $op '$nm': pesos no constantes\n";
            $B = $B->xchg(0, 1) if $op eq 'Gemm' && _attr($n, 'transB', 0);     # -> (O, I): O cambia más rápido
            $B = $B * _attr($n, 'alpha', 1.0) if $op eq 'Gemm';
            my ($O, $I) = $B->dims;
            if (my $f = $flat{$i0}) {                                             # filas en orden NCHW -> NHWC
                my ($C, $H, $W) = @$f;
                $B = $B->reshape($O, $H * $W, $C)->reorder(0, 2, 1)->clump(1, 2);
            }
            if ($is_head) {                                                       # pesos nuevos (Xavier, sesgo 0)
                $sym{$out} = $D->FullyConnected($sym{$i0}, name => $nm, num_hidden => $K);
                $newhead{$out} = 1;
                $HEAD = [ "${nm}_W", "${nm}_b" ];
                next;
            }
            $sym{$out} = $D->FullyConnected($sym{$i0}, name => $nm, num_hidden => $O);
            $P{"${nm}_W"} = $B->float->sever;
            $P{"${nm}_b"} = ($op eq 'Gemm' && defined $i2 && length $i2)
                          ? ($cget->($i2)->flat * _attr($n, 'beta', 1.0))->float->sever : PDL->zeroes($O)->float;
            $lin{$out} = { W => "${nm}_W", B => "${nm}_b" };
        }
        elsif ($op eq 'Concat') {                                             # por canales (eje 1 de NCHW), de a pares
            my $ax = _attr($n, 'axis');
            die "ONNX: Concat '$nm' sin axis\n" unless defined $ax;
            die "ONNX: Concat '$nm' con axis $ax: Telar concatena solo canales (axis 1)\n" unless $ax == 1 || $ax == -3;
            my @xs = grep { length } @{ $n->{inputs} };
            die "ONNX: Concat '$nm' de constantes aún no soportado\n" if grep { $is_const->($_) } @xs;
            my $acc = $sym{ shift @xs };
            my $j = 0;
            $acc = $D->ConcatCh($acc, $sym{$_}, name => (@xs > 1 ? $nm . '_' . $j++ : $nm), axis => 3) for @xs;
            $sym{$out} = $acc;
        }
        elsif ($op eq 'Resize' || $op eq 'Upsample') {                        # nearest x2 en H y W
            my ($N1, $H, $W, $C) = @{ $sh->($i0) };
            my $sc = _resize_scales($n, $cget, [ $N1, $C, $H, $W ]);
            die "ONNX: $op '$nm' con escalas [@$sc]: Telar importa nearest x2 en H y W ([1 1 2 2])\n" unless "@$sc" eq '1 1 2 2';
            $sym{$out} = $D->UpSampling2x($sym{$i0}, name => $nm);
        }
        elsif ($op eq 'Pad' || $op eq 'Slice') {                               # relleno con ceros o recorte de H y W
            my ($N1, $H, $W, $C) = @{ $sh->($i0) };
            my $xd = [ $N1, $C, $H, $W ];
            my ($w, $v) = $op eq 'Pad' ? _pad_window($n, $cget, $xd) : (_slice_window($n, $cget, $xd), 0);
            die "ONNX: $op '$nm' cambia N o C: Telar solo rellena o recorta H y W\n"
                unless $w->[0][0] == 0 && $w->[0][1] == $N1 && $w->[1][0] == 0 && $w->[1][1] == $C;
            die "ONNX: Pad '$nm' con valor $v: solo relleno con ceros\n" if $v != 0;
            die "ONNX: $op '$nm' deja la imagen vacía\n" unless $w->[2][1] >= 1 && $w->[3][1] >= 1;
            $sym{$out} = $D->PadCrop2D($sym{$i0}, name => $nm, top => $w->[2][0], left => $w->[3][0], OH => $w->[2][1], OW => $w->[3][1]);
        }
        elsif ($op eq 'Dropout' || $op eq 'Identity') {
            $sym{$out} = $sym{$i0}; $lin{$out} = $lin{$i0} if $lin{$i0}; $flat{$out} = $flat{$i0} if $flat{$i0};
        }
        else { die "ONNX: operación '$op' ('$nm') aún no soportada\n" }
    }
    my $oname = $g->{outputs}[0]{name};
    my $osym  = $sym{$oname} // die "ONNX: la salida '$oname' no se generó\n";
    my $out_kind = !defined $rank{$oname} ? 'image' : $rank{$oname} == 3 ? 'seq' : $rank{$oname} == 2 ? 'vector' : 'direct4';
    my $mod = AI::Telar::Module->new(graph => $G, outputs => [ $osym ], context => AI::Telar->context);
    $mod->bind(data_shapes => [[ 'data', [ $bs, $H0, $W0, $C0 ] ], (defined $mask_len ? ([ 'mask', [ $bs, 1, 1, $mask_len ] ]) : ())],
               for_training => ($train ? 1 : 0),
               params => { map { $_ => $P{$_}->flat } keys %P });      # pesos ONNX directo, sin inicializar
    if ($HEAD && ($o{freeze} // 'backbone') eq 'backbone') {
        my %h = map { $_ => 1 } @$HEAD;
        $mod->freeze(grep { !$h{$_} } keys %{ $mod->{params} });
    }
    return bless { module => $mod, onnx => $m, input => [ $C0, $H0, $W0 ], batch_size => $bs,
                   input_kind => $in_kind, output_kind => $out_kind, mask_len => $mask_len,
                   head => $HEAD, num_classes => $K,
                   output_shape => AI::Telar::DSL::_shape_of($osym) }, 'AI::Telar::Import::ONNX::Net';
}

package AI::Telar::Import::ONNX::Net;
use Scalar::Util qw(blessed);
sub module      { $_[0]{module} }
sub batch_size  { $_[0]{batch_size} }
sub head_params { @{ $_[0]{head} // [] } }
sub freeze_backbone   { my ($s) = @_; my %h = map { $_ => 1 } $s->head_params; $s->{module}->freeze(grep { !$h{$_} } keys %{ $s->{module}{params} }); $s }
sub unfreeze          { my ($s, @n) = @_; $s->{module}->unfreeze(@n); $s }
sub save_params { my ($s, $f) = @_; $s->{module}->save_params($f) }
sub load_params { my ($s, $f) = @_; $s->{module}->load_params($f); $s }

# Entrenamiento (transfer learning): clasificación con entropía cruzada sobre los logits.
#   $net->fit($x, $y, epochs => 10, learning_rate => 1e-3, validation_data => [$xv, $yv],
#             early_stopping => { monitor => 'val_accuracy', patience => 3 }, verbose => 1)
#   $x: PDL (N, C, H, W); $y: PDL (N) con el índice de clase. También fit($iter, %a) con un iterador
#   (PDLIter/TileIter con label (N, 1, 1, 1)). Devuelve el historial { loss, accuracy, val_loss, ... }.
sub fit {
    my ($self, $x, @r) = @_;
    require AI::Telar::Data::PDLIter;
    my $bs = $self->{batch_size};
    my $is_iter = blessed($x) && !$x->isa('PDL') && $x->can('next_batch');
    my ($y, %a) = $is_iter ? (undef, @r) : @r;
    my $lab = sub { my ($v) = @_; $v->ndims == 1 ? $v->float->dummy(1, 1)->dummy(2, 1)->dummy(3, 1)->sever : $v->float };
    $self->_check_x($x, 'fit') unless $is_iter;
    $self->_check_x($a{validation_data}[0], 'fit: validation_data') if ref $a{validation_data} eq 'ARRAY';
    my $train = $is_iter ? $x
              : AI::Telar::Data::PDLIter->new(data => $x->float, label => $lab->($y), batch_size => $bs, shuffle => ($a{shuffle} // 1));
    my $val;
    if (my $vd = $a{validation_data}) {
        $val = blessed($vd) ? $vd : AI::Telar::Data::PDLIter->new(data => $vd->[0]->float, label => $lab->($vd->[1]), batch_size => $bs, last_batch => 'keep');
    }
    # Optimizador nuevo en cada fit (como recompilar en Keras): toma este learning_rate, y los parámetros
    # descongelados después del fit anterior arrancan con estados de Adam y contador de pasos en cero.
    $self->{module}->init_optimizer(optimizer => $a{optimizer} // 'adam', lr => $a{learning_rate} // 1e-3,
                                    ($a{weight_decay} ? (weight_decay => $a{weight_decay}) : ()));
    return $self->{module}->fit(
        train_data  => $train, ($val ? (eval_data => $val) : ()),
        num_epoch   => $a{epochs} // 10,
        optimizer   => $a{optimizer} // 'adam',
        optimizer_params => { learning_rate => $a{learning_rate} // 1e-3, ($a{weight_decay} ? (weight_decay => $a{weight_decay}) : ()) },
        loss        => 'sparse_categorical_crossentropy', loss_params => { from_logits => 1 },
        eval_metric => [ 'accuracy' ],
        ($a{early_stopping} ? (early_stopping => $a{early_stopping}) : ()),
        verbose     => $a{verbose} // 1,
    );
}
# $x: PDL (N, C, H, W). Devuelve (N, D) si la salida es un vector, si no (N, C, H, W).
sub _check_x {
    my ($self, $x, $what) = @_;
    my ($C, $H, $W) = @{ $self->{input} };
    my $k = $self->{input_kind} // 'image';
    if ($k ne 'image') {                          # secuencia (N, L, C), ids (N, L) o vector (N, D)
        my @e = $k eq 'seq' ? ($W, $C) : ($C);
        my @d = $x->dims;
        die "$what: se espera un PDL (N, " . join(', ', @e) . "); recibió (" . join(', ', @d) . ")\n"
            unless @d == @e + 1 && "@d[1 .. $#d]" eq "@e";
        return;
    }
    my @d = $x->dims;
    die "$what: se espera un PDL (N, $C, $H, $W); recibió (" . join(', ', @d) . ")"
      . ((@d == 4 && ($d[2] != $H || $d[3] != $W)) ? " -- usa load_model(..., image_size => [$d[2], $d[3]])" : '') . "\n"
        unless @d == 4 && $d[1] == $C && $d[2] == $H && $d[3] == $W;
}
sub _to_nchw {                                     # entrada del usuario -> (N, C, H, W) de Module
    my ($self, $x) = @_;
    my $k = $self->{input_kind} // 'image';
    return $x->float if $k eq 'image';
    return $x->float->reorder(0, 2, 1)->dummy(2, 1)->sever if $k eq 'seq';   # (N, L, C) -> (N, C, 1, L)
    return $x->float->dummy(2, 1)->dummy(3, 1)->sever;                       # (N, D) -> (N, D, 1, 1)
}
# predict($x) o, con máscara de atención, predict($ids, $mask): $mask PDL (N, L) con 1 en los tokens y 0 en el relleno
# (por omisión, todo 1).
sub predict {
    my ($self, $x, $mask) = @_;
    $self->_check_x($x, 'predict');
    my $y;
    if (defined $self->{mask_len}) {
        require AI::Telar::Data;
        my ($n, $L) = $x->dims;
        $mask //= PDL->ones($n, $L);
        die "predict: la máscara debe ser (N, L) = ($n, $L)\n" unless "@{[ $mask->dims ]}" eq "$n $L";
        my $Nb = $self->{batch_size}; my $ctx = $self->{module}{context};
        my ($X, $M) = map { $_->float->xchg(0, 1)->sever } $x, $mask;            # (L, N): [N,1,1,L] contiguo
        my @o;
        for (my $i = 0; $i < $n; $i += $Nb) {
            my $j = $i + $Nb - 1; $j = $n - 1 if $j > $n - 1; my $k = $j - $i + 1;
            my @t = map { my $c = $_->slice(":,$i:$j"); $c = $c->glue(1, PDL->zeroes(PDL::float(), $L, $Nb - $k)) if $k < $Nb;
                          AI::Telar::Tensor->from_pdl_packed($c->sever, $ctx, [ $Nb, 1, 1, $L ]) } $X, $M;
            my $out = $self->{module}->forward({ data => $t[0], mask => $t[1] });
            my $p = AI::Telar::Data::tensor_to_pdl($out);
            push @o, $k < $Nb ? $p->slice('0:' . ($k - 1) . ',:,:,:')->sever : $p;
        }
        $y = @o > 1 ? $o[0]->glue(0, @o[1 .. $#o]) : $o[0];
    } else {
        $y = $self->{module}->predict($self->_to_nchw($x));
    }
    my $ok = $self->{output_kind} // 'image';
    return $y->slice(':,:,(0),:')->reorder(0, 2, 1)->sever if $ok eq 'seq';  # (N, C, 1, L) -> (N, L, C)
    return $y->slice(':,:,(0),(0)')->sever if $ok eq 'vector';
    my (undef, $H, $W) = @{ $self->{output_shape} };
    return $H == 1 && $W == 1 ? $y->slice(':,:,(0),(0)')->sever : $y;
}

package AI::Telar::Import::ONNX;

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Import::ONNX - run pretrained ONNX models (PyTorch, TensorFlow, MXNet, ...) in Telar

=head1 SYNOPSIS

  use PDL;
  use AI::Telar::Import::ONNX;

  # read, convert and run on the GPU
  my $net = AI::Telar::Import::ONNX::load_model('resnet18-v1-7.onnx', batch_size => 8);
  my $logits = $net->predict($x);              # $x: PDL (N, 3, 224, 224) -> PDL (N, 1000)

  # inspect a model
  my $m = AI::Telar::Import::ONNX::read_onnx('resnet18-v1-7.onnx');
  my $s = AI::Telar::Import::ONNX::summary($m);
  print join(', ', map { "$_=$s->{ops}{$_}" } sort keys %{ $s->{ops} }), "\n";

  # reference run in pure PDL (CPU), to validate a conversion
  my $ref = AI::Telar::Import::ONNX::run_reference($m, $x);   # ONNX dims reversed: (1000, N)

=head1 DESCRIPTION

ONNX is the exchange format most frameworks export to. This module reads an
C<.onnx> file with its own protobuf decoder (pure Perl, no Python and no
protobuf library), converts the graph to an L<AI::Telar::Module> and runs
it on the GPU. Inputs and outputs follow the Telar user convention: PDLs
with dims C<(N, C, H, W)>; internally the network runs in NHWC.

During the conversion:

=over

=item * convolution weights go from ONNX C<OIHW> to Telar C<HWIO>;

=item * a C<BatchNormalization> that follows a convolution is folded into its
weights and bias (inference), and an C<Add> of a constant (a bias, as exported
by CNTK) is folded into the preceding convolution or dense layer;

=item * after a C<Flatten>/C<Reshape> of an NCHW feature map, the rows of the next
dense layer are reordered to the NHWC flattening order;

=item * models exported with a fixed batch of 1 (e.g. C<Reshape> to C<[1, 256]>) run
with any C<batch_size>.

=back

=head2 Supported operations

C<Conv> (C<group = 1>, strides, dilations, explicit pads, C<auto_pad>
C<SAME_UPPER>/C<VALID>), C<BatchNormalization> (after a convolution), C<Relu>,
C<Sigmoid>, C<Tanh>, C<Softmax>, C<Add>/C<Sum>, C<MaxPool>, C<AveragePool>,
C<GlobalAveragePool>, C<GlobalMaxPool>, C<Flatten>, C<Reshape> (to 2D or of
constants), C<Gemm>, C<MatMul>, C<Dropout> and C<Identity> (inference: identity),
C<Concat> (channels), C<Resize>/C<Upsample> (nearest, x2 in height and width), C<Pad> (constant zeros on height and width) and C<Slice>
(height and width, step 1): the last three become UpSampling2D, ZeroPadding2D and Cropping2D.

Sequence models (input C<(N, L, C)>, int64 ids C<(N, L)> or C<(N, D)>) are imported in "direct" mode, keeping
ONNX's axis order: C<Gather> on a constant table (Embedding), C<Add> of a bias (folded), of a C<[L, D]> table
(position embedding) or of a causal mask after the attention scores (recognized and turned into the causal option),
C<MatMul> with weights (dense layer on the last axis) or between activations (batched, 4D; a following C<Mul>/C<Div>
by a scalar is folded into it), C<Reshape>, C<Transpose> (the batch axis stays), C<Softmax> and
C<LayerNormalization> on the last axis, C<ReduceMean>/C<ReduceMax> over the steps, C<Concat> on the last axis, and
the C<Transpose> -> C<LSTM>/C<GRU> -> C<Transpose> -> C<Reshape> pattern written by Telar's exporter
(forward or bidirectional, standard activations, no initial state; GRU with C<linear_before_reset = 1>).

This covers classic CNNs such as ResNet. Not yet supported: grouped/depthwise
convolutions (MobileNet, EfficientNet), weights in external data files, pooling
with C<ceil_mode>, C<auto_pad SAME_LOWER>, C<Gemm> with C<transA>, models with
more than one input. An unsupported operation stops the conversion with a
message naming it.

=head1 FUNCTIONS

=head2 load_model($file_or_model, batch_size => 1, image_size => [H, W], num_classes => K, freeze => "backbone")

C<image_size> builds the network for another input size than the one declared in the model (convolutional
layers accept any size; the global pooling and the shapes are fixed when the network is built). C<num_classes>
replaces the last dense layer by a new one with K outputs and freezes the rest (C<< freeze => "none" >> does not
freeze); then C<< $net->fit($x, $y, epochs => ..., learning_rate => ..., validation_data => [$xv, $yv]) >> trains it
(cross-entropy on the logits), and C<< $net->unfreeze >> allows fine-tuning the whole network.

Reads (if given a file name) and converts. Returns an object with
C<< ->predict($x) >> (C<(N, D)> for vector outputs, C<(N, L, C)> for sequences, C<(N, C, H, W)> otherwise)
and C<< ->module >> (the underlying L<AI::Telar::Module>).

=head2 read_onnx($file)

Parses the file. Returns C<{ ir_version, opset, producer_name, graph }>; the
graph has C<nodes> (C<op>, C<name>, C<inputs>, C<outputs>, C<attrs>),
C<initializers> (by name: C<dims>, C<data_type>, C<raw> or C<data>),
C<inputs>, C<data_inputs> (inputs that are not weights) and C<outputs>
(C<name>, C<elem_type>, C<shape>).

=head2 summary($model)

Counts: nodes, parameters, operations used, inputs and outputs.

=head2 to_module($model, batch_size => 1)

Converts an already parsed model (see C<load_model>).

=head2 run_reference($model, $x)

Runs the ONNX graph in pure PDL on the CPU, independently of Telar.
C<$x> is a PDL in ONNX axis order (C<(N, C, H, W)>, C<(N, L, C)>, C<(N, L)>...); the result has the ONNX dims reversed (as PDL
stores them), e.g. C<(1000, N)>. Used by C<t/51-onnx.t> and
C<tools/onnx_check.pl> to validate conversions.

=head2 tensor_to_pdl($tensor), tensor_values($tensor)

An initializer as a float PDL (dims = reversed ONNX dims), or as a flat Perl
list (small tensors: shapes, axes).

=head1 TOOLS

  perl -Mblib tools/onnx_check.pl model.onnx [N] [--capas]   # Telar vs reference (per node with --capas)
  perl -Mblib tools/onnx_classify.pl resnet18-v1-7.onnx imagenet_classes.txt photo.jpg

=head1 SEE ALSO

L<AI::Telar>, L<AI::Telar::Module>, L<AI::Telar::Import::ONNX::ES>
(Spanish), L<https://onnx.ai>.

=cut
