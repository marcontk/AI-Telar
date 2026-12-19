package AI::Telar::Graph;
use strict;
use warnings;

# ===========================================
#   Clase principal del grafo de operaciones
# ===========================================
sub new {
    my ($class) = @_;
    bless {
        nodes   => [],   # [{id,type,inputs=>[ids],attrs=>{..},name}]
        params  => {},   # name => {shape=>..., init=>'xavier', role=>'weight'|'bias'|'gamma'|'beta'}
        name2id => {},
        _nextid => 0,
    }, $class;
}

# ---- Crear y registrar un nodo ----
sub _add_node {
    my ($self, $type, $inputs, $attrs) = @_;
    my $id   = $self->{_nextid}++;
    my $name = $attrs->{name} // sprintf("%s_%03d", $type, $id);
    my $n    = { id => $id, type => $type, inputs => $inputs || [], attrs => { %$attrs }, name => $name };
    push @{ $self->{nodes} }, $n;
    $self->{name2id}{$name} = $id;
    return AI::Telar::Symbol->new($self, $id);
}

# ---- Nodo de entrada ----
sub Input {
    my ($self, %a) = @_;
    my $sym = $self->_add_node('Input', [], \%a);

    if (exists $a{shape}) {
        my $shape = $a{shape};
        die "Input(): shape debe ser una referencia a ARRAY" unless ref($shape) eq 'ARRAY';
        $sym->{shape} = [ @$shape ];  # 🔹 copia explícita: evita referencias rotas
        my $n = $self->{nodes}[ $sym->{id} ];
        $n->{attrs}{shape} = [ @$shape ];
        $n->{out_shape}    = [ @$shape ];
    } else {
        die "Input(): se requiere un atributo 'shape' explícito para el nodo de entrada";
    }

    return $sym;
}

# ---- Actualizar shape después ----
sub set_input_shape {
    my ($self, $sym, $shape) = @_;
    die "set_input_shape: shape must be an ARRAY ref" unless ref($shape) eq 'ARRAY';
    $sym->{shape} = [ @$shape ];
    my ($node) = grep { $_->{id} == $sym->{id} } @{ $self->{nodes} };
    $node->{out_shape} = [ @$shape ] if $node;
}

# ---- API de creación de nodos ----
sub Convolution   { my ($self, $x, %a)     = @_; $self->_add_node('Convolution',   [$x->id], \%a) }
sub InstanceNorm  { my ($self, $x, %a)     = @_; $self->_add_node('InstanceNorm',  [$x->id], \%a) }
sub L2NormCh      { my ($self, $x, %a)     = @_; $self->_add_node('L2NormCh',      [$x->id], \%a) }
sub Activation    { my ($self, $x, %a)     = @_; $self->_add_node('Activation',    [$x->id], \%a) }
sub ElemwiseAdd   { my ($self, $a, $b, %a) = @_; $self->_add_node('ElemwiseAdd',   [$a->id, $b->id], \%a) }
sub Concat        { my ($self, $a, $b, %a) = @_; $self->_add_node('ConcatCh',     [$a->id, $b->id], \%a) }
sub ConcatCh      { my ($self, $a, $b, %a) = @_; $self->_add_node('ConcatCh',     [$a->id, $b->id], \%a) }
sub Deconvolution { my ($self, $x, %a)     = @_; $self->_add_node('Deconvolution', [$x->id], \%a) }
sub Reshape       { my ($self, $x, %a)     = @_; $self->_add_node('Reshape',       [$x->id], \%a) }
sub Pooling       { my ($self, $x, %a)     = @_; $self->_add_node('Pooling',       [$x->id], \%a) }
sub Dropout       { my ($self, $x, %a)     = @_; $self->_add_node('Dropout',       [$x->id], \%a) }
sub UpSampling2x  { my ($self, $x, %a)     = @_; $self->_add_node('UpSampling2x',  [$x->id], \%a) }
sub PadCrop2D     { my ($self, $x, %a)     = @_; $self->_add_node('PadCrop2D',     [$x->id], \%a) }
sub BatchNorm     { my ($self, $x, %a)     = @_; $self->_add_node('BatchNorm',     [$x->id], \%a) }
sub Embedding     { my ($self, $x, %a)     = @_; $self->_add_node('Embedding',     [$x->id], \%a) }
sub LayerNorm     { my ($self, $x, %a)     = @_; $self->_add_node('LayerNorm',     [$x->id], \%a) }
sub Permute       { my ($self, $x, %a)     = @_; $self->_add_node('Permute',       [$x->id], \%a) }
sub RNN           { my ($self, $x, %a)     = @_; $self->_add_node('RNN',           [$x->id], \%a) }
sub AttentionMask { my ($self, $s, $m, %a) = @_; $self->_add_node('AttentionMask', [$s->id, $m->id], \%a) }
sub BatchMatMul   { my ($self, $a, $b, %a) = @_; $self->_add_node('BatchMatMul',   [$a->id, $b->id], \%a) }

# ---- Registro de parámetros ----
sub param {
    my ($self, $name, %spec) = @_;
    $self->{params}{$name} = \%spec;
    return $name;
}

sub has_param {
    my ($self, $name) = @_;
    return exists $self->{params}{$name};
}

# ---- Utilidades ----
sub nodes { $_[0]->{nodes} }

sub summary {
    my ($self) = @_;
    printf "%-3s %-14s %-18s | %s\n", "ID", "Type", "Name", "Attrs";
    print "-" x 70, "\n";
    for my $n (@{ $self->{nodes} }) {
        my $attrs = join ", ", map { "$_=$n->{attrs}{$_}" } sort keys %{ $n->{attrs} };
        printf "%-3d %-14s %-18s | %s\n", $n->{id}, $n->{type}, $n->{name}, $attrs;
    }

    print "\nParams:\n";
    for my $k (sort keys %{ $self->{params} }) {
        my $p = $self->{params}{$k};
        my $shape = $p->{shape} ? "[" . join("x", @{ $p->{shape} }) . "]" : "(infer)";
        printf "  %-18s  role=%-6s  shape=%s  init=%s\n",
            $k, ($p->{role} // 'weight'), $shape, ($p->{init} // 'xavier');
    }
}

# ===========================================
#   Helpers de forma y conteo de parámetros
# ===========================================

sub _shape_of_id {
    my ($self, $id) = @_;
    my ($n) = grep { $_->{id} == $id } @{ $self->{nodes} };
    return $n && $n->{out_shape};
}

sub _tuple2 { my ($a, $b) = @_; [ (defined $a ? $a : 1), (defined $b ? $b : 1) ] }

sub _conv_out_hw {
    my ($H, $W, $KH, $KW, $stride, $pad) = @_;
    my ($sh, $sw) = @{ _tuple2(@$stride) };
    if (!defined $pad || $pad eq 'VALID') {
        return (int(($H - $KH) / $sh) + 1, int(($W - $KW) / $sw) + 1);    # floor((H-K)/s) + 1
    } elsif ($pad eq 'SAME') {
        return (int(($H + $sh - 1) / $sh), int(($W + $sw - 1) / $sw));
    } else {
        my ($t, $l, $b, $r) = @$pad;
        my $Hpad = $H + $t + $b;
        my $Wpad = $W + $l + $r;
        return (int(($Hpad - $KH) / $sh) + 1, int(($Wpad - $KW) / $sw) + 1);
    }
}

sub _deconv_out_hw {
    my ($H, $W, $KH, $KW, $stride, $pad) = @_;
    my ($sh, $sw) = @{ _tuple2(@$stride) };
    if (!defined $pad || $pad eq 'SAME') {
        return (int($H * $sh), int($W * $sw));
    } elsif ($pad eq 'VALID') {
        return (int(($H - 1) * $sh + $KH), int(($W - 1) * $sw + $KW));
    } else {
        my ($t, $l, $b, $r) = @$pad;
        return (int(($H - 1) * $sh - $t - $b + $KH), int(($W - 1) * $sw - $l - $r + $KW));
    }
}

# ---- Inferencia de forma automática ----
sub _infer_out_shapes {
    my ($self) = @_;
    for my $n (@{ $self->{nodes} }) {
        my $ty = $n->{type};
        my $a  = $n->{attrs} || {};
        my $osh;

        if ($ty eq 'Input') {
            $osh = $n->{attrs}{shape} || $n->{out_shape} || die "Input sin shape definido";
        }
        elsif ($ty eq 'Convolution') {
            my ($in_id) = @{ $n->{inputs} };
            my ($N, $H, $W, $C) = @{ $self->_shape_of_id($in_id) || [] };
            my ($KH, $KW) = @{ $a->{kernel} };
            my ($dh, $dw) = @{ $a->{dilate} // [1, 1] };
            ($KH, $KW) = (($KH-1)*$dh + 1, ($KW-1)*$dw + 1);      # kernel efectivo con dilatación
            my $Cout   = $a->{num_filter};
            my $stride = $a->{stride} // [1, 1];
            my $pad    = $a->{pad};
            my ($Ho, $Wo) = _conv_out_hw($H, $W, $KH, $KW, $stride, $pad);
            $osh = [$N, $Ho, $Wo, $Cout];
        }
        elsif ($ty eq 'Deconvolution') {
            my ($in_id) = @{ $n->{inputs} };
            my ($N, $H, $W, $Cin) = @{ $self->_shape_of_id($in_id) || [] };
            my ($KH, $KW) = @{ $a->{kernel} };
            my $Cout   = $a->{num_filter};
            my $stride = $a->{stride} // [2, 2];
            my $pad    = defined $a->{pad} ? $a->{pad} : 'SAME';
            my ($Ho, $Wo) = _deconv_out_hw($H, $W, $KH, $KW, $stride, $pad);
            $osh = [$N, $Ho, $Wo, $Cout];
        }
        elsif ($ty eq 'Pooling') {
            require AI::Telar::Backward;
            my ($in_id) = @{ $n->{inputs} };
            my ($N, $H, $W, $C) = @{ $self->_shape_of_id($in_id) || [] };
            my ($OH, $OW) = AI::Telar::Backward::pool_geom($a->{pad} // 'VALID', $H, $W, @{ $a->{kernel} }, @{ $a->{stride} });
            $osh = [ $N, $OH, $OW, $C ];
        }
        elsif ($ty eq 'UpSampling2x') {                             # vecino más cercano x2
            my ($in_id) = @{ $n->{inputs} };
            my ($N, $H, $W, $C) = @{ $self->_shape_of_id($in_id) || [] };
            $osh = [ $N, 2 * $H, 2 * $W, $C ];
        }
        elsif ($ty eq 'PadCrop2D') {                                # ventana desplazada: [N, OH, OW, C]
            my ($in_id) = @{ $n->{inputs} };
            my ($N, undef, undef, $C) = @{ $self->_shape_of_id($in_id) || [] };
            $osh = [ $N, $a->{OH}, $a->{OW}, $C ];
        }
        elsif ($ty eq 'Reshape') {                                  # forma por muestra [H,W,C]
            my ($in_id) = @{ $n->{inputs} };
            my $N = ($self->_shape_of_id($in_id) || [])->[0];
            $osh = [ $N, @{ $a->{shape} } ];
        }
        elsif ($ty eq 'Embedding') {                                # [N, 1, L, D]
            my ($in_id) = @{ $n->{inputs} };
            my $N = ($self->_shape_of_id($in_id) || [])->[0];
            $osh = [ $N, 1, $a->{length}, $a->{dim} ];
        }
        elsif ($ty eq 'RNN') {                                      # [N,1,L,C] -> [N,1,L,H] o [N,1,1,H]
            my ($in_id) = @{ $n->{inputs} };
            my ($N, undef, $L) = @{ $self->_shape_of_id($in_id) || [] };
            $osh = [ $N, 1, $a->{return_sequences} ? $L : 1, $a->{units} ];
        }
        elsif ($ty eq 'Permute') {                                  # Y.shape[k] = X.shape[perm[k]]
            my ($in_id) = @{ $n->{inputs} };
            my $s = $self->_shape_of_id($in_id) || [];
            $osh = [ map { $s->[$_] } @{ $a->{perm} } ];
        }
        elsif ($ty eq 'BatchMatMul') {                              # [N, h, M, K] x [N, h, K, P] (o B^T) -> [N, h, M, P]
            my ($a_id, $b_id) = @{ $n->{inputs} };
            my ($sa, $sb) = map { $self->_shape_of_id($_) || [] } $a_id, $b_id;
            $osh = [ @{$sa}[0 .. $#$sa - 1], $a->{transpose_b} ? $sb->[-2] : $sb->[-1] ];
        }
        elsif ($ty eq 'AttentionMask') {                            # misma forma que los puntajes
            $osh = [ @{ $self->_shape_of_id($n->{inputs}[0]) || [] } ];
        }
        elsif ($ty eq 'LayerNorm' or $ty eq 'InstanceNorm' or $ty eq 'Activation' or $ty eq 'L2NormCh' or $ty eq 'Dropout' or $ty eq 'BatchNorm') {
            my ($in_id) = @{ $n->{inputs} };
            $osh = [ @{ $self->_shape_of_id($in_id) || [] } ];
        }
        elsif ($ty eq 'ElemwiseAdd') {
            my ($a_id) = @{ $n->{inputs} };
            $osh = [ @{ $self->_shape_of_id($a_id) || [] } ];
        }
        elsif ($ty eq 'Concat' or $ty eq 'ConcatCh') {
            my ($a_id, $b_id) = @{ $n->{inputs} };
            my $sa   = $self->_shape_of_id($a_id) || [];
            my $sb   = $self->_shape_of_id($b_id) || [];
            my $axis = defined $a->{axis} ? $a->{axis} : 3;
            my @out  = @$sa;
            $out[$axis] = ($sa->[$axis] // 0) + ($sb->[$axis] // 0);
            $osh = \@out;
        }

        $n->{out_shape} = $osh if $osh;
    }
}

# ---- Conteo de parámetros ----
sub _param_count_for {
    my ($self, $n) = @_;
    my $ty = $n->{type};
    my $a  = $n->{attrs} || {};

    if ($ty eq 'Convolution') {
        my ($in_id) = @{ $n->{inputs} };
        my $in_sh = $self->_shape_of_id($in_id) || [];
        my $Cin   = $in_sh->[3] // $a->{Cin} // 0;
        my ($KH, $KW) = @{ $a->{kernel} };
        my $Cout = $a->{num_filter} // 0;
        return $KH * $KW * $Cin * $Cout + $Cout;
    }

    if ($ty eq 'Deconvolution') {
        my ($in_id) = @{ $n->{inputs} };
        my $Cin   = ($self->_shape_of_id($in_id) || [])->[3] // 0;
        my ($KH, $KW) = @{ $a->{kernel} };
        my $Cout = $a->{num_filter} // 0;
        return $KH * $KW * $Cin * $Cout + ($a->{no_bias} ? 0 : $Cout);
    }

    if ($ty eq 'InstanceNorm') {
        my ($in_id) = @{ $n->{inputs} };
        my $C = ($self->_shape_of_id($in_id) || [])->[3] // 0;
        return 2 * $C;
    }
    if ($ty eq 'BatchNorm') {                       # gamma, beta + medias móviles (no entrenables)
        my ($in_id) = @{ $n->{inputs} };
        my $C = ($self->_shape_of_id($in_id) || [])->[3] // 0;
        return 4 * $C;
    }

    return 0;
}

# ---- Resumen estilo framework ----
sub summary_pretty {
    my ($self) = @_;
    $self->_infer_out_shapes();

    my $fmt = "%-16s %-14s %-28s %10s\n";
    printf $fmt, "Layer(name)", "Type", "Output shape (N,H,W,C)", "#params";
    print "-" x 74, "\n";

    my $total = 0;
    for my $n (@{ $self->{nodes} }) {
        my $name = $n->{name} // "$n->{type}_$n->{id}";
        my $ty   = $n->{attrs}{display} // $n->{type};
        my $osh  = $n->{out_shape} ? "[" . join("x", @{ $n->{out_shape} }) . "]" : "";
        my $np   = _param_count_for($self, $n);
        $total  += $np;
        printf $fmt, $name, $ty, $osh, $np;
    }

    print "-" x 74, "\n";
    printf "%-16s %-14s %-28s %10d\n", "", "Total", "", $total;
}

# ---- Salidas reales del grafo (nodos sin hijos, excluye Inputs) ----
sub get_output_node_ids {
    my ($self) = @_;

    # Construye mapa padre->hijos usando ids escalares (no símbolos)
    my %children;
    for my $n (@{ $self->{nodes} }) {
        for my $in (@{ $n->{inputs} || [] }) {
            my $pid = ref($in) && ref($in) ne '' ? $in->{id} : $in;  # por si viniera un Symbol
            push @{ $children{$pid} }, $n->{id};
        }
    }

    # Nodos sin hijos y que NO sean Input => salidas del grafo
    my @out_ids = map { $_->{id} }
                  grep { ($_->{type} ne 'Input') && !exists $children{ $_->{id} } }
                  @{ $self->{nodes} };

    # Devuelve lista en contexto lista, o arrayref en escalar
    return wantarray ? @out_ids : \@out_ids;
}

# ---- Obtener un símbolo por id (robusto, sin depender de caches internos) ----
sub get_symbol_by_id {
    my ($self, $id) = @_;
    die "Expected scalar id, got: $id" if ref $id;
    my ($n) = grep { $_->{id} == $id } @{ $self->{nodes} };
    die "No such node id: $id" unless $n;
    return AI::Telar::Symbol->new($self, $id);
}


# ===========================================
#   Clase Symbol (azúcar sintáctico)
# ===========================================
package AI::Telar::Symbol;

sub new { bless { g => $_[1], id => $_[2] }, $_[0] }
sub id  { $_[0]->{id} }

sub Convolution   { my ($s, %a)     = @_; $s->{g}->Convolution($s, %a) }
sub InstanceNorm  { my ($s, %a)     = @_; $s->{g}->InstanceNorm($s, %a) }
sub Activation    { my ($s, %a)     = @_; $s->{g}->Activation($s, %a) }
sub ElemwiseAdd   { my ($s, $b, %a) = @_; $s->{g}->ElemwiseAdd($s, $b, %a) }
sub Concat        { my ($s, $b, %a) = @_; $s->{g}->Concat($s, $b, %a) }
sub ConcatCh      { my ($s, $b, %a) = @_; $s->{g}->ConcatCh($s, $b, %a) }
sub Deconvolution { my ($s, %a)     = @_; $s->{g}->Deconvolution($s, %a) }
sub Reshape       { my ($s, %a)     = @_; $s->{g}->Reshape($s, %a) }
sub Pooling       { my ($s, %a)     = @_; $s->{g}->Pooling($s, %a) }
sub Dropout       { my ($s, %a)     = @_; $s->{g}->Dropout($s, %a) }
sub BatchNorm     { my ($s, %a)     = @_; $s->{g}->BatchNorm($s, %a) }

1;