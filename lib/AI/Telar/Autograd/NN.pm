package AI::Telar::Autograd::NN;
# Capas con parámetros sobre el autograd (paso 3b, 2026-11-22): Linear, Embedding, LayerNorm,
# MultiHeadAttention, TransformerBlock, TransformerEncoder y un clasificador de secuencias.
# Cada capa guarda sus parámetros (Vars hoja) y sus subcapas; parameters() los recorre.
use 5.020;
use strict;
use warnings;
use Carp;
use Exporter 'import';
use AI::Telar::Autograd qw(var param constant embedding);

our @EXPORT_OK = qw(sinusoidal_positions causal_mask);

# Codificación posicional sinusoidal [T, D] (Vaswani et al.), como PDL (D, T)
sub sinusoidal_positions {
    my ($T, $D) = @_;
    require PDL::Lite;
    my $pos = PDL->sequence($T)->dummy(0, $D);                       # (D, T)
    my $i   = PDL->sequence($D);                                     # (D)
    my $k   = $i - ($i % 2);                                         # 2·floor(i/2)
    my $ang = $pos / (10000 ** ($k / $D));
    my $even = ($i % 2) == 0;
    return ($even * $ang->sin + (1 - $even) * $ang->cos)->float;
}

# Máscara causal aditiva [T, T]: 0 en j <= i, -1e9 en j > i (como PDL (T, T))
sub causal_mask {
    my ($T) = @_;
    require PDL::Lite;
    my $j = PDL->sequence($T)->dummy(1, $T);    # columna (clave)
    my $i = PDL->sequence($T)->dummy(0, $T);    # fila (consulta)
    return (($j > $i) * -1e9)->float;
}

# ============================================================================
package AI::Telar::Autograd::NN::Module;
use strict;
use warnings;
use Carp;

sub _init {
    my ($self) = @_;
    $self->{params}   //= {};
    $self->{children} //= {};
    $self->{training} //= 1;
    return $self;
}
sub add_param { my ($s, $n, $v) = @_; $s->{params}{$n} = $v; $v }
sub add_child { my ($s, $n, $m) = @_; $s->{children}{$n} = $m; $m }

sub named_parameters {
    my ($self, $prefix) = @_;
    $prefix = defined $prefix ? "$prefix." : '';
    my @l = map { [ "$prefix$_", $self->{params}{$_} ] } sort keys %{ $self->{params} };
    push @l, $self->{children}{$_}->named_parameters("$prefix$_") for sort keys %{ $self->{children} };
    return @l;
}
sub parameters   { map { $_->[1] } $_[0]->named_parameters }
sub num_params   { my $n = 0; for my $p ($_[0]->parameters) { my $k = 1; $k *= $_ for @{ $p->shape }; $n += $k } $n }
sub train        { my ($s, $on) = @_; $on //= 1; $s->{training} = $on ? 1 : 0; $_->train($on) for values %{ $s->{children} }; $s }
sub eval         { $_[0]->train(0) }
sub training     { $_[0]{training} }

# guardar / cargar parámetros (Storable): { nombre => [forma, bytes f32] }
sub save_params {
    my ($self, $file) = @_;
    require Storable;
    my %h = map { my ($n, $v) = @$_; ($n => [ $v->shape, $v->tensor->to_packed ]) }
            $self->named_parameters;
    Storable::nstore(\%h, $file) or croak "save_params: no se pudo escribir $file";
    return scalar keys %h;
}
sub load_params {
    my ($self, $file) = @_;
    require Storable;
    my $h = Storable::retrieve($file) or croak "load_params: no se pudo leer $file";
    my $n = 0;
    for ($self->named_parameters) {
        my ($name, $v) = @$_;
        my $e = $h->{$name} or croak "load_params: falta '$name' en $file";
        croak "load_params: '$name' tiene forma [@{ $e->[0] }], se esperaba [@{ $v->shape }]"
            unless "@{ $e->[0] }" eq "@{ $v->shape }";
        my $ctx = $v->tensor->{context};
        $v->set_data(AI::Telar::Tensor->from_packed($e->[1], $e->[0], $ctx));
        $n++;
    }
    return $n;
}

# ============================================================================
package AI::Telar::Autograd::NN::Linear;
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use AI::Telar::Autograd qw(param);

sub new {
    my ($class, $in, $out, %o) = @_;
    my $self = bless { in => $in, out => $out }, $class;
    $self->_init;
    $self->add_param(weight => param([$in, $out], init => $o{init} // 'xavier'));
    $self->add_param(bias   => param([$out], init => 'zeros')) unless defined $o{bias} && !$o{bias};
    return $self;
}
sub forward { my ($s, $x) = @_; $x->linear($s->{params}{weight}, $s->{params}{bias}) }

# ============================================================================
package AI::Telar::Autograd::NN::Conv1D;
# Conv1D->new($Cin, $Cout, $K, stride => 1, padding => 'same', dilation => 1, bias => 1, init => 'he')
# forward($x): [B, L, Cin] -> [B, L', Cout]
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use AI::Telar::Autograd qw(param);

sub new {
    my ($class, $in, $out, $K, %o) = @_;
    my $self = bless { stride => $o{stride} // 1, padding => $o{padding} // 'same', dilation => $o{dilation} // 1 }, $class;
    $self->_init;
    $self->add_param(weight => param([$K, $in, $out], init => $o{init} // 'he'));
    $self->add_param(bias   => param([$out], init => 'zeros')) unless defined $o{bias} && !$o{bias};
    return $self;
}
sub forward { my ($s, $x) = @_;
    $x->conv1d($s->{params}{weight}, $s->{params}{bias}, stride => $s->{stride}, padding => $s->{padding}, dilation => $s->{dilation}) }

# ============================================================================
package AI::Telar::Autograd::NN::Embedding;
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use AI::Telar::Autograd qw(param embedding);

sub new {
    my ($class, $V, $D, %o) = @_;
    my $self = bless { V => $V, D => $D }, $class;
    $self->_init;
    $self->add_param(weight => param([$V, $D], init => 'normal', std => $o{std} // 0.02));
    return $self;
}
sub forward { my ($s, $idx) = @_; embedding($s->{params}{weight}, $idx) }

# ============================================================================
package AI::Telar::Autograd::NN::LayerNorm;
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use AI::Telar::Autograd qw(param);

sub new {
    my ($class, $D, %o) = @_;
    my $self = bless { D => $D, eps => $o{eps} // 1e-5 }, $class;
    $self->_init;
    $self->add_param(gamma => param([$D], init => 'ones'));
    $self->add_param(beta  => param([$D], init => 'zeros'));
    return $self;
}
sub forward { my ($s, $x) = @_; $x->layer_norm($s->{params}{gamma}, $s->{params}{beta}, eps => $s->{eps}) }

# ============================================================================
package AI::Telar::Autograd::NN::MultiHeadAttention;
# x [B, T, D] -> [B, T, D].  heads H, dh = D/H.  scores = Q Kᵀ / √dh (+ máscaras), softmax por clave.
#   mask: Var/Tensor/PDL aditiva que se suma a las puntuaciones [B, H, T, T] por broadcast
#         (p. ej. causal [T, T] o de relleno [B, 1, 1, T]).
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use Carp;
use Scalar::Util qw(blessed);
use AI::Telar::Autograd qw(constant);

sub new {
    my ($class, $D, $H, %o) = @_;
    croak "MultiHeadAttention: D=$D no es múltiplo de H=$H" if $D % $H;
    my $self = bless { D => $D, H => $H, dh => $D / $H, causal => $o{causal} ? 1 : 0, p => $o{dropout} // 0 }, $class;
    $self->_init;
    $self->add_child($_ => AI::Telar::Autograd::NN::Linear->new($D, $D)) for qw(q k v o);
    return $self;
}

sub _heads {   # [B, T, D] -> [B, H, T, dh]
    my ($s, $x, $B, $T) = @_;
    return $x->reshape($B, $T, $s->{H}, $s->{dh})->permute(0, 2, 1, 3);
}

sub forward {
    my ($s, $x, %o) = @_;
    my ($B, $T, $D) = @{ $x->shape };
    croak "MultiHeadAttention: entrada [@{ $x->shape }], se esperaba [B, T, $s->{D}]" unless defined $D && $D == $s->{D};
    my $c = $s->{children};
    my $q = $s->_heads($c->{q}->forward($x), $B, $T);
    my $k = $s->_heads($c->{k}->forward($x), $B, $T);
    my $v = $s->_heads($c->{v}->forward($x), $B, $T);
    my $sc = $q->matmul($k, transpose_b => 1)->mul(1 / sqrt($s->{dh}));          # [B, H, T, T]
    if ($s->{causal}) {
        $s->{_cm}{$T} //= constant(AI::Telar::Autograd::NN::causal_mask($T));
        $sc = $sc + $s->{_cm}{$T};
    }
    if (defined(my $m = $o{mask})) {
        $m = constant($m) if blessed($m) && $m->isa('PDL');
        $sc = $sc + $m;
    }
    my $att = $sc->softmax(axis => -1);
    $att = $att->dropout($s->{p}, training => $s->{training}) if $s->{p};
    $s->{last_attention} = $att->tensor if $o{keep_attention};
    my $y = $att->matmul($v)->permute(0, 2, 1, 3)->reshape($B, $T, $D);          # [B, T, D]
    return $c->{o}->forward($y);
}

# ============================================================================
package AI::Telar::Autograd::NN::TransformerBlock;
# Pre-LN: x + Attn(LN(x)); luego x + MLP(LN(x)), MLP = Linear(D, r·D) -> GELU -> Linear(r·D, D)
use parent -norequire, 'AI::Telar::Autograd::NN::Module';

sub new {
    my ($class, $D, $H, %o) = @_;
    my $r = $o{mlp_ratio} // 4;
    my $self = bless { p => $o{dropout} // 0 }, $class;
    $self->_init;
    $self->add_child(ln1  => AI::Telar::Autograd::NN::LayerNorm->new($D));
    $self->add_child(attn => AI::Telar::Autograd::NN::MultiHeadAttention->new($D, $H, causal => $o{causal}, dropout => $o{dropout}));
    $self->add_child(ln2  => AI::Telar::Autograd::NN::LayerNorm->new($D));
    $self->add_child(fc1  => AI::Telar::Autograd::NN::Linear->new($D, $r * $D));
    $self->add_child(fc2  => AI::Telar::Autograd::NN::Linear->new($r * $D, $D));
    return $self;
}
sub forward {
    my ($s, $x, %o) = @_;
    my $c = $s->{children};
    my $a = $c->{attn}->forward($c->{ln1}->forward($x), %o);
    $a = $a->dropout($s->{p}, training => $s->{training}) if $s->{p};
    $x = $x + $a;
    my $h = $c->{fc2}->forward($c->{fc1}->forward($c->{ln2}->forward($x))->gelu);
    $h = $h->dropout($s->{p}, training => $s->{training}) if $s->{p};
    return $x + $h;
}

# ============================================================================
package AI::Telar::Autograd::NN::TransformerEncoder;
# tokens (PDL de enteros (T, B)) -> [B, T, D]: embedding + posiciones + N bloques + LayerNorm final.
#   positions => 'sinusoidal' (fija) | 'learned' (parámetro [max_len, D])
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use Carp;
use AI::Telar::Autograd qw(param constant embedding);

sub new {
    my ($class, %o) = @_;
    my ($V, $D, $H, $L) = @o{qw(vocab dim heads layers)};
    croak "TransformerEncoder: vocab, dim, heads y layers requeridos" unless $V && $D && $H && $L;
    my $self = bless { D => $D, max_len => $o{max_len} // 512, pos => $o{positions} // 'sinusoidal' }, $class;
    $self->_init;
    $self->add_child(tok => AI::Telar::Autograd::NN::Embedding->new($V, $D));
    $self->add_param(pos => param([$self->{max_len}, $D], init => 'normal', std => 0.02)) if $self->{pos} eq 'learned';
    $self->add_child("block$_" => AI::Telar::Autograd::NN::TransformerBlock->new($D, $H,
        causal => $o{causal}, dropout => $o{dropout}, mlp_ratio => $o{mlp_ratio})) for 0 .. $L - 1;
    $self->add_child(ln_f => AI::Telar::Autograd::NN::LayerNorm->new($D));
    $self->{L} = $L;
    return $self;
}
sub forward {
    my ($s, $tokens, %o) = @_;
    my ($T) = $tokens->dims;
    croak "TransformerEncoder: T=$T mayor que max_len=$s->{max_len}" if $T > $s->{max_len};
    my $x = $s->{children}{tok}->forward($tokens);                       # [B, T, D]
    if ($s->{pos} eq 'learned') {
        $x = $x + embedding($s->{params}{pos}, [0 .. $T - 1]);           # primeras T filas, con gradiente
    } else {
        $s->{_pe}{$T} //= constant(AI::Telar::Autograd::NN::sinusoidal_positions($T, $s->{D}));
        $x = $x + $s->{_pe}{$T};
    }
    $x = $s->{children}{"block$_"}->forward($x, %o) for 0 .. $s->{L} - 1;
    return $s->{children}{ln_f}->forward($x);
}

# ============================================================================
package AI::Telar::Autograd::NN::SequenceClassifier;
# TransformerEncoder + media sobre T (o el primer token con pool => 'first') + Linear(D, K) -> logits [B, K]
use parent -norequire, 'AI::Telar::Autograd::NN::Module';
use AI::Telar::Autograd qw(embedding);

sub new {
    my ($class, %o) = @_;
    my $self = bless { pool => $o{pool} // 'mean' }, $class;
    $self->_init;
    $self->add_child(encoder => AI::Telar::Autograd::NN::TransformerEncoder->new(%o));
    $self->add_child(head    => AI::Telar::Autograd::NN::Linear->new($o{dim}, $o{num_classes} // 2));
    return $self;
}
sub forward {
    my ($s, $tokens, %o) = @_;
    my $h = $s->{children}{encoder}->forward($tokens, %o);                # [B, T, D]
    my ($B, $T, $D) = @{ $h->shape };
    my $z = $s->{pool} eq 'first'
        ? embedding($h->reshape($B * $T, $D), [ map { $_ * $T } 0 .. $B - 1 ])   # fila t = 0 de cada secuencia
        : $h->mean(axis => 1);                                            # [B, D]
    return $s->{children}{head}->forward($z);
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Autograd::NN - layers with parameters on top of the autograd: Linear, Conv1D, Embedding,
LayerNorm, MultiHeadAttention, TransformerBlock, TransformerEncoder, SequenceClassifier

=head1 SYNOPSIS

  use AI::Telar::Autograd qw(cross_entropy no_grad);
  use AI::Telar::Autograd::NN;

  my $model = AI::Telar::Autograd::NN::SequenceClassifier->new(
      vocab => 4, dim => 32, heads => 4, layers => 2, num_classes => 2, dropout => 0.1);
  my $opt = AI::Telar::Autograd::Optim->new(params => [ $model->parameters ], type => 'adamw', lr => 3e-3);

  # $tokens: PDL of integers with dims (T, B); @y: class per sequence
  my $loss = cross_entropy($model->forward($tokens), \@y);
  $opt->zero_grad; $loss->backward; $opt->step;

  $model->eval;
  my $p = no_grad { $model->forward($tokens)->softmax };

=head1 DESCRIPTION

Modules hold leaf variables (parameters) and child modules. C<parameters> walks them recursively;
C<train>/C<eval> switch dropout on and off; C<save_params>/C<load_params> store them with Storable.

=over

=item Linear->new($in, $out, bias => 1)

C<forward($x)>: C<[..., in] -> [..., out]>.

=item Conv1D->new($Cin, $Cout, $K, stride => 1, padding => 'same', dilation => 1, bias => 1)

C<forward($x)>: C<[B, L, Cin] -> [B, L', Cout]>; C<padding> also C<'causal'>. See L<AI::Telar::Autograd/conv1d>.

=item Embedding->new($V, $D)

C<forward($indices)>: see L<AI::Telar::Autograd/embedding>.

=item LayerNorm->new($D, eps => 1e-5)

=item MultiHeadAttention->new($D, $H, causal => 0, dropout => 0)

C<forward($x, mask => $additive, keep_attention => 0)> on C<[B, T, D]>. C<mask> is added to the
scores C<[B, H, T, T]> by broadcasting (e.g. a padding mask C<[B, 1, 1, T]> with 0 / -1e9).
With C<keep_attention>, the attention weights are left in C<< $mha->{last_attention} >>.

=item TransformerBlock->new($D, $H, mlp_ratio => 4, dropout => 0, causal => 0)

Pre-LayerNorm block: C<x + Attn(LN(x))>, then C<x + MLP(LN(x))> with GELU.

=item TransformerEncoder->new(vocab, dim, heads, layers, max_len => 512, positions => 'sinusoidal'|'learned', causal, dropout, mlp_ratio)

C<forward($tokens)>: tokens are a PDL of integers with dims C<(T, B)>; returns C<[B, T, D]>.

=item SequenceClassifier->new(%encoder_options, num_classes => 2, pool => 'mean')

C<forward($tokens)>: logits C<[B, K]>.

=back

=head1 FUNCTIONS

C<sinusoidal_positions($T, $D)> (PDL C<(D, T)>), C<causal_mask($T)> (PDL C<(T, T)>, 0 / -1e9).

=cut
