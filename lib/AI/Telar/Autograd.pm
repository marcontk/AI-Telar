package AI::Telar::Autograd;
# Autograd dinámico (estilo PyTorch) sobre AI::Telar::Tensor (paso 2, 2026-11-22).
# Cada operación sobre una variable que requiere gradiente guarda sus entradas y una función de
# backward; ->backward recorre el grafo en orden topológico inverso y acumula los gradientes.
# Las operaciones usan las primitivas en GPU del Tensor (broadcast, reducciones, matmul por lotes,
# convolución y pooling con sus kernels de backward).
use 5.020;
use strict;
use warnings;
use Carp;
use Scalar::Util qw(blessed refaddr);
use Exporter 'import';
use AI::Telar::Tensor;

our @EXPORT_OK = qw(var param constant no_grad mse cross_entropy embedding);
our %EXPORT_TAGS = (all => \@EXPORT_OK);

our $ENABLED = 1;   # no_grad lo apaga localmente
my $TC = 'AI::Telar::Tensor';

sub _ctx { require AI::Telar; AI::Telar->context }

# PDL <-> Tensor con la convención de memoria de PDL: dims de PDL = forma del tensor invertida
sub _pdl_to_tensor {
    my ($p, $ctx) = @_;
    my $f = $p->float->sever;
    return $TC->from_pdl_packed($f, $ctx // _ctx(), [ reverse $f->dims ]);
}

sub _scalar_tensor {
    my ($s, $ctx) = @_;
    return $TC->scalar_tensor($s, $ctx // _ctx());
}

sub var {
    my ($x, %o) = @_;
    my $rg = exists $o{requires_grad} ? ($o{requires_grad} ? 1 : 0) : 1;
    my $t = blessed($x) && $x->isa($TC)  ? $x
          : blessed($x) && $x->isa('PDL') ? _pdl_to_tensor($x, $o{context})
          : !ref $x                       ? _scalar_tensor($x, $o{context})
          : croak "var: se espera un Tensor, un PDL o un número";
    return AI::Telar::Autograd::Var->_leaf($t, $rg, $o{name});
}

sub constant { my ($x, %o) = @_; var($x, %o, requires_grad => 0) }

# param([forma], init => 'xavier'|'he'|'normal'|'zeros'|'ones', std => 0.02, fan_in =>, fan_out =>)
sub param {
    my ($shape, %o) = @_;
    require PDL::Lite;
    my @s    = @$shape;
    my $init = $o{init} // 'xavier';
    my $fi   = $o{fan_in}  // (@s >= 2 ? _prod(@s[0 .. $#s - 1]) : $s[0]);
    my $fo   = $o{fan_out} // $s[-1];
    my $p;
    if    ($init eq 'zeros') { $p = PDL->zeroes(reverse @s) }
    elsif ($init eq 'ones')  { $p = PDL->zeroes(reverse @s) + 1 }
    else {
        my $std = $init eq 'normal' ? ($o{std} // 0.02)
                : $init eq 'he'     ? sqrt(2 / $fi)
                :                     sqrt(2 / ($fi + $fo));   # xavier (Glorot normal)
        $p = PDL::Primitive::grandom(reverse @s) * $std;
    }
    return var($p, name => $o{name}, context => $o{context});
}
sub _prod { my $n = 1; $n *= $_ for @_; $n }

sub no_grad(&) { my ($code) = @_; local $ENABLED = 0; return $code->() }

# --------- pérdidas ---------
sub mse {
    my ($pred, $target) = @_;
    my $d = $pred - $target;
    return ($d * $d)->mean;
}

# cross_entropy(logits [N,K], etiquetas): etiquetas = arrayref o PDL de enteros 0..K-1, o un Var/Tensor
# one-hot [N,K]. Media sobre N.
sub cross_entropy {
    my ($logits, $labels) = @_;
    my ($N, $K) = @{ $logits->shape }[-2, -1];
    croak "cross_entropy: se esperan logits [N,K]" unless @{ $logits->shape } == 2;
    my $oh;
    if (blessed($labels) && ($labels->isa('AI::Telar::Autograd::Var') || $labels->isa($TC))) {
        $oh = $labels;
    } else {
        require PDL::Lite;
        my @y = blessed($labels) && $labels->isa('PDL') ? $labels->list : @$labels;
        croak "cross_entropy: ".scalar(@y)." etiquetas para N=$N" unless @y == $N;
        my $p = PDL->zeroes($K, $N);
        for my $i (0 .. $N - 1) {
            croak "cross_entropy: etiqueta $y[$i] fuera de 0..".($K-1) if $y[$i] < 0 || $y[$i] >= $K;
            PDL::Core::set($p, $y[$i], $i, 1);
        }
        $oh = _pdl_to_tensor($p, $logits->tensor->{context});
    }
    return ($logits->log_softmax(axis => -1) * $oh)->sum->mul(-1 / $N);
}

# embedding($W [V, D], índices): índices = arrayref plano, o PDL de enteros con cualquier forma
# (dims de PDL invertidas: un PDL (T, B) da [B, T, D]). Backward: suma por índice en GPU.
sub embedding {
    my ($W, $idx) = @_;
    my ($V, $D) = @{ $W->shape };
    croak "embedding: tabla [V, D] requerida" unless @{ $W->shape } == 2;
    my @ishape = (blessed($idx) && $idx->isa('PDL')) ? (reverse $idx->dims) : (scalar @$idx);
    my ($ip, $n) = AI::Telar::Backend::Native::Tensor::_idx_packed($idx, $V, 'embedding');   # sin lista de Perl
    my $Wt = $W->tensor;
    my $y  = $Wt->gather_rows($ip)->view_as([ @ishape, $D ]);
    return AI::Telar::Autograd::Var::_node('embedding', $y, [$W], sub {
        ($_[0]->view_as([ $n, $D ])->scatter_rows($V, $ip));
    });
}

# ============================================================================
package AI::Telar::Autograd::Var;
use strict;
use warnings;
use Carp;
use Scalar::Util qw(blessed refaddr);

my $TCV = 'AI::Telar::Tensor';

use overload
    '+'   => sub { $_[0]->add($_[1]) },
    '-'   => sub { $_[2] ? $_[0]->_lift($_[1])->sub($_[0]) : $_[0]->sub($_[1]) },
    '*'   => sub { $_[0]->mul($_[1]) },
    '/'   => sub { $_[2] ? $_[0]->_lift($_[1])->div($_[0]) : $_[0]->div($_[1]) },
    '**'  => sub { croak "Var ** : solo exponente numérico" if $_[2] || ref $_[1]; $_[0]->pow($_[1]) },
    'neg' => sub { $_[0]->neg },
    'bool' => sub { 1 },
    '""'  => sub { my $s = $_[0]{t}->shape; 'Var[' . join(',', @$s) . ']' . ($_[0]{requires_grad} ? ' rg' : '') };

sub _leaf {
    my ($class, $t, $rg, $name) = @_;
    return bless { t => $t, requires_grad => $rg ? 1 : 0, grad => undef, name => $name, op => 'leaf' }, $class;
}

# nodo resultado: guarda la cinta solo si alguna entrada requiere gradiente y no estamos en no_grad
our %NODES;   # diagnóstico: operaciones creadas por tipo (ver tools/prof_autograd.pl)
sub _node {
    my ($op, $t, $inputs, $bwd) = @_;
    $NODES{$op}++;
    my $rg = $AI::Telar::Autograd::ENABLED && grep { $_->{requires_grad} } @$inputs;
    my $v = bless { t => $t, requires_grad => $rg ? 1 : 0, grad => undef, op => $op }, __PACKAGE__;
    if ($rg) { $v->{inputs} = $inputs; $v->{bwd} = $bwd }
    return $v;
}

sub _lift {   # número o Tensor -> Var constante en el mismo contexto
    my ($self, $x) = @_;
    return $x if blessed($x) && $x->isa(__PACKAGE__);
    return __PACKAGE__->_leaf($x, 0) if blessed($x) && $x->isa($TCV);
    croak "autograd: operando no soportado ($x)" if ref $x;
    return __PACKAGE__->_leaf(AI::Telar::Autograd::_scalar_tensor($x, $self->{t}{context}), 0);
}

# --------- acceso ---------
sub tensor        { $_[0]{t} }
sub shape         { [ @{ $_[0]{t}->shape } ] }
sub requires_grad { $_[0]{requires_grad} }
sub name          { $_[0]{name} }
sub is_leaf       { !$_[0]{bwd} }
sub grad          { $_[0]{grad} }                               # Tensor o undef
sub zero_grad     { $_[0]{grad} = undef; $_[0] }
sub detach        { __PACKAGE__->_leaf($_[0]{t}, 0) }
sub retain_grad   { $_[0]{retain} = 1; $_[0] }

sub pdl {   # PDL con dims invertidas (memoria de PDL)
    my ($self, $t) = @_;
    $t //= $self->{t};
    require PDL::Lite;
    my $p = PDL->zeroes(reverse @{ $t->shape })->float;
    ${ $p->get_dataref } = $t->to_packed;
    $p->upd_data;
    return $p;
}
sub grad_pdl { my ($self) = @_; $self->{grad} ? $self->pdl($self->{grad}) : undef }

sub item {
    my ($self) = @_;
    my $n = 1; $n *= $_ for @{ $self->{t}->shape };
    croak "item: el tensor tiene $n elementos" unless $n == 1;
    return unpack('f', $self->{t}->to_packed);
}

sub set_data {   # reemplaza el valor de una hoja (optimizadores)
    my ($self, $t) = @_;
    croak "set_data: solo en hojas" unless $self->is_leaf;
    croak "set_data: forma [@{ $t->shape }] distinta de [@{ $self->{t}->shape }]"
        unless "@{ $t->shape }" eq "@{ $self->{t}->shape }";
    $self->{t} = $t;
    return $self;
}

# --------- backward ---------
sub backward {
    my ($self, $g, %o) = @_;
    croak "backward: la variable no requiere gradiente" unless $self->{requires_grad};
    if (!defined $g) {
        my $n = 1; $n *= $_ for @{ $self->{t}->shape };
        croak "backward: salida no escalar ($n elementos); pasa el gradiente" unless $n == 1;
        $g = AI::Telar::Autograd::_scalar_tensor(1, $self->{t}{context})->view_as($self->{t}->shape);
    }
    $g = $g->{t} if blessed($g) && $g->isa(__PACKAGE__);

    # orden topológico (DFS iterativo: grafos profundos sin recursión)
    my (@order, %seen);
    $seen{ refaddr $self } = 1;
    my @stack = ([$self, 0]);
    while (@stack) {
        my $fr = $stack[-1];
        my $ins = $fr->[0]{inputs} || [];
        if ($fr->[1] < @$ins) {
            my $c = $ins->[ $fr->[1]++ ];
            next unless $c->{requires_grad} && !$seen{ refaddr $c }++;
            push @stack, [$c, 0];
        } else {
            push @order, pop(@stack)->[0];
        }
    }

    my %G = (refaddr($self) => $g);
    for my $v (reverse @order) {
        my $gv = delete $G{ refaddr $v } or next;
        if (!$v->{bwd} || $v->{retain}) {
            $v->{grad} = defined $v->{grad} ? $v->{grad}->add($gv) : $gv;
            next unless $v->{bwd};
        }
        my @gi = $v->{bwd}->($gv);
        my $ins = $v->{inputs};
        for my $i (0 .. $#$ins) {
            my $c = $ins->[$i];
            next unless $c->{requires_grad} && defined $gi[$i];
            my $d = $gi[$i];
            my $cs = $c->{t}->shape;
            $d = $d->sum_to($cs) if "@{ $d->shape }" ne "@$cs";     # broadcast: vuelve a la forma de la entrada
            my $k = refaddr $c;
            $G{$k} = exists $G{$k} ? $G{$k}->add($d) : $d;
        }
    }
    unless ($o{retain_graph}) {
        for my $v (@order) { delete @$v{qw(inputs bwd)} if $v->{bwd} }
    }
    return;
}

# --------- utilidades internas ---------
sub _expand {   # gradiente [.., 1, ..] (keepdims) -> forma completa
    my ($t, $shape, $ctx) = @_;
    return $t if "@{ $t->shape }" eq "@$shape";
    return $TCV->zeros([@$shape], $ctx)->add($t);
}
sub _keep_shape {   # forma con los ejes reducidos en 1
    my ($shape, $axes) = @_;
    my %r = map { $_ => 1 } @$axes;
    return [ map { $r{$_} ? 1 : $shape->[$_] } 0 .. $#$shape ];
}
sub _num { !ref $_[0] }

# --------- binarios con broadcast ---------
sub add {
    my ($a, $b) = @_; $b = $a->_lift($b);
    _node('add', $a->{t}->add($b->{t}), [$a, $b], sub { ($_[0], $_[0]) });
}
sub sub {
    my ($a, $b) = @_; $b = $a->_lift($b);
    _node('sub', $a->{t}->sub($b->{t}), [$a, $b], sub { ($_[0], $_[0]->neg) });
}
sub mul {
    my ($a, $b) = @_; $b = $a->_lift($b);
    my ($ta, $tb) = ($a->{t}, $b->{t});
    _node('mul', $ta->mul($tb), [$a, $b], sub { my $g = shift; ($g->mul($tb), $g->mul($ta)) });
}
sub div {
    my ($a, $b) = @_; $b = $a->_lift($b);
    my ($ta, $tb) = ($a->{t}, $b->{t});
    my $y = $ta->div($tb);
    _node('div', $y, [$a, $b], sub { my $g = shift; my $ga = $g->div($tb); ($ga, $ga->mul($y)->neg) });
}
sub maximum {
    my ($a, $b) = @_; $b = $a->_lift($b);
    my ($ta, $tb) = ($a->{t}, $b->{t});
    my $m = $ta->gt($tb);   # 1 donde gana a (empates: b)
    _node('maximum', $ta->maximum($tb), [$a, $b], sub { my $g = shift; my $ga = $g->mul($m); ($ga, $g->sub($ga)) });
}
sub pow {
    my ($a, $p) = @_;
    croak "pow: exponente numérico" unless _num($p);
    my $ta = $a->{t};
    _node('pow', $ta->pow($p), [$a], sub { ($_[0]->mul($ta->pow($p - 1))->mul($p)) });
}

# --------- unarios ---------
sub neg     { my ($a) = @_; _node('neg', $a->{t}->neg, [$a], sub { ($_[0]->neg) }) }
sub exp     { my ($a) = @_; my $y = $a->{t}->exp;     _node('exp', $y, [$a], sub { ($_[0]->mul($y)) }) }
sub log     { my ($a) = @_; my $x = $a->{t};          _node('log', $x->log, [$a], sub { ($_[0]->div($x)) }) }
sub sqrt    { my ($a) = @_; my $y = $a->{t}->sqrt;    _node('sqrt', $y, [$a], sub { ($_[0]->div($y)->mul(0.5)) }) }
sub square  { my ($a) = @_; my $x = $a->{t};          _node('square', $x->square, [$a], sub { ($_[0]->mul($x)->mul(2)) }) }
sub abs     { my ($a) = @_; my $x = $a->{t};          _node('abs', $x->abs, [$a], sub { ($_[0]->mul($x->sign)) }) }
sub sin     { my ($a) = @_; my $x = $a->{t};          _node('sin', $x->sin, [$a], sub { ($_[0]->mul($x->cos)) }) }
sub cos     { my ($a) = @_; my $x = $a->{t};          _node('cos', $x->cos, [$a], sub { ($_[0]->mul($x->sin)->neg) }) }
sub tanh    { my ($a) = @_; my $y = $a->{t}->tanh;    _node('tanh', $y, [$a], sub { my $g = shift; ($g->sub($g->mul($y)->mul($y))) }) }
sub sigmoid { my ($a) = @_; my $y = $a->{t}->sigmoid; _node('sigmoid', $y, [$a], sub { my $g = shift; my $gy = $g->mul($y); ($gy->sub($gy->mul($y))) }) }
sub relu    { my ($a) = @_; my $x = $a->{t};          _node('relu', $x->relu, [$a], sub { ($_[0]->mul($x->gt(0))) }) }
sub leaky_relu {
    my ($a, $al) = @_; $al //= 0.01;
    my $x = $a->{t};
    _node('leaky_relu', $x->leaky_relu($al), [$a], sub { ($_[0]->mul($x->gt(0)->mul(1 - $al)->add($al))) });
}
sub gelu {   # aproximación tanh; d/dx = 0.5(1+t) + 0.5 x (1-t²) c (1 + 3·0.044715 x²)
    my ($a) = @_;
    my $x = $a->{t};
    _node('gelu', $x->gelu, [$a], sub {
        my $g = shift;
        my $c  = 0.7978845608;
        my $x2 = $x->square;
        my $t  = $x->add($x2->mul($x)->mul(0.044715))->mul($c)->tanh;
        my $d  = $t->add(1)->mul(0.5)
                 ->add($x->mul(0.5)->mul($t->square->neg->add(1))->mul($x2->mul(3 * 0.044715)->add(1))->mul($c));
        ($g->mul($d));
    });
}

# --------- reducciones ---------
sub _red {
    my ($a, $name, %o) = @_;
    my $x  = $a->{t};
    my @ax = $x->_norm_axes($o{axis} // $o{axes});
    my $keep = $o{keepdims} ? 1 : 0;
    my $y  = $x->_reduce($name, axis => [@ax], keepdims => $keep);
    my $xs = $x->shape;
    my $ks = _keep_shape($xs, \@ax);
    my $n  = 1; $n *= $xs->[$_] for @ax;
    my $ctx = $x->{context};
    my $bwd =
        $name eq 'sum'  ? sub { (_expand($_[0]->view_as($ks), $xs, $ctx)) }
      : $name eq 'mean' ? sub { (_expand($_[0]->view_as($ks)->mul(1 / $n), $xs, $ctx)) }
      :                   sub { my $yk = $y->view_as($ks);               # max/min: al (los) elemento(s) que gana(n)
                                ($x->eq($yk)->mul($_[0]->view_as($ks))) };
    _node($name, $y, [$a], $bwd);
}
sub sum  { my ($a, %o) = @_; $a->_red('sum',  %o) }
sub mean { my ($a, %o) = @_; $a->_red('mean', %o) }
sub max  { my ($a, %o) = @_; $a->_red('max',  %o) }
sub min  { my ($a, %o) = @_; $a->_red('min',  %o) }

sub softmax {
    my ($a, %o) = @_;
    my $ax = $o{axis} // -1;
    my $x = $a->{t};
    my $e = $x->sub($x->reduce_max(axis => $ax, keepdims => 1))->exp;
    my $y = $e->div($e->reduce_sum(axis => $ax, keepdims => 1));
    _node('softmax', $y, [$a], sub {
        my $g = shift;
        ($y->mul($g->sub($g->mul($y)->reduce_sum(axis => $ax, keepdims => 1))));
    });
}
sub log_softmax {
    my ($a, %o) = @_;
    my $ax = $o{axis} // -1;
    my $x = $a->{t};
    my $z = $x->sub($x->reduce_max(axis => $ax, keepdims => 1));
    my $y = $z->sub($z->exp->reduce_sum(axis => $ax, keepdims => 1)->log);
    _node('log_softmax', $y, [$a], sub {
        my $g = shift;
        ($g->sub($y->exp->mul($g->reduce_sum(axis => $ax, keepdims => 1))));
    });
}

# --------- normalización y regularización ---------
# layer_norm($gamma, $beta, eps => 1e-5) sobre el último eje; gamma/beta [D] opcionales (undef)
sub layer_norm {
    my ($a, $g, $b, %o) = @_;
    my $x = $a->{t};
    my ($gt, $bt) = (defined $g ? $g->{t} : undef, defined $b ? $b->{t} : undef);
    croak "layer_norm: gamma y beta van juntos" if defined($gt) != defined($bt);
    my ($y, $mu, $ri) = $x->layer_norm((defined $gt ? (gamma => $gt, beta => $bt) : ()), eps => $o{eps} // 1e-5);
    my @in = ($a, (defined $g ? ($g, $b) : ()));
    _node('layer_norm', $y, \@in, sub {
        my $d = shift;
        my $dx = $a->{requires_grad} ? $x->layer_norm_backward($d, $gt, $mu, $ri) : undef;
        return ($dx) unless defined $g;
        my $xs = $x->shape;
        my $D  = $xs->[-1];
        my $rows = $mu->shape->[0];
        my $h  = $x->view_as([ $rows, $D ])->sub($mu->view_as([ $rows, 1 ]))->mul($ri->view_as([ $rows, 1 ]));
        my $d2 = $d->view_as([ $rows, $D ]);
        return ($dx,
                ($g->{requires_grad} ? $d2->mul($h)->reduce_sum(axis => 0) : undef),
                ($b->{requires_grad} ? $d2->reduce_sum(axis => 0) : undef));
    });
}

# dropout($p, training => 1, seed => ...): en entrenamiento apaga con probabilidad p y escala por 1/(1-p);
# fuera de entrenamiento (o p = 0) es la identidad. El backward usa la misma máscara (misma semilla).
my $DROP_SEED = 0x9E3779B9;
sub dropout {
    my ($a, $p, %o) = @_;
    return $a unless $p && ($o{training} // 1);
    croak "dropout: p debe estar en [0, 1)" if $p < 0 || $p >= 1;
    my $seed = $o{seed} // ($DROP_SEED = ($DROP_SEED * 1103515245 + 12345) & 0x7FFFFFFF);
    _node('dropout', $a->{t}->dropout($p, $seed), [$a], sub { ($_[0]->dropout($p, $seed)) });
}

# --------- forma ---------
sub reshape {
    my ($a, @s) = @_;
    @s = @{ $s[0] } if @s == 1 && ref $s[0];
    my $x  = $a->{t};
    my $xs = $x->shape;
    my $n  = 1; $n *= $_ for @$xs;
    my @neg = grep { $s[$_] == -1 } 0 .. $#s;
    croak "reshape: más de un -1" if @neg > 1;
    if (@neg) { my $k = 1; $k *= $_ for grep { $_ != -1 } @s; $s[ $neg[0] ] = $k ? $n / $k : 0 }
    my $m = 1; $m *= $_ for @s;
    croak "reshape: [@$xs] ($n) no cabe en [@s] ($m)" unless $m == $n;
    _node('reshape', $x->view_as([@s]), [$a], sub { ($_[0]->view_as($xs)) });
}
sub permute {
    my ($a, @p) = @_;
    @p = @{ $p[0] } if @p == 1 && ref $p[0];
    my $nd = @{ $a->{t}->shape };
    @p = map { $_ < 0 ? $_ + $nd : $_ } @p;
    my @inv; $inv[ $p[$_] ] = $_ for 0 .. $#p;
    _node('permute', $a->{t}->permute(@p), [$a], sub { ($_[0]->permute(@inv)) });
}
sub transpose {   # sin ejes: intercambia los dos últimos (como .mT)
    my ($a, $i, $j) = @_;
    my $nd = @{ $a->{t}->shape };
    ($i, $j) = ($nd - 2, $nd - 1) unless defined $i;
    $_ = $_ < 0 ? $_ + $nd : $_ for $i, $j;
    my @p = 0 .. $nd - 1; @p[$i, $j] = @p[$j, $i];
    return $a->permute(@p);
}

# --------- matmul (dA = dY·op(B)ᵀ, dB = op(A)ᵀ·dY, ajustados por las transpuestas) ---------
sub matmul {
    my ($a, $b, %o) = @_;
    $b = $a->_lift($b);
    my ($ta, $tb) = ($o{transpose_a} ? 1 : 0, $o{transpose_b} ? 1 : 0);
    my ($A, $B) = ($a->{t}, $b->{t});
    my $y = $A->matmul($B, transpose_a => $ta, transpose_b => $tb);
    _node('matmul', $y, [$a, $b], sub {
        my $g = shift;
        my ($ga, $gb);
        if ($a->{requires_grad}) {
            $ga = $ta ? $B->matmul($g, transpose_a => $tb, transpose_b => 1)
                      : $g->matmul($B, transpose_b => $tb ? 0 : 1);
        }
        if ($b->{requires_grad}) {
            my ($A2, $g2) = ($A, $g);
            my ($ra, $rb) = (scalar @{ $A->shape }, scalar @{ $B->shape });
            if ($rb == 2 && $ra > 2 && !$ta) {           # lineal [..,T,K]x[K,N]: aplana el lote
                my $K = $A->shape->[-1]; my $N = $g->shape->[-1];
                $A2 = $A->view_as([ _numel($A) / $K, $K ]);
                $g2 = $g->view_as([ _numel($g) / $N, $N ]);
            }
            $gb = $tb ? $g2->matmul($A2, transpose_a => 1, transpose_b => $ta)
                      : $A2->matmul($g2, transpose_a => $ta ? 0 : 1);
        }
        ($ga, $gb);
    });
}
sub _numel { my $n = 1; $n *= $_ for @{ $_[0]->shape }; $n }

# capa lineal: x [.., K] · W [K, N] (+ b [N])
sub linear {
    my ($x, $W, $b) = @_;
    my $y = $x->matmul($W);
    return defined $b ? $y->add($b) : $y;
}

# --------- convolución y pooling (NHWC; pesos HWIO) ---------
sub conv2d {
    my ($a, $w, $bias, %o) = @_;
    my %so = (stride => $o{stride} // [1, 1], padding => $o{padding} // 'VALID', dilation => $o{dilation} // [1, 1]);
    my ($X, $W) = ($a->{t}, $w->{t});
    my $y = $X->conv2d($W, %so, (defined $bias ? (bias => $bias->{t}) : ()));
    my @in = ($a, $w, (defined $bias ? ($bias) : ()));
    _node('conv2d', $y, \@in, sub {
        my $g = shift;
        (($a->{requires_grad} ? $X->conv2d_backward_dx($W, $g, %so) : undef),
         ($w->{requires_grad} ? $X->conv2d_backward_dw($W, $g, %so) : undef),
         (defined $bias ? ($bias->{requires_grad} ? $g->reduce_channels : undef) : ()));
    });
}
# conv1d sobre secuencias [B, L, C] con pesos [K, Cin, Cout] (como Keras); por dentro conv2d con kernel [1, K].
# padding 'VALID' | 'SAME' | 'CAUSAL' (relleno solo a la izquierda, (K-1)·dilation: la salida t ve entradas <= t)
sub conv1d {
    my ($a, $w, $bias, %o) = @_;
    my ($B, $L, $C) = @{ $a->shape };
    my ($K, $Ci, $Co) = @{ $w->shape };
    croak "conv1d: se espera x [B, L, C] y W [K, Cin, Cout]" unless @{ $a->shape } == 3 && @{ $w->shape } == 3;
    croak "conv1d: Cin de W ($Ci) != C de x ($C)" unless $Ci == $C;
    my ($s, $d) = ($o{stride} // 1, $o{dilation} // 1);
    my $p = uc($o{padding} // 'VALID');
    croak "conv1d: padding '$p' (VALID | SAME | CAUSAL)" unless $p =~ /^(VALID|SAME|CAUSAL)$/;
    my $pad = $p eq 'CAUSAL' ? [ 0, ($K - 1) * $d, 0, 0 ] : $p;
    my $y = $a->reshape($B, 1, $L, $C)->conv2d($w->reshape(1, $K, $Ci, $Co), $bias,
                                                stride => [ 1, $s ], padding => $pad, dilation => [ 1, $d ]);
    my (undef, undef, $Lo) = @{ $y->shape };
    return $y->reshape($B, $Lo, $Co);
}
# pool1d sobre [B, L, C]: mode 'max' | 'avg', kernel => 2, stride => kernel, padding => 'VALID' | 'SAME'
sub pool1d {
    my ($a, %o) = @_;
    my ($B, $L, $C) = @{ $a->shape };
    croak "pool1d: se espera x [B, L, C]" unless @{ $a->shape } == 3;
    my $k = $o{kernel} // 2;
    my $y = $a->reshape($B, 1, $L, $C)->pool2d(mode => $o{mode} // 'max', kernel => [ 1, $k ], stride => [ 1, $o{stride} // $k ],
                                               padding => $o{padding} // 'VALID', count_include_pad => $o{count_include_pad} // 0);
    my (undef, undef, $Lo) = @{ $y->shape };
    return $y->reshape($B, $Lo, $C);
}
sub pool2d {
    my ($a, %o) = @_;
    my $X = $a->{t};
    my %po = (mode => $o{mode} // 'max', kernel => $o{kernel} // [2, 2], stride => $o{stride} // $o{kernel} // [2, 2],
              padding => $o{padding} // 'VALID', count_include_pad => $o{count_include_pad} // 0);
    _node('pool2d', $X->pool2d(%po), [$a], sub { ($X->pool2d_backward($_[0], %po)) });
}

# ============================================================================
package AI::Telar::Autograd::Optim;
# Optimizadores sobre Vars hoja: SGD (con momentum) y Adam/AdamW. Todo con operaciones de Tensor en GPU.
use strict;
use warnings;
use Carp;
use Scalar::Util qw(refaddr);

sub new {
    my ($class, %o) = @_;
    my $params = $o{params} or croak "Optim: params => [vars] requerido";
    my $type = lc($o{type} // 'adam');
    croak "Optim: tipo '$type' desconocido (sgd, adam, adamw)" unless $type =~ /^(sgd|adam|adamw)$/;
    return bless { params => [@$params], type => $type, lr => $o{lr} // 1e-3, momentum => $o{momentum} // 0,
                   b1 => $o{beta1} // 0.9, b2 => $o{beta2} // 0.999, eps => $o{eps} // 1e-8,
                   wd => $o{weight_decay} // ($type eq 'adamw' ? 0.01 : 0), st => {}, t => {} }, $class;
}
sub lr        { my ($s, $v) = @_; $s->{lr} = $v if defined $v; $s->{lr} }
sub zero_grad { $_->zero_grad for @{ $_[0]{params} }; $_[0] }

# Paso fusionado: todos los parámetros con gradiente en un solo envío a la GPU (kernel optim_step).
# Si la GPU no está disponible, _step_ops hace lo mismo con operaciones de Tensor.
my %MODE = (sgd => 0, adam => 1, adamw => 2);
sub step {
    my ($self) = @_;
    my ($lr, $b1, $b2, $eps, $wd) = @$self{qw(lr b1 b2 eps wd)};
    my @p = grep { defined $_->grad } @{ $self->{params} };
    return $self unless @p;
    my (@w, @g, @m, @v, @c1, @c2);
    my $sgd = $self->{type} eq 'sgd';
    for my $p (@p) {
        my $k = refaddr $p;
        my $s = $self->{st}{$k} //= {};
        my $t = $p->tensor;
        $s->{fm} //= AI::Telar::Tensor->zeros($t->shape, $t->{context});
        $s->{fv} //= AI::Telar::Tensor->zeros($t->shape, $t->{context});
        my $n = ++$self->{t}{$k};
        push @w, $t; push @g, $p->grad;
        push @m, $s->{fm}; push @v, $s->{fv};
        push @c1, $sgd ? 1 : 1 / (1 - $b1 ** $n);
        push @c2, $sgd ? 1 : 1 / (1 - $b2 ** $n);
    }
    my @r = AI::Telar::Tensor->optim_step_multi(\@w, \@g, \@m, \@v, \@c1, \@c2, $MODE{ $self->{type} },
                                                     $lr, $b1, $b2, $eps, $wd, $self->{momentum} // 0);
    unless (@r == 3 * @p) {                              # sin GPU: deshace el contador y usa operaciones
        $self->{t}{ refaddr $_ }-- for @p;
        return $self->_step_ops;
    }
    for my $i (0 .. $#p) {                               # @r = (w'…, m'…, v'…), ya como Tensors
        my $s = $self->{st}{ refaddr $p[$i] };
        $p[$i]->set_data($r[$i]);
        $s->{fm} = $r[@p + $i];
        $s->{fv} = $r[2 * @p + $i];
    }
    return $self;
}

sub _step_ops {
    my ($self) = @_;
    my ($lr, $b1, $b2, $eps, $wd) = @$self{qw(lr b1 b2 eps wd)};
    for my $p (@{ $self->{params} }) {
        my $g = $p->grad or next;
        my $w = $p->tensor;
        my $k = refaddr $p;
        if ($self->{type} eq 'sgd') {
            $g = $g->add($w->mul($wd)) if $wd;
            if ($self->{momentum}) {
                my $v = $self->{ops}{$k};
                $v = $self->{ops}{$k} = defined $v ? $v->mul($self->{momentum})->add($g) : $g;
                $g = $v;
            }
            $p->set_data($w->sub($g->mul($lr)));
            next;
        }
        $g = $g->add($w->mul($wd)) if $wd && $self->{type} eq 'adam';     # L2 clásico
        my $s = $self->{ops}{$k} //= {};
        my $t = ++$self->{t}{$k};
        $s->{m} = defined $s->{m} ? $s->{m}->mul($b1)->add($g->mul(1 - $b1)) : $g->mul(1 - $b1);
        $s->{v} = defined $s->{v} ? $s->{v}->mul($b2)->add($g->square->mul(1 - $b2)) : $g->square->mul(1 - $b2);
        my $mh = $s->{m}->mul(1 / (1 - $b1 ** $t));
        my $vh = $s->{v}->mul(1 / (1 - $b2 ** $t));
        my $upd = $mh->div($vh->sqrt->add($eps))->mul($lr);
        $upd = $upd->add($w->mul($lr * $wd)) if $wd && $self->{type} eq 'adamw';   # decaimiento desacoplado
        $p->set_data($w->sub($upd));
    }
    return $self;
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Autograd - dynamic (define-by-run) automatic differentiation for Telar tensors

=head1 SYNOPSIS

  use AI::Telar::Autograd qw(var param no_grad cross_entropy);

  my $W1 = param([4, 16]);              my $b1 = param([16], init => 'zeros');
  my $W2 = param([16, 3]);              my $b2 = param([3],  init => 'zeros');
  my $opt = AI::Telar::Autograd::Optim->new(params => [$W1, $b1, $W2, $b2], type => 'adam', lr => 1e-2);

  for my $epoch (1 .. 200) {
      my $x = var($X_pdl, requires_grad => 0);          # PDL dims (4, N) => tensor [N, 4]
      my $logits = $x->linear($W1, $b1)->relu->linear($W2, $b2);
      my $loss = cross_entropy($logits, \@labels);
      $opt->zero_grad;
      $loss->backward;
      $opt->step;
  }
  my $p = no_grad { $x->linear($W1, $b1)->relu->linear($W2, $b2)->softmax };

=head1 DESCRIPTION

Every operation on a variable that requires a gradient records its inputs and a backward
function; C<< $loss->backward >> walks the graph in reverse topological order and accumulates
gradients into the leaf variables (C<< ->grad >>, a Tensor). Gradients of broadcast operands are
summed back to the operand's shape automatically. All operations run on the GPU through the
tensor primitives (broadcast element-wise ops, axis reductions, batched matmul, convolution and
pooling with their backward kernels), with a PDL fallback.

PDL data passed to C<var> is read in PDL's memory order: PDL dims are the tensor shape reversed
(a PDL with dims C<(D, T, B)> becomes a tensor C<[B, T, D]>). Images use NHWC.

=head1 FUNCTIONS

=over

=item var($tensor|$pdl|$number, requires_grad => 1, name => ...)

=item constant($x)

A variable that does not require a gradient.

=item param([shape], init => 'xavier'|'he'|'normal'|'zeros'|'ones', std => 0.02)

=item no_grad { ... }

Runs the block without recording the graph.

=item mse($pred, $target)

=item embedding($W, $indices)

Looks up rows of C<$W> C<[V, D]>. C<$indices> is a flat array ref (result C<[n, D]>) or a PDL of
integers of any shape (PDL dims reversed: a PDL C<(T, B)> gives C<[B, T, D]>). The backward sums
the gradient per index on the GPU (deterministic, no atomics).

=item cross_entropy($logits, $labels)

C<$logits> is C<[N, K]>; C<$labels> is an array ref or PDL of class indices, or a one-hot C<[N, K]>.
Mean over C<N>.

=back

=head1 VARIABLE METHODS

Operators C<+ - * /> (with numbers too), unary minus and C<**> (numeric exponent).

add sub mul div maximum pow neg exp log sqrt square abs sin cos tanh sigmoid relu leaky_relu gelu;
sum mean max min (C<< axis => $k|[...] >>, C<< keepdims => 1 >>); softmax and log_softmax
(C<< axis => -1 >>); reshape (one C<-1> allowed), permute, transpose (last two axes by default);
matmul (C<< transpose_a/transpose_b >>, batched), linear($W, $b);
conv2d($W, $bias, stride, padding, dilation) on NHWC with HWIO weights; pool2d(mode, kernel, stride, padding);
conv1d($W, $bias, stride, padding => 'VALID'|'SAME'|'CAUSAL', dilation) on [B, L, C] with weights [K, Cin, Cout];
pool1d(mode, kernel, stride, padding) on [B, L, C];
layer_norm($gamma, $beta, eps => 1e-5) over the last axis (fused GPU kernels; gamma/beta optional);
dropout($p, training => 1, seed => ...) (identity when not training).

C<backward($grad?, retain_graph => 0)>, C<grad> (Tensor), C<grad_pdl>, C<zero_grad>, C<detach>,
C<retain_grad>, C<item>, C<pdl>, C<tensor>, C<shape>, C<set_data>.

=head1 OPTIMIZERS

  my $opt = AI::Telar::Autograd::Optim->new(params => [...], type => 'sgd'|'adam'|'adamw',
            lr => 1e-3, momentum => 0.9, beta1 => 0.9, beta2 => 0.999, eps => 1e-8, weight_decay => 0);
  $opt->zero_grad; $loss->backward; $opt->step;

C<adamw> applies decoupled weight decay (default 0.01); C<adam> with C<weight_decay> adds L2 to
the gradient.

=head1 SEE ALSO

L<AI::Telar::Tensor>, L<AI::Telar::Peras>

=cut
