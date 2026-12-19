package AI::Telar::Backend::Native::Tensor;
# Tensor de los backends nativos (B3, 2026-11-27): el código no depende de Metal; llama al XS común
# (AI::Telar::Backend::XS) del backend cargado. Antes se llamaba AI::Telar::Backend::Metal::Tensor,
# que queda como nombre antiguo (lib/AI/Telar/Backend/Metal/Tensor.pm).

use 5.020;
use strict;
use warnings;
use Carp;
use Scalar::Util qw(blessed);
use PDL ();
require AI::Telar::Tensor;
our @ISA = ('AI::Telar::Tensor');   # nombre neutral (ver AI::Telar::Tensor)

our $VERSION = '0.01';

# ---------------------------------------------------------------------------
# NOTA: __PACKAGE__ vs ref($self) vs $self   (se usan a lo largo de este archivo)
#
#   __PACKAGE__ es una constante de Perl = nombre del paquete donde está escrito
#   el código. Aquí vale "AI::Telar::Backend::Native::Tensor". Por lo tanto:
#
#       __PACKAGE__->new($p, $ctx)  ===  AI::Telar::Backend::Native::Tensor->new($p, $ctx)
#
#   Formas parecidas y su diferencia:
#     __PACKAGE__->m(...)   método de CLASE sobre Tensor (siempre esta clase)
#     ref($self)->m(...)    método de CLASE sobre la clase DEL OBJETO que llama
#                           (si hubiera una subclase de Tensor, crearía de esa subclase)
#     $self->m(...)         método de INSTANCIA sobre este tensor
#
#   Hoy Tensor no tiene subclases: __PACKAGE__->new y ref($self)->new dan lo mismo,
#   por eso el archivo usa ambas. Si algún día se crean subclases, preferir ref($self).
# ---------------------------------------------------------------------------

=head1 NAME

AI::Telar::Backend::Native::Tensor - tensor of the native backends (Metal, CPU)

=head1 NOTE

Este tensor está pensado como **NHWC-first**: muchas operaciones de imagen asumen
[N,H,W,C] y, si el tensor tiene menos rango (1D, 2D, 3D), se lo fuerza a una
vista 4D con N=1. Esto es intencional para el autoencoder/U-Net.

=cut

sub new {
    my ($class, $native_tensor, $context) = @_;
    $class = ref($class) || $class;  # allow object-call: $obj->new(...)
    unless ($native_tensor && $context) {
        croak "Tensor requires native tensor handle and context";
    }

    my $self = {
        _native_tensor => $native_tensor,
        context        => $context,
        shape          => undef,
        dtype          => 'float32',
        device_memory  => 0,
    };

    bless $self, $class;

    # contabilidad del contexto (get_memory_usage / get_tensor_count). Se crea un tensor por op, así que va directo
    # al hash del contexto y con los bytes del XS, sin pedir la forma: antes eran ~8 subrutinas por tensor (NYTProf).
    my $size = AI::Telar::Backend::XS::_tensor_nbytes($native_tensor) || $self->_calculate_memory_size();
    $context->{tensor_count}++;
    $context->{memory_usage} += $size;
    $self->{device_memory} = $size;

    return $self;
}

=head1 CLASS METHODS

=head2 from_array

Crea un tensor desde un array.

Firma actual (la que realmente funciona ahora mismo):

- from_array(\@data, $ctx, \@shape_opt)

Donde:
- C<\@data> es un arreglo anidado Perl
- C<$ctx> es un AI::Telar::Context válido (el contexto del backend activo)
- C<\@shape_opt> es opcional; si no se entrega, se infiere del arreglo

=cut

sub from_array {
    my ($class, $array_ref, $context, $opt_shape) = @_;
    croak "First argument must be an array reference" unless ref($array_ref) eq 'ARRAY';
    croak "Second argument must be a valid Context"
        unless ($context && $context->isa('AI::Telar::Context'));

    # 1) infer shape if not provided
    my $shape = defined $opt_shape ? [ @$opt_shape ] : _infer_shape($array_ref);

    # flatten nested Perl array into 1D list for XS
    my @flat;
    _flatten_array($array_ref, \@flat);

    # 2) call XS ND version (always 3 args)
    my $native_tensor = AI::Telar::Backend::XS::_create_tensor_from_array_nd(
        \@flat,
        $context->_get_native_context(),
        $shape,
    );
    croak "Failed to create tensor from array (ND)" unless $native_tensor;

    my $self = $class->new($native_tensor, $context);
    return $self;
}

sub new_from_host {
    my ($class, @args) = @_;

    my $is_ctx = sub {
        my ($x) = @_;
        return (defined $x && ref($x) && blessed($x) && $x->isa('AI::Telar::Context'));
    };

    # ------------------------------------------------------------
    # 0) new_from_host({ data => [...], ctx => $ctx, shape => [...] })
    # ------------------------------------------------------------
    if (@args == 1 && ref($args[0]) eq 'HASH') {
        my %p = %{ $args[0] };
        my $data  = $p{data}  // $p{values} // $p{x} // $p{array};
        my $ctx   = $p{ctx}   // $p{context};
        my $shape = $p{shape} // $p{dims};
        Carp::croak("new_from_host: 'data' ARRAY ref required in HASH form")
            unless ref($data) eq 'ARRAY';
        Carp::croak("new_from_host: 'ctx' (AI::Telar::Context) required in HASH form")
            unless $is_ctx->($ctx);
        return $class->from_array($data, $ctx, $shape);
    }

    # ------------------------------------------------------------
    # 0.b) new_from_host(data => [...], ctx => $ctx, shape => [...])
    #      (lista de pares, lo que usaste en test/test_concat.pl)
    # ------------------------------------------------------------
    if (@args >= 2 && @args % 2 == 0 && !ref($args[0])) {
        my %p = @args;
        my $data  = $p{data}  // $p{values} // $p{x} // $p{array};
        my $ctx   = $p{ctx}   // $p{context};
        my $shape = $p{shape} // $p{dims};
        Carp::croak("new_from_host: 'data' ARRAY ref required in named-args form")
            unless ref($data) eq 'ARRAY';
        Carp::croak("new_from_host: 'ctx' (AI::Telar::Context) required in named-args form")
            unless $is_ctx->($ctx);
        return $class->from_array($data, $ctx, $shape);
    }

    # ------------------------------------------------------------
    # 1) new_from_host(\@data, $ctx, \@shape?)
    # ------------------------------------------------------------
    if (@args >= 2
        && ref($args[0]) eq 'ARRAY'
        && $is_ctx->($args[1])) {

        my ($data, $ctx, $shape_opt) = @args;
        return $class->from_array($data, $ctx, $shape_opt);
    }

    # ------------------------------------------------------------
    # 2) new_from_host($ctx, \@data, \@shape?)  (ctx primero)
    # ------------------------------------------------------------
    if (@args >= 2
        && $is_ctx->($args[0])
        && ref($args[1]) eq 'ARRAY') {

        my ($ctx, $data, $shape_opt) = @args;
        return $class->from_array($data, $ctx, $shape_opt);
    }

    # ------------------------------------------------------------
    # 3) new_from_host($ctx, \@shape, \@data)  (forma antes que datos)
    # ------------------------------------------------------------
    if (@args == 3
        && $is_ctx->($args[0])
        && ref($args[1]) eq 'ARRAY'
        && ref($args[2]) eq 'ARRAY') {

        my ($ctx, $shape, $data) = @args;
        return $class->from_array($data, $ctx, $shape);
    }

    Carp::croak(
        "new_from_host: argumentos no reconocidos; usa " .
        "new_from_host(\\\@data, \$ctx, \\\@shape?)  |  " .
        "new_from_host(\$ctx, \\\@data, \\\@shape?)  |  " .
        "new_from_host(\$ctx, \\\@shape, \\\@data)  |  " .
        "new_from_host({ data=>..., ctx=>..., shape=>... })  |  " .
        "new_from_host(data=>..., ctx=>..., shape=>...)"
    );
}


# Private helper to infer shape from nested Perl array
sub _infer_shape {
    my ($aref) = @_;
    die "_infer_shape: need ARRAY ref" unless ref($aref) eq 'ARRAY';
    my @shape;
    my $cur = $aref;
    while (ref($cur) eq 'ARRAY') {
        push @shape, scalar(@$cur);
        $cur = $cur->[0];
    }
    return \@shape;
}

sub _flatten_array {
    my ($in, $out) = @_;
    if (ref($in) eq 'ARRAY') {
        _flatten_array($_, $out) for @$in;
    } else {
        push @$out, $in;
    }
}

sub from_pdl_packed {
    my ($class, $pdl, $context, $opt_shape) = @_;
    Carp::croak "First argument must be a PDL"
        unless blessed($pdl) && $pdl->isa('PDL');
    Carp::croak "Second argument must be a valid Context"
        unless ($context && $context->isa('AI::Telar::Context'));

    # Garantiza f32 contiguo
    my $p = $pdl->float->sever;

    # Obtén SV con los bytes del PDL (O(1))
    my $data_sv = ${ $p->get_dataref };    # alias al bloque interno

    # Shape por defecto = dims actuales
    my @shape = defined $opt_shape ? @$opt_shape : $p->dims;

    my $native_tensor = AI::Telar::Backend::XS::_create_tensor_from_packed_f32(
        $context->_get_native_context(),
        \@shape,
        $data_sv,
    );
    Carp::croak "Failed to create tensor from packed f32" unless $native_tensor;

    return $class->new($native_tensor, $context);
}

=head2 zeros(shape, context)

Crea un tensor lleno de ceros (XS directo).

=cut

sub zeros {
    my ($class, $shape, $context) = @_;
    croak "zeros(shape, context) requeridos"
        unless (ref($shape) eq 'ARRAY' && $context);

    my $native = AI::Telar::Backend::XS::_tensor_zeros(
        $shape, $context->_get_native_context()
    );
    croak "zeros failed" unless $native;

    return $class->new($native, $context);
}

=head2 ones(shape, context)

Crea un tensor lleno de unos (via Perl por ahora).

=cut

sub ones {
    my ($class, $shape, $context) = @_;
    my $ones_array = $class->_create_ones_array($shape);
    return $class->from_array($ones_array, $context);
}

=head2 random(shape, context)

Crea un tensor con valores aleatorios (via Perl por ahora).

=cut

sub random {
    my ($class, @args) = @_;
    my ($ctx, $shape);

    # Permite tanto random($ctx, $shape) como random($shape, $ctx)
    if (blessed($args[0]) && $args[0]->isa('AI::Telar::Context')) {
        ($ctx, $shape) = @args;
    } else {
        ($shape, $ctx) = @args;
    }

    die "random: shape must be ARRAY ref" unless ref($shape) eq 'ARRAY';
    my $random_array = $class->_create_random_array($shape);
    return $class->from_array($random_array, $ctx);
}

=head1 INSTANCE METHODS

=head2 to_array()

Convierte el tensor a array reference de Perl.

=cut


# Hacer un marcador para: to_array, to_array_flat 
our $COUNT_HOST_READS = 0;

sub to_array {
    my ($self) = @_;

    $COUNT_HOST_READS++;
    warn "[Telar] to_array() -> host read\n"
        if $ENV{METAL_VERBOSE_HOST};

    croak "Cannot convert tensor: context is not active"
        unless $self->{context}->is_active();

    return AI::Telar::Backend::XS::_tensor_to_array($self->{_native_tensor});
}

=head2 to_pdl()

Convierte el tensor a un PDL.

=cut

#------------------------------------------------------------
# to_pdl : devuelve un PDL con la misma forma que ->shape
#          (normalmente NHWC en tu pipeline)
# Requiere helper XS: AI::Telar::Backend::XS::_tensor_to_packed_f32($native)
#------------------------------------------------------------
use PDL ();            # seguimos sin importar símbolos
# opcional para pdl() totalmente cualificado:
# use PDL::Core ();

sub to_pdl {
    my ($self) = @_;

    my $shape = $self->shape
        or die "to_pdl: shape() no disponible";
    die "to_pdl: shape debe ser ARRAY ref"
        unless ref($shape) eq 'ARRAY';

    my @dims = @$shape;
    die "to_pdl: dims vacíos" unless @dims >= 1;
    die "to_pdl: dims inválidos: @dims"
        if grep { !defined($_) || $_ !~ /^\d+$/ || $_ <= 0 } @dims;

    my $nelem = 1; $nelem *= $_ for @dims;

    my $native = $self->_get_native_tensor ? $self->_get_native_tensor
               : $self->{_native}          ? $self->{_native}
               : die "to_pdl: falta puntero nativo";

    my $buf = AI::Telar::Backend::XS::_tensor_to_packed_f32($native);

    my $expected = 4 * $nelem;
    die "to_pdl: bytes=".length($buf)." != $expected"
        unless length($buf) == $expected;

    # === Ruta robusta sin set_data_byref: copiar con unpack ===
    # En macOS (ARM64/Intel) el endianness es little; 'f*' usa nativo.
    # Si alguna vez te preocupa el endianness, cambia a 'f<'.
    my @vals = unpack('f*', $buf);   # o 'f<' si prefieres especificar LE
    # Construye el piddle y reshapea
    my $p = PDL::Core::pdl(\@vals)->reshape(@dims)->float;
    return $p;
}

# --- MXNet-like: aspdl en el tensor completo ---
sub aspdl {
    my ($self) = @_;
    return $self->to_pdl;   # tu método ya implementado que devuelve PDL (NHWC)
}

# --- Vista tipo MXNet para soportar at(...)->aspdl ---
{
    package AI::Telar::Backend::Native::Tensor::View;
    use strict;
    use warnings;
    use PDL ();  # también sin importar símbolos

    sub new {
        my ($class, $pdl_slice) = @_;
        die "Tensor::View requiere un PDL" unless eval { $pdl_slice->isa('PDL') };
        return bless { pdl => $pdl_slice }, $class;
    }

    # Igual que en MXNet: devuelve el PDL
    sub aspdl  { $_[0]->{pdl} }

    # Alias conveniente
    sub to_pdl { $_[0]->{pdl} }

    # Helpers opcionales (útiles en debug)
    sub dims   { [ $_[0]->{pdl}->dims ] }
    sub slice  { $_[0]->{pdl}->slice($_[1]) }  # por si quieres encadenar
}

# --- MXNet-like: at($n) -> devuelve una "vista" con ->aspdl ---
sub at {
    my ($self, $n) = @_;
    die "at: índice requerido" unless defined $n;

    # Convertimos a PDL una sola vez
    my $p = $self->to_pdl;                    # (N,H,W,C) normalmente NHWC
    my ($N) = $p->dims;
    die "at($n): fuera de rango (N=$N)" if $n < 0 || $n >= $N;

    # Extraemos (H,W,C) del sample $n y lo encapsulamos en la vista
    my $slice = $p->slice("$n,:,:,:")->sever; # PDL (H,W,C)
    return AI::Telar::Backend::Native::Tensor::View->new($slice);
}

#------------------------------------------------------------
# value_at : acceso escalar robusto
#   - value_at($n,$y,$x,$c)
#   - value_at([ $n,$y,$x,$c ])
#------------------------------------------------------------
sub value_at {
    my ($self, @idx) = @_;
    @idx = @{ $idx[0] } if @idx == 1 && ref($idx[0]) eq 'ARRAY';
    my $p = $self->to_pdl;     # convierte y reusa PDL::at
    return $p->at(@idx);
}


# Alias opcional a 'at' SOLO si no existe ya (evita "Subroutine at redefined")
BEGIN {
    no warnings 'redefine';
    unless (AI::Telar::Backend::Native::Tensor->can('at')) { *at = \&value_at }
}

#------------------------------------------------------------
# (opcional) to_arrayref : datos flatten como arrayref Perl
#------------------------------------------------------------
sub to_arrayref {
    my ($self) = @_;
    my $p = $self->to_pdl;
    my @vals = PDL::list($p->flat);  # cualificado
    return \@vals;
}

=head2 shape()

Retorna la forma (shape) del tensor como array reference.

=cut

sub shape {
    my ($self) = @_;
    unless ($self->{shape}) {
        # usa ND para no depender de variantes
        $self->{shape} = AI::Telar::Backend::XS::_get_tensor_shape_nd($self->{_native_tensor});
    }
    return [ @{$self->{shape}} ];
}

=head2 ndims()

Número de dimensiones del tensor.

=cut

sub ndims {
    my ($self) = @_;
    return scalar(@{$self->shape()});
}

=head2 size()

Número total de elementos.

=cut

sub size {
    my ($self) = @_;
    my $shape = $self->shape();
    my $size = 1;
    $size *= $_ for @$shape;
    return $size;
}

# ============================
# OPERACIONES MATRICIALES
# ============================

=head2 matmul(other_tensor)

Multiplicación de matrices (2D).

=cut

sub matmul {
    my ($self, $other, %o) = @_;
    $self->_validate_tensor($other);
    my ($ta, $tb) = ($o{transpose_a} ? 1 : 0, $o{transpose_b} ? 1 : 0);

    # paso 1d: por lotes en GPU (MPS) sobre buffers, con transpuestas
    my $p = AI::Telar::Backend::XS::_tensor_bmm($self->{_native_tensor}, $other->{_native_tensor}, $ta, $tb);
    return ref($self)->new($p, $self->{context}) if $p;

    my ($shape_a, $shape_b) = ($self->shape, $other->shape);
    croak "matmul: se esperan tensores de rango >= 2 ([@$shape_a] x [@$shape_b])"
        unless @$shape_a >= 2 && @$shape_b >= 2;
    return _bmm_pdl($self, $other, $ta, $tb) if $ta || $tb || @$shape_a != 2 || @$shape_b != 2;

    croak "Incompatible shapes for matmul: [" . join(',', @$shape_a) .
          "] x [" . join(',', @$shape_b) . "]"
        unless ($shape_a->[1] == $shape_b->[0]);
    return _bmm_pdl($self, $other, 0, 0);
}

# matmul_impl('auto'|'mps'|'kernel'): implementación del matmul en GPU. 'auto' (por defecto) usa el kernel
# propio en GPU sin memoria unificada (Mac Pro: MPS es ~50x más lento con matrices chicas); en Apple Silicon, el kernel
# si el trabajo lote·M·N·K es <= 2^22 y K <= 1024, y MPS si no (tools/sweep_bmm.pl, tools/sweep_bmm_shapes.pl).
# Sin argumento, devuelve la actual.
my %MM_IMPL = (auto => 0, mps => 1, kernel => 2);
sub matmul_impl {
    shift if @_ && (ref $_[0] || UNIVERSAL::isa($_[0], 'AI::Telar::Tensor'));   # objeto o cualquier clase de tensor
    my ($v) = @_;
    croak "matmul_impl: 'auto', 'mps' o 'kernel'" if defined $v && !exists $MM_IMPL{$v};
    my $r = AI::Telar::Backend::XS::_matmul_impl(defined $v ? $MM_IMPL{$v} : -1);
    my %inv = reverse %MM_IMPL;
    return $inv{$r};
}

sub _bmm_pdl {   # respaldo CPU: PDL matmult con broadcast de los ejes de lote
    my ($A, $B, $ta, $tb) = @_;
    AI::Telar::Backend::XS::fallback_hit("bmm") if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $pa = _packed_pdl($A, scalar @{ $A->shape });
    my $pb = _packed_pdl($B, scalar @{ $B->shape });
    $pa = $pa->xchg(0, 1) if $ta;
    $pb = $pb->xchg(0, 1) if $tb;
    croak sprintf("matmul: dimensiones interiores distintas (%d vs %d)", $pa->dim(0), $pb->dim(1))
        unless $pa->dim(0) == $pb->dim(1);
    my $y = PDL::Primitive::matmult($pa, $pb);
    return ref($A)->from_pdl_packed($y->float->sever, $A->{context}, [ reverse $y->dims ]);
}

# ============================
# OPERACIONES DE FORMA
# ============================
# Concat NHWC por eje 3 (canales)
# Reshape genérico
# Transpose genérico
# ============================


sub concat {
    my ($self, $other, %opt) = @_;
    die "concat: need other tensor"
        unless Scalar::Util::blessed($other) && $other->isa(__PACKAGE__);
    my $axis = exists $opt{axis} ? $opt{axis} : 3;
    die "concat: only axis=3 (channels) supported for now"
        unless $axis == 3;

    my $sa = $self->shape; my $sb = $other->shape;
    die "concat: both tensors must be 4D NHWC"
        unless @$sa == 4 && @$sb == 4;

    # Si N y C no coinciden, no intentamos alinear
    die sprintf("concat: mismatch at dim 0 (%d vs %d)", $sa->[0], $sb->[0]) unless $sa->[0] == $sb->[0];
    # C no tiene por qué coincidir (se suma), así que no lo chequeamos aquí

    my ($A,$B) = ($self,$other);

    # Alinear H/W si difieren ligeramente: recorte centrado del mayor al menor
    for my $k (1,2) {  # dims H (1) y W (2)
        next if $sa->[$k] == $sb->[$k];

        my $diff = CORE::abs($sa->[$k] - $sb->[$k]);

        # Permitimos auto-alinear si la diferencia es pequeña (clásico off-by-one o paridad)
        if ($diff <= 2) {
            warn sprintf("[concat] auto-align dim %d: %d vs %d (center-crop)\n", $k, $sa->[$k], $sb->[$k])
                if $ENV{METAL_VERBOSE_ALIGN};

            if    ($sa->[$k] > $sb->[$k]) { $A = __PACKAGE__->_nhwc_center_crop_to($A, $sb->[1], $sb->[2]); }
            elsif ($sb->[$k] > $sa->[$k]) { $B = __PACKAGE__->_nhwc_center_crop_to($B, $sa->[1], $sa->[2]); }

            # refresca shapes tras recorte
            $sa = $A->shape; $sb = $B->shape;
            next if $sa->[$k] == $sb->[$k];
        }

        # Si llegamos aquí, no se pudo alinear
        die sprintf("concat: mismatch at dim %d (%d vs %d)", $k, $sa->[$k], $sb->[$k]);
    }

    my $ctx = $self->{context} or die "concat: missing context";
    return __PACKAGE__->concat_ch($ctx, $A, $B);
}


# ------------------------------------------------------------
# concat por canal (axis=3): GPU sobre buffers; respaldo en PDL
# uso:
#   my $C = AI::Telar::Backend::Native::Tensor->concat_ch($ctx, $A, $B);
#   # o
#   my $C = $A->concat_ch($ctx, $B);
# ------------------------------------------------------------
sub concat_ch {
    my ($class, @rest) = @_;


    # OO form: $A->concat_ch($ctx, $B)
    if (blessed($class) && $class->isa('AI::Telar::Tensor')) {
        my $A = $class;
        my ($ctx, $B) = @rest;
        die "concat_ch: falta ctx" unless $ctx;
        die "concat_ch: B no es tensor" unless blessed($B) && $B->isa('AI::Telar::Tensor');

        # validaciones NHWC 4D
        my $sa = $A->shape; my $sb = $B->shape;
        die "concat_ch: ambos tensores deben ser 4D NHWC" unless @$sa == 4 && @$sb == 4;
        for my $k (0..2) { # N,H,W
            die "concat_ch: mismatch en dim $k ($sa->[$k] vs $sb->[$k])" unless $sa->[$k] == $sb->[$k];
        }

        # fase 3: GPU sobre buffers, sin esperar ni pasar por host
        if (AI::Telar::Backend::XS->can('_tensor_concat_ch_buf')) {
            my $nat = AI::Telar::Backend::XS::_tensor_concat_ch_buf($A->{_native_tensor}, $B->{_native_tensor});
            return ref($A)->new($nat, $A->{context}) if $nat;
        }
        return _concat_ch_pdl($A, $B);             # respaldo CPU (PDL)
    }

    # Class form: Tensor->concat_ch($ctx, $A, $B)
    my ($ctx, $A, $B) = @rest;
    die "concat_ch: falta ctx" unless $ctx;
    die "concat_ch: A no es tensor" unless blessed($A) && $A->isa('AI::Telar::Tensor');
    die "concat_ch: B no es tensor" unless blessed($B) && $B->isa('AI::Telar::Tensor');

    my $sa = $A->shape; my $sb = $B->shape;
    die "concat_ch: ambos tensores deben ser 4D NHWC" unless @$sa == 4 && @$sb == 4;
    for my $k (0..2) { # N,H,W
        die "concat_ch: mismatch en dim $k ($sa->[$k] vs $sb->[$k])" unless $sa->[$k] == $sb->[$k];
    }

    # fase 3: GPU sobre buffers, sin esperar ni pasar por host
    if (AI::Telar::Backend::XS->can('_tensor_concat_ch_buf')) {
        my $nat = AI::Telar::Backend::XS::_tensor_concat_ch_buf($A->{_native_tensor}, $B->{_native_tensor});
        return ref($A)->new($nat, $A->{context}) if $nat;
    }
    return _concat_ch_pdl($A, $B);                 # respaldo CPU (PDL)
}

# Respaldo CPU de concat_ch: PDL concatena por la primera dim (= último eje del tensor, los canales)
sub _concat_ch_pdl {
    my ($A, $B) = @_;
    AI::Telar::Backend::XS::fallback_hit('concat_ch') if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my ($sa, $sb) = ($A->shape, $B->shape);
    my $y = _packed_pdl($A, 4)->glue(0, _packed_pdl($B, 4));
    return ref($A)->from_pdl_packed($y->float->sever, $A->{context}, [ @$sa[0 .. 2], $sa->[3] + $sb->[3] ]);
}

# ------------------------------------------------------------
# Helper: recorte centrado para NHWC a Hdst x Wdst (mantiene N y C)
# Uso interno en concat() para auto-alinear off-by-one/paridad.
# ------------------------------------------------------------
sub _nhwc_center_crop_to {
    my ($first, @rest) = @_;

    # Accept both forms:
    #   OO:    $T->_nhwc_center_crop_to($Hdst, $Wdst)
    #   Class: __PACKAGE__->_nhwc_center_crop_to($T, $Hdst, $Wdst)
    my ($T, $Hdst, $Wdst);
    if (blessed($first) && $first->isa(__PACKAGE__)) {
        ($T, $Hdst, $Wdst) = ($first, @rest);
    } else {
        ($T, $Hdst, $Wdst) = @rest;
    }

    die "_nhwc_center_crop_to: need a Tensor object"
        unless blessed($T) && $T->isa(__PACKAGE__);

    my $s = $T->shape;
    die "_nhwc_center_crop_to: expect rank-4 NHWC" unless @$s == 4;
    my ($N,$H,$W,$C) = @$s;

    # nada que hacer si ya coincide
    return $T if $H == $Hdst && $W == $Wdst;

    die "_nhwc_center_crop_to: target bigger than source"
        if $Hdst > $H || $Wdst > $W;

    my $offY = int(($H - $Hdst)/2);
    my $offX = int(($W - $Wdst)/2);

    my $arr = $T->to_array;  # [N][H][W][C]
    my @outN;
    for my $n (0 .. $N-1) {
        my @rows;
        for my $y ($offY .. $offY + $Hdst - 1) {
            my @cols;
            for my $x ($offX .. $offX + $Wdst - 1) {
                # empuja el vector canal completo [C]
                push @cols, $arr->[$n][$y][$x];
            }
            push @rows, \@cols;
        }
        push @outN, \@rows;
    }

    return __PACKAGE__->from_array(\@outN, $T->{context})->reshape([$N,$Hdst,$Wdst,$C]);
}

# ============================
# OPERACIONES ELEMENT-WISE
# ============================
# camino viejo (robusto pero lento)
# # Unario
# ---------------------------

=head2 add 
Suma todos los elementos y devuelve un escalar.
=cut
=head2 sub
Sustracción elemento a elemento.
=cut
=head2 mul
Multiplicación elemento a elemento.
=cut
=head2 div
División elemento a elemento.
=cut
=head2 sqrt
Raíz cuadrada elemento a elemento.
=cut


# Total de elementos
sub _numel {
    my ($sh) = @_;
    my $t = 1; $t *= $_ for @$sh;
    return $t;
}


sub _broadcast_fetch_idx {
    my ($flat, $shape_src, $shape_dst, $idx_dst) = @_;

    # Escalar (ndims 0 o numel 1)
    return $flat->[0] if @$shape_src == 0 || _numel($shape_src) == 1;

    # Igual shape
    if ("@{$shape_src}" eq "@{$shape_dst}") {
        return $flat->[$idx_dst];
    }

    # [C] -> [N,H,W,C] (NHWC)
    if (@$shape_src == 1 && @$shape_dst == 4) {
        my $C = $shape_src->[0];
        die "channel mismatch in broadcast" unless $shape_dst->[3] == $C;
        my $c = $idx_dst % $shape_dst->[3];
        return $flat->[$c];
    }

    # [C] -> [N,C] (NC)
    if (@$shape_src == 1 && @$shape_dst == 2) {
        my $C = $shape_src->[0];
        die "column mismatch in broadcast" unless $shape_dst->[1] == $C;
        my $c = $idx_dst % $shape_dst->[1];   # fila-columna en orden fila mayor
        return $flat->[$c];
    }

    die "unsupported broadcast: [@{$shape_src}] -> [@{$shape_dst}]";
}





# --------- Binarios con broadcast tipo NumPy (paso 1a) ---------
# Forma alineada a la derecha, rango <= 8: [B,T,D] op [D], [N,H,W,C] op [N,1,1,C], escalar, etc.
# GPU sobre buffers (sin readback); si no hay GPU, PDL en CPU con la misma semántica.
my %EW_OP = (add => 0, sub => 1, mul => 2, div => 3, pow => 4, maximum => 5, minimum => 6, gt => 7, lt => 8, eq => 9);

sub _scalar_like {
    my ($self, $s) = @_;
    my $p = AI::Telar::Backend::XS::_create_tensor_from_packed_f32(
        $self->{context}->_get_native_context(), [1], pack('f', 0.0 + $s));
    croak "scalar tensor: creación falló" unless $p;
    return ref($self)->new($p, $self->{context});
}

sub _ew2 {
    my ($self, $other, $name) = @_;
    my $op = $EW_OP{$name} // croak "_ew2: op '$name' desconocida";
    $other = $self->_scalar_like($other) unless ref $other;
    $self->_validate_tensor($other);
    my $p = AI::Telar::Backend::XS::_tensor_ew_bcast($self->{_native_tensor}, $other->{_native_tensor}, $op);
    return ref($self)->new($p, $self->{context}) if $p;
    return _ew2_pdl($self, $other, $name);
}

sub _ew2_pdl {   # respaldo CPU: PDL con dims invertidas (la primera dim de PDL = el último eje)
    my ($A, $B, $name) = @_;
    AI::Telar::Backend::XS::fallback_hit("ew_$name") if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my ($sa, $sb) = ($A->shape, $B->shape);
    my $nd = @$sa > @$sb ? scalar @$sa : scalar @$sb;
    my @od;
    for my $k (0 .. $nd - 1) {
        my $da = $k < @$sa ? $sa->[-1 - $k] : 1;
        my $db = $k < @$sb ? $sb->[-1 - $k] : 1;
        croak "broadcast: formas incompatibles [@$sa] y [@$sb]" if $da != $db && $da != 1 && $db != 1;
        unshift @od, $da > $db ? $da : $db;
    }
    my $pa = _packed_pdl($A, $nd);
    my $pb = _packed_pdl($B, $nd);
    my $y = $name eq 'add' ? $pa + $pb : $name eq 'sub' ? $pa - $pb : $name eq 'mul' ? $pa * $pb
          : $name eq 'div' ? $pa / $pb : $name eq 'pow' ? $pa ** $pb
          : $name eq 'maximum' ? do { my $m = $pa >= $pb; $m * $pa + (1 - $m) * $pb }
          : $name eq 'minimum' ? do { my $m = $pa <= $pb; $m * $pa + (1 - $m) * $pb }
          : $name eq 'gt' ? ($pa > $pb) : $name eq 'lt' ? ($pa < $pb) : ($pa == $pb);
    $y = $y->float->sever;
    return ref($A)->from_pdl_packed($y, $A->{context}, \@od);
}

sub _packed_pdl {   # tensor -> PDL con dims invertidas, rellenando con 1 hasta rango nd
    my ($T, $nd) = @_;
    my @d = reverse @{ $T->shape };
    push @d, 1 while @d < $nd;
    my $buf = AI::Telar::Backend::XS::_tensor_to_packed_f32($T->{_native_tensor});
    my $p = PDL->zeroes(@d)->float;
    ${ $p->get_dataref } = $buf; $p->upd_data;
    return $p;
}

# --------- Unarios elemento a elemento, cualquier forma (paso 1b) ---------
my %EU_OP = (exp => 0, log => 1, neg => 2, abs => 3, sigmoid => 4, tanh => 5, relu => 6, sqrt => 7,
             rsqrt => 8, square => 9, sign => 10, leaky_relu => 11, gelu => 12, reciprocal => 13, erf => 14,
             sin => 15, cos => 16);

sub _ew1 {
    my ($self, $name, $alpha) = @_;
    my $op = $EU_OP{$name} // croak "_ew1: op '$name' desconocida";
    my $p = AI::Telar::Backend::XS::_tensor_ew_unary($self->{_native_tensor}, $op, 0.0 + ($alpha // 0));
    return ref($self)->new($p, $self->{context}) if $p;
    return _ew1_pdl($self, $name, $alpha);
}

sub _ew1_pdl {   # respaldo CPU con PDL (solo aritmética y exp/log/sqrt de PDL::Ops)
    my ($T, $name, $alpha) = @_;
    AI::Telar::Backend::XS::fallback_hit("ew_$name") if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $x = _packed_pdl($T, scalar @{ $T->shape });
    my $th = sub { my $e = ($_[0]->clip(-20, 20) * 2)->exp; ($e - 1) / ($e + 1) };
    my $y = $name eq 'exp'        ? $x->exp
          : $name eq 'log'        ? $x->lclip(1e-9)->log
          : $name eq 'neg'        ? -$x
          : $name eq 'abs'        ? $x->abs
          : $name eq 'sigmoid'    ? 1 / (1 + (-$x)->exp)
          : $name eq 'tanh'       ? $th->($x)
          : $name eq 'relu'       ? $x * ($x > 0)
          : $name eq 'sqrt'       ? $x->lclip(0)->sqrt
          : $name eq 'rsqrt'      ? 1 / $x->sqrt
          : $name eq 'square'     ? $x * $x
          : $name eq 'sign'       ? ($x > 0) - ($x < 0)
          : $name eq 'leaky_relu' ? $x * ($x > 0) + ($alpha // 0) * $x * ($x <= 0)
          : $name eq 'gelu'       ? 0.5 * $x * (1 + $th->(0.7978845608 * ($x + 0.044715 * $x ** 3)))
          : $name eq 'erf'        ? do { require PDL::Math; PDL::Math::erf($x) }
          : $name eq 'sin'        ? CORE::sin($x)
          : $name eq 'cos'        ? CORE::cos($x)
          :                         1 / $x;
    return ref($T)->from_pdl_packed($y->float->sever, $T->{context}, [ @{ $T->shape } ]);
}

sub exp        { $_[0]->_ew1('exp') }
sub neg        { $_[0]->_ew1('neg') }
sub abs        { $_[0]->_ew1('abs') }
sub rsqrt      { $_[0]->_ew1('rsqrt') }
sub square     { $_[0]->_ew1('square') }
sub sign       { $_[0]->_ew1('sign') }
sub reciprocal { $_[0]->_ew1('reciprocal') }
sub gelu       { $_[0]->_ew1('gelu') }
sub erf        { $_[0]->_ew1('erf') }                 # función error (GELU exacta), 2026-12-08
sub sin        { $_[0]->_ew1('sin') }                 # trigonométricas: características de Fourier, PINNs (2026-12-17)
sub cos        { $_[0]->_ew1('cos') }
sub leaky_relu { my ($self, $a) = @_; $self->_ew1('leaky_relu', $a // 0.01) }

# --------- Reducciones por ejes (paso 1c) ---------
#   $t->reduce_sum(axis => -1, keepdims => 1)      axis: entero o [ejes]; negativos desde el final;
#   $t->reduce_mean / reduce_max / reduce_min       sin axis: todos los ejes (resultado [1] o [1,..,1])
my %RED_OP = (sum => 0, mean => 1, max => 2, min => 3);

sub _norm_axes {
    my ($self, $axis) = @_;
    my $nd = @{ $self->shape };
    my @ax = !defined $axis ? (0 .. $nd - 1) : ref $axis ? @$axis : ($axis);
    my %seen;
    for (@ax) {
        my $k = $_ < 0 ? $_ + $nd : $_;
        croak "reduce: eje $_ fuera de rango para rango $nd" if $k < 0 || $k >= $nd;
        $seen{$k} = 1;
    }
    return sort { $a <=> $b } keys %seen;
}

sub _reduce {
    my ($self, $name, %o) = @_;
    my @ax = $self->_norm_axes($o{axis} // $o{axes});
    return $self unless @ax;
    my $keep = $o{keepdims} ? 1 : 0;
    my $mask = 0; $mask |= 1 << $_ for @ax;
    my $p = AI::Telar::Backend::XS::_tensor_reduce($self->{_native_tensor}, $mask, $RED_OP{$name}, $keep);
    return ref($self)->new($p, $self->{context}) if $p;
    return _reduce_pdl($self, $name, \@ax, $keep);
}

sub _reduce_pdl {   # respaldo CPU: PDL con dims invertidas; el eje k del tensor es la dim nd-1-k de PDL
    my ($T, $name, $ax, $keep) = @_;
    AI::Telar::Backend::XS::fallback_hit("reduce_$name") if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $s  = $T->shape;
    my $nd = @$s;
    my %r  = map { $_ => 1 } @$ax;
    my @rp = map { $nd - 1 - $_ } reverse @$ax;                        # dims PDL reducidas
    my @kp = map { $nd - 1 - $_ } reverse grep { !$r{$_} } 0 .. $nd - 1;   # dims PDL que quedan
    my $x  = _packed_pdl($T, $nd)->double->reorder(@rp, @kp)->clump(scalar @rp);
    my $y  = $name eq 'sum'  ? $x->sumover
           : $name eq 'mean' ? $x->sumover / $x->dim(0)
           : $name eq 'max'  ? $x->maximum : $x->minimum;
    my @os = map { $r{$_} ? ($keep ? (1) : ()) : ($s->[$_]) } 0 .. $nd - 1;
    @os = (1) unless @os;
    return ref($T)->from_pdl_packed($y->float->sever, $T->{context}, \@os);
}

sub reduce_sum  { my ($self, %o) = @_; $self->_reduce('sum',  %o) }
sub reduce_mean { my ($self, %o) = @_; $self->_reduce('mean', %o) }
sub reduce_max  { my ($self, %o) = @_; $self->_reduce('max',  %o) }
sub reduce_min  { my ($self, %o) = @_; $self->_reduce('min',  %o) }

# sum_to([forma]): suma sobre los ejes que el broadcast expandió, para devolver un gradiente a la forma
# de su entrada. [B,T,D]->sum_to([D]) suma B y T; [N,H,W,C]->sum_to([N,1,1,C]) suma H y W.
sub sum_to {
    my ($self, $target) = @_;
    my $s = $self->shape;
    my ($n, $m) = (scalar @$s, scalar @$target);
    croak "sum_to: rango destino $m > $n" if $m > $n;
    my @ax = (0 .. $n - $m - 1);
    for my $k ($n - $m .. $n - 1) {
        my $t = $target->[$k - ($n - $m)];
        if    ($t == 1 && $s->[$k] != 1) { push @ax, $k }
        elsif ($t != $s->[$k])           { croak "sum_to: [@$s] no se reduce a [@$target]" }
    }
    return $self unless @ax;
    my $r = $self->_reduce('sum', axis => \@ax, keepdims => 1);
    return "@{ $r->shape }" eq "@$target" ? $r : $r->view_as([ @$target ]);
}

# --------- Interfaz del backend para el resto de Telar (2026-11-22) ---------
# Module, Autograd, Data, etc. usan estos métodos en vez de llamar al XS (docs/DISENO-backend-portable.md).

# ¿El tensor ya tiene buffer en la GPU?
sub has_device_buffer {
    my ($self) = @_;
    my $f = AI::Telar::Backend::XS->can('_tensor_has_metal_buf') or return 1;
    return $f->($self->{_native_tensor}) ? 1 : 0;
}
# Sube el tensor a la GPU si aún no está (no descarga ni sincroniza). Devuelve el tensor.
sub to_device {
    my ($self) = @_;
    return $self if $self->has_device_buffer;
    croak "[PROHIBIDO] Host→GPU dentro del command buffer (uso tardío)" if $AI::Telar::Tensor::NO_UPLOAD;
    AI::Telar::Backend::XS::_make_gpu_buffer_from_host($self->{context}{_native_context}, $self->{_native_tensor});
    return $self;
}
# Bytes f32 en orden fila mayor (espera a la GPU si hay escrituras pendientes)
sub to_packed { AI::Telar::Backend::XS::_tensor_to_packed_f32($_[0]{_native_tensor}) }
# espera a que la GPU termine todo lo encolado (este tensor incluido) sin copiar datos; devuelve el tensor
sub sync { AI::Telar::Backend::XS::_tensor_sync($_[0]{_native_tensor}); $_[0] }
# Tensor desde bytes f32 (pack 'f*') con la forma dada
sub from_packed {
    my ($class, $bytes, $shape, $ctx) = @_;
    $class = ref($class) || $class;
    $class = __PACKAGE__ if $class eq 'AI::Telar::Tensor';
    $ctx //= AI::Telar::Backend::context();
    my $p = AI::Telar::Backend::XS::_create_tensor_from_packed_f32($ctx->_get_native_context(), [@$shape], $bytes);
    croak "from_packed: no se pudo crear el tensor [@$shape]" unless $p;
    return __PACKAGE__->new($p, $ctx);
}
# Tensor escalar [1]
sub scalar_tensor { my ($class, $s, $ctx) = @_; __PACKAGE__->from_packed(pack('f', 0.0 + $s), [1], $ctx) }

# Pérdidas fusionadas en GPU. Devuelven (gradiente, parciales) o lista vacía si no aplica (el llamador
# usa su respaldo en CPU).
sub masked_loss_gpu {     # MSE enmascarado + β·gradientes espaciales (pérdida combinada del AE InSAR)
    my ($P, $T, $M, $beta) = @_;
    my $f = AI::Telar::Backend::XS->can('_tensor_masked_loss_buf') or return;
    my ($d, $part) = $f->($P->{_native_tensor}, $T->{_native_tensor}, $M->{_native_tensor}, $beta);
    return $d ? (__PACKAGE__->new($d, $P->{context}), __PACKAGE__->new($part, $P->{context})) : ();
}
sub mse_mask_gpu {
    my ($P, $T, $M, $inv_den) = @_;
    my $f = AI::Telar::Backend::XS->can('_tensor_mse_mask_buf') or return;
    my ($d, $part) = $f->($P->{_native_tensor}, $T->{_native_tensor}, $M->{_native_tensor}, $inv_den);
    return $d ? (__PACKAGE__->new($d, $P->{context}), __PACKAGE__->new($part, $P->{context})) : ();
}
sub softmax_ce_gpu {      # $T: etiquetas (sparse) o one-hot; $M opcional; partes = (pérdida, acierto) por fila
    my ($Z, $T, $M, $sparse, $inv_den) = @_;
    my $f = AI::Telar::Backend::XS->can('_tensor_softmax_ce_buf') or return;
    my ($d, $part) = $f->($Z->{_native_tensor}, $T->{_native_tensor}, ($M ? $M->{_native_tensor} : undef),
                          ($sparse ? 1 : 0), $inv_den);
    return $d ? (__PACKAGE__->new($d, $Z->{context}), __PACKAGE__->new($part, $Z->{context})) : ();
}
# Adam en el lugar sobre (θ, m, v) del Module. 1 si se hizo en GPU, 0 si no aplica.
sub adam_step_gpu {
    my ($th, $G, $M, $V, $lr, $b1, $b2, $eps, $c1, $c2, $wd) = @_;
    my $f = AI::Telar::Backend::XS->can('_tensor_adam_step_buf') or return 0;
    return $f->($th->{_native_tensor}, $G->{_native_tensor}, $M->{_native_tensor}, $V->{_native_tensor},
                $lr, $b1, $b2, $eps, $c1, $c2, $wd) ? 1 : 0;
}
# Optimizador fusionado del autograd (todos los parámetros en un envío). Devuelve (w'…, m'…, v'…) o ().
sub optim_step_multi {
    my ($class, $w, $g, $m, $v, $c1, $c2, $mode, $lr, $b1, $b2, $eps, $wd, $mom) = @_;
    return () unless @$w;
    my $ctx = $w->[0]{context};
    my @n = map { [ map { $_->{_native_tensor} } @$_ ] } $w, $g, $m, $v;
    my @r = AI::Telar::Backend::XS::_optim_step(@n, $c1, $c2, $mode, $lr, $b1, $b2, $eps, $wd, $mom);
    return () unless @r == 3 * @$w;
    return map { __PACKAGE__->new($_, $ctx) } @r;
}

# --------- Embedding y LayerNorm (paso 3a) ---------
# gather_rows(\@idx): self es una tabla [V, D]; devuelve [n, D] con las filas idx (enteros 0..V-1)
# índices como arrayref, o como PDL de enteros (sin pasar por una lista de Perl: con 2048 índices la lista y la
# validación costaban ~0,3 ms por llamada)
sub _idx_packed {   # -> (pack 'l*', n), validado contra 0..V-1
    my ($idx, $V, $who) = @_;
    if (blessed($idx) && $idx->isa('PDL')) {
        my $l = $idx->long->flat->sever;
        croak "$who: sin índices" unless $l->nelem;
        my ($mn, $mx) = $l->minmax;
        croak "$who: índice " . ($mn < 0 ? $mn : $mx) . " fuera de 0..@{[ $V - 1 ]}" if $mn < 0 || $mx >= $V;
        return (${ $l->get_dataref }, $l->nelem);
    }
    my @i = map { int } @$idx;
    croak "$who: sin índices" unless @i;
    for (@i) { croak "$who: índice $_ fuera de 0..@{[ $V - 1 ]}" if $_ < 0 || $_ >= $V }
    return (pack('l*', @i), scalar @i);
}

sub gather_rows {
    my ($self, $idx) = @_;
    my $s = $self->shape;
    croak "gather_rows: se espera una tabla [V, D], no [@$s]" unless @$s == 2;
    my ($ip, $n) = ref $idx ? _idx_packed($idx, $s->[0], 'gather_rows') : ($idx, length($idx) / 4);   # cadena: ya validada
    my $p = AI::Telar::Backend::XS::_tensor_gather_rows($self->{_native_tensor}, $ip);
    return ref($self)->new($p, $self->{context}) if $p;
    my @i = unpack('l*', $ip);
    AI::Telar::Backend::XS::fallback_hit('gather_rows') if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $T = _packed_pdl($self, 2);                                   # dims (D, V)
    my $y = $T->dice_axis(1, PDL->pdl(\@i)->long);
    return ref($self)->from_pdl_packed($y->float->sever, $self->{context}, [ scalar @i, $s->[1] ]);
}

# scatter_rows($V, \@idx): self es un gradiente [n, D]; devuelve [V, D] con la suma por índice
# (índices: arrayref, PDL de enteros, o el empaquetado 'l*' que devuelve _idx_packed, ya validado)
sub scatter_rows {
    my ($self, $V, $idx) = @_;
    my $s = $self->shape;
    my ($ip, $n) = ref $idx ? _idx_packed($idx, $V, 'scatter_rows') : ($idx, length($idx) / 4);
    croak "scatter_rows: se espera [n, D], no [@$s]" unless @$s == 2 && $s->[0] == $n;
    my $p = AI::Telar::Backend::XS::_tensor_scatter_rows_idx($self->{_native_tensor}, $ip, $V);   # CSR en C
    return ref($self)->new($p, $self->{context}) if $p;
    $idx = [ unpack('l*', $ip) ];
    AI::Telar::Backend::XS::fallback_hit('scatter_rows') if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $G = _packed_pdl($self, 2);                                   # dims (D, n)
    my $dT = PDL->zeroes($s->[1], $V);
    for my $n (0 .. $#$idx) { my $r = $dT->slice(":,($idx->[$n])"); $r += $G->slice(":,($n)") }
    return ref($self)->from_pdl_packed($dT->float->sever, $self->{context}, [ $V, $s->[1] ]);
}

# layer_norm(gamma => T[D], beta => T[D], eps => 1e-5): normaliza el último eje.
# En lista devuelve (Y, media [filas], 1/std [filas]) para el backward.
sub layer_norm {
    my ($self, %o) = @_;
    my $eps = $o{eps} // 1e-5;
    my ($g, $b) = @o{qw(gamma beta)};
    croak "layer_norm: gamma y beta van juntos" if defined($g) != defined($b);
    my @r = AI::Telar::Backend::XS::_tensor_layernorm_fwd($self->{_native_tensor},
                (defined $g ? $g->{_native_tensor} : undef), (defined $b ? $b->{_native_tensor} : undef), 0.0 + $eps);
    my @t;
    if (@r == 3) { @t = map { ref($self)->new($_, $self->{context}) } @r }
    else {
        AI::Telar::Backend::XS::fallback_hit('layer_norm') if AI::Telar::Backend::XS->can('fallback_hit');
        my $s = $self->shape; my $D = $s->[-1]; my $rows = 1; $rows *= $_ for @$s; $rows /= $D;
        my $x  = $self->view_as([ $rows, $D ]);
        my $mu = $x->reduce_mean(axis => -1, keepdims => 1);
        my $xc = $x->sub($mu);
        my $ri = $xc->square->reduce_mean(axis => -1, keepdims => 1)->add($eps)->rsqrt;
        my $y  = $xc->mul($ri);
        $y = $y->mul($g)->add($b) if defined $g;
        @t = ($y->view_as([@$s]), $mu->view_as([$rows]), $ri->view_as([$rows]));
    }
    return wantarray ? @t : $t[0];
}

sub layer_norm_backward {   # dX dado X, dY, gamma (o undef), media y 1/std del forward
    my ($self, $dY, $g, $mu, $ri) = @_;
    my $p = AI::Telar::Backend::XS::_tensor_layernorm_bwd($self->{_native_tensor}, $dY->{_native_tensor},
                (defined $g ? $g->{_native_tensor} : undef), $mu->{_native_tensor}, $ri->{_native_tensor});
    return ref($self)->new($p, $self->{context}) if $p;
    AI::Telar::Backend::XS::fallback_hit('layer_norm_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    my $s = $self->shape; my $D = $s->[-1]; my $rows = $mu->shape->[0];
    my $x  = $self->view_as([ $rows, $D ]); my $d = $dY->view_as([ $rows, $D ]);
    my $m1 = $mu->view_as([ $rows, 1 ]);    my $r1 = $ri->view_as([ $rows, 1 ]);
    my $h  = $x->sub($m1)->mul($r1);
    my $gh = defined $g ? $d->mul($g) : $d;
    my $dx = $gh->sub($gh->reduce_mean(axis => -1, keepdims => 1))
                ->sub($h->mul($gh->mul($h)->reduce_mean(axis => -1, keepdims => 1)))->mul($r1);
    return $dx->view_as([@$s]);
}


# LSTM / GRU fusionadas (2026-12-11). $Xp: preactivaciones del lado de x, [N,1,L,G·H] (x·W + b_x).
# rnn_seq(U => T[H,G·H], bh => T[G·H] (GRU), cell => 'lstm'|'gru', reverse => 0|1, N, L, H) -> (Hs [N,1,L,H], Cache)
# o lista vacía si el backend no la tiene (el llamador desenrolla en el tiempo).
sub rnn_seq {
    my ($self, %o) = @_;
    my @r = AI::Telar::Backend::XS::_tensor_rnn_seq_fwd($self->{_native_tensor}, $o{U}{_native_tensor},
                (defined $o{bh} ? $o{bh}{_native_tensor} : undef), ($o{cell} eq 'gru' ? 1 : 0), ($o{reverse} ? 1 : 0),
                @o{qw(N L H)});
    return @r == 2 ? map { ref($self)->new($_, $self->{context}) } @r : ();
}
# $dH->rnn_seq_backward(cache => , U => , cell, reverse, N, L, H): $dH [N,1,L,H] o [N,1,1,H] (solo el último paso)
# -> (dXp, dZh) [N,1,L,G·H], o lista vacía si el backend no la tiene.
sub rnn_seq_backward {
    my ($self, %o) = @_;
    my @r = AI::Telar::Backend::XS::_tensor_rnn_seq_bwd($self->{_native_tensor}, $o{cache}{_native_tensor}, $o{U}{_native_tensor},
                ($o{cell} eq 'gru' ? 1 : 0), ($o{reverse} ? 1 : 0), @o{qw(N L H)});
    return @r == 2 ? map { ref($self)->new($_, $self->{context}) } @r : ();
}
sub pow     { $_[0]->_ew2($_[1], 'pow') }
sub maximum { $_[0]->_ew2($_[1], 'maximum') }
sub minimum { $_[0]->_ew2($_[1], 'minimum') }
sub gt      { $_[0]->_ew2($_[1], 'gt') }
sub lt      { $_[0]->_ew2($_[1], 'lt') }
sub eq      { $_[0]->_ew2($_[1], 'eq') }

# --------- API pública: add/sub/mul/div/sqrt ---------
sub add {
    my ($self,$other)=@_;
    return $self->_ew2($other, 'add') unless ref $other;
    $self->_validate_tensor($other);

    # bias por canal: [..., C] + [C]  (lo usa Module en cada capa con bias)
    {
        my ($sa, $sb) = ($self->shape, $other->shape);
        if (@$sb == 1 && @$sa >= 1 && $sb->[0] == $sa->[-1] && AI::Telar::Backend::XS->can('_tensor_bias_add')) {
            my $native = AI::Telar::Backend::XS::_tensor_bias_add($self->{_native_tensor}, $other->{_native_tensor});
            return ref($self)->new($native, $self->{context}) if $native;
        }
    }

    return $self->_ew2($other, 'add');   # broadcast general (GPU, o PDL si no hay GPU)
}

sub sub {
    my ($self,$other)=@_;
    return $self->_ew2($other, 'sub') unless ref $other;
    $self->_validate_tensor($other);

    return $self->_ew2($other, 'sub');
}

sub mul {
    my ($self,$other)=@_;
    return $self->_ew2($other, 'mul') unless ref $other;
    $self->_validate_tensor($other);

    return $self->_ew2($other, 'mul');
}

sub div { my ($self,$other)=@_;
    return $self->_ew2($other, 'div') unless ref $other;
    $self->_validate_tensor($other);
    return $self->_ew2($other, 'div');
}

sub sqrt { my ($self)=@_;
    return $self->_ew1('sqrt');
}

# ===========================================


=head2 instance_norm

  my $y = $x->instance_norm(
      gamma      => \@gamma | $gamma_tensor | $scalar | undef,
      beta       => \@beta  | $beta_tensor  | $scalar | undef,
      eps        => 1e-5,
      use_affine => 1,
  );

Normalización por instancia en NHWC. Para cada (n,c):
  mean = sum(x[n,:,:,c]) / (H*W)
  var  = sum((x-mean)^2) / (H*W)
  x̂    = (x - mean) / sqrt(var + eps)
  y    = gamma[c]*x̂ + beta[c]    (si use_affine)

=over 4

=item * Formatos de C<gamma>, C<beta>:

- Escalar: se expande a [C] (gamma=1, beta=0 típicamente).  
- ArrayRef: longitud C.  
- Tensor: 1D [C] o 4D [1,1,1,C].

=item * Requisitos

- Entrada: rank-4 NHWC (N,H,W,C).  
- Si C<use_affine> es 1, ambos C<gamma> y C<beta> deben estar definidos (o serán rellenados a 1/0).  

=item * Backend

- GPU (Metal) por defecto; cae a CPU si el pipeline no está disponible.  
- Variables de entorno:
  - C<AI_METAL_IN_CONFIRM=1> imprime ruta (GPU/CPU) por llamada.
  - C<METAL_ML_DEBUG=1> habilita logs detallados.

=back

=cut

# helpers utiles para instance norm 
sub _av_ones  { my ($c,$v)=@_; $v//=1.0; [ ($v) x $c ] }
sub _av_zeros { my ($c)=@_;              [ (0.0) x $c ] }

sub instance_norm {
    my ($self, @args) = @_;

    # --- Validación de entrada ---
    my $shape = $self->shape;
    die "instance_norm: entrada debe ser 4D (NHWC)" unless @$shape == 4;
    my ($N,$H,$W,$C) = @$shape;

    # Delegar a named-args si corresponde
    if (@args == 1 && ref($args[0]) eq 'HASH') {
        my %opt = %{ $args[0] };
        return $self->instance_norm_named(%opt);
    }
    if (@args >= 2 && !ref($args[0]) && $args[0] =~ /^(gamma|beta|eps|use_affine)$/) {
        my %opt = @args;
        return $self->instance_norm_named(%opt);
    }

    # Posicional: ($gamma, $beta, [ $eps | pares ])
    my ($gamma, $beta, @rest) = @args;

    my $eps = 1e-5;
    my $use_affine;
    if (@rest == 1 && !ref($rest[0])) {
        $eps = 0.0 + $rest[0];
    } elsif (@rest % 2 == 0 && @rest > 0) {
        my %opt = @rest;
        $eps = exists $opt{eps} ? 0.0 + ($opt{eps} // $eps) : $eps;
        $use_affine = $opt{use_affine} if exists $opt{use_affine};
    }

    # Si no especificaron use_affine, dedúcelo de gamma/beta
    if (!defined $use_affine) {
        $use_affine = (defined $gamma) || (defined $beta) ? 1 : 0;
    }

    # Si no hay affine: pasa punteros nulos si tu XS lo permite
    if (!$use_affine) {
        die "XS '_tensor_instance_norm_forward' no disponible"
            unless AI::Telar::Backend::XS->can('_tensor_instance_norm_forward');
        my $out_ptr = AI::Telar::Backend::XS::_tensor_instance_norm_forward(
            $self->{_native_tensor},
            undef, undef,   # gamma/beta nulos => sin affine
            $eps,
            0               # use_affine=0
        );
        die "instance_norm_native (no affine): failed" unless $out_ptr;
        return ref($self)->_from_native($out_ptr, $self->{context});
    }

    # --- Con affine: normalizar a tensores [C] sin copias innecesarias ---
    my $to_tensor_C = sub {
        my ($v, $fill_default) = @_;
        # sin valor => constante
        if (!defined $v) {
            my $arr = [ ($fill_default) x $C ];
            return ref($self)->from_array($arr, $self->{context})->reshape([$C]);
        }
        # ARRAY [C]
        if (ref($v) eq 'ARRAY') {
            die "instance_norm: array debe tener $C elementos" unless @$v == $C;
            return ref($self)->from_array($v, $self->{context})->reshape([$C]);
        }
        # TENSOR [C] o [1,1,1,C]
        if (blessed($v) && $v->isa(__PACKAGE__)) {
            my $sh = $v->shape;
            if (@$sh == 1 && $sh->[0] == $C) {
                return $v;  # usar tal cual (sin copia)
            }
            if (@$sh == 4 && $sh->[0]==1 && $sh->[1]==1 && $sh->[2]==1 && $sh->[3]==$C) {
                # dup + reshape para no mutar el tensor del usuario
                my $flat = $v->to_array_flat;
                return ref($self)->from_array($flat, $self->{context})->reshape([$C]);
            }
            die "instance_norm: tensor shape debe ser [C] o [1,1,1,C], recibido [@{$sh}]";
        }
        # Escalar
        my $arr = [ ($v+0.0) x $C ];
        return ref($self)->from_array($arr, $self->{context})->reshape([$C]);
    };

    my $gamma_T = $to_tensor_C->($gamma, 1.0);
    my $beta_T  = $to_tensor_C->($beta,  0.0);

    die "XS '_tensor_instance_norm_forward' no disponible"
        unless AI::Telar::Backend::XS->can('_tensor_instance_norm_forward');

    my $out_ptr = AI::Telar::Backend::XS::_tensor_instance_norm_forward(
        $self->{_native_tensor},
        $gamma_T->{_native_tensor},
        $beta_T->{_native_tensor},
        $eps,
        1  # use_affine
    );
    die "instance_norm_native: failed" unless $out_ptr;
    return ref($self)->_from_native($out_ptr, $self->{context});
}

# Wrapper con named args: acepta escalar/ARRAY/Tensor y normaliza a ARRAY [C]
sub instance_norm_named {
    my ($self, %opt) = @_;
    my $eps = defined $opt{eps} ? $opt{eps} : 1e-5;

    my $shape = $self->shape;
    die "instance_norm_named: entrada debe ser 4D (NHWC)" unless @$shape == 4;
    my $C = $shape->[3];

    my $to_arrayC = sub {
        my ($v, $fill) = @_;
        # Sin valor -> llena con constante
        unless (defined $v) { return [ ($fill) x $C ]; }
        # ARRAY [C]
        if (ref($v) eq 'ARRAY') {
            die "instance_norm_named: array debe tener $C elementos" unless @$v == $C;
            return $v;
        }
        # Tensor [C] o [1,1,1,C]
        if (blessed($v) && $v->isa(__PACKAGE__)) {
            my $sh = $v->shape;
            my $ok = (@$sh==1 && $sh->[0]==$C)
                  || (@$sh==4 && $sh->[0]==1 && $sh->[1]==1 && $sh->[2]==1 && $sh->[3]==$C);
            die "instance_norm_named: tensor shape debe ser [C] o [1,1,1,C], recibido [@{$sh}]" unless $ok;
            my $flat = $v->to_array_flat; # longitud C en ambos casos
            return $flat;
        }
        # Escalar -> replica a [C]
        return [ ($v+0.0) x $C ];
    };

    my $gamma_arr = $to_arrayC->($opt{gamma}, 1.0);
    my $beta_arr  = $to_arrayC->($opt{beta},  0.0);

    my $y = $self->instance_norm($gamma_arr, $beta_arr, $eps);
    # relu=>1: antes se ignoraba en silencio
    return $opt{relu} ? $y->relu : $y;
}


# Helpers planos para tests (operan con arrayrefs planas):
sub instance_norm_forward_flat {
  my ($x_flat, $gamma, $beta, $N,$H,$W,$C,$eps) = @_;
  my $ctx = AI::Telar::Backend::context();
  my $X = __PACKAGE__->from_array([@$x_flat], $ctx, [$N,$H,$W,$C]);
  return $X->instance_norm(gamma => $gamma, beta => $beta, eps => $eps // 1e-5)->to_array_flat;
}

sub instance_norm_backward_flat {   # -> (dx, dgamma, dbeta) como arrayrefs planos
  my ($x_flat, $dy_flat, $gamma, $beta, $N,$H,$W,$C,$eps) = @_;
  my $ctx = AI::Telar::Backend::context();
  my $X  = __PACKAGE__->from_array([@$x_flat],  $ctx, [$N,$H,$W,$C]);
  my $dY = __PACKAGE__->from_array([@$dy_flat], $ctx, [$N,$H,$W,$C]);
  my $G  = __PACKAGE__->from_array([@$gamma],   $ctx, [$C]);
  return map { $_->to_array_flat } $X->instance_norm_bwd($dY, gamma => $G, eps => $eps // 1e-5);
}

# ======== Backward helpers con nombres estables ========

# Conv2D backward (dX, dW, db) para padding='SAME'/'VALID' (stride entero)
sub conv2d_backward_all {
  my ($self, $dY, $K, %opt) = @_;
  my $stride = $opt{stride} // [1,1];
  my $pad    = $opt{padding} // 'VALID';

  # Llamadas XS reales (GPU) — AJUSTA nombres si difieren
  my $dX = AI::Telar::Backend::Metal::_conv2d_backward_dX(
              $self->{_native_tensor}, $dY->{_native_tensor}, $K->{_native_tensor},
              $stride->[0], $stride->[1], $pad);                       # <-- AJUSTA SI TU XS SE LLAMA DISTINTO
  my $dW = AI::Telar::Backend::Metal::_conv2d_backward_dW(
              $self->{_native_tensor}, $dY->{_native_tensor}, $K->{_native_tensor},
              $stride->[0], $stride->[1], $pad);                       # <-- AJUSTA
  my $db = AI::Telar::Backend::Metal::_conv2d_backward_db(
              $dY->{_native_tensor});                                  # <-- AJUSTA

  return ( __PACKAGE__->new($dX,$self->{context}),
           __PACKAGE__->new($dW,$self->{context}),
           __PACKAGE__->new($db,$self->{context}) );
}

# Conv2D backward cuando el forward tuvo ReLU fusionada (conv(relu=1))
sub conv2d_backward_all_relu {
  my ($self, $dY, $K, %opt) = @_;
  my $stride = $opt{stride} // [1,1];
  my $pad    = $opt{padding} // 'VALID';

  my $dX = AI::Telar::Backend::Metal::_conv2d_backward_dX_relu(
              $self->{_native_tensor}, $dY->{_native_tensor}, $K->{_native_tensor},
              $stride->[0], $stride->[1], $pad);                       # <-- AJUSTA (si tu XS separa ReLU o no)
  my $dW = AI::Telar::Backend::Metal::_conv2d_backward_dW(
              $self->{_native_tensor}, $dY->{_native_tensor}, $K->{_native_tensor},
              $stride->[0], $stride->[1], $pad);                       # <-- AJUSTA
  my $db = AI::Telar::Backend::Metal::_conv2d_backward_db(
              $dY->{_native_tensor});                                  # <-- AJUSTA
  return ( __PACKAGE__->new($dX,$self->{context}),
           __PACKAGE__->new($dW,$self->{context}),
           __PACKAGE__->new($db,$self->{context}) );
}

# InstanceNorm backward: devuelve (dx, dgamma[], dbeta[])
sub instance_norm_backward {
  my ($self, $y, $gamma_av, $beta_av, $eps) = @_;
  $eps //= 1e-5;

  # XS devuelve nativos para dx y AVs para dgamma/dbeta
  my ($dx_nt, $dg_av, $db_av) = AI::Telar::Backend::Metal::_instance_norm_backward(
        $self->{_native_tensor},         # x o z (según cómo implementaste)
        $y->{_native_tensor},            # y del forward
        $gamma_av, $beta_av, $eps);      # <-- AJUSTA orden si difiere

  my $dx = __PACKAGE__->new($dx_nt, $self->{context});
  return ($dx, $dg_av, $db_av);
}

# ============================
# ACTIVACIONES
# ============================

=head2 relu()

Aplica ReLU. dZ = dY * (Z > 0)

=head2 softmax()

Aplica Softmax (por filas para 2D).

=cut

sub _get_native_tensor { $_[0]{_native_tensor} }

sub softmax { my ($self)=@_; return $self->_unary_operation('softmax') }
sub log { my ($self) = @_; return $self->_unary_operation('log'); } # log natural (ln)

sub sigmoid {
    my ($self) = @_;
    if (my $p = AI::Telar::Backend::XS::_tensor_ew_unary($self->{_native_tensor}, 4, 0.0)) { return ref($self)->new($p, $self->{context}) }
    return _ew1_pdl($self, 'sigmoid');
}

sub tanh {
    my ($self) = @_;
    if (my $p = AI::Telar::Backend::XS::_tensor_ew_unary($self->{_native_tensor}, 5, 0.0)) { return ref($self)->new($p, $self->{context}) }
    return _ew1_pdl($self, 'tanh');
}

# Derivada de ReLU
# dZ = dY * (Z > 0)
# Z = ReLU(X) => Z[i]=max(0,X[i])

# --- ReLU con intento XS y fallback Perl ---
sub relu {
    my ($self) = @_;
    my $ctx = $self->{context};
    my $x_native = $self->{_native_tensor};

    # usar SIEMPRE la versión XS
    if (AI::Telar::Backend::XS->can('_tensor_relu_forward')) {
        my $native = AI::Telar::Backend::XS::_tensor_relu_forward($x_native);
        die "relu: XS devolvió NULL" unless $native;
        return ref($self)->new($native, $ctx);
    }

    # NO hay fallback aquí
    die "relu: '_tensor_relu_forward' no disponible en esta build";
}

# ReLU backward: dY * (X > 0)
sub relu_backward {
    my ($self, $dY) = @_;
    die "relu_backward: need dY tensor"
      unless Scalar::Util::blessed($dY) && $dY->isa(__PACKAGE__);

    my $sx = $self->shape;   # shape de X
    my $sy = $dY->shape;

    my $nx = $self->size;
    my $ny = $dY->size;

    # ahora somos estrictos:
    if (join(',', @$sx) ne join(',', @$sy)) {
        die sprintf(
            "relu_backward: shape mismatch X=[%s] dY=[%s] (numel %d vs %d). ".
            "Re-shapea dY antes de llamar a relu_backward.",
            join(',', @$sx), join(',', @$sy), $nx, $ny
        );
    }

    # --- Intenta la ruta XS (GPU/CPU nativa) ---
    if (AI::Telar::Backend::XS->can('_tensor_relu_backward')) {
        my $out_ptr;
        my $err;
        {
            local $@;
            $out_ptr = eval {
                AI::Telar::Backend::XS::_tensor_relu_backward(
                    $self->{_native_tensor},
                    $dY->{_native_tensor}
                )
            };
            $err = $@;
        }
        if ($out_ptr) {
            return __PACKAGE__->_from_native($out_ptr, $self->{context});
        }
        warn "[relu_backward XS] $err" if $err && $ENV{METAL_ML_DEBUG};
    }

    # --- Fallback Perl ---
    my $a  = $self->to_array_flat;   # X (Z1)
    my $dy = $dY->to_array_flat;     # misma forma
    my @dx = map { $a->[$_] > 0 ? $dy->[$_] : 0 } 0..$#$a;
    return __PACKAGE__->from_array(\@dx, $self->{context})->reshape($sx);
}

# --- ReLU backward in-place ---
# Modifica dY en el sitio: dY := dY * (X > 0).
# Devuelve $dY (mismo objeto) si la ruta XS existe; cae a un fallback que
# preserva el contrato "in-place" copiando el resultado de vuelta a dY.
sub relu_backward_inplace {
    my ($self, $dY) = @_;
    die "relu_backward_inplace: need dY tensor"
      unless Scalar::Util::blessed($dY) && $dY->isa(__PACKAGE__);

    my $sx = $self->shape;   # shape de X
    my $sy = $dY->shape;

    # --- Normaliza dY: si difiere la forma pero coincide el numel, re-shapea ---
    my $nx = $self->size;
    my $ny = $dY->size;
    if (join(',', @$sx) ne join(',', @$sy)) {
        die sprintf("relu_backward_inplace: dims mismatch (numel %d != %d)", $nx, $ny)
            unless $nx == $ny;
        $dY = $dY->reshape($sx);         # re-shape ANTES del XS
    }

    # Sin ruta in-place: devuelve dY·(X>0) en un tensor nuevo (GPU)
    return $dY->mul($self->gt(0));

    # --- Fallback Perl ---
    # Calcula out = dY * (self>0) y copia el resultado de vuelta a dY si hay helper XS;
    # de lo contrario devuelve un nuevo tensor (no estrictamente in-place).
    my $a  = $self->to_array_flat;   # X (Z1)
    my $gy = $dY->to_array_flat;     # ya con misma forma que X
    my @dx = map { $a->[$_] > 0 ? $gy->[$_] : 0 } 0..$#$a;

    my $tmp = __PACKAGE__->from_array(\@dx, $self->{context})->reshape($sx);

    if (AI::Telar::Backend::Metal->can('_tensor_copy_from')) {
        # Copia datos tmp -> dY conservando el objeto/origen de memoria de dY
        AI::Telar::Backend::Metal::_tensor_copy_from(
            $dY->{_native_tensor}, $tmp->{_native_tensor}
        );
        return $dY;
    }

    # Último recurso: devolver el nuevo tensor
    return $tmp;
}

# ============================
# REDUCCIONES
# ============================

=head2 sum(axes)

Suma global (por ahora ignora axes).

=cut

# versiones XS
# versiones Perl (usa add_scalar stub)
sub sum {
    my ($self, $axes) = @_;
    $axes //= [];

    my $ctx   = $self->{context};
    my $shape = $self->shape;

    # Con ejes: reducción en GPU (paso 1c), sin dimensiones mantenidas
    if (ref($axes) eq 'ARRAY' && @$axes) {
        return $self->_reduce('sum', axis => $axes, keepdims => 0);
    }
    # --- Soporte mínimo de ejes (lo necesario para la MLP) ---
    if (ref($axes) eq 'ARRAY' && @$axes == 1) {
        my $axis = $axes->[0];

        # 2D: [B,H]
        if (@$shape == 2) {
            my ($B,$H) = @$shape;
            my $m = $self->to_array;

            # sum over axis=0 -> [H] (col-wise)
            if ($axis == 0) {
                my @out = (0) x $H;
                for my $i (0..$B-1) {
                    for my $j (0..$H-1) { $out[$j] += 0.0 + $m->[$i][$j]; }
                }
                return __PACKAGE__->from_array(\@out, $ctx);
            }
            # sum over axis=1 -> [B] (row-wise)
            elsif ($axis == 1) {
                my @out = (0) x $B;
                for my $i (0..$B-1) {
                    my $s = 0;
                    for my $j (0..$H-1) { $s += 0.0 + $m->[$i][$j]; }
                    $out[$i] = $s;
                }
                return __PACKAGE__->from_array(\@out, $ctx);
            }
        }

        # 1D: [N] -> [1]
        if (@$shape == 1 && $axis == 0) {
            my $v = $self->to_array;
            my $s = 0; $s += 0.0 + $_ for @$v;
            return __PACKAGE__->from_array([$s], $ctx);
        }
    }

    # --- suma global: tensor [1] (reducción en GPU) ---
    return $self->_reduce('sum');
}

sub mean {
  my ($self, $axes) = @_;   # $axes ignorado (media total, como número Perl)
  return unpack('f', $self->_reduce('mean')->to_packed);
}

sub max  { my ($self,$axes)=@_; $axes//= [];
  return $self->_reduce('max');                              # máximo total, tensor [1]
}

sub pow2 { my ($self) = @_; return $self->mul($self) }   # conveniencia
sub mse  { my ($self, $other) = @_; return $self->sub($other)->mul($self->sub($other))->mean() }

# Devuelve el escalar de un tensor 1x1 (útil para métricas)
sub item {
  my ($self) = @_;
  my $sh = $self->shape;
  die "item() requiere tensor de 1 elemento, shape=@$sh"
      unless @$sh == 1 && $sh->[0] == 1;
  my $arr = $self->to_array;
  # Dependiendo de cómo devuelva to_array, ajusta el acceso:
  return (ref($arr) eq 'ARRAY') ? ($arr->[0] + 0.0) : ($arr + 0.0);
}

# mean_tensor() → tensor [1] con la media total
sub mean_tensor {
  my ($self, $axes) = @_;
  $axes //= [];
  return $self->_reduce('mean');                             # media total, tensor [1]
}


# ============================
# OPERACIONES escalares y helpers.
# faltan sus SUBS en XS
# ==========================


# --- Escalares sin XS: rellenamos un flat y sumamos/multiplicamos ---

sub add_scalar { my ($self, $s) = @_; return $self->_ew2(0.0 + $s, 'add') }   # broadcast de un escalar [1]

sub mul_scalar { my ($self, $s) = @_; return $self->_ew2(0.0 + $s, 'mul') }   # broadcast de un escalar [1]


# # ----- resta -----


# ============================
# POPERACIONES CONVOLUCIONALES Y POOLING
# ============================

=head2 conv2d(weights, %options)

Aplica convolución 2D (NHWC, N debe ser 1).

Opciones:
  stride  => [sH, sW]              (default [1,1])
  padding => 'VALID' | 'SAME' 
             | [padTop,padLeft,padBottom,padRight]   (default 'VALID')
  bias    => arrayref (opcional)
  relu    => 0|1                    (default 0)

=cut

sub conv2d {
    my ($self, $weights, %opts) = @_;

    my $ctx_native = $self->{context}->_get_native_context;
    my ($N,$H,$W,$C)        = @{ $self->shape4d };
    my ($KH,$KW,$Cin,$Cout) = @{ $weights->shape4d };
    die "conv2d: Cin mismatch ($Cin != $C)" if $Cin != $C;

    my $stride = $opts{stride} // [1,1];
    my ($sH,$sW) = @$stride;

    # --- padding ---
    my ($pT,$pL,$pB,$pR) = (0,0,0,0);
    if (exists $opts{padding}) {
        if (!ref($opts{padding})) {
            my $p = uc $opts{padding};
            if    ($p eq 'SAME')  { ($pT,$pL,$pB,$pR) = (-1,-1,-1,-1) }
            elsif ($p eq 'VALID') { ($pT,$pL,$pB,$pR) = (0,0,0,0)     }
            else { die "conv2d: padding desconocido '$p'" }
        } elsif (ref($opts{padding}) eq 'ARRAY') {
            ($pT,$pL,$pB,$pR) = @{ $opts{padding} };
        } else {
            die "conv2d: padding debe ser cadena o arrayref";
        }
    }

    # --- activación pedida por el usuario ---
    my $act_req  = undef;    # 'relu'|'leaky'|'sigmoid'|'tanh'
    my $leaky_al = 0.01;
    if (defined $opts{activation}) {
        $act_req = lc $opts{activation};
        $leaky_al = $opts{alpha} if defined $opts{alpha};
    } elsif ($opts{relu}) {
        $act_req = 'relu';
    }

    # 1x1 sin stride, relleno ni dilatación (así se arman las capas densas, DSL::FullyConnected): es un matmul
    # [N*H*W, Cin] x [Cin, Cout] sobre vistas, sin copiar. Con el kernel de convolución era hasta 16 veces más
    # lento (examples/genomica/06_ops_gpu_telar.pl).
    if (_mm_1x1($KH, $KW, $sH, $sW, $pT, $pL, $pB, $pR, _parse_dilation(%opts))
        && (!defined $act_req || $act_req =~ /^(relu|leaky|sigmoid|tanh)$/)) {
        my $y = $self->view_as([ $N * $H * $W, $C ])->matmul($weights->view_as([ $Cin, $Cout ]));
        $y = $y->add($opts{bias}) if $opts{bias};
        if (defined $act_req) {
            $y = $act_req eq 'relu'  ? $y->relu
               : $act_req eq 'leaky' ? $y->leaky_relu($leaky_al // 0.01)
               : $act_req eq 'sigmoid' ? $y->sigmoid : $y->tanh;
        }
        return $y->reshape([ $N, $H, $W, $Cout ]);                  # en su lugar: el resultado es nuevo y queda dueño de su buffer
    }

    # fase 3: GPU sobre buffers (fp32 exacto, sin arreglos Perl, bias+act en el kernel, N >= 1)
    if (AI::Telar::Backend::XS->can('_tensor_conv2d_buf')) {
        my %AT = (relu => 1, leaky => 2, sigmoid => 3, tanh => 4);
        my $at = defined $act_req ? ($AT{$act_req} // -1) : 0;
        if ($at >= 0) {
            my $native = AI::Telar::Backend::XS::_tensor_conv2d_buf(
                $self->{_native_tensor}, $weights->{_native_tensor},
                ($opts{bias} ? $opts{bias}->{_native_tensor} : undef),
                $sH, $sW, $pT, $pL, $pB, $pR, $at, ($leaky_al // 0.01), _parse_dilation(%opts));
            return ref($self)->new($native, $self->{context}) if $native;
        }
    }
    { my ($dh,$dw) = _parse_dilation(%opts);
      die "conv2d: dilatación [$dh,$dw] requiere MPSGraph (macOS 12+, conv_backend 1)\n" if $dh > 1 || $dw > 1; }

    die "conv2d: la ruta GPU (_tensor_conv2d_buf) no aplicó a esta configuración"
        . (defined $act_req ? " (activación '$act_req')" : '') . "\n";
}

# ¿la convolución es un matmul? kernel 1x1, stride 1, sin relleno (SAME en 1x1 tampoco rellena), sin dilatación.
# $MM_1X1 = 0 vuelve al kernel de convolución (para comparar en el mismo proceso).
our $MM_1X1 = 1;
sub _mm_1x1 {
    my ($KH, $KW, $sH, $sW, $pT, $pL, $pB, $pR, $dh, $dw) = @_;
    return $MM_1X1 && $KH == 1 && $KW == 1 && $sH == 1 && $sW == 1 && $dh == 1 && $dw == 1
        && !grep { $_ > 0 } $pT, $pL, $pB, $pR;
}

# --- helpers internos coherentes para stride/padding, usado en conv2d_backward ---
# dilatación: dilation => [dh,dw] | d  (1 = conv normal). Solo la ruta MPSGraph la soporta.
sub _parse_dilation {
    my (%opts) = @_;
    my $d = $opts{dilation} // $opts{dilate} // [1,1];
    return ref($d) ? @$d : ($d, $d);
}

sub _parse_stride_padding {
    my (%opts) = @_;
    my ($sH,$sW) = do {
        my $st = $opts{stride} // [1,1];
        ref($st) ? @$st : ($st,$st)
    };
    my ($pT,$pL,$pB,$pR) = (0,0,0,0);  # VALID por defecto
    if (exists $opts{padding}) {
        my $p = $opts{padding};
        if (!ref($p)) {
            my $P = uc($p);
            if ($P eq 'SAME')  { ($pT,$pL,$pB,$pR) = (-1,-1,-1,-1) }
            elsif ($P eq 'VALID') { ($pT,$pL,$pB,$pR) = (0,0,0,0) }
            else { die "conv2d_backward_*: padding must be 'SAME','VALID' or [t,l,b,r]"; }
        } elsif (ref($p) eq 'ARRAY') {
            ($pT,$pL,$pB,$pR) = @$p;
        } else {
            die "conv2d_backward_*: padding must be 'SAME','VALID' or [t,l,b,r]";
        }
    }
    return ($sH,$sW,$pT,$pL,$pB,$pR);
}

# ============================
# BACKWARD (gradientes)
# ============================

# -------- dX: grad wrt input (legacy AV*) --------
# -------- dX: grad wrt input --------
sub conv2d_backward_dx {
    my ($self, $W, $dY, %opts) = @_;
    $self->_validate_tensor($W);
    $self->_validate_tensor($dY);

    my ($N,$H,$W_in,$Cin)     = @{ $self->shape4d };
    my ($KH,$KW,$CinK,$CoutK) = @{ $W->shape4d };
    my ($N2,$OH,$OW,$Cout)    = @{ $dY->shape4d };
    die "conv2d_backward_dx: batch mismatch"  unless $N==$N2;
    die "conv2d_backward_dx: CinK!=Cin"       unless $CinK==$Cin;
    die "conv2d_backward_dx: CoutK!=Cout"     unless $CoutK==$Cout;

    my ($sH,$sW,$pT,$pL,$pB,$pR) = _parse_stride_padding(%opts);

    # 1x1 (capas densas): dX = dY · Wᵀ
    if (_mm_1x1($KH, $KW, $sH, $sW, $pT, $pL, $pB, $pR, _parse_dilation(%opts))) {
        return $dY->view_as([ $N * $OH * $OW, $Cout ])->matmul($W->view_as([ $Cin, $Cout ]), transpose_b => 1)
                  ->reshape([ $N, $H, $W_in, $Cin ]);
    }

    # fase C.1: GPU sobre buffers (sin arreglos Perl, N >= 1)
    if (AI::Telar::Backend::XS->can('_tensor_conv2d_backward_dx_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_conv2d_backward_dx_buf(
            $dY->{_native_tensor}, $W->{_native_tensor}, $H, $W_in, $sH, $sW, $pT, $pL, $pB, $pR, _parse_dilation(%opts));
        return AI::Telar::Backend::Native::Tensor->_from_native($native, $self->{context}) if $native;
    }
    { my ($dh,$dw) = _parse_dilation(%opts);
      die "conv2d_backward_dx: dilatación [$dh,$dw] requiere MPSGraph (macOS 12+, conv_backend 1)\n" if $dh > 1 || $dw > 1; }

    return ($self->_conv2d_bwd_cpu($W, $dY, %opts))[0];   # respaldo CPU: referencia en Perl
}

# -------- dW: grad wrt filter --------
sub conv2d_backward_dw {
    my ($self, $W, $dY, %opts) = @_;
    $self->_validate_tensor($W);
    $self->_validate_tensor($dY);

    my ($N,$H,$Wi,$Cin)    = @{ $self->shape4d };
    my ($KH,$KW,$CinK,$Co) = @{ $W->shape4d };
    my ($N2,$OH,$OW,$Co2)  = @{ $dY->shape4d };
    die "conv2d_backward_dw: batch mismatch"  unless $N==$N2;
    die "conv2d_backward_dw: CinK!=Cin"       unless $CinK==$Cin;
    die "conv2d_backward_dw: Cout mismatch"   unless $Co==$Co2;

    my ($sH,$sW,$pT,$pL,$pB,$pR) = _parse_stride_padding(%opts);

    # 1x1 (capas densas): dW = Xᵀ · dY, con la suma sobre N*H*W dentro del matmul
    if (_mm_1x1($KH, $KW, $sH, $sW, $pT, $pL, $pB, $pR, _parse_dilation(%opts))) {
        my $M = $N * $H * $Wi;
        return $self->view_as([ $M, $Cin ])->matmul($dY->view_as([ $M, $Co ]), transpose_a => 1)
                    ->reshape([ 1, 1, $Cin, $Co ]);
    }

    # fase 2: GPU sobre buffers (sin arreglos Perl, suma sobre el batch N >= 1)
    if (AI::Telar::Backend::XS->can('_tensor_conv2d_backward_dw_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_conv2d_backward_dw_buf(
            $self->{_native_tensor}, $dY->{_native_tensor}, $KH, $KW, $sH, $sW, $pT, $pL, $pB, $pR, _parse_dilation(%opts));
        return AI::Telar::Backend::Native::Tensor->_from_native($native, $self->{context}) if $native;
    }
    { my ($dh,$dw) = _parse_dilation(%opts);
      die "conv2d_backward_dw: dilatación [$dh,$dw] requiere MPSGraph (macOS 12+, conv_backend 1)\n" if $dh > 1 || $dw > 1; }

    return ($self->_conv2d_bwd_cpu($W, $dY, %opts))[1];   # respaldo CPU: referencia en Perl
}

# (dX, dW) con AI::Telar::Backward::conv2d_bwd (Perl puro; solo si la GPU no aplica)
sub _conv2d_bwd_cpu {
    my ($self, $W, $dY, %opts) = @_;
    AI::Telar::Backend::XS::fallback_hit('conv2d_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my ($xs, $ws, $ys) = ($self->shape4d, $W->shape4d, $dY->shape4d);
    my $st = $opts{stride} // [1, 1]; $st = [$st, $st] unless ref $st;
    my ($dx, $dw) = AI::Telar::Backward::conv2d_bwd($self->to_array_flat, $xs, $W->to_array_flat, $ws,
                        $dY->to_array_flat, $ys, $st, $opts{padding} // 'VALID', [ _parse_dilation(%opts) ]);
    return (ref($self)->from_array($dx, $self->{context}, [@$xs]), ref($self)->from_array($dw, $self->{context}, [@$ws]));
}

# -------- db: grad wrt bias --------
sub conv2d_backward_db {
    my ($self, $dY) = @_;
    $self->_validate_tensor($dY);
    my ($N,$OH,$OW,$Cout) = @{ $dY->shape4d };
    # fase C.2: GPU (suma por canal sobre buffers)
    if (AI::Telar::Backend::XS->can('_tensor_reduce_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_reduce_ch_buf($dY->{_native_tensor});
        return AI::Telar::Backend::Native::Tensor->_from_native($native, $self->{context}) if $native;
    }

    return $dY->reduce_channels;                       # tiene su propio respaldo
}


# ============================
# Fase C.2: reducciones del backward (GPU con caída a la referencia host)
# ============================

# Suma por canal (último eje): [..., C] -> [C]
sub reduce_channels {
    my ($self) = @_;
    if (AI::Telar::Backend::XS->can('_tensor_chsum_buf')) {               # reducción paralela por canal
        my $native = AI::Telar::Backend::XS::_tensor_chsum_buf($self->{_native_tensor});
        return ref($self)->new($native, $self->{context}) if $native;
    }
    if (AI::Telar::Backend::XS->can('_tensor_reduce_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_reduce_ch_buf($self->{_native_tensor});
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('reduce_ch') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $C = $self->shape->[-1];
    return ref($self)->from_array(AI::Telar::Backward::sum_channels($self->to_array_flat, $C), $self->{context}, [$C]);
}

# Backward de InstanceNorm: ($dX, $dGamma, $dBeta) = $x->instance_norm_bwd($dY, gamma=>$g, eps=>1e-5, relu_y=>$y)
#   $self = x (entrada de la IN). gamma Tensor [C] o undef (=1).
#   relu_y: salida de una ReLU aplicada tras la IN; el kernel usa dY·[y>0] (ReLU backward fusionado).
sub instance_norm_bwd {
    my ($self, $dY, %o) = @_;
    my $eps = $o{eps} // 1e-5;
    my $g   = $o{gamma};
    my $ym  = $o{relu_y};
    if (AI::Telar::Backend::XS->can('_tensor_instance_norm_bwd_buf')) {
        my @r = AI::Telar::Backend::XS::_tensor_instance_norm_bwd_buf(
            $self->{_native_tensor}, $dY->{_native_tensor}, ($g ? $g->{_native_tensor} : undef), $eps,
            ($ym ? $ym->{_native_tensor} : undef));
        return map { ref($self)->new($_, $self->{context}) } @r if @r == 3;
    }
    AI::Telar::Backend::XS::fallback_hit('instance_norm_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $xs = [ @{ $self->shape } ];
    my $dyh = $dY->to_array_flat;
    $dyh = AI::Telar::Backward::relu_bwd($dyh, $ym->to_array_flat) if $ym;
    my ($dx, $dg, $db) = AI::Telar::Backward::instance_norm_bwd(
        $self->to_array_flat, $xs, $dyh, ($g ? $g->to_array_flat : 1), $eps);
    my $C = $xs->[3];
    return (ref($self)->from_array($dx, $self->{context}, $xs),
            ref($self)->from_array($dg, $self->{context}, [$C]),
            ref($self)->from_array($db, $self->{context}, [$C]));
}


# ============================
# Fase C.3: split de concat y backward de la deconv (GPU con caída a la referencia host)
# ============================

# Corte por canales: $x->slice_channels($c0, $Cs)  ->  [..., c0 .. c0+Cs-1]
# BatchNorm de entrenamiento en GPU: ($y, $stats) = $x->batch_norm_train($gamma, $beta, eps => 1e-3, relu => 0)
#   stats: Tensor [3C] = media, varianza (sesgada), invstd. Backward:
#   ($dx, $dgamma, $dbeta) = $x->batch_norm_backward($dY, gamma => $g, stats => $st, relu_y => $y_si_relu)
sub batch_norm_train {
    my ($self, $G, $Bt, %o) = @_;
    my $eps = $o{eps} // 1e-3;
    if (AI::Telar::Backend::XS->can('_tensor_bn_fwd_buf')) {
        my @r = AI::Telar::Backend::XS::_tensor_bn_fwd_buf($self->{_native_tensor}, $G->{_native_tensor}, $Bt->{_native_tensor},
                                                         $eps, $o{relu} ? 1 : 0);
        return map { ref($self)->new($_, $self->{context}) } @r if @r == 2;
    }
    AI::Telar::Backend::XS::fallback_hit('batch_norm') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $C = $self->shape->[-1];
    my ($y, $st) = AI::Telar::Backward::batch_norm_fwd($self->to_array_flat, $C, $G->to_array_flat, $Bt->to_array_flat, $eps, $o{relu});
    return (ref($self)->from_array($y, $self->{context}, [ @{ $self->shape } ]), ref($self)->from_array($st, $self->{context}, [3*$C]));
}
sub batch_norm_backward {
    my ($self, $dY, %o) = @_;
    my ($G, $St, $Yr) = @o{qw(gamma stats relu_y)};
    if (AI::Telar::Backend::XS->can('_tensor_bn_bwd_buf')) {
        my @r = AI::Telar::Backend::XS::_tensor_bn_bwd_buf($self->{_native_tensor}, $dY->{_native_tensor}, $G->{_native_tensor},
                                                         $St->{_native_tensor}, ($Yr ? $Yr->{_native_tensor} : undef));
        return map { ref($self)->new($_, $self->{context}) } @r if @r == 3;
    }
    AI::Telar::Backend::XS::fallback_hit('batch_norm_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $C = $self->shape->[-1];
    my ($dx, $dg, $db) = AI::Telar::Backward::batch_norm_bwd($self->to_array_flat, $dY->to_array_flat, $C, $G->to_array_flat,
                                                                $St->to_array_flat, ($Yr ? $Yr->to_array_flat : undef));
    return (ref($self)->from_array($dx, $self->{context}, [ @{ $self->shape } ]),
            ref($self)->from_array($dg, $self->{context}, [$C]), ref($self)->from_array($db, $self->{context}, [$C]));
}

# Afín por canal en GPU: $y = $x->affine_ch($s, $b)  con s, b Tensor [C] (y = x·s[c] + b[c])
sub affine_ch {
    my ($self, $S, $Bv) = @_;
    if (AI::Telar::Backend::XS->can('_tensor_affine_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_affine_ch_buf($self->{_native_tensor}, $S->{_native_tensor}, $Bv->{_native_tensor});
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('affine_ch') if AI::Telar::Backend::XS->can('fallback_hit');
    my ($x, $s, $b) = map { $_->to_array_flat } ($self, $S, $Bv);
    my $C = @$s;
    return ref($self)->from_array([ map { $x->[$_] * $s->[$_ % $C] + $b->[$_ % $C] } 0..$#$x ], $self->{context}, [ @{ $self->shape } ]);
}

# Dropout invertido en GPU: $y = $x->dropout($p, $seed). El backward es la misma llamada sobre dY.
sub dropout {
    my ($self, $p, $seed) = @_;
    if (AI::Telar::Backend::XS->can('_tensor_dropout_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_dropout_buf($self->{_native_tensor}, $p, $seed);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('dropout') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    return ref($self)->from_array(AI::Telar::Backward::dropout($self->to_array_flat, $p, $seed),
                                  $self->{context}, [ @{ $self->shape } ]);
}

# Softmax por el último eje (canales) en GPU: $y = $x->softmax_ch; $dx = $y->softmax_ch_backward($dY)
sub softmax_ch {
    my ($self) = @_;
    if (AI::Telar::Backend::XS->can('_tensor_softmax_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_softmax_buf($self->{_native_tensor}, undef);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('softmax') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    return ref($self)->from_array(AI::Telar::Backward::softmax_ch($self->to_array_flat, $self->shape->[-1]),
                                  $self->{context}, [ @{ $self->shape } ]);
}
sub softmax_ch_backward {
    my ($self, $dY) = @_;   # $self = Y
    if (AI::Telar::Backend::XS->can('_tensor_softmax_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_softmax_buf($self->{_native_tensor}, $dY->{_native_tensor});
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('softmax_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    return ref($self)->from_array(AI::Telar::Backward::softmax_ch_bwd($self->to_array_flat, $dY->to_array_flat, $self->shape->[-1]),
                                  $self->{context}, [ @{ $self->shape } ]);
}

# Pooling 2D en GPU sobre buffers (N >= 1). $y = $x->pool2d(mode => 'max'|'avg', kernel => [2,2],
#   stride => kernel, padding => 'VALID'|'SAME'|[t,l,b,r], count_include_pad => 0)
# $dx = $x->pool2d_backward($dY, mismas opciones). Si la GPU no aplica, referencia en host (Backward.pm).
sub _pool_opts {
    my ($self, %o) = @_;
    require AI::Telar::Backward;
    my $mode = lc($o{mode} // 'max');
    die "pool2d: mode '$mode' (max | avg)\n" unless $mode eq 'max' || $mode eq 'avg';
    my $k = $o{kernel} // [2,2]; $k = [$k,$k] unless ref $k;
    my $s = $o{stride} // $k;    $s = [$s,$s] unless ref $s;
    my $pad = $o{padding} // 'VALID';
    my (undef, $H, $W) = @{ $self->shape };
    my ($OH, $OW, $pT, $pL) = AI::Telar::Backward::pool_geom($pad, $H, $W, @$k, @$s);
    die "pool2d: salida vacía (${OH}x$OW): entrada [@{ $self->shape }], kernel [@$k], stride [@$s], padding "
        . (ref $pad ? "[@$pad]" : $pad) . "\n" if $OH < 1 || $OW < 1;
    return ($mode, $k, $s, $pad, $OH, $OW, $pT, $pL, $o{count_include_pad} ? 1 : 0);
}
sub pool2d {
    my ($self, %o) = @_;
    my ($mode, $k, $s, $pad, $OH, $OW, $pT, $pL, $incl) = $self->_pool_opts(%o);
    if (AI::Telar::Backend::XS->can('_tensor_pool2d_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_pool2d_buf($self->{_native_tensor}, undef, $mode eq 'max' ? 0 : 1,
                         @$k, @$s, $pT, $pL, $OH, $OW, $incl);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('pool2d') if AI::Telar::Backend::XS->can('fallback_hit');
    my ($y, $ys) = AI::Telar::Backward::pool2d($self->to_array_flat, $self->shape, $mode, $k, $s, $pad, $incl);
    return ref($self)->from_array($y, $self->{context}, $ys);
}
sub pool2d_backward {
    my ($self, $dY, %o) = @_;
    my ($mode, $k, $s, $pad, $OH, $OW, $pT, $pL, $incl) = $self->_pool_opts(%o);
    if (AI::Telar::Backend::XS->can('_tensor_pool2d_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_pool2d_buf($self->{_native_tensor}, $dY->{_native_tensor},
                         $mode eq 'max' ? 0 : 1, @$k, @$s, $pT, $pL, $OH, $OW, $incl);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('pool2d_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    my $dx = AI::Telar::Backward::pool2d_bwd($self->to_array_flat, $self->shape, $dY->to_array_flat, $mode, $k, $s, $pad, $incl);
    return ref($self)->from_array($dx, $self->{context}, [ @{ $self->shape } ]);
}

sub slice_channels {
    my ($self, $c0, $Cs) = @_;
    if (AI::Telar::Backend::XS->can('_tensor_slice_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_slice_ch_buf($self->{_native_tensor}, $c0, $Cs);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('slice_ch') if AI::Telar::Backend::XS->can('fallback_hit');
    my $s = [ @{ $self->shape } ];
    my $C = $s->[-1];
    my $v = $self->to_array_flat;
    my @y;
    for (my $r = 0; $r < @$v; $r += $C) { push @y, @{$v}[$r+$c0 .. $r+$c0+$Cs-1] }
    $s->[-1] = $Cs;
    return ref($self)->from_array(\@y, $self->{context}, $s);
}

# Backward de la transpuesta: ($dX, $dW, $db) = $x->deconv2d_backward($W, $dY, stride=>[2,2], padding=>'SAME')
#   $self = x (entrada de la deconv), W [KH,KW,in,out]. db = Σ dY por canal.
sub deconv2d_backward {
    my ($self, $W, $dY, %opts) = @_;
    $opts{padding} //= 'SAME';
    $opts{stride}  //= [2,2];
    my ($sH,$sW,$pT,$pL,$pB,$pR) = _parse_stride_padding(%opts);
    my ($dX, $dW);
    if (AI::Telar::Backend::XS->can('_tensor_deconv2d_bwd_buf')) {
        my @r = AI::Telar::Backend::XS::_tensor_deconv2d_bwd_buf(
            $self->{_native_tensor}, $W->{_native_tensor}, $dY->{_native_tensor}, $sH, $sW, $pT, $pL, $pB, $pR);
        ($dX, $dW) = map { ref($self)->new($_, $self->{context}) } @r if @r == 2;
    }
    unless ($dX) {
        AI::Telar::Backend::XS::fallback_hit('deconv2d_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
        require AI::Telar::Backward;
        my ($xs, $ws, $ys) = ([ @{ $self->shape } ], [ @{ $W->shape } ], [ @{ $dY->shape } ]);
        my ($dx, $dw) = AI::Telar::Backward::deconv2d_bwd(
            $self->to_array_flat, $xs, $W->to_array_flat, $ws, $dY->to_array_flat, $ys, $opts{stride}, $opts{padding});
        $dX = ref($self)->from_array($dx, $self->{context}, $xs);
        $dW = ref($self)->from_array($dw, $self->{context}, $ws);
    }
    return ($dX, $dW, $dY->reduce_channels);
}

# ============================
# Normalización L2 por píxel sobre los canales (último eje): y = v / sqrt(Σ v² + eps)
# ============================
sub l2norm_channels {
    my ($self, %o) = @_;
    my $eps = $o{eps} // 1e-8;
    if (AI::Telar::Backend::XS->can('_tensor_l2norm_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_l2norm_ch_buf($self->{_native_tensor}, undef, $eps);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('l2norm_ch') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $s = [ @{ $self->shape } ];
    return ref($self)->from_array(AI::Telar::Backward::l2norm_ch($self->to_array_flat, $s->[-1], $eps), $self->{context}, $s);
}

# Backward: $v->l2norm_channels_backward($dY, eps=>...)  ($self = v, la entrada)  dv = (g - y·(y·g)) / r
sub l2norm_channels_backward {
    my ($self, $dY, %o) = @_;
    my $eps = $o{eps} // 1e-8;
    if (AI::Telar::Backend::XS->can('_tensor_l2norm_ch_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_l2norm_ch_buf($self->{_native_tensor}, $dY->{_native_tensor}, $eps);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    AI::Telar::Backend::XS::fallback_hit('l2norm_ch_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $s = [ @{ $self->shape } ];
    return ref($self)->from_array(
        AI::Telar::Backward::l2norm_ch_bwd($self->to_array_flat, $dY->to_array_flat, $s->[-1], $eps), $self->{context}, $s);
}

# -------- API de conveniencia: devuelve (dX, dW, db) --------
sub conv2d_backward {
    my ($self, $W, $dY, %opts) = @_;
    $self->_validate_tensor($W);
    $self->_validate_tensor($dY);

    my $dx = $self->conv2d_backward_dx($W, $dY, %opts);
    my $dw = $self->conv2d_backward_dw($W, $dY, %opts);
    my $db = $self->conv2d_backward_db($dY);
    return ($dx, $dw, $db);
}


# ============================
# POOLING
# ============================


# -------- max_pool2d --------
=head2 max_pool2d(pool, %options)
Aplica max-pooling 2D (NHWC, N puede ser >1).
Opciones:
  stride  => [sH, sW]              (default pool size)
  padding => 'VALID' | 'SAME'       (default 'VALID')
=cut

sub max_pool2d {   # API antigua: max_pool2d([pH,pW], stride => [sH,sW], padding => 'VALID'|'SAME')
    my ($self, $pool, %opts) = @_;
    my $padding = (defined $opts{padding} && uc($opts{padding}) eq 'SAME') ? 'SAME' : 'VALID';
    return $self->pool2d(mode => 'max', kernel => $pool, stride => $opts{stride} // $pool, padding => $padding);
}


sub maxpool2d_backward {   # API antigua (de clase): ->maxpool2d_backward(ctx =>, dY =>, X =>, pool =>, stride =>)
    my ($class, %args) = @_;
    my $dY   = $args{dY} or die "dY tensor required";
    my $X    = $args{X}  or die "X tensor required";
    my $pool = $args{pool} // [2,2];
    return $X->pool2d_backward($dY, mode => 'max', kernel => $pool, stride => $args{stride} // $pool,
                               padding => $args{padding} // 'VALID');
}


sub avg_pool2d {   # API antigua: avg_pool2d([pH,pW], stride =>, padding =>, count_include_pad => 0|1)
    my ($self, $pool, %opts) = @_;
    my $padding = (defined $opts{padding} && uc($opts{padding}) eq 'SAME') ? 'SAME' : 'VALID';
    return $self->pool2d(mode => 'avg', kernel => $pool, stride => $opts{stride} // $pool, padding => $padding,
                         count_include_pad => $opts{count_include_pad} ? 1 : 0);
}


# En GPU  
sub global_avg_pool2d {
    my ($self) = @_;
    my ($N,$H,$W,$C) = @{ $self->shape4d };
    # Ventana = toda la imagen; stride = ventana (VALID => salida 1x1xC)
    return $self->avg_pool2d([ $H, $W ], stride => [ $H, $W ]);
}

sub conv2d_transpose {
    my ($self, $weights, %opts) = @_;
    $self->_validate_tensor($weights);

    # Shapes (NHWC). Convención de pesos [KH,KW,in,out] (igual que XS, Module y DSL estilo MXNet)
    my ($N,$H,$W,$C_in)        = @{ $self->shape4d };         # C_in == in (3ª dim del kernel)
    my ($KH,$KW,$Cin,$Cout)    = @{ $weights->shape4d };      # kernel [KH,KW,in,out]; salida con Cout canales

    die "conv2d_transpose: input C ($C_in) must equal weights in (3ª dim, $Cin)"
        unless $C_in == $Cin;

    # stride
    my $stride = $opts{stride} // [1,1];
    my ($sH,$sW) = @$stride;

    # padding: 'VALID' | 'SAME' | [pT,pL,pB,pR]
    my $padding_sv = 'VALID';
    if (exists $opts{padding}) {
        if (!ref($opts{padding})) {
            $padding_sv = uc($opts{padding});  # 'VALID' o 'SAME'
        } elsif (ref($opts{padding}) eq 'ARRAY') {
            $padding_sv = $opts{padding};      # AV* (4 enteros)
        } else {
            die "padding must be 'VALID'|'SAME' or arrayref [pT,pL,pB,pR]";
        }
    }

    # activación (opcional, mismo mapeo que conv2d)
    my ($act_type, $act_param) = (0, 0.0);
    if (defined $opts{activation}) {
        my $a = lc $opts{activation};
        if    ($a eq 'relu')    { ($act_type,$act_param) = (1, 0.0) }
        elsif ($a eq 'leaky')   { ($act_type,$act_param) = (2, ($opts{alpha}//0.01)+0.0) }
        elsif ($a eq 'sigmoid') { ($act_type,$act_param) = (3, 0.0) }
        elsif ($a eq 'tanh')    { ($act_type,$act_param) = (4, 0.0) }
        else                    { ($act_type,$act_param) = (0, 0.0) }
    }

    # bias opcional: tamaño == Cout (canales de salida de la transpuesta)
    my $bias_av;
    if (defined $opts{bias}) {
        $self->_validate_tensor($opts{bias});
        my $bs = $opts{bias}->shape;
        die "conv2d_transpose: bias shape must be [Cout=$Cout]"
            unless @$bs==1 && $bs->[0]==$Cout;
        $bias_av = $opts{bias}->to_array_flat;
    } else {
        $bias_av = undef;  # SV* indef en XS
    }

    # fase 2: GPU sobre buffers (pesos [KH,KW,in,out], sin arreglos Perl, admite N > 1)
    if (AI::Telar::Backend::XS->can('_tensor_conv2d_transpose_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_conv2d_transpose_buf(
            $self->{_native_tensor}, $weights->{_native_tensor},
            (defined $opts{bias} ? $opts{bias}->{_native_tensor} : undef),
            $sH, $sW, $padding_sv, $act_type, $act_param);
        return ref($self)->new($native, $self->{context}) if $native;
    }

    die "conv2d_transpose: la ruta GPU (_tensor_conv2d_transpose_buf) no aplicó a esta configuración\n";
}


# -------- deconv2d: entrada para Module (Deconvolution impl=>'native') --------
# Pesos [KH,KW,in,out] (los registra Module con esa forma). El bias lo suma Module
# aparte; 'cb' se acepta y se ignora (igual que conv2d). SAME = regla TF (OH = H*s).
sub deconv2d {
    my ($self, $weights, %opts) = @_;
    # N >= 1: la ruta GPU de conv2d_transpose (deconv2d_gather_u) recorre el batch
    return $self->conv2d_transpose(
        $weights,
        stride  => $opts{stride}  // [1,1],
        padding => $opts{padding} // 'SAME',
    );
}

=head2 upsample2x()

Upsampling 2D (nearest-neighbor) en NHWC con factor 2.
Requiere N=1.

=cut


sub upsample2x {
    my ($self) = @_;
    # fase 2: GPU sobre buffers, sin pasar por arreglos Perl (admite N > 1)
    if (AI::Telar::Backend::XS->can('_tensor_upsample2x_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_upsample2x_buf($self->{_native_tensor}, 0);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    my ($N,$H,$W,$C) = @{ $self->shape4d };
    AI::Telar::Backend::XS::fallback_hit('upsample2x') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $y = AI::Telar::Backward::upsample2x($self->to_array_flat, [$N, $H, $W, $C]);
    return ref($self)->from_array($y, $self->{context}, [$N, 2 * $H, 2 * $W, $C]);
}

=head2 pad_crop2d($top, $left, $OH, $OW)

Ventana desplazada con ceros sobre H y W (NHWC): Y[n,oy,ox,c] = X[n, oy+top, ox+left, c], 0 fuera de X.
C<top>/C<left> negativos rellenan con ceros (ZeroPadding2D); positivos recortan (Cropping2D). El gradiente es la misma
operación sobre dY con C<(-top, -left)> y el tamaño de X.

=cut

sub pad_crop2d {
    my ($self, $top, $left, $OH, $OW) = @_;
    croak "pad_crop2d: OH y OW deben ser >= 1" unless $OH >= 1 && $OW >= 1;
    if (AI::Telar::Backend::XS->can('_tensor_pad_crop2d_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_pad_crop2d_buf($self->{_native_tensor}, $top, $left, $OH, $OW);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    my ($N,$H,$W,$C) = @{ $self->shape4d };
    AI::Telar::Backend::XS::fallback_hit('pad_crop2d') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my ($y) = AI::Telar::Backward::pad_crop2d($self->to_array_flat, [$N, $H, $W, $C], $top, $left, $OH, $OW);
    return ref($self)->from_array($y, $self->{context}, [$N, $OH, $OW, $C]);
}

sub upsample2x_backward {
    my ($self) = @_;
    # fase 2: GPU sobre buffers, sin pasar por arreglos Perl (admite N > 1)
    if (AI::Telar::Backend::XS->can('_tensor_upsample2x_buf')) {
        my $native = AI::Telar::Backend::XS::_tensor_upsample2x_buf($self->{_native_tensor}, 1);
        return ref($self)->new($native, $self->{context}) if $native;
    }
    my ($N,$OH,$OW,$C) = @{ $self->shape4d };   # dY shape
    AI::Telar::Backend::XS::fallback_hit('upsample2x_bwd') if AI::Telar::Backend::XS->can('fallback_hit');
    require AI::Telar::Backward;
    my $dx = AI::Telar::Backward::upsample2x_bwd($self->to_array_flat, [$N, $OH, $OW, $C]);
    return ref($self)->from_array($dx, $self->{context}, [$N, $OH / 2, $OW / 2, $C]);
}


# ============================
# helpers mínimos si aún no los tienes:
# (puedes implementar más según sea necesario)
# ============================
# ---- Helpers de forma ----


sub shape4d {
    my ($self) = @_;
    return $self->as_nhwc4;
}

sub as_nhwc4 {
    my ($self) = @_;
    my $s = $self->shape // die "as_nhwc4: shape not set";
    my @d = @$s;

    # 4D: ya es NHWC
    return [ @d ] if @d == 4;

    # 3D: H,W,C -> 1,H,W,C
    return [ 1, @d ] if @d == 3;

    # 2D: H,W -> 1,H,W,1
    return [ 1, $d[0], $d[1], 1 ] if @d == 2;

    # 1D: C -> 1,1,C,1
    return [ 1, 1, $d[0], 1 ] if @d == 1;

    die "as_nhwc4: unsupported rank=@d";
}

sub slice_n_batch {
    my ($self, $n) = @_;
    $n //= 1;

    my $s = $self->shape;
    die "slice_n_batch: n=$n fuera de 1..$s->[0]\n" if $n < 1 || $n > $s->[0];
    my $per = 1; $per *= $_ for @$s[1 .. $#$s];
    return ref($self)->from_packed(substr($self->to_packed, 0, 4 * $n * $per), [ $n, @$s[1 .. $#$s] ], $self->{context});
}


# to_array_flat en NHWC está intercalado por canal (stride=C).
sub to_array_flat {
    my ($self) = @_;

    $COUNT_HOST_READS++;
    warn "[Telar] to_array_flat() -> host read\n"
        if $ENV{METAL_VERBOSE_HOST};

    my $a = $self->to_array;

    # nueva línea:
    warn "[Telar][to_array_flat] host read (flatten) for op\n"
        if $ENV{METAL_VERBOSE_HOST};

    my @flat;
    _flatten($a, \@flat);
    return \@flat;
}

sub _flatten {
    my ($x,$out) = @_;
    if (ref($x) eq 'ARRAY') { _flatten($_,$out) for @$x; }
    else { push @$out, 0.0 + $x; }
}

sub from_array_flat {
    my ($class, $flat, $shape, $context) = @_;
    die "flat must be ARRAY ref"  unless ref($flat)  eq 'ARRAY';
    die "shape must be ARRAY ref" unless ref($shape) eq 'ARRAY';

    my $i = 0;
    my $build; $build = sub {
        my ($dims, $d) = @_;
        my $len = $dims->[$d];
        if ($d == $#$dims) {
            my @v; for (1..$len) { push @v, 0.0 + ($flat->[$i++] // 0) }
            return \@v;
        } else {
            my @rows; for (1..$len) { push @rows, $build->($dims, $d+1) }
            return \@rows;
        }
    };
    my $nested = $build->($shape, 0);
    return $class->from_array($nested, $context);
}


# No son tan rápidos como XS/Metal, pero te desbloquean el entrenamiento ahora mismo. Más adelante puedes cambiarlos por 
# llamadas nativas (_tensor_add_scalar, _tensor_mul_scalar, _tensor_greater, _tensor_transpose_2d) sin tocar el resto del código.
# --- greater (versión escalar): devuelve 1.0 donde x > s, si $other no es tensor ---
sub greater {
    my ($self, $other) = @_;
    my $ctx = $self->{context};
    # si es tensor, puedes implementar luego; por ahora solo escalar (usado para ReLU mask con 0)
    if (ref($other) && $other->isa(__PACKAGE__)) {
        die "greater(tensor,tensor) no implementado aún sin XS";
    }
    my $s = 0.0 + ($other // 0);
    my $a = $self->to_array;             # nested
    my $mask = _map_deep($a, sub { $_[0] > $s ? 1.0 : 0.0 });
    return __PACKAGE__->from_array($mask, $ctx);
}

# --- transpose 2D (Perl puro) ---
sub transpose {
    my ($self, $axes) = @_;
    my $nd = @{ $self->shape };
    return $self->permute($axes ? @$axes : reverse 0 .. $nd - 1);   # sin ejes: invierte todos (2D: traspuesta)
}

# permute(@perm) o permute([perm]): Y.shape[k] = X.shape[perm[k]]; copia física (paso 1d)
sub permute {
    my ($self, @perm) = @_;
    @perm = @{ $perm[0] } if @perm == 1 && ref $perm[0];
    my $nd = @{ $self->shape };
    @perm = map { $_ < 0 ? $_ + $nd : $_ } @perm;
    croak "permute: se esperan $nd ejes, no [@perm]" unless @perm == $nd;
    my %u; $u{$_}++ for @perm;
    croak "permute: [@perm] no es una permutación de 0..$nd-1"
        if grep { !defined $u{$_} || $u{$_} != 1 } 0 .. $nd - 1;
    return $self if "@perm" eq join ' ', 0 .. $nd - 1;
    my $p = AI::Telar::Backend::XS::_tensor_permute($self->{_native_tensor}, [@perm]);
    return ref($self)->new($p, $self->{context}) if $p;
    # respaldo CPU: el eje k del tensor es la dim nd-1-k de PDL
    AI::Telar::Backend::XS::fallback_hit("permute") if AI::Telar::Backend::XS->can('fallback_hit');
    require PDL::Lite;
    my $x = _packed_pdl($self, $nd)->reorder(map { $nd - 1 - $perm[$nd - 1 - $_] } 0 .. $nd - 1);
    return ref($self)->from_pdl_packed($x->float->sever, $self->{context}, [ map { $self->shape->[$_] } @perm ]);
}

# --- helper para mapear profundo (ARRAY anidado) ---
sub _map_deep {
    my ($x, $f) = @_;
    if (ref($x) eq 'ARRAY') {
        my @y = map { _map_deep($_, $f) } @$x;
        return \@y;
    } else {
        return $f->(0.0 + $x);
    }
}

# helper que “expande” un bias 1D para matrices 2D
sub add_bias_2d_lastdim {
    my ($self, $bias) = @_;
    $self->_validate_tensor($bias);

    my $sa = $self->shape;       # [B,H]
    my $sb = $bias->shape;       # [H]  (1D)

    die "add_bias_2d_lastdim: expect [B,H] + [H]"
        unless @$sa==2 && @$sb==1 && $sa->[1]==$sb->[0];

    my ($B,$H) = @$sa;

    # replicar bias H veces para B filas (rápido y simple)
    my $bias_vec = $bias->to_array;   # [H]
    my @flat; 
    for (1..$B) { push @flat, @$bias_vec }   # [B*H]

    my $bias_full = __PACKAGE__->from_array_flat(\@flat, [$B,$H], $self->{context});
    return $self->add($bias_full);   # ahora sí shapes idénticas
}

# ============================
# FORMA
# ============================

=head2 reshape(new_shape)

Cambia la forma, conservando número de elementos.

=cut

sub reshape {
    my ($self, $new_shape) = @_;
    die "New shape must be an array reference" unless ref($new_shape) eq 'ARRAY';

    # Delega la verificación de tamaño al XSUB y aplica el nuevo shape in-place
    my $ok = AI::Telar::Backend::XS::_tensor_reshape_nd(
        $self->{_native_tensor}, $new_shape
    );
    die "Reshape operation failed" unless $ok;

    # Actualiza la caché local y devuelve el mismo objeto (in-place)
    $self->{shape} = [ @$new_shape ];
    return $self;
}

=head2 transpose(axes)

No implementado aún.

=cut


# ============================
# PRIVADOS
# ============================


sub _unary_operation {
    my ($self, $op_name) = @_;
    my $x   = $self->{_native_tensor};
    my $ctx = $self->{context};

    my $native;
    # if    ($op_name eq 'relu')    { $native = AI::Telar::Backend::Metal::_tensor_relu($x) }
    if ($op_name eq 'log'){
        if (my $p = AI::Telar::Backend::XS::_tensor_ew_unary($x, 1, 0.0)) { return ref($self)->new($p, $ctx) }   # GPU, cualquier forma
        {
            # Fallback CPU: ln(max(x, 1e-9))
            my $flat = $self->to_array_flat;
            my @out = map { $_ > 1e-9 ? CORE::log($_) : CORE::log(1e-9) } @$flat;
            return ref($self)->from_array(\@out, $ctx)->reshape($self->shape);
        }
    }
    elsif ($op_name eq 'softmax') {                # por el último eje (antes: solo 2D [B, clases], en CPU)
        my $e = $self->sub($self->reduce_max(axis => -1, keepdims => 1))->exp;
        return $e->div($e->reduce_sum(axis => -1, keepdims => 1));
    }
    else { Carp::croak "Unary op '$op_name' not implemented"; }

    Carp::croak "Unary operation '$op_name' failed" unless $native;
    return ref($self)->new($native, $ctx);
}


sub _reduction_operation {
    my ($self, $op_name, $axes) = @_;
    my $x   = $self->{_native_tensor};
    my $ctx = $self->{context};

    my $native;
    if    ($op_name eq 'sum') { return $self->_reduce('sum') }
    else {
        croak "Reduction '$op_name' not implemented";
    }
    croak "Reduction operation '$op_name' failed" unless $native;
    return ref($self)->new($native, $ctx);
}

sub _validate_tensor {
    my ($self, $other) = @_;
    croak "Argument must be a AI::Telar::Backend::Native::Tensor"
        unless ($other && $other->isa('AI::Telar::Tensor'));
    croak "Tensors must be from the same context"
        unless ($other->{context} == $self->{context});
    croak "Cannot operate on tensors: context is not active"
        unless $self->{context}->is_active();
}

sub _activation_to_pair {
    my ($opts) = @_;
    my ($act_type, $act_param) = (0, 0.0);
    if (defined $opts->{activation}) {
        my $a = lc $opts->{activation};
        if    ($a eq 'relu')    { ($act_type,$act_param) = (1, 0.0) }
        elsif ($a eq 'leaky')   { ($act_type,$act_param) = (2, ($opts->{alpha}//0.01)+0.0) }
        elsif ($a eq 'sigmoid') { ($act_type,$act_param) = (3, 0.0) }
        elsif ($a eq 'tanh')    { ($act_type,$act_param) = (4, 0.0) }
    } elsif (defined $opts->{leaky}) {
        ($act_type,$act_param) = (2, $opts->{leaky}+0.0);
    } elsif ($opts->{relu}) {
        ($act_type,$act_param) = (1, 0.0);
    }
    return ($act_type,$act_param);
}

sub _calculate_memory_size {
    my ($self) = @_;
    my $size = $self->size();
    my $dtype_size = 4;  # float32
    return $size * $dtype_size;
}

sub _create_ones_array {
    my ($class, $shape) = @_;
    if (@$shape == 1) {
        return [ (1.0) x $shape->[0] ];
    } elsif (@$shape == 2) {
        my $array = [];
        for my $i (0..$shape->[0]-1) {
            $array->[$i] = [ (1.0) x $shape->[1] ];
        }
        return $array;
    } else {
        croak "Shapes with more than 2 dimensions not implemented yet";
    }
}

sub _create_random_array {
    my ($class, $shape) = @_;
    if (@$shape == 1) {
        return [ map { rand() } 1..$shape->[0] ];
    } elsif (@$shape == 2) {
        my $array = [];
        for my $i (0..$shape->[0]-1) {
            $array->[$i] = [ map { rand() } 1..$shape->[1] ];
        }
        return $array;
    } else {
        croak "Shapes with more than 2 dimensions not implemented yet";
    }
}

# === nbytes: número de bytes usados por el tensor (float32) ===
sub nbytes {
    my ($self) = @_;
    return $self->{_nbytes} if defined $self->{_nbytes};

    # Calcula si falta: 4 bytes por float32
    my $shape = $self->{shape}
        // AI::Telar::Backend::XS::_get_tensor_shape_nd($self->{_native_tensor});
    my $n = 1; $n *= $_ for @$shape;
    $self->{shape}   = $shape;      # cachea
    $self->{_nbytes} = $n * 4;      # siempre definido

    return $self->{_nbytes};
}

# === adoptar un tensor nativo devuelto por XS ===
sub _from_native {
    my ($class, $native_ptr, $ctx) = @_;
    die "_from_native: null native ptr" unless $native_ptr;

    # Obtiene la forma desde XS (evita accesos perezosos que podrían tocar memoria ya liberada)
    my $shape = AI::Telar::Backend::XS::_get_tensor_shape_nd($native_ptr)
        or die "_from_native: failed to get shape from native tensor";

    # Calcula bytes (float32)
    my $n = 1; $n *= $_ for @$shape;
    my $bytes = $n * 4;

    # Registra la memoria en el contexto (coherente con ->new)
    if ($ctx) { $ctx->{tensor_count}++; $ctx->{memory_usage} += $bytes }

    my $self = bless {
        _native_tensor => $native_ptr,
        context        => $ctx,
        shape          => [ @$shape ],
        device_memory  => $bytes,
        dtype          => 'float32',
    }, $class;

    return $self;
}

# Cleanup
sub DESTROY {
    my ($self) = @_;
    my $c = $self->{context};
    if ($self->{_native_tensor} && $c) {
        $c->{tensor_count}-- if ($c->{tensor_count} // 0) > 0;          # como _unregister_tensor, sin llamadas
        $c->{memory_usage} -= $self->{device_memory} // 0;
        $c->{memory_usage} = 0 if $c->{memory_usage} < 0;
        AI::Telar::Backend::XS::_destroy_tensor($self->{_native_tensor});
    }
}


# --- Fast views and linear grads (XS-backed) ---

# Vista con otra forma (mismo número de elementos): comparte memoria y buffer de GPU, sin copiar ni
# esperar a la GPU. Base de Flatten/Reshape. La vista mantiene vivo al tensor dueño.
sub view_as {
    my ($self, $shape) = @_;
    die "view_as: se espera un arrayref de forma\n" unless ref($shape) eq 'ARRAY';
    my $ptr = AI::Telar::Backend::XS::_tensor_view_shape($self->{_native_tensor}, [ map { int } @$shape ]);
    my $v = __PACKAGE__->_from_native($ptr, $self->{context});
    $v->{_base} = $self->{_base} // $self;
    return $v;
}

sub view_2d_as_nhwc1 {
    my ($self) = @_;
    my $ptr = AI::Telar::Backend::XS::_tensor_view_2d_as_nhwc1($self->{_native_tensor});
    die "view_2d_as_nhwc1 failed" unless $ptr;
    my $v = __PACKAGE__->_from_native($ptr, $self->{context});
    $v->{_base} = $self;   # la vista mantiene vivo al tensor dueño de data (fase 1a)
    return $v;
}

sub view_nhwc1_as_2d {
    my ($self) = @_;
    my $ptr = AI::Telar::Backend::XS::_tensor_view_nhwc1_as_2d($self->{_native_tensor});
    die "view_nhwc1_as_2d failed" unless $ptr;
    my $v = __PACKAGE__->_from_native($ptr, $self->{context});
    $v->{_base} = $self;   # la vista mantiene vivo al tensor dueño de data (fase 1a)
    return $v;
}

# dB para capa lineal: suma por filas sobre [B,Dout] -> [Dout]
sub linear_db_2d {
    my ($self) = @_;  # $self = dZ [B,Dout]
    return $self->reduce_sum(axis => 0);
}

# dW = X^T @ dZ  con X:[B,Din], dZ:[B,Dout]  -> [Din,Dout]
sub linear_dw_2d {
    my ($self, $dZ) = @_;   # $self = X
    $self->_validate_tensor($dZ);
    return $self->matmul($dZ, transpose_a => 1);
}

# ReLU backward 2D rápido: usa vistas [1,1,B,D] y llama a XS/GPU si está disponible
sub relu_backward_2d_fast {
    my ($self, $dY) = @_;
    $self->_validate_tensor($dY);
    my $Z4_ptr  = AI::Telar::Backend::XS::_tensor_view_2d_as_nhwc1($self->{_native_tensor});
    my $dY4_ptr = AI::Telar::Backend::XS::_tensor_view_2d_as_nhwc1($dY->{_native_tensor});
    die "relu_backward_2d_fast: make views failed" unless $Z4_ptr && $dY4_ptr;

    my $out4_ptr = eval { AI::Telar::Backend::XS::_tensor_relu_backward($Z4_ptr, $dY4_ptr) };
    if (!$out4_ptr) {
        # Fallback: usa el relu_backward ya existente (puede caer a CPU)
        return $self->relu_backward($dY);
    }
    my $dz4 = __PACKAGE__->_from_native($out4_ptr, $self->{context});
    my $dz2 = $dz4->view_nhwc1_as_2d;
    return $dz2;
}


# ---- asegurar buffer y “congelar” parámetros ---
sub mark_constant {
    my ($self, $yes) = @_;
    $self->{_is_constant} = $yes ? 1 : 0;
    return $self;
}

sub is_constant { $_[0]->{_is_constant} ? 1 : 0 }
sub was_bound_before { $_[0]->{_was_bound_before} ? 1 : 0 }

# Subida "in-place" solo para inputs (sin realloc):
sub update_from_array_inplace {
    my ($self, $aref) = @_;
    die "no gpu buffer" unless $self->{gpu_buffer};
    _mt_upload_inplace($self->{gpu_buffer}, $aref);   # XS: memcpy al buffer existente
    return $self;
}
# ----


1;

__END__

=head1 EXAMPLES

=head2 Operaciones básicas

    my $a = AI::Telar::Backend::Native::Tensor->from_array([[1,2],[3,4]], $ctx);
    my $b = AI::Telar::Backend::Native::Tensor->from_array([[5,6],[7,8]], $ctx);
    
    my $sum = $a->add($b);           # [[6,8],[10,12]]
    my $product = $a->matmul($b);    # [[19,22],[43,50]]
    my $activated = $a->relu();      # [[1,2],[3,4]]

=head2 Creación de tensores

    # Tensor de ceros
    my $zeros = AI::Telar::Backend::Native::Tensor->zeros([3, 3], $ctx);
    
    # Tensor aleatorio
    my $random = AI::Telar::Backend::Native::Tensor->random([100, 50], $ctx);

=head2 LIMITATIONS

Este módulo prioriza tensores 4D NHWC. Cuando una operación aún no tiene
implementación directa en Metal/XS, se baja a host usando C<to_array> o
C<to_array_flat>. Para depurar estos casos, ejecuta con:

  METAL_VERBOSE_HOST=1

y verás los avisos de lectura en host.

=head1 SEE ALSO

L<AI::Telar::Backend::Metal>, L<AI::Telar::Backend::Metal::Context>

=cut