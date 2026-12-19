package AI::Telar::Backend;
# Fachada del backend de cómputo (2026-11-22): lo que el resto de Telar necesita del backend y que no
# es una operación de un tensor (contexto, perfil, contadores de respaldo, modo de sincronía).
# Un backend por proceso, elegido al cargar (set_backend, TELAR_BACKEND o use AI::Telar backend => ...).
# Backends: metal (macOS) y cpu (referencia; Linux sin GPU). Ver docs/DISENO-backend-portable.md.
use strict;
use warnings;

my $M = 'AI::Telar::Backend::XS';     # paquete común de las XSUB (B2)

# Backends conocidos, en orden de preferencia (B2, 2026-11-26). Se usa uno por proceso.
#   module: módulo Perl que carga el XS del backend (XSLoader) y define get_default_context
#   tensor: clase del tensor del backend (hereda de AI::Telar::Tensor)
#   async:  1 si las operaciones quedan pendientes en una cola y la CPU espera solo al leer (Metal; CUDA); 0 si son síncronas (CPU)
my %BACKENDS = (
    metal => { module => 'AI::Telar::Backend::Metal', tensor => 'AI::Telar::Backend::Native::Tensor', async => 1 },
    cuda  => { module => 'AI::Telar::Backend::CUDA',  tensor => 'AI::Telar::Backend::Native::Tensor', async => 1 },
    cpu   => { module => 'AI::Telar::Backend::CPU',   tensor => 'AI::Telar::Backend::Native::Tensor', async => 0 },
);
my @ORDER = qw(metal cuda cpu);
my ($ACTIVE, $WANT);

sub _file { (my $f = "$_[0].pm") =~ s{::}{/}g; $f }

# Elige el backend antes de que se cargue: set_backend('metal'), TELAR_BACKEND=metal, o
# use AI::Telar backend => 'metal'. Muere si ya hay otro activo o si el nombre no existe.
sub set_backend {
    my $n = lc(pop // '');
    die "set_backend: backend desconocido '$n' (hay: @ORDER)\n" unless $BACKENDS{$n};
    if ($ACTIVE) {
        die "set_backend: el backend '$ACTIVE' ya está cargado; elige el backend antes de crear tensores o modelos\n"
            if $ACTIVE ne $n;
        return $n;
    }
    $WANT = $n;
    return $n;
}

# Carga el backend la primera vez: el pedido (set_backend o TELAR_BACKEND) o el primero de @ORDER que cargue.
sub active {
    return $ACTIVE if $ACTIVE;
    my $want = $WANT // $ENV{TELAR_BACKEND};
    if (defined $want && length $want) {
        $want = lc $want;
        die "AI::Telar: backend desconocido '$want' (hay: @ORDER)\n" unless $BACKENDS{$want};
        require(_file($BACKENDS{$want}{module}));
        return $ACTIVE = $want;
    }
    my @err;
    for my $n (@ORDER) {
        if (eval { require(_file($BACKENDS{$n}{module})); 1 }) { return $ACTIVE = $n }
        push @err, "$n: $@";
        # compilado pero no carga (p. ej. un símbolo sin resolver): avisar, en vez de pasar en silencio al siguiente
        warn "AI::Telar: el backend '$n' está construido pero no se pudo cargar; se usa el siguiente.\n  $@"
            if $@ =~ /^Can't load /;
    }
    die "AI::Telar: ningún backend disponible\n" . join('', @err);
}

sub name         { active() }
sub module       { $BACKENDS{ active() }{module} }
sub backends     { @ORDER }
sub is_async     { $BACKENDS{ active() }{async} ? 1 : 0 }   # ¿hay trabajo pendiente (cola asíncrona)?
sub tensor_class { my $c = $BACKENDS{ active() }{tensor}; require(_file($c)); $c }
sub context      { my $f = module()->can('get_default_context') or die "backend sin get_default_context\n"; $f->() }

# etiqueta del perfil de GPU (sin efecto si el backend no la tiene)
sub prof_label   { my $f = $M->can('gpu_prof_label') or return; $f->($_[0]) }
sub prof_report  { my $f = $M->can('gpu_prof_report') or return {}; $f->() }
# contador de respaldos a CPU por operación
sub fallback_hit { my $f = $M->can('fallback_hit') or return; $f->($_[0]) }
# Dispositivos: [ { name, memory, is_discrete, headless, unified_memory }, ... ]
sub list_devices { active(); AI::Telar::Backend::XS::list_devices() }
# Dispositivo a usar (antes de crear el contexto por defecto). Muere si el contexto ya existe en otro.
sub set_device {
    my ($id) = @_;
    die "set_device: se espera un índice de dispositivo (entero >= 0)\n" unless defined $id && $id =~ /^\d+$/;
    my $n = @{ list_devices() // [] };
    die "set_device: dispositivo $id no existe (hay $n)\n" unless $id < $n;
    no strict 'refs';
    my $mod = module();
    if (my $c = ${"${mod}::_default_context"}) {
        my $cur = $c->{device} ? $c->{device}->get_id : undef;
        die "set_device: el contexto ya se creó en el dispositivo $cur; llama set_device antes de crear tensores o modelos\n"
            if !defined $cur || $cur != $id;
        return $id;
    }
    ${"${mod}::DEVICE_ID"} = $id;
    return $id;
}
# 1 si el backend espera al dispositivo al final de cada forward (modo síncrono)
sub auto_sync    { my $f = $M->can('mf_get_auto_sync') or return 0; $f->() }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Backend - facade over the compute backend (Metal today)

=head1 DESCRIPTION

C<set_backend($name)>, C<active>, C<name>, C<module>, C<backends>, C<is_async>, C<tensor_class>, C<context>, C<list_devices>, C<set_device($id)>, C<prof_label($label)>, C<prof_report>, C<fallback_hit($op)>,
C<auto_sync>. Code outside the backend uses these and L<AI::Telar::Tensor> methods instead of
calling the XS layer directly.

One backend per process. It is chosen before it loads, in this order: C<set_backend($name)>,
C<use AI::Telar backend =E<gt> $name>, the C<TELAR_BACKEND> environment variable, or else the first of
C<backends> that loads. See F<docs/DISENO-backend-portable.md>.

=cut
