#!/usr/bin/env perl
# t/69-backend-boundary.t — la frontera del backend (docs/DISENO-backend-portable.md, fase A):
# fuera de lib/AI/Telar/Backend/Metal*, Backend.pm y Tensor.pm nadie llama al XS ni toca punteros nativos;
# AI::Telar::Tensor crea tensores del backend activo y sus métodos cubren lo que antes se hacía a mano.
use strict; use warnings;
use Test::More;
use File::Find;
use FindBin;
use PDL;
use AI::Telar;

# --- 1. ninguna fuga en los módulos fuera del backend ---
my $root = "$FindBin::Bin/../lib";
my @files;
find(sub { push @files, $File::Find::name if /\.pm$/ }, $root);
my %backend = map { ("$root/AI/Telar/$_" => 1) } qw(Backend/Metal.pm Backend/CPU.pm Backend/CUDA.pm Backend.pm Tensor.pm Context.pm);
my @leaks;
for my $f (sort @files) {
    next if $backend{$f} || $f =~ m{/AI/Telar/Backend/(?:Metal|Native|CPU|CUDA)/};
    open my $fh, '<', $f or die "$f: $!";
    my $pod = 0;
    while (my $l = <$fh>) {
        $pod = 1 if $l =~ /^=[a-z]/; $pod = 0 if $l =~ /^=cut/;
        next if $pod || $l =~ /^\s*#/;
        push @leaks, "$f:$.: $l" if $l =~ /AI::Telar::Backend::Metal::(?!Tensor\b)\w|AI::Telar::Backend::(?:Metal|XS)->can|AI::Telar::Backend::XS\b|_native_tensor|_native_context/;
    }
}
is(scalar @leaks, 0, 'ningún módulo fuera del backend llama al XS ni toca punteros nativos') or diag(join '', @leaks);

# --- 2. clase neutral ---
my $ctx = AI::Telar->context;
isa_ok($ctx, 'AI::Telar::Context', 'contexto del backend');
my $p = sequence(float, 3, 2);                                     # dims (3, 2) => [2, 3]
my $t = AI::Telar::Tensor->from_pdl_packed($p, $ctx, [2, 3]);
isa_ok($t, 'AI::Telar::Tensor');
isa_ok($t, AI::Telar::Backend::tensor_class());
my $B = lc($ENV{TELAR_BACKEND} // AI::Telar::Backend::name());   # sin TELAR_BACKEND: el primero que cargó (Linux: cpu)
is(AI::Telar::Backend::name(), $B, "backend activo: $B");
ok(ref AI::Telar::Backend::list_devices() eq 'ARRAY', 'Backend::list_devices');
is(AI::Telar::Backend::module(), 'AI::Telar::Backend::' . { cpu => 'CPU', metal => 'Metal', cuda => 'CUDA' }->{$B}, 'Backend::module');
ok((grep { $_ eq $B } AI::Telar::Backend::backends()), "Backend::backends incluye $B");
is(AI::Telar::Backend::set_backend($B), $B, 'set_backend con el backend activo: sin efecto');
is(AI::Telar::Backend::is_async(), ($B eq 'cpu' ? 0 : 1), 'Backend::is_async: Metal y CUDA asíncronos, CPU síncrono');
eval { AI::Telar::Backend::set_backend('noexiste') };
like($@, qr/desconocido/, 'set_backend con un nombre desconocido muere');

# --- 3. bytes crudos y escalares ---
my $b = $t->to_packed;
is(length $b, 4 * 6, 'to_packed: 6 floats');
is_deeply([ unpack 'f*', $b ], [ 0 .. 5 ], 'to_packed en orden fila mayor');
my $u = AI::Telar::Tensor->from_packed($b, [3, 2], $ctx);
is("@{ $u->shape }", "3 2", 'from_packed con otra forma');
is_deeply([ unpack 'f*', $u->to_packed ], [ 0 .. 5 ], 'from_packed conserva los datos');
my $s = AI::Telar::Tensor->scalar_tensor(2.5, $ctx);
is("@{ $s->shape }", "1", 'scalar_tensor: forma [1]');
is(unpack('f', $s->to_packed), 2.5, 'scalar_tensor: valor');

# --- 4. memoria del dispositivo y la guarda de forward ---
my $h = AI::Telar::Tensor->from_packed(pack('f*', 1 .. 4), [4], $ctx);
SKIP: {
    skip 'el tensor ya nace en la GPU', 3 if $h->has_device_buffer;
    {
        local $AI::Telar::Tensor::NO_UPLOAD = 1;
        eval { $h->to_device };
        like($@, qr/PROHIBIDO/, 'to_device dentro de forward (NO_UPLOAD) muere');
    }
    ok(!$h->has_device_buffer, 'sigue en el host');
    $h->to_device;
    ok($h->has_device_buffer, 'to_device lo sube a la GPU');
}

# --- 5. el nombre antiguo sigue funcionando ---
require AI::Telar::Backend::Metal::Tensor;   # Perl puro: el nombre antiguo existe con cualquier backend
my $old = AI::Telar::Backend::Metal::Tensor->from_pdl_packed($p, $ctx, [2, 3]);
isa_ok($old, 'AI::Telar::Tensor', 'AI::Telar::Backend::Metal::Tensor (nombre antiguo)');

done_testing;
