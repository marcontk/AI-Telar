#!/usr/bin/env perl
# t/03-device.t — lista de GPUs, elección automática (headless) y set_device
use strict; use warnings;
BEGIN {   # prueba exclusiva de Metal (B3): con otro backend se omite
    require AI::Telar::Backend;   # el backend que queda activo (TELAR_BACKEND, o el primero que carga)
    if (AI::Telar::Backend::active() ne 'metal') { print "1..0 # SKIP el dispositivo por omisión (headless) es de Metal\n"; exit 0 }
}
use Test::More;
use AI::Telar;
use AI::Telar::Backend::Metal;

AI::Telar::Backend::Metal::initialize();
my @d = @{ AI::Telar::list_devices() };
ok(@d >= 1, "al menos una GPU: " . join(', ', map { $_->{name} } @d));
for my $i (0 .. $#d) {
    ok(exists $d[$i]{$_}, "GPU $i informa $_") for qw(headless unified_memory is_discrete);
}
my ($hl) = grep { $d[$_]{headless} } 0 .. $#d;
is(AI::Telar::Backend::Metal::default_device_id(), $hl // 0, "GPU por defecto: la primera headless, o la 0");
ok(!eval { AI::Telar::set_device(scalar @d); 1 }, "set_device con un índice inexistente: error");
my $ctx = AI::Telar->context;
is($ctx->{device}->get_id, $hl // 0, "el contexto por defecto usa esa GPU");
is(AI::Telar::set_device($hl // 0), $hl // 0, "set_device a la misma GPU después del contexto: aceptado");
if (@d > 1) {
    my $otra = ($hl // 0) == 0 ? 1 : 0;
    ok(!eval { AI::Telar::set_device($otra); 1 }, "set_device a otra GPU después del contexto: error claro");
}
done_testing;
