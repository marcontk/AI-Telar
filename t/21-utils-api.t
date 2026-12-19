#!/usr/bin/env perl
# t/21-utils-api.t — funciones utilitarias expuestas a Perl (2026-11-19)
use strict; use warnings;
use Test::More;
use AI::Telar;

for my $fn (qw(set_debug get_debug conv_cache_clear conv_cache_size add_cache_clear fallback_stats fallback_reset)) {
    ok(AI::Telar::Backend::XS->can($fn), "AI::Telar::Backend::XS::$fn existe");
}
my $prev = AI::Telar::Backend::XS::get_debug();
AI::Telar::Backend::XS::set_debug(1); is(AI::Telar::Backend::XS::get_debug(), 1, 'set_debug(1) -> get_debug == 1');
AI::Telar::Backend::XS::set_debug(0); is(AI::Telar::Backend::XS::get_debug(), 0, 'set_debug(0) -> get_debug == 0');
AI::Telar::Backend::XS::set_debug($prev);

ok(defined AI::Telar::Backend::XS::conv_cache_size(), 'conv_cache_size devuelve un número');
AI::Telar::Backend::XS::conv_cache_clear();
is(AI::Telar::Backend::XS::conv_cache_size(), 0, 'conv_cache_clear vacía el caché');
ok(eval { AI::Telar::Backend::XS::add_cache_clear(); 1 }, 'add_cache_clear no muere');

# bindings que tenían declaraciones fuera de extern "C" (segfault latente) — corregido 2026-11-19
ok(eval { my $p = AI::Telar::Backend::XS::mf_get_auto_sync(); AI::Telar::Backend::XS::mf_set_auto_sync_logged($p); 1 },
   'mf_set_auto_sync_logged no muere') or diag $@;
ok(eval { AI::Telar::Backend::XS::mf_prewarm_all(AI::Telar->context, 1); 1 },
   'mf_prewarm_all(ctx) no muere') or diag $@;

done_testing();
