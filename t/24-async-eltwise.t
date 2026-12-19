#!/usr/bin/env perl
# t/24-async-eltwise.t — fase 1c + 2 (eltwise): ops encadenadas en GPU sin esperas intermedias.
#   - el resultado de add/sub/mul/div queda METAL y pendiente (no espera)
#   - una cadena GPU->GPU no sincroniza (misma cola)
#   - leer desde Perl o pasar a una op de CPU sincroniza y da el valor correcto
#   - destruir un tensor pendiente sin leerlo no falla ni fuga
use strict; use warnings;
use Test::More;
use List::Util qw(max);
use AI::Telar;

my $ctx = AI::Telar->context;
sub T  { AI::Telar::Tensor->from_array([@{$_[0]}], $ctx)->reshape($_[1]) }
sub pend { AI::Telar::Backend::XS::_tensor_pending($_[0]->{_native_tensor}) }
sub stor { AI::Telar::Backend::XS::_tensor_storage($_[0]->{_native_tensor}) }
sub md { my ($a,$b)=@_; max map { abs($a->[$_]-$b->[$_]) / (abs($b->[$_]) > 1 ? abs($b->[$_]) : 1) } 0..$#$b }

srand(24);
my @sh = (1,16,9,5); my $n = 16*9*5;
my @x = map { 2*rand()-1 } 1..$n;  my @y = map { 2*rand()-1 } 1..$n;  my @z = map { 0.5+rand() } 1..$n;
my ($X,$Y,$Z) = (T(\@x,\@sh), T(\@y,\@sh), T(\@z,\@sh));

my $A = $X->add($Y);
is(stor($A), 1, 'add -> almacenamiento METAL');
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($A), 'add -> pendiente (no esperó)') }
my $B = $A->mul($Z);                         # GPU -> GPU con entrada pendiente
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($B), 'mul sobre entrada pendiente -> también pendiente') }
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($A), 'la entrada pendiente no se sincronizó por usarla en GPU') }
my $C = $B->sub($X)->div($Z);
my @ref = map { (($x[$_]+$y[$_])*$z[$_] - $x[$_]) / $z[$_] } 0..$n-1;
ok(md($C->to_array_flat, \@ref) < 1e-5, 'cadena add->mul->sub->div: valores correctos al leer');
ok(!pend($C), 'leer desde Perl sincroniza (ya no pendiente)');

# Entrada pendiente hacia una op que lee en CPU (relu usa la ruta clásica)
my $D = $X->add($Y);
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($D), 'D pendiente') }
my $R = $D->relu;
ok(md($R->to_array_flat, [ map { my $v = $x[$_]+$y[$_]; $v > 0 ? $v : 0 } 0..$n-1 ]) < 1e-6,
   'op clásica sobre entrada pendiente: sincroniza y da el valor correcto');

# Bias por canal: [1,H,W,C] + [C]  (Module lo usa en cada capa con bias)
my @bv = map { 2*rand()-1 } 1..5;
my $Bv = AI::Telar::Tensor->from_array([@bv], $ctx)->reshape([5]);
AI::Telar::Backend::XS::fallback_reset();
my $XB = $X->add($Bv);
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($XB), 'bias por canal en GPU -> pendiente') }
is_deeply(AI::Telar::Backend::XS::fallback_stats(), {}, 'bias por canal sin fallback a CPU');
ok(md($XB->to_array_flat, [ map { $x[$_] + $bv[$_ % 5] } 0..$n-1 ]) < 1e-6, 'bias por canal: valores correctos');

# relu y relu_backward sobre buffers (fase 2)
my $S  = $X->sub($Y);                                   # pendiente
my $Rl = $S->relu;
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($Rl), 'relu sobre buffers -> pendiente') }
my $dR = $S->relu_backward($Z);
SKIP: { skip 'backend síncrono: no hay trabajo pendiente', 1 unless AI::Telar::Backend::is_async(); ok(pend($dR), 'relu_backward sobre buffers -> pendiente') }
ok(md($Rl->to_array_flat, [ map { my $v = $x[$_]-$y[$_]; $v > 0 ? $v : 0 } 0..$n-1 ]) < 1e-6, 'relu: valores correctos');
ok(md($dR->to_array_flat, [ map { ($x[$_]-$y[$_]) > 0 ? $z[$_] : 0 } 0..$n-1 ]) < 1e-6, 'relu_backward: valores correctos');

# Destruir pendientes sin leerlos: sin crash ni fuga
my $m0 = AI::Telar::Backend::XS::device_allocated_bytes($ctx);
for (1..50) { my $E = $X->add($Y)->mul($Z); }
my $grow = (AI::Telar::Backend::XS::device_allocated_bytes($ctx) - $m0) / 2**20;
ok($grow < 0.5, sprintf('50 cadenas pendientes destruidas sin leer: Metal crece %.2f MB', $grow));

done_testing();
