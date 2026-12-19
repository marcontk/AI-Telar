# Todo símbolo que el bundle resuelve en tiempo de carga ("dynamically looked up")
# debe venir de Perl. Una función declarada en metal_impl.h y no definida (o definida
# con otra firma, que la deja con nombre C++) carga en Apple Silicon por enlace
# perezoso, pero hace fallar el dlopen en macOS Intel.
use strict;
use warnings;
use Test::More;

my ($bundle) = grep { -f } map { "$_/auto/AI/Telar/Backend/Metal/Metal.bundle" } @INC;
plan skip_all => 'Metal.bundle no encontrado (correr con -Mblib)' unless $bundle;
my $nm = `which nm 2>/dev/null`; chomp $nm;
plan skip_all => 'nm no disponible' unless $nm;

my @lazy = grep { /dynamically looked up/ } `$nm -m "$bundle" 2>/dev/null`;
plan skip_all => 'nm -m sin salida' unless defined $lazy[0] || $? == 0;
my @bad = map { /external (\S+)/ ? $1 : () } @lazy;
@bad = grep { !/^_(Perl|PL_|perl_|boot_|XS)/ } @bad;

is(scalar(@bad), 0, 'sin símbolos no definidos fuera de Perl')
    or diag("no definidos: @bad");
done_testing;
