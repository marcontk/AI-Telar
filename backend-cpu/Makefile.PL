# backend-cpu/Makefile.PL — backend de CPU de AI::Telar (B3, 2026-11-26).
# Lo llama el Makefile.PL principal (DIR). Compila el XS común (../backend.xsh, ../backend_prelude.h) contra
# cpu_impl.c, sin frameworks: es el backend de referencia y la ruta en Linux sin GPU.
# Ojo: MakeMaker copia al subdirectorio los atributos del Makefile.PL principal que este no define
# (LDDLFLAGS con -framework Metal/MPS, INC, CC...): los que importan se fijan aquí.
use strict;
use warnings;
use ExtUtils::MakeMaker;
use Config;

my $debug = $ENV{DEBUG} ? 1 : 0;
my $DEF   = "-DMETAL_ML_DEBUG=$debug";

# El XS se compila como C++ (igual que en Metal, donde es Objective-C++); cpu_impl.c como C.
my $cxx = $^O eq 'darwin' ? 'clang++' : ($ENV{CXX} // 'c++');
my $cc  = $^O eq 'darwin' ? 'clang'   : ($Config{cc} // 'cc');

# MakeMaker ejecuta este Makefile.PL dentro del proceso del principal: un `sub MY::postamble` global reemplazaría al
# del padre (las reglas de Metal). Con `local` vale solo mientras se escribe este Makefile.
{
  no warnings 'redefine';
  local *MY::postamble = sub { return <<"MAKEPOST";
cpu_impl\$(OBJ_EXT): cpu_impl.c ../mf_backend.h
	$cc \$(CCCDLFLAGS) -std=c11 -Wall -Wextra -O3 -I.. -c cpu_impl.c -o \$@

../ppport.h:
	cd .. && \$(PERLRUN) -MDevel::PPPort -e 'Devel::PPPort::WriteFile()'
MAKEPOST
  };
  WriteMakefile(
    NAME         => 'AI::Telar::Backend::CPU',
    VERSION_FROM => '../lib/AI/Telar.pm',               # misma versión que la distribución (XS_VERSION)
    DEFINE       => $DEF,
    XS           => { 'CPU.xs' => 'CPU.c' },
    CC           => $cxx,
    CCFLAGS      => "-x c++ $Config{ccflags} -std=c++17 -Wall -Wextra -O3 $DEF"   # CPU.c es C++ (como Metal.c es Objective-C++)
                    . ($^O eq 'darwin' ? ' -Wno-duplicate-decl-specifier' : ''),   # XS_EXTERNAL (clang en C++)
    OPTIMIZE     => '-O3',                             # si no, el optimize de Perl (-O2 -g) se agrega despues y gana
    LD           => $cxx,
    LDDLFLAGS    => $Config{lddlflags},                 # explícito: si no, MakeMaker hereda el del padre (frameworks de Metal)
    OBJECT       => 'CPU$(OBJ_EXT) cpu_impl$(OBJ_EXT)',
    LIBS         => [ $^O eq 'darwin' ? '-lm' : '-lstdc++ -lm' ],   # expf/tanhf; libstdc++ porque CPU.c se compila como C++
                                                        # (en macOS lo pone clang++; ahi -lstdc++ ya no existe)
    INC          => '-I. -I..',
    INST_LIB     => '../blib/lib',                      # el blib de la distribución: también si este Makefile se
    INST_ARCHLIB => '../blib/arch',                     # regenera solo (sin el padre), como al cambiar este archivo
    depend       => { 'CPU.c' => '../ppport.h ../backend.xsh ../backend_prelude.h ../mf_backend.h' },
    clean        => { FILES => 'CPU.c *.o' },
    NO_META      => 1,
    NO_MYMETA    => 1,
    SKIP         => [qw(manifypods)],
  );
}
