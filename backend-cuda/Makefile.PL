# backend-cuda/Makefile.PL — backend CUDA de AI::Telar (C1, 2026-12-06).
# Lo llama el Makefile.PL principal (DIR) cuando encuentra nvcc. Compila el XS común (../backend.xsh,
# ../backend_prelude.h) con el compilador C++ del sistema y cuda_impl.cu con nvcc; enlaza con cudart y cublas.
# cpu_bridge.c es el backend de CPU con los símbolos renombrados (cpu_*): calcula lo que aún no tiene kernel.
# Como en backend-cpu: MakeMaker copia al subdirectorio los atributos del principal; los que importan se fijan aquí.
#   CUDA_HOME: raíz de CUDA (si no, la del nvcc encontrado o /usr/local/cuda)
#   Arquitectura: perl Makefile.PL CUDA_ARCH=sm_120 en el principal (por omisión, la GPU de esta máquina)
use strict;
use warnings;
use ExtUtils::MakeMaker;
use Config;
use File::Basename qw(dirname);

my $debug = $ENV{DEBUG} ? 1 : 0;
my $DEF   = "-DMETAL_ML_DEBUG=$debug";

sub cuda_home {
    return $ENV{CUDA_HOME} if $ENV{CUDA_HOME} && -x "$ENV{CUDA_HOME}/bin/nvcc";
    return '/usr/local/cuda' if -x '/usr/local/cuda/bin/nvcc';
    for my $d (split /:/, $ENV{PATH} // '') { return dirname($d) if -x "$d/nvcc" }
    return;
}
my $CUDA = cuda_home() or die "backend-cuda: no se encontró nvcc (CUDA_HOME, /usr/local/cuda o PATH)\n";
my $NVCC = "$CUDA/bin/nvcc";
my $LIB  = -d "$CUDA/lib64" ? "$CUDA/lib64" : "$CUDA/lib";
my $ARCH = $ENV{TELAR_CUDA_ARCH} ? "-arch=$ENV{TELAR_CUDA_ARCH}" : '-arch=native';

my $cxx = $ENV{CXX} // 'c++';
my $cc  = $Config{cc} // 'cc';

{
  no warnings 'redefine';
  local *MY::postamble = sub { return <<"MAKEPOST";
cuda_impl\$(OBJ_EXT): cuda_impl.cu ../mf_backend.h
	$NVCC $ARCH -O3 -std=c++17 -Xcompiler -fPIC,-Wall -I.. -c cuda_impl.cu -o \$@

../ppport.h:
	cd .. && \$(PERLRUN) -MDevel::PPPort -e 'Devel::PPPort::WriteFile()'

cpu_bridge\$(OBJ_EXT): cpu_bridge.c cpu_rename.h ../backend-cpu/cpu_impl.c ../mf_backend.h
	$cc \$(CCCDLFLAGS) -std=c11 -Wall -Wextra -O3 -I.. -c cpu_bridge.c -o \$@
MAKEPOST
  };
  WriteMakefile(
    NAME         => 'AI::Telar::Backend::CUDA',
    VERSION_FROM => '../lib/AI/Telar.pm',               # misma versión que la distribución (XS_VERSION)
    DEFINE       => $DEF,
    XS           => { 'CUDA.xs' => 'CUDA.c' },
    CC           => $cxx,
    CCFLAGS      => "-x c++ $Config{ccflags} -std=c++17 -Wall -Wextra -O3 $DEF",   # CUDA.c es C++ (como CPU.c)
    OPTIMIZE     => '-O3',                             # si no, el optimize de Perl (-O2 -g) se agrega despues y gana
    LD           => $cxx,
    LDDLFLAGS    => "$Config{lddlflags} -Wl,-rpath,$LIB",
    OBJECT       => 'CUDA$(OBJ_EXT) cuda_impl$(OBJ_EXT) cpu_bridge$(OBJ_EXT)',   # cpu_bridge: puente a CPU (C1)
    LIBS         => ["-L$LIB -lcudart -lcublas -lstdc++ -lm"],   # libstdc++: cuda_impl.cu es C++ (destructores, __gxx_personality_v0)
    INC          => '-I. -I..',
    INST_LIB     => '../blib/lib',
    INST_ARCHLIB => '../blib/arch',
    depend       => { 'CUDA.c' => '../ppport.h ../backend.xsh ../backend_prelude.h ../mf_backend.h' },
    clean        => { FILES => 'CUDA.c *.o' },
    NO_META      => 1,
    NO_MYMETA    => 1,
    SKIP         => [qw(manifypods)],
  );
}
