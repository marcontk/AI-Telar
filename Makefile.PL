use strict;
use warnings;
use ExtUtils::MakeMaker;
use Config;

# ===========================
# usar para logs
# DEBUG=1 perl Makefile.PL
# make
# ===========================

# Windows no esta soportado: los backends usan banderas de gcc/clang. La cadena exacta "OS unsupported"
# es la que los probadores de CPAN reconocen para calificar NA en vez de llenar la pagina de informes rojos.
die "OS unsupported\n" if $^O eq 'MSWin32';

# ---- Plataforma (B5, 2026-11-27): macOS construye los backends Metal y CPU; otro sistema, solo el de CPU ----
my $MAC = $^O eq 'darwin';
my $SDK = '';
if ($MAC) {
  $SDK = `xcrun --show-sdk-path 2>/dev/null`; chomp $SDK;
  die "AI::Telar needs the Xcode Command Line Tools (macOS SDK not found). Install them with:\n"
    . "    xcode-select --install\n" unless $SDK && -d "$SDK/System/Library/Frameworks/Metal.framework";
}

# Detectar flag DEBUG del usuario
my $debug = $ENV{DEBUG} ? 1 : 0;
my $DEF   = "-DMETAL_ML_DEBUG=$debug";

# Rutas de frameworks (top-level y subframework de MPS NN)
my $F_TOP = "-F$SDK/System/Library/Frameworks";
my $F_MPS_SUB = "-F$SDK/System/Library/Frameworks/MetalPerformanceShaders.framework/Frameworks";

# isysroot + ambos -F (TOP y SUB)
my $SYSROOT = "-isysroot $SDK $F_TOP $F_MPS_SUB";

my $cc      = 'clang++';
my $ccflags = join ' ',
  $Config{ccflags},
  $SYSROOT,
  '-fobjc-arc -std=c++17 -Wall -Wextra -O3',
  '-Wno-duplicate-decl-specifier';   # XS_EXTERNAL de XSUB.h (Perl) repite 'extern' al compilar como C++

# my $objects = 'Metal$(OBJ_EXT) metal_impl$(OBJ_EXT) metal_instnorm$(OBJ_EXT)';
my $objects = 'Metal$(OBJ_EXT) metal_impl$(OBJ_EXT)';

# CORE de Perl para encontrar EXTERN.h, etc.
my $perl_core = "$Config{archlib}/CORE";

# Incluye: tu include local + CORE + headers explícitos del subframework
my $inc = join ' ',
  qq{-I.},
  qq{-I"$perl_core"},
  qq{-I"$SDK/System/Library/Frameworks/MetalPerformanceShaders.framework/Frameworks/MPSNeuralNetwork.framework/Headers"};

# ---- CUDA (C1, 2026-12-06): fuera de macOS se construye también backend-cuda si hay nvcc ----
# Arquitectura: perl Makefile.PL CUDA_ARCH=sm_120 (por omisión, la GPU de esta máquina); se pasa a backend-cuda/Makefile.PL.
my ($CUDA_ARCH) = map { /^CUDA_ARCH=(.+)$/ ? $1 : () } @ARGV;
@ARGV = grep { !/^CUDA_ARCH=/ } @ARGV;
$ENV{TELAR_CUDA_ARCH} = $CUDA_ARCH if $CUDA_ARCH;
my $HAS_NVCC = 0;
unless ($MAC) {
  $HAS_NVCC = 1 if grep { $_ && -x "$_/bin/nvcc" } $ENV{CUDA_HOME}, '/usr/local/cuda';
  $HAS_NVCC = 1 if grep { -x "$_/nvcc" } split /:/, $ENV{PATH} // '';
}

my %common = (
  DISTNAME     => 'AI-Telar',
  VERSION_FROM => 'lib/AI/Telar.pm',              # AI::Telar::Backend::Metal debe tener la misma versión (XS_VERSION)
  DIR          => ['backend-cpu', ($HAS_NVCC ? 'backend-cuda' : ())],   # CPU (B3) siempre; CUDA (C1) si hay nvcc
  OPTIMIZE           => '-O3',      # el padre lo propaga a backend-cpu y backend-cuda (PASTHRU) y manda
                                    # sobre el que ellos fijen; sin esto rige el de Perl (-O2 -g)
  MIN_PERL_VERSION   => '5.020',
  CONFIGURE_REQUIRES => { 'ExtUtils::MakeMaker' => '6.64' },
  PREREQ_PM => {
    'PDL'                    => '2.0',
    'JSON::PP'               => 0,
    'Digest::SHA'            => 0,   # Text::SentenceEncoder: SHA-256 de los modelos bajados
    'List::Util'             => '1.33',
    'Scalar::Util'           => 0,
    'POSIX'                  => 0,
    'Time::HiRes'            => 0,
    'IO::Uncompress::Gunzip' => 0,
  },
  TEST_REQUIRES => { 'Test::More' => '0.98', 'File::Temp' => 0, 'Test::Exception' => 0 },   # t/01-basic.t

  ABSTRACT_FROM => 'lib/AI/Telar.pm',
  AUTHOR       => 'Marcelo A. Contreras Kohl <marcontk@gmail.com>',
  LICENSE      => 'perl_5',
  META_MERGE   => {
    'meta-spec' => { version => 2 },
    resources   => {
      repository => { type => 'git', url => 'https://github.com/marcontk/AI-Telar.git', web => 'https://github.com/marcontk/AI-Telar' },
      bugtracker => { web => 'https://github.com/marcontk/AI-Telar/issues' },
    },
    prereqs => { runtime => { recommends => { 'PDL::NetCDF' => 0 } } },   # tools/ y ejemplos InSAR (.grd)
    no_index => { directory => [ qw(t tools examples test bench docs) ] },
  },
  clean => { FILES => 'Metal.c *.o ppport.h.bak' },

);

# Metal (solo macOS): el módulo XS principal es AI::Telar::Backend::Metal
my %metal = (
  NAME         => 'AI::Telar::Backend::Metal',             # el módulo XS (XSLoader); la distribución es AI-Telar
  DEFINE       => $DEF,                               # para Metal.xs → Metal.c
  XS           => { 'Metal.xs' => 'Metal.c' },

  CC           => $cc,
  CCFLAGS      => "$ccflags $DEF",

  # Usar clang++ para linkear
  LD           => 'clang++',

  # Linkea MPS y, por si acaso, el subframework NN
  LDDLFLAGS    => join(' ',
                    $Config{lddlflags},
                    $SYSROOT,
                    '-framework Metal',
                    '-framework MetalPerformanceShaders',
                    '-framework MPSNeuralNetwork',   # <- añade el subframework
                    '-framework Foundation',
                    '-weak_framework MetalPerformanceShadersGraph',   # conv con MPSGraph (macOS 12+); débil: carga igual sin él
                  ),

  OBJECT       => $objects,
  INC          => $inc,
  depend       => { 'Metal.c' => 'ppport.h backend.xsh backend_prelude.h mf_backend.h mf_backend_metal.h metal_impl.h' },   # XS común (B1)
);

# Otro sistema: sin XS en este directorio (MakeMaker compilaría Metal.xs si lo encuentra); el XS es el de backend-cpu
my %no_metal = (
  NAME    => 'AI::Telar',
  LD      => ($ENV{CXX} // 'c++'),   # viaja por PASTHRU a backend-cpu/backend-cuda, que enlazan C++
  XS      => {},
  C       => [],
  H       => [],
  OBJECT  => '',
);

WriteMakefile(%common, ($MAC ? %metal : %no_metal));

sub MY::postamble { return '' unless $MAC; return <<'MAKEPOST';
ppport.h:
	$(PERLRUN) -MDevel::PPPort -e 'Devel::PPPort::WriteFile()'

metal_impl$(OBJ_EXT): metal_impl.mm metal_impl.h
	$(CC) $(CCFLAGS) $(INC) -c metal_impl.mm -o $@

Metal$(OBJ_EXT): Metal.c
	$(CC) $(CCFLAGS) $(INC) -x objective-c++ -c Metal.c -o $@

# **NUEVA** regla: compila metal_instnorm.mm
# metal_instnorm$(OBJ_EXT): metal_instnorm.mm metal_impl.h
#	$(CC) $(CCFLAGS) $(INC) -c metal_instnorm.mm -o $@

MAKEPOST
}