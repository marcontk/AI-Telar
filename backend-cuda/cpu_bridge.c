/* cpu_bridge.c — el backend de CPU compilado dentro del módulo CUDA, con los símbolos renombrados (cpu_mt_*, ...).
 * cuda_impl.cu lo usa como puente para las operaciones que aún no tienen kernel (C1, 2026-12-06). */
#include "cpu_rename.h"
#include "../backend-cpu/cpu_impl.c"
