/* CUDA.xs — módulo XS del backend CUDA (C1, 2026-12-06).
 * El C común está en ../backend_prelude.h y el cuerpo XS en ../backend.xsh (los mismos que usan Metal y CPU).
 * Las XSUB se registran en AI::Telar::Backend::XS, el paquete común: se carga un backend por proceso. */
#include "backend_prelude.h"

MODULE = AI::Telar::Backend::CUDA      PACKAGE = AI::Telar::Backend::XS
PROTOTYPES: ENABLE

INCLUDE: ../backend.xsh
