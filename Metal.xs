/* Metal.xs — módulo XS del backend Metal (B1, 2026-11-26).
 * El C común está en backend_prelude.h y el cuerpo XS en backend.xsh (compartidos con otros backends).
 * Las XSUB se registran en AI::Telar::Backend::XS (B2): el paquete común de cualquier backend; se carga uno por proceso. */
#define MF_BACKEND_METAL 1
#include "backend_prelude.h"

MODULE = AI::Telar::Backend::Metal      PACKAGE = AI::Telar::Backend::XS
PROTOTYPES: ENABLE

INCLUDE: backend.xsh
