/* CPU.xs — módulo XS del backend de CPU (B3, 2026-11-26).
 * El C común está en ../backend_prelude.h y el cuerpo XS en ../backend.xsh (los mismos que usa Metal).
 * Las XSUB se registran en AI::Telar::Backend::XS, el paquete común: se carga un backend por proceso. */
#include "backend_prelude.h"

MODULE = AI::Telar::Backend::CPU      PACKAGE = AI::Telar::Backend::XS
PROTOTYPES: ENABLE

INCLUDE: ../backend.xsh
