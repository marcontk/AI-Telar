#pragma once
#include <math.h>

/* Códigos de activación compartidos entre .mm y .xs */
enum MetalActType {
  ACT_NONE    = 0,
  ACT_RELU    = 1,
  ACT_LEAKY   = 2,
  ACT_SIGMOID = 3,
  ACT_TANH    = 4
};

/* Función inline común (nombre único para evitar colisiones) */
static inline float metal_act_apply(float x, int act_type, float a)
{
  switch (act_type) {
    case ACT_RELU:     return x > 0.f ? x : 0.f;
    case ACT_LEAKY:    return x > 0.f ? x : a * x;     /* a = alpha */
    case ACT_SIGMOID:  return 1.f / (1.f + expf(-x));
    case ACT_TANH:     return tanhf(x);
    default:           return x; /* ACT_NONE */
  }
}
