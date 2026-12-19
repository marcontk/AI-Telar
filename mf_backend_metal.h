/* mf_backend_metal.h — ajustes y diagnóstico exclusivos del backend Metal (2026-11-26).
 * No son parte del contrato (mf_backend.h): eligen entre MPSGraph y los kernels propios de Metal. Otro backend no
 * los implementa; desde Perl se llaman solo si existen (AI::Telar::Backend::Metal->can(...)). */
#ifndef MF_BACKEND_METAL_H
#define MF_BACKEND_METAL_H
#ifdef __cplusplus
extern "C" {
#endif
int           mf_conv_backend(int v);       /* 1 MPSGraph, 0 kernels propios; < 0 consulta */
int           mf_deconv_backend(int v);
int           mf_in_backend(int v);
int           mf_dw_nchw(int v);            /* dW de conv en MPSGraph: 0 NHWC/HWIO, 1 NCHW/OIHW, 2 como forward */
int           mf_mpsg_available(void);
unsigned long mf_mpsg_conv_hits(void);
#ifdef __cplusplus
}
#endif
#endif /* MF_BACKEND_METAL_H */
