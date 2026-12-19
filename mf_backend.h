#ifndef MF_BACKEND_H
#define MF_BACKEND_H
/*
 * Contrato del backend de cómputo de Telar (fase A, 2026-11-22; ver docs/DISENO-backend-portable.md).
 *
 * Todo lo que el XS y Perl necesitan de un backend: el tensor (MT_Tensor), dispositivos y contexto,
 * ciclo de vida y sincronía, y las operaciones sobre buffers (mt_*_buf). Un backend nuevo (CPU, CUDA)
 * implementa estas funciones; lo específico de Metal (texturas, MPS, perfiles) queda en metal_impl.h.
 *
 * Convenciones:
 *  - ctx es un contexto opaco del backend (Metal: SimpleMetalContext*).
 *  - Las operaciones *_buf no esperan: devuelven tensores con trabajo pendiente (MT_Tensor.pending);
 *    mt_tensor_in / mt_tensor_sync_host esperan antes de leer desde la CPU.
 *  - Devuelven NULL (o 0) si no aplican a la entrada; el llamador decide el respaldo.
 *  - Imágenes en NHWC; pesos de convolución en HWIO [KH, KW, Cin, Cout]; tensores de hasta 8 dimensiones.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Tensor ---- */
typedef struct MT_Tensor{
    void    *ctx;           /* contexto del backend (opaco; Metal: SimpleMetalContext*) */
    int      ndims;         /* p.ej. 4 para NHWC */
    int64_t  dims[8];       /* hasta 8 dimensiones, fila mayor */
    size_t   nbytes;        /* bytes válidos (host o dispositivo) */
    float   *data;          /* buffer host (opcional) */
    void    *dev_buf;       /* buffer del dispositivo (Metal: id<MTLBuffer> puenteado) */
    int      owns_data;     /* 1 si hay que free(data) */
    // void     *owner;   /* opaco: en XS podrías castear a SV* si quieres */
    struct MT_Tensor *owner;
    int      storage;       /* MT_STORAGE_*: quién es dueño de data (fase 1a, 2026-11-19) */
    void    *pending;       /* trabajo pendiente que escribe este tensor (Metal: id<MTLCommandBuffer>) o NULL */
} MT_Tensor;

/* Propiedad del almacenamiento de un MT_Tensor (calloc => 0 => HOST):
 *   HOST  : data es malloc propio  -> se libera con free()
 *   DEVICE: data es alias de [dev_buf contents] -> se libera el MTLBuffer, no data
 *   VIEW  : data pertenece a otro tensor -> no se libera nada salvo el struct */
enum { MT_STORAGE_HOST = 0, MT_STORAGE_DEVICE = 1, MT_STORAGE_VIEW = 2 };

/* ---- Dispositivos, contexto e inicialización ---- */
int         mf_backend_available(void);
void*       mf_devices_get(void);             /* NSArray<id<MTLDevice>>* opaco */
void        mf_devices_release(void* devices);
int         get_device_count_impl(void* devices);
const char* get_device_name_impl(void* devices, int index);  /* malloc'ed; liberar con free_device_name_impl */
uint64_t    get_device_memory_impl(void* devices, int index);
int         get_device_is_discrete_impl(void* devices, int index);
int         get_device_is_headless_impl(void* devices, int index);   /* 1: no maneja pantalla */
int         get_device_has_unified_memory_impl(void* devices, int index);
void        free_device_name_impl(const char* name);
void*       mf_context_create(int device_id);
void        mf_context_destroy(void* context_ptr);
int         mf_backend_init(void);
void        mf_backend_finalize(void);
unsigned long long mf_device_allocated_bytes(void *ctx_ptr);

/* ---- Ciclo de vida del tensor (memoria del dispositivo, sincronía con la CPU) ---- */
void          mt_tensor_release_gpu(MT_Tensor *t);
int           mt_tensor_promote_device(MT_Tensor *t);
void          mt_tensor_sync_host(MT_Tensor *t);
MT_Tensor    *mt_tensor_view_shape(MT_Tensor *A, int nd, const int64_t *dims);
MT_Tensor    *mt_tensor_in(MT_Tensor *t);
void *mt_make_gpu_buffer_from_host(void *ctx_ptr,
                                   const void *host_buf,
                                   size_t nbytes);
void mt_tensor_free(void *ctx_ptr, MT_Tensor *t);

/* ---- Ejecución: lotes de operaciones, sincronía y diagnóstico ---- */
void mf_flush_last_cb(void);
int  mf_get_auto_sync(void);
void mf_set_auto_sync(int v);
int           mf_get_debug(void);
void          mf_set_debug(int v);
int           mf_matmul_impl(int v);                 /* 0 auto, 1 MPS, 2 kernel propio; -1: consulta */
void          mf_batch_set(int on, int max_ops, double wait_us);   /* lotes de operaciones (ver metal_impl.mm) */
void          mf_batch_flush_c(void);
void          mt_queue_sync(void *ctx);          /* espera a que la GPU termine todo lo encolado, sin copiar datos */
int           mf_batch_get(void);

/* ---- Operaciones elemento a elemento, reducciones y forma ---- */
MT_Tensor    *mt_eltwise_binary_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int op);
MT_Tensor    *mt_ew_bcast_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int op);   /* broadcast NumPy, rango <= 8 */
MT_Tensor    *mt_ew_unary_buf(void *ctx_ptr, MT_Tensor *A, int op, float alpha);   /* unario, cualquier forma */
MT_Tensor    *mt_reduce_buf(void *ctx_ptr, MT_Tensor *A, unsigned axes_mask, int op, int keepdims);   /* sum/mean/max/min por ejes */
MT_Tensor    *mt_permute_buf(void *ctx_ptr, MT_Tensor *A, const int *perm);       /* permute de ejes */
MT_Tensor    *mt_upsample2x_buf(void *ctx_ptr, MT_Tensor *A, int backward);
MT_Tensor    *mt_pad_crop2d_buf(void *ctx_ptr, MT_Tensor *X, int top, int left, int OH, int OW);   /* ventana desplazada, 0 fuera (2026-12-07) */
MT_Tensor    *mt_concat_ch_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B);
MT_Tensor    *mt_reduce_ch_buf(void *ctx_ptr, MT_Tensor *X);
MT_Tensor    *mt_slice_ch_buf(void *ctx_ptr, MT_Tensor *X, int c0, int Cs);
MT_Tensor    *mt_chsum_buf(void *ctx_ptr, MT_Tensor *X);
MT_Tensor    *mt_affine_ch_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *S, MT_Tensor *Bv);
MT_Tensor    *mt_dropout_buf(void *ctx_ptr, MT_Tensor *X, float p, uint32_t seed);

/* ---- Álgebra, embedding y normalización ---- */
MT_Tensor    *mt_bmm_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int ta, int tb);   /* matmul por lotes (MPS) */
MT_Tensor    *mt_gather_rows_buf(void *ctx_ptr, MT_Tensor *T, const int *idx, size_t n);                       /* embedding */
MT_Tensor    *mt_scatter_rows_buf(void *ctx_ptr, MT_Tensor *G, const int *off, const int *pos, size_t V);    /* backward embedding (CSR) */
int           mt_layernorm_fwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, MT_Tensor **Y, MT_Tensor **M, MT_Tensor **R);
MT_Tensor    *mt_layernorm_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *M, MT_Tensor *R);
/* LSTM (cell 0) / GRU (cell 1) fusionadas: toda la recurrencia en una llamada (ver cpu_impl.c); 0 = no aplica */
int           mt_rnn_seq_fwd_buf(void *ctx_ptr, MT_Tensor *Xp, MT_Tensor *U, MT_Tensor *Bh, int cell, int reverse,
                                 int N, int L, int H, MT_Tensor **Hs_out, MT_Tensor **Cache_out);
int           mt_rnn_seq_bwd_buf(void *ctx_ptr, MT_Tensor *dH, MT_Tensor *Cache, MT_Tensor *U, int cell, int reverse,
                                 int N, int L, int H, MT_Tensor **dXp_out, MT_Tensor **dZh_out);
MT_Tensor    *mt_instance_norm_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, int use_affine);
MT_Tensor    *mt_l2norm_ch_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, float eps);
int           mt_bn_fwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Gm, MT_Tensor *Bt, float eps, int relu,
                            MT_Tensor **Y_out, MT_Tensor **St_out);
int           mt_bn_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *Gm, MT_Tensor *St, MT_Tensor *Yr,
                            MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out);
MT_Tensor    *mt_softmax_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G);
int           mt_instance_norm_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *Ym, float eps, MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out);

/* ---- Convolución y pooling (NHWC, pesos HWIO) ---- */
MT_Tensor    *mt_conv2d_transpose_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR, int act, float act_param);
MT_Tensor    *mt_conv2d_dw_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, int KH, int KW, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW);
MT_Tensor    *mt_conv2d_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR, int act, float act_param, int dH, int dW);
MT_Tensor    *mt_conv2d_dx_buf(void *ctx_ptr, MT_Tensor *dY, MT_Tensor *Wt, int H, int W, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW);
MT_Tensor    *mt_pool2d_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, int mode,
                             int kh, int kw, int sh, int sw, int pT, int pL, int OH, int OW, int incl);
int           mt_deconv2d_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *dY, int sH, int sW, int pT, int pL, int pB, int pR, MT_Tensor **dX_out, MT_Tensor **dW_out);

/* ---- Pérdidas y optimizadores ---- */
int           mt_optim_step_multi(void *ctx_ptr, int np, MT_Tensor **W, MT_Tensor **G, MT_Tensor **M, MT_Tensor **V, const float *c1, const float *c2, int mode, float lr, float b1, float b2, float eps, float wd, float mom, MT_Tensor **Wo, MT_Tensor **Mo, MT_Tensor **Vo);
int           mt_mse_mask_buf(void *ctx_ptr, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float inv_den, MT_Tensor **dP_out, MT_Tensor **part_out);
int           mt_adam_step_buf(void *ctx_ptr, MT_Tensor *Th, MT_Tensor *Gr, MT_Tensor *Mo, MT_Tensor *Vo, float lr, float b1, float b2, float eps, float c1, float c2, float wd);
int           mt_masked_loss_buf(void *ctx_ptr, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float beta, MT_Tensor **dP_out, MT_Tensor **part_out);
int           mt_softmax_ce_buf(void *ctx_ptr, MT_Tensor *Z, MT_Tensor *T, MT_Tensor *M, int sparse, float inv_den,
                                MT_Tensor **dZ_out, MT_Tensor **part_out);

/* ---- Perfil, cachés y ajustes (2026-11-26) ----
 * Todo backend los implementa, pero pueden no hacer nada (devolver 0 o el valor por omisión): no cambian
 * resultados, solo cómo se mide o qué variante de algoritmo se usa. Los ajustes exclusivos de Metal (MPSGraph o
 * kernels propios) están en mf_backend_metal.h. */
void          mf_gpu_prof(int on);                       /* 0 apaga; 1 por etiqueta; 2 por op */
void          mf_gpu_prof_label(const char *lab);
int           mf_gpu_prof_snapshot(void);                /* n.º de etiquetas; leer con mf_gpu_prof_entry */
const char   *mf_gpu_prof_entry(int i, double *ms, int *n);
int           mf_gpu_prof_tl_snapshot(void);             /* línea de tiempo: n.º de envíos */
const char   *mf_gpu_prof_tl_entry(int i, double *tc, double *ts, double *te);
double        mf_host_time(void);                        /* segundos, misma base que la línea de tiempo */
void          mt_diag_op_cost(void *ctx_ptr, int n, size_t bytes, double *out);   /* out[9]: costos por pieza */
void          mf_conv_cache_clear(void);
unsigned long mf_conv_cache_stats(void);
void          mf_add_cache_clear(void);
void          mf_prewarm_all_ctx(void *ctx_ptr, int do_sync);
void          mf_set_auto_sync_logged(int v);
int           mf_matmul_splitk(int v);                   /* < 0: solo consulta (igual en los siguientes) */
int           mf_fast_paths(int v);
int           mf_heap_set(int on);
void          mf_heap_stats(unsigned long *from_heap, unsigned long *from_device);
/* Contadores de diagnóstico (buffer_stats, queue_stats; B3 2026-11-26): los define el backend y pueden quedar en 0. */
extern unsigned long g_mf_buf_promote, g_mf_buf_make, g_mf_buf_release;   /* buffers de dispositivo: promovidos, creados, liberados */
extern unsigned long g_mf_n_commit, g_mf_n_wait, g_mf_n_batch_ops;        /* envíos al dispositivo, esperas de la CPU, ops en lote */
extern double        g_mf_wait_ms;                                        /* ms que la CPU esperó al dispositivo */

#ifdef __cplusplus
}
#endif
#endif /* MF_BACKEND_H */
