#ifndef METAL_IMPL_H
#define METAL_IMPL_H

/* --- tipos puenteados entre C y Objective-C --- */
/* Header usado tanto por C/XS como por ObjC++ */
#ifdef __OBJC__
  #import <Metal/Metal.h>
  #import <Foundation/Foundation.h>
  /* Aquí sí podemos usar los tipos reales */
  extern id<MTLCommandBuffer> g_mf_last_cb;
#else
  /* Lado C/XS: no hay ObjC ni Metal visibles */
  typedef unsigned char BOOL;
  extern void *g_mf_last_cb;   /* opaco para XS */
  /* define YES/NO por si acaso */
  #ifndef YES
  #  define YES 1
  #endif
  #ifndef NO
  #  define NO 0
  #endif
#endif


#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "mf_backend.h"
#include "mf_backend_metal.h"   /* contrato del backend (MT_Tensor, mt_*_buf, dispositivos, lotes) */

/* Evita exponer tipos Objective-C/Metal en el header C.
   La implementación puede incluir <Metal/...> y Foundation.
 */

 
#ifdef __cplusplus
extern "C" {
#endif

/* Contexto opaco compartido entre XS y .mm */
typedef struct {
    void* metal_device_ptr;    /* id<MTLDevice>   (opaco aquí) */
    void* command_queue_ptr;   /* id<MTLCommandQueue> (opaco aquí) */
    int   device_id;
    int   is_valid;

    /* -------- CACHE: elementwise -------- */
    /* Kernels (bridged Objective-C pointers) */
    void* k_add;     /* MPSImageAdd*      */
    void* k_sub;     /* MPSImageSubtract* */
    void* k_mul;     /* MPSImageMultiply* */
    void* k_div;     /* MPSImageDivide*   */
    void* k_sqrt;    /* sqrt kernel: MPSUnaryImageKernel* (SquareRoot / Power(0.5)) */

    /* Texturas (última forma usada) */
    int    ew_last_H;
    int    ew_last_W;
    int    ew_last_C;
    void*  ew_texA;   /* id<MTLTexture> */
    void*  ew_texB;   /* id<MTLTexture> */
    void*  ew_texO;   /* id<MTLTexture> */
    int    ew_cppA;   /* channels-per-pixel para A */
    int    ew_cppO;   /* channels-per-pixel para O */
} SimpleMetalContext;
typedef SimpleMetalContext MetalContext;

/* MT_Tensor y MT_STORAGE_*: ver mf_backend.h */

/* ================== DEVICE / CONTEXT ================== */
/* Dispositivos / inicialización */




/* Matmul (intenta GPU; devuelve 1 si corrió en GPU, 0 si no) */

/* ==================== Conv2D (directa = forward) ==================== */
/* NHWC + kernel [KH,KW,Cin,Cout], bias[Cout]; padding: VALID (0s), SAME (-1s), explícito */


/* ================== CONV2D BACKWARD (CPU) ================== */
/* dX: grad wrt input (devuelve [N,H,W,Cin]) */

/* CPU: dW devuelve [KH,KW,Cin,Cout] */
float* conv2d_cpu_backward_dW(
  const float* dY,   int N_dY,int OH,int OW,int Cout,
  const float* X,    int H,int W,int Cin,
  int KH,int KW,
  int strideH,int strideW,
  int padTop,int padLeft,int padBottom,int padRight);

/* CPU: db devuelve [Cout] */

/* ================== CONV2D BACKWARD (GPU stub) ================== */
/* Devuelve 1 si GPU produce salida, 0 si no → XS hará fallback CPU. */


  /* Conv2D backward (weights & bias) – GPU path */
int conv2d_mps_backward_dw(void *ctx_ptr,
                           const float *X, const float *dY,
                           int N,int H,int W,int C,
                           int KH,int KW,int Cin,int Cout,
                           int strideH,int strideW,
                           int padTop,int padLeft,int padBottom,int padRight,
                           float **out_dW);

int conv2d_mps_backward_db(void *ctx_ptr,
                           const float *dY,
                           int N,int OH,int OW,int Cout,
                           float **out_db);


/* ==================== Diagnostics / Prewarm ==================== */
/* Minimal prewarm that forces Metal to build command buffers/encoders.
   Exposed with opaque pointers to keep this header C/XS-safe (no ObjC types). */

void mf_set_ce_pool_enabled(int on);        // 0/1





 



/* ==================== Conv2D Transpose ==================== */
/* GPU/MPS: misma semántica de padding: VALID (0s), SAME (-1), explícito. 
   Entrada NHWC; kernel [KH,KW,Cin,Cout]; bias[Cin]; salida NHWC con C=Cin.
*/
void* conv2d_transpose_mps_forward(
    void* ctx_ptr,
    const float* input,  int N,int H,int W,int C,           /* C debe == Cout del kernel */
    const float* kernel, int KH,int KW,int Cin,int Cout,     /* [KH,KW,Cin,Cout] */
    const float* bias,                                       /* NULL o [Cin] */
    int strideH,int strideW,
    int padTop,int padLeft,int padBottom,int padRight,       /* SAME => -1,-1,-1,-1 */
    int act_type, float act_param,
    /* out: */ float** out_data, int* outN,int* outH,int* outW,int* outC);


/* IMPORTANTE:
   No declaramos aquí versiones CPU *_cpu_forward_ex para evitar colisiones
   si decides implementarlas en Metal.xs. Mantén las CPU en XS o marca las
   del .mm como 'static' para que no exporten símbolo.
*/

/* Host GPU forward (Metal). Devuelve out_data (malloc) o NULL si falla. */
void* upsample2x_forward(
  void* ctx_ptr,
  const float* input, int N,int H,int W,int C,
  float** out_data, int* outN,int* outH,int* outW,int* outC);
  
/* Backward (nuevo) */
void* upsample2x_backward(
  void* ctx_ptr, const float* dY,
  int N, int OH, int OW, int C,
  float** out_dX, int* outN, int* outH, int* outW, int* outC);

/* ReLU forward (GPU). */
  int relu_mps_forward(
  void* ctx_ptr,
  const float* X,
  int N,int H,int W,int C,
  float** out_data
);


/* relu backward in-place: dY <- (X>0) ? dY : 0 */
int relu_mps_backward_inplace(
  void* ctx_ptr,
  const float* X,
  float* dY_inout,
  int N,int H,int W,int C
);

/* ==================== Elementwise básicos ==================== */
/* Todos devuelven 1 si GPU válido, 0 si fallback. out_data = malloc'ed */

int elementwise_add_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N, int H, int W, int C,
  float** out_data
);

int elementwise_sub_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N, int H, int W, int C,
  float** out_data
);

int elementwise_mul_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N, int H, int W, int C,
  float** out_data
);

int elementwise_div_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N, int H, int W, int C,
  float** out_data
);

/* Fused elementwise chain:
   Ejecuta 'iterations' veces la operación binaria indicada por 'op'
   (ELT_ADD/SUB/MUL/DIV) encadenando en GPU sin descargar a host entre pasos.
   Descarga una sola vez al final en out_data (malloc).
   Devuelve 1 si corrió en GPU, 0 si fallback CPU / no disponible. */

int elementwise_sqrt_mps(
  void* ctx_ptr,
  const float* A,
  int N, int H, int W, int C,
  float** out_data
);

/* ===== Elementwise (GPU) =====
   Requisitos: A y B con misma shape NHWC (sin broadcast, por ahora).
   Devuelve 1 si hizo GPU y escribe out_data (malloc); 0 → fallback CPU.
*/
enum {
  ELT_ADD = 0,
  ELT_SUB = 1,
  ELT_MUL = 2,
  ELT_DIV = 3
};

int eltwise_binary_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N,int H,int W,int C,
  int op,          /* ELT_ADD/SUB/MUL/DIV */
  float eps_min,   /* usado para DIV (evitar /0) */
  float** out_data /* malloc */
);

int eltwise_unary_sqrt_mps(
  void* ctx_ptr,
  const float* X,
  int N,int H,int W,int C,
  float** out_data /* malloc */
);

/* InstanceNorm forward (GPU). X NHWC (N==1). Devuelve 1 si OK y asigna *out_data. */
int instance_norm_forward_impl(
  void* ctx_ptr,
  const float* X, int N, int H, int W, int C,
  float eps,
  const float* gamma, /* NULL si !use_affine */
  const float* beta,  /* NULL si !use_affine */
  int use_affine,     /* 0/1 */
  float** out_data    /* malloc dentro del .mm, caller libera */
);


// InstanceNorm (NHWC) backward (GPU)
// x, dy: [N,H,W,C] (float32, NHWC)
// gamma, beta: [C] (beta puede ser NULL)
// eps: estabilidad numérica
// Salidas: dx [N,H,W,C], dgamma [C], dbeta [C] (todas host-allocadas, el caller las free())



/* utilitarios expuestos a Perl: el perfil, las cachés y los ajustes genéricos están en mf_backend.h; los
   exclusivos de Metal, en mf_backend_metal.h */


/* ================== GPU BUFFERS BÁSICOS ================== */

/* crea un buffer GPU a partir de host */

/* copia GPU→GPU cruda */
int mt_copy_gpu_to_gpu_fast(void *ctx_ptr,
                            void *dst_buf, size_t dst_offset,
                            void *src_buf, size_t src_offset,
                            size_t nbytes);

/* copia GPU→GPU usando blit */
int mt_copy_gpu_buffer_to_gpu_buffer(void *ctx_ptr,
                                     void *dst_buf, size_t dst_off,
                                     void *src_buf, size_t src_off,
                                     size_t nbytes);

/* crea un tensor igual (misma forma) pero sin buffer */
MT_Tensor *mt_tensor_create_like(void *ctx_ptr, const MT_Tensor *src);

/* copia N bytes GPU→GPU */

/* libera tensor */

/* ================== NUEVO: CLONE Y SLICE GPU→GPU ================== */

/* clona un tensor que YA está en GPU, mismo ctx */
MT_Tensor *mt_tensor_clone_gpu_to_gpu(void *ctx_ptr,
                                      const MT_Tensor *src);

/* saca los primeros n batches de un tensor NHWC (N,H,W,C) ya en GPU */
MT_Tensor *mt_tensor_slice_n_batch_gpu(void *ctx_ptr,
                                       const MT_Tensor *src,
                                       size_t n);

/* helper para XS: no pide ctx porque lo toma de src->ctx */
MT_Tensor *tensor_slice_n_batch_impl(const MT_Tensor *src, size_t n);

// NUEVO: bajar un tensor que ya está en GPU
int mt_tensor_download_to_host(void *ctx_ptr, MT_Tensor *t);


int mt_concat_forward(
    void *ctx_ptr,
    MT_Tensor *A,
    MT_Tensor *B,
    MT_Tensor **out,
    int axis
);

#ifdef __cplusplus
}
#endif
#endif /* METAL_IMPL_H */