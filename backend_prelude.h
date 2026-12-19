/* backend_prelude.h — parte C común del XS de los backends (B1, 2026-11-26).
 * La incluye <Backend>.xs antes de su línea MODULE; el cuerpo XS está en backend.xsh.
 * MT_Tensor está definido en mf_backend.h: mantener este XS en sync si cambia el layout. */

#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include "ppport.h"
#ifdef MF_BACKEND_METAL
#include "metal_impl.h"      /* Metal: contrato + específico de Metal */
#else
#include "mf_backend.h"      /* otro backend: solo el contrato */
#endif
#include <stdint.h>
#include <math.h>
#/* async / sync control (implemented in metal_impl.mm) */
void mf_flush_last_cb(void);
int  mf_get_auto_sync(void);
void mf_set_auto_sync(int v);
#include <stdint.h>
#include <math.h>



#ifndef METAL_ML_DEBUG
#define METAL_ML_DEBUG 0
#endif
#include <stdio.h>
/* XS debug helper: XSDBG(level, ...) solo loguea si METAL_ML_DEBUG >= level */
#if METAL_ML_DEBUG
#  define XSDBG(lvl, fmt, ...) do { if ((lvl) <= METAL_ML_DEBUG) fprintf(stderr, "[MetalML/XS] " fmt "\n", ##__VA_ARGS__); } while(0)
#else
#  define XSDBG(lvl, fmt, ...) do{}while(0)
#endif



/* (2026-11-26) declaraciones de la API antigua retiradas: el XS usa solo mf_backend.h y mf_backend_metal.h */





#ifndef MLDBG_XS
#define MLDBG_XS(fmt, ...) do { \
  fprintf(stderr, "[MetalML/XS] " fmt "\n", ##__VA_ARGS__); \
} while (0)
#endif


#ifndef MT_ASSIGN
#define MT_ASSIGN(dst, src)                             \
  do {                                                  \
    (dst)->ndims = (src)->ndims;                        \
    for (int _i = 0; _i < 8; ++_i)                      \
      (dst)->dims[_i] = (src)->dims[_i];                \
    (dst)->data      = (src)->data;                     \
    (dst)->ctx       = (src)->ctx;                      \
    (dst)->owner     = (src)->owner;                    \
    (dst)->owns_data = 0; /* cabecera comparte data */  \
  } while (0)
#endif



/* Helper: accept either plain IV, blessed scalar ref to IV, or blessed hashref
   containing the native pointer under 'ptr' (or '_ptr') */
static inline MT_Tensor* sv_to_tensor_raw(SV *sv) {
  if (!sv) return NULL;
  if (SvROK(sv)) {
    SV *rv = SvRV(sv);
    switch (SvTYPE(rv)) {
      case SVt_IV:
      case SVt_PVIV:
      case SVt_PVMG:
        return INT2PTR(MT_Tensor*, SvIV(rv));
      case SVt_PVHV: {
        HV *hv = (HV*)rv;
        SV **svp = hv_fetch(hv, "ptr", 3, 0);
        if (!svp || !*svp) svp = hv_fetch(hv, "_ptr", 4, 0);
        if (svp && *svp) {
          return INT2PTR(MT_Tensor*, SvIV(*svp));
        }
        return NULL;
      }
      default:
        /* Unexpected referent type (e.g., AV). Not a tensor */
        return NULL;
    }
  }
  /* Not a reference: allow plain IV */
  return INT2PTR(MT_Tensor*, SvIV(sv));
}
/* fase 1c: toda op que lee un tensor desde CPU espera sus escrituras GPU pendientes */
static inline MT_Tensor* sv_to_tensor(SV *sv) { return mt_tensor_in(sv_to_tensor_raw(sv)); }

/* Forward declarations for helpers used before their definitions */
static MT_Tensor* _mt_tensor_from_buf_like(const MT_Tensor *like, float *buf_owned);


/* === Activaciones (deben coincidir con metal_impl.mm) === */
enum MetalActType {
  ACT_NONE   = 0,
  ACT_RELU   = 1,
  ACT_LEAKY  = 2,
  ACT_SIGMOID= 3,
  ACT_TANH   = 4
};

static inline float _act_apply(float x, int act_type, float a)
{
  switch (act_type) {
    case ACT_RELU:   return x > 0.f ? x : 0.f;
    case ACT_LEAKY:  return x > 0.f ? x : a * x;           /* a = alpha */
    case ACT_SIGMOID:return 1.f / (1.f + expf(-x));
    case ACT_TANH:   return tanhf(x);
    default:         return x; /* ACT_NONE */
  }
}


/* ===== Contador de fallbacks GPU -> CPU =====
 * Cada punto del XS donde una op con ruta GPU termina ejecutándose en CPU
 * llama mf_fb_hit("op"). No cambia el comportamiento (el fallback se mantiene
 * para máquinas legacy); solo lo hace visible desde Perl:
 *   AI::Telar::Backend::Metal::fallback_stats()  -> { op => n, ... }
 *   AI::Telar::Backend::Metal::fallback_reset()
 */
#define MF_FB_MAX 64
static struct { const char *op; UV n; } g_mf_fb[MF_FB_MAX];
static int g_mf_fb_used = 0;

static void mf_fb_hit(const char *op) {
  for (int i = 0; i < g_mf_fb_used; ++i)
    if (strcmp(g_mf_fb[i].op, op) == 0) { g_mf_fb[i].n++; return; }
  if (g_mf_fb_used < MF_FB_MAX) { g_mf_fb[g_mf_fb_used].op = strdup(op); g_mf_fb[g_mf_fb_used].n = 1; g_mf_fb_used++; }
}

/* ===== Helpers de forma y (des)serialización ===== */

static int sv_is_arrayref(SV *sv) {
  return (SvOK(sv) && SvROK(sv) && SvTYPE(SvRV(sv)) == SVt_PVAV);
}










/* funciones CPU antiguas que ya no se llaman: se conservan, sin warning de 'unused' */
#ifndef MF_UNUSED
#define MF_UNUSED __attribute__((unused))
#endif

/* Detecta dims recursivamente: soporta 1D/2D/4D (rectangulares) */
static MF_UNUSED int detect_shape_dims(SV *top, int64_t dims[], int maxdims) {
  int level = 0;
  SV *cur = top;
  while (level < maxdims && sv_is_arrayref(cur)) {
    AV *av = (AV*)SvRV(cur);
    SSize_t len = av_len(av) + 1;            /* -1 si vacía, así que +1 -> 0 */
    if (len < 0) len = 0;
    dims[level] = (int64_t)len;
    if (len == 0) { level++; break; }
    SV **first = av_fetch(av, 0, 0);
    if (!first || !*first) { level++; break; }
    cur = *first;
    level++;
  }
  return level;
}

/* Verifica rectangularidad en el nivel actual (opcional, pero útil) */
static MF_UNUSED void assert_rectangular(SV *sv, int level, int64_t dims[]) {
  if (!sv_is_arrayref(sv)) croak("Expected array ref at level %d", level);
  AV *av = (AV*)SvRV(sv);
  SSize_t len = av_len(av) + 1;
  if (len != (SSize_t)dims[level])
    croak("Non-rectangular tensor at level %d", level);
  for (SSize_t i=0;i<len;i++) {
    SV **e = av_fetch(av, i, 0);
    if (!e) croak("Undef element at level %d", level);
    if (level+1 < 4 && dims[level+1] > 0 && sv_is_arrayref(*e)) {
      assert_rectangular(*e, level+1, dims);
    }
  }
}

/* Aplana recursivo en orden row-major N,H,W,C (o 2D/1D) */
static MF_UNUSED void flatten_rec(SV *sv, int level, int ndims, const int64_t dims[],
                        float *out, size_t *pos) {
  if (level == ndims) {
    /* No debería pasar: siempre iteramos arrays hasta nivel final */
    croak("Internal: flatten level overflow");
  }
  if (!sv_is_arrayref(sv)) {
    /* nivel final: elemento escalar */
    out[(*pos)++] = (float)SvNV(sv);
    return;
  }
  AV *av = (AV*)SvRV(sv);
  SSize_t len = av_len(av) + 1;
  if (len != (SSize_t)dims[level])
    croak("Non-rectangular at level %d", level);

  for (SSize_t i=0;i<len;i++) {
    SV **elem = av_fetch(av, i, 0);
    if (!elem) croak("Undef at level %d index %ld", level, (long)i);
    if (level == ndims-1) {
      out[(*pos)++] = (float)SvNV(*elem);
    } else {
      flatten_rec(*elem, level+1, ndims, dims, out, pos);
    }
  }
}

/* Reconstruye 1D -> AV */
static AV* build_perl_array_1d(const float *data, int64_t D0) {
  AV *a0 = newAV();
  for (int64_t i=0;i<D0;i++) av_push(a0, newSVnv((NV)data[i]));
  return a0;
}

/* Reconstruye 2D -> AV[ D0 ][ D1 ] */
static AV* build_perl_array_2d(const float *data, int64_t D0, int64_t D1) {
  AV *a0 = newAV();
  size_t idx = 0;
  for (int64_t i=0;i<D0;i++) {
    AV *row = newAV();
    for (int64_t j=0;j<D1;j++) av_push(row, newSVnv((NV)data[idx++]));
    av_push(a0, newRV_noinc((SV*)row));
  }
  return a0;
}

/* Reconstruye 4D NHWC -> AV[ N ][ H ][ W ][ C ] */
static AV* build_perl_array_4d_nhwc(const float *data, int64_t N,int64_t H,int64_t W,int64_t C) {
  AV *aN = newAV();
  size_t idx = 0;
  for (int64_t n=0;n<N;n++) {
    AV *aH = newAV();
    for (int64_t h=0; h<H; h++) {
      AV *aW = newAV();
      for (int64_t w=0; w<W; w++) {
        AV *aC = newAV();
        for (int64_t c=0; c<C; c++) {
          av_push(aC, newSVnv((NV)data[idx++]));
        }
        av_push(aW, newRV_noinc((SV*)aC));
      }
      av_push(aH, newRV_noinc((SV*)aW));
    }
    av_push(aN, newRV_noinc((SV*)aH));
  }
  return aN;
}

/* Helpers básicos ya usados en tu código */
static size_t mt_count_elems(const MT_Tensor *t) {
  if (!t || t->ndims <= 0) return 0;
  size_t tot = 1;
  for (int i=0;i<t->ndims;i++) {
    if (t->dims[i] <= 0) return 0;
    tot *= (size_t)t->dims[i];
  }
  return tot;
}

static size_t _product_of_shape(AV *shape_av) {
  size_t total = 1;
  SSize_t nd = av_len(shape_av) + 1;
  for (SSize_t i=0; i<nd; ++i) {
    SV **svp = av_fetch(shape_av, i, 0);
    if (!svp) croak("shape: index missing");
    SSize_t dim = SvIV(*svp);
    if (dim <= 0) croak("invalid dim at %ld", (long)i);
    total *= (size_t)dim;
  }
  return total;
}

/* helper shape */
static int mt_same_shape(const MT_Tensor* A, const MT_Tensor* B) {
  if (!A || !B) return 0;
  if (A->ndims != B->ndims) return 0;
  for (int i=0; i<A->ndims; ++i) {
    if (A->dims[i] != B->dims[i]) return 0;
  }
  return 1;
}


static MF_UNUSED int mt_shapes_equal(const MT_Tensor *a, const MT_Tensor *b) {
  if (!a || !b || a->ndims != b->ndims) return 0;
  for (int i=0;i<a->ndims;i++) if (a->dims[i] != b->dims[i]) return 0;
  return 1;
}

/* ===== conv2d / maxpool2d ===== */

/* ---- PROTOTIPOS: versiones *_ex con padding (por ahora: VALID) ---- */


static float*
conv2d_cpu_forward_ex(const float* input, int N,int H,int W,int C,
                      const float* kernel,int KH,int KW,int Cin,int Cout,
                      const float* bias,
                      int strideH,int strideW,
                      int padTop,int padLeft,int padBottom,int padRight,
                      int act_type, float act_param,
                      int* outN,int* outH,int* outW,int* outC);


/* CPU fallback simple: NHWC x [KH,KW,Cin,Cout], VALID, strideH/strideW */
static MF_UNUSED float*
conv2d_cpu_forward(const float* input, int N,int H,int W,int C,
                   const float* kernel,int KH,int KW,int Cin,int Cout,
                   const float* bias,
                   int strideH,int strideW,
                   int* outN,int* outH,int* outW,int* outC)
{
  return conv2d_cpu_forward_ex(input,N,H,W,C,
                               kernel,KH,KW,Cin,Cout,
                               bias,
                               strideH,strideW,
                               0,0,0,0,               /* VALID */
                               ACT_NONE, 0.0f,       /* sin activación */
                               outN,outH,outW,outC);
}

/* Forward declaration para que el XSUB pueda llamar esta función */
/* CPU forward con padding SAME/EXP/VALID + Activación general (act_type/act_param).
   input: NHWC, kernel: [KH,KW,Cin,Cout]
   padding: (-1,-1,-1,-1) => SAME; [>=0,...] => explícito; [0,0,0,0] => VALID
*/
static float*
conv2d_cpu_forward_ex(const float* input, int N,int H,int W,int C,
                      const float* kernel,int KH,int KW,int Cin,int Cout,
                      const float* bias,
                      int strideH,int strideW,
                      int padTop,int padLeft,int padBottom,int padRight,
                      int act_type, float act_param,             /* <-- antes use_relu */
                      int* outN,int* outH,int* outW,int* outC)
{
  if (N != 1) return NULL;
  if (Cin != C) return NULL;

  const int reqSAME   = (padTop==-1 && padLeft==-1 && padBottom==-1 && padRight==-1);
  const int hasExpPad = (!reqSAME) && (padTop>0 || padLeft>0 || padBottom>0 || padRight>0);

  int OH=0, OW=0;
  if (reqSAME) {
    OH = (H + strideH - 1) / strideH;
    OW = (W + strideW - 1) / strideW;
  } else if (hasExpPad) {
    OH = (H - KH + padTop + padBottom) / strideH + 1;
    OW = (W - KW + padLeft + padRight) / strideW + 1;
  } else {
    OH = (H - KH) / strideH + 1;
    OW = (W - KW) / strideW + 1;
  }
  if (OH <= 0 || OW <= 0) return NULL;

  int pT = 0, pL = 0, pB = 0, pR = 0;
  (void)pB; (void)pR;   /* solo pT/pL definen la ventana; la salida fija el resto */
  if (reqSAME) {
    int padAlongH = ((OH - 1)*strideH + KH - H);
    int padAlongW = ((OW - 1)*strideW + KW - W);
    if (padAlongH < 0) padAlongH = 0;
    if (padAlongW < 0) padAlongW = 0;
    pT = padAlongH / 2; pB = padAlongH - pT;
    pL = padAlongW / 2; pR = padAlongW - pL;
  } else if (hasExpPad) {
    pT = padTop; pL = padLeft; pB = padBottom; pR = padRight;
  }

  size_t outCount = (size_t)OH * (size_t)OW * (size_t)Cout;
  float *out = (float*)calloc(outCount, sizeof(float));
  if (!out) return NULL;

  for (int oh=0; oh<OH; ++oh) {
    const int in_y0 = oh*strideH - pT;
    for (int ow=0; ow<OW; ++ow) {
      const int in_x0 = ow*strideW - pL;
      for (int oc=0; oc<Cout; ++oc) {
        double acc = bias ? (double)bias[oc] : 0.0;

        for (int kh=0; kh<KH; ++kh) {
          const int ih = in_y0 + kh;
          for (int kw=0; kw<KW; ++kw) {
            const int iw = in_x0 + kw;
            if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue; /* zero-pad */
            const float* inPtr = &input[((size_t)ih*W + iw)*C];
            const float* kPtr  = &kernel[(((size_t)kh*KW + kw)*Cin)*(size_t)Cout + oc];
            for (int ic=0; ic<Cin; ++ic)
              acc += (double)inPtr[ic] * (double)kPtr[ic*(size_t)Cout];
          }
        }

        float v = (float)acc;
        v = _act_apply(v, act_type, act_param);          /* <-- aquí aplicamos activación */
        out[((size_t)oh*OW + ow)*(size_t)Cout + (size_t)oc] = v;
      }
    }
  }

  *outN = 1; *outH = OH; *outW = OW; *outC = Cout;
  return out;
}






/* ================= MaxPool 2D Backward ================= */
static MF_UNUSED float*
maxpool2d_cpu_backward(const float* dY, const float* X,
                       int H,int W,int C, int poolH,int poolW,int strideH,int strideW)
{
  const int OH = (H - poolH)/strideH + 1;
  const int OW = (W - poolW)/strideW + 1;
  if (OH<=0 || OW<=0) return NULL;

  const size_t nOut = (size_t)H*W*C;
  float* dX = (float*)calloc(nOut, sizeof(float));
  if (!dX) return NULL;

  for (int c=0;c<C;++c){
    for (int oy=0;oy<OH;++oy){
      int in_y0 = oy*strideH;
      for (int ox=0;ox<OW;++ox){
        int in_x0 = ox*strideW;
        // argmax en la ventana
        float maxv = -FLT_MAX;
        int mh=in_y0, mw=in_x0;
        for (int ky=0; ky<poolH; ++ky){
          int iy = in_y0+ky;
          for (int kx=0; kx<poolW; ++kx){
            int ix = in_x0+kx;
            float v = X[((size_t)iy*W + ix)*C + c];
            if (v > maxv) { maxv=v; mh=iy; mw=ix; }
          }
        }
        float g = dY[((size_t)oy*OW + ox)*C + c];
        dX[((size_t)mh*W + mw)*C + c] += g;
      }
    }
  }
  return dX;
}




/* ---------- Conv2D Transpose (deconvolución) CPU, NHWC, N=1. ----------
   input:  [1,H,W,Cout]   (C debe == Cout)
   kernel: [KH,KW,Cin,Cout]
   output: [1,OH,OW,Cin]
   padding (_ex):
     - SAME: padTop=padLeft=padBottom=padRight = -1  -> OH = H*strideH, OW = W*strideW
     - explícito: usa los cuatro pads dados
     - VALID: pads = 0
   bias:   NULL o float[Cin] (se suma a cada posición de cada canal de salida)
   activ:  act_type/act_param (RELU/LEAKY/SIGMOID/TANH/NONE)
*/
float* conv2d_transpose_cpu_forward_ex(
  const float* input, int N,int H,int W,int C,                 /* C == Cout */
  const float* kernel, int KH,int KW, int Cin,int Cout,        /* [KH,KW,Cin,Cout] */
  const float* bias,
  int strideH,int strideW,
  int padTop,int padLeft,int padBottom,int padRight,
  int act_type, float act_param,
  int* outN,int* outH,int* outW,int* outC)
{
  if (!input || !kernel || N != 1) return NULL;
  if (C != Cout) return NULL;
  if (H <= 0 || W <= 0 || C <= 0 || KH <= 0 || KW <= 0 ||
      Cin <= 0 || Cout <= 0 || strideH <= 0 || strideW <= 0) return NULL;

  const int reqSAME   = (padTop==-1 && padLeft==-1 && padBottom==-1 && padRight==-1);
  const int hasExpPad = (!reqSAME) && (padTop>0 || padLeft>0 || padBottom>0 || padRight>0);

  // Dimensiones de salida (sin output_padding)
  int OH=0, OW=0;
  if (reqSAME) {
    // Transposed SAME típico (TF): duplica por stride
    OH = H * strideH;
    OW = W * strideW;
    // SAME (regla TF, consistente con conv2d SAME y su dX): el recorte se reparte,
    // floor(pad/2) arriba/izquierda y el resto abajo/derecha. Decidido 2026-11-19.
    { int pH = (H - 1)*strideH + KH - OH; if (pH < 0) pH = 0;
      int pW = (W - 1)*strideW + KW - OW; if (pW < 0) pW = 0;
      padTop  = pH / 2;  padBottom = pH - padTop;
      padLeft = pW / 2;  padRight  = pW - padLeft; }
  } else {
    const int pH = hasExpPad ? (padTop + padBottom) : 0;
    const int pW = hasExpPad ? (padLeft + padRight) : 0;
    // Fórmula estándar: (H-1)*s - 2*pad + KH
    OH = (H - 1) * strideH - pH + KH;
    OW = (W - 1) * strideW - pW + KW;
  }

  if (OH <= 0 || OW <= 0) return NULL;

  const size_t outCount = (size_t)OH * (size_t)OW * (size_t)Cin;
  float* out = (float*)malloc(outCount * sizeof(float));
  if (!out) return NULL;

  // Inicializa salida con bias (si existe) o a cero
  if (bias) {
    for (int oh = 0; oh < OH; ++oh) {
      for (int ow = 0; ow < OW; ++ow) {
        for (int ic = 0; ic < Cin; ++ic) {
          out[((size_t)oh*OW + (size_t)ow)*(size_t)Cin + (size_t)ic] = bias[ic];
        }
      }
    }
  } else {
    memset(out, 0, outCount * sizeof(float));
  }

  // Scatter-add: por cada posición de entrada, “pinta” un parche KHxKW en la salida
  // salida idx: (oh = y*strideH + kh - padTop, ow = x*strideW + kw - padLeft)
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float* inPtr = &input[((size_t)y * (size_t)W + (size_t)x) * (size_t)C];
      for (int kh = 0; kh < KH; ++kh) {
        const int oh = y * strideH + kh - padTop;   // desplazamiento vertical
        if (oh < 0 || oh >= OH) continue;
        for (int kw = 0; kw < KW; ++kw) {
          const int ow = x * strideW + kw - padLeft; // desplazamiento horizontal
          if (ow < 0 || ow >= OW) continue;

          // kernel[ kh, kw, ic(out), c_in(input=Cout) ]
          const float* kBase = &kernel[ (((size_t)kh * (size_t)KW) + (size_t)kw)
                                        * (size_t)Cin * (size_t)Cout ];

          float* outPix = &out[ ((size_t)oh * (size_t)OW + (size_t)ow) * (size_t)Cin ];

          // Acumula sobre canales: ic (salida) x c_in (entrada)
          for (int ic = 0; ic < Cin; ++ic) {
            double acc = 0.0;
            const float* kRow = &kBase[(size_t)ic * (size_t)Cout];
            for (int c_in = 0; c_in < C; ++c_in) {
              acc += (double)inPtr[c_in] * (double)kRow[c_in];
            }
            outPix[ic] += (float)acc;
          }
        }
      }
    }
  }

  // Activación por elemento (si aplica)
  if (act_type != 0) {
    for (size_t i = 0; i < outCount; ++i) {
      out[i] = _act_apply(out[i], act_type, act_param);
    }
  }

  *outN = 1; *outH = OH; *outW = OW; *outC = Cin;
  return out;
}




/* Requiere en metal_impl.h:
     int elementwise_add_mps(void*, const float*,const float*, int,int,int,int, float**);
     int elementwise_sub_mps(void*, const float*,const float*, int,int,int,int, float**);
     int elementwise_mul_mps(void*, const float*,const float*, int,int,int,int, float**);
     int elementwise_div_mps(void*, const float*,const float*, int,int,int,int, float**);
     int elementwise_sqrt_mps(void*, const float*, int,int,int,int, float**);
*/

static MT_Tensor*
_mt_tensor_from_buf_like(const MT_Tensor *like, float *buf_owned)
{
    MT_Tensor *out = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!out) { free(buf_owned); croak("oom"); }
    MT_ASSIGN(out, like);
    out->data = buf_owned;
    out->owns_data = 1; /* owner del malloc del .mm */
    return out;
}

static void relu_cpu_backward(const float* X, const float* dY, float* dX, size_t n)
{
  for (size_t i=0; i<n; ++i) {
    float x = X[i];
    float gy = dY[i];
    dX[i] = (x > 0.f) ? gy : 0.f;
  }
}


/* Firma de los wrappers C en metal_impl.h */
typedef int (*eltwise_bin_fn)(
  void* ctx_ptr, const float* A, const float* B,
  int N,int H,int W,int C, float** out_data
);

typedef int (*eltwise_un_fn)(
  void* ctx_ptr, const float* X,
  int N,int H,int W,int C, float** out_data
);



/* debug */
static MF_UNUSED void _eltwise_dbg(const char *tag, size_t total, int use_gpu, const char *optag) {
#ifdef METAL_ML_DEBUG
    const char *dbg = getenv("AI_METAL_EW_DEBUG");
    if (!dbg || !*dbg) return;  /* <-- sin env, NO loguear */
    fprintf(stderr, "[ELTWISE] %s total=%zu op=%s -> %s\n",
            tag, (size_t)total, (optag ? optag : "?"), use_gpu ? "GPU" : "CPU");
#endif
}






/* === CPU helper used by both GPU wrapper and native XSUB === */
static MT_Tensor*
_instance_norm_forward_cpu_impl(MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, double eps, int use_affine)
{
    if (!X || X->ndims != 4) croak("instance_norm_native: expected NHWC rank-4");
    int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];

    const float *x = X->data;
    const size_t HW    = (size_t)H * (size_t)W;
    const size_t perN  = (size_t)H * (size_t)W * (size_t)C;
    const size_t total = (size_t)N * perN;

    /* Optional affine: acepta [C] o [1,1,1,C] */
    const float *g = NULL; const float *b = NULL;
    if (use_affine) {
      if (!G || !B) croak("instance_norm_native: gamma/beta required when use_affine=1");

      int g_ok = 0, b_ok = 0;
      if (G->ndims == 1 && G->dims[0] == C) g_ok = 1;
      else if (G->ndims == 4 && G->dims[0]==1 && G->dims[1]==1 && G->dims[2]==1 && G->dims[3]==C) g_ok = 1;

      if (B->ndims == 1 && B->dims[0] == C) b_ok = 1;
      else if (B->ndims == 4 && B->dims[0]==1 && B->dims[1]==1 && B->dims[2]==1 && B->dims[3]==C) b_ok = 1;

      if (!g_ok) croak("instance_norm_native: gamma must be [C] or [1,1,1,C]");
      if (!b_ok) croak("instance_norm_native: beta  must be [C] or [1,1,1,C]");

      g = G->data; b = B->data;
    }

    float  *out = (float*)malloc(total * sizeof(float));
    if (!out) croak("oom");

    double *mu = (double*)calloc((size_t)N * (size_t)C, sizeof(double));
    double *vr = (double*)calloc((size_t)N * (size_t)C, sizeof(double));
    if (!mu || !vr) { free(out); free(mu); free(vr); croak("oom"); }

    for (int n = 0; n < N; ++n) {
      const size_t base_n = (size_t)n * perN;
      for (int c = 0; c < C; ++c) {
        size_t idx = base_n + (size_t)c;
        double s = 0.0, s2 = 0.0;
        for (size_t k = 0; k < HW; ++k) {
          float v = x[idx];
          s  += (double)v;
          s2 += (double)v * (double)v;
          idx += (size_t)C;
        }
        const double m   = s  / (double)HW;
        double       var = s2 / (double)HW - m*m;
        if (var < 0.0) var = 0.0;
        mu[n*C + c] = m;
        vr[n*C + c] = var;
      }
    }

    for (int n = 0; n < N; ++n) {
      const size_t base_n = (size_t)n * perN;
      for (int c = 0; c < C; ++c) {
        const double m   = mu[n*C + c];
        const double ist = 1.0 / sqrt(vr[n*C + c] + (double)eps);
        const double gg  = use_affine ? (double)g[c] : 1.0;
        const double bb  = use_affine ? (double)b[c] : 0.0;

        size_t idx = base_n + (size_t)c;
        for (size_t k = 0; k < HW; ++k) {
          double y = ((double)x[idx] - m) * ist;
          y = y * gg + bb;
          out[idx] = (float)y;
          idx += (size_t)C;
        }
      }
    }

    free(mu); free(vr);

    MT_Tensor *Y = _mt_tensor_from_buf_like(X, out);
    return Y;
}



/* ---  Fin helpers --- */


/* ---  Tensores --- */


/* perfil, cachés y ajustes: declarados en mf_backend.h (vía metal_impl.h) */
