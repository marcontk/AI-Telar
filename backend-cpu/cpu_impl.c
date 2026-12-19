/* cpu_impl.c — backend de CPU de Telar (fase B; esqueleto B3, 2026-11-26).
 *
 * Implementa el contrato mf_backend.h en C sin dependencias. En este paso:
 *  - ciclo de vida del tensor, dispositivo "CPU" y contexto: reales;
 *  - sincronía: todo es síncrono (pending siempre NULL); el buffer del dispositivo es el del host (dev_buf == data);
 *  - perfil, cachés y ajustes: no hacen nada y devuelven el valor por omisión (no cambian resultados);
 *  - operaciones mt_*_buf: devuelven NULL (o 0) = "no aplica"; el llamador usa su respaldo.
 * Las operaciones se implementan en los pasos siguientes (B4 en adelante), en el orden que dé la suite.
 */
#define _POSIX_C_SOURCE 200809L   /* clock_gettime con -std=c11 */
#define _DARWIN_C_SOURCE          /* macOS: _SC_PHYS_PAGES no es POSIX */
#include "mf_backend.h"
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <math.h>

#define MF_UNUSED(x) (void)(x)

/* ---- Contadores de diagnóstico (mf_backend.h) ---- */
unsigned long g_mf_buf_promote = 0, g_mf_buf_make = 0, g_mf_buf_release = 0;   /* buffers "de dispositivo" (= host) */
unsigned long g_mf_n_commit = 0, g_mf_n_wait = 0, g_mf_n_batch_ops = 0;        /* sin envíos ni esperas: 0 */
double        g_mf_wait_ms = 0.0;

/* ---- Contexto ---- */
typedef struct { int device_id; } CPU_Context;

/* ---- Dispositivos, contexto e inicialización ---- */
static int g_cpu_devices_tag;                       /* mf_devices_get devuelve un puntero opaco no nulo */

int   mf_backend_available(void) { return 1; }
void *mf_devices_get(void) { return &g_cpu_devices_tag; }
void  mf_devices_release(void *devices) { MF_UNUSED(devices); }
int   get_device_count_impl(void *devices) { return devices ? 1 : 0; }

const char *get_device_name_impl(void *devices, int index)
{
    if (!devices || index != 0) return NULL;
    const char *n = "CPU";
    char *s = (char*)malloc(strlen(n) + 1);
    if (s) strcpy(s, n);
    return s;
}
void free_device_name_impl(const char *name) { free((void*)name); }

uint64_t get_device_memory_impl(void *devices, int index)
{
    if (!devices || index != 0) return 0;
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    return (pages > 0 && psz > 0) ? (uint64_t)pages * (uint64_t)psz : 0;
}
int get_device_is_discrete_impl(void *devices, int index)        { MF_UNUSED(devices); MF_UNUSED(index); return 0; }
int get_device_is_headless_impl(void *devices, int index)        { MF_UNUSED(devices); MF_UNUSED(index); return 1; }
int get_device_has_unified_memory_impl(void *devices, int index) { MF_UNUSED(devices); MF_UNUSED(index); return 1; }

void *mf_context_create(int device_id)
{
    if (device_id != 0) return NULL;
    CPU_Context *c = (CPU_Context*)calloc(1, sizeof(CPU_Context));
    if (c) c->device_id = device_id;
    return c;
}
void mf_context_destroy(void *context_ptr) { free(context_ptr); }
int  mf_backend_init(void) { return 1; }
void mf_backend_finalize(void) { }
unsigned long long mf_device_allocated_bytes(void *ctx_ptr) { MF_UNUSED(ctx_ptr); return 0; }

/* ---- Ciclo de vida del tensor ----
 * La "memoria del dispositivo" de la CPU es la del host, como en Metal con memoria unificada (Apple Silicon):
 *  - promote: el tensor pasa a MT_STORAGE_DEVICE y dev_buf == data (el buffer es del dispositivo);
 *  - mt_make_gpu_buffer_from_host: devuelve el mismo puntero del host (sin copiar);
 *  - una vista comparte data y dev_buf; release_gpu libera el buffer solo si es DEVICE (dev_buf == data).
 * Así has_device_buffer, to_device y el almacenamiento DEVICE se comportan igual que en Metal. */
static size_t cpu_numel(const MT_Tensor *t)
{
    size_t n = 1;
    for (int i = 0; i < t->ndims; ++i) n *= (size_t)(t->dims[i] > 0 ? t->dims[i] : 1);
    return n;
}

void mt_tensor_release_gpu(MT_Tensor *t)
{
    if (!t || !t->dev_buf) return;
    if (t->storage == MT_STORAGE_DEVICE && t->dev_buf == (void*)t->data) { free(t->data); t->data = NULL; }
    t->dev_buf = NULL;
    g_mf_buf_release++;
}

int mt_tensor_promote_device(MT_Tensor *t)
{
    if (!t || t->storage != MT_STORAGE_HOST || t->dev_buf) return 0;
    const size_t bytes = cpu_numel(t) * sizeof(float);
    if (!t->data) { t->data = (float*)calloc(1, bytes ? bytes : 4); if (!t->data) return 0; }
    t->dev_buf   = t->data;
    t->storage   = MT_STORAGE_DEVICE;
    t->owns_data = 0;
    t->nbytes    = bytes;
    g_mf_buf_promote++;
    return 1;
}

void mt_tensor_sync_host(MT_Tensor *t) { if (t) t->pending = NULL; }       /* todo es síncrono */
MT_Tensor *mt_tensor_in(MT_Tensor *t) { mt_tensor_sync_host(t); return t; }

MT_Tensor *mt_tensor_view_shape(MT_Tensor *A, int nd, const int64_t *dims)
{
    if (!A || nd < 1 || nd > 8) return NULL;
    size_t na = 1, nb = 1;
    for (int i = 0; i < A->ndims; ++i) na *= (size_t)A->dims[i];
    for (int i = 0; i < nd; ++i)       nb *= (size_t)dims[i];
    if (na != nb) return NULL;
    MT_Tensor *V = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!V) return NULL;
    V->ctx       = A->ctx;
    V->ndims     = nd;
    for (int i = 0; i < nd; ++i) V->dims[i] = dims[i];
    V->nbytes    = A->nbytes;
    V->data      = A->data;
    V->dev_buf   = A->dev_buf;                 /* prestado: mt_tensor_free no lo libera en una VIEW */
    V->owns_data = 0;
    V->owner     = A;
    V->storage   = MT_STORAGE_VIEW;
    V->pending   = NULL;
    return V;
}

void *mt_make_gpu_buffer_from_host(void *ctx_ptr, const void *host_buf, size_t nbytes)
{
    MF_UNUSED(ctx_ptr); MF_UNUSED(nbytes);
    if (!host_buf) return NULL;
    g_mf_buf_make++;
    return (void*)host_buf;                    /* el buffer del dispositivo es el del host */
}

void mt_tensor_free(void *ctx_ptr, MT_Tensor *t)
{
    MF_UNUSED(ctx_ptr);
    if (!t) return;
    if (t->storage != MT_STORAGE_VIEW) {
        mt_tensor_release_gpu(t);                                    /* DEVICE: libera el buffer (== data) */
        if (t->storage == MT_STORAGE_HOST && t->data) free(t->data);  /* HOST: data es suyo */
    }
    t->data = NULL;
    free(t);
}

/* ---- Ayudas para las operaciones ---- */
/* Tensor de salida en la "memoria del dispositivo" (DEVICE, dev_buf == data), con ceros. */
static MT_Tensor *cpu_new_tensor(void *ctx, int nd, const int64_t *dims)
{
    if (nd < 1 || nd > 8) return NULL;
    MT_Tensor *T = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!T) return NULL;
    T->ctx = ctx; T->ndims = nd;
    for (int i = 0; i < nd; ++i) T->dims[i] = dims[i];
    const size_t bytes = cpu_numel(T) * sizeof(float);
    T->data = (float*)calloc(1, bytes ? bytes : 4);
    if (!T->data) { free(T); return NULL; }
    T->dev_buf = T->data; T->storage = MT_STORAGE_DEVICE; T->nbytes = bytes;
    return T;
}

/* Activaciones fusionadas: mismos códigos que metal_act.h (0 ninguna, 1 relu, 2 leaky, 3 sigmoid, 4 tanh). */
static inline float cpu_act(float v, int act, float a)
{
    switch (act) {
        case 1: return v > 0.0f ? v : 0.0f;
        case 2: return v > 0.0f ? v : a * v;
        case 3: return 1.0f / (1.0f + expf(-v));
        case 4: return tanhf(v);
        default: return v;
    }
}

/* ---- Ejecución: lotes, sincronía y diagnóstico ---- */
static int g_cpu_auto_sync = 0, g_cpu_debug = 0, g_cpu_mm_impl = 0, g_cpu_batch = 0;

void mf_flush_last_cb(void) { }
int  mf_get_auto_sync(void) { return g_cpu_auto_sync; }
void mf_set_auto_sync(int v) { g_cpu_auto_sync = v ? 1 : 0; }
int  mf_get_debug(void) { return g_cpu_debug; }
void mf_set_debug(int v) { g_cpu_debug = v ? 1 : 0; }
int  mf_matmul_impl(int v) { if (v >= 0 && v <= 2) g_cpu_mm_impl = v; return g_cpu_mm_impl; }
void mf_batch_set(int on, int max_ops, double wait_us) { MF_UNUSED(max_ops); MF_UNUSED(wait_us); g_cpu_batch = on ? 1 : 0; }
void mf_batch_flush_c(void) { }
void mt_queue_sync(void *ctx) { MF_UNUSED(ctx); }
int  mf_batch_get(void) { return g_cpu_batch; }

/* ---- Operaciones (esqueleto: NULL / 0 = no aplica; el llamador usa su respaldo) ---- */
#define NA_T  return NULL
#define NA_I  return 0

/* ---- Elemento a elemento (B4): mismos códigos que Metal ---- */

/* eltwise_binary: A y B del mismo tamaño (op 5: B es un vector [C], C = última dim de A). Salida con la forma de A.
 * 0 a+b, 1 a-b, 2 a*b, 3 a/b, 4 sqrt(a), 5 a+bias[c], 6 relu(a), 7 relu backward (b si a > 0). */
MT_Tensor *mt_eltwise_binary_buf(void *c, MT_Tensor *A, MT_Tensor *B, int op)
{
    if (!A || !B || !A->data || !B->data || op < 0 || op > 7 || A->ndims < 1 || A->ndims > 8) return NULL;
    const size_t nA = cpu_numel(A), nB = cpu_numel(B);
    const size_t C = (op == 5) ? (size_t)A->dims[A->ndims - 1] : 0;
    if (op == 5) { if (C == 0 || nB != C || nA % C) return NULL; }
    else if (nA != nB) return NULL;
    if (nA == 0) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, A->ndims, A->dims);
    if (!Y) return NULL;
    const float *a = A->data, *b = B->data; float *y = Y->data;
    switch (op) {
        case 0: for (size_t i = 0; i < nA; ++i) y[i] = a[i] + b[i]; break;
        case 1: for (size_t i = 0; i < nA; ++i) y[i] = a[i] - b[i]; break;
        case 2: for (size_t i = 0; i < nA; ++i) y[i] = a[i] * b[i]; break;
        case 3: for (size_t i = 0; i < nA; ++i) y[i] = a[i] / b[i]; break;
        case 4: for (size_t i = 0; i < nA; ++i) y[i] = sqrtf(a[i] > 0.0f ? a[i] : 0.0f); break;
        case 5: for (size_t i = 0; i < nA; ++i) y[i] = a[i] + b[i % C]; break;
        case 6: for (size_t i = 0; i < nA; ++i) y[i] = a[i] > 0.0f ? a[i] : 0.0f; break;
        default: for (size_t i = 0; i < nA; ++i) y[i] = a[i] > 0.0f ? b[i] : 0.0f; break;
    }
    return Y;
}

static inline float cpu_bin(float x, float z, int op)
{
    switch (op) {
        case 0: return x + z;
        case 1: return x - z;
        case 2: return x * z;
        case 3: return x / z;
        case 4: return powf(x, z);
        case 5: return x > z ? x : z;
        case 6: return x < z ? x : z;
        case 7: return x >  z ? 1.0f : 0.0f;
        case 8: return x <  z ? 1.0f : 0.0f;
        default: return x == z ? 1.0f : 0.0f;
    }
}

/* ew_bcast: broadcast estilo NumPy (alineado a la derecha), rango <= 8. Salida con la forma del broadcast.
 * 0 +, 1 -, 2 *, 3 /, 4 pow, 5 max, 6 min, 7 >, 8 <, 9 ==. */
MT_Tensor *mt_ew_bcast_buf(void *c, MT_Tensor *A, MT_Tensor *B, int op)
{
    if (!A || !B || !A->data || !B->data || op < 0 || op > 9) return NULL;
    if (A->ndims < 1 || B->ndims < 1 || A->ndims > 8 || B->ndims > 8) return NULL;
    const int nd = A->ndims > B->ndims ? A->ndims : B->ndims;
    int64_t od[8]; size_t sa[8], sb[8];
    for (int k = 0; k < nd; ++k) {
        const int ia = k - (nd - A->ndims), ib = k - (nd - B->ndims);
        const int64_t da = ia >= 0 ? A->dims[ia] : 1, db = ib >= 0 ? B->dims[ib] : 1;
        if (da != db && da != 1 && db != 1) return NULL;
        od[k] = da > db ? da : db;
    }
    /* pasos (en elementos) de A y B por eje de la salida; 0 en los ejes que se repiten */
    size_t ta = 1, tb = 1;
    for (int k = nd - 1; k >= 0; --k) {
        const int ia = k - (nd - A->ndims), ib = k - (nd - B->ndims);
        const int64_t da = ia >= 0 ? A->dims[ia] : 1, db = ib >= 0 ? B->dims[ib] : 1;
        sa[k] = (da == 1) ? 0 : ta; ta *= (size_t)da;
        sb[k] = (db == 1) ? 0 : tb; tb *= (size_t)db;
    }
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, nd, od);
    if (!Y) return NULL;
    const size_t nY = cpu_numel(Y);
    if (nY == 0) { mt_tensor_free(NULL, Y); return NULL; }
    const float *a = A->data, *b = B->data; float *y = Y->data;
    if (ta == nY && tb == nY) { for (size_t i = 0; i < nY; ++i) y[i] = cpu_bin(a[i], b[i], op); return Y; }
    if (ta == nY && tb == 1)  { const float z = b[0]; for (size_t i = 0; i < nY; ++i) y[i] = cpu_bin(a[i], z, op); return Y; }
    /* caso general: contador de índices por eje, con desplazamientos de A y B */
    int64_t idx[8] = {0}; size_t oa = 0, ob = 0;
    for (size_t i = 0; i < nY; ++i) {
        y[i] = cpu_bin(a[oa], b[ob], op);
        for (int k = nd - 1; k >= 0; --k) {
            if (++idx[k] < od[k]) { oa += sa[k]; ob += sb[k]; break; }
            oa -= sa[k] * (size_t)(od[k] - 1); ob -= sb[k] * (size_t)(od[k] - 1); idx[k] = 0;
        }
    }
    return Y;
}

/* ew_unary: cualquier forma. 0 exp, 1 log (x >= 1e-9), 2 -x, 3 |x|, 4 sigmoid, 5 tanh (x en ±20), 6 relu,
 * 7 sqrt (x >= 0), 8 rsqrt, 9 x², 10 signo, 11 leaky (alpha), 12 GELU (aprox. tanh), 13 1/x, 14 erf,
 * 15 sin, 16 cos. */
MT_Tensor *mt_ew_unary_buf(void *c, MT_Tensor *A, int op, float alpha)
{
    if (!A || !A->data || op < 0 || op > 14 || A->ndims < 1 || A->ndims > 8) return NULL;
    const size_t n = cpu_numel(A);
    if (n == 0) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, A->ndims, A->dims);
    if (!Y) return NULL;
    const float *a = A->data; float *y = Y->data;
    for (size_t i = 0; i < n; ++i) {
        const float x = a[i]; float v;
        switch (op) {
            case 0:  v = expf(x); break;
            case 1:  v = logf(x > 1e-9f ? x : 1e-9f); break;
            case 2:  v = -x; break;
            case 3:  v = fabsf(x); break;
            case 4:  v = 1.0f / (1.0f + expf(-x)); break;
            case 5:  v = tanhf(x < -20.0f ? -20.0f : x > 20.0f ? 20.0f : x); break;
            case 6:  v = x > 0.0f ? x : 0.0f; break;
            case 7:  v = sqrtf(x > 0.0f ? x : 0.0f); break;
            case 8:  v = 1.0f / sqrtf(x); break;
            case 9:  v = x * x; break;
            case 10: v = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); break;
            case 11: v = x > 0.0f ? x : alpha * x; break;
            case 12: { float u = 0.7978845608f * (x + 0.044715f * x * x * x);
                       u = u < -20.0f ? -20.0f : u > 20.0f ? 20.0f : u;
                       v = 0.5f * x * (1.0f + tanhf(u)); } break;
            case 14: v = erff(x); break;
            case 15: v = sinf(x); break;
            case 16: v = cosf(x); break;
            default: v = 1.0f / x; break;
        }
        y[i] = v;
    }
    return Y;
}
/* ---- Reducciones, forma e índices (B4) ---- */

/* Reducción sobre los ejes de axes_mask (bit k: eje k), rango <= 8. op: 0 sum, 1 mean, 2 max, 3 min.
 * keepdims = 1: los ejes reducidos quedan con tamaño 1; 0: se quitan (si no queda ninguno: [1]). */
MT_Tensor *mt_reduce_buf(void *c, MT_Tensor *A, unsigned axes_mask, int op, int keepdims)
{
    if (!A || !A->data || op < 0 || op > 3) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8 || (axes_mask >> nd) || !axes_mask) return NULL;
    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (!n) return NULL;
    int nk = 0, nr = 0; size_t kd[8], ks[8], rdm[8], rs[8], nout = 1, nred = 1;
    int64_t od[8]; int ond = 0;
    for (int k = 0; k < nd; ++k) {
        if (axes_mask & (1u << k)) { rdm[nr] = (size_t)A->dims[k]; rs[nr++] = st[k]; nred *= (size_t)A->dims[k]; if (keepdims) od[ond++] = 1; }
        else                       { kd[nk] = (size_t)A->dims[k]; ks[nk++] = st[k]; nout *= (size_t)A->dims[k]; od[ond++] = A->dims[k]; }
    }
    if (ond == 0) { od[0] = 1; ond = 1; }
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, ond, od);
    if (!Y) return NULL;
    const float *a = A->data;
    for (size_t o = 0; o < nout; ++o) {
        size_t base = 0, r = o;
        for (int k = nk - 1; k >= 0; --k) { base += (r % kd[k]) * ks[k]; r /= kd[k]; }
        double acc = op == 2 ? -INFINITY : op == 3 ? INFINITY : 0.0;
        size_t idx[8] = {0}, off = base;                 /* contador sobre los ejes reducidos */
        for (size_t j = 0; j < nred; ++j) {
            const float v = a[off];
            if (op == 2) { if (v > acc) acc = v; } else if (op == 3) { if (v < acc) acc = v; } else acc += v;
            for (int k = nr - 1; k >= 0; --k) {
                if (++idx[k] < rdm[k]) { off += rs[k]; break; }
                off -= rs[k] * (rdm[k] - 1); idx[k] = 0;
            }
        }
        Y->data[o] = (float)(op == 1 ? acc / (double)nred : acc);
    }
    return Y;
}
/* permute de ejes, rango <= 8: Y.shape[k] = A.shape[perm[k]]. */
MT_Tensor *mt_permute_buf(void *c, MT_Tensor *A, const int *perm)
{
    if (!A || !A->data || !perm) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8) return NULL;
    { int seen = 0; for (int k = 0; k < nd; ++k) { if (perm[k] < 0 || perm[k] >= nd || (seen & (1 << perm[k]))) return NULL; seen |= 1 << perm[k]; } }
    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (!n) return NULL;
    int64_t od[8]; size_t is[8];
    for (int k = 0; k < nd; ++k) { od[k] = A->dims[perm[k]]; is[k] = st[perm[k]]; }
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, nd, od);
    if (!Y) return NULL;
    size_t idx[8] = {0}, off = 0;                        /* contador sobre la salida; off: índice en A */
    for (size_t i = 0; i < n; ++i) {
        Y->data[i] = A->data[off];
        for (int k = nd - 1; k >= 0; --k) {
            if (++idx[k] < (size_t)od[k]) { off += is[k]; break; }
            off -= is[k] * (size_t)(od[k] - 1); idx[k] = 0;
        }
    }
    return Y;
}
/* upsample2x (B4): vecino más cercano x2 en H y W, NHWC. backward: [N,2H,2W,C] -> [N,H,W,C] sumando cada bloque 2x2. */
MT_Tensor *mt_upsample2x_buf(void *c, MT_Tensor *A, int backward)
{
    if (!A || !A->data || A->ndims != 4) return NULL;
    const int64_t N = A->dims[0], H = A->dims[1], W = A->dims[2], C = A->dims[3];
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    if (backward && ((H & 1) || (W & 1))) return NULL;
    const int64_t OH = backward ? H / 2 : H * 2, OW = backward ? W / 2 : W * 2;
    const int64_t od[4] = { N, OH, OW, C };
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, 4, od);
    if (!Y) return NULL;
    const float *x = A->data; float *y = Y->data;
    for (int64_t n = 0; n < N; ++n)
    for (int64_t oy = 0; oy < OH; ++oy)
    for (int64_t ox = 0; ox < OW; ++ox) {
        float *yp = y + ((n * OH + oy) * OW + ox) * C;
        if (!backward) {
            memcpy(yp, x + ((n * H + oy / 2) * W + ox / 2) * C, (size_t)C * sizeof(float));
        } else {
            const float *p0 = x + ((n * H + 2 * oy) * W + 2 * ox) * C, *p1 = p0 + W * C;
            for (int64_t k = 0; k < C; ++k) yp[k] = p0[k] + p0[C + k] + p1[k] + p1[C + k];
        }
    }
    return Y;
}
/* pad_crop2d (2026-12-07): X [N,H,W,C] -> Y [N,OH,OW,C], Y[n,oy,ox,c] = X[n, oy+top, ox+left, c] y 0 fuera de X.
 * top/left < 0 rellenan con ceros (ZeroPadding2D), > 0 recortan (Cropping2D). El adjunto (backward) es la misma
 * operación con (-top, -left) y el tamaño de X. */
MT_Tensor *mt_pad_crop2d_buf(void *c, MT_Tensor *X, int top, int left, int OH, int OW)
{
    if (!X || !X->data || X->ndims != 4 || OH < 1 || OW < 1) return NULL;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3];
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    const int64_t od[4] = { N, OH, OW, C };
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, 4, od);          /* en ceros */
    if (!Y) return NULL;
    for (int64_t n = 0; n < N; ++n)
    for (int64_t oy = 0; oy < OH; ++oy) {
        const int64_t iy = oy + top;
        if (iy < 0 || iy >= H) continue;
        for (int64_t ox = 0; ox < OW; ++ox) {
            const int64_t ix = ox + left;
            if (ix < 0 || ix >= W) continue;
            memcpy(Y->data + ((n * OH + oy) * OW + ox) * C, X->data + ((n * H + iy) * W + ix) * C, (size_t)C * sizeof(float));
        }
    }
    return Y;
}
/* ---- Operaciones por canal (B4): el canal es la última dimensión (NHWC) ---- */

/* concat_ch: A [N,H,W,CA] y B [N,H,W,CB] -> [N,H,W,CA+CB]. */
MT_Tensor *mt_concat_ch_buf(void *c, MT_Tensor *A, MT_Tensor *B)
{
    if (!A || !B || !A->data || !B->data || A->ndims != 4 || B->ndims != 4) return NULL;
    for (int k = 0; k < 3; ++k) if (A->dims[k] != B->dims[k]) return NULL;
    const size_t CA = (size_t)A->dims[3], CB = (size_t)B->dims[3], P = (size_t)(A->dims[0] * A->dims[1] * A->dims[2]);
    if (!P || !CA || !CB) return NULL;
    const int64_t od[4] = { A->dims[0], A->dims[1], A->dims[2], (int64_t)(CA + CB) };
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, 4, od);
    if (!Y) return NULL;
    for (size_t p = 0; p < P; ++p) {
        memcpy(Y->data + p * (CA + CB),      A->data + p * CA, CA * sizeof(float));
        memcpy(Y->data + p * (CA + CB) + CA, B->data + p * CB, CB * sizeof(float));
    }
    return Y;
}

/* Suma por canal sobre todas las filas: X [..., C] -> [C] (acumulada en double). */
static MT_Tensor *cpu_sum_ch(void *ctx, MT_Tensor *X)
{
    if (!X || !X->data || X->ndims < 1) return NULL;
    const size_t n = cpu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C) return NULL;
    double *acc = (double*)calloc(C, sizeof(double));
    if (!acc) return NULL;
    for (size_t i = 0; i < n; ++i) acc[i % C] += X->data[i];
    const int64_t od = (int64_t)C;
    MT_Tensor *Y = cpu_new_tensor(ctx ? ctx : X->ctx, 1, &od);
    if (Y) for (size_t k = 0; k < C; ++k) Y->data[k] = (float)acc[k];
    free(acc);
    return Y;
}
/* reduce_ch: suma por canal -> [C]. */
MT_Tensor *mt_reduce_ch_buf(void *c, MT_Tensor *X) { return cpu_sum_ch(c, X); }
/* slice_ch: canales [c0, c0+Cs) de la última dimensión. */
MT_Tensor *mt_slice_ch_buf(void *c, MT_Tensor *X, int c0, int Cs)
{
    if (!X || !X->data || X->ndims < 1 || c0 < 0 || Cs <= 0) return NULL;
    const size_t C = (size_t)X->dims[X->ndims - 1];
    if ((size_t)(c0 + Cs) > C) return NULL;
    const size_t R = cpu_numel(X) / C;
    if (!R) return NULL;
    int64_t od[8];
    for (int k = 0; k < X->ndims; ++k) od[k] = X->dims[k];
    od[X->ndims - 1] = Cs;
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, X->ndims, od);
    if (!Y) return NULL;
    for (size_t r = 0; r < R; ++r) memcpy(Y->data + r * Cs, X->data + r * C + c0, (size_t)Cs * sizeof(float));
    return Y;
}
/* chsum: suma por canal -> [C] (en Metal, con la reducción de BatchNorm). */
MT_Tensor *mt_chsum_buf(void *c, MT_Tensor *X) { return cpu_sum_ch(c, X); }
/* affine_ch: y = x·s[c] + b[c], con s y b de C elementos. */
MT_Tensor *mt_affine_ch_buf(void *c, MT_Tensor *X, MT_Tensor *S, MT_Tensor *Bv)
{
    if (!X || !S || !Bv || !X->data || !S->data || !Bv->data || X->ndims < 1) return NULL;
    const size_t C = (size_t)X->dims[X->ndims - 1], n = cpu_numel(X);
    if (!C || !n || cpu_numel(S) != C || cpu_numel(Bv) != C) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, X->ndims, X->dims);
    if (!Y) return NULL;
    const float *x = X->data, *sc = S->data, *b = Bv->data; float *y = Y->data;
    for (size_t i = 0; i < n; ++i) { const size_t k = i % C; y[i] = x[i] * sc[k] + b[k]; }
    return Y;
}
/* Dropout invertido: y = x·keep/(1-p), keep = [u(i, seed) >= p], u del hash PCG en 32 bits sin signo: el mismo que
 * Metal y que AI::Telar::Backward::dropout_keep, así que la máscara es idéntica en los tres. El backward aplica la
 * misma operación a dY con la misma semilla. */
static inline uint32_t cpu_pcg(uint32_t v)
{
    const uint32_t st = v * 747796405u + 2891336453u;
    const uint32_t w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}
MT_Tensor *mt_dropout_buf(void *c, MT_Tensor *X, float p, uint32_t seed)
{
    if (!X || !X->data || X->ndims < 1 || !(p >= 0.0f && p < 1.0f)) return NULL;
    const size_t n = cpu_numel(X);
    if (!n || n > 0xFFFFFFFFu) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, X->ndims, X->dims);
    if (!Y) return NULL;
    const float scale = 1.0f / (1.0f - p);
    const uint32_t hs = cpu_pcg(seed);
    for (size_t i = 0; i < n; ++i) {
        const float u = (float)(cpu_pcg((uint32_t)i ^ hs) >> 8) * (1.0f / 16777216.0f);
        Y->data[i] = (u >= p) ? X->data[i] * scale : 0.0f;
    }
    return Y;
}

/* matmul por lotes (B4). A [..., M, K] (ta: [..., K, M]), B [..., K, N] (tb: [..., N, K]). El lote de B es igual al
 * de A, o B no tiene lote (rango 2) y se comparte. A sin lote contra B con lote: no aplica (NULL), como en Metal.
 * Salida [lote de A..., M, N]. Orden de los bucles según tb, para leer B de forma contigua. */
MT_Tensor *mt_bmm_buf(void *c, MT_Tensor *A, MT_Tensor *B, int ta, int tb)
{
    if (!A || !B || !A->data || !B->data || A->ndims < 2 || B->ndims < 2 || A->ndims > 8 || B->ndims > 8) return NULL;
    const int na = A->ndims, nb = B->ndims;
    const int64_t ar = A->dims[na - 2], ac = A->dims[na - 1], br = B->dims[nb - 2], bc = B->dims[nb - 1];
    const int64_t M = ta ? ac : ar, K = ta ? ar : ac, K2 = tb ? bc : br, N = tb ? br : bc;
    if (K != K2 || M <= 0 || N <= 0 || K <= 0) return NULL;
    const int bshared = (nb == 2);
    if (!bshared) {
        if (na != nb) return NULL;
        for (int i = 0; i < na - 2; ++i) if (A->dims[i] != B->dims[i]) return NULL;
    }
    int64_t batch = 1;
    for (int i = 0; i < na - 2; ++i) batch *= A->dims[i];
    int64_t od[8];
    for (int i = 0; i < na - 2; ++i) od[i] = A->dims[i];
    od[na - 2] = M; od[na - 1] = N;
    MT_Tensor *Y = cpu_new_tensor(c ? c : A->ctx, na, od);
    if (!Y) return NULL;
    for (int64_t g = 0; g < batch; ++g) {
        const float *a = A->data + (size_t)g * ar * ac;
        const float *b = B->data + (bshared ? 0 : (size_t)g * br * bc);
        float *y = Y->data + (size_t)g * M * N;
        if (!tb) {                                   /* y[i,:] += A(i,k)·B[k,:]  (fila k de B contigua) */
            for (int64_t i = 0; i < M; ++i) {
                float *yr = y + (size_t)i * N;
                for (int64_t k = 0; k < K; ++k) {
                    const float av = ta ? a[(size_t)k * ac + i] : a[(size_t)i * ac + k];
                    const float *brow = b + (size_t)k * bc;
                    for (int64_t j = 0; j < N; ++j) yr[j] += av * brow[j];
                }
            }
        } else {                                     /* y[i,j] = Σ_k A(i,k)·B[j,k]  (fila j de B contigua) */
            for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j) {
                const float *brow = b + (size_t)j * bc;
                float acc = 0.0f;
                if (!ta) { const float *arow = a + (size_t)i * ac; for (int64_t k = 0; k < K; ++k) acc += arow[k] * brow[k]; }
                else     { for (int64_t k = 0; k < K; ++k) acc += a[(size_t)k * ac + i] * brow[k]; }
                y[(size_t)i * N + j] = acc;
            }
        }
    }
    return Y;
}
/* Embedding: T [V, D], idx (int32, n) -> Y [n, D] (los índices se validan en Perl). */
MT_Tensor *mt_gather_rows_buf(void *c, MT_Tensor *T, const int *idx, size_t n)
{
    if (!T || !T->data || !idx || !n || T->ndims != 2) return NULL;
    const size_t V = (size_t)T->dims[0], D = (size_t)T->dims[1];
    const int64_t od[2] = { (int64_t)n, (int64_t)D };
    MT_Tensor *Y = cpu_new_tensor(c ? c : T->ctx, 2, od);
    if (!Y) return NULL;
    for (size_t i = 0; i < n; ++i) {
        if (idx[i] < 0 || (size_t)idx[i] >= V) { mt_tensor_free(NULL, Y); return NULL; }
        memcpy(Y->data + i * D, T->data + (size_t)idx[i] * D, D * sizeof(float));
    }
    return Y;
}
/* Backward del embedding: G [n, D] y la estructura CSR (off [V+1], pos [n]) -> dT [V, D],
 * dT[v] = Σ_{j = off[v]}^{off[v+1]-1} G[pos[j]]. */
MT_Tensor *mt_scatter_rows_buf(void *c, MT_Tensor *G, const int *off, const int *pos, size_t V)
{
    if (!G || !G->data || !off || !pos || !V || G->ndims != 2) return NULL;
    const size_t n = (size_t)G->dims[0], D = (size_t)G->dims[1];
    if ((size_t)off[V] != n) return NULL;
    const int64_t od[2] = { (int64_t)V, (int64_t)D };
    MT_Tensor *Y = cpu_new_tensor(c ? c : G->ctx, 2, od);
    if (!Y) return NULL;
    for (size_t v = 0; v < V; ++v) {
        float *yr = Y->data + v * D;
        for (int j = off[v]; j < off[v + 1]; ++j) {
            if (pos[j] < 0 || (size_t)pos[j] >= n) { mt_tensor_free(NULL, Y); return NULL; }
            const float *gr = G->data + (size_t)pos[j] * D;
            for (size_t d = 0; d < D; ++d) yr[d] += gr[d];
        }
    }
    return Y;
}
/* LayerNorm sobre el último eje (varianza sesgada). X [..., D]; G, B [D] o ambos NULL. *M, *R = media y 1/std [filas]. */
int mt_layernorm_fwd_buf(void *c, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, MT_Tensor **Y, MT_Tensor **M, MT_Tensor **R)
{
    if (!X || !X->data || X->ndims < 1 || X->ndims > 8 || !Y || !M || !R) return 0;
    if ((G && !B) || (!G && B)) return 0;
    const size_t D = (size_t)X->dims[X->ndims - 1], n = cpu_numel(X);
    if (!D || !n) return 0;
    if (G && (!G->data || !B->data || G->ndims != 1 || (size_t)G->dims[0] != D || B->ndims != 1 || (size_t)B->dims[0] != D)) return 0;
    const int64_t rows = (int64_t)(n / D);
    void *ctx = c ? c : X->ctx;
    MT_Tensor *y = cpu_new_tensor(ctx, X->ndims, X->dims), *mu = cpu_new_tensor(ctx, 1, &rows), *rs = cpu_new_tensor(ctx, 1, &rows);
    if (!y || !mu || !rs) { mt_tensor_free(NULL, y); mt_tensor_free(NULL, mu); mt_tensor_free(NULL, rs); return 0; }
    for (int64_t r = 0; r < rows; ++r) {
        const float *xr = X->data + (size_t)r * D; float *yr = y->data + (size_t)r * D;
        double s = 0.0; for (size_t j = 0; j < D; ++j) s += xr[j];
        const double m = s / (double)D;
        double q = 0.0; for (size_t j = 0; j < D; ++j) { const double d = xr[j] - m; q += d * d; }
        const double ri = 1.0 / sqrt(q / (double)D + eps);
        for (size_t j = 0; j < D; ++j) { const float h = (float)((xr[j] - m) * ri); yr[j] = G ? h * G->data[j] + B->data[j] : h; }
        mu->data[r] = (float)m; rs->data[r] = (float)ri;
    }
    *Y = y; *M = mu; *R = rs;
    return 1;
}
/* dX de LayerNorm: dx = rstd·(ĝ - mean(ĝ) - x̂·mean(ĝ·x̂)), ĝ = g·gamma (G puede ser NULL). M, R del forward. */
MT_Tensor *mt_layernorm_bwd_buf(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *M, MT_Tensor *R)
{
    if (!X || !dY || !M || !R || !X->data || !dY->data || !M->data || !R->data || X->ndims < 1 || X->ndims > 8) return NULL;
    const size_t D = (size_t)X->dims[X->ndims - 1], n = cpu_numel(X);
    if (!D || n != cpu_numel(dY)) return NULL;
    const size_t rows = n / D;
    if (cpu_numel(M) != rows || cpu_numel(R) != rows) return NULL;
    if (G && (!G->data || cpu_numel(G) != D)) return NULL;
    MT_Tensor *DX = cpu_new_tensor(c ? c : X->ctx, X->ndims, X->dims);
    if (!DX) return NULL;
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = X->data + r * D, *gr = dY->data + r * D; float *dx = DX->data + r * D;
        const double m = M->data[r], ri = R->data[r];
        double a = 0.0, b = 0.0;
        for (size_t j = 0; j < D; ++j) { const double gh = G ? (double)gr[j] * G->data[j] : gr[j], h = (xr[j] - m) * ri; a += gh; b += gh * h; }
        const double ma = a / (double)D, mb = b / (double)D;
        for (size_t j = 0; j < D; ++j) {
            const double gh = G ? (double)gr[j] * G->data[j] : gr[j], h = (xr[j] - m) * ri;
            dx[j] = (float)(ri * (gh - ma - h * mb));
        }
    }
    return DX;
}

/* ---- LSTM / GRU fusionadas (2026-12-11): toda la recurrencia en una llamada ----
 * Xp [N,1,L,G·H] = x·W + b_x ya calculado (G = 4 LSTM, 3 GRU); U [H,G·H]; Bh [G·H] (solo GRU, reset_after).
 * cell 0 LSTM (compuertas i,f,g,o como Keras), 1 GRU (z,r,ĥ). reverse recorre t = L-1 .. 0.
 * Hs [N,1,L,H]: h de cada paso, en su t. Cache [N,1,L,(G+2)·H] por paso: activaciones de las compuertas (G·H),
 * el estado (LSTM: c_t; GRU: hr_ĥ = (h·U + b_h) del bloque ĥ) y h_prev (H), para el backward. */
static inline float rnn_sig(float v) { return 1.0f / (1.0f + expf(-v)); }
int mt_rnn_seq_fwd_buf(void *c, MT_Tensor *Xp, MT_Tensor *U, MT_Tensor *Bh, int cell, int reverse,
                       int N, int L, int H, MT_Tensor **Hs_out, MT_Tensor **Cache_out)
{
    if (!Xp || !U || !Xp->data || !U->data || !Hs_out || !Cache_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const int G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
    if (cpu_numel(Xp) != (size_t)N * L * GH || cpu_numel(U) != (size_t)H * GH) return 0;
    if (cell == 1 && (!Bh || !Bh->data || cpu_numel(Bh) != (size_t)GH)) return 0;
    void *ctx = c ? c : Xp->ctx;
    const int64_t dh[4] = { N, 1, L, H }, dc[4] = { N, 1, L, CW };
    MT_Tensor *Hs = cpu_new_tensor(ctx, 4, dh), *Ca = cpu_new_tensor(ctx, 4, dc);
    float *h = (float*)calloc((size_t)N * H, sizeof(float)), *st = (float*)calloc((size_t)N * H, sizeof(float)),
          *z = (float*)malloc((size_t)GH * sizeof(float));
    if (!Hs || !Ca || !h || !st || !z) { mt_tensor_free(NULL, Hs); mt_tensor_free(NULL, Ca); free(h); free(st); free(z); return 0; }
    const float *Uw = U->data;
    for (int k = 0; k < L; ++k) {
        const int t = reverse ? L - 1 - k : k;
        for (int n = 0; n < N; ++n) {
            float *hn = h + (size_t)n * H, *sn = st + (size_t)n * H;
            const float *xt = Xp->data + ((size_t)n * L + t) * GH;
            float *ca = Ca->data + ((size_t)n * L + t) * CW;
            for (int g = 0; g < GH; ++g) z[g] = cell == 1 ? Bh->data[g] : 0.0f;       /* z = h·U (+ b_h) */
            for (int j = 0; j < H; ++j) { const float hj = hn[j]; if (hj == 0.0f) continue;
                const float *ur = Uw + (size_t)j * GH; for (int g = 0; g < GH; ++g) z[g] += hj * ur[g]; }
            memcpy(ca + (G + 1) * H, hn, (size_t)H * sizeof(float));                  /* h_prev */
            for (int j = 0; j < H; ++j) {
                if (cell == 0) {
                    const float i = rnn_sig(xt[j] + z[j]), f = rnn_sig(xt[H + j] + z[H + j]),
                                g = tanhf(xt[2 * H + j] + z[2 * H + j]), o = rnn_sig(xt[3 * H + j] + z[3 * H + j]);
                    const float cn = f * sn[j] + i * g;
                    ca[j] = i; ca[H + j] = f; ca[2 * H + j] = g; ca[3 * H + j] = o; ca[4 * H + j] = cn;
                    sn[j] = cn; hn[j] = o * tanhf(cn);
                } else {
                    const float zg = rnn_sig(xt[j] + z[j]), r = rnn_sig(xt[H + j] + z[H + j]), hrh = z[2 * H + j];
                    const float hh = tanhf(xt[2 * H + j] + r * hrh);
                    ca[j] = zg; ca[H + j] = r; ca[2 * H + j] = hh; ca[3 * H + j] = hrh;
                    hn[j] = hh + zg * (hn[j] - hh);
                }
            }
            memcpy(Hs->data + ((size_t)n * L + t) * H, hn, (size_t)H * sizeof(float));
        }
    }
    free(h); free(st); free(z);
    *Hs_out = Hs; *Cache_out = Ca;
    return 1;
}
/* Retropropagación en el tiempo. dH: [N,1,L,H] (gradiente de cada h_t) o [N,H] (solo el último paso).
 * dXp [N,1,L,G·H]: gradiente de las preactivaciones del lado de x (también el de b_x y, por x·W, el de W y x).
 * dZh [N,1,L,G·H]: el del lado de h (GRU: el bloque ĥ va multiplicado por r); dU = Σ h_prevᵀ·dZh y db_h = Σ dZh
 * se calculan fuera, con h_prev del cache. */
int mt_rnn_seq_bwd_buf(void *c, MT_Tensor *dH, MT_Tensor *Ca, MT_Tensor *U, int cell, int reverse,
                       int N, int L, int H, MT_Tensor **dXp_out, MT_Tensor **dZh_out)
{
    if (!dH || !Ca || !U || !dH->data || !Ca->data || !U->data || !dXp_out || !dZh_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const int G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
    const size_t nd = cpu_numel(dH);
    const int seq = nd == (size_t)N * L * H;
    if ((!seq && nd != (size_t)N * H) || cpu_numel(Ca) != (size_t)N * L * CW || cpu_numel(U) != (size_t)H * GH) return 0;
    void *ctx = c ? c : Ca->ctx;
    const int64_t dd[4] = { N, 1, L, GH };
    MT_Tensor *dX = cpu_new_tensor(ctx, 4, dd), *dZ = cpu_new_tensor(ctx, 4, dd);
    float *dhn = (float*)calloc((size_t)N * H, sizeof(float)), *dcn = (float*)calloc((size_t)N * H, sizeof(float)),
          *dh = (float*)malloc((size_t)H * sizeof(float));
    if (!dX || !dZ || !dhn || !dcn || !dh) { mt_tensor_free(NULL, dX); mt_tensor_free(NULL, dZ); free(dhn); free(dcn); free(dh); return 0; }
    const float *Uw = U->data;
    for (int k = L - 1; k >= 0; --k) {
        const int t = reverse ? L - 1 - k : k;
        const int tp = reverse ? t + 1 : t - 1;                                    /* paso anterior (en el forward) */
        for (int n = 0; n < N; ++n) {
            float *dhx = dhn + (size_t)n * H, *dcx = dcn + (size_t)n * H;
            const float *ca = Ca->data + ((size_t)n * L + t) * CW;
            float *dx = dX->data + ((size_t)n * L + t) * GH, *dz = dZ->data + ((size_t)n * L + t) * GH;
            for (int j = 0; j < H; ++j) {
                float v = dhx[j];
                if (seq) v += dH->data[((size_t)n * L + t) * H + j];
                else if (k == L - 1) v += dH->data[(size_t)n * H + j];
                dh[j] = v;
            }
            for (int j = 0; j < H; ++j) {
                if (cell == 0) {
                    const float i = ca[j], f = ca[H + j], g = ca[2 * H + j], o = ca[3 * H + j], cn = ca[4 * H + j];
                    const float cp = (k > 0) ? Ca->data[((size_t)n * L + tp) * CW + 4 * H + j] : 0.0f;
                    const float th = tanhf(cn);
                    const float dc = dh[j] * o * (1.0f - th * th) + dcx[j];
                    dcx[j] = dc * f;
                    dx[j]         = dc * g * i * (1.0f - i);
                    dx[H + j]     = dc * cp * f * (1.0f - f);
                    dx[2 * H + j] = dc * i * (1.0f - g * g);
                    dx[3 * H + j] = dh[j] * th * o * (1.0f - o);
                    dz[j] = dx[j]; dz[H + j] = dx[H + j]; dz[2 * H + j] = dx[2 * H + j]; dz[3 * H + j] = dx[3 * H + j];
                } else {
                    const float zg = ca[j], r = ca[H + j], hh = ca[2 * H + j], hrh = ca[3 * H + j], hp = ca[4 * H + j];
                    const float daz = dh[j] * (hp - hh) * zg * (1.0f - zg);
                    const float dahh = dh[j] * (1.0f - zg) * (1.0f - hh * hh);
                    const float dar = dahh * hrh * r * (1.0f - r);
                    dx[j] = daz; dx[H + j] = dar; dx[2 * H + j] = dahh;
                    dz[j] = daz; dz[H + j] = dar; dz[2 * H + j] = dahh * r;
                }
            }
            for (int j = 0; j < H; ++j) {                                          /* dh_prev = dZh·Uᵀ (+ dh·z en GRU) */
                const float *ur = Uw + (size_t)j * GH; float s = 0.0f;
                for (int g = 0; g < GH; ++g) s += dz[g] * ur[g];
                dhx[j] = cell == 1 ? s + dh[j] * ca[j] : s;
            }
        }
    }
    free(dhn); free(dcn); free(dh);
    *dXp_out = dX; *dZh_out = dZ;
    return 1;
}
/* ---- Normalizaciones (B4) ---- */

/* Media e invstd de InstanceNorm por (n,c) sobre H·W (varianza sesgada, dos pasadas, en double). st[2*nc] = {mean, inv}. */
static void cpu_in_stats(const float *x, int64_t N, int64_t M, int64_t C, float eps, double *st)
{
    for (int64_t n = 0; n < N; ++n) for (int64_t c = 0; c < C; ++c) {
        const float *b = x + (size_t)n * M * C + c;
        double s = 0.0; for (int64_t k = 0; k < M; ++k) s += b[k * C];
        const double mean = s / (double)M;
        double v = 0.0; for (int64_t k = 0; k < M; ++k) { const double d = b[k * C] - mean; v += d * d; }
        st[2 * (n * C + c)]     = mean;
        st[2 * (n * C + c) + 1] = 1.0 / sqrt(v / (double)M + eps);
    }
}

/* InstanceNorm forward, NHWC: y = (x - mean)·invstd·gamma[c] + beta[c] (use_affine = 0: gamma = 1, beta = 0). */
MT_Tensor *mt_instance_norm_buf(void *c, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, int use_affine)
{
    if (!X || !X->data || X->ndims != 4) return NULL;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3], M = H * W;
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    if (use_affine && (!G || !B || !G->data || !B->data || cpu_numel(G) != (size_t)C || cpu_numel(B) != (size_t)C)) return NULL;
    double *st = (double*)malloc((size_t)(2 * N * C) * sizeof(double));
    if (!st) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, 4, X->dims);
    if (!Y) { free(st); return NULL; }
    cpu_in_stats(X->data, N, M, C, eps, st);
    const float *x = X->data; float *y = Y->data;
    for (int64_t n = 0; n < N; ++n) for (int64_t k = 0; k < M; ++k) for (int64_t ch = 0; ch < C; ++ch) {
        const size_t i = ((size_t)n * M + k) * C + ch, nc = (size_t)(n * C + ch);
        const float z = (float)((x[i] - st[2 * nc]) * st[2 * nc + 1]);
        y[i] = use_affine ? z * G->data[ch] + B->data[ch] : z;
    }
    free(st);
    return Y;
}
/* Normalización L2 por píxel sobre los canales: forward (G == NULL) y = v/r, r = sqrt(Σ_c v² + eps);
 * backward (G = dY): dv = (g - y·(y·g))/r. */
MT_Tensor *mt_l2norm_ch_buf(void *c, MT_Tensor *X, MT_Tensor *G, float eps)
{
    if (!X || !X->data || X->ndims < 1) return NULL;
    const size_t n = cpu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C) return NULL;
    if (G && (!G->data || cpu_numel(G) != n)) return NULL;
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, X->ndims, X->dims);
    if (!Y) return NULL;
    for (size_t o = 0; o < n; o += C) {
        const float *v = X->data + o; float *y = Y->data + o;
        double s = eps; for (size_t k = 0; k < C; ++k) s += (double)v[k] * v[k];
        const double ir = 1.0 / sqrt(s);
        if (!G) { for (size_t k = 0; k < C; ++k) y[k] = (float)(v[k] * ir); continue; }
        const float *g = G->data + o;
        double yg = 0.0; for (size_t k = 0; k < C; ++k) yg += v[k] * ir * g[k];
        for (size_t k = 0; k < C; ++k) y[k] = (float)((g[k] - v[k] * ir * yg) * ir);
    }
    return Y;
}
/* BatchNorm de entrenamiento por canal (último eje) sobre las R = numel/C filas, varianza sesgada.
 * *Y_out = (x - mean)·invstd·gamma + beta (ReLU opcional); *St_out [3C] = media, varianza, invstd. */
int mt_bn_fwd_buf(void *c, MT_Tensor *X, MT_Tensor *Gm, MT_Tensor *Bt, float eps, int relu, MT_Tensor **Y_out, MT_Tensor **St_out)
{
    if (!X || !Gm || !Bt || !X->data || !Gm->data || !Bt->data || X->ndims < 1 || !Y_out || !St_out) return 0;
    const size_t n = cpu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || cpu_numel(Gm) != C || cpu_numel(Bt) != C) return 0;
    const size_t R = n / C;
    void *ctx = c ? c : X->ctx;
    const int64_t sd = 3 * (int64_t)C;
    MT_Tensor *Y = cpu_new_tensor(ctx, X->ndims, X->dims), *St = cpu_new_tensor(ctx, 1, &sd);
    double *acc = (double*)calloc(2 * C, sizeof(double));
    if (!Y || !St || !acc) { mt_tensor_free(NULL, Y); mt_tensor_free(NULL, St); free(acc); return 0; }
    const float *x = X->data;
    for (size_t i = 0; i < n; ++i) acc[i % C] += x[i];
    for (size_t k = 0; k < C; ++k) acc[k] /= (double)R;
    for (size_t i = 0; i < n; ++i) { const double d = x[i] - acc[i % C]; acc[C + i % C] += d * d; }
    float *st = St->data;
    for (size_t k = 0; k < C; ++k) {
        const double var = acc[C + k] / (double)R;
        st[k] = (float)acc[k]; st[C + k] = (float)var; st[2 * C + k] = (float)(1.0 / sqrt(var + eps));
    }
    float *y = Y->data;
    for (size_t i = 0; i < n; ++i) {
        const size_t k = i % C;
        float v = (x[i] - st[k]) * st[2 * C + k] * Gm->data[k] + Bt->data[k];
        if (relu && v < 0.0f) v = 0.0f;
        y[i] = v;
    }
    free(acc);
    *Y_out = Y; *St_out = St;
    return 1;
}
/* Backward de BatchNorm. g = dy (o 0 donde Yr <= 0: ReLU fusionada). x̂ = (x - mean)·invstd;
 * dγ = Σ g·x̂, dβ = Σ g (por canal); dx = γ·invstd·(g - dβ/R - x̂·dγ/R). St del forward. */
int mt_bn_bwd_buf(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *Gm, MT_Tensor *St, MT_Tensor *Yr,
                  MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out)
{
    if (!X || !dY || !Gm || !St || !X->data || !dY->data || !Gm->data || !St->data || X->ndims < 1) return 0;
    if (!dX_out || !dG_out || !dB_out) return 0;
    const size_t n = cpu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || cpu_numel(dY) != n || cpu_numel(Gm) != C || cpu_numel(St) < 3 * C) return 0;
    if (Yr && (!Yr->data || cpu_numel(Yr) != n)) return 0;
    const size_t R = n / C;
    void *ctx = c ? c : X->ctx;
    const int64_t cd = (int64_t)C;
    MT_Tensor *DX = cpu_new_tensor(ctx, X->ndims, X->dims), *DG = cpu_new_tensor(ctx, 1, &cd), *DB = cpu_new_tensor(ctx, 1, &cd);
    double *acc = (double*)calloc(2 * C, sizeof(double));
    if (!DX || !DG || !DB || !acc) { mt_tensor_free(NULL, DX); mt_tensor_free(NULL, DG); mt_tensor_free(NULL, DB); free(acc); return 0; }
    const float *x = X->data, *dy = dY->data, *st = St->data, *yr = Yr ? Yr->data : NULL;
    for (size_t i = 0; i < n; ++i) {
        const size_t k = i % C;
        const double g = (yr && yr[i] <= 0.0f) ? 0.0 : dy[i];
        acc[k] += g * (x[i] - st[k]) * st[2 * C + k];             /* dγ */
        acc[C + k] += g;                                            /* dβ */
    }
    for (size_t k = 0; k < C; ++k) { DG->data[k] = (float)acc[k]; DB->data[k] = (float)acc[C + k]; }
    const double iR = 1.0 / (double)R;
    for (size_t i = 0; i < n; ++i) {
        const size_t k = i % C;
        const double g = (yr && yr[i] <= 0.0f) ? 0.0 : dy[i];
        const double is = st[2 * C + k], xh = (x[i] - st[k]) * is;
        DX->data[i] = (float)(Gm->data[k] * is * (g - acc[C + k] * iR - xh * acc[k] * iR));
    }
    free(acc);
    *dX_out = DX; *dG_out = DG; *dB_out = DB;
    return 1;
}
/* softmax sobre el último eje (estable: resta el máximo). G == NULL: Y = softmax(X).
 * G != NULL: X es Y (salida del forward) y devuelve dX = Y ⊙ (G - Σ_k G·Y). */
MT_Tensor *mt_softmax_buf(void *c, MT_Tensor *X, MT_Tensor *G)
{
    if (!X || !X->data || X->ndims < 1) return NULL;
    const size_t K = (size_t)X->dims[X->ndims - 1], n = cpu_numel(X);
    if (!K || !n) return NULL;
    if (G && (!G->data || cpu_numel(G) != n)) return NULL;
    MT_Tensor *O = cpu_new_tensor(c ? c : X->ctx, X->ndims, X->dims);
    if (!O) return NULL;
    for (size_t o = 0; o < n; o += K) {
        const float *xr = X->data + o; float *yr = O->data + o;
        if (G) {
            const float *g = G->data + o;
            float d = 0.0f; for (size_t k = 0; k < K; ++k) d += g[k] * xr[k];
            for (size_t k = 0; k < K; ++k) yr[k] = xr[k] * (g[k] - d);
            continue;
        }
        float m = -INFINITY; for (size_t k = 0; k < K; ++k) if (xr[k] > m) m = xr[k];
        float sum = 0.0f;    for (size_t k = 0; k < K; ++k) { const float e = expf(xr[k] - m); yr[k] = e; sum += e; }
        const float is = 1.0f / sum; for (size_t k = 0; k < K; ++k) yr[k] *= is;
    }
    return O;
}
/* InstanceNorm backward. g = dy (o 0 donde Ym <= 0: ReLU fusionada); x̂ = (x - mean)·inv; s1 = Σg, s2 = Σg·x̂ por (n,c);
 * dx = γ·inv·(g - s1/M - x̂·s2/M);  dγ[c] = Σ_n s2;  dβ[c] = Σ_n s1.  G puede ser NULL (γ = 1). */
int mt_instance_norm_bwd_buf(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *Ym, float eps, MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out)
{
    if (!X || !dY || !X->data || !dY->data || X->ndims != 4 || dY->ndims != 4 || !dX_out || !dG_out || !dB_out) return 0;
    for (int k = 0; k < 4; ++k) if (X->dims[k] != dY->dims[k]) return 0;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3], M = H * W;
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    if (Ym) { if (!Ym->data || Ym->ndims != 4) return 0; for (int k = 0; k < 4; ++k) if (Ym->dims[k] != X->dims[k]) return 0; }
    if (G && (!G->data || cpu_numel(G) != (size_t)C)) return 0;
    void *ctx = c ? c : X->ctx;
    const int64_t cd = C;
    double *st = (double*)malloc((size_t)(4 * N * C) * sizeof(double));
    MT_Tensor *DX = cpu_new_tensor(ctx, 4, X->dims), *DG = cpu_new_tensor(ctx, 1, &cd), *DB = cpu_new_tensor(ctx, 1, &cd);
    if (!st || !DX || !DG || !DB) { free(st); mt_tensor_free(NULL, DX); mt_tensor_free(NULL, DG); mt_tensor_free(NULL, DB); return 0; }
    const float *x = X->data, *dy = dY->data, *ym = Ym ? Ym->data : NULL;
    for (int64_t n = 0; n < N; ++n) for (int64_t ch = 0; ch < C; ++ch) {
        const size_t off = (size_t)n * M * C + ch;
        double s = 0.0; for (int64_t k = 0; k < M; ++k) s += x[off + k * C];
        const double mean = s / (double)M;
        double v = 0.0; for (int64_t k = 0; k < M; ++k) { const double d = x[off + k * C] - mean; v += d * d; }
        const double inv = 1.0 / sqrt(v / (double)M + eps);
        double s1 = 0.0, s2 = 0.0;
        for (int64_t k = 0; k < M; ++k) {
            const size_t i = off + k * C;
            const double g = (ym && ym[i] <= 0.0f) ? 0.0 : dy[i];
            s1 += g; s2 += g * (x[i] - mean) * inv;
        }
        double *q = st + 4 * (n * C + ch); q[0] = mean; q[1] = inv; q[2] = s1; q[3] = s2;
    }
    float *dx = DX->data;
    for (int64_t n = 0; n < N; ++n) for (int64_t k = 0; k < M; ++k) for (int64_t ch = 0; ch < C; ++ch) {
        const size_t i = ((size_t)n * M + k) * C + ch;
        const double *q = st + 4 * (n * C + ch);
        const double gm = G ? G->data[ch] : 1.0, xh = (x[i] - q[0]) * q[1];
        const double g = (ym && ym[i] <= 0.0f) ? 0.0 : dy[i];
        dx[i] = (float)(gm * q[1] * (g - q[2] / (double)M - xh * q[3] / (double)M));
    }
    for (int64_t ch = 0; ch < C; ++ch) {
        double a = 0.0, b = 0.0;
        for (int64_t n = 0; n < N; ++n) { a += st[4 * (n * C + ch) + 3]; b += st[4 * (n * C + ch) + 2]; }
        DG->data[ch] = (float)a; DB->data[ch] = (float)b;
    }
    free(st);
    *dX_out = DX; *dG_out = DG; *dB_out = DB;
    return 1;
}

/* conv2d_transpose (B4): X NHWC, Wt [KH,KW,in,out], Bias [out] o NULL. SAME (los cuatro en -1): salida H*s, padding
 * total repartido como TF (pT = floor/2); explícito: salida (H-1)*s - pT - pB + K. Bias y activación fusionados.
 * Se acumula desde cada entrada hacia las salidas que alcanza (misma suma que el gather de Metal). */
MT_Tensor *mt_conv2d_transpose_buf(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR, int act, float act_param)
{
    if (!X || !Wt || X->ndims != 4 || Wt->ndims != 4 || !X->data || !Wt->data || sH <= 0 || sW <= 0) return NULL;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], CI = (int)Wt->dims[2], CO = (int)Wt->dims[3];
    if (CI != C || N <= 0 || H <= 0 || W <= 0 || C <= 0 || KH <= 0 || KW <= 0 || CO <= 0) return NULL;
    if (Bias && (!Bias->data || cpu_numel(Bias) != (size_t)CO)) return NULL;
    int OH, OW;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        OH = H * sH; OW = W * sW;
        int ph = (H - 1) * sH + KH - OH; if (ph < 0) ph = 0;
        int pw = (W - 1) * sW + KW - OW; if (pw < 0) pw = 0;
        pT = ph / 2; pL = pw / 2;
    } else {
        if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
        OH = (H - 1) * sH - pT - pB + KH; OW = (W - 1) * sW - pL - pR + KW;
    }
    if (OH <= 0 || OW <= 0) return NULL;
    const int64_t od[4] = { N, OH, OW, CO };
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, 4, od);
    if (!Y) return NULL;
    const float *x = X->data, *w = Wt->data, *b = Bias ? Bias->data : NULL;
    float *y = Y->data;
    if (b) for (size_t i = 0, n = (size_t)N * OH * OW; i < n; ++i) memcpy(y + i * CO, b, (size_t)CO * sizeof(float));
    for (int n = 0; n < N; ++n)
    for (int iy = 0; iy < H; ++iy)
    for (int ix = 0; ix < W; ++ix) {
        const float *xp = x + (((size_t)n * H + iy) * W + ix) * C;
        for (int ky = 0; ky < KH; ++ky) {
            const int oy = iy * sH - pT + ky;
            if (oy < 0 || oy >= OH) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ox = ix * sW - pL + kx;
                if (ox < 0 || ox >= OW) continue;
                float *yp = y + (((size_t)n * OH + oy) * OW + ox) * CO;
                const float *wp = w + ((size_t)ky * KW + kx) * C * CO;
                for (int ci = 0; ci < C; ++ci) {
                    const float xv = xp[ci];
                    const float *wr = wp + (size_t)ci * CO;
                    for (int co = 0; co < CO; ++co) yp[co] += xv * wr[co];
                }
            }
        }
    }
    if (act) for (size_t i = 0, n = (size_t)N * OH * OW * CO; i < n; ++i) y[i] = cpu_act(y[i], act, act_param);
    return Y;
}
/* Padding de los gradientes de conv2d (B4): explícito (pT, pL; pB y pR se deducen de OH/OW, como en los kernels
 * propios de Metal) o SAME (los cuatro en -1: total repartido como TF). KHe, KWe: tamaño efectivo con dilatación. */
static int cpu_conv_bwd_pad(int H, int W, int OH, int OW, int KHe, int KWe, int sH, int sW,
                            int pT, int pL, int pB, int pR, int *oT, int *oL)
{
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        int nh = (OH - 1) * sH + KHe - H; if (nh < 0) nh = 0;
        int nw = (OW - 1) * sW + KWe - W; if (nw < 0) nw = 0;
        *oT = nh / 2; *oL = nw / 2;
        return 1;
    }
    if (pT < 0 || pL < 0) return 0;
    *oT = pT; *oL = pL;
    return 1;
}

/* dW de conv2d (B4): X NHWC, dY [N,OH,OW,Cout] -> dW HWIO [KH,KW,Cin,Cout]. */
MT_Tensor *mt_conv2d_dw_buf(void *c, MT_Tensor *X, MT_Tensor *dY, int KH, int KW, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
    if (!X || !dY || X->ndims != 4 || dY->ndims != 4 || !X->data || !dY->data || KH <= 0 || KW <= 0 || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], Ci = (int)X->dims[3];
    const int N2 = (int)dY->dims[0], OH = (int)dY->dims[1], OW = (int)dY->dims[2], Co = (int)dY->dims[3];
    if (N != N2 || N <= 0 || H <= 0 || W <= 0 || OH <= 0 || OW <= 0 || Ci <= 0 || Co <= 0) return NULL;
    int tT, tL;
    if (!cpu_conv_bwd_pad(H, W, OH, OW, (KH - 1) * dH + 1, (KW - 1) * dW + 1, sH, sW, pT, pL, pB, pR, &tT, &tL)) return NULL;
    const int64_t od[4] = { KH, KW, Ci, Co };
    MT_Tensor *G = cpu_new_tensor(c ? c : X->ctx, 4, od);
    if (!G) return NULL;
    const float *x = X->data, *dy = dY->data;
    float *g = G->data;
    for (int n = 0; n < N; ++n)
    for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox) {
        const float *dyp = dy + (((size_t)n * OH + oy) * OW + ox) * Co;
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oy * sH - tT + ky * dH;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ix = ox * sW - tL + kx * dW;
                if (ix < 0 || ix >= W) continue;
                const float *xp = x + (((size_t)n * H + iy) * W + ix) * Ci;
                float *gp = g + ((size_t)ky * KW + kx) * Ci * Co;
                for (int ci = 0; ci < Ci; ++ci) {
                    const float xv = xp[ci];
                    float *gr = gp + (size_t)ci * Co;
                    for (int co = 0; co < Co; ++co) gr[co] += xv * dyp[co];
                }
            }
        }
    }
    return G;
}
/* conv2d forward (B4, 2026-11-27): X NHWC, Wt HWIO [KH,KW,Cin,Cout], Bias [Cout] o NULL; padding explícito o
 * SAME (pT=pL=pB=pR=-1: salida ceil(H/s), padding total repartido como TF, pT = floor/2); dilatación dH, dW;
 * bias y activación fusionados (códigos de metal_act.h). Misma semántica que la ruta MPSGraph de Metal. */
MT_Tensor *mt_conv2d_buf(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR, int act, float act_param, int dH, int dW)
{
    if (!X || !Wt || X->ndims != 4 || Wt->ndims != 4 || !X->data || !Wt->data || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], CI = (int)Wt->dims[2], CO = (int)Wt->dims[3];
    if (CI != C || N <= 0 || H <= 0 || W <= 0 || C <= 0 || KH <= 0 || KW <= 0 || CO <= 0) return NULL;
    if (Bias && (!Bias->data || cpu_numel(Bias) != (size_t)CO)) return NULL;
    const int KHe = (KH - 1) * dH + 1, KWe = (KW - 1) * dW + 1;        /* tamaño efectivo con dilatación */
    int OH, OW;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        OH = (H + sH - 1) / sH; OW = (W + sW - 1) / sW;
        int th = (OH - 1) * sH + KHe - H; if (th < 0) th = 0;
        int tw = (OW - 1) * sW + KWe - W; if (tw < 0) tw = 0;
        pT = th / 2; pL = tw / 2;
    } else {
        if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
        OH = (H + pT + pB - KHe) / sH + 1; OW = (W + pL + pR - KWe) / sW + 1;
    }
    if (OH <= 0 || OW <= 0) return NULL;
    const int64_t od[4] = { N, OH, OW, CO };
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, 4, od);
    if (!Y) return NULL;
    const float *x = X->data, *w = Wt->data, *b = Bias ? Bias->data : NULL;
    float *y = Y->data;
    for (int n = 0; n < N; ++n)
    for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox) {
        float *yp = y + (((size_t)n * OH + oy) * OW + ox) * CO;
        for (int co = 0; co < CO; ++co) yp[co] = b ? b[co] : 0.0f;
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oy * sH - pT + ky * dH;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ix = ox * sW - pL + kx * dW;
                if (ix < 0 || ix >= W) continue;
                const float *xp = x + (((size_t)n * H + iy) * W + ix) * C;
                const float *wp = w + ((size_t)ky * KW + kx) * C * CO;
                for (int ci = 0; ci < C; ++ci) {
                    const float xv = xp[ci];
                    const float *wr = wp + (size_t)ci * CO;
                    for (int co = 0; co < CO; ++co) yp[co] += xv * wr[co];
                }
            }
        }
        if (act) for (int co = 0; co < CO; ++co) yp[co] = cpu_act(yp[co], act, act_param);
    }
    return Y;
}
/* dX de conv2d (B4): dY [N,OH,OW,Cout], Wt HWIO -> dX [N,H,W,Cin]. */
MT_Tensor *mt_conv2d_dx_buf(void *c, MT_Tensor *dY, MT_Tensor *Wt, int H, int W, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
    if (!dY || !Wt || dY->ndims != 4 || Wt->ndims != 4 || !dY->data || !Wt->data || H <= 0 || W <= 0 || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    const int N = (int)dY->dims[0], OH = (int)dY->dims[1], OW = (int)dY->dims[2], Co = (int)dY->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], Ci = (int)Wt->dims[2], Co2 = (int)Wt->dims[3];
    if (Co != Co2 || N <= 0 || OH <= 0 || OW <= 0 || Ci <= 0 || Co <= 0 || KH <= 0 || KW <= 0) return NULL;
    int tT, tL;
    if (!cpu_conv_bwd_pad(H, W, OH, OW, (KH - 1) * dH + 1, (KW - 1) * dW + 1, sH, sW, pT, pL, pB, pR, &tT, &tL)) return NULL;
    const int64_t od[4] = { N, H, W, Ci };
    MT_Tensor *DX = cpu_new_tensor(c ? c : dY->ctx, 4, od);
    if (!DX) return NULL;
    const float *dy = dY->data, *w = Wt->data;
    float *dx = DX->data;
    for (int n = 0; n < N; ++n)
    for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox) {
        const float *dyp = dy + (((size_t)n * OH + oy) * OW + ox) * Co;
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oy * sH - tT + ky * dH;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ix = ox * sW - tL + kx * dW;
                if (ix < 0 || ix >= W) continue;
                float *dxp = dx + (((size_t)n * H + iy) * W + ix) * Ci;
                const float *wp = w + ((size_t)ky * KW + kx) * Ci * Co;
                for (int ci = 0; ci < Ci; ++ci) {
                    const float *wr = wp + (size_t)ci * Co;
                    float acc = 0.0f;
                    for (int co = 0; co < Co; ++co) acc += dyp[co] * wr[co];
                    dxp[ci] += acc;
                }
            }
        }
    }
    return DX;
}
/* Pooling 2D (B4), NHWC. mode 0 max, 1 average. Padding explícito (pT, pL; el llamador aplica la regla TF de SAME):
 * el relleno no participa del max; en el average cuenta solo si incl = 1 (count_include_pad de PyTorch; Keras: 0).
 * Una ventana de max sin posiciones válidas da 0. dY == NULL: forward -> [N,OH,OW,C]; dY != NULL: backward ->
 * dX [N,H,W,C]. En max el gradiente va al primer máximo de la ventana (orden fila a fila), como en Metal. */
MT_Tensor *mt_pool2d_buf(void *c, MT_Tensor *X, MT_Tensor *dY, int mode, int kh, int kw, int sh, int sw, int pT, int pL, int OH, int OW, int incl)
{
    if (!X || !X->data || X->ndims != 4) return NULL;
    if (kh < 1 || kw < 1 || sh < 1 || sw < 1 || OH < 1 || OW < 1 || (mode != 0 && mode != 1)) return NULL;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3];
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    if (dY && (!dY->data || dY->ndims != 4 || dY->dims[0] != N || dY->dims[1] != OH || dY->dims[2] != OW || dY->dims[3] != C)) return NULL;
    const int64_t yd[4] = { N, OH, OW, C };
    MT_Tensor *Y = cpu_new_tensor(c ? c : X->ctx, 4, dY ? X->dims : yd);
    if (!Y) return NULL;
    const float *x = X->data, *dy = dY ? dY->data : NULL;
    float *y = Y->data;
    for (int64_t n = 0; n < N; ++n)
    for (int64_t oh = 0; oh < OH; ++oh)
    for (int64_t ow = 0; ow < OW; ++ow) {
        const int64_t h0 = oh * sh - pT, w0 = ow * sw - pL;
        int64_t ha = h0 < 0 ? 0 : h0, hb = h0 + kh > H ? H : h0 + kh;     /* posiciones válidas [ha, hb) x [wa, wb) */
        int64_t wa = w0 < 0 ? 0 : w0, wb = w0 + kw > W ? W : w0 + kw;
        const int64_t cnt = (hb > ha && wb > wa) ? (hb - ha) * (wb - wa) : 0;
        const size_t yo = (size_t)((n * OH + oh) * OW + ow) * C;
        for (int64_t ch = 0; ch < C; ++ch) {
            if (mode == 0) {
                float best = -INFINITY; int64_t bi = -1;
                for (int64_t hh = ha; hh < hb; ++hh) for (int64_t ww = wa; ww < wb; ++ww) {
                    const int64_t xi = ((n * H + hh) * W + ww) * C + ch;
                    if (x[xi] > best) { best = x[xi]; bi = xi; }               /* '>' estricto: el primer máximo */
                }
                if (!dy) y[yo + ch] = cnt ? best : 0.0f;
                else if (bi >= 0) y[bi] += dy[yo + ch];
            } else {
                const float div = (float)(incl ? (int64_t)kh * kw : (cnt > 0 ? cnt : 1));
                if (!dy) {
                    float acc = 0.0f;
                    for (int64_t hh = ha; hh < hb; ++hh) for (int64_t ww = wa; ww < wb; ++ww) acc += x[((n * H + hh) * W + ww) * C + ch];
                    y[yo + ch] = acc / div;
                } else {
                    const float g = dy[yo + ch] / div;
                    for (int64_t hh = ha; hh < hb; ++hh) for (int64_t ww = wa; ww < wb; ++ww) y[((n * H + hh) * W + ww) * C + ch] += g;
                }
            }
        }
    }
    return Y;
}
/* Backward de conv2d_transpose (B4), pesos [KH,KW,in,out]:
 *   forward: y[n, i*sH + ky - pT, j*sW + kx - pL, co] += x[n,i,j,ci] · w[ky,kx,ci,co]
 *   dX[n,i,j,ci] = Σ_{ky,kx,co} dY[...]·w[ky,kx,ci,co];  dW[ky,kx,ci,co] = Σ_{n,i,j} x[n,i,j,ci]·dY[...]
 * SAME (los cuatro en -1): pT = floor(max(0, (H-1)s + K - OH)/2) con OH de dY; explícito: pT, pL. */
int mt_deconv2d_bwd_buf(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *dY, int sH, int sW, int pT, int pL, int pB, int pR, MT_Tensor **dX_out, MT_Tensor **dW_out)
{
    if (!X || !Wt || !dY || !X->data || !Wt->data || !dY->data || X->ndims != 4 || Wt->ndims != 4 || dY->ndims != 4) return 0;
    if (sH <= 0 || sW <= 0 || !dX_out || !dW_out) return 0;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], Ci = X->dims[3];
    const int64_t KH = Wt->dims[0], KW = Wt->dims[1], Ci2 = Wt->dims[2], Co = Wt->dims[3];
    const int64_t N2 = dY->dims[0], OH = dY->dims[1], OW = dY->dims[2], Co2 = dY->dims[3];
    if (N != N2 || Ci != Ci2 || Co != Co2 || N <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || OH <= 0 || OW <= 0) return 0;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        int64_t nh = (H - 1) * sH + KH - OH; if (nh < 0) nh = 0;
        int64_t nw = (W - 1) * sW + KW - OW; if (nw < 0) nw = 0;
        pT = (int)(nh / 2); pL = (int)(nw / 2);
    } else if (pT < 0 || pL < 0) return 0;
    void *ctx = c ? c : X->ctx;
    MT_Tensor *DX = cpu_new_tensor(ctx, 4, X->dims), *DW = cpu_new_tensor(ctx, 4, Wt->dims);
    if (!DX || !DW) { mt_tensor_free(NULL, DX); mt_tensor_free(NULL, DW); return 0; }
    const float *x = X->data, *w = Wt->data, *dy = dY->data;
    float *dx = DX->data, *dw = DW->data;
    for (int64_t n = 0; n < N; ++n)
    for (int64_t i = 0; i < H; ++i)
    for (int64_t j = 0; j < W; ++j) {
        const float *xp = x + ((n * H + i) * W + j) * Ci;
        float *dxp = dx + ((n * H + i) * W + j) * Ci;
        for (int64_t ky = 0; ky < KH; ++ky) {
            const int64_t oy = i * sH + ky - pT;
            if (oy < 0 || oy >= OH) continue;
            for (int64_t kx = 0; kx < KW; ++kx) {
                const int64_t ox = j * sW + kx - pL;
                if (ox < 0 || ox >= OW) continue;
                const float *dyp = dy + ((n * OH + oy) * OW + ox) * Co;
                const float *wp = w + (ky * KW + kx) * Ci * Co;
                float *dwp = dw + (ky * KW + kx) * Ci * Co;
                for (int64_t ci = 0; ci < Ci; ++ci) {
                    const float *wr = wp + ci * Co; float *dwr = dwp + ci * Co;
                    const float xv = xp[ci];
                    float acc = 0.0f;
                    for (int64_t co = 0; co < Co; ++co) { acc += dyp[co] * wr[co]; dwr[co] += xv * dyp[co]; }
                    dxp[ci] += acc;
                }
            }
        }
    }
    *dX_out = DX; *dW_out = DW;
    return 1;
}

/* ---- Optimizadores (B4): misma aritmética que Metal (fp32) ---- */

/* Optimizador fusionado: para cada parámetro k devuelve tensores nuevos (w', m', v') con la forma de W[k]; no
 * modifica las entradas. mode 0 SGD (m = momentum; sin momentum usa g), 1 Adam (wd como L2 sobre g),
 * 2 AdamW (decaimiento desacoplado). c1[k] = 1/(1-b1^t), c2[k] = 1/(1-b2^t) (los calcula el llamador). */
int mt_optim_step_multi(void *c, int np, MT_Tensor **W, MT_Tensor **G, MT_Tensor **M, MT_Tensor **V, const float *c1, const float *c2, int mode, float lr, float b1, float b2, float eps, float wd, float mom, MT_Tensor **Wo, MT_Tensor **Mo, MT_Tensor **Vo)
{
    if (np <= 0 || mode < 0 || mode > 2 || !W || !G || !M || !V || !c1 || !c2 || !Wo || !Mo || !Vo) return 0;
    for (int k = 0; k < np; ++k) {             /* validar todo antes de escribir nada */
        if (!W[k] || !G[k] || !M[k] || !V[k] || !W[k]->data || !G[k]->data || !M[k]->data || !V[k]->data) return 0;
        const size_t n = cpu_numel(W[k]);
        if (!n || n != cpu_numel(G[k]) || n != cpu_numel(M[k]) || n != cpu_numel(V[k])) return 0;
    }
    for (int k = 0; k < np; ++k) {
        void *ctx = c ? c : W[k]->ctx;
        MT_Tensor *w2 = cpu_new_tensor(ctx, W[k]->ndims, W[k]->dims);
        MT_Tensor *m2 = cpu_new_tensor(ctx, W[k]->ndims, W[k]->dims);
        MT_Tensor *v2 = cpu_new_tensor(ctx, W[k]->ndims, W[k]->dims);
        if (!w2 || !m2 || !v2) {
            mt_tensor_free(NULL, w2); mt_tensor_free(NULL, m2); mt_tensor_free(NULL, v2);
            for (int j = 0; j < k; ++j) { mt_tensor_free(NULL, Wo[j]); mt_tensor_free(NULL, Mo[j]); mt_tensor_free(NULL, Vo[j]); Wo[j] = Mo[j] = Vo[j] = NULL; }
            return 0;
        }
        const size_t n = cpu_numel(W[k]);
        const float *w = W[k]->data, *g = G[k]->data, *m = M[k]->data, *v = V[k]->data;
        float *wo = w2->data, *mo = m2->data, *vo = v2->data;
        const float C1 = c1[k], C2 = c2[k];
        for (size_t i = 0; i < n; ++i) {
            const float wi = w[i];
            float gi = g[i];
            if (mode != 2) gi += wd * wi;                         /* SGD / Adam: L2 sobre el gradiente */
            if (mode == 0) {
                const float mi = mom * m[i] + gi;
                mo[i] = mi; vo[i] = 0.0f;
                wo[i] = wi - lr * (mom > 0.0f ? mi : gi);
                continue;
            }
            const float mi = b1 * m[i] + (1.0f - b1) * gi;
            const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
            mo[i] = mi; vo[i] = vi;
            float upd = lr * (mi * C1) / (sqrtf(vi * C2) + eps);
            if (mode == 2) upd += lr * wd * wi;                    /* AdamW */
            wo[i] = wi - upd;
        }
        Wo[k] = w2; Mo[k] = m2; Vo[k] = v2;
    }
    return 1;
}
/* Pérdidas con máscara (B4). P, T [N,H,W,C]; M [N,H,W,1]. part: un tensor [1] con la suma (Perl suma sus elementos;
 * Metal devuelve una suma parcial por grupo de 256 hilos). Validación común: */
static int cpu_loss_shapes(const MT_Tensor *P, const MT_Tensor *T, const MT_Tensor *M)
{
    if (!P || !T || !M || !P->data || !T->data || !M->data) return 0;
    if (P->ndims != 4 || T->ndims != 4 || M->ndims != 4) return 0;
    for (int k = 0; k < 4; ++k) if (P->dims[k] != T->dims[k]) return 0;
    for (int k = 0; k < 3; ++k) if (P->dims[k] != M->dims[k]) return 0;
    return M->dims[3] == 1 && cpu_numel(P) > 0;
}
static int cpu_loss_out(void *ctx, const MT_Tensor *P, double sum, MT_Tensor **dP_out, MT_Tensor **part_out, MT_Tensor *D)
{
    const int64_t one = 1;
    MT_Tensor *G = cpu_new_tensor(ctx, 1, &one);
    if (!G) { mt_tensor_free(NULL, D); return 0; }
    G->data[0] = (float)sum;
    (void)P;
    *dP_out = D; *part_out = G;
    return 1;
}

/* mse_mask: dP = 2·m·(p - t)·inv_den; part = Σ m·(p - t)² (sin dividir: Perl divide por C·ΣM). */
int mt_mse_mask_buf(void *c, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float inv_den, MT_Tensor **dP_out, MT_Tensor **part_out)
{
    if (!dP_out || !part_out || !cpu_loss_shapes(P, T, M)) return 0;
    const size_t C = (size_t)P->dims[3], n = cpu_numel(P);
    MT_Tensor *D = cpu_new_tensor(c ? c : P->ctx, 4, P->dims);
    if (!D) return 0;
    const float *p = P->data, *t = T->data, *m = M->data; float *d = D->data;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float mm = m[i / C], e = p[i] - t[i];
        d[i] = 2.0f * mm * e * inv_den;
        sum += (double)mm * e * e;
    }
    return cpu_loss_out(c ? c : P->ctx, P, sum, dP_out, part_out, D);
}
/* Adam en el lugar (formulación PyTorch; wd > 0: AdamW desacoplado). θ, m y v deben estar en el dispositivo
 * (DEVICE) porque se escriben en el lugar, igual que en Metal; g puede estar en el host.
 *   m = b1 m + (1-b1) g;  v = b2 v + (1-b2) g²;  θ -= lr·wd·θ;  θ -= lr (m c1) / (sqrt(v c2) + eps). */
int mt_adam_step_buf(void *c, MT_Tensor *Th, MT_Tensor *Gr, MT_Tensor *Mo, MT_Tensor *Vo, float lr, float b1, float b2, float eps, float c1, float c2, float wd)
{
    MF_UNUSED(c);
    if (!Th || !Gr || !Mo || !Vo || !Th->data || !Gr->data || !Mo->data || !Vo->data) return 0;
    if (Th->storage != MT_STORAGE_DEVICE || Mo->storage != MT_STORAGE_DEVICE || Vo->storage != MT_STORAGE_DEVICE) return 0;
    const size_t n = cpu_numel(Th);
    if (!n || n != cpu_numel(Gr) || n != cpu_numel(Mo) || n != cpu_numel(Vo)) return 0;
    float *th = Th->data, *m = Mo->data, *v = Vo->data; const float *g = Gr->data;
    for (size_t i = 0; i < n; ++i) {
        const float gi = g[i];
        const float mi = b1 * m[i] + (1.0f - b1) * gi;
        const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi; v[i] = vi;
        float t = th[i];
        t -= lr * wd * t;
        th[i] = t - lr * (mi * c1) / (sqrtf(vi * c2) + eps);
    }
    return 1;
}
/* masked_loss: pérdida combinada (como MXNet): MSE enmascarado + β·(diferencias espaciales enmascaradas en x e y).
 *   D0 = max(1, C·ΣM), Dx = max(1, C·Σ_{x<W-1} M), Dy = max(1, C·Σ_{y<H-1} M); e = p - t.
 *   L = Σ m e²/D0 + β Σ_{x<W-1} m (e[x+1]-e)²/Dx + β Σ_{y<H-1} m (e[y+1]-e)²/Dy;  part = L (ya dividida). */
int mt_masked_loss_buf(void *c, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float beta, MT_Tensor **dP_out, MT_Tensor **part_out)
{
    if (!dP_out || !part_out || !cpu_loss_shapes(P, T, M)) return 0;
    const int64_t N = P->dims[0], H = P->dims[1], W = P->dims[2], C = P->dims[3];
    const float *pr = P->data, *tg = T->data, *m = M->data;
    double s0 = 0.0, sx = 0.0, sy = 0.0;
    for (int64_t n = 0; n < N; ++n) for (int64_t y = 0; y < H; ++y) for (int64_t x = 0; x < W; ++x) {
        const float v = m[(n * H + y) * W + x];
        s0 += v; if (x + 1 < W) sx += v; if (y + 1 < H) sy += v;
    }
    const float Cf = (float)C;
    const float D0 = fmaxf(1.0f, Cf * (float)s0), Dx = fmaxf(1.0f, Cf * (float)sx), Dy = fmaxf(1.0f, Cf * (float)sy);
    MT_Tensor *D = cpu_new_tensor(c ? c : P->ctx, 4, P->dims);
    if (!D) return 0;
    float *dp = D->data;
    const size_t sxs = (size_t)C, sys = (size_t)W * C;            /* pasos en el índice NHWC */
    double L = 0.0;
    for (int64_t n = 0; n < N; ++n) for (int64_t y = 0; y < H; ++y) for (int64_t x = 0; x < W; ++x) {
        const size_t pix = (size_t)((n * H + y) * W + x);
        const float mi = m[pix];
        for (int64_t k = 0; k < C; ++k) {
            const size_t i = pix * C + k;
            const float e = pr[i] - tg[i];
            float g = 2.0f * mi * e / D0;
            double l = (double)mi * e * e / D0;
            if (x + 1 < W) { const float d = (pr[i + sxs] - tg[i + sxs]) - e; g -= beta * 2.0f * mi * d / Dx; l += (double)beta * mi * d * d / Dx; }
            if (x >= 1)    { const float d = e - (pr[i - sxs] - tg[i - sxs]); g += beta * 2.0f * m[pix - 1] * d / Dx; }
            if (y + 1 < H) { const float d = (pr[i + sys] - tg[i + sys]) - e; g -= beta * 2.0f * mi * d / Dy; l += (double)beta * mi * d * d / Dy; }
            if (y >= 1)    { const float d = e - (pr[i - sys] - tg[i - sys]); g += beta * 2.0f * m[pix - W] * d / Dy; }
            dp[i] = g;
            L += l;
        }
    }
    return cpu_loss_out(c ? c : P->ctx, P, L, dP_out, part_out, D);
}
/* Entropía cruzada sobre logits Z [..., K]. T: sparse [R] (clase) o densa [R, K]; M [R] o NULL (peso por fila).
 *   CE_r = Σ_k t_k (lse - z_k) (sparse: lse - z_clase);  dz = m·(softmax(z)·Σt - t)·inv_den
 *   part [R, 2]: m·CE_r y m·[argmax z == clase]. Clase sparse: redondeo de t, en [0, K-1]; densa: argmax de t. */
int mt_softmax_ce_buf(void *c, MT_Tensor *Z, MT_Tensor *T, MT_Tensor *M, int sparse, float inv_den, MT_Tensor **dZ_out, MT_Tensor **part_out)
{
    if (!Z || !T || !Z->data || !T->data || Z->ndims < 1 || !dZ_out || !part_out) return 0;
    const size_t K = (size_t)Z->dims[Z->ndims - 1], n = cpu_numel(Z);
    if (!K || !n) return 0;
    const size_t R = n / K;
    if (cpu_numel(T) != (sparse ? R : n)) return 0;
    if (M && (!M->data || cpu_numel(M) != R)) return 0;
    void *ctx = c ? c : Z->ctx;
    const int64_t pd[2] = { (int64_t)R, 2 };
    MT_Tensor *dZ = cpu_new_tensor(ctx, Z->ndims, Z->dims), *Pt = cpu_new_tensor(ctx, 2, pd);
    if (!dZ || !Pt) { mt_tensor_free(NULL, dZ); mt_tensor_free(NULL, Pt); return 0; }
    for (size_t r = 0; r < R; ++r) {
        const float *z = Z->data + r * K; float *dz = dZ->data + r * K;
        const float w = M ? M->data[r] : 1.0f;
        float m = -INFINITY; size_t am = 0;
        for (size_t k = 0; k < K; ++k) if (z[k] > m) { m = z[k]; am = k; }
        float sum = 0.0f; for (size_t k = 0; k < K; ++k) sum += expf(z[k] - m);
        const float lse = m + logf(sum), is = 1.0f / sum;
        float ce = 0.0f, st = 0.0f; size_t cls = 0;
        if (sparse) {
            const float tv = T->data[r] > 0.0f ? T->data[r] : 0.0f;
            cls = (size_t)(tv + 0.5f); if (cls >= K) cls = K - 1;
            ce = lse - z[cls]; st = 1.0f;
        } else {
            const float *t = T->data + r * K; float tb = -INFINITY;
            for (size_t k = 0; k < K; ++k) { ce += t[k] * (lse - z[k]); st += t[k]; if (t[k] > tb) { tb = t[k]; cls = k; } }
        }
        const float sc = w * inv_den;
        for (size_t k = 0; k < K; ++k) {
            const float pk = expf(z[k] - m) * is;
            const float tk = sparse ? (k == cls ? 1.0f : 0.0f) : T->data[r * K + k];
            dz[k] = sc * (pk * st - tk);
        }
        Pt->data[2 * r]     = w * ce;
        Pt->data[2 * r + 1] = (am == cls) ? w : 0.0f;
    }
    *dZ_out = dZ; *part_out = Pt;
    return 1;
}

/* ---- Perfil, cachés y ajustes: sin efecto en CPU ---- */
static int g_cpu_splitk = 1, g_cpu_fast = 1, g_cpu_heap = 0;

void        mf_gpu_prof(int on) { MF_UNUSED(on); }
void        mf_gpu_prof_label(const char *lab) { MF_UNUSED(lab); }
int         mf_gpu_prof_snapshot(void) { return 0; }
const char *mf_gpu_prof_entry(int i, double *ms, int *n) { MF_UNUSED(i); MF_UNUSED(ms); MF_UNUSED(n); return NULL; }
int         mf_gpu_prof_tl_snapshot(void) { return 0; }
const char *mf_gpu_prof_tl_entry(int i, double *tc, double *ts, double *te) { MF_UNUSED(i); MF_UNUSED(tc); MF_UNUSED(ts); MF_UNUSED(te); return NULL; }
double mf_host_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
void mt_diag_op_cost(void *ctx_ptr, int n, size_t bytes, double *out)
{ MF_UNUSED(ctx_ptr); MF_UNUSED(n); MF_UNUSED(bytes); if (out) for (int i = 0; i < 9; ++i) out[i] = 0; }
void          mf_conv_cache_clear(void) { }
unsigned long mf_conv_cache_stats(void) { return 0; }
void          mf_add_cache_clear(void) { }
void          mf_prewarm_all_ctx(void *ctx_ptr, int do_sync) { MF_UNUSED(ctx_ptr); MF_UNUSED(do_sync); }
void          mf_set_auto_sync_logged(int v) { mf_set_auto_sync(v); }
int           mf_matmul_splitk(int v) { if (v >= 0) g_cpu_splitk = v ? 1 : 0; return g_cpu_splitk; }
int           mf_fast_paths(int v) { if (v >= 0) g_cpu_fast = v ? 1 : 0; return g_cpu_fast; }
int           mf_heap_set(int on) { if (on >= 0) g_cpu_heap = on ? 1 : 0; return g_cpu_heap; }
void          mf_heap_stats(unsigned long *from_heap, unsigned long *from_device) { if (from_heap) *from_heap = 0; if (from_device) *from_device = 0; }
