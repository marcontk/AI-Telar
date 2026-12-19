/* cuda_impl.cu — backend CUDA de Telar (fase C: C1–C4, 2026-12-06). Ver docs/DISENO-backend-portable.md §11.
 *
 * Implementa el contrato mf_backend.h:
 *  - dispositivos, contexto, memoria y sincronía: reales;
 *  - memoria como Metal Managed (Mac Pro): dev_buf en VRAM (cudaMallocAsync) y data = espejo en el host;
 *    host -> dispositivo al promover o crear el buffer, dispositivo -> host en mt_tensor_sync_host;
 *  - un stream por dispositivo (orden garantizado); pending marca un tensor con trabajo encolado (CU_PEND_*);
 *  - perfil, cachés, ajustes y lotes: no hacen nada;
 *  - operaciones mt_*_buf: en la GPU las que ya están (C2: bmm con cuBLAS; elemento a elemento, broadcast, unarias,
 *    reducciones, permute, upsample2x, canales y dropout con kernels propios; C3: embedding, normalizaciones, softmax,
 *    pérdidas y optimizadores; C4: convolución, transpuesta y pooling). El puente al backend de CPU (cpu_bridge.c)
 *    queda como respaldo: un caso que el kernel no toma, o sin memoria en la GPU.
 */
#include "mf_backend.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

#define MF_UNUSED(x) (void)(x)

/* ---- Contadores de diagnóstico (mf_backend.h) ---- */
extern "C" {
unsigned long g_mf_buf_promote = 0, g_mf_buf_make = 0, g_mf_buf_release = 0;
unsigned long g_mf_n_commit = 0, g_mf_n_wait = 0, g_mf_n_batch_ops = 0;
double        g_mf_wait_ms = 0.0;
}

static int g_cuda_debug = 0;

/* Informa un error de CUDA (con debug, o siempre si no es por el cierre del proceso). Devuelve 1 si hubo error. */
static int cu_err(cudaError_t e, const char *what)
{
    if (e == cudaSuccess) return 0;
    if (e != cudaErrorCudartUnloading)
        fprintf(stderr, "[Telar CUDA] %s: %s\n", what, cudaGetErrorString(e));
    return 1;
}
#define CU(call) cu_err((call), #call)

static double cu_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---- Contexto: dispositivo y su stream ----
 * El stream es uno por dispositivo y vive hasta el fin del proceso: los tensores pueden sobrevivir al contexto
 * (destrucción global de Perl) y se liberan con cudaFreeAsync en ese stream. */
#define CU_MAX_DEV 16
typedef struct { int device_id; cudaStream_t stream; } CUDA_Context;
static cudaStream_t       g_stream[CU_MAX_DEV];
static unsigned long long g_alloc_bytes[CU_MAX_DEV];

static cudaStream_t cu_stream_for(int dev)
{
    if (dev < 0 || dev >= CU_MAX_DEV) return 0;
    if (!g_stream[dev]) {
        if (CU(cudaSetDevice(dev))) return 0;
        if (CU(cudaStreamCreateWithFlags(&g_stream[dev], cudaStreamNonBlocking))) g_stream[dev] = 0;
    }
    return g_stream[dev];
}

static inline CUDA_Context *cu_ctx(void *c) { return (CUDA_Context*)c; }

/* cuBLAS: un handle por dispositivo, sobre el stream del dispositivo. Matemática fp32 exacta (sin TF32), para que los
 * resultados se comparen con CPU y Metal. */
static cublasHandle_t g_cublas[CU_MAX_DEV];
static cublasHandle_t cu_blas(CUDA_Context *c)
{
    if (!c) return NULL;
    cublasHandle_t *h = &g_cublas[c->device_id];
    if (!*h) {
        if (cublasCreate(h) != CUBLAS_STATUS_SUCCESS) { *h = NULL; fprintf(stderr, "[Telar CUDA] cublasCreate falló\n"); return NULL; }
        cublasSetStream(*h, c->stream);
        cublasSetMathMode(*h, CUBLAS_DEFAULT_MATH);
    }
    return *h;
}

/* Marcas de MT_Tensor.pending (no son objetos: se copian a las vistas sin contar referencias). */
#define CU_PEND_DEVICE ((void*)1)   /* un kernel escribe el tensor: el espejo del host queda atrasado */
#define CU_PEND_UPLOAD ((void*)2)   /* subida al dispositivo en curso: el espejo ya está al día */

/* ---- Dispositivos, contexto e inicialización ---- */
typedef struct { int n; cudaDeviceProp prop[CU_MAX_DEV]; } CU_Devices;

extern "C" int mf_backend_available(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    return n > 0;
}

extern "C" void *mf_devices_get(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cudaGetLastError(); return NULL; }
    if (n > CU_MAX_DEV) n = CU_MAX_DEV;
    CU_Devices *d = (CU_Devices*)calloc(1, sizeof(CU_Devices));
    if (!d) return NULL;
    for (int i = 0; i < n; ++i) if (CU(cudaGetDeviceProperties(&d->prop[i], i))) { free(d); return NULL; }
    d->n = n;
    return d;
}
extern "C" void mf_devices_release(void *devices) { free(devices); }
extern "C" int  get_device_count_impl(void *devices) { return devices ? ((CU_Devices*)devices)->n : 0; }

static const cudaDeviceProp *cu_prop(void *devices, int i)
{
    CU_Devices *d = (CU_Devices*)devices;
    return (d && i >= 0 && i < d->n) ? &d->prop[i] : NULL;
}
extern "C" const char *get_device_name_impl(void *devices, int index)
{
    const cudaDeviceProp *p = cu_prop(devices, index);
    if (!p) return NULL;
    char *s = (char*)malloc(strlen(p->name) + 1);
    if (s) strcpy(s, p->name);
    return s;
}
extern "C" void     free_device_name_impl(const char *name) { free((void*)name); }
extern "C" uint64_t get_device_memory_impl(void *devices, int index)
{ const cudaDeviceProp *p = cu_prop(devices, index); return p ? (uint64_t)p->totalGlobalMem : 0; }
extern "C" int get_device_is_discrete_impl(void *devices, int index)
{ const cudaDeviceProp *p = cu_prop(devices, index); return p ? !p->integrated : 0; }
extern "C" int get_device_is_headless_impl(void *devices, int index)    /* sin límite de tiempo del kernel: no maneja pantalla */
{   /* por atributo: CUDA 13 quitó cudaDeviceProp::kernelExecTimeoutEnabled */
    if (!cu_prop(devices, index)) return 0;
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrKernelExecTimeout, index) != cudaSuccess) { cudaGetLastError(); return 0; }
    return !v;
}
extern "C" int get_device_has_unified_memory_impl(void *devices, int index)
{ const cudaDeviceProp *p = cu_prop(devices, index); return p ? p->integrated : 0; }

extern "C" void *mf_context_create(int device_id)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || device_id < 0 || device_id >= n || device_id >= CU_MAX_DEV) {
        cudaGetLastError(); return NULL;
    }
    cudaStream_t s = cu_stream_for(device_id);
    if (!s) return NULL;
    CUDA_Context *c = (CUDA_Context*)calloc(1, sizeof(CUDA_Context));
    if (!c) return NULL;
    c->device_id = device_id;
    c->stream    = s;
    return c;
}
extern "C" void mf_context_destroy(void *context_ptr)
{
    CUDA_Context *c = cu_ctx(context_ptr);
    if (c && c->stream) cudaStreamSynchronize(c->stream);
    free(c);
}
extern "C" int  mf_backend_init(void) { return mf_backend_available(); }
/* Resultados calculados por el puente a CPU, por operación (diagnóstico, C5). Con TELAR_CUDA_BRIDGE=1 se informan al terminar. */
#define CU_BRIDGE_MAX 48
static const char   *g_bridge_name[CU_BRIDGE_MAX];
static unsigned long g_bridge_n[CU_BRIDGE_MAX];
static void cu_bridge_hit(const char *op)
{
    for (int i = 0; i < CU_BRIDGE_MAX; ++i) {
        if (!g_bridge_name[i]) g_bridge_name[i] = op;
        if (g_bridge_name[i] == op || !strcmp(g_bridge_name[i], op)) { g_bridge_n[i]++; return; }
    }
}
static void cu_bridge_report(void)
{
    const char *e = getenv("TELAR_CUDA_BRIDGE");
    if (!e || !*e || *e == '0') return;
    unsigned long tot = 0;
    for (int i = 0; i < CU_BRIDGE_MAX && g_bridge_name[i]; ++i) {
        fprintf(stderr, "[Telar CUDA] puente: %s %lu\n", g_bridge_name[i], g_bridge_n[i]);
        tot += g_bridge_n[i];
    }
    fprintf(stderr, "[Telar CUDA] puente: TOTAL %lu\n", tot);          /* siempre: distingue 0 de "no se informó" */
}

extern "C" void mf_backend_finalize(void)
{
    for (int i = 0; i < CU_MAX_DEV; ++i) if (g_stream[i]) cudaStreamSynchronize(g_stream[i]);
    cu_bridge_report();
}
extern "C" unsigned long long mf_device_allocated_bytes(void *ctx_ptr)
{
    CUDA_Context *c = cu_ctx(ctx_ptr);
    return c ? g_alloc_bytes[c->device_id] : 0;
}

/* ---- Memoria del dispositivo ---- */
static size_t cu_numel(const MT_Tensor *t)
{
    size_t n = 1;
    for (int i = 0; i < t->ndims; ++i) n *= (size_t)(t->dims[i] > 0 ? t->dims[i] : 1);
    return n;
}

static void *cu_alloc(CUDA_Context *c, size_t bytes)
{
    void *p = NULL;
    if (!c) return NULL;
    if (!bytes) bytes = 4;
    if (CU(cudaMallocAsync(&p, bytes, c->stream))) return NULL;
    g_alloc_bytes[c->device_id] += bytes;
    return p;
}

static void cu_free(CUDA_Context *c, void *p, size_t bytes)
{
    if (!p) return;
    if (c) {
        cudaError_t e = cudaFreeAsync(p, c->stream);
        if (e == cudaErrorCudartUnloading) return;        /* fin del proceso: el runtime ya liberó todo */
        cu_err(e, "cudaFreeAsync");
        g_alloc_bytes[c->device_id] -= (bytes && bytes <= g_alloc_bytes[c->device_id]) ? bytes : 0;
    } else {
        cudaError_t e = cudaFree(p);
        if (e != cudaErrorCudartUnloading) cu_err(e, "cudaFree");
    }
}

/* ---- Ciclo de vida del tensor ----
 *  HOST  : data propio (malloc); dev_buf, si existe, es una copia en el dispositivo (make_gpu_buffer_from_host).
 *  DEVICE: dev_buf es la verdad; data es su espejo en el host (propio de este backend), al día tras sync_host.
 *  VIEW  : comparte data y dev_buf del dueño; no libera nada. */
extern "C" void mt_tensor_release_gpu(MT_Tensor *t)
{
    if (!t || !t->dev_buf) return;
    cu_free(cu_ctx(t->ctx), t->dev_buf, t->nbytes);
    if (t->storage == MT_STORAGE_DEVICE && t->data) { free(t->data); t->data = NULL; }   /* espejo */
    t->dev_buf = NULL;
    g_mf_buf_release++;
}

extern "C" int mt_tensor_promote_device(MT_Tensor *t)
{
    if (!t || t->storage != MT_STORAGE_HOST || !t->ctx || t->dev_buf) return 0;
    CUDA_Context *c = cu_ctx(t->ctx);
    const size_t bytes = cu_numel(t) * sizeof(float);
    if (!t->data) { t->data = (float*)calloc(1, bytes ? bytes : 4); if (!t->data) return 0; }
    void *d = cu_alloc(c, bytes);
    if (!d) return 0;
    /* desde memoria paginable: vuelve cuando data ya se copió a la zona de transferencia (data se puede reusar) */
    if (bytes && CU(cudaMemcpyAsync(d, t->data, bytes, cudaMemcpyHostToDevice, c->stream))) { cu_free(c, d, bytes); return 0; }
    t->dev_buf   = d;
    t->storage   = MT_STORAGE_DEVICE;            /* data queda como espejo (ya al día) */
    t->owns_data = 0;
    t->nbytes    = bytes;
    g_mf_buf_promote++;
    return 1;
}

/* Espera el trabajo encolado y, si un kernel escribió el tensor, trae el resultado al espejo del host. Idempotente. */
extern "C" void mt_tensor_sync_host(MT_Tensor *t)
{
    if (!t || !t->pending) return;
    const int stale = (t->pending == CU_PEND_DEVICE);
    t->pending = NULL;
    CUDA_Context *c = cu_ctx(t->ctx);
    if (!c) return;
    const double w0 = cu_now();
    CU(cudaStreamSynchronize(c->stream));
    if (stale && t->dev_buf && t->data && t->dev_buf != (void*)t->data)
        CU(cudaMemcpy(t->data, t->dev_buf, cu_numel(t) * sizeof(float), cudaMemcpyDeviceToHost));
    g_mf_n_wait++; g_mf_wait_ms += (cu_now() - w0) * 1000.0;
}

extern "C" MT_Tensor *mt_tensor_in(MT_Tensor *t) { mt_tensor_sync_host(t); return t; }

extern "C" MT_Tensor *mt_tensor_view_shape(MT_Tensor *A, int nd, const int64_t *dims)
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
    V->pending   = A->pending;                 /* marca (no es un objeto): leer la vista espera lo mismo */
    return V;
}

extern "C" void *mt_make_gpu_buffer_from_host(void *ctx_ptr, const void *host_buf, size_t nbytes)
{
    CUDA_Context *c = cu_ctx(ctx_ptr);
    if (!c || !host_buf) return NULL;
    void *d = cu_alloc(c, nbytes);
    if (!d) return NULL;
    if (nbytes && CU(cudaMemcpyAsync(d, host_buf, nbytes, cudaMemcpyHostToDevice, c->stream))) { cu_free(c, d, nbytes); return NULL; }
    g_mf_buf_make++;
    return d;
}

extern "C" void mt_tensor_free(void *ctx_ptr, MT_Tensor *t)
{
    MF_UNUSED(ctx_ptr);
    if (!t) return;
    if (t->storage != MT_STORAGE_VIEW) {
        mt_tensor_release_gpu(t);                                    /* dev_buf, y el espejo si es DEVICE */
        if (t->storage == MT_STORAGE_HOST && t->data) free(t->data);
    }
    t->data = NULL;
    free(t);
}

/* ---- Ejecución: lotes, sincronía y diagnóstico ---- */
static int g_cu_auto_sync = 0, g_cu_mm_impl = 0, g_cu_batch = 0;

extern "C" void mf_flush_last_cb(void) { }
extern "C" int  mf_get_auto_sync(void) { return g_cu_auto_sync; }
extern "C" void mf_set_auto_sync(int v) { g_cu_auto_sync = v ? 1 : 0; }
extern "C" int  mf_get_debug(void) { return g_cuda_debug; }
extern "C" void mf_set_debug(int v) { g_cuda_debug = v ? 1 : 0; }
extern "C" int  mf_matmul_impl(int v) { if (v >= 0 && v <= 2) g_cu_mm_impl = v; return g_cu_mm_impl; }
extern "C" void mf_batch_set(int on, int max_ops, double wait_us) { MF_UNUSED(max_ops); MF_UNUSED(wait_us); g_cu_batch = on ? 1 : 0; }
extern "C" void mf_batch_flush_c(void) { }
extern "C" void mt_queue_sync(void *ctx)
{
    CUDA_Context *c = cu_ctx(ctx);
    if (!c) return;
    const double w0 = cu_now();
    CU(cudaStreamSynchronize(c->stream));
    g_mf_n_wait++; g_mf_wait_ms += (cu_now() - w0) * 1000.0;
}
extern "C" int mf_batch_get(void) { return g_cu_batch; }

/* ---- Salidas de los kernels ----
 * Tensor DEVICE nuevo: dev_buf sin inicializar (el kernel escribe toda la salida) y espejo en el host (se llena en
 * mt_tensor_sync_host). Queda pendiente con CU_PEND_DEVICE cuando el kernel ya está encolado (cu_launched). */
static MT_Tensor *cu_new_tensor(void *ctx, int nd, const int64_t *dims)
{
    CUDA_Context *c = cu_ctx(ctx);
    if (!c || nd < 1 || nd > 8) return NULL;
    MT_Tensor *T = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!T) return NULL;
    T->ctx = ctx; T->ndims = nd;
    for (int i = 0; i < nd; ++i) T->dims[i] = dims[i];
    const size_t bytes = cu_numel(T) * sizeof(float);
    T->data    = (float*)malloc(bytes ? bytes : 4);
    T->dev_buf = T->data ? cu_alloc(c, bytes) : NULL;
    if (!T->dev_buf) { free(T->data); free(T); return NULL; }
    T->storage = MT_STORAGE_DEVICE; T->nbytes = bytes;
    g_mf_buf_make++;
    return T;
}
static inline MT_Tensor *cu_launched(MT_Tensor *T) { T->pending = CU_PEND_DEVICE; g_mf_n_commit++; return T; }
/* Entrada de un kernel: su buffer en el dispositivo; si solo está en el host, una copia temporal (como mf_buf_of en
 * Metal). La copia se libera con cu_tmp_free después de encolar el kernel: cudaFreeAsync respeta el orden del stream. */
typedef struct { void *p; size_t bytes; } CU_Tmp;
static const float *cu_src(CUDA_Context *c, MT_Tensor *t, CU_Tmp *tmp)
{
    tmp->p = NULL; tmp->bytes = 0;
    if (!c || !t) return NULL;
    if (t->dev_buf) return (const float*)t->dev_buf;
    if (!t->data) return NULL;
    const size_t bytes = cu_numel(t) * sizeof(float);
    void *d = cu_alloc(c, bytes);
    if (!d) return NULL;
    if (bytes && CU(cudaMemcpyAsync(d, t->data, bytes, cudaMemcpyHostToDevice, c->stream))) { cu_free(c, d, bytes); return NULL; }
    tmp->p = d; tmp->bytes = bytes;
    return (const float*)d;
}
static inline void cu_tmp_free(CUDA_Context *c, CU_Tmp *tmp) { if (tmp->p) cu_free(c, tmp->p, tmp->bytes); tmp->p = NULL; }

/* ============================================================================
 * Kernels (C2): elemento a elemento, broadcast, unarios, reducciones, forma, canales y dropout.
 * Misma semántica y validación que cpu_impl.c; si algo no aplica devuelven NULL y el llamador usa el puente, que
 * valida igual (y devuelve NULL si tampoco aplica). Índices en 64 bits; bucles de paso de rejilla. Reducciones con
 * acumulador double en orden fijo (árbol en memoria compartida): resultados reproducibles entre corridas.
 * ============================================================================ */
#define CU_THREADS 256

/* Entrada de un kernel con su copia temporal (si estaba solo en el host), liberada al salir del bloque: después de
 * encolar el kernel, y cudaFreeAsync respeta el orden del stream. */
struct CuIn {
    CUDA_Context *c; CU_Tmp tmp; const float *p;
    CuIn(CUDA_Context *cx, MT_Tensor *t) : c(cx), p(cu_src(cx, t, &tmp)) {}
    ~CuIn() { cu_tmp_free(c, &tmp); }
};

static inline unsigned cu_blocks(size_t n)
{
    size_t b = (n + CU_THREADS - 1) / CU_THREADS;
    if (b < 1) b = 1;
    if (b > (1u << 20)) b = 1u << 20;
    return (unsigned)b;
}
/* Tras encolar: error de lanzamiento -> libera la salida y devuelve NULL (el llamador usa el puente). */
static MT_Tensor *cu_check(MT_Tensor *Y, const char *k)
{
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { cu_err(e, k); mt_tensor_free(NULL, Y); return NULL; }
    return cu_launched(Y);
}
#define GRID_LOOP(i, n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)

/* ---- eltwise_binary: 0 a+b, 1 a-b, 2 a*b, 3 a/b, 4 sqrt(a), 5 a+bias[c], 6 relu(a), 7 b si a > 0 ---- */
__global__ void k_binary(size_t n, const float *a, const float *b, float *y, int op, size_t C)
{
    GRID_LOOP(i, n) {
        const float x = a[i];
        float v;
        switch (op) {
            case 0: v = x + b[i]; break;
            case 1: v = x - b[i]; break;
            case 2: v = x * b[i]; break;
            case 3: v = x / b[i]; break;
            case 4: v = sqrtf(x > 0.0f ? x : 0.0f); break;
            case 5: v = x + b[i % C]; break;
            case 6: v = x > 0.0f ? x : 0.0f; break;
            default: v = x > 0.0f ? b[i] : 0.0f; break;
        }
        y[i] = v;
    }
}
static MT_Tensor *cu_eltwise_binary(void *c, MT_Tensor *A, MT_Tensor *B, int op)
{
    if (!A || !B || op < 0 || op > 7 || A->ndims < 1 || A->ndims > 8) return NULL;
    const size_t nA = cu_numel(A), nB = cu_numel(B);
    const size_t C = (op == 5) ? (size_t)A->dims[A->ndims - 1] : 1;
    if (op == 5) { if (C == 0 || nB != C || nA % C) return NULL; }
    else if (nA != nB) return NULL;
    if (nA == 0) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A), b(cx, B);
    if (!a.p || !b.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, A->ndims, A->dims);
    if (!Y) return NULL;
    k_binary<<<cu_blocks(nA), CU_THREADS, 0, cx->stream>>>(nA, a.p, b.p, (float*)Y->dev_buf, op, C);
    return cu_check(Y, "k_binary");
}

/* ---- ew_bcast: broadcast NumPy, rango <= 8. 0 +, 1 -, 2 *, 3 /, 4 pow, 5 max, 6 min, 7 >, 8 <, 9 == ---- */
struct CuBcast { int nd; long long od[8], sa[8], sb[8]; };
__device__ __forceinline__ float cu_bin(float x, float z, int op)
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
__global__ void k_bcast(size_t n, const float *a, const float *b, float *y, int op, CuBcast s)
{
    GRID_LOOP(i, n) {
        size_t r = i, oa = 0, ob = 0;
        for (int k = s.nd - 1; k >= 0; --k) {
            const size_t ik = r % (size_t)s.od[k]; r /= (size_t)s.od[k];
            oa += ik * (size_t)s.sa[k]; ob += ik * (size_t)s.sb[k];
        }
        y[i] = cu_bin(a[oa], b[ob], op);
    }
}
static MT_Tensor *cu_ew_bcast(void *c, MT_Tensor *A, MT_Tensor *B, int op)
{
    if (!A || !B || op < 0 || op > 9) return NULL;
    if (A->ndims < 1 || B->ndims < 1 || A->ndims > 8 || B->ndims > 8) return NULL;
    CuBcast s; s.nd = A->ndims > B->ndims ? A->ndims : B->ndims;
    int64_t od[8];
    for (int k = 0; k < s.nd; ++k) {
        const int ia = k - (s.nd - A->ndims), ib = k - (s.nd - B->ndims);
        const int64_t da = ia >= 0 ? A->dims[ia] : 1, db = ib >= 0 ? B->dims[ib] : 1;
        if (da != db && da != 1 && db != 1) return NULL;
        od[k] = s.od[k] = da > db ? da : db;
    }
    long long ta = 1, tb = 1;
    for (int k = s.nd - 1; k >= 0; --k) {
        const int ia = k - (s.nd - A->ndims), ib = k - (s.nd - B->ndims);
        const int64_t da = ia >= 0 ? A->dims[ia] : 1, db = ib >= 0 ? B->dims[ib] : 1;
        s.sa[k] = (da == 1) ? 0 : ta; ta *= da;
        s.sb[k] = (db == 1) ? 0 : tb; tb *= db;
    }
    size_t nY = 1;
    for (int k = 0; k < s.nd; ++k) nY *= (size_t)od[k];
    if (nY == 0) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A), b(cx, B);
    if (!a.p || !b.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, s.nd, od);
    if (!Y) return NULL;
    k_bcast<<<cu_blocks(nY), CU_THREADS, 0, cx->stream>>>(nY, a.p, b.p, (float*)Y->dev_buf, op, s);
    return cu_check(Y, "k_bcast");
}

/* ---- ew_unary: 0 exp, 1 log (x >= 1e-9), 2 -x, 3 |x|, 4 sigmoid, 5 tanh (x en ±20), 6 relu, 7 sqrt (x >= 0),
 *      8 rsqrt, 9 x², 10 signo, 11 leaky (alpha), 12 GELU (aprox. tanh), 13 1/x ---- */
__global__ void k_unary(size_t n, const float *a, float *y, int op, float alpha)
{
    GRID_LOOP(i, n) {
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
}
static MT_Tensor *cu_ew_unary(void *c, MT_Tensor *A, int op, float alpha)
{
    if (!A || op < 0 || op > 14 || A->ndims < 1 || A->ndims > 8) return NULL;
    const size_t n = cu_numel(A);
    if (n == 0) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A);
    if (!a.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, A->ndims, A->dims);
    if (!Y) return NULL;
    k_unary<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, a.p, (float*)Y->dev_buf, op, alpha);
    return cu_check(Y, "k_unary");
}

/* ---- reduce: ejes de axes_mask; 0 sum, 1 mean, 2 max, 3 min. Un bloque por salida, acumulador double ---- */
struct CuRed { int nk, nr; long long kd[8], ks[8], rd[8], rs[8]; };
__device__ __forceinline__ double cu_red_op(double acc, double v, int op)
{
    if (op == 2) return v > acc ? v : acc;
    if (op == 3) return v < acc ? v : acc;
    return acc + v;
}
__global__ void k_reduce(size_t nout, size_t nred, const float *a, float *y, int op, CuRed s)
{
    __shared__ double sm[CU_THREADS];
    const double init = op == 2 ? -INFINITY : op == 3 ? INFINITY : 0.0;
    for (size_t o = blockIdx.x; o < nout; o += gridDim.x) {
        size_t base = 0, r = o;
        for (int k = s.nk - 1; k >= 0; --k) { base += (r % (size_t)s.kd[k]) * (size_t)s.ks[k]; r /= (size_t)s.kd[k]; }
        double acc = init;
        for (size_t j = threadIdx.x; j < nred; j += blockDim.x) {
            size_t off = base, q = j;
            for (int k = s.nr - 1; k >= 0; --k) { off += (q % (size_t)s.rd[k]) * (size_t)s.rs[k]; q /= (size_t)s.rd[k]; }
            acc = cu_red_op(acc, (double)a[off], op);
        }
        sm[threadIdx.x] = acc;
        __syncthreads();
        for (int h = blockDim.x / 2; h > 0; h >>= 1) {
            if ((int)threadIdx.x < h) sm[threadIdx.x] = cu_red_op(sm[threadIdx.x], sm[threadIdx.x + h], op);
            __syncthreads();
        }
        if (threadIdx.x == 0) y[o] = (float)(op == 1 ? sm[0] / (double)nred : sm[0]);
        __syncthreads();
    }
}
static MT_Tensor *cu_reduce(void *c, MT_Tensor *A, unsigned axes_mask, int op, int keepdims)
{
    if (!A || op < 0 || op > 3) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8 || (axes_mask >> nd) || !axes_mask) return NULL;
    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (!n) return NULL;
    CuRed s; s.nk = s.nr = 0;
    size_t nout = 1, nred = 1; int64_t od[8]; int ond = 0;
    for (int k = 0; k < nd; ++k) {
        if (axes_mask & (1u << k)) { s.rd[s.nr] = A->dims[k]; s.rs[s.nr++] = (long long)st[k]; nred *= (size_t)A->dims[k]; if (keepdims) od[ond++] = 1; }
        else                       { s.kd[s.nk] = A->dims[k]; s.ks[s.nk++] = (long long)st[k]; nout *= (size_t)A->dims[k]; od[ond++] = A->dims[k]; }
    }
    if (ond == 0) { od[0] = 1; ond = 1; }
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A);
    if (!a.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, ond, od);
    if (!Y) return NULL;
    const unsigned blocks = (unsigned)(nout < (1u << 20) ? nout : (1u << 20));
    k_reduce<<<blocks, CU_THREADS, 0, cx->stream>>>(nout, nred, a.p, (float*)Y->dev_buf, op, s);
    return cu_check(Y, "k_reduce");
}

/* ---- permute: Y.shape[k] = A.shape[perm[k]] ---- */
struct CuPerm { int nd; long long od[8], is[8]; };
__global__ void k_permute(size_t n, const float *a, float *y, CuPerm s)
{
    GRID_LOOP(i, n) {
        size_t r = i, off = 0;
        for (int k = s.nd - 1; k >= 0; --k) { off += (r % (size_t)s.od[k]) * (size_t)s.is[k]; r /= (size_t)s.od[k]; }
        y[i] = a[off];
    }
}
static MT_Tensor *cu_permute(void *c, MT_Tensor *A, const int *perm)
{
    if (!A || !perm) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8) return NULL;
    { int seen = 0; for (int k = 0; k < nd; ++k) { if (perm[k] < 0 || perm[k] >= nd || (seen & (1 << perm[k]))) return NULL; seen |= 1 << perm[k]; } }
    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (!n) return NULL;
    CuPerm s; s.nd = nd; int64_t od[8];
    for (int k = 0; k < nd; ++k) { od[k] = s.od[k] = A->dims[perm[k]]; s.is[k] = (long long)st[perm[k]]; }
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A);
    if (!a.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, nd, od);
    if (!Y) return NULL;
    k_permute<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, a.p, (float*)Y->dev_buf, s);
    return cu_check(Y, "k_permute");
}

/* ---- upsample2x: vecino más cercano x2 (NHWC); backward: suma de cada bloque 2x2 ---- */
__global__ void k_upsample2x(size_t n, const float *x, float *y, long long H, long long W, long long C,
                             long long OH, long long OW, int backward)
{
    GRID_LOOP(i, n) {
        const size_t k = i % C, p = i / C, ox = p % OW, q = p / OW, oy = q % OH, nn = q / OH;
        if (!backward) {
            y[i] = x[((nn * H + oy / 2) * W + ox / 2) * C + k];
        } else {
            const float *p0 = x + ((nn * H + 2 * oy) * W + 2 * ox) * C + k, *p1 = p0 + W * C;
            y[i] = p0[0] + p0[C] + p1[0] + p1[C];
        }
    }
}
static MT_Tensor *cu_upsample2x(void *c, MT_Tensor *A, int backward)
{
    if (!A || A->ndims != 4) return NULL;
    const int64_t N = A->dims[0], H = A->dims[1], W = A->dims[2], C = A->dims[3];
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    if (backward && ((H & 1) || (W & 1))) return NULL;
    const int64_t OH = backward ? H / 2 : H * 2, OW = backward ? W / 2 : W * 2;
    const int64_t od[4] = { N, OH, OW, C };
    const size_t n = (size_t)(N * OH * OW * C);
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A);
    if (!a.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, 4, od);
    if (!Y) return NULL;
    k_upsample2x<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, a.p, (float*)Y->dev_buf, H, W, C, OH, OW, backward);
    return cu_check(Y, "k_upsample2x");
}

/* ---- pad_crop2d: ventana desplazada con ceros (ZeroPadding2D, Cropping2D y sus adjuntos) ---- */
__global__ void k_pad_crop2d(size_t n, const float *x, float *y, long long H, long long W, long long C,
                             long long OH, long long OW, long long top, long long left)
{
    GRID_LOOP(i, n) {
        const long long c = (long long)(i % C); size_t r = i / C;
        const long long ox = (long long)(r % OW); r /= OW;
        const long long oy = (long long)(r % OH); const long long nn = (long long)(r / OH);
        const long long iy = oy + top, ix = ox + left;
        y[i] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? x[((nn * H + iy) * W + ix) * C + c] : 0.0f;
    }
}
static MT_Tensor *cu_pad_crop2d(void *c, MT_Tensor *X, int top, int left, int OH, int OW)
{
    if (!X || X->ndims != 4 || OH < 1 || OW < 1) return NULL;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3];
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X);
    if (!x.p) return NULL;
    const int64_t od[4] = { N, OH, OW, C };
    MT_Tensor *Y = cu_new_tensor(cx, 4, od);
    if (!Y) return NULL;
    const size_t n = (size_t)(N * OH * OW * C);
    k_pad_crop2d<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, x.p, (float*)Y->dev_buf, H, W, C, OH, OW, top, left);
    return cu_check(Y, "k_pad_crop2d");
}

/* ---- Canales (última dimensión) ---- */
__global__ void k_concat_ch(size_t n, const float *a, const float *b, float *y, size_t CA, size_t CB)
{
    GRID_LOOP(i, n) {
        const size_t C = CA + CB, p = i / C, k = i % C;
        y[i] = k < CA ? a[p * CA + k] : b[p * CB + (k - CA)];
    }
}
static MT_Tensor *cu_concat_ch(void *c, MT_Tensor *A, MT_Tensor *B)
{
    if (!A || !B || A->ndims != 4 || B->ndims != 4) return NULL;
    for (int k = 0; k < 3; ++k) if (A->dims[k] != B->dims[k]) return NULL;
    const size_t CA = (size_t)A->dims[3], CB = (size_t)B->dims[3], P = (size_t)(A->dims[0] * A->dims[1] * A->dims[2]);
    if (!P || !CA || !CB) return NULL;
    const int64_t od[4] = { A->dims[0], A->dims[1], A->dims[2], (int64_t)(CA + CB) };
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    CuIn a(cx, A), b(cx, B);
    if (!a.p || !b.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, 4, od);
    if (!Y) return NULL;
    const size_t n = P * (CA + CB);
    k_concat_ch<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, a.p, b.p, (float*)Y->dev_buf, CA, CB);
    return cu_check(Y, "k_concat_ch");
}

/* Suma por canal sobre todas las filas: X [..., C] -> [C]. Un bloque por canal, acumulador double. */
__global__ void k_sum_ch(size_t R, size_t C, const float *x, float *y)
{
    __shared__ double sm[CU_THREADS];
    for (size_t k = blockIdx.x; k < C; k += gridDim.x) {
        double acc = 0.0;
        for (size_t r = threadIdx.x; r < R; r += blockDim.x) acc += (double)x[r * C + k];
        sm[threadIdx.x] = acc;
        __syncthreads();
        for (int h = blockDim.x / 2; h > 0; h >>= 1) {
            if ((int)threadIdx.x < h) sm[threadIdx.x] += sm[threadIdx.x + h];
            __syncthreads();
        }
        if (threadIdx.x == 0) y[k] = (float)sm[0];
        __syncthreads();
    }
}
static MT_Tensor *cu_sum_ch(void *c, MT_Tensor *X)
{
    if (!X || X->ndims < 1) return NULL;
    const size_t n = cu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X);
    if (!x.p) return NULL;
    const int64_t od = (int64_t)C;
    MT_Tensor *Y = cu_new_tensor(cx, 1, &od);
    if (!Y) return NULL;
    const unsigned blocks = (unsigned)(C < (1u << 20) ? C : (1u << 20));
    k_sum_ch<<<blocks, CU_THREADS, 0, cx->stream>>>(n / C, C, x.p, (float*)Y->dev_buf);
    return cu_check(Y, "k_sum_ch");
}

__global__ void k_slice_ch(size_t n, const float *x, float *y, size_t C, size_t c0, size_t Cs)
{
    GRID_LOOP(i, n) y[i] = x[(i / Cs) * C + c0 + i % Cs];
}
static MT_Tensor *cu_slice_ch(void *c, MT_Tensor *X, int c0, int Cs)
{
    if (!X || X->ndims < 1 || c0 < 0 || Cs <= 0) return NULL;
    const size_t C = (size_t)X->dims[X->ndims - 1];
    if ((size_t)(c0 + Cs) > C) return NULL;
    const size_t R = cu_numel(X) / C;
    if (!R) return NULL;
    int64_t od[8];
    for (int k = 0; k < X->ndims; ++k) od[k] = X->dims[k];
    od[X->ndims - 1] = Cs;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X);
    if (!x.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, X->ndims, od);
    if (!Y) return NULL;
    const size_t n = R * (size_t)Cs;
    k_slice_ch<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, x.p, (float*)Y->dev_buf, C, (size_t)c0, (size_t)Cs);
    return cu_check(Y, "k_slice_ch");
}

__global__ void k_affine_ch(size_t n, const float *x, const float *s, const float *b, float *y, size_t C)
{
    GRID_LOOP(i, n) { const size_t k = i % C; y[i] = x[i] * s[k] + b[k]; }
}
static MT_Tensor *cu_affine_ch(void *c, MT_Tensor *X, MT_Tensor *S, MT_Tensor *Bv)
{
    if (!X || !S || !Bv || X->ndims < 1) return NULL;
    const size_t C = (size_t)X->dims[X->ndims - 1], n = cu_numel(X);
    if (!C || !n || cu_numel(S) != C || cu_numel(Bv) != C) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), s(cx, S), b(cx, Bv);
    if (!x.p || !s.p || !b.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, X->ndims, X->dims);
    if (!Y) return NULL;
    k_affine_ch<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, x.p, s.p, b.p, (float*)Y->dev_buf, C);
    return cu_check(Y, "k_affine_ch");
}

/* ---- Dropout invertido: el mismo hash PCG de 32 bits que Metal, CPU y AI::Telar::Backward::dropout_keep ---- */
__host__ __device__ __forceinline__ uint32_t cu_pcg(uint32_t v)
{
    const uint32_t st = v * 747796405u + 2891336453u;
    const uint32_t w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}
__global__ void k_dropout(size_t n, const float *x, float *y, float p, float scale, uint32_t hs)
{
    GRID_LOOP(i, n) {
        const float u = (float)(cu_pcg((uint32_t)i ^ hs) >> 8) * (1.0f / 16777216.0f);
        y[i] = (u >= p) ? x[i] * scale : 0.0f;
    }
}
static MT_Tensor *cu_dropout(void *c, MT_Tensor *X, float p, uint32_t seed)
{
    if (!X || X->ndims < 1 || !(p >= 0.0f && p < 1.0f)) return NULL;
    const size_t n = cu_numel(X);
    if (!n || n > 0xFFFFFFFFu) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X);
    if (!x.p) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, X->ndims, X->dims);
    if (!Y) return NULL;
    k_dropout<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, x.p, (float*)Y->dev_buf, p, 1.0f / (1.0f - p), cu_pcg(seed));
    return cu_check(Y, "k_dropout");
}

/* ============================================================================
 * Kernels (C3): embedding, normalizaciones, softmax, pérdidas y optimizadores. Misma semántica y validación que
 * cpu_impl.c; sumas en double con árbol de orden fijo (reproducible). Filas largas (LayerNorm, estadísticas por canal
 * o por (n,c)): un bloque por fila; filas cortas (softmax, entropía cruzada, L2 por píxel): un hilo por fila, con las
 * mismas operaciones en el mismo orden que la CPU.
 * ============================================================================ */

/* Suma de un valor por hilo en todo el bloque (blockDim.x == CU_THREADS); todos los hilos reciben el total. */
__device__ double cu_blk_sum(double v)
{
    __shared__ double sm[CU_THREADS];
    sm[threadIdx.x] = v;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) sm[threadIdx.x] += sm[threadIdx.x + h];
        __syncthreads();
    }
    const double r = sm[0];
    __syncthreads();
    return r;
}
/* Suma de G sumas parciales (double) en un bloque -> out[0] (float). */
__global__ void k_sum_partials(const double *part, int G, float *out)
{
    double s = 0.0;
    for (int i = threadIdx.x; i < G; i += blockDim.x) s += part[i];
    s = cu_blk_sum(s);
    if (threadIdx.x == 0) out[0] = (float)s;
}
#define CU_PART_BLOCKS 256          /* bloques fijos de las sumas parciales: el orden de la suma no depende de n */

/* Memoria temporal en el dispositivo (liberada al salir del bloque, en orden del stream). */
struct CuScratch {
    CUDA_Context *c; void *p; size_t bytes;
    CuScratch(CUDA_Context *cx, size_t b) : c(cx), p(cu_alloc(cx, b)), bytes(b) {}
    ~CuScratch() { if (p) cu_free(c, p, bytes); }
};
/* Copia de un arreglo del host (índices, etc.) a memoria temporal del dispositivo. */
struct CuHostArr : CuScratch {
    CuHostArr(CUDA_Context *cx, const void *h, size_t b) : CuScratch(cx, b)
    { if (p && b && CU(cudaMemcpyAsync(p, h, b, cudaMemcpyHostToDevice, cx->stream))) { cu_free(c, p, bytes); p = NULL; } }
};
/* Varias salidas de una operación: si el lanzamiento falló, se liberan todas. Un solo envío al dispositivo. */
static int cu_check_n(MT_Tensor **Y, int k, const char *what)
{
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { cu_err(e, what); for (int i = 0; i < k; ++i) { mt_tensor_free(NULL, Y[i]); Y[i] = NULL; } return 0; }
    for (int i = 0; i < k; ++i) Y[i]->pending = CU_PEND_DEVICE;
    g_mf_n_commit++;
    return 1;
}
static void cu_free_n(MT_Tensor **Y, int k) { for (int i = 0; i < k; ++i) mt_tensor_free(NULL, Y[i]); }

/* ---- Embedding ---- */
__global__ void k_gather_rows(size_t n, size_t D, const float *t, const int *idx, float *y)
{
    GRID_LOOP(i, n * D) y[i] = t[(size_t)idx[i / D] * D + i % D];
}
static MT_Tensor *cu_gather_rows(void *c, MT_Tensor *Tb, const int *idx, size_t n)
{
    if (!Tb || !idx || !n || Tb->ndims != 2) return NULL;
    const size_t V = (size_t)Tb->dims[0], D = (size_t)Tb->dims[1];
    for (size_t i = 0; i < n; ++i) if (idx[i] < 0 || (size_t)idx[i] >= V) return NULL;
    if (!D) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : Tb->ctx);
    CuIn t(cx, Tb);
    CuHostArr ix(cx, idx, n * sizeof(int));
    if (!t.p || !ix.p) return NULL;
    const int64_t od[2] = { (int64_t)n, (int64_t)D };
    MT_Tensor *Y = cu_new_tensor(cx, 2, od);
    if (!Y) return NULL;
    k_gather_rows<<<cu_blocks(n * D), CU_THREADS, 0, cx->stream>>>(n, D, t.p, (const int*)ix.p, (float*)Y->dev_buf);
    return cu_check(Y, "k_gather_rows");
}
/* dT[v] = Σ_{j = off[v]}^{off[v+1]-1} G[pos[j]], en float y en el orden de j (como la CPU). */
__global__ void k_scatter_rows(size_t V, size_t D, const float *g, const int *off, const int *pos, float *y)
{
    GRID_LOOP(i, V * D) {
        const size_t v = i / D, d = i % D;
        float s = 0.0f;
        for (int j = off[v]; j < off[v + 1]; ++j) s += g[(size_t)pos[j] * D + d];
        y[i] = s;
    }
}
static MT_Tensor *cu_scatter_rows(void *c, MT_Tensor *G, const int *off, const int *pos, size_t V)
{
    if (!G || !off || !pos || !V || G->ndims != 2) return NULL;
    const size_t n = (size_t)G->dims[0], D = (size_t)G->dims[1];
    if ((size_t)off[V] != n || !D) return NULL;
    for (size_t v = 0; v < V; ++v) {
        if (off[v] < 0 || off[v] > off[v + 1]) return NULL;
        for (int j = off[v]; j < off[v + 1]; ++j) if (pos[j] < 0 || (size_t)pos[j] >= n) return NULL;
    }
    CUDA_Context *cx = cu_ctx(c ? c : G->ctx);
    CuIn g(cx, G);
    CuHostArr o(cx, off, (V + 1) * sizeof(int)), p(cx, pos, (n ? n : 1) * sizeof(int));
    if (!g.p || !o.p || !p.p) return NULL;
    const int64_t od[2] = { (int64_t)V, (int64_t)D };
    MT_Tensor *Y = cu_new_tensor(cx, 2, od);
    if (!Y) return NULL;
    k_scatter_rows<<<cu_blocks(V * D), CU_THREADS, 0, cx->stream>>>(V, D, g.p, (const int*)o.p, (const int*)p.p, (float*)Y->dev_buf);
    return cu_check(Y, "k_scatter_rows");
}

/* ---- LayerNorm sobre el último eje (un bloque por fila) ---- */
__global__ void k_ln_fwd(size_t rows, size_t D, const float *x, const float *g, const float *b, float eps,
                         float *y, float *mu, float *rs)
{
    for (size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const float *xr = x + r * D; float *yr = y + r * D;
        double s = 0.0;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) s += xr[j];
        const double m = cu_blk_sum(s) / (double)D;
        double q = 0.0;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) { const double d = xr[j] - m; q += d * d; }
        const double ri = 1.0 / sqrt(cu_blk_sum(q) / (double)D + eps);
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) { const float h = (float)((xr[j] - m) * ri); yr[j] = g ? h * g[j] + b[j] : h; }
        if (threadIdx.x == 0) { mu[r] = (float)m; rs[r] = (float)ri; }
    }
}
static int cu_layernorm_fwd(void *c, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, MT_Tensor **Yo, MT_Tensor **Mo, MT_Tensor **Ro)
{
    if (!X || X->ndims < 1 || X->ndims > 8 || !Yo || !Mo || !Ro) return 0;
    if ((G && !B) || (!G && B)) return 0;
    const size_t D = (size_t)X->dims[X->ndims - 1], n = cu_numel(X);
    if (!D || !n) return 0;
    if (G && (G->ndims != 1 || (size_t)G->dims[0] != D || B->ndims != 1 || (size_t)B->dims[0] != D)) return 0;
    const int64_t rows = (int64_t)(n / D);
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), g(cx, G), b(cx, B);
    if (!x.p || (G && (!g.p || !b.p))) return 0;
    MT_Tensor *Y[3] = { cu_new_tensor(cx, X->ndims, X->dims), cu_new_tensor(cx, 1, &rows), cu_new_tensor(cx, 1, &rows) };
    if (!Y[0] || !Y[1] || !Y[2]) { cu_free_n(Y, 3); return 0; }
    const unsigned blocks = (unsigned)(rows < (1 << 20) ? rows : (1 << 20));
    k_ln_fwd<<<blocks, CU_THREADS, 0, cx->stream>>>((size_t)rows, D, x.p, G ? g.p : NULL, G ? b.p : NULL, eps,
        (float*)Y[0]->dev_buf, (float*)Y[1]->dev_buf, (float*)Y[2]->dev_buf);
    if (!cu_check_n(Y, 3, "k_ln_fwd")) return 0;
    *Yo = Y[0]; *Mo = Y[1]; *Ro = Y[2];
    return 1;
}
__global__ void k_ln_bwd(size_t rows, size_t D, const float *x, const float *dy, const float *g, const float *mu,
                         const float *rs, float *dx)
{
    for (size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const float *xr = x + r * D, *gr = dy + r * D; float *o = dx + r * D;
        const double m = mu[r], ri = rs[r];
        double a = 0.0, b = 0.0;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
            const double gh = g ? (double)gr[j] * g[j] : gr[j], h = (xr[j] - m) * ri;
            a += gh; b += gh * h;
        }
        const double ma = cu_blk_sum(a) / (double)D, mb = cu_blk_sum(b) / (double)D;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
            const double gh = g ? (double)gr[j] * g[j] : gr[j], h = (xr[j] - m) * ri;
            o[j] = (float)(ri * (gh - ma - h * mb));
        }
    }
}
static MT_Tensor *cu_layernorm_bwd(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *M, MT_Tensor *R)
{
    if (!X || !dY || !M || !R || X->ndims < 1 || X->ndims > 8) return NULL;
    const size_t D = (size_t)X->dims[X->ndims - 1], n = cu_numel(X);
    if (!D || n != cu_numel(dY)) return NULL;
    const size_t rows = n / D;
    if (cu_numel(M) != rows || cu_numel(R) != rows) return NULL;
    if (G && cu_numel(G) != D) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), dy(cx, dY), g(cx, G), mu(cx, M), rs(cx, R);
    if (!x.p || !dy.p || !mu.p || !rs.p || (G && !g.p)) return NULL;
    MT_Tensor *DX = cu_new_tensor(cx, X->ndims, X->dims);
    if (!DX) return NULL;
    const unsigned blocks = (unsigned)(rows < (1u << 20) ? rows : (1u << 20));
    k_ln_bwd<<<blocks, CU_THREADS, 0, cx->stream>>>(rows, D, x.p, dy.p, G ? g.p : NULL, mu.p, rs.p, (float*)DX->dev_buf);
    return cu_check(DX, "k_ln_bwd");
}

/* ---- LSTM / GRU fusionadas (2026-12-11): un kernel por paso en el forward y dos en el backward, todos en el mismo
 * stream (se ejecutan en orden). Mismo contrato y cache que cpu_impl.c y metal_impl.mm. ---- */
struct RnnP { unsigned N, L, H, t, tp, cell, first, begin, seq; };
__device__ __forceinline__ float rnn_sigf(float v) { return 1.0f / (1.0f + expf(-v)); }
__global__ void k_rnn_fwd_step(RnnP p, const float *Xp, const float *U, const float *Bh, float *Hs, float *Ca)
{
    const size_t NH = (size_t)p.N * p.H;
    GRID_LOOP(i, NH) {
        const unsigned H = p.H, n = (unsigned)(i / H), j = (unsigned)(i % H), G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        const float *hp = Hs + ((size_t)n * p.L + p.tp) * H;
        float z[4];
        for (unsigned g = 0; g < G; ++g) z[g] = p.cell == 1 ? Bh[g * H + j] : 0.0f;
        if (!p.first)
            for (unsigned k = 0; k < H; ++k) { const float hk = hp[k]; const float *ur = U + (size_t)k * GH + j;
                                               for (unsigned g = 0; g < G; ++g) z[g] += hk * ur[g * H]; }
        const float *xt = Xp + ((size_t)n * p.L + p.t) * GH;
        float *ca = Ca + ((size_t)n * p.L + p.t) * CW;
        const float hprev = p.first ? 0.0f : hp[j];
        ca[(G + 1) * H + j] = hprev;
        float hn;
        if (p.cell == 0) {
            const float ig = rnn_sigf(xt[j] + z[0]), f = rnn_sigf(xt[H + j] + z[1]),
                        g = tanhf(xt[2 * H + j] + z[2]), o = rnn_sigf(xt[3 * H + j] + z[3]);
            const float cp = p.first ? 0.0f : Ca[((size_t)n * p.L + p.tp) * CW + 4 * H + j];
            const float cn = f * cp + ig * g;
            ca[j] = ig; ca[H + j] = f; ca[2 * H + j] = g; ca[3 * H + j] = o; ca[4 * H + j] = cn;
            hn = o * tanhf(cn);
        } else {
            const float zg = rnn_sigf(xt[j] + z[0]), r = rnn_sigf(xt[H + j] + z[1]), hrh = z[2];
            const float hh = tanhf(xt[2 * H + j] + r * hrh);
            ca[j] = zg; ca[H + j] = r; ca[2 * H + j] = hh; ca[3 * H + j] = hrh;
            hn = hh + zg * (hprev - hh);
        }
        Hs[((size_t)n * p.L + p.t) * H + j] = hn;
    }
}
__global__ void k_rnn_bwd_gates(RnnP p, const float *dH, const float *Ca, float *dX, float *dZ, const float *dhn, float *dcn, float *dhc)
{
    const size_t NH = (size_t)p.N * p.H;
    GRID_LOOP(i, NH) {
        const unsigned H = p.H, n = (unsigned)(i / H), j = (unsigned)(i % H), G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        float dh = p.first ? 0.0f : dhn[i];
        if (p.seq) dh += dH[((size_t)n * p.L + p.t) * H + j];
        else if (p.first) dh += dH[(size_t)n * H + j];
        dhc[i] = dh;
        const float *ca = Ca + ((size_t)n * p.L + p.t) * CW;
        float *dx = dX + ((size_t)n * p.L + p.t) * GH, *dz = dZ + ((size_t)n * p.L + p.t) * GH;
        if (p.cell == 0) {
            const float ig = ca[j], f = ca[H + j], g = ca[2 * H + j], o = ca[3 * H + j], cn = ca[4 * H + j];
            const float cp = p.begin ? 0.0f : Ca[((size_t)n * p.L + p.tp) * CW + 4 * H + j];
            const float th = tanhf(cn);
            const float dc = dh * o * (1.0f - th * th) + (p.first ? 0.0f : dcn[i]);
            dcn[i] = dc * f;
            dx[j] = dz[j] = dc * g * ig * (1.0f - ig);
            dx[H + j] = dz[H + j] = dc * cp * f * (1.0f - f);
            dx[2 * H + j] = dz[2 * H + j] = dc * ig * (1.0f - g * g);
            dx[3 * H + j] = dz[3 * H + j] = dh * th * o * (1.0f - o);
        } else {
            const float zg = ca[j], r = ca[H + j], hh = ca[2 * H + j], hrh = ca[3 * H + j], hp = ca[4 * H + j];
            const float daz = dh * (hp - hh) * zg * (1.0f - zg);
            const float dahh = dh * (1.0f - zg) * (1.0f - hh * hh);
            const float dar = dahh * hrh * r * (1.0f - r);
            dx[j] = dz[j] = daz; dx[H + j] = dz[H + j] = dar;
            dx[2 * H + j] = dahh; dz[2 * H + j] = dahh * r;
        }
    }
}
__global__ void k_rnn_bwd_dh(RnnP p, const float *dZ, const float *U, const float *Ca, const float *dhc, float *dhn)
{
    const size_t NH = (size_t)p.N * p.H;
    GRID_LOOP(i, NH) {
        const unsigned H = p.H, n = (unsigned)(i / H), k = (unsigned)(i % H), G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        const float *dz = dZ + ((size_t)n * p.L + p.t) * GH, *ur = U + (size_t)k * GH;
        float s = 0.0f;
        for (unsigned g = 0; g < GH; ++g) s += dz[g] * ur[g];
        if (p.cell == 1) s += dhc[i] * Ca[((size_t)n * p.L + p.t) * CW + k];
        dhn[i] = s;
    }
}
static int cu_rnn_seq_fwd(void *c, MT_Tensor *Xp, MT_Tensor *U, MT_Tensor *Bh, int cell, int reverse, int N, int L, int H,
                          MT_Tensor **Hs_out, MT_Tensor **Ca_out)
{
    if (!Xp || !U || !Hs_out || !Ca_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const size_t G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
    if (cu_numel(Xp) != (size_t)N * L * GH || cu_numel(U) != (size_t)H * GH) return 0;
    if (cell == 1 && (!Bh || cu_numel(Bh) != GH)) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : Xp->ctx);
    CuIn x(cx, Xp), u(cx, U), b(cx, cell == 1 ? Bh : NULL);
    if (!x.p || !u.p || (cell == 1 && !b.p)) return 0;
    const int64_t dh[4] = { N, 1, L, H }, dc[4] = { N, 1, L, (int64_t)CW };
    MT_Tensor *Y[2] = { cu_new_tensor(cx, 4, dh), cu_new_tensor(cx, 4, dc) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    const unsigned blocks = cu_blocks((size_t)N * H);
    for (int k = 0; k < L; ++k) {
        const int t = reverse ? L - 1 - k : k, tp = reverse ? t + 1 : t - 1;
        RnnP p = { (unsigned)N, (unsigned)L, (unsigned)H, (unsigned)t, (unsigned)(k ? tp : t), (unsigned)cell, k == 0 ? 1u : 0u, 0u, 0u };
        k_rnn_fwd_step<<<blocks, CU_THREADS, 0, cx->stream>>>(p, x.p, u.p, cell == 1 ? b.p : NULL, (float*)Y[0]->dev_buf, (float*)Y[1]->dev_buf);
    }
    if (!cu_check_n(Y, 2, "k_rnn_fwd_step")) return 0;
    *Hs_out = Y[0]; *Ca_out = Y[1];
    return 1;
}
static int cu_rnn_seq_bwd(void *c, MT_Tensor *dH, MT_Tensor *Ca, MT_Tensor *U, int cell, int reverse, int N, int L, int H,
                          MT_Tensor **dX_out, MT_Tensor **dZ_out)
{
    if (!dH || !Ca || !U || !dX_out || !dZ_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const size_t G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H, nd = cu_numel(dH);
    const int seq = nd == (size_t)N * L * H;
    if ((!seq && nd != (size_t)N * H) || cu_numel(Ca) != (size_t)N * L * CW || cu_numel(U) != (size_t)H * GH) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : Ca->ctx);
    CuIn d(cx, dH), ca(cx, Ca), u(cx, U);
    const size_t nh = (size_t)N * H * sizeof(float);
    CuScratch hn(cx, nh), cn(cx, nh), hc(cx, nh);
    if (!d.p || !ca.p || !u.p || !hn.p || !cn.p || !hc.p) return 0;
    const int64_t dd[4] = { N, 1, L, (int64_t)GH };
    MT_Tensor *Y[2] = { cu_new_tensor(cx, 4, dd), cu_new_tensor(cx, 4, dd) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    float *dX = (float*)Y[0]->dev_buf, *dZ = (float*)Y[1]->dev_buf;
    const unsigned blocks = cu_blocks((size_t)N * H);
    for (int k = L - 1; k >= 0; --k) {
        const int t = reverse ? L - 1 - k : k, tp = reverse ? t + 1 : t - 1;
        RnnP p = { (unsigned)N, (unsigned)L, (unsigned)H, (unsigned)t, (unsigned)(k ? tp : t), (unsigned)cell,
                   k == L - 1 ? 1u : 0u, k == 0 ? 1u : 0u, (unsigned)seq };
        k_rnn_bwd_gates<<<blocks, CU_THREADS, 0, cx->stream>>>(p, d.p, ca.p, dX, dZ, (const float*)hn.p, (float*)cn.p, (float*)hc.p);
        if (k == 0) break;                                   /* el dh del paso anterior al primero no se usa */
        k_rnn_bwd_dh<<<blocks, CU_THREADS, 0, cx->stream>>>(p, dZ, u.p, ca.p, (const float*)hc.p, (float*)hn.p);
    }
    if (!cu_check_n(Y, 2, "k_rnn_bwd")) return 0;
    *dX_out = Y[0]; *dZ_out = Y[1];
    return 1;
}

/* ---- InstanceNorm (NHWC): un bloque por (n,c), sobre los M = H·W píxeles ---- */
__global__ void k_in_fwd(size_t NC, size_t C, size_t M, const float *x, const float *g, const float *b, float eps, float *y)
{
    for (size_t nc = blockIdx.x; nc < NC; nc += gridDim.x) {
        const size_t n = nc / C, ch = nc % C, off = n * M * C + ch;
        double s = 0.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) s += x[off + k * C];
        const double mean = cu_blk_sum(s) / (double)M;
        double v = 0.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) { const double d = x[off + k * C] - mean; v += d * d; }
        const double inv = 1.0 / sqrt(cu_blk_sum(v) / (double)M + eps);
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) {
            const size_t i = off + k * C;
            const float z = (float)((x[i] - mean) * inv);
            y[i] = g ? z * g[ch] + b[ch] : z;
        }
    }
}
static MT_Tensor *cu_instance_norm(void *c, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps, int use_affine)
{
    if (!X || X->ndims != 4) return NULL;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3], M = H * W;
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return NULL;
    if (use_affine && (!G || !B || cu_numel(G) != (size_t)C || cu_numel(B) != (size_t)C)) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), g(cx, use_affine ? G : NULL), b(cx, use_affine ? B : NULL);
    if (!x.p || (use_affine && (!g.p || !b.p))) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, 4, X->dims);
    if (!Y) return NULL;
    const size_t NC = (size_t)(N * C);
    k_in_fwd<<<(unsigned)(NC < (1u << 20) ? NC : (1u << 20)), CU_THREADS, 0, cx->stream>>>(NC, (size_t)C, (size_t)M, x.p,
        use_affine ? g.p : NULL, use_affine ? b.p : NULL, eps, (float*)Y->dev_buf);
    return cu_check(Y, "k_in_fwd");
}
/* backward: por (n,c) mean, inv, s1 = Σg, s2 = Σg·x̂ y dx; st guarda s1, s2 (double) para dγ y dβ. */
__global__ void k_in_bwd(size_t NC, size_t C, size_t M, const float *x, const float *dy, const float *g, const float *ym,
                         float eps, float *dx, double *st)
{
    for (size_t nc = blockIdx.x; nc < NC; nc += gridDim.x) {
        const size_t n = nc / C, ch = nc % C, off = n * M * C + ch;
        double s = 0.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) s += x[off + k * C];
        const double mean = cu_blk_sum(s) / (double)M;
        double v = 0.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) { const double d = x[off + k * C] - mean; v += d * d; }
        const double inv = 1.0 / sqrt(cu_blk_sum(v) / (double)M + eps);
        double s1 = 0.0, s2 = 0.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) {
            const size_t i = off + k * C;
            const double gg = (ym && ym[i] <= 0.0f) ? 0.0 : dy[i];
            s1 += gg; s2 += gg * (x[i] - mean) * inv;
        }
        s1 = cu_blk_sum(s1); s2 = cu_blk_sum(s2);
        const double gm = g ? g[ch] : 1.0;
        for (size_t k = threadIdx.x; k < M; k += blockDim.x) {
            const size_t i = off + k * C;
            const double xh = (x[i] - mean) * inv, gg = (ym && ym[i] <= 0.0f) ? 0.0 : dy[i];
            dx[i] = (float)(gm * inv * (gg - s1 / (double)M - xh * s2 / (double)M));
        }
        if (threadIdx.x == 0) { st[2 * nc] = s1; st[2 * nc + 1] = s2; }
    }
}
__global__ void k_in_bwd_gb(size_t N, size_t C, const double *st, float *dg, float *db)
{
    GRID_LOOP(ch, C) {
        double a = 0.0, b = 0.0;
        for (size_t n = 0; n < N; ++n) { a += st[2 * (n * C + ch) + 1]; b += st[2 * (n * C + ch)]; }
        dg[ch] = (float)a; db[ch] = (float)b;
    }
}
static int cu_instance_norm_bwd(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *Ym, float eps, MT_Tensor **dXo, MT_Tensor **dGo, MT_Tensor **dBo)
{
    if (!X || !dY || X->ndims != 4 || dY->ndims != 4 || !dXo || !dGo || !dBo) return 0;
    for (int k = 0; k < 4; ++k) if (X->dims[k] != dY->dims[k]) return 0;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], C = X->dims[3], M = H * W;
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
    if (Ym) { if (Ym->ndims != 4) return 0; for (int k = 0; k < 4; ++k) if (Ym->dims[k] != X->dims[k]) return 0; }
    if (G && cu_numel(G) != (size_t)C) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), dy(cx, dY), g(cx, G), ym(cx, Ym);
    const size_t NC = (size_t)(N * C);
    CuScratch st(cx, 2 * NC * sizeof(double));
    if (!x.p || !dy.p || (G && !g.p) || (Ym && !ym.p) || !st.p) return 0;
    const int64_t cd = C;
    MT_Tensor *Y[3] = { cu_new_tensor(cx, 4, X->dims), cu_new_tensor(cx, 1, &cd), cu_new_tensor(cx, 1, &cd) };
    if (!Y[0] || !Y[1] || !Y[2]) { cu_free_n(Y, 3); return 0; }
    k_in_bwd<<<(unsigned)(NC < (1u << 20) ? NC : (1u << 20)), CU_THREADS, 0, cx->stream>>>(NC, (size_t)C, (size_t)M, x.p, dy.p,
        G ? g.p : NULL, Ym ? ym.p : NULL, eps, (float*)Y[0]->dev_buf, (double*)st.p);
    k_in_bwd_gb<<<cu_blocks((size_t)C), CU_THREADS, 0, cx->stream>>>((size_t)N, (size_t)C, (const double*)st.p,
        (float*)Y[1]->dev_buf, (float*)Y[2]->dev_buf);
    if (!cu_check_n(Y, 3, "k_in_bwd")) return 0;
    *dXo = Y[0]; *dGo = Y[1]; *dBo = Y[2];
    return 1;
}

/* ---- L2 por píxel sobre los canales (un hilo por píxel): forward (g == NULL) y backward ---- */
__global__ void k_l2norm(size_t rows, size_t C, const float *x, const float *g, float eps, float *y)
{
    GRID_LOOP(r, rows) {
        const float *v = x + r * C; float *o = y + r * C;
        double s = eps; for (size_t k = 0; k < C; ++k) s += (double)v[k] * v[k];
        const double ir = 1.0 / sqrt(s);
        if (!g) { for (size_t k = 0; k < C; ++k) o[k] = (float)(v[k] * ir); continue; }
        const float *gr = g + r * C;
        double yg = 0.0; for (size_t k = 0; k < C; ++k) yg += v[k] * ir * gr[k];
        for (size_t k = 0; k < C; ++k) o[k] = (float)((gr[k] - v[k] * ir * yg) * ir);
    }
}
static MT_Tensor *cu_l2norm_ch(void *c, MT_Tensor *X, MT_Tensor *G, float eps)
{
    if (!X || X->ndims < 1) return NULL;
    const size_t n = cu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C) return NULL;
    if (G && cu_numel(G) != n) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), g(cx, G);
    if (!x.p || (G && !g.p)) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, X->ndims, X->dims);
    if (!Y) return NULL;
    k_l2norm<<<cu_blocks(n / C), CU_THREADS, 0, cx->stream>>>(n / C, C, x.p, G ? g.p : NULL, eps, (float*)Y->dev_buf);
    return cu_check(Y, "k_l2norm");
}

/* ---- BatchNorm de entrenamiento por canal (último eje) sobre las R filas ---- */
__global__ void k_bn_stats(size_t R, size_t C, const float *x, float eps, float *st)
{
    for (size_t k = blockIdx.x; k < C; k += gridDim.x) {
        double s = 0.0;
        for (size_t r = threadIdx.x; r < R; r += blockDim.x) s += x[r * C + k];
        const double mean = cu_blk_sum(s) / (double)R;
        double q = 0.0;
        for (size_t r = threadIdx.x; r < R; r += blockDim.x) { const double d = x[r * C + k] - mean; q += d * d; }
        const double var = cu_blk_sum(q) / (double)R;
        if (threadIdx.x == 0) { st[k] = (float)mean; st[C + k] = (float)var; st[2 * C + k] = (float)(1.0 / sqrt(var + eps)); }
    }
}
__global__ void k_bn_apply(size_t n, size_t C, const float *x, const float *st, const float *gm, const float *bt, int relu, float *y)
{
    GRID_LOOP(i, n) {
        const size_t k = i % C;
        float v = (x[i] - st[k]) * st[2 * C + k] * gm[k] + bt[k];
        if (relu && v < 0.0f) v = 0.0f;
        y[i] = v;
    }
}
static int cu_bn_fwd(void *c, MT_Tensor *X, MT_Tensor *Gm, MT_Tensor *Bt, float eps, int relu, MT_Tensor **Yo, MT_Tensor **Sto)
{
    if (!X || !Gm || !Bt || X->ndims < 1 || !Yo || !Sto) return 0;
    const size_t n = cu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || cu_numel(Gm) != C || cu_numel(Bt) != C) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), g(cx, Gm), b(cx, Bt);
    if (!x.p || !g.p || !b.p) return 0;
    const int64_t sd = 3 * (int64_t)C;
    MT_Tensor *Y[2] = { cu_new_tensor(cx, X->ndims, X->dims), cu_new_tensor(cx, 1, &sd) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    k_bn_stats<<<(unsigned)(C < (1u << 20) ? C : (1u << 20)), CU_THREADS, 0, cx->stream>>>(n / C, C, x.p, eps, (float*)Y[1]->dev_buf);
    k_bn_apply<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, C, x.p, (const float*)Y[1]->dev_buf, g.p, b.p, relu, (float*)Y[0]->dev_buf);
    if (!cu_check_n(Y, 2, "k_bn_fwd")) return 0;
    *Yo = Y[0]; *Sto = Y[1];
    return 1;
}
/* backward: acc[k] = dγ = Σ g·x̂, acc[C+k] = dβ = Σ g (double, también para dx). */
__global__ void k_bn_bwd_red(size_t R, size_t C, const float *x, const float *dy, const float *st, const float *yr,
                             double *acc, float *dg, float *db)
{
    for (size_t k = blockIdx.x; k < C; k += gridDim.x) {
        double a = 0.0, b = 0.0;
        for (size_t r = threadIdx.x; r < R; r += blockDim.x) {
            const size_t i = r * C + k;
            const double g = (yr && yr[i] <= 0.0f) ? 0.0 : dy[i];
            a += g * (x[i] - st[k]) * st[2 * C + k];
            b += g;
        }
        a = cu_blk_sum(a); b = cu_blk_sum(b);
        if (threadIdx.x == 0) { acc[k] = a; acc[C + k] = b; dg[k] = (float)a; db[k] = (float)b; }
    }
}
__global__ void k_bn_bwd_dx(size_t n, size_t C, double iR, const float *x, const float *dy, const float *gm, const float *st,
                            const float *yr, const double *acc, float *dx)
{
    GRID_LOOP(i, n) {
        const size_t k = i % C;
        const double g = (yr && yr[i] <= 0.0f) ? 0.0 : dy[i];
        const double is = st[2 * C + k], xh = (x[i] - st[k]) * is;
        dx[i] = (float)(gm[k] * is * (g - acc[C + k] * iR - xh * acc[k] * iR));
    }
}
static int cu_bn_bwd(void *c, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *Gm, MT_Tensor *St, MT_Tensor *Yr, MT_Tensor **dXo, MT_Tensor **dGo, MT_Tensor **dBo)
{
    if (!X || !dY || !Gm || !St || X->ndims < 1 || !dXo || !dGo || !dBo) return 0;
    const size_t n = cu_numel(X), C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || cu_numel(dY) != n || cu_numel(Gm) != C || cu_numel(St) < 3 * C) return 0;
    if (Yr && cu_numel(Yr) != n) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), dy(cx, dY), g(cx, Gm), st(cx, St), yr(cx, Yr);
    CuScratch acc(cx, 2 * C * sizeof(double));
    if (!x.p || !dy.p || !g.p || !st.p || (Yr && !yr.p) || !acc.p) return 0;
    const int64_t cd = (int64_t)C;
    MT_Tensor *Y[3] = { cu_new_tensor(cx, X->ndims, X->dims), cu_new_tensor(cx, 1, &cd), cu_new_tensor(cx, 1, &cd) };
    if (!Y[0] || !Y[1] || !Y[2]) { cu_free_n(Y, 3); return 0; }
    const size_t R = n / C;
    k_bn_bwd_red<<<(unsigned)(C < (1u << 20) ? C : (1u << 20)), CU_THREADS, 0, cx->stream>>>(R, C, x.p, dy.p, st.p, Yr ? yr.p : NULL,
        (double*)acc.p, (float*)Y[1]->dev_buf, (float*)Y[2]->dev_buf);
    k_bn_bwd_dx<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, C, 1.0 / (double)R, x.p, dy.p, g.p, st.p, Yr ? yr.p : NULL,
        (const double*)acc.p, (float*)Y[0]->dev_buf);
    if (!cu_check_n(Y, 3, "k_bn_bwd")) return 0;
    *dXo = Y[0]; *dGo = Y[1]; *dBo = Y[2];
    return 1;
}

/* ---- softmax sobre el último eje (un hilo por fila; G != NULL: backward con X = Y del forward) ---- */
__global__ void k_softmax(size_t rows, size_t K, const float *x, const float *g, float *y)
{
    GRID_LOOP(r, rows) {
        const float *xr = x + r * K; float *yr = y + r * K;
        if (g) {
            const float *gr = g + r * K;
            float d = 0.0f; for (size_t k = 0; k < K; ++k) d += gr[k] * xr[k];
            for (size_t k = 0; k < K; ++k) yr[k] = xr[k] * (gr[k] - d);
            continue;
        }
        float m = -INFINITY; for (size_t k = 0; k < K; ++k) if (xr[k] > m) m = xr[k];
        float sum = 0.0f;    for (size_t k = 0; k < K; ++k) { const float e = expf(xr[k] - m); yr[k] = e; sum += e; }
        const float is = 1.0f / sum; for (size_t k = 0; k < K; ++k) yr[k] *= is;
    }
}
static MT_Tensor *cu_softmax(void *c, MT_Tensor *X, MT_Tensor *G)
{
    if (!X || X->ndims < 1) return NULL;
    const size_t K = (size_t)X->dims[X->ndims - 1], n = cu_numel(X);
    if (!K || !n) return NULL;
    if (G && cu_numel(G) != n) return NULL;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), g(cx, G);
    if (!x.p || (G && !g.p)) return NULL;
    MT_Tensor *Y = cu_new_tensor(cx, X->ndims, X->dims);
    if (!Y) return NULL;
    k_softmax<<<cu_blocks(n / K), CU_THREADS, 0, cx->stream>>>(n / K, K, x.p, G ? g.p : NULL, (float*)Y->dev_buf);
    return cu_check(Y, "k_softmax");
}

/* ---- Entropía cruzada sobre logits (un hilo por fila; misma aritmética que la CPU) ---- */
__global__ void k_softmax_ce(size_t R, size_t K, const float *Z, const float *T, const float *M, int sparse, float inv_den,
                             float *dZ, float *Pt)
{
    GRID_LOOP(r, R) {
        const float *z = Z + r * K; float *dz = dZ + r * K;
        const float w = M ? M[r] : 1.0f;
        float m = -INFINITY; size_t am = 0;
        for (size_t k = 0; k < K; ++k) if (z[k] > m) { m = z[k]; am = k; }
        float sum = 0.0f; for (size_t k = 0; k < K; ++k) sum += expf(z[k] - m);
        const float lse = m + logf(sum), is = 1.0f / sum;
        float ce = 0.0f, st = 0.0f; size_t cls = 0;
        if (sparse) {
            const float tv = T[r] > 0.0f ? T[r] : 0.0f;
            cls = (size_t)(tv + 0.5f); if (cls >= K) cls = K - 1;
            ce = lse - z[cls]; st = 1.0f;
        } else {
            const float *t = T + r * K; float tb = -INFINITY;
            for (size_t k = 0; k < K; ++k) { ce += t[k] * (lse - z[k]); st += t[k]; if (t[k] > tb) { tb = t[k]; cls = k; } }
        }
        const float sc = w * inv_den;
        for (size_t k = 0; k < K; ++k) {
            const float pk = expf(z[k] - m) * is;
            const float tk = sparse ? (k == cls ? 1.0f : 0.0f) : T[r * K + k];
            dz[k] = sc * (pk * st - tk);
        }
        Pt[2 * r]     = w * ce;
        Pt[2 * r + 1] = (am == cls) ? w : 0.0f;
    }
}
static int cu_softmax_ce(void *c, MT_Tensor *Z, MT_Tensor *Tg, MT_Tensor *M, int sparse, float inv_den, MT_Tensor **dZo, MT_Tensor **Po)
{
    if (!Z || !Tg || Z->ndims < 1 || !dZo || !Po) return 0;
    const size_t K = (size_t)Z->dims[Z->ndims - 1], n = cu_numel(Z);
    if (!K || !n) return 0;
    const size_t R = n / K;
    if (cu_numel(Tg) != (sparse ? R : n)) return 0;
    if (M && cu_numel(M) != R) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : Z->ctx);
    CuIn z(cx, Z), t(cx, Tg), m(cx, M);
    if (!z.p || !t.p || (M && !m.p)) return 0;
    const int64_t pd[2] = { (int64_t)R, 2 };
    MT_Tensor *Y[2] = { cu_new_tensor(cx, Z->ndims, Z->dims), cu_new_tensor(cx, 2, pd) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    k_softmax_ce<<<cu_blocks(R), CU_THREADS, 0, cx->stream>>>(R, K, z.p, t.p, M ? m.p : NULL, sparse, inv_den,
        (float*)Y[0]->dev_buf, (float*)Y[1]->dev_buf);
    if (!cu_check_n(Y, 2, "k_softmax_ce")) return 0;
    *dZo = Y[0]; *Po = Y[1];
    return 1;
}

/* ---- Pérdidas con máscara: P, T [N,H,W,C]; M [N,H,W,1]; part = tensor [1] con la suma ---- */
static int cu_loss_shapes(const MT_Tensor *P, const MT_Tensor *T, const MT_Tensor *M)
{
    if (!P || !T || !M) return 0;
    if (P->ndims != 4 || T->ndims != 4 || M->ndims != 4) return 0;
    for (int k = 0; k < 4; ++k) if (P->dims[k] != T->dims[k]) return 0;
    for (int k = 0; k < 3; ++k) if (P->dims[k] != M->dims[k]) return 0;
    return M->dims[3] == 1 && cu_numel(P) > 0;
}
/* mse_mask: dP = 2·m·(p - t)·inv_den; sumas parciales por bloque de Σ m·(p - t)². */
__global__ void k_mse_mask(size_t n, size_t C, const float *p, const float *t, const float *m, float inv_den, float *d, double *part)
{
    double s = 0.0;
    GRID_LOOP(i, n) {
        const float mm = m[i / C], e = p[i] - t[i];
        d[i] = 2.0f * mm * e * inv_den;
        s += (double)mm * e * e;
    }
    s = cu_blk_sum(s);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}
static int cu_mse_mask(void *c, MT_Tensor *P, MT_Tensor *Tg, MT_Tensor *M, float inv_den, MT_Tensor **dPo, MT_Tensor **Po)
{
    if (!dPo || !Po || !cu_loss_shapes(P, Tg, M)) return 0;
    const size_t C = (size_t)P->dims[3], n = cu_numel(P);
    CUDA_Context *cx = cu_ctx(c ? c : P->ctx);
    CuIn p(cx, P), t(cx, Tg), m(cx, M);
    CuScratch part(cx, CU_PART_BLOCKS * sizeof(double));
    if (!p.p || !t.p || !m.p || !part.p) return 0;
    const int64_t one = 1;
    MT_Tensor *Y[2] = { cu_new_tensor(cx, 4, P->dims), cu_new_tensor(cx, 1, &one) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    k_mse_mask<<<CU_PART_BLOCKS, CU_THREADS, 0, cx->stream>>>(n, C, p.p, t.p, m.p, inv_den, (float*)Y[0]->dev_buf, (double*)part.p);
    k_sum_partials<<<1, CU_THREADS, 0, cx->stream>>>((const double*)part.p, CU_PART_BLOCKS, (float*)Y[1]->dev_buf);
    if (!cu_check_n(Y, 2, "k_mse_mask")) return 0;
    *dPo = Y[0]; *Po = Y[1];
    return 1;
}
/* masked_loss (MSE enmascarado + β·diferencias espaciales). 1) sumas de la máscara s0, sx, sy; 2) denominadores
 * D0, Dx, Dy (float, como la CPU); 3) dP y sumas parciales de L; 4) L. */
__global__ void k_ml_mask(size_t NHW, size_t H, size_t W, const float *m, double *part)
{
    double s0 = 0.0, sx = 0.0, sy = 0.0;
    GRID_LOOP(pix, NHW) {
        const size_t x = pix % W, y = (pix / W) % H;
        const double v = m[pix];
        s0 += v; if (x + 1 < W) sx += v; if (y + 1 < H) sy += v;
    }
    s0 = cu_blk_sum(s0); sx = cu_blk_sum(sx); sy = cu_blk_sum(sy);
    if (threadIdx.x == 0) { part[3 * blockIdx.x] = s0; part[3 * blockIdx.x + 1] = sx; part[3 * blockIdx.x + 2] = sy; }
}
__global__ void k_ml_den(const double *part, int G, float Cf, float *den)
{
    double s0 = 0.0, sx = 0.0, sy = 0.0;
    for (int i = threadIdx.x; i < G; i += blockDim.x) { s0 += part[3 * i]; sx += part[3 * i + 1]; sy += part[3 * i + 2]; }
    s0 = cu_blk_sum(s0); sx = cu_blk_sum(sx); sy = cu_blk_sum(sy);
    if (threadIdx.x == 0) {
        den[0] = fmaxf(1.0f, Cf * (float)s0); den[1] = fmaxf(1.0f, Cf * (float)sx); den[2] = fmaxf(1.0f, Cf * (float)sy);
    }
}
__global__ void k_ml_grad(size_t n, size_t H, size_t W, size_t C, const float *pr, const float *tg, const float *m,
                          float beta, const float *den, float *dp, double *part)
{
    const float D0 = den[0], Dx = den[1], Dy = den[2];
    const size_t sxs = C, sys = W * C;
    double L = 0.0;
    GRID_LOOP(i, n) {
        const size_t pix = i / C, x = pix % W, y = (pix / W) % H;
        const float mi = m[pix];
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
    L = cu_blk_sum(L);
    if (threadIdx.x == 0) part[blockIdx.x] = L;
}
static int cu_masked_loss(void *c, MT_Tensor *P, MT_Tensor *Tg, MT_Tensor *M, float beta, MT_Tensor **dPo, MT_Tensor **Po)
{
    if (!dPo || !Po || !cu_loss_shapes(P, Tg, M)) return 0;
    const size_t N = (size_t)P->dims[0], H = (size_t)P->dims[1], W = (size_t)P->dims[2], C = (size_t)P->dims[3];
    const size_t n = N * H * W * C;
    CUDA_Context *cx = cu_ctx(c ? c : P->ctx);
    CuIn p(cx, P), t(cx, Tg), m(cx, M);
    CuScratch part(cx, 3 * CU_PART_BLOCKS * sizeof(double)), den(cx, 4 * sizeof(float));
    if (!p.p || !t.p || !m.p || !part.p || !den.p) return 0;
    const int64_t one = 1;
    MT_Tensor *Y[2] = { cu_new_tensor(cx, 4, P->dims), cu_new_tensor(cx, 1, &one) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    k_ml_mask<<<CU_PART_BLOCKS, CU_THREADS, 0, cx->stream>>>(N * H * W, H, W, m.p, (double*)part.p);
    k_ml_den<<<1, CU_THREADS, 0, cx->stream>>>((const double*)part.p, CU_PART_BLOCKS, (float)C, (float*)den.p);
    k_ml_grad<<<CU_PART_BLOCKS, CU_THREADS, 0, cx->stream>>>(n, H, W, C, p.p, t.p, m.p, beta, (const float*)den.p,
        (float*)Y[0]->dev_buf, (double*)part.p);
    k_sum_partials<<<1, CU_THREADS, 0, cx->stream>>>((const double*)part.p, CU_PART_BLOCKS, (float*)Y[1]->dev_buf);
    if (!cu_check_n(Y, 2, "k_masked_loss")) return 0;
    *dPo = Y[0]; *Po = Y[1];
    return 1;
}

/* ---- Optimizadores ---- */
/* Adam en el lugar (θ, m, v en el dispositivo; g puede estar en el host). */
__global__ void k_adam(size_t n, float *th, const float *g, float *m, float *v, float lr, float b1, float b2, float eps,
                       float c1, float c2, float wd)
{
    GRID_LOOP(i, n) {
        const float gi = g[i];
        const float mi = b1 * m[i] + (1.0f - b1) * gi;
        const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi; v[i] = vi;
        float t = th[i];
        t -= lr * wd * t;
        th[i] = t - lr * (mi * c1) / (sqrtf(vi * c2) + eps);
    }
}
static int cu_adam_step(void *c, MT_Tensor *Th, MT_Tensor *Gr, MT_Tensor *Mo, MT_Tensor *Vo, float lr, float b1, float b2,
                        float eps, float c1, float c2, float wd)
{
    if (!Th || !Gr || !Mo || !Vo) return 0;
    if (Th->storage != MT_STORAGE_DEVICE || Mo->storage != MT_STORAGE_DEVICE || Vo->storage != MT_STORAGE_DEVICE) return 0;
    if (!Th->dev_buf || !Mo->dev_buf || !Vo->dev_buf) return 0;
    const size_t n = cu_numel(Th);
    if (!n || n != cu_numel(Gr) || n != cu_numel(Mo) || n != cu_numel(Vo)) return 0;
    CUDA_Context *cx = cu_ctx(c ? c : Th->ctx);
    CuIn g(cx, Gr);
    if (!g.p) return 0;
    k_adam<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, (float*)Th->dev_buf, g.p, (float*)Mo->dev_buf, (float*)Vo->dev_buf,
        lr, b1, b2, eps, c1, c2, wd);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { cu_err(e, "k_adam"); return 0; }
    Th->pending = Mo->pending = Vo->pending = CU_PEND_DEVICE;      /* escritos en el lugar: el espejo queda atrasado */
    g_mf_n_commit++;
    return 1;
}
/* Paso fusionado de varios parámetros: mode 0 SGD (momento), 1 Adam (L2), 2 AdamW. Salidas nuevas Wo, Mo, Vo. */
__global__ void k_optim(size_t n, const float *w, const float *g, const float *m, const float *v, int mode, float lr,
                        float b1, float b2, float eps, float wd, float mom, float C1, float C2, float *wo, float *mo, float *vo)
{
    GRID_LOOP(i, n) {
        const float wi = w[i];
        float gi = g[i];
        if (mode != 2) gi += wd * wi;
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
        if (mode == 2) upd += lr * wd * wi;
        wo[i] = wi - upd;
    }
}
static int cu_optim_step_multi(void *c, int np, MT_Tensor **W, MT_Tensor **G, MT_Tensor **M, MT_Tensor **V, const float *c1,
                               const float *c2, int mode, float lr, float b1, float b2, float eps, float wd, float mom,
                               MT_Tensor **Wo, MT_Tensor **Mo, MT_Tensor **Vo)
{
    if (np <= 0 || mode < 0 || mode > 2 || !W || !G || !M || !V || !c1 || !c2 || !Wo || !Mo || !Vo) return 0;
    for (int k = 0; k < np; ++k) {
        if (!W[k] || !G[k] || !M[k] || !V[k]) return 0;
        const size_t n = cu_numel(W[k]);
        if (!n || n != cu_numel(G[k]) || n != cu_numel(M[k]) || n != cu_numel(V[k])) return 0;
    }
    for (int k = 0; k < np; ++k) Wo[k] = Mo[k] = Vo[k] = NULL;
    int ok = 1;
    for (int k = 0; k < np && ok; ++k) {
        CUDA_Context *cx = cu_ctx(c ? c : W[k]->ctx);
        CuIn w(cx, W[k]), g(cx, G[k]), m(cx, M[k]), v(cx, V[k]);
        MT_Tensor *Y[3] = { NULL, NULL, NULL };
        if (w.p && g.p && m.p && v.p)
            for (int j = 0; j < 3; ++j) Y[j] = cu_new_tensor(cx, W[k]->ndims, W[k]->dims);
        if (!Y[0] || !Y[1] || !Y[2]) { cu_free_n(Y, 3); ok = 0; break; }
        const size_t n = cu_numel(W[k]);
        k_optim<<<cu_blocks(n), CU_THREADS, 0, cx->stream>>>(n, w.p, g.p, m.p, v.p, mode, lr, b1, b2, eps, wd, mom, c1[k], c2[k],
            (float*)Y[0]->dev_buf, (float*)Y[1]->dev_buf, (float*)Y[2]->dev_buf);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { cu_err(e, "k_optim"); cu_free_n(Y, 3); ok = 0; break; }
        for (int j = 0; j < 3; ++j) Y[j]->pending = CU_PEND_DEVICE;
        Wo[k] = Y[0]; Mo[k] = Y[1]; Vo[k] = Y[2];
    }
    if (!ok) {
        for (int k = 0; k < np; ++k) { mt_tensor_free(NULL, Wo[k]); mt_tensor_free(NULL, Mo[k]); mt_tensor_free(NULL, Vo[k]); Wo[k] = Mo[k] = Vo[k] = NULL; }
        return 0;
    }
    g_mf_n_commit++;                                               /* un envío por paso, para todos los parámetros */
    return 1;
}

/* ============================================================================
 * Kernels (C4): convolución, convolución transpuesta y pooling, NHWC con pesos HWIO [KH,KW,Cin,Cout].
 * Versión directa: un hilo por elemento de salida, que reúne (gather) sus contribuciones en el mismo orden en que la
 * CPU las acumula, así que el resultado coincide con la referencia. El rendimiento (im2col + cuBLAS, cuDNN) va en C5.
 * ============================================================================ */

/* Activaciones fusionadas: mismos códigos que cpu_impl.c / metal_act.h (0 ninguna, 1 relu, 2 leaky, 3 sigmoid, 4 tanh). */
__device__ __forceinline__ float cu_act(float v, int act, float a)
{
    switch (act) {
        case 1: return v > 0.0f ? v : 0.0f;
        case 2: return v > 0.0f ? v : a * v;
        case 3: return 1.0f / (1.0f + expf(-v));
        case 4: return tanhf(v);
        default: return v;
    }
}
/* División entera hacia -infinito (para rangos de ventanas con relleno). */
__device__ __forceinline__ int cu_fdiv(int a, int b) { const int q = a / b; return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q; }

struct CuConv { int N, H, W, C, KH, KW, CO, OH, OW, sH, sW, pT, pL, dH, dW, act; float ap; };

/* conv2d forward: y[n,oy,ox,co] = b[co] + Σ_{ky,kx,ci} x[n, oy·sH - pT + ky·dH, ox·sW - pL + kx·dW, ci]·w[ky,kx,ci,co] */
__global__ void k_conv2d(size_t total, CuConv p, const float *x, const float *w, const float *b, float *y)
{
    GRID_LOOP(i, total) {
        const int co = (int)(i % p.CO); size_t r = i / p.CO;
        const int ox = (int)(r % p.OW); r /= p.OW;
        const int oy = (int)(r % p.OH); const int n = (int)(r / p.OH);
        float acc = b ? b[co] : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.sH - p.pT + ky * p.dH;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.sW - p.pL + kx * p.dW;
                if (ix < 0 || ix >= p.W) continue;
                const float *xp = x + (((size_t)n * p.H + iy) * p.W + ix) * p.C;
                const float *wp = w + ((size_t)ky * p.KW + kx) * p.C * p.CO + co;
                for (int ci = 0; ci < p.C; ++ci) acc += xp[ci] * wp[(size_t)ci * p.CO];
            }
        }
        y[i] = p.act ? cu_act(acc, p.act, p.ap) : acc;
    }
}
static MT_Tensor *cu_conv2d(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR,
                            int act, float act_param, int dH, int dW)
{
    if (!X || !Wt || X->ndims != 4 || Wt->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    CuConv p;
    p.N = (int)X->dims[0]; p.H = (int)X->dims[1]; p.W = (int)X->dims[2]; p.C = (int)X->dims[3];
    p.KH = (int)Wt->dims[0]; p.KW = (int)Wt->dims[1]; const int CI = (int)Wt->dims[2]; p.CO = (int)Wt->dims[3];
    if (CI != p.C || p.N <= 0 || p.H <= 0 || p.W <= 0 || p.C <= 0 || p.KH <= 0 || p.KW <= 0 || p.CO <= 0) return NULL;
    if (Bias && cu_numel(Bias) != (size_t)p.CO) return NULL;
    const int KHe = (p.KH - 1) * dH + 1, KWe = (p.KW - 1) * dW + 1;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        p.OH = (p.H + sH - 1) / sH; p.OW = (p.W + sW - 1) / sW;
        int th = (p.OH - 1) * sH + KHe - p.H; if (th < 0) th = 0;
        int tw = (p.OW - 1) * sW + KWe - p.W; if (tw < 0) tw = 0;
        pT = th / 2; pL = tw / 2;
    } else {
        if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
        p.OH = (p.H + pT + pB - KHe) / sH + 1; p.OW = (p.W + pL + pR - KWe) / sW + 1;
    }
    if (p.OH <= 0 || p.OW <= 0) return NULL;
    p.sH = sH; p.sW = sW; p.pT = pT; p.pL = pL; p.dH = dH; p.dW = dW; p.act = act; p.ap = act_param;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), w(cx, Wt), b(cx, Bias);
    if (!x.p || !w.p || (Bias && !b.p)) return NULL;
    const int64_t od[4] = { p.N, p.OH, p.OW, p.CO };
    MT_Tensor *Y = cu_new_tensor(cx, 4, od);
    if (!Y) return NULL;
    const size_t total = (size_t)p.N * p.OH * p.OW * p.CO;
    k_conv2d<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, x.p, w.p, Bias ? b.p : NULL, (float*)Y->dev_buf);
    return cu_check(Y, "k_conv2d");
}

/* Padding de los gradientes de conv2d: como cpu_conv_bwd_pad. */
static int cu_conv_bwd_pad(int H, int W, int OH, int OW, int KHe, int KWe, int sH, int sW, int pT, int pL, int pB, int pR, int *oT, int *oL)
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

/* conv2d dX: dx[n,iy,ix,ci] = Σ dy[n,oy,ox,co]·w[ky,kx,ci,co] con iy = oy·sH - pT + ky·dH. Orden de la CPU: por (oy,ox)
 * crecientes, es decir ky y kx decrecientes; dentro de cada término, la suma sobre co. */
__global__ void k_conv2d_dx(size_t total, CuConv p, const float *dy, const float *w, float *dx)
{
    GRID_LOOP(i, total) {
        const int ci = (int)(i % p.C); size_t r = i / p.C;
        const int ix = (int)(r % p.W); r /= p.W;
        const int iy = (int)(r % p.H); const int n = (int)(r / p.H);
        float s = 0.0f;
        for (int ky = p.KH - 1; ky >= 0; --ky) {
            const int ty = iy + p.pT - ky * p.dH;
            if (ty < 0 || ty % p.sH) continue;
            const int oy = ty / p.sH;
            if (oy >= p.OH) continue;
            for (int kx = p.KW - 1; kx >= 0; --kx) {
                const int tx = ix + p.pL - kx * p.dW;
                if (tx < 0 || tx % p.sW) continue;
                const int ox = tx / p.sW;
                if (ox >= p.OW) continue;
                const float *dyp = dy + (((size_t)n * p.OH + oy) * p.OW + ox) * p.CO;
                const float *wr = w + (((size_t)ky * p.KW + kx) * p.C + ci) * p.CO;
                float acc = 0.0f;
                for (int co = 0; co < p.CO; ++co) acc += dyp[co] * wr[co];
                s += acc;
            }
        }
        dx[i] = s;
    }
}
static MT_Tensor *cu_conv2d_dx(void *c, MT_Tensor *dY, MT_Tensor *Wt, int H, int W, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
    if (!dY || !Wt || dY->ndims != 4 || Wt->ndims != 4 || H <= 0 || W <= 0 || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    CuConv p;
    p.N = (int)dY->dims[0]; p.OH = (int)dY->dims[1]; p.OW = (int)dY->dims[2]; p.CO = (int)dY->dims[3];
    p.KH = (int)Wt->dims[0]; p.KW = (int)Wt->dims[1]; p.C = (int)Wt->dims[2]; const int Co2 = (int)Wt->dims[3];
    if (p.CO != Co2 || p.N <= 0 || p.OH <= 0 || p.OW <= 0 || p.C <= 0 || p.CO <= 0 || p.KH <= 0 || p.KW <= 0) return NULL;
    int tT, tL;
    if (!cu_conv_bwd_pad(H, W, p.OH, p.OW, (p.KH - 1) * dH + 1, (p.KW - 1) * dW + 1, sH, sW, pT, pL, pB, pR, &tT, &tL)) return NULL;
    p.H = H; p.W = W; p.sH = sH; p.sW = sW; p.pT = tT; p.pL = tL; p.dH = dH; p.dW = dW; p.act = 0; p.ap = 0.0f;
    CUDA_Context *cx = cu_ctx(c ? c : dY->ctx);
    CuIn dy(cx, dY), w(cx, Wt);
    if (!dy.p || !w.p) return NULL;
    const int64_t od[4] = { p.N, H, W, p.C };
    MT_Tensor *DX = cu_new_tensor(cx, 4, od);
    if (!DX) return NULL;
    const size_t total = (size_t)p.N * H * W * p.C;
    k_conv2d_dx<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, dy.p, w.p, (float*)DX->dev_buf);
    return cu_check(DX, "k_conv2d_dx");
}

/* conv2d dW: g[ky,kx,ci,co] = Σ_{n,oy,ox} x[n,iy,ix,ci]·dy[n,oy,ox,co], en el orden (n,oy,ox) de la CPU. */
__global__ void k_conv2d_dw(size_t total, CuConv p, const float *x, const float *dy, float *g)
{
    GRID_LOOP(i, total) {
        const int co = (int)(i % p.CO); size_t r = i / p.CO;
        const int ci = (int)(r % p.C); r /= p.C;
        const int kx = (int)(r % p.KW); const int ky = (int)(r / p.KW);
        float acc = 0.0f;
        for (int n = 0; n < p.N; ++n)
        for (int oy = 0; oy < p.OH; ++oy) {
            const int iy = oy * p.sH - p.pT + ky * p.dH;
            if (iy < 0 || iy >= p.H) continue;
            for (int ox = 0; ox < p.OW; ++ox) {
                const int ix = ox * p.sW - p.pL + kx * p.dW;
                if (ix < 0 || ix >= p.W) continue;
                acc += x[(((size_t)n * p.H + iy) * p.W + ix) * p.C + ci] * dy[(((size_t)n * p.OH + oy) * p.OW + ox) * p.CO + co];
            }
        }
        g[i] = acc;
    }
}
/* im2col para dW (C5): fila r = posición p0 + r de la salida (n, oy, ox); columnas (ky, kx, ci) en el orden de los pesos
 * HWIO, con 0 fuera de la imagen. */
__global__ void k_im2col(size_t total, size_t p0, CuConv p, const float *x, float *col)
{
    const size_t Kc = (size_t)p.KH * p.KW * p.C;
    GRID_LOOP(i, total) {
        const size_t r = i / Kc, q = i % Kc;
        const int ci = (int)(q % p.C), kx = (int)((q / p.C) % p.KW), ky = (int)(q / ((size_t)p.C * p.KW));
        size_t pos = p0 + r;
        const int ox = (int)(pos % p.OW); pos /= p.OW;
        const int oy = (int)(pos % p.OH); const int n = (int)(pos / p.OH);
        const int iy = oy * p.sH - p.pT + ky * p.dH, ix = ox * p.sW - p.pL + kx * p.dW;
        col[i] = (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) ? x[(((size_t)n * p.H + iy) * p.W + ix) * p.C + ci] : 0.0f;
    }
}
/* dW = im2col(X)^T · dY con cuBLAS, por tramos de posiciones (memoria temporal <= 256 MB) que acumulan (beta = 1).
 * dY [N,OH,OW,Co] ya es la matriz [P, Co]. Fila mayor sobre cuBLAS: dW^T [Co, Kc] = dY^T · col. 0 si no se pudo. */
static int cu_conv2d_dw_gemm(CUDA_Context *cx, const CuConv &p, const float *x, const float *dy, float *g)
{
    cublasHandle_t h = cu_blas(cx);
    if (!h) return 0;
    const size_t Kc = (size_t)p.KH * p.KW * p.C, P = (size_t)p.N * p.OH * p.OW;
    if (Kc > INT32_MAX || (size_t)p.CO > INT32_MAX) return 0;
    size_t chunk = ((size_t)64 << 20) / Kc;                      /* 64 M floats = 256 MB */
    if (chunk < 1) chunk = 1;
    if (chunk > P) chunk = P;
    if (chunk > INT32_MAX) chunk = INT32_MAX;
    CuScratch col(cx, chunk * Kc * sizeof(float));
    if (!col.p) return 0;
    const float one = 1.0f, zero = 0.0f;
    for (size_t p0 = 0; p0 < P; p0 += chunk) {
        const size_t pn = (P - p0 < chunk) ? P - p0 : chunk;
        k_im2col<<<cu_blocks(pn * Kc), CU_THREADS, 0, cx->stream>>>(pn * Kc, p0, p, x, (float*)col.p);
        const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, p.CO, (int)Kc, (int)pn, &one,
            dy + p0 * p.CO, p.CO, (const float*)col.p, (int)Kc, p0 ? &one : &zero, g, p.CO);
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[Telar CUDA] cublasSgemm (dW): estado %d\n", (int)st); return 0; }
    }
    return 1;
}
static MT_Tensor *cu_conv2d_dw(void *c, MT_Tensor *X, MT_Tensor *dY, int KH, int KW, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
    if (!X || !dY || X->ndims != 4 || dY->ndims != 4 || KH <= 0 || KW <= 0 || sH <= 0 || sW <= 0) return NULL;
    if (dH < 1) dH = 1;
    if (dW < 1) dW = 1;
    CuConv p;
    p.N = (int)X->dims[0]; p.H = (int)X->dims[1]; p.W = (int)X->dims[2]; p.C = (int)X->dims[3];
    const int N2 = (int)dY->dims[0]; p.OH = (int)dY->dims[1]; p.OW = (int)dY->dims[2]; p.CO = (int)dY->dims[3];
    if (p.N != N2 || p.N <= 0 || p.H <= 0 || p.W <= 0 || p.OH <= 0 || p.OW <= 0 || p.C <= 0 || p.CO <= 0) return NULL;
    int tT, tL;
    if (!cu_conv_bwd_pad(p.H, p.W, p.OH, p.OW, (KH - 1) * dH + 1, (KW - 1) * dW + 1, sH, sW, pT, pL, pB, pR, &tT, &tL)) return NULL;
    p.KH = KH; p.KW = KW; p.sH = sH; p.sW = sW; p.pT = tT; p.pL = tL; p.dH = dH; p.dW = dW; p.act = 0; p.ap = 0.0f;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), dy(cx, dY);
    if (!x.p || !dy.p) return NULL;
    const int64_t od[4] = { KH, KW, p.C, p.CO };
    MT_Tensor *G = cu_new_tensor(cx, 4, od);
    if (!G) return NULL;
    if (cu_conv2d_dw_gemm(cx, p, x.p, dy.p, (float*)G->dev_buf)) return cu_check(G, "k_conv2d_dw (im2col + cuBLAS)");
    const size_t total = (size_t)KH * KW * p.C * p.CO;                 /* respaldo: kernel directo */
    k_conv2d_dw<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, x.p, dy.p, (float*)G->dev_buf);
    return cu_check(G, "k_conv2d_dw");
}

/* conv2d_transpose: y[n,oy,ox,co] = b[co] + Σ x[n,iy,ix,ci]·w[ky,kx,ci,co] con oy = iy·sH - pT + ky. Orden de la CPU:
 * (iy,ix) crecientes, es decir ky y kx decrecientes; dentro, ci creciente. La activación va al final. */
__global__ void k_deconv2d(size_t total, CuConv p, const float *x, const float *w, const float *b, float *y)
{
    GRID_LOOP(i, total) {
        const int co = (int)(i % p.CO); size_t r = i / p.CO;
        const int ox = (int)(r % p.OW); r /= p.OW;
        const int oy = (int)(r % p.OH); const int n = (int)(r / p.OH);
        float acc = b ? b[co] : 0.0f;
        for (int ky = p.KH - 1; ky >= 0; --ky) {
            const int ty = oy + p.pT - ky;
            if (ty < 0 || ty % p.sH) continue;
            const int iy = ty / p.sH;
            if (iy >= p.H) continue;
            for (int kx = p.KW - 1; kx >= 0; --kx) {
                const int tx = ox + p.pL - kx;
                if (tx < 0 || tx % p.sW) continue;
                const int ix = tx / p.sW;
                if (ix >= p.W) continue;
                const float *xp = x + (((size_t)n * p.H + iy) * p.W + ix) * p.C;
                const float *wp = w + ((size_t)ky * p.KW + kx) * p.C * p.CO + co;
                for (int ci = 0; ci < p.C; ++ci) acc += xp[ci] * wp[(size_t)ci * p.CO];
            }
        }
        y[i] = p.act ? cu_act(acc, p.act, p.ap) : acc;
    }
}
static MT_Tensor *cu_conv2d_transpose(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias, int sH, int sW, int pT, int pL, int pB, int pR,
                                      int act, float act_param)
{
    if (!X || !Wt || X->ndims != 4 || Wt->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
    CuConv p;
    p.N = (int)X->dims[0]; p.H = (int)X->dims[1]; p.W = (int)X->dims[2]; p.C = (int)X->dims[3];
    p.KH = (int)Wt->dims[0]; p.KW = (int)Wt->dims[1]; const int CI = (int)Wt->dims[2]; p.CO = (int)Wt->dims[3];
    if (CI != p.C || p.N <= 0 || p.H <= 0 || p.W <= 0 || p.C <= 0 || p.KH <= 0 || p.KW <= 0 || p.CO <= 0) return NULL;
    if (Bias && cu_numel(Bias) != (size_t)p.CO) return NULL;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        p.OH = p.H * sH; p.OW = p.W * sW;
        int ph = (p.H - 1) * sH + p.KH - p.OH; if (ph < 0) ph = 0;
        int pw = (p.W - 1) * sW + p.KW - p.OW; if (pw < 0) pw = 0;
        pT = ph / 2; pL = pw / 2;
    } else {
        if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
        p.OH = (p.H - 1) * sH - pT - pB + p.KH; p.OW = (p.W - 1) * sW - pL - pR + p.KW;
    }
    if (p.OH <= 0 || p.OW <= 0) return NULL;
    p.sH = sH; p.sW = sW; p.pT = pT; p.pL = pL; p.dH = 1; p.dW = 1; p.act = act; p.ap = act_param;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), w(cx, Wt), b(cx, Bias);
    if (!x.p || !w.p || (Bias && !b.p)) return NULL;
    const int64_t od[4] = { p.N, p.OH, p.OW, p.CO };
    MT_Tensor *Y = cu_new_tensor(cx, 4, od);
    if (!Y) return NULL;
    const size_t total = (size_t)p.N * p.OH * p.OW * p.CO;
    k_deconv2d<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, x.p, w.p, Bias ? b.p : NULL, (float*)Y->dev_buf);
    return cu_check(Y, "k_deconv2d");
}

/* Backward de conv2d_transpose: dX[n,i,j,ci] = Σ_{ky,kx} (Σ_co dY·w) en orden (ky,kx) creciente;
 * dW[ky,kx,ci,co] = Σ_{n,i,j} x·dY en orden (n,i,j) creciente. Aquí p.H/W son de X y p.OH/OW de dY. */
__global__ void k_deconv2d_dx(size_t total, CuConv p, const float *w, const float *dy, float *dx)
{
    GRID_LOOP(t, total) {
        const int ci = (int)(t % p.C); size_t r = t / p.C;
        const int j = (int)(r % p.W); r /= p.W;
        const int i = (int)(r % p.H); const int n = (int)(r / p.H);
        float s = 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int oy = i * p.sH + ky - p.pT;
            if (oy < 0 || oy >= p.OH) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ox = j * p.sW + kx - p.pL;
                if (ox < 0 || ox >= p.OW) continue;
                const float *dyp = dy + (((size_t)n * p.OH + oy) * p.OW + ox) * p.CO;
                const float *wr = w + (((size_t)ky * p.KW + kx) * p.C + ci) * p.CO;
                float acc = 0.0f;
                for (int co = 0; co < p.CO; ++co) acc += dyp[co] * wr[co];
                s += acc;
            }
        }
        dx[t] = s;
    }
}
__global__ void k_deconv2d_dw(size_t total, CuConv p, const float *x, const float *dy, float *dw)
{
    GRID_LOOP(t, total) {
        const int co = (int)(t % p.CO); size_t r = t / p.CO;
        const int ci = (int)(r % p.C); r /= p.C;
        const int kx = (int)(r % p.KW); const int ky = (int)(r / p.KW);
        float acc = 0.0f;
        for (int n = 0; n < p.N; ++n)
        for (int i = 0; i < p.H; ++i) {
            const int oy = i * p.sH + ky - p.pT;
            if (oy < 0 || oy >= p.OH) continue;
            for (int j = 0; j < p.W; ++j) {
                const int ox = j * p.sW + kx - p.pL;
                if (ox < 0 || ox >= p.OW) continue;
                acc += x[(((size_t)n * p.H + i) * p.W + j) * p.C + ci] * dy[(((size_t)n * p.OH + oy) * p.OW + ox) * p.CO + co];
            }
        }
        dw[t] = acc;
    }
}
/* Backward de la transpuesta con cuBLAS (C5). dY_col [P, KH·KW, Co]: para cada posición p = (n,i,j) de X y cada
 * (ky,kx), la fila de dY en (i·sH + ky - pT, j·sW + kx - pL) (0 fuera). Entonces, por tramos de posiciones:
 *   dW[ky,kx] (Ci x Co) += X[tramo]^T · dY_col[tramo, ky,kx]      (un gemm por lotes, un lote por (ky,kx))
 *   dX[tramo] (pn x Ci)  = Σ_{ky,kx} dY_col[tramo, ky,kx] · W[ky,kx]^T   (KH·KW gemm que acumulan)
 * Fila mayor sobre cuBLAS (columna mayor): se trabaja con las traspuestas. 0 si no se pudo. */
__global__ void k_dycol(size_t total, size_t p0, CuConv p, const float *dy, float *col)
{
    const size_t KK = (size_t)p.KH * p.KW;
    GRID_LOOP(t, total) {
        const int co = (int)(t % p.CO); size_t r = t / p.CO;
        const size_t kk = r % KK; r /= KK;
        const int ky = (int)(kk / p.KW), kx = (int)(kk % p.KW);
        size_t pos = p0 + r;
        const int j = (int)(pos % p.W); pos /= p.W;
        const int i = (int)(pos % p.H); const int n = (int)(pos / p.H);
        const int oy = i * p.sH + ky - p.pT, ox = j * p.sW + kx - p.pL;
        col[t] = (oy >= 0 && oy < p.OH && ox >= 0 && ox < p.OW) ? dy[(((size_t)n * p.OH + oy) * p.OW + ox) * p.CO + co] : 0.0f;
    }
}
static int cu_deconv2d_bwd_gemm(CUDA_Context *cx, const CuConv &p, const float *x, const float *w, const float *dy, float *dx, float *dw)
{
    cublasHandle_t h = cu_blas(cx);
    if (!h) return 0;
    const size_t KK = (size_t)p.KH * p.KW, Ci = (size_t)p.C, Co = (size_t)p.CO, P = (size_t)p.N * p.H * p.W;
    const size_t rowlen = KK * Co;
    if (rowlen > INT32_MAX || Ci > INT32_MAX) return 0;
    size_t chunk = ((size_t)64 << 20) / rowlen;                  /* 64 M floats = 256 MB */
    if (chunk < 1) chunk = 1;
    if (chunk > P) chunk = P;
    if (chunk > INT32_MAX) chunk = INT32_MAX;
    CuScratch col(cx, chunk * rowlen * sizeof(float));
    if (!col.p) return 0;
    const float one = 1.0f, zero = 0.0f;
    const float *cp = (const float*)col.p;
    for (size_t p0 = 0; p0 < P; p0 += chunk) {
        const size_t pn = (P - p0 < chunk) ? P - p0 : chunk;
        k_dycol<<<cu_blocks(pn * rowlen), CU_THREADS, 0, cx->stream>>>(pn * rowlen, p0, p, dy, (float*)col.p);
        /* dW[kk]^T (Co x Ci) = dY_col[kk]^T (Co x pn) · X (pn x Ci) */
        cublasStatus_t st = cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, (int)Co, (int)Ci, (int)pn, &one,
            cp, (int)rowlen, (long long)Co, x + p0 * Ci, (int)Ci, 0, p0 ? &one : &zero, dw, (int)Co, (long long)(Ci * Co), (int)KK);
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[Telar CUDA] cublas (deconv dW): estado %d\n", (int)st); return 0; }
        /* dX[tramo]^T (Ci x pn) = Σ_kk W[kk] (Ci x Co) · dY_col[kk]^T (Co x pn) */
        for (size_t kk = 0; kk < KK; ++kk) {
            st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)Ci, (int)pn, (int)Co, &one,
                w + kk * Ci * Co, (int)Co, cp + kk * Co, (int)rowlen, kk ? &one : &zero, dx + p0 * Ci, (int)Ci);
            if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[Telar CUDA] cublas (deconv dX): estado %d\n", (int)st); return 0; }
        }
    }
    return 1;
}
static int cu_deconv2d_bwd(void *c, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *dY, int sH, int sW, int pT, int pL, int pB, int pR,
                           MT_Tensor **dXo, MT_Tensor **dWo)
{
    if (!X || !Wt || !dY || X->ndims != 4 || Wt->ndims != 4 || dY->ndims != 4) return 0;
    if (sH <= 0 || sW <= 0 || !dXo || !dWo) return 0;
    const int64_t N = X->dims[0], H = X->dims[1], W = X->dims[2], Ci = X->dims[3];
    const int64_t KH = Wt->dims[0], KW = Wt->dims[1], Ci2 = Wt->dims[2], Co = Wt->dims[3];
    const int64_t N2 = dY->dims[0], OH = dY->dims[1], OW = dY->dims[2], Co2 = dY->dims[3];
    if (N != N2 || Ci != Ci2 || Co != Co2 || N <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || OH <= 0 || OW <= 0) return 0;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
        int64_t nh = (H - 1) * sH + KH - OH; if (nh < 0) nh = 0;
        int64_t nw = (W - 1) * sW + KW - OW; if (nw < 0) nw = 0;
        pT = (int)(nh / 2); pL = (int)(nw / 2);
    } else if (pT < 0 || pL < 0) return 0;
    CuConv p;
    p.N = (int)N; p.H = (int)H; p.W = (int)W; p.C = (int)Ci; p.KH = (int)KH; p.KW = (int)KW; p.CO = (int)Co;
    p.OH = (int)OH; p.OW = (int)OW; p.sH = sH; p.sW = sW; p.pT = pT; p.pL = pL; p.dH = 1; p.dW = 1; p.act = 0; p.ap = 0.0f;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), w(cx, Wt), dy(cx, dY);
    if (!x.p || !w.p || !dy.p) return 0;
    MT_Tensor *Y[2] = { cu_new_tensor(cx, 4, X->dims), cu_new_tensor(cx, 4, Wt->dims) };
    if (!Y[0] || !Y[1]) { cu_free_n(Y, 2); return 0; }
    if (!cu_deconv2d_bwd_gemm(cx, p, x.p, w.p, dy.p, (float*)Y[0]->dev_buf, (float*)Y[1]->dev_buf)) {
        const size_t nx = (size_t)(N * H * W * Ci), nw = (size_t)(KH * KW * Ci * Co);   /* respaldo: kernels directos */
        k_deconv2d_dx<<<cu_blocks(nx), CU_THREADS, 0, cx->stream>>>(nx, p, w.p, dy.p, (float*)Y[0]->dev_buf);
        k_deconv2d_dw<<<cu_blocks(nw), CU_THREADS, 0, cx->stream>>>(nw, p, x.p, dy.p, (float*)Y[1]->dev_buf);
    }
    if (!cu_check_n(Y, 2, "k_deconv2d_bwd")) return 0;
    *dXo = Y[0]; *dWo = Y[1];
    return 1;
}

/* ---- Pooling 2D (NHWC): mode 0 max, 1 average; como cpu_impl.c ---- */
struct CuPool { long long N, H, W, C; int kh, kw, sh, sw, pT, pL, OH, OW, mode, incl; };
/* Primer máximo (orden fila a fila) de la ventana (oh, ow) en el canal ch; -1 si no hay posiciones válidas. */
__device__ long long cu_pool_argmax(const CuPool &p, const float *x, long long n, int oh, int ow, long long ch, float *best)
{
    const long long h0 = (long long)oh * p.sh - p.pT, w0 = (long long)ow * p.sw - p.pL;
    const long long ha = h0 < 0 ? 0 : h0, hb = h0 + p.kh > p.H ? p.H : h0 + p.kh;
    const long long wa = w0 < 0 ? 0 : w0, wb = w0 + p.kw > p.W ? p.W : w0 + p.kw;
    float bv = -INFINITY; long long bi = -1;
    for (long long hh = ha; hh < hb; ++hh) for (long long ww = wa; ww < wb; ++ww) {
        const long long xi = ((n * p.H + hh) * p.W + ww) * p.C + ch;
        if (x[xi] > bv) { bv = x[xi]; bi = xi; }
    }
    *best = bv;
    return bi;
}
__device__ __forceinline__ float cu_pool_div(const CuPool &p, int oh, int ow)
{
    if (p.incl) return (float)((long long)p.kh * p.kw);
    const long long h0 = (long long)oh * p.sh - p.pT, w0 = (long long)ow * p.sw - p.pL;
    const long long ha = h0 < 0 ? 0 : h0, hb = h0 + p.kh > p.H ? p.H : h0 + p.kh;
    const long long wa = w0 < 0 ? 0 : w0, wb = w0 + p.kw > p.W ? p.W : w0 + p.kw;
    const long long cnt = (hb > ha && wb > wa) ? (hb - ha) * (wb - wa) : 0;
    return (float)(cnt > 0 ? cnt : 1);
}
__global__ void k_pool_fwd(size_t total, CuPool p, const float *x, float *y)
{
    GRID_LOOP(i, total) {
        const long long ch = (long long)(i % p.C); size_t r = i / p.C;
        const int ow = (int)(r % p.OW); r /= p.OW;
        const int oh = (int)(r % p.OH); const long long n = (long long)(r / p.OH);
        if (p.mode == 0) {
            float best; const long long bi = cu_pool_argmax(p, x, n, oh, ow, ch, &best);
            y[i] = bi >= 0 ? best : 0.0f;
        } else {
            const long long h0 = (long long)oh * p.sh - p.pT, w0 = (long long)ow * p.sw - p.pL;
            const long long ha = h0 < 0 ? 0 : h0, hb = h0 + p.kh > p.H ? p.H : h0 + p.kh;
            const long long wa = w0 < 0 ? 0 : w0, wb = w0 + p.kw > p.W ? p.W : w0 + p.kw;
            float acc = 0.0f;
            for (long long hh = ha; hh < hb; ++hh) for (long long ww = wa; ww < wb; ++ww) acc += x[((n * p.H + hh) * p.W + ww) * p.C + ch];
            y[i] = acc / cu_pool_div(p, oh, ow);
        }
    }
}
/* backward: cada elemento de dX reúne, en el orden (oh, ow) de la CPU, las ventanas que lo contienen (average) o de
 * las que es el primer máximo (max). */
__global__ void k_pool_bwd(size_t total, CuPool p, const float *x, const float *dy, float *dx)
{
    GRID_LOOP(i, total) {
        const long long ch = (long long)(i % p.C); size_t r = i / p.C;
        const long long w = (long long)(r % p.W); r /= p.W;
        const long long h = (long long)(r % p.H); const long long n = (long long)(r / p.H);
        /* ventanas que contienen h: oh·sh - pT <= h < oh·sh - pT + kh */
        int oh0 = cu_fdiv((int)(h + p.pT - p.kh), p.sh) + 1, oh1 = cu_fdiv((int)(h + p.pT), p.sh);
        int ow0 = cu_fdiv((int)(w + p.pL - p.kw), p.sw) + 1, ow1 = cu_fdiv((int)(w + p.pL), p.sw);
        if (oh0 < 0) oh0 = 0;
        if (ow0 < 0) ow0 = 0;
        if (oh1 > p.OH - 1) oh1 = p.OH - 1;
        if (ow1 > p.OW - 1) ow1 = p.OW - 1;
        float s = 0.0f;
        for (int oh = oh0; oh <= oh1; ++oh) for (int ow = ow0; ow <= ow1; ++ow) {
            const float g = dy[(((size_t)n * p.OH + oh) * p.OW + ow) * p.C + ch];
            if (p.mode == 0) {
                float best; const long long bi = cu_pool_argmax(p, x, n, oh, ow, ch, &best);
                if (bi == (long long)i) s += g;
            } else {
                s += g / cu_pool_div(p, oh, ow);
            }
        }
        dx[i] = s;
    }
}
static MT_Tensor *cu_pool2d(void *c, MT_Tensor *X, MT_Tensor *dY, int mode, int kh, int kw, int sh, int sw, int pT, int pL, int OH, int OW, int incl)
{
    if (!X || X->ndims != 4) return NULL;
    if (kh < 1 || kw < 1 || sh < 1 || sw < 1 || OH < 1 || OW < 1 || (mode != 0 && mode != 1)) return NULL;
    CuPool p;
    p.N = X->dims[0]; p.H = X->dims[1]; p.W = X->dims[2]; p.C = X->dims[3];
    if (p.N <= 0 || p.H <= 0 || p.W <= 0 || p.C <= 0) return NULL;
    if (dY && (dY->ndims != 4 || dY->dims[0] != p.N || dY->dims[1] != OH || dY->dims[2] != OW || dY->dims[3] != p.C)) return NULL;
    p.kh = kh; p.kw = kw; p.sh = sh; p.sw = sw; p.pT = pT; p.pL = pL; p.OH = OH; p.OW = OW; p.mode = mode; p.incl = incl;
    CUDA_Context *cx = cu_ctx(c ? c : X->ctx);
    CuIn x(cx, X), dy(cx, dY);
    if (!x.p || (dY && !dy.p)) return NULL;
    const int64_t yd[4] = { p.N, OH, OW, p.C };
    MT_Tensor *Y = cu_new_tensor(cx, 4, dY ? X->dims : yd);
    if (!Y) return NULL;
    const size_t total = cu_numel(Y);
    if (!dY) k_pool_fwd<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, x.p, (float*)Y->dev_buf);
    else     k_pool_bwd<<<cu_blocks(total), CU_THREADS, 0, cx->stream>>>(total, p, x.p, dy.p, (float*)Y->dev_buf);
    return cu_check(Y, dY ? "k_pool_bwd" : "k_pool_fwd");
}

/* ---- Operaciones: puente al backend de CPU (C1) ----
 * Mientras una operación no tenga kernel propio, se calcula con el backend de CPU compilado dentro de este módulo
 * (cpu_bridge.c, símbolos cpu_*): la CPU calcula sobre el espejo del host de las entradas (cu_in lo pone al día solo si
 * un kernel las escribió) y cada salida se sube al dispositivo sin esperar (cu_out: queda pendiente, CU_PEND_UPLOAD).
 * Así el resultado es el de la referencia, y la memoria y la sincronía de este backend se verifican con toda la suite.
 * Cada operación del puente cuenta como un envío al dispositivo (queue_stats). Luego cada una se reemplaza por su kernel. */
/* El uso se cuenta solo si el puente da un resultado (cu_out, cu_wrote): un caso que tampoco aplica en la CPU (NULL)
 * no es un hueco de los kernels. */
static const char *g_bridge_cur = NULL;
static inline void cu_bridge_used(void) { if (g_bridge_cur) { cu_bridge_hit(g_bridge_cur); g_bridge_cur = NULL; } }
#define CPU(f) (g_mf_n_commit++, g_bridge_cur = #f, cpu_mt_##f)
static inline void cu_in(MT_Tensor *t) { if (t && t->pending == CU_PEND_DEVICE) mt_tensor_sync_host(t); }

/* Salida del backend de CPU (DEVICE, dev_buf == data) -> tensor de este backend: data queda como espejo y dev_buf
 * pasa a ser una copia en el dispositivo. Sin contexto o sin memoria en la GPU queda como tensor HOST (sigue valiendo). */
static MT_Tensor *cu_out(MT_Tensor *Y)
{
    if (!Y) return NULL;
    cu_bridge_used();
    CUDA_Context *c = cu_ctx(Y->ctx);
    const size_t bytes = cu_numel(Y) * sizeof(float);
    void *d = c ? cu_alloc(c, bytes) : NULL;
    if (d && bytes && CU(cudaMemcpyAsync(d, Y->data, bytes, cudaMemcpyHostToDevice, c->stream))) { cu_free(c, d, bytes); d = NULL; }
    if (d) { Y->dev_buf = d; Y->storage = MT_STORAGE_DEVICE; Y->owns_data = 0; Y->nbytes = bytes; Y->pending = CU_PEND_UPLOAD; g_mf_buf_make++; }
    else   { Y->dev_buf = NULL; Y->storage = MT_STORAGE_HOST; Y->owns_data = 1; Y->pending = NULL; }
    return Y;
}
/* Entrada escrita en el lugar por la CPU (adam_step): sube el espejo a su buffer del dispositivo. */
static void cu_wrote(MT_Tensor *t)
{
    if (!t) return;
    cu_bridge_used();
    if (!t->dev_buf || !t->data || t->dev_buf == (void*)t->data) return;
    CUDA_Context *c = cu_ctx(t->ctx);
    if (c && !CU(cudaMemcpyAsync(t->dev_buf, t->data, cu_numel(t) * sizeof(float), cudaMemcpyHostToDevice, c->stream)))
        t->pending = CU_PEND_UPLOAD;
}

#define T MT_Tensor
extern "C" {
T  *cpu_mt_eltwise_binary_buf(void *, T *, T *, int);
T  *cpu_mt_ew_bcast_buf(void *, T *, T *, int);
T  *cpu_mt_ew_unary_buf(void *, T *, int, float);
T  *cpu_mt_reduce_buf(void *, T *, unsigned, int, int);
T  *cpu_mt_permute_buf(void *, T *, const int *);
T  *cpu_mt_upsample2x_buf(void *, T *, int);
T  *cpu_mt_pad_crop2d_buf(void *, T *, int, int, int, int);
T  *cpu_mt_concat_ch_buf(void *, T *, T *);
T  *cpu_mt_reduce_ch_buf(void *, T *);
T  *cpu_mt_slice_ch_buf(void *, T *, int, int);
T  *cpu_mt_chsum_buf(void *, T *);
T  *cpu_mt_affine_ch_buf(void *, T *, T *, T *);
T  *cpu_mt_dropout_buf(void *, T *, float, uint32_t);
T  *cpu_mt_bmm_buf(void *, T *, T *, int, int);
T  *cpu_mt_gather_rows_buf(void *, T *, const int *, size_t);
T  *cpu_mt_scatter_rows_buf(void *, T *, const int *, const int *, size_t);
int cpu_mt_layernorm_fwd_buf(void *, T *, T *, T *, float, T **, T **, T **);
T  *cpu_mt_layernorm_bwd_buf(void *, T *, T *, T *, T *, T *);
int cpu_mt_rnn_seq_fwd_buf(void *, T *, T *, T *, int, int, int, int, int, T **, T **);
int cpu_mt_rnn_seq_bwd_buf(void *, T *, T *, T *, int, int, int, int, int, T **, T **);
T  *cpu_mt_instance_norm_buf(void *, T *, T *, T *, float, int);
T  *cpu_mt_l2norm_ch_buf(void *, T *, T *, float);
int cpu_mt_bn_fwd_buf(void *, T *, T *, T *, float, int, T **, T **);
int cpu_mt_bn_bwd_buf(void *, T *, T *, T *, T *, T *, T **, T **, T **);
T  *cpu_mt_softmax_buf(void *, T *, T *);
int cpu_mt_instance_norm_bwd_buf(void *, T *, T *, T *, T *, float, T **, T **, T **);
T  *cpu_mt_conv2d_transpose_buf(void *, T *, T *, T *, int, int, int, int, int, int, int, float);
T  *cpu_mt_conv2d_dw_buf(void *, T *, T *, int, int, int, int, int, int, int, int, int, int);
T  *cpu_mt_conv2d_buf(void *, T *, T *, T *, int, int, int, int, int, int, int, float, int, int);
T  *cpu_mt_conv2d_dx_buf(void *, T *, T *, int, int, int, int, int, int, int, int, int, int);
T  *cpu_mt_pool2d_buf(void *, T *, T *, int, int, int, int, int, int, int, int, int, int);
int cpu_mt_deconv2d_bwd_buf(void *, T *, T *, T *, int, int, int, int, int, int, T **, T **);
int cpu_mt_optim_step_multi(void *, int, T **, T **, T **, T **, const float *, const float *, int, float, float, float, float, float, float, T **, T **, T **);
int cpu_mt_mse_mask_buf(void *, T *, T *, T *, float, T **, T **);
int cpu_mt_adam_step_buf(void *, T *, T *, T *, T *, float, float, float, float, float, float, float);
int cpu_mt_masked_loss_buf(void *, T *, T *, T *, float, T **, T **);
int cpu_mt_softmax_ce_buf(void *, T *, T *, T *, int, float, T **, T **);

/* ---- Elemento a elemento, reducciones y forma: kernel (C2); si no aplica, puente ---- */
T *mt_eltwise_binary_buf(void *c, T *A, T *B, int op) { T *Y = cu_eltwise_binary(c, A, B, op); if (Y) return Y; cu_in(A); cu_in(B); return cu_out(CPU(eltwise_binary_buf)(c, A, B, op)); }
T *mt_ew_bcast_buf(void *c, T *A, T *B, int op)       { T *Y = cu_ew_bcast(c, A, B, op); if (Y) return Y; cu_in(A); cu_in(B); return cu_out(CPU(ew_bcast_buf)(c, A, B, op)); }
T *mt_ew_unary_buf(void *c, T *A, int op, float a)    { T *Y = cu_ew_unary(c, A, op, a); if (Y) return Y; cu_in(A); return cu_out(CPU(ew_unary_buf)(c, A, op, a)); }
T *mt_reduce_buf(void *c, T *A, unsigned m, int op, int k) { T *Y = cu_reduce(c, A, m, op, k); if (Y) return Y; cu_in(A); return cu_out(CPU(reduce_buf)(c, A, m, op, k)); }
T *mt_permute_buf(void *c, T *A, const int *p)        { T *Y = cu_permute(c, A, p); if (Y) return Y; cu_in(A); return cu_out(CPU(permute_buf)(c, A, p)); }
T *mt_upsample2x_buf(void *c, T *A, int bw)           { T *Y = cu_upsample2x(c, A, bw); if (Y) return Y; cu_in(A); return cu_out(CPU(upsample2x_buf)(c, A, bw)); }
T *mt_pad_crop2d_buf(void *c, T *X, int t, int l, int oh, int ow) { T *Y = cu_pad_crop2d(c, X, t, l, oh, ow); if (Y) return Y; cu_in(X); return cu_out(CPU(pad_crop2d_buf)(c, X, t, l, oh, ow)); }
T *mt_concat_ch_buf(void *c, T *A, T *B)              { T *Y = cu_concat_ch(c, A, B); if (Y) return Y; cu_in(A); cu_in(B); return cu_out(CPU(concat_ch_buf)(c, A, B)); }
T *mt_reduce_ch_buf(void *c, T *X)                    { T *Y = cu_sum_ch(c, X); if (Y) return Y; cu_in(X); return cu_out(CPU(reduce_ch_buf)(c, X)); }
T *mt_slice_ch_buf(void *c, T *X, int c0, int cs)     { T *Y = cu_slice_ch(c, X, c0, cs); if (Y) return Y; cu_in(X); return cu_out(CPU(slice_ch_buf)(c, X, c0, cs)); }
T *mt_chsum_buf(void *c, T *X)                        { T *Y = cu_sum_ch(c, X); if (Y) return Y; cu_in(X); return cu_out(CPU(chsum_buf)(c, X)); }
T *mt_affine_ch_buf(void *c, T *X, T *S, T *B)        { T *Y = cu_affine_ch(c, X, S, B); if (Y) return Y; cu_in(X); cu_in(S); cu_in(B); return cu_out(CPU(affine_ch_buf)(c, X, S, B)); }
T *mt_dropout_buf(void *c, T *X, float p, uint32_t s) { T *Y = cu_dropout(c, X, p, s); if (Y) return Y; cu_in(X); return cu_out(CPU(dropout_buf)(c, X, p, s)); }

/* ---- Álgebra, embedding y normalización ---- */
/* matmul por lotes (C2): cuBLAS. Misma semántica que cpu_impl.c: A [..., M, K] (ta: [..., K, M]), B [..., K, N]
 * (tb: [..., N, K]); B con el mismo lote que A, o de rango 2 y compartido. Salida [lote de A..., M, N].
 * Fila mayor sobre cuBLAS (columna mayor): Y^T = op(B)^T op(A)^T, es decir gemm(opB, opA, N, M, K, B, A). */
static T *cu_bmm(void *c, T *A, T *B, int ta, int tb)
{
    if (!A || !B || A->ndims < 2 || B->ndims < 2 || A->ndims > 8 || B->ndims > 8) return NULL;
    const int na = A->ndims, nb = B->ndims;
    const int64_t ar = A->dims[na - 2], ac = A->dims[na - 1], br = B->dims[nb - 2], bc = B->dims[nb - 1];
    const int64_t M = ta ? ac : ar, K = ta ? ar : ac, K2 = tb ? bc : br, N = tb ? br : bc;
    if (K != K2 || M <= 0 || N <= 0 || K <= 0 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) return NULL;
    const int bshared = (nb == 2);
    if (!bshared) {
        if (na != nb) return NULL;
        for (int i = 0; i < na - 2; ++i) if (A->dims[i] != B->dims[i]) return NULL;
    }
    int64_t batch = 1, od[8];
    for (int i = 0; i < na - 2; ++i) { batch *= A->dims[i]; od[i] = A->dims[i]; }
    if (batch <= 0 || batch > INT32_MAX) return NULL;
    od[na - 2] = M; od[na - 1] = N;
    CUDA_Context *cx = cu_ctx(c ? c : A->ctx);
    cublasHandle_t h = cu_blas(cx);
    if (!h) return NULL;
    CU_Tmp ta_tmp, tb_tmp;
    const float *a = cu_src(cx, A, &ta_tmp), *b = a ? cu_src(cx, B, &tb_tmp) : NULL;
    T *Y = b ? cu_new_tensor(cx, na, od) : NULL;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    if (Y) {
        const float one = 1.0f, zero = 0.0f;
        st = cublasSgemmStridedBatched(h,
            tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
            (int)N, (int)M, (int)K, &one,
            b, (int)bc, bshared ? 0 : (long long)(br * bc),
            a, (int)ac, (long long)(ar * ac),
            &zero, (float*)Y->dev_buf, (int)N, (long long)(M * N), (int)batch);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[Telar CUDA] cublasSgemmStridedBatched: estado %d\n", (int)st);
            mt_tensor_free(NULL, Y); Y = NULL;
        }
    }
    if (a) cu_tmp_free(cx, &ta_tmp);
    if (b) cu_tmp_free(cx, &tb_tmp);
    return Y ? cu_launched(Y) : NULL;
}
T *mt_bmm_buf(void *c, T *A, T *B, int ta, int tb)
{
    T *Y = cu_bmm(c, A, B, ta, tb);
    if (Y) return Y;
    cu_in(A); cu_in(B); return cu_out(CPU(bmm_buf)(c, A, B, ta, tb));   /* sin memoria en la GPU: puente */
}
T *mt_gather_rows_buf(void *c, T *Tb, const int *idx, size_t n) { T *Y = cu_gather_rows(c, Tb, idx, n); if (Y) return Y; cu_in(Tb); return cu_out(CPU(gather_rows_buf)(c, Tb, idx, n)); }
T *mt_scatter_rows_buf(void *c, T *G, const int *off, const int *pos, size_t V) { T *Y = cu_scatter_rows(c, G, off, pos, V); if (Y) return Y; cu_in(G); return cu_out(CPU(scatter_rows_buf)(c, G, off, pos, V)); }
int mt_layernorm_fwd_buf(void *c, T *X, T *G, T *B, float eps, T **Y, T **M, T **R)
{
    if (cu_layernorm_fwd(c, X, G, B, eps, Y, M, R)) return 1;
    cu_in(X); cu_in(G); cu_in(B);
    if (!CPU(layernorm_fwd_buf)(c, X, G, B, eps, Y, M, R)) return 0;
    cu_out(*Y); cu_out(*M); cu_out(*R);
    return 1;
}
T *mt_layernorm_bwd_buf(void *c, T *X, T *dY, T *G, T *M, T *R)
{ T *Y = cu_layernorm_bwd(c, X, dY, G, M, R); if (Y) return Y; cu_in(X); cu_in(dY); cu_in(G); cu_in(M); cu_in(R); return cu_out(CPU(layernorm_bwd_buf)(c, X, dY, G, M, R)); }
/* LSTM / GRU fusionadas: kernel CUDA; si falla (p. ej. sin memoria), puente de CPU */
int mt_rnn_seq_fwd_buf(void *c, T *Xp, T *U, T *Bh, int cell, int rev, int N, int L, int H, T **Hs, T **Ca)
{
    if (cu_rnn_seq_fwd(c, Xp, U, Bh, cell, rev, N, L, H, Hs, Ca)) return 1;
    cu_in(Xp); cu_in(U); cu_in(Bh);
    if (!CPU(rnn_seq_fwd_buf)(c, Xp, U, Bh, cell, rev, N, L, H, Hs, Ca)) return 0;
    cu_out(*Hs); cu_out(*Ca);
    return 1;
}
int mt_rnn_seq_bwd_buf(void *c, T *dH, T *Ca, T *U, int cell, int rev, int N, int L, int H, T **dXp, T **dZh)
{
    if (cu_rnn_seq_bwd(c, dH, Ca, U, cell, rev, N, L, H, dXp, dZh)) return 1;
    cu_in(dH); cu_in(Ca); cu_in(U);
    if (!CPU(rnn_seq_bwd_buf)(c, dH, Ca, U, cell, rev, N, L, H, dXp, dZh)) return 0;
    cu_out(*dXp); cu_out(*dZh);
    return 1;
}
T *mt_instance_norm_buf(void *c, T *X, T *G, T *B, float eps, int aff) { T *Y = cu_instance_norm(c, X, G, B, eps, aff); if (Y) return Y; cu_in(X); cu_in(G); cu_in(B); return cu_out(CPU(instance_norm_buf)(c, X, G, B, eps, aff)); }
T *mt_l2norm_ch_buf(void *c, T *X, T *G, float eps)  { T *Y = cu_l2norm_ch(c, X, G, eps); if (Y) return Y; cu_in(X); cu_in(G); return cu_out(CPU(l2norm_ch_buf)(c, X, G, eps)); }
int mt_bn_fwd_buf(void *c, T *X, T *Gm, T *Bt, float eps, int relu, T **Y, T **St)
{
    if (cu_bn_fwd(c, X, Gm, Bt, eps, relu, Y, St)) return 1;
    cu_in(X); cu_in(Gm); cu_in(Bt);
    if (!CPU(bn_fwd_buf)(c, X, Gm, Bt, eps, relu, Y, St)) return 0;
    cu_out(*Y); cu_out(*St);
    return 1;
}
int mt_bn_bwd_buf(void *c, T *X, T *dY, T *Gm, T *St, T *Yr, T **dX, T **dG, T **dB)
{
    if (cu_bn_bwd(c, X, dY, Gm, St, Yr, dX, dG, dB)) return 1;
    cu_in(X); cu_in(dY); cu_in(Gm); cu_in(St); cu_in(Yr);
    if (!CPU(bn_bwd_buf)(c, X, dY, Gm, St, Yr, dX, dG, dB)) return 0;
    cu_out(*dX); cu_out(*dG); cu_out(*dB);
    return 1;
}
T *mt_softmax_buf(void *c, T *X, T *G)                { T *Y = cu_softmax(c, X, G); if (Y) return Y; cu_in(X); cu_in(G); return cu_out(CPU(softmax_buf)(c, X, G)); }
int mt_instance_norm_bwd_buf(void *c, T *X, T *dY, T *G, T *Ym, float eps, T **dX, T **dG, T **dB)
{
    if (cu_instance_norm_bwd(c, X, dY, G, Ym, eps, dX, dG, dB)) return 1;
    cu_in(X); cu_in(dY); cu_in(G); cu_in(Ym);
    if (!CPU(instance_norm_bwd_buf)(c, X, dY, G, Ym, eps, dX, dG, dB)) return 0;
    cu_out(*dX); cu_out(*dG); cu_out(*dB);
    return 1;
}

/* ---- Convolución y pooling ---- */
T *mt_conv2d_transpose_buf(void *c, T *X, T *W, T *B, int sH, int sW, int pT, int pL, int pB, int pR, int act, float ap)
{ T *Y = cu_conv2d_transpose(c, X, W, B, sH, sW, pT, pL, pB, pR, act, ap); if (Y) return Y; cu_in(X); cu_in(W); cu_in(B); return cu_out(CPU(conv2d_transpose_buf)(c, X, W, B, sH, sW, pT, pL, pB, pR, act, ap)); }
T *mt_conv2d_dw_buf(void *c, T *X, T *dY, int KH, int KW, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{ T *Y = cu_conv2d_dw(c, X, dY, KH, KW, sH, sW, pT, pL, pB, pR, dH, dW); if (Y) return Y; cu_in(X); cu_in(dY); return cu_out(CPU(conv2d_dw_buf)(c, X, dY, KH, KW, sH, sW, pT, pL, pB, pR, dH, dW)); }
T *mt_conv2d_buf(void *c, T *X, T *W, T *B, int sH, int sW, int pT, int pL, int pB, int pR, int act, float ap, int dH, int dW)
{ T *Y = cu_conv2d(c, X, W, B, sH, sW, pT, pL, pB, pR, act, ap, dH, dW); if (Y) return Y; cu_in(X); cu_in(W); cu_in(B); return cu_out(CPU(conv2d_buf)(c, X, W, B, sH, sW, pT, pL, pB, pR, act, ap, dH, dW)); }
T *mt_conv2d_dx_buf(void *c, T *dY, T *W, int H, int Wd, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{ T *Y = cu_conv2d_dx(c, dY, W, H, Wd, sH, sW, pT, pL, pB, pR, dH, dW); if (Y) return Y; cu_in(dY); cu_in(W); return cu_out(CPU(conv2d_dx_buf)(c, dY, W, H, Wd, sH, sW, pT, pL, pB, pR, dH, dW)); }
T *mt_pool2d_buf(void *c, T *X, T *dY, int mode, int kh, int kw, int sh, int sw, int pT, int pL, int OH, int OW, int incl)
{ T *Y = cu_pool2d(c, X, dY, mode, kh, kw, sh, sw, pT, pL, OH, OW, incl); if (Y) return Y; cu_in(X); cu_in(dY); return cu_out(CPU(pool2d_buf)(c, X, dY, mode, kh, kw, sh, sw, pT, pL, OH, OW, incl)); }
int mt_deconv2d_bwd_buf(void *c, T *X, T *W, T *dY, int sH, int sW, int pT, int pL, int pB, int pR, T **dX, T **dW)
{
    if (cu_deconv2d_bwd(c, X, W, dY, sH, sW, pT, pL, pB, pR, dX, dW)) return 1;
    cu_in(X); cu_in(W); cu_in(dY);
    if (!CPU(deconv2d_bwd_buf)(c, X, W, dY, sH, sW, pT, pL, pB, pR, dX, dW)) return 0;
    cu_out(*dX); cu_out(*dW);
    return 1;
}

/* ---- Pérdidas y optimizadores ---- */
int mt_optim_step_multi(void *c, int np, T **W, T **G, T **M, T **V, const float *c1, const float *c2, int mode,
                        float lr, float b1, float b2, float eps, float wd, float mom, T **Wo, T **Mo, T **Vo)
{
    if (cu_optim_step_multi(c, np, W, G, M, V, c1, c2, mode, lr, b1, b2, eps, wd, mom, Wo, Mo, Vo)) return 1;
    for (int k = 0; k < np && W && G && M && V; ++k) { cu_in(W[k]); cu_in(G[k]); cu_in(M[k]); cu_in(V[k]); }
    if (!CPU(optim_step_multi)(c, np, W, G, M, V, c1, c2, mode, lr, b1, b2, eps, wd, mom, Wo, Mo, Vo)) return 0;
    for (int k = 0; k < np; ++k) { cu_out(Wo[k]); cu_out(Mo[k]); cu_out(Vo[k]); }
    return 1;
}
int mt_mse_mask_buf(void *c, T *P, T *Tg, T *M, float inv, T **dP, T **part)
{
    if (cu_mse_mask(c, P, Tg, M, inv, dP, part)) return 1;
    cu_in(P); cu_in(Tg); cu_in(M);
    if (!CPU(mse_mask_buf)(c, P, Tg, M, inv, dP, part)) return 0;
    cu_out(*dP); cu_out(*part);
    return 1;
}
int mt_adam_step_buf(void *c, T *Th, T *Gr, T *Mo, T *Vo, float lr, float b1, float b2, float eps, float c1, float c2, float wd)
{
    if (cu_adam_step(c, Th, Gr, Mo, Vo, lr, b1, b2, eps, c1, c2, wd)) return 1;
    cu_in(Th); cu_in(Gr); cu_in(Mo); cu_in(Vo);
    if (!CPU(adam_step_buf)(c, Th, Gr, Mo, Vo, lr, b1, b2, eps, c1, c2, wd)) return 0;
    cu_wrote(Th); cu_wrote(Mo); cu_wrote(Vo);           /* en el lugar */
    return 1;
}
int mt_masked_loss_buf(void *c, T *P, T *Tg, T *M, float beta, T **dP, T **part)
{
    if (cu_masked_loss(c, P, Tg, M, beta, dP, part)) return 1;
    cu_in(P); cu_in(Tg); cu_in(M);
    if (!CPU(masked_loss_buf)(c, P, Tg, M, beta, dP, part)) return 0;
    cu_out(*dP); cu_out(*part);
    return 1;
}
int mt_softmax_ce_buf(void *c, T *Z, T *Tg, T *M, int sparse, float inv, T **dZ, T **part)
{
    if (cu_softmax_ce(c, Z, Tg, M, sparse, inv, dZ, part)) return 1;
    cu_in(Z); cu_in(Tg); cu_in(M);
    if (!CPU(softmax_ce_buf)(c, Z, Tg, M, sparse, inv, dZ, part)) return 0;
    cu_out(*dZ); cu_out(*part);
    return 1;
}
}
#undef T
#undef CPU

/* ---- Perfil, cachés y ajustes: sin efecto por ahora ---- */
static int g_cu_splitk = 1, g_cu_fast = 1, g_cu_heap = 0;

extern "C" {
void        mf_gpu_prof(int on) { MF_UNUSED(on); }
void        mf_gpu_prof_label(const char *lab) { MF_UNUSED(lab); }
int         mf_gpu_prof_snapshot(void) { return 0; }
const char *mf_gpu_prof_entry(int i, double *ms, int *n) { MF_UNUSED(i); MF_UNUSED(ms); MF_UNUSED(n); return NULL; }
int         mf_gpu_prof_tl_snapshot(void) { return 0; }
const char *mf_gpu_prof_tl_entry(int i, double *tc, double *ts, double *te) { MF_UNUSED(i); MF_UNUSED(tc); MF_UNUSED(ts); MF_UNUSED(te); return NULL; }
double      mf_host_time(void) { return cu_now(); }
void        mt_diag_op_cost(void *ctx_ptr, int n, size_t bytes, double *out)
{ MF_UNUSED(ctx_ptr); MF_UNUSED(n); MF_UNUSED(bytes); if (out) for (int i = 0; i < 9; ++i) out[i] = 0; }
void          mf_conv_cache_clear(void) { }
unsigned long mf_conv_cache_stats(void) { return 0; }
void          mf_add_cache_clear(void) { }
void          mf_prewarm_all_ctx(void *ctx_ptr, int do_sync) { MF_UNUSED(ctx_ptr); MF_UNUSED(do_sync); }
void          mf_set_auto_sync_logged(int v) { mf_set_auto_sync(v); }
int           mf_matmul_splitk(int v) { if (v >= 0) g_cu_splitk = v ? 1 : 0; return g_cu_splitk; }
int           mf_fast_paths(int v) { if (v >= 0) g_cu_fast = v ? 1 : 0; return g_cu_fast; }
int           mf_heap_set(int on) { if (on >= 0) g_cu_heap = on ? 1 : 0; return g_cu_heap; }
void          mf_heap_stats(unsigned long *from_heap, unsigned long *from_device) { if (from_heap) *from_heap = 0; if (from_device) *from_device = 0; }
}
