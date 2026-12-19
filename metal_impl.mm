// ===== metal_impl.mm (encabezado y logging unificado) =====================

// ---------- Logging (metal_impl.mm) ----------
extern "C" int g_mf_debug = 0;   // 0 = off (fast), 1 = normal logs, 2 = verbose timings
#define MLDBG(fmt, ...) do { if (g_mf_debug) NSLog((@"[MetalML] " fmt), ##__VA_ARGS__); } while(0)
// ---------------------------------------------

#ifndef OBJPTR
#define OBJPTR(o) ((__bridge const void*)(o))
#endif


// 0 = off, 1 = basic, 2 = verbose
#define LOG_BASIC(fmt, ...)   do { if (g_mf_debug >= 1) NSLog((@"%s" fmt), "", ##__VA_ARGS__); } while(0)
#define LOG_VERBOSE(fmt, ...) do { if (g_mf_debug >= 2) NSLog((@"[MetalML] " fmt), ##__VA_ARGS__); } while(0)


// === Umbrellas robustos para todos los SDKs (Intel/AMD y Apple Silicon) ===
#if __has_include(<MPSNeuralNetwork/MPSNeuralNetwork.h>)
  #import <Metal/Metal.h>
  #import <MetalPerformanceShaders/MetalPerformanceShaders.h>
  #import <MPSNeuralNetwork/MPSNeuralNetwork.h>
#else
  // SDKs antiguos: al menos los umbrellas base
  #import <Metal/Metal.h>
  #import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

#if __has_include(<MetalPerformanceShaders/MPSGraph.h>)
  #import <MetalPerformanceShaders/MPSGraph.h>
#endif

// --- Disponibilidad de MPSImageSquareRoot según SDK ---
#if __has_include(<MetalPerformanceShaders/MetalPerformanceShaders.h>)
  #include <MetalPerformanceShaders/MetalPerformanceShaders.h>
  #if defined(MPSImageSquareRoot)
    #define HAS_MPS_SQRT 1
  #else
    #define HAS_MPS_SQRT 0
  #endif
#else
  #define HAS_MPS_SQRT 0
#endif


#import <Foundation/Foundation.h>

// --- Forward declarations needed by early users (MFGetOrCreateConv, prewarm) ---
@class SimpleConvDataSource;  // declare the Objective‑C class symbol

extern "C" id mf_cached_convolution(
    id dev,
    unsigned KW, unsigned KH,
    unsigned inF, unsigned outF,
    unsigned strideW, unsigned strideH,
    int padL, int padT,
    int act_type, float act_param,
    id<MPSCNNConvolutionDataSource> dataSource);
// -----------------------------------------------------------------------------

extern "C" int  mf_get_debug(void) { return g_mf_debug; }
extern "C" void mf_set_debug(int v) {
    g_mf_debug = v ? 1 : 0;
    MLDBG("mf_set_debug: %s", g_mf_debug ? "ON" : "OFF");
}

#import "metal_impl.h"

// ============================================================================
// Perfil de GPU por etiqueta: con gpu_prof(1), cada command buffer encolado vía MF_COMMIT suma
// (GPUEndTime - GPUStartTime) bajo la etiqueta vigente (gpu_prof_label desde Perl). No sincroniza.
// ============================================================================
static int       g_mf_gpu_prof  = 0;
static NSString *g_mf_prof_label = @"(sin etiqueta)";
static NSMutableDictionary<NSString*, NSMutableArray*> *g_mf_prof_acc = nil;   // etiqueta -> [ms, n]
static NSArray<NSString*> *g_mf_prof_snap = nil;

// Línea de tiempo (2026-11-26): por command buffer, [etiqueta, envío desde la CPU, inicio y fin en la GPU], en
// segundos del reloj del sistema (GPUStartTime usa la misma base que mach_absolute_time). Muestra los huecos en que la
// GPU no trabaja y si vienen de la CPU (envío tarde) o de la GPU (empieza después del envío). gpu_prof_timeline.
#include <mach/mach_time.h>
static NSMutableArray *g_mf_prof_tl = nil;
static double mf_host_now(void)
{
  static double k = 0;
  if (!k) { mach_timebase_info_data_t tb; mach_timebase_info(&tb); k = (double)tb.numer / tb.denom * 1e-9; }
  return mach_absolute_time() * k;
}
static void mf_prof_attach(id<MTLCommandBuffer> cb)
{
  if (!g_mf_gpu_prof || !cb) return;
  NSString *lab = g_mf_prof_label;
  NSMutableDictionary *acc = g_mf_prof_acc;
  NSMutableArray *tl = g_mf_prof_tl;
  const double tc = mf_host_now();                 // se llama justo antes del commit
  [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
    const double ms = (b.GPUEndTime - b.GPUStartTime) * 1000.0;
    @synchronized (acc) {
      NSMutableArray *a = acc[lab];
      if (!a) { a = [NSMutableArray arrayWithObjects:@0.0, @0, nil]; acc[lab] = a; }
      a[0] = @([a[0] doubleValue] + ms);
      a[1] = @([a[1] intValue] + 1);
      if (tl) [tl addObject:@[ lab, @(tc), @(b.GPUStartTime), @(b.GPUEndTime) ]];
    }
  }];
}
// Contadores de la cola (diagnóstico de costo por operación): envíos, esperas de la CPU y su duración
extern "C" { unsigned long g_mf_n_commit = 0, g_mf_n_wait = 0; double g_mf_wait_ms = 0.0; }
// Lotes de operaciones (2026-11-22): con el lote activo, las ops sobre buffers (*_buf) se codifican en un
// command buffer compartido en vez de uno propio cada una. El lote se envía cuando (a) la CPU lee un tensor
// pendiente (mt_tensor_sync_host hace commit si no está encolado), (b) llega a g_mf_batch_max ops, (c) otro
// command buffer se va a enviar (MF_COMMIT envía antes el lote: conserva el orden de la cola), o (d) flush.
// (e) opcional, batch(1, 0, wait_us): si el lote lleva más de wait_us abierto, para que la GPU empiece mientras la CPU
// sigue encolando. Ayuda en ráfagas cortas (20 matmul chicos: 0,085 -> 0,036 ms c/u) pero empeora el entrenamiento
// (transformer T=8: 5,8 -> 6,8 ms por paso con 100 us), así que por defecto no hay límite (tools/diag_bmm_wait.pl).
static id<MTLCommandBuffer> g_mf_batch_cb = nil;
static int g_mf_batch_on = 1, g_mf_batch_n = 0, g_mf_batch_max = 64;
static double g_mf_batch_t0 = 0.0, g_mf_batch_wait = 0.0;
extern "C" { unsigned long g_mf_n_batch_ops = 0; }
static inline void mf_batch_flush(void)
{
  id<MTLCommandBuffer> cb = g_mf_batch_cb;
  g_mf_batch_cb = nil; g_mf_batch_n = 0;
  if (cb && cb.status == MTLCommandBufferStatusNotEnqueued) { mf_prof_attach(cb); g_mf_n_commit++; [cb commit]; }
}
#define MF_COMMIT(cb_) do { id<MTLCommandBuffer> __c = (cb_);                                   \
    if (g_mf_batch_cb && __c != g_mf_batch_cb) mf_batch_flush();                               \
    if (__c == g_mf_batch_cb) { g_mf_batch_cb = nil; g_mf_batch_n = 0; }                       \
    mf_prof_attach(__c); g_mf_n_commit++; [__c commit]; } while (0)
// command buffer para una op sobre buffers: el del lote si está activo (y es de la misma cola).
// Con gpu_prof(2) (perfil por op) cada op va en su propio command buffer, etiquetado con el nombre de la función
// que la encola: así gpu_prof_report da el tiempo de GPU por tipo de op. Las ops que no pasan por aquí (MPSGraph y
// otros caminos con su propio command buffer) quedan bajo "(otro camino)".
#define mf_op_cb(q_) mf_op_cb_f((q_), __func__)
static inline id<MTLCommandBuffer> mf_op_cb_f(id<MTLCommandQueue> q, const char *fn)
{
  if (g_mf_gpu_prof == 2) { mf_batch_flush(); g_mf_prof_label = [NSString stringWithUTF8String:fn]; return [q commandBuffer]; }
  if (!g_mf_batch_on) return [q commandBuffer];
  if (g_mf_batch_cb && (g_mf_batch_cb.status != MTLCommandBufferStatusNotEnqueued || g_mf_batch_cb.commandQueue != q))
    mf_batch_flush();
  if (!g_mf_batch_cb) { g_mf_batch_cb = [q commandBuffer]; g_mf_batch_n = 0; g_mf_batch_t0 = CFAbsoluteTimeGetCurrent(); }
  return g_mf_batch_cb;
}
// fin de una op: en el lote solo cuenta (y envía al llegar al máximo); fuera del lote, commit
static inline void mf_op_done(id<MTLCommandBuffer> cb)
{
  if (cb == g_mf_batch_cb) {
    g_mf_n_batch_ops++;
    if (++g_mf_batch_n >= g_mf_batch_max
        || (g_mf_batch_wait > 0 && CFAbsoluteTimeGetCurrent() - g_mf_batch_t0 > g_mf_batch_wait)) mf_batch_flush();
  }
  else { MF_COMMIT(cb); if (g_mf_gpu_prof == 2) g_mf_prof_label = @"(otro camino)"; }
}
// wait_us: tiempo máximo que un lote espera abierto antes de enviarse (0 = sin límite; < 0 = no cambiar)
extern "C" void mf_batch_set(int on, int max_ops, double wait_us) {
  mf_batch_flush(); g_mf_batch_on = on ? 1 : 0; if (max_ops > 0) g_mf_batch_max = max_ops;
  if (wait_us >= 0) g_mf_batch_wait = wait_us * 1e-6;
}
extern "C" void mf_batch_flush_c(void) { mf_batch_flush(); }
// Espera a que la GPU termine todo lo encolado en la cola del contexto, sin copiar datos (como torch.mps.synchronize):
// envía el lote pendiente y luego un command buffer vacío; la cola es serie, así que al completarse éste ya terminó todo.
extern "C" void mt_queue_sync(void *ctx_ptr)
{
  @autoreleasepool {
    mf_batch_flush();
    if (!ctx_ptr) return;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!q) return;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb commit];
    [cb waitUntilCompleted];
  }
}
extern "C" int  mf_batch_get(void) { return g_mf_batch_on; }

extern "C" void mf_gpu_prof(int on)
{
  @autoreleasepool {
    g_mf_gpu_prof = (on == 2) ? 2 : (on ? 1 : 0);   // 2: por op (ver mf_op_cb)
    if (on) { g_mf_prof_acc = [NSMutableDictionary new]; g_mf_prof_tl = [NSMutableArray new];
              g_mf_prof_label = on == 2 ? @"(otro camino)" : @"(sin etiqueta)"; }
  }
}
extern "C" void mf_gpu_prof_label(const char *lab)
{
  if (g_mf_gpu_prof == 2) return;                    // en el perfil por op la etiqueta la pone cada op
  @autoreleasepool { g_mf_prof_label = lab ? [NSString stringWithUTF8String:lab] : @"(sin etiqueta)"; }
}
// Toma una instantánea; devuelve el número de etiquetas. Leer con mf_gpu_prof_entry(i, &ms, &n).
extern "C" int mf_gpu_prof_snapshot(void)
{
  if (!g_mf_prof_acc) return 0;
  @synchronized (g_mf_prof_acc) { g_mf_prof_snap = [g_mf_prof_acc.allKeys copy]; }
  return (int)g_mf_prof_snap.count;
}
// línea de tiempo: copia ordenada por inicio en la GPU; leer con mf_gpu_prof_tl_entry
static NSArray *g_mf_prof_tl_snap = nil;
extern "C" int mf_gpu_prof_tl_snapshot(void)
{
  if (!g_mf_prof_tl || !g_mf_prof_acc) return 0;
  @synchronized (g_mf_prof_acc) {
    g_mf_prof_tl_snap = [g_mf_prof_tl sortedArrayUsingComparator:^NSComparisonResult(NSArray *a, NSArray *b) {
      return [a[2] compare:b[2]]; }];
  }
  return (int)g_mf_prof_tl_snap.count;
}
extern "C" const char *mf_gpu_prof_tl_entry(int i, double *tc, double *ts, double *te)
{
  if (!g_mf_prof_tl_snap || i < 0 || i >= (int)g_mf_prof_tl_snap.count) return NULL;
  NSArray *e = g_mf_prof_tl_snap[i];
  *tc = [e[1] doubleValue]; *ts = [e[2] doubleValue]; *te = [e[3] doubleValue];
  return [e[0] UTF8String];
}
extern "C" double mf_host_time(void) { return mf_host_now(); }
extern "C" const char *mf_gpu_prof_entry(int i, double *ms, int *n)
{
  if (!g_mf_prof_snap || i < 0 || i >= (int)g_mf_prof_snap.count) return NULL;
  NSString *k = g_mf_prof_snap[i];
  @synchronized (g_mf_prof_acc) {
    NSArray *a = g_mf_prof_acc[k];
    *ms = [a[0] doubleValue]; *n = [a[1] intValue];
  }
  return [k UTF8String];
}
extern "C" unsigned long g_mf_buf_promote, g_mf_buf_make, g_mf_buf_release;   // contadores diag (definidos abajo)
#include "metal_act.h"
#import <objc/message.h>  // objc_msgSend
#include <vector>
#include <algorithm>   // std::min
#include <unordered_map>
#include <mutex>
#include <cstdint>     // uint32_t
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include <stdio.h> 

// (opcional) silenciar avisos deprecados de MPS en este TU
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// --- flags locales (no toques si ya están en tu Makefile) ---
#define _act_apply metal_act_apply
#define DISABLE_MPS_POOLING 1  // 1=CPU fallback, 0=GPU
#ifndef METAL_ML_DEFAULT_SAME_IF_UNSPECIFIED
#define METAL_ML_DEFAULT_SAME_IF_UNSPECIFIED 0
#endif

// ===== FIN del bloque de encabezado ======================================


#pragma mark - Global


/* 👇 ESTE es el ÚNICO g_default_device */
static id<MTLDevice> g_default_device = nil;

// ---------------------------------------------------------------------------
// Modo de almacenamiento de los MTLBuffer (2026-11-22)
//   Memoria unificada (Apple Silicon): Shared, CPU y GPU ven la misma memoria.
//   GPU discreta (Intel + AMD): Managed, la GPU trabaja en su VRAM (~138 GB/s en una FirePro D300,
//   contra ~5 GB/s de Shared por PCIe). Exige avisar las escrituras de CPU (didModifyRange) y
//   sincronizar antes de que la CPU lea lo que escribió la GPU (synchronizeResource).
// ---------------------------------------------------------------------------
static id<MTLCommandQueue> _sharedQueueForDevice(id<MTLDevice> dev);

static inline MTLResourceOptions mf_res_opt(id<MTLDevice> d)
{
    if (!d) return MTLResourceStorageModeShared;
    if (@available(macOS 10.15, *)) { if (d.hasUnifiedMemory) return MTLResourceStorageModeShared; }
    return MTLResourceStorageModeManaged;
}

// ----------------------------------------------------------------------------
// Buffers de salida desde MTLHeap (2026-11-24). Pedir un buffer de 256 KB a Metal cuesta ~5,4 us de CPU; sacarlo de un
// heap ya reservado, ~0,3 us (tools/prof_op_cpu.pl). Solo con memoria unificada (heap compartido) y buffers de hasta
// 16 MB; si no, o si los heaps llegan a 1 GB, se pide a Metal como antes. Seguridad igual que antes: el command buffer
// retiene los buffers que usa, así que la memoria vuelve al heap recién cuando la GPU terminó con ella; el heap rastrea
// dependencias (hazard tracking). OJO: a diferencia de newBufferWithLength, el contenido NO viene en cero; usar solo
// donde el kernel escribe toda la salida. heap_alloc(0) desde Perl vuelve a newBufferWithLength (para comparar).
// ----------------------------------------------------------------------------
static int g_mf_heap_on = 1;
// atajos de índice en ew_bcast y reducción corta de un hilo por salida (2026-11-24); fast_paths(0) vuelve al
// cálculo general, para comparar
static int g_mf_fast = 1;
extern "C" int mf_fast_paths(int v) { if (v >= 0) g_mf_fast = v ? 1 : 0; return g_mf_fast; }
static NSMutableArray<id<MTLHeap>> *g_mf_heaps = nil;
extern "C" { unsigned long g_mf_n_heap_buf = 0, g_mf_n_dev_buf = 0; }
extern "C" int mf_heap_set(int on) { if (on >= 0) g_mf_heap_on = on ? 1 : 0; return g_mf_heap_on; }
extern "C" void mf_heap_stats(unsigned long *h, unsigned long *d) { if (h) *h = g_mf_n_heap_buf; if (d) *d = g_mf_n_dev_buf; }
static id<MTLBuffer> mf_out_buf(id<MTLDevice> dev, size_t bytes)
{
  if (!bytes) bytes = 4;
  if (g_mf_heap_on && bytes <= (16u << 20) && dev.hasUnifiedMemory) {
    if (!g_mf_heaps) g_mf_heaps = [NSMutableArray new];
    size_t total = 0;
    for (id<MTLHeap> h in g_mf_heaps) {
      if (h.device != dev) continue;
      total += h.size;
      if ([h maxAvailableSizeWithAlignment:256] >= bytes) {
        id<MTLBuffer> b = [h newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) { g_mf_n_heap_buf++; return b; }
      }
    }
    if (total + (64u << 20) <= (1u << 30)) {
      MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
      hd.storageMode = MTLStorageModeShared;
      hd.size = 64u << 20;
      if (@available(macOS 10.15, *)) hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
      id<MTLHeap> h = [dev newHeapWithDescriptor:hd];
      if (h) {
        [g_mf_heaps addObject:h];
        id<MTLBuffer> b = [h newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) { g_mf_n_heap_buf++; return b; }
      }
    }
  }
  g_mf_n_dev_buf++;
  return [dev newBufferWithLength:bytes options:mf_res_opt(dev)];
}

// GPU -> CPU: deja [b contents] al día (no hace nada si el buffer no es Managed). Espera.
static void mf_managed_to_cpu(id<MTLBuffer> b)
{
    if (!b || b.storageMode != MTLStorageModeManaged) return;
    @autoreleasepool {
        mf_batch_flush();                                   // lo que escribe b puede estar en el lote
        id<MTLCommandBuffer> cb = [_sharedQueueForDevice(b.device) commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl synchronizeResource:b];
        [bl endEncoding];
        [cb commit];
        const CFAbsoluteTime w0 = CFAbsoluteTimeGetCurrent();
        [cb waitUntilCompleted];
        g_mf_n_wait++; g_mf_wait_ms += (CFAbsoluteTimeGetCurrent() - w0) * 1000.0;   // GPU discreta: espera VRAM -> CPU
    }
}

// CPU -> GPU: avisa que la CPU escribió [b contents] en [off, off+len).
static inline void mf_managed_cpu_wrote(id<MTLBuffer> b, size_t off, size_t len)
{
    if (b && b.storageMode == MTLStorageModeManaged && len) [b didModifyRange:NSMakeRange(off, len)];
}


/* 👇 Estos son los NUEVOS globals que faltaban */

id<MTLCommandBuffer> g_mf_last_cb = nil;   // último CB que vimos
int g_mf_auto_sync = 0;                    // 0 = async por defecto (mejor throughput); usa mf_set_auto_sync(1) para modo seguro

// unified sync macro for ops that used to force waitUntilCompleted
#ifndef MF_SYNC_CB
#define MF_SYNC_CB(_cb_) \
    do { \
        if (g_mf_auto_sync && (_cb_)) { \
            double __t0 = CFAbsoluteTimeGetCurrent(); \
            [_cb_ waitUntilCompleted]; \
            double __t1 = CFAbsoluteTimeGetCurrent(); \
            MLDBG("waitUntilCompleted: %.3f ms", (__t1-__t0)*1000.0); \
        } \
        g_mf_last_cb = (_cb_); \
    } while (0)
#endif


// (2026-11-22) Sin frames: cada op usa su command buffer o el lote (mf_op_cb); ver mf_batch_*.



extern "C" int mf_get_auto_sync(void) {
    return g_mf_auto_sync;
}

extern "C" void mf_set_auto_sync(int v) {
    g_mf_auto_sync = v ? 1 : 0;
}

extern "C" void mf_set_auto_sync_logged(int v) {
    v = v ? 1 : 0;
    if (g_mf_debug >= 1) MLDBG("mf_set_auto_sync: %s", v ? "SYNC-ON (waitUntilCompleted)" : "ASYNC (no wait)");
    mf_set_auto_sync(v);
}

/* flush explícito desde Perl */
extern "C" void mf_flush_last_cb(void)
{
    @autoreleasepool {
        mf_batch_flush();

        id<MTLCommandBuffer> cb = g_mf_last_cb;
        g_mf_last_cb = nil;  // consumirlo una sola vez

        if (cb) {
            double t0 = CFAbsoluteTimeGetCurrent();
            [cb waitUntilCompleted];  // <- NO usar MF_SYNC_CB aquí
            // MF_SYNC_CB(cb);   // NO: reescribiría g_mf_last_cb con un CB ya consumido y confunde el tracking.
            double t1 = CFAbsoluteTimeGetCurrent();
            MLDBG("mf_flush_last_cb: wait=%.3f ms", (t1 - t0)*1000.0);
        }
    }
}

// ---------------------------------------------------------------------------

// --- helpers de commit (async, solo tracking) -------------------------
static inline void mf_commit_cb(id<MTLCommandBuffer> cb) {
    if (!cb) return;
    MF_COMMIT(cb);
    g_mf_last_cb = cb;   // solo recordamos; el wait (si aplica) lo hará MF_SYNC_CB en el caller
#if METAL_ML_DEBUG
    MLDBG("commit CB (async) ok");
#endif
}


// --- readback sincrónico a host ------------------------------------------
// Toda función que copie un MTLBuffer a memoria de host DEBE llamar esto
// antes del memcpy: garantiza que la GPU terminó de escribir el buffer,
// independiente de g_mf_auto_sync.
static inline void mf_readback_sync(id<MTLCommandBuffer> cb) {
    if (cb) {
        if ([cb status] == MTLCommandBufferStatusNotEnqueued) MF_COMMIT(cb);
        [cb waitUntilCompleted];
    }
    g_mf_last_cb = nil;   // cola en orden: todo lo anterior ya terminó
}
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------


// NOTE (Telar):
//  - The only convolution cache in use is the C++ unordered_map&lt;ConvKey, id&gt; g_conv_cache.
//  - Legacy Objective‑C NSMapTable caches (gConvCache/gINCache) and their helpers have been removed
//    to reduce overhead and confusion. Do not reintroduce them.
//  - Use mf_cached_convolution(...) or MFGetOrCreateConv(...) for all conv creation &amp; reuse.
//  - Padding is handled at encode time; the cache key ignores padding.
// ======= Convolution cache (avoid rebuilding ops each forward) =======

#pragma mark - SimpleConvDataSource (public interface ahead of use)

/* Public interface so callers above can send +alloc/-init messages */
@interface SimpleConvDataSource : NSObject <MPSCNNConvolutionDataSource, NSCopying> {
@public
    MPSCNNConvolutionDescriptor *_desc;
    float *_weightsOHWI;   // OHWI float32
    float *_bias;          // [Cout] o NULL
    NSString *_label;
    id<MTLDevice> _dev;
    int _KH, _KW, _Cin, _Cout;
}
- (instancetype)initWithDevice:(id<MTLDevice>)dev
                            KH:(int)KH KW:(int)KW
                           Cin:(int)Cin Cout:(int)Cout
                    weightsKHWC:(const float *)wKHWC   // KH,KW,Cin,Cout
                           bias:(const float *)biasOrNull;
@end
static __attribute__((unused)) MPSCNNConvolution*
MFGetOrCreateConv(id<MTLDevice> device,
                  NSUInteger KW, NSUInteger KH,
                  NSUInteger Cin, NSUInteger Cout,
                  NSUInteger sW, NSUInteger sH,
                  NSUInteger padL, NSUInteger padT,
                  id neuronOrNil,
                  const float *w_khwc,   // KH,KW,Cin,Cout (HWIO)
                  const float *biasNullable)
{
    // Map neuron -> act_type/param for unified keying (extend if you add more)
    int   act_type  = 0;
    float act_param = 0.0f;
    if ([neuronOrNil isKindOfClass:[MPSCNNNeuronReLU class]]) {
        act_type = 1; // ReLU
    }

    // Build a temporary data source (HWIO -> OHWI). The convolution object will
    // be cached by mf_cached_convolution; the DS can be released afterwards.
    id ds = [[SimpleConvDataSource alloc] initWithDevice:device
                                                     KH:(int)KH KW:(int)KW
                                                    Cin:(int)Cin Cout:(int)Cout
                                             weightsKHWC:w_khwc
                                                    bias:biasNullable];

    id conv = mf_cached_convolution(device,
                                    (unsigned)KW, (unsigned)KH,
                                    (unsigned)Cin, (unsigned)Cout,
                                    (unsigned)sW, (unsigned)sH,
                                    (int)padL, (int)padT,
                                    act_type, act_param,
                                    (id<MPSCNNConvolutionDataSource>)ds);
    return (MPSCNNConvolution *)conv;
}


// Forward declarations for functions implemented later
static MPSCNNConvolutionDescriptor* MakeConvDesc(NSUInteger KW, NSUInteger KH,
                                                 NSUInteger inF, NSUInteger outF,
                                                 id neuronOrNil);
static id MakeNeuronOp(id<MTLDevice> dev, int act_type, float act_param);

// --- Added forward declarations (required by prewarm and early callers) ---
static bool ensure_in_pipelines(id<MTLDevice> dev, NSError **err);
static id<MTLComputePipelineState> get_relu_bw_inplace_ps(id<MTLDevice> dev);
// --- FWD decls needed earlier ---
extern "C" id mf_cached_add(id dev);
@class SimpleConvDataSource;
// -------------------------------------------------------------------------

// ======= Convolution cache (avoid rebuilding ops each forward) =======
// NOTE: Convolution cache now uses a single C++ unordered_map (g_conv_cache).
// Do NOT reintroduce Objective‑C containers (NSMapTable/NSMutableDictionary) for this purpose.
struct ConvKey {
    uintptr_t dev;   // device identity
    uint32_t KW, KH;
    uint32_t inF, outF;
    uint32_t strideW, strideH;
    int32_t  act_type;
    uint32_t act_param_bits; // bit-cast of float
    bool operator==(const ConvKey& o) const {
        return dev==o.dev && KW==o.KW && KH==o.KH && inF==o.inF && outF==o.outF
            && strideW==o.strideW && strideH==o.strideH
            && act_type==o.act_type && act_param_bits==o.act_param_bits;
    }
};
struct ConvKeyHash {
    size_t operator()(const ConvKey& k) const noexcept {
        uint64_t x = k.dev
                   ^ (uint64_t(k.KW) << 1)
                   ^ (uint64_t(k.KH) << 7)
                   ^ (uint64_t(k.inF) << 13)
                   ^ (uint64_t(k.outF) << 19)
                   ^ (uint64_t(k.strideW) << 23)
                   ^ (uint64_t(k.strideH) << 27)
                   ^ (uint64_t(k.act_type) << 39)
                   ^ (uint64_t(k.act_param_bits) << 43);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return (size_t)x;
    }
};

static std::unordered_map<ConvKey, id, ConvKeyHash> g_conv_cache;
static std::mutex g_conv_cache_mu;

// Clear function to release retained objects in the convolution cache
extern "C" void mf_conv_cache_clear(void) {
    std::lock_guard<std::mutex> lk(g_conv_cache_mu);
    for (auto &kv : g_conv_cache) {
        CFRelease((__bridge CFTypeRef)kv.second);
    }
    g_conv_cache.clear();
    if (g_mf_debug >= 1) MLDBG("Conv cache cleared");
    if (g_mf_debug >= 1) MLDBG("Conv cache cleared (dev=%p)", OBJPTR(g_default_device));
}

// Report convolution cache size at runtime
extern "C" unsigned long mf_conv_cache_stats(void) {
    std::lock_guard<std::mutex> lk(g_conv_cache_mu);
    MLDBG("Conv cache size: %lu", (unsigned long)g_conv_cache.size());
    return (unsigned long)g_conv_cache.size();
}

static inline uint32_t _bitcast_f32_to_u32(float f) {
    union { float f; uint32_t u; } v{f};
    return v.u;
}

// Factory that reuses MPSCNNConvolution by key.
static id _mf_get_or_make_conv(id<MTLDevice> dev,
                               NSUInteger KW, NSUInteger KH,
                               NSUInteger inF, NSUInteger outF,
                               NSUInteger strideW, NSUInteger strideH,
                               NSInteger padL, NSInteger padT,
                               int act_type, float act_param,
                               id<MPSCNNConvolutionDataSource> dataSource)
{
    ConvKey key;
    key.dev = (uintptr_t)dev;
    key.KW = (uint32_t)KW; key.KH = (uint32_t)KH;
    key.inF = (uint32_t)inF; key.outF = (uint32_t)outF;
    key.strideW = (uint32_t)strideW; key.strideH = (uint32_t)strideH;
    key.act_type = act_type;
    key.act_param_bits = _bitcast_f32_to_u32(act_param);

    if (g_mf_debug >= 2) {
        MLDBG("Conv key ignores padding (applied at encode): KW=%lu KH=%lu inF=%lu outF=%lu s=%lux%lu act=%d",
              (unsigned long)KW,(unsigned long)KH,(unsigned long)inF,(unsigned long)outF,
              (unsigned long)strideW,(unsigned long)strideH, act_type);
    }

    {
        std::lock_guard<std::mutex> lk(g_conv_cache_mu);
        auto it = g_conv_cache.find(key);
        if (it != g_conv_cache.end()) {
            if (g_mf_debug >= 2) {
                MLDBG("Conv cache HIT: dev=%p KW=%lu KH=%lu inF=%lu outF=%lu s=%lux%lu pad=%ld,%ld act=%d",
                      OBJPTR(dev),
                      (unsigned long)KW, (unsigned long)KH, (unsigned long)inF, (unsigned long)outF,
                      (unsigned long)strideW, (unsigned long)strideH, (long)padL, (long)padT, act_type);
            }
            return it->second; // reuse
        }
    }

    // Build neuron/descriptor in a robust way (uses your MakeConvDesc/MakeNeuronOp)
    id neuron = MakeNeuronOp(dev, act_type, act_param);
    MPSCNNConvolutionDescriptor *desc = MakeConvDesc(KW, KH, inF, outF, neuron);
    if (!desc) {
        MLDBG("get_or_make_conv: MakeConvDesc failed (KW=%lu,KH=%lu,inF=%lu,outF=%lu)",
              (unsigned long)KW,(unsigned long)KH,(unsigned long)inF,(unsigned long)outF);
        return nil;
    }

    if (g_mf_debug >= 1) MLDBG("Conv cache MISS: KW=%lu KH=%lu inF=%lu outF=%lu s=%lux%lu pad=%ld,%ld act=%d",
    (unsigned long)KW,(unsigned long)KH,(unsigned long)inF,(unsigned long)outF,
    (unsigned long)strideW,(unsigned long)strideH,(long)padL,(long)padT, act_type);

    if (g_mf_debug >= 2) MLDBG("Conv MISS detail: dataSource=%p", (__bridge const void*)dataSource);

    // Set strides/padding if properties exist
    if ([desc respondsToSelector:@selector(setStrideInPixelsX:)]) {
        ((void(*)(id,SEL,NSUInteger))objc_msgSend)(desc, @selector(setStrideInPixelsX:), strideW);
        ((void(*)(id,SEL,NSUInteger))objc_msgSend)(desc, @selector(setStrideInPixelsY:), strideH);
    }
    if ([desc respondsToSelector:@selector(setPadding:)]){
        // If you have an enum for SAME/VALID, keep as-is; here we use explicit offset on encode.
    }

    id conv = nil;
    // Prefer initWithDevice:weights: (new APIs)
    SEL selNew = NSSelectorFromString(@"initWithDevice:weights:");
    if ([NSClassFromString(@"MPSCNNConvolution") instancesRespondToSelector:selNew]) {
        conv = ((id(*)(id,SEL,id<MTLDevice>, id))objc_msgSend)(
            [NSClassFromString(@"MPSCNNConvolution") alloc],
            selNew, dev, dataSource);
    } else {
        // Fallback to initWithDevice:convolutionDescriptor:... if needed
        SEL selOld = NSSelectorFromString(@"initWithDevice:convolutionDescriptor:kernelWeights:biasTerms:flags:");
        if ([NSClassFromString(@"MPSCNNConvolution") instancesRespondToSelector:selOld]) {
            // Extract raw pointers from dataSource
            float *w = (float *)[dataSource weights];
            float *b = (float *)[dataSource biasTerms];
            conv = ((id(*)(id,SEL,id<MTLDevice>, id, const float*, const float*, NSUInteger))objc_msgSend)(
                [NSClassFromString(@"MPSCNNConvolution") alloc], selOld, dev, desc, w, b, 0);
        }
    }
    if (!conv) {
        MLDBG("get_or_make_conv: failed to create MPSCNNConvolution");
        return nil;
    }
    if (g_mf_debug >= 2) MLDBG("Conv create: KW=%lu KH=%lu inF=%lu outF=%lu s=%lux%lu pad=%ld,%ld act=%d",
                                (unsigned long)KW,(unsigned long)KH,(unsigned long)inF,(unsigned long)outF,
                                (unsigned long)strideW,(unsigned long)strideH,(long)padL,(long)padT, act_type);

    CFRetain((__bridge CFTypeRef)conv);
    {
        std::lock_guard<std::mutex> lk(g_conv_cache_mu);
        g_conv_cache.emplace(key, conv);
    }
    if (g_mf_debug >= 2) MLDBG("Conv cache MISS (stored & retained)");
    return conv;
}

// C-callable wrapper (usable from other TU)
extern "C" id mf_cached_convolution(id dev,
                                    unsigned KW, unsigned KH,
                                    unsigned inF, unsigned outF,
                                    unsigned strideW, unsigned strideH,
                                    int padL, int padT,
                                    int act_type, float act_param,
                                    id<MPSCNNConvolutionDataSource> dataSource) {
    return _mf_get_or_make_conv((id<MTLDevice>)dev, KW, KH, inF, outF,
                                strideW, strideH, padL, padT,
                                act_type, act_param, dataSource);
}

// --- Prewarm: ensure a convolution op is created and stored in cache ---
extern "C" id mf_prewarm_conv(id dev,
                              unsigned KW, unsigned KH,
                              unsigned inF, unsigned outF,
                              unsigned strideW, unsigned strideH,
                              int padL, int padT,
                              int act_type, float act_param,
                              id<MPSCNNConvolutionDataSource> dataSource)
{
    return _mf_get_or_make_conv((id<MTLDevice>)dev, KW, KH, inF, outF,
                                strideW, strideH, padL, padT,
                                act_type, act_param, dataSource);
}

// --- Prewarm helper from raw KH,KW,Cin,Cout (public HWIO) weights ---------
// This builds a temporary SimpleConvDataSource (reorders HWIO -> OHWI),
// calls the cached factory, and then releases the temporary data source.




// === Simple cached Elementwise Add (MPSImageAdd) ============================
static id g_add_op = nil;
static std::mutex g_add_mu;

extern "C" id mf_cached_add(id dev) {
    id<MTLDevice> d = (id<MTLDevice>)dev;
    if (!d) return nil;
    std::lock_guard<std::mutex> lk(g_add_mu);
    if (g_add_op) return g_add_op;

    Class addCls = NSClassFromString(@"MPSImageAdd");
    if (addCls && [addCls instancesRespondToSelector:@selector(initWithDevice:)]) {
        id add = ((id(*)(id,SEL,id<MTLDevice>))objc_msgSend)([addCls alloc], @selector(initWithDevice:), d);
        if (add) {
            CFRetain((__bridge CFTypeRef)add);
            g_add_op = add;
            if (g_mf_debug >= 1) MLDBG("MPSImageAdd cached (singleton)");
            return g_add_op;
        }
    }
    if (g_mf_debug >= 1) MLDBG("MPSImageAdd not available on this SDK/runtime");
    return nil;
}

extern "C" void mf_add_cache_clear(void) {
    std::lock_guard<std::mutex> lk(g_add_mu);
    if (g_add_op) {
        CFRelease((__bridge CFTypeRef)g_add_op);
        g_add_op = nil;
        if (g_mf_debug >= 1) MLDBG("Add cache cleared");
    }
}

// ====================================================================

// --- Compute-based Add fallback for NHWC RGBA32F array textures ---
#pragma mark - Add Array (NHWC RGBA32F)

// Forward declaration for fast-path add (R/RG 2D textures)
extern "C" bool mf_encode_add_tex(id dev, id q,
                                   id<MTLTexture> A,
                                   id<MTLTexture> B,
                                   id<MTLTexture> Y,
                                   int H, int W, int C);
static const char* program_source_add_array = R"MSL(
#include <metal_stdlib>
using namespace metal;

// Adds two NHWC tensors stored as RGBA32F 2D array textures (by slices of 4 channels)
// Supports arbitrary C via masking in the last slice
struct AddArrParams {
    uint W, H;
    uint slices;    // ceil(C/4)
    uint channels;  // C real
};

kernel void add_rgba32f_array(
    texture2d_array<float, access::read>  A   [[texture(0)]],
    texture2d_array<float, access::read>  B   [[texture(1)]],
    texture2d_array<float, access::write> Y   [[texture(2)]],
    constant AddArrParams&                P   [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint x = gid.x, y = gid.y, s = gid.z;
    if (x >= P.W || y >= P.H || s >= P.slices) return;

    float4 a = A.read(uint2(x,y), s);
    float4 b = B.read(uint2(x,y), s);
    float4 v = a + b;

    // mask components that exceed C in the last slice
    const uint cBase = s * 4u;
    if (cBase + 0u >= P.channels) v.x = 0.0;
    if (cBase + 1u >= P.channels) v.y = 0.0;
    if (cBase + 2u >= P.channels) v.z = 0.0;
    if (cBase + 3u >= P.channels) v.w = 0.0;

    Y.write(v, uint2(x,y), s);
}
)MSL";

// Host mirror of the MSL struct AddArrParams used by add_rgba32f_array
// Keep field order and sizes identical to the Metal shader
#ifndef MF_ADDARRPARAMS_HOST_DEFINED
#define MF_ADDARRPARAMS_HOST_DEFINED 1
typedef struct AddArrParams {
    uint32_t W;
    uint32_t H;
    uint32_t slices;    // ceil(C/4)
    uint32_t channels;  // real C
} AddArrParams;
#endif

static id<MTLLibrary> gAddArrLib = nil;
static id<MTLComputePipelineState> gPSAddArr = nil;

static id<MTLComputePipelineState> get_add_array_ps(id<MTLDevice> dev) {
    if (gPSAddArr && gPSAddArr.device != dev) { gPSAddArr = nil; gAddArrLib = nil; }   // otra GPU
    if (gPSAddArr) return gPSAddArr;
    NSError *err = nil;
    if (!gAddArrLib) {
        gAddArrLib = [dev newLibraryWithSource:[NSString stringWithUTF8String:program_source_add_array]
                                       options:nil error:&err];
        if (!gAddArrLib || err) {
            MLDBG("add_rgba32f_array: library compile failed: %s",
                  err ? [[err.localizedDescription description] UTF8String] : "(nil)");
            return nil;
        }
    }
    id<MTLFunction> fn = [gAddArrLib newFunctionWithName:@"add_rgba32f_array"];
    if (!fn) { MLDBG("add_rgba32f_array: function not found"); return nil; }
    gPSAddArr = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!gPSAddArr || err) {
        MLDBG("add_rgba32f_array: pipeline build failed: %s",
              err ? [[err.localizedDescription description] UTF8String] : "(nil)");
        return nil;
    }
    return gPSAddArr;
}

// --- Prewarm: cache MPSImageAdd and compile compute add-array pipeline ---
extern "C" void mf_prewarm_add(id dev)
{
    id<MTLDevice> d = (id<MTLDevice>)dev;
    // Force-create MPSImageAdd singleton if available
    (void)mf_cached_add(dev);
    // Compile compute pipeline for array (RGBA32F 2D array) fast path
    (void)get_add_array_ps(d);
}



// ========= MaxPool Compute Shaders (MSL) =========
// Cubrimos: 
//  - C=1 (R32F)           -> kernel: maxpool_valid_2d_r32f
//  - C=2 (RG32F)          -> kernel: maxpool_valid_2d_rg32f
//  - C>=3 (RGBA32F array) -> kernel: maxpool_valid_2darray_rgba32f
static NSString* kMaxPoolKernelsMSL = @R"MSL(

using namespace metal;

struct PoolParams {
    uint poolW, poolH;
    uint strideW, strideH;
    uint inW, inH;
    uint outW, outH;
};

/* =========================
   C = 1 (R32F)  -> usar texture2d<float>
   read() devuelve float4; usar .r
   ========================= */
kernel void maxpool_valid_2d_r32f(
    texture2d<float, access::read>   inTex   [[texture(0)]],
    texture2d<float, access::write>  outTex  [[texture(1)]],
    constant PoolParams&             P       [[buffer(0)]],
    uint2                            gid     [[thread_position_in_grid]]
){
    if (gid.x >= P.outW || gid.y >= P.outH) return;

    const uint baseX = gid.x * P.strideW;
    const uint baseY = gid.y * P.strideH;

    float m = -FLT_MAX;

    for (uint ph = 0; ph < P.poolH; ++ph) {
        const uint iy = baseY + ph;
        for (uint pw = 0; pw < P.poolW; ++pw) {
            const uint ix = baseX + pw;
            float4 v4 = inTex.read(uint2(ix, iy)); // siempre float4
            float  v  = v4.r;                      // canal R
            m = (v > m) ? v : m;
        }
    }

    // write() espera float4; ponemos m en .r, resto 0
    outTex.write(float4(m, 0.0, 0.0, 0.0), gid);
}

/* =========================
   C = 2 (RG32F) -> texture2d<float>
   read() devuelve float4; usar .rg
   ========================= */
kernel void maxpool_valid_2d_rg32f(
    texture2d<float, access::read>   inTex   [[texture(0)]],
    texture2d<float, access::write>  outTex  [[texture(1)]],
    constant PoolParams&             P       [[buffer(0)]],
    uint2                            gid     [[thread_position_in_grid]]
){
    if (gid.x >= P.outW || gid.y >= P.outH) return;

    const uint baseX = gid.x * P.strideW;
    const uint baseY = gid.y * P.strideH;

    float2 m = float2(-FLT_MAX, -FLT_MAX);

    for (uint ph = 0; ph < P.poolH; ++ph) {
        const uint iy = baseY + ph;
        for (uint pw = 0; pw < P.poolW; ++pw) {
            const uint ix = baseX + pw;
            float2 v = inTex.read(uint2(ix, iy)).rg; // tomar RG
            m = max(m, v);
        }
    }

    // write() float4: m en .rg, resto 0
    outTex.write(float4(m.x, m.y, 0.0, 0.0), gid);
}

/* =========================
   C >= 3 (RGBA32F en 2DArray)
   -> texture2d_array<float>, read()/write() float4 por slice
   ========================= */
struct PoolParamsArr {
    uint poolW, poolH;
    uint strideW, strideH;
    uint inW, inH;
    uint outW, outH;
    uint numSlices; // ceil(C/4)
    uint channels;  // C real
};

kernel void maxpool_valid_2darray_rgba32f(
    texture2d_array<float, access::read>   inTex   [[texture(0)]],
    texture2d_array<float, access::write>  outTex  [[texture(1)]],
    constant PoolParamsArr&                P       [[buffer(0)]],
    uint2                                  gid     [[thread_position_in_grid]]
){
    if (gid.x >= P.outW || gid.y >= P.outH) return;

    const uint baseX = gid.x * P.strideW;
    const uint baseY = gid.y * P.strideH;

    for (uint s = 0; s < P.numSlices; ++s) {
        float4 m = float4(-FLT_MAX);

        for (uint ph = 0; ph < P.poolH; ++ph) {
            const uint iy = baseY + ph;
            for (uint pw = 0; pw < P.poolW; ++pw) {
                const uint ix = baseX + pw;
                float4 v = inTex.read(uint2(ix, iy), s);
                m = max(m, v);
            }
        }

        // Limpia componentes que exceden C real en el último slice
        const uint cBase = s * 4;
        const uint rem = (P.channels > cBase) ? (P.channels - cBase) : 0;
        if (rem == 0) break;

        float4 outv = m;
        if (rem < 4) {
            if (rem == 3) outv.w = 0.0;
            else if (rem == 2) { outv.z = 0.0; outv.w = 0.0; }
            else if (rem == 1) { outv.y = 0.0; outv.z = 0.0; outv.w = 0.0; }
        }
        outTex.write(outv, gid, s);
    }
}

)MSL";


// ----  NUEVO C=1, C=2, C=5, C=9, C=13 en x86_64 y arm64  -------
static const char* program_source_upsample = R"MSL(
#include <metal_stdlib>
using namespace metal;

/* Parámetros */
struct Params2D {
    uint inW, inH, outW, outH;
};

struct ParamsArr {
    Params2D P;
    uint slices;
    uint channels;  // C total (para enmascarar último slice)
};

/* -------- C = 1  (R32F 2D) -------- */
kernel void upsample2x_r32f(
    texture2d<float, access::read>  inTex  [[texture(0)]],
    texture2d<float, access::write> outTex [[texture(1)]],
    constant Params2D& P [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.outH) return;

    const uint ix = gid.x >> 1;  // floor(x/2)
    const uint iy = gid.y >> 1;  // floor(y/2)

    const float4 v4 = inTex.read(uint2(ix, iy));
    const float  r  = v4.r;
    outTex.write(float4(r, 0.0, 0.0, 0.0), gid);
}

/* -------- C = 2  (RG32F 2D) -------- */
kernel void upsample2x_rg32f(
    texture2d<float, access::read>  inTex  [[texture(0)]],
    texture2d<float, access::write> outTex [[texture(1)]],
    constant Params2D& P [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.outW || gid.y >= P.outH) return;

    const uint ix = gid.x >> 1;
    const uint iy = gid.y >> 1;

    const float4 v4 = inTex.read(uint2(ix, iy));
    const float2 rg = float2(v4.r, v4.g);
    outTex.write(float4(rg.x, rg.y, 0.0, 0.0), gid);
}

/* -------- C >= 4  (RGBA32F 2DArray) -------- */
kernel void upsample2x_rgba32f_array(
    texture2d_array<float, access::read>  inTex  [[texture(0)]],
    texture2d_array<float, access::write> outTex [[texture(1)]],
    constant ParamsArr& A [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint ox = gid.x, oy = gid.y, slice = gid.z;
    if (ox >= A.P.outW || oy >= A.P.outH || slice >= A.slices) return;

    const uint ix = ox >> 1;
    const uint iy = oy >> 1;

    /* leemos RGBA del slice */
    const float4 v = inTex.read(uint2(ix, iy), slice);

    /* enmascarado para último slice (si C no múltiplo de 4) */
    float4 outv = v;
    const uint baseC = slice * 4u;

    if (baseC + 0u >= A.channels) outv.x = 0.0;
    if (baseC + 1u >= A.channels) outv.y = 0.0;
    if (baseC + 2u >= A.channels) outv.z = 0.0;
    if (baseC + 3u >= A.channels) outv.w = 0.0;

    outTex.write(outv, uint2(ox, oy), slice);
}

// =====================
// BACKWARD
// =====================

/* dX[h,w,c] = sum dY[2h+dy, 2w+dx, c] para dy,dx en {0,1} */
struct Up2xBwdParams {
    uint W;   // in width
    uint H;   // in height
};

// ---- C==1: R32F ----
kernel void upsample2x_bwd_r32f(
    texture2d<float, access::read>  dY   [[texture(0)]],  // (OH x OW)
    texture2d<float, access::write> dX   [[texture(1)]],  // ( H x  W)
    constant Up2xBwdParams& P            [[buffer(0)]],
    uint2 gid                             [[thread_position_in_grid]]
)
{
    if (gid.x >= P.W || gid.y >= P.H) return;

    const uint2 s0 = uint2(gid.x * 2u, gid.y * 2u);
    const uint2 s1 = uint2(s0.x + 1u,  s0.y);
    const uint2 s2 = uint2(s0.x,       s0.y + 1u);
    const uint2 s3 = uint2(s0.x + 1u,  s0.y + 1u);

    float v = dY.read(s0).x
            + dY.read(s1).x
            + dY.read(s2).x
            + dY.read(s3).x;

    dX.write(float4(v,0,0,0), gid); // solo R importa
}

// ---- C==2: RG32F ----
kernel void upsample2x_bwd_rg32f(
    texture2d<float, access::read>  dY   [[texture(0)]], // (OH x OW) RG en .xy
    texture2d<float, access::write> dX   [[texture(1)]], // ( H x  W) RG en .xy
    constant Up2xBwdParams& P            [[buffer(0)]],
    uint2 gid                             [[thread_position_in_grid]]
)
{
    if (gid.x >= P.W || gid.y >= P.H) return;

    const uint2 s0 = uint2(gid.x * 2u, gid.y * 2u);
    const uint2 s1 = uint2(s0.x + 1u,  s0.y);
    const uint2 s2 = uint2(s0.x,       s0.y + 1u);
    const uint2 s3 = uint2(s0.x + 1u,  s0.y + 1u);

    float2 v = dY.read(s0).xy
             + dY.read(s1).xy
             + dY.read(s2).xy
             + dY.read(s3).xy;

    dX.write(float4(v,0,0), gid); // RG en xy
}

// ---- C>=3: RGBA32F (2D Array por slices de 4) ----
struct Up2xBwdArrParams {
    Up2xBwdParams P;
    uint slices;    // ceil(C/4)
    uint channels;  // C
};

kernel void upsample2x_bwd_rgba32f_array(
    texture2d_array<float, access::read>  dY  [[texture(0)]], // (OH x OW) x slices
    texture2d_array<float, access::write> dX  [[texture(1)]], // ( H x  W) x slices
    constant Up2xBwdArrParams& A              [[buffer(0)]],
    uint3 gid                                  [[thread_position_in_grid]]
)
{
    const uint x = gid.x, y = gid.y, slice = gid.z;
    if (x >= A.P.W || y >= A.P.H || slice >= A.slices) return;

    const uint2 s0 = uint2(x * 2u, y * 2u);
    const uint2 s1 = uint2(s0.x + 1u,  s0.y);
    const uint2 s2 = uint2(s0.x,       s0.y + 1u);
    const uint2 s3 = uint2(s0.x + 1u,  s0.y + 1u);

    float4 v0 = dY.read(s0, slice);
    float4 v1 = dY.read(s1, slice);
    float4 v2 = dY.read(s2, slice);
    float4 v3 = dY.read(s3, slice);

    float4 sum = v0 + v1 + v2 + v3;

    // en el último slice, puede haber menos de 4 canales válidos
    const uint cBase = slice * 4u;
    const uint comps = (A.channels > cBase) ? min(4u, A.channels - cBase) : 0u;

    float4 outv = float4(0.0);
    if (comps > 0u) outv.x = sum.x;
    if (comps > 1u) outv.y = sum.y;
    if (comps > 2u) outv.z = sum.z;
    if (comps > 3u) outv.w = sum.w;

    dX.write(outv, uint2(x, y), slice);
}
)MSL";


// --- ReLU backward en buffers (sin límite de canales) ---


// ==== ReLU backward in-place (buffer path) ===================================
// Compila un pequeño kernel compute para: dY[i] = (X[i] > 0) ? dY[i] : 0

static id<MTLLibrary>             gReluLib          = nil;
static id<MTLComputePipelineState> gPSReluBWInplace = nil;


static id<MTLComputePipelineState> get_relu_bw_inplace_ps(id<MTLDevice> dev) {
  if (gPSReluBWInplace && gPSReluBWInplace.device != dev) gPSReluBWInplace = nil;   // otra GPU
  if (gPSReluBWInplace) return gPSReluBWInplace;

  NSError *err = nil;

  static const char *src =
  R"METAL(
  #include <metal_stdlib>
  using namespace metal;

  kernel void relu_bw_inplace(
      device const float *X       [[buffer(0)]],
      device float       *dY      [[buffer(1)]],
      constant uint      &numel   [[buffer(2)]],
      uint gid [[thread_position_in_grid]])
  {
      if (gid >= numel) return;
      float x  = X[gid];
      float gy = dY[gid];
      dY[gid]  = (x > 0.0f) ? gy : 0.0f;
  }
  )METAL";

  if (!gReluLib) {
    gReluLib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src]
                                 options:nil
                                   error:&err];
    if (!gReluLib || err) {
      MLDBG("relu_bw_inplace: library compile failed: %s",
            err ? [[err.localizedDescription description] UTF8String] : "(nil)");
      return nil;
    }
  }

  id<MTLFunction> fn = [gReluLib newFunctionWithName:@"relu_bw_inplace"];
  if (!fn) {
    MLDBG("relu_bw_inplace: function not found");
    return nil;
  }

  gPSReluBWInplace = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!gPSReluBWInplace || err) {
    MLDBG("relu_bw_inplace: pipeline build failed: %s",
          err ? [[err.localizedDescription description] UTF8String] : "(nil)");
    return nil;
  }
  return gPSReluBWInplace;
}

// --- Prewarm: compile InstanceNorm (reduce/apply) and ReLU-bwd-inplace pipelines ---
extern "C" void mf_prewarm_instancenorm_and_relu(id dev)
{
    id<MTLDevice> d = (id<MTLDevice>)dev;
    NSError *err = nil;
    (void)ensure_in_pipelines(d, &err);
    (void)get_relu_bw_inplace_ps(d);
}

// --- Prewarm everything commonly used in forward paths ---
extern "C" void mf_prewarm_all(id dev)
{
    mf_prewarm_add(dev);
    mf_prewarm_instancenorm_and_relu(dev);
    // Note: mf_prewarm_conv(...) is per-shape; call it explicitly for the set of convs you will use.
}

// Wrapper para el XS: recibe el SimpleMetalContext* (no un id<MTLDevice>).
extern "C" void mf_prewarm_all_ctx(void *ctx_ptr, int do_sync)
{
    if (!ctx_ptr) return;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    if (!dev) return;
    mf_prewarm_all(dev);
    if (do_sync) mf_flush_last_cb();
}


// === InstanceNorm (NHWC) GPU path using on-the-fly MSL compilation ===
struct IN_Params {
  uint N, H, W, C;
  float eps;
  uint strideC;  // == C
  uint perN;     // H*W*C
};

static id<MTLComputePipelineState> g_in_reduce = nil;
static id<MTLComputePipelineState> g_in_apply  = nil;
static id<MTLLibrary>               g_in_lib   = nil;


static bool ensure_in_pipelines(id<MTLDevice> dev, NSError **err) {
  if (g_in_reduce && g_in_reduce.device != dev) { g_in_reduce = nil; g_in_apply = nil; g_in_lib = nil; }   // otra GPU
  if (g_in_reduce && g_in_apply) return true;
  static const char *kSrc = R"MSL(
    #include <metal_stdlib>
    using namespace metal;
    struct Params { uint N,H,W,C; float eps; uint strideC; uint perN; };

    /* Pass 1: reduce por (n,c) sobre HW */
    kernel void instnorm_reduce(
      device const float *x   [[buffer(0)]],
      device       float *mu  [[buffer(1)]],
      device       float *vr  [[buffer(2)]],
      constant     Params& p  [[buffer(3)]],
      uint  ltid [[thread_index_in_threadgroup]],
      uint3 tgp  [[threadgroup_position_in_grid]])
    {
      uint c = tgp.x; uint n = tgp.y;
      if (c >= p.C || n >= p.N) return;

      threadgroup float ssum[256];
      threadgroup float ssum2[256];

      size_t base = (size_t)n * (size_t)p.perN + (size_t)c;
      float sum = 0.0f, sum2 = 0.0f;
      const size_t HW = (size_t)p.H * (size_t)p.W;

      for (size_t k = ltid; k < HW; k += 256) {
        size_t idx = base + k * (size_t)p.strideC;
        float v = x[idx];
        sum  += v; sum2 += v*v;
      }
      ssum[ltid]  = sum; ssum2[ltid] = sum2;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint s = 128; s > 0; s >>= 1) {
        if (ltid < s) { ssum[ltid]  += ssum[ltid + s]; ssum2[ltid] += ssum2[ltid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (ltid == 0) {
        float HWf = float(HW);
        float m   = ssum[0] / HWf;
        float ex2 = ssum2[0] / HWf;
        float v   = max(ex2 - m*m, 0.0f);
        mu[n*p.C + c] = m;
        vr[n*p.C + c] = v;
      }
    }

    /* Pass 2: aplicar normalización + affine */
    kernel void instnorm_apply(
      device const float *x   [[buffer(0)]],
      device       float *y   [[buffer(1)]],
      device const float *mu  [[buffer(2)]],
      device const float *vr  [[buffer(3)]],
      device const float *g   [[buffer(4)]],   // puede ser null
      device const float *b   [[buffer(5)]],   // puede ser null
      constant     Params& p  [[buffer(6)]],
      uint idx [[thread_position_in_grid]])
    {
      size_t total = (size_t)p.N * (size_t)p.perN;
      if (idx >= total) return;
      size_t n = idx / (size_t)p.perN;
      size_t i = idx - n*(size_t)p.perN;
      uint   c = (uint)(i % p.C);

      float  m   = mu[n*p.C + c];
      float  istd= rsqrt(vr[n*p.C + c] + p.eps);
      float  v   = x[idx];
      float  z   = (v - m) * istd;

      float  gg  = g ? g[c] : 1.0f;
      float  bb  = b ? b[c] : 0.0f;
      y[idx] = z*gg + bb;
    }
  )MSL";

  if (!g_in_lib) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
    g_in_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc]
                                 options:opts error:err];
    if (!g_in_lib) return false;
  }
  if (!g_in_reduce) {
    id<MTLFunction> f = [g_in_lib newFunctionWithName:@"instnorm_reduce"];
    if (!f) return false;
    g_in_reduce = [dev newComputePipelineStateWithFunction:f error:err];
    if (!g_in_reduce) return false;
  }
  if (!g_in_apply) {
    id<MTLFunction> f = [g_in_lib newFunctionWithName:@"instnorm_apply"];
    if (!f) return false;
    g_in_apply = [dev newComputePipelineStateWithFunction:f error:err];
    if (!g_in_apply) return false;
  }
  MLDBG("InstanceNorm pipelines ready (reduce/apply) C-based NHWC");
  return true;
}



static NSString* kConv2DBwdDX_MSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

// K en HWIO (KH,KW,Cin,Cout), empaquetado en buffer linear
struct DXParams {
    uint N, H, W, Cin;
    uint OH, OW, Cout;
    uint KH, KW;
    uint strideH, strideW;
    int  pT, pL;     // padding efectivo (SAME o explícito)
    uint nStrideX;   // H*W*Cin   (pasos planos NHWC)
    uint nStrideY;   // OH*OW*Cout
    uint kStride;    // KH*KW*Cin*Cout
};

// dY: NHWC en texture2d_array<float> por slices de 4 (RGBA32F)    (Cout)
// dX: NHWC en texture2d_array<float> por slices de 4 (RGBA32F)    (Cin)
// K : HWIO empaquetado en buffer (float32)                         (KH,KW,Cin,Cout)
kernel void conv2d_bwd_dx_nhwc_hwio(
  texture2d_array<float, access::read>  dY     [[texture(0)]],
  device const float*                   K      [[buffer(0)]],
  constant DXParams&                    P      [[buffer(1)]],
  texture2d_array<float, access::write> dX     [[texture(2)]],
  uint3 gid [[thread_position_in_grid]]
){
  const uint w  = gid.x;
  const uint h  = gid.y;
  const uint ic4= gid.z;   // slice de 4 canales de Cin
  if (h >= P.H || w >= P.W) return;

  const uint cinBase = ic4 * 4u;
  float4 acc = float4(0.0);

  // para cada canal ic dentro del slice
  for (uint lane=0; lane<4; ++lane) {
    const uint ic = cinBase + lane;
    if (ic >= P.Cin) break;

    float sum = 0.0;

    // recorre ventana del kernel
    for (uint kh=0; kh<P.KH; ++kh) {
      const int oh_num = int(h) + P.pT - int(kh);
      if (oh_num < 0 || (oh_num % int(P.strideH))) continue;
      const uint oh = uint(oh_num / int(P.strideH));
      if (oh >= P.OH) continue;

      for (uint kw=0; kw<P.KW; ++kw) {
        const int ow_num = int(w) + P.pL - int(kw);
        if (ow_num < 0 || (ow_num % int(P.strideW))) continue;
        const uint ow = uint(ow_num / int(P.strideW));
        if (ow >= P.OW) continue;

        // lee dY[oh,ow,*] (Cout) por slices de 4
        const uint slicesY = (P.Cout + 3u)/4u;
        for (uint s=0; s<slicesY; ++s) {
          const uint cBase = s*4u;
          const float4 gy = dY.read(uint2(ow,oh), s);

          // acumula para cada oc válido en este slice
          // K idx (HWIO): ((((kh*KW + kw)*Cin + ic)*Cout) + oc)
          if (cBase + 0u < P.Cout)
            sum += gy.x * K[ ((((size_t)kh*P.KW + kw)*P.Cin + ic)*P.Cout) + (cBase+0u) ];
          if (cBase + 1u < P.Cout)
            sum += gy.y * K[ ((((size_t)kh*P.KW + kw)*P.Cin + ic)*P.Cout) + (cBase+1u) ];
          if (cBase + 2u < P.Cout)
            sum += gy.z * K[ ((((size_t)kh*P.KW + kw)*P.Cin + ic)*P.Cout) + (cBase+2u) ];
          if (cBase + 3u < P.Cout)
            sum += gy.w * K[ ((((size_t)kh*P.KW + kw)*P.Cin + ic)*P.Cout) + (cBase+3u) ];
        }
      }
    }

    if      (lane==0) acc.x = sum;
    else if (lane==1) acc.y = sum;
    else if (lane==2) acc.z = sum;
    else              acc.w = sum;
  }

  // enmascara canales inválidos del último slice
  if (cinBase + 0u >= P.Cin) acc.x = 0.0;
  if (cinBase + 1u >= P.Cin) acc.y = 0.0;
  if (cinBase + 2u >= P.Cin) acc.z = 0.0;
  if (cinBase + 3u >= P.Cin) acc.w = 0.0;

  dX.write(acc, uint2(w,h), ic4);
}
)MSL";


@implementation SimpleConvDataSource
- (instancetype)initWithDevice:(id<MTLDevice>)dev
                            KH:(int)KH KW:(int)KW
                           Cin:(int)Cin Cout:(int)Cout
                    weightsKHWC:(const float *)wKHWC
                           bias:(const float *)biasOrNull
{
    self = [super init];
    if (!self) return nil;
    _dev = dev;
    _KH = KH; _KW = KW; _Cin = Cin; _Cout = Cout;

    _desc = [MPSCNNConvolutionDescriptor cnnConvolutionDescriptorWithKernelWidth:KW
                                                                    kernelHeight:KH
                                                            inputFeatureChannels:Cin
                                                           outputFeatureChannels:Cout
                                                                    neuronFilter:nil];
    _label = @"AI::TF::Metal Conv";

    size_t wCount = (size_t)Cout * Cin * KH * KW;
    _weightsOHWI = (float *)malloc(wCount * sizeof(float));
    if (!_weightsOHWI) return nil;

    // Reordenar KH,KW,Cin,Cout -> Cout,KH,KW,Cin (OHWI, default de MPSCNNConvolutionDataSource)
    for (int oc=0; oc<Cout; ++oc) {
        for (int ic=0; ic<Cin; ++ic) {
            for (int kh=0; kh<KH; ++kh) {
                for (int kw=0; kw<KW; ++kw) {
                    size_t src = (((size_t)kh*KW + kw)*Cin + ic)*Cout + oc;
                    size_t dst = (((size_t)oc*KH + kh)*KW + kw)*Cin + ic;  // OHWI (layout por defecto de MPS)
                    _weightsOHWI[dst] = wKHWC[src];
                }
            }
        }
    }

    if (biasOrNull) {
        _bias = (float *)malloc((size_t)Cout * sizeof(float));
        memcpy(_bias, biasOrNull, (size_t)Cout * sizeof(float));
    } else {
        _bias = NULL;
    }
    return self;
}
- (MPSCNNConvolutionDescriptor *)descriptor      { return _desc; }
- (id<MTLDevice>)device                          { return _dev; }
- (NSString *)label                              { return _label; }
- (void *)weights                                { return _weightsOHWI; }
- (float *)biasTerms                             { return _bias; }
- (MPSDataType)dataType                          { return MPSDataTypeFloat32; }
- (BOOL)load                                     { return YES; }
- (void)purge                                    { /* ARC */ }
- (MPSCNNWeightsQuantizationType)weightsQuantizationType { return MPSCNNWeightsQuantizationTypeNone; }
- (id)copyWithZone:(NSZone *)zone { return self; }
@end


#pragma mark - (D) ConvDescriptor + Neuron helper


// Crea un MPSCNNConvolutionDescriptor probando variantes de SDK.
// - Si hay "neuron" disponible y llega uno, se lo arma.
// - Devuelve nil si ninguna firma existe en este runtime.
static MPSCNNConvolutionDescriptor*
MakeConvDesc(NSUInteger KW, NSUInteger KH,
             NSUInteger inF, NSUInteger outF,
             id neuronOrNil) {
  Class cls = NSClassFromString(@"MPSCNNConvolutionDescriptor");
  if (!cls) return nil;

  // --- 1) class methods con/ sin neuron, height vs kernelHeight ---
  SEL selClassA = NSSelectorFromString(@"cnnConvolutionDescriptorWithKernelWidth:height:inputFeatureChannels:outputFeatureChannels:neuronFilter:");
  SEL selClassB = NSSelectorFromString(@"convolutionDescriptorWithKernelWidth:kernelHeight:inputFeatureChannels:outputFeatureChannels:neuronFilter:");
  SEL selClassC = NSSelectorFromString(@"cnnConvolutionDescriptorWithKernelWidth:height:inputFeatureChannels:outputFeatureChannels:");
  SEL selClassD = NSSelectorFromString(@"convolutionDescriptorWithKernelWidth:kernelHeight:inputFeatureChannels:outputFeatureChannels:");

  if (neuronOrNil) {
    if ([cls respondsToSelector:selClassA]) {
      return ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger, id))
              objc_msgSend)(cls, selClassA, KW, KH, inF, outF, neuronOrNil);
    }
    if ([cls respondsToSelector:selClassB]) {
      return ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger, id))
              objc_msgSend)(cls, selClassB, KW, KH, inF, outF, neuronOrNil);
    }
  }
  if ([cls respondsToSelector:selClassC]) {
    MPSCNNConvolutionDescriptor *d =
      ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger))
        objc_msgSend)(cls, selClassC, KW, KH, inF, outF);
    // Intenta setear .neuronFilter si existe
    if (neuronOrNil && [d respondsToSelector:@selector(setNeuronFilter:)]) {
      ((void (*)(id, SEL, id))objc_msgSend)(d, @selector(setNeuronFilter:), neuronOrNil);
    }
    return d;
  }
  if ([cls respondsToSelector:selClassD]) {
    MPSCNNConvolutionDescriptor *d =
      ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger))
        objc_msgSend)(cls, selClassD, KW, KH, inF, outF);
    if (neuronOrNil && [d respondsToSelector:@selector(setNeuronFilter:)]) {
      ((void (*)(id, SEL, id))objc_msgSend)(d, @selector(setNeuronFilter:), neuronOrNil);
    }
    return d;
  }

  // --- 2) inits con/ sin neuron, height vs kernelHeight ---
  SEL selInitA = NSSelectorFromString(@"initWithKernelWidth:kernelHeight:inputFeatureChannels:outputFeatureChannels:neuronFilter:");
  SEL selInitB = NSSelectorFromString(@"initWithKernelWidth:kernelHeight:inputFeatureChannels:outputFeatureChannels:");
  SEL selInitC = NSSelectorFromString(@"initWithKernelWidth:height:inputFeatureChannels:outputFeatureChannels:neuronFilter:");
  SEL selInitD = NSSelectorFromString(@"initWithKernelWidth:height:inputFeatureChannels:outputFeatureChannels:");

  id obj = [cls alloc];
  if (neuronOrNil && [obj respondsToSelector:selInitA]) {
    return ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger, id))
            objc_msgSend)(obj, selInitA, KW, KH, inF, outF, neuronOrNil);
  }
  if ([obj respondsToSelector:selInitB]) {
    MPSCNNConvolutionDescriptor *d =
      ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger))
        objc_msgSend)(obj, selInitB, KW, KH, inF, outF);
    if (neuronOrNil && [d respondsToSelector:@selector(setNeuronFilter:)]) {
      ((void (*)(id, SEL, id))objc_msgSend)(d, @selector(setNeuronFilter:), neuronOrNil);
    }
    return d;
  }
  if (neuronOrNil && [obj respondsToSelector:selInitC]) {
    return ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger, id))
            objc_msgSend)(obj, selInitC, KW, KH, inF, outF, neuronOrNil);
  }
  if ([obj respondsToSelector:selInitD]) {
    MPSCNNConvolutionDescriptor *d =
      ((id (*)(id, SEL, NSUInteger, NSUInteger, NSUInteger, NSUInteger))
        objc_msgSend)(obj, selInitD, KW, KH, inF, outF);
    if (neuronOrNil && [d respondsToSelector:@selector(setNeuronFilter:)]) {
      ((void (*)(id, SEL, id))objc_msgSend)(d, @selector(setNeuronFilter:), neuronOrNil);
    }
    return d;
  }

  return nil;
}

// Crea una activación MPS compatible con tu enum ACT_* sin reventar en SDKs viejos.
static id MakeNeuronOp(id<MTLDevice> dev, int act_type, float act_param) {
  if (act_type == 0) return nil; // ACT_NONE

#if __has_include(<MPSNeuralNetwork/MPSNNNeuronDescriptor.h>)
  Class descCls = NSClassFromString(@"MPSNNNeuronDescriptor");
  if (descCls) {
    SEL sel = NSSelectorFromString(@"cnnNeuronDescriptorWithType:a:");
    if ([descCls respondsToSelector:sel]) {
      // Map a MPSCNNNeuronType (reducido)
      NSInteger nnType = 0; // ReLU por defecto
      switch (act_type) {
        case 1: nnType = 1; break; // ReLU
        case 2: nnType = 1; break; // Leaky -> ReLU con 'a'
        case 3: nnType = 2; break; // Sigmoid
        case 4: nnType = 3; break; // TanH
        default: nnType = 0; break;
      }
      id desc = ((id (*)(id, SEL, NSInteger, float))objc_msgSend)(descCls, sel, nnType,
                                                                  (act_type==2 ? act_param : 0.0f));
      if (desc) {
        Class neuronCls = NSClassFromString(@"MPSCNNNeuron");
        if (neuronCls) {
          SEL selN = NSSelectorFromString(@"initWithDevice:neuronDescriptor:");
          id n = ((id (*)(id, SEL, id<MTLDevice>, id))objc_msgSend)([neuronCls alloc], selN, dev, desc);
          if (n) return n;
        }
      }
    }
  }
#endif
  // Fallback viejo: solo ReLU/Leaky
  if (act_type == 1 || act_type == 2) {
    Class reluCls = NSClassFromString(@"MPSCNNNeuronReLU");
    if (reluCls) {
      SEL sel = @selector(initWithDevice:a:);
      if ([reluCls instancesRespondToSelector:sel]) {
        return ((id (*)(id, SEL, id<MTLDevice>, float))objc_msgSend)
                ([reluCls alloc], sel, dev, (act_type==2 ? act_param : 0.0f));
      }
    }
  }
  return nil;
}


// ======================================================================
// DataSource para ConvolutionTranspose compatible con HWIO público y OHWI MPS
// - Público: pesos [KH,KW,Cin(out),Cout(in)] (HWIO)
// - MPS:     OHWI (O=Cin, H, W, I=Cout)
// ======================================================================
@interface MetalTransposeDS : NSObject <MPSCNNConvolutionDataSource, NSCopying> {
@public
  NSUInteger _OF;   // outputFeatureChannels (== Cin público)
  NSUInteger _IF;   // inputFeatureChannels  (== Cout público)
  NSUInteger _KH;
  NSUInteger _KW;
  float *_wOwnedOHWI;
  float    *_bOwned;  // [OF] o NULL
  NSString *_label;
  id       _neuron;   // opcional
}
- (instancetype)initWithKH:(NSUInteger)KH
                        KW:(NSUInteger)KW
                       Cin:(NSUInteger)Cin   // -> OF
                      Cout:(NSUInteger)Cout  // -> IF
                     wHWIO:(const float *)wHWIO
                      bias:(const float *)biasOrNull
                    neuron:(id)neuronOrNil;
@end

@implementation MetalTransposeDS

-(instancetype)initWithKH:(NSUInteger)KH
                        KW:(NSUInteger)KW
                       Cin:(NSUInteger)Cin
                      Cout:(NSUInteger)Cout
                     wHWIO:(const float *)wHWIO
                      bias:(const float *)biasOrNull
                    neuron:(id)neuronOrNil
{
  if ((self = [super init])) {
    _KH = KH; _KW = KW; _OF = Cin; _IF = Cout;
    _label = @"MetalTransposeDS";
    _neuron = neuronOrNil; // puede ser nil

    // Para gradiente dX correcto: el kernel debe ir flippeado 180°.
    // Forzamos flip=ON (independiente de env) para alinear con la definición de conv2d backward.
    bool doFlip = true;
    MLDBG("[dX-backward] MetalTransposeDS: flip180=%d (forzado)", (int)doFlip);

    const size_t wCount = (size_t)_OF * (size_t)_IF * (size_t)_KH * (size_t)_KW;
    _wOwnedOHWI = (float*)malloc(wCount * sizeof(float));
    if (!_wOwnedOHWI) { return nil; }

    // Convertir HWIO (H,W,I,O) -> **OHWI (O,H,W,I)** con flip 180° espacial
    for (NSUInteger o = 0; o < _OF; ++o) {          // O = Cin (público)
      for (NSUInteger h = 0; h < _KH; ++h) {
        const NSUInteger hr = doFlip ? (_KH - 1 - h) : h;
        for (NSUInteger w = 0; w < _KW; ++w) {
          const NSUInteger wr = doFlip ? (_KW - 1 - w) : w;
          for (NSUInteger i = 0; i < _IF; ++i) {    // I = Cout (público)
            // src index: HWIO layout = H,W,I,O (with spatial 180° flip via hr,wr)
            // const size_t src = ((((size_t)hr * (size_t)_KW + (size_t)wr) * (size_t)_IF + (size_t)i) * (size_t)_OF + (size_t)o);
            // src index (CORRECTO): HWIO = H,W,I=**Cin**(=o), O=**Cout**(=i)
            // Recordatorio:
            //   _OF = Cin (backward dX -> canales de salida)
            //   _IF = Cout (backward dX -> canales de entrada)
            //   wHWIO layout = [H, W, Cin, Cout]
            const size_t src = ((((size_t)hr * (size_t)_KW + (size_t)wr) * (size_t)_OF + (size_t)o) * (size_t)_IF + (size_t)i);
            // dst index: OHWI = O,H,W,I  (MPS espera OHWI)
            const size_t dst = ((((size_t)o  * (size_t)_KH + (size_t)h ) * (size_t)_KW + (size_t)w ) * (size_t)_IF + (size_t)i);
            _wOwnedOHWI[dst] = wHWIO[src];
          }
        }
      }
    }

    if (biasOrNull) {
      _bOwned = (float*)malloc((size_t)_OF * sizeof(float));
      if (!_bOwned) { free(_wOwnedOHWI); return nil; }
      memcpy(_bOwned, biasOrNull, (size_t)_OF * sizeof(float));
    } else {
      _bOwned = NULL;
    }
  }
  return self;
}

- (void *)weights { return (void*)_wOwnedOHWI; }
- (float *)biasTerms { return _bOwned; }
- (NSString *)label { return _label; }
- (BOOL)load { return YES; }
- (void)purge {}

- (MPSDataType)dataType { return MPSDataTypeFloat32; }
-(MPSCNNConvolutionWeightsLayout)weightsLayout {
  return MPSCNNConvolutionWeightsLayoutOHWI;
}

-(MPSCNNConvolutionDescriptor *)descriptor {
  // Usa helper robusto que arma los distintos sabores de descriptor
  // Nota: weightsLayout devuelve OHWI, y el flip espacial 180° ya fue aplicado en _wOwnedOHWI.
  MPSCNNConvolutionDescriptor *d = MakeConvDesc(_KW, _KH, _IF, _OF, _neuron);
  MLDBG("[dX-backward] MetalTransposeDS: descriptor OHWI (IF=%lu, OF=%lu, KH=%lu, KW=%lu)",
        (unsigned long)_IF, (unsigned long)_OF, (unsigned long)_KH, (unsigned long)_KW);
  return d;
}

- (id)copyWithZone:(NSZone *)zone {
  // Copia superficial; MPS suele pedir copias
  MetalTransposeDS *c =
    [[MetalTransposeDS allocWithZone:zone] initWithKH:_KH KW:_KW
                                                 Cin:_OF Cout:_IF
                                                wHWIO:_wOwnedOHWI
                                                 bias:_bOwned
                                               neuron:_neuron];
  return c;
}

@end

// fin MetalTransposeDS


// ============================== Helpers NHWC ================================
// Mapea NHWC (float32) a texturas Metal:
//   - C==1  -> R32Float (2D)
//   - C==2  -> RG32Float (2D)
//   - C>=3  -> RGBA32Float (2DArray), slices = ceil(C/4)
// canWrite = true si la textura será destino de escritura en GPU.
static id<MTLTexture>
makeTextureForNHWC32F(id<MTLDevice> dev,
                      int H, int W, int C,
                      int *outCPP,
                      bool canWrite)
{
    MTLPixelFormat pf; int cpp; MTLTextureType ttype; NSUInteger arrayLen;

    if (C == 1) {
        pf = MTLPixelFormatR32Float;    cpp = 1;
        ttype = MTLTextureType2D;       arrayLen = 1;
    } else if (C == 2) {
        pf = MTLPixelFormatRG32Float;   cpp = 2;
        ttype = MTLTextureType2D;       arrayLen = 1;
    } else {
        pf = MTLPixelFormatRGBA32Float; cpp = 4;
        ttype = MTLTextureType2DArray;  arrayLen = (C + 3)/4;
    }

    if (outCPP) *outCPP = cpp;

    MTLTextureDescriptor *td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                         width:W
                                                        height:H
                                                     mipmapped:NO];
    td.textureType = ttype;
    td.arrayLength = arrayLen;
    td.usage = canWrite
      ? (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)
      :  MTLTextureUsageShaderRead;
#if TARGET_OS_OSX
    // En macOS Intel, MTLStorageModeManaged va bien si se va a leer desde CPU.
    // Pero si es textura intermedia (solo GPU), mejor usar Private.
    td.storageMode = canWrite ? MTLStorageModePrivate : MTLStorageModeManaged;
#else
    // En Apple Silicon, Shared va bien para CPU<->GPU, pero Private rinde más para intermedios.
    td.storageMode = canWrite ? MTLStorageModePrivate : MTLStorageModeShared;
    // td.storageMode = MTLStorageModePrivate;  // Apple Silicon ok
#endif
    return [dev newTextureWithDescriptor:td];
}

// ====== Helpers de copy CPU<->Texture con alineamiento 256 + blit ======
// Requiere en tope de archivo (si no están):
// #import <Metal/Metal.h>
// #include <vector>
// #include <algorithm>
// #include <cmath>


static inline NSUInteger _align256(NSUInteger x) {
    const NSUInteger a = 256;
    return ((x + (a - 1)) / a) * a;
}

// -----------------------------
// NUEVO: NHWC -> Texture (R32F / RG32F / RGBA32F-2DArray) con staging + blit
// -----------------------------
static void
uploadNHWCToTexture32F(const float* nhwc, int H, int W, int C,
                       id<MTLDevice> dev,
                       id<MTLCommandQueue> q,
                       id<MTLTexture> tex, int cpp)
{
    double __t_up_0 = CFAbsoluteTimeGetCurrent();
    const MTLTextureType ttype = tex.textureType;

    if (ttype == MTLTextureType2D) {
        // C==1 (R32F) o C==2 (RG32F)
        const NSUInteger bytesPerPixel = (NSUInteger)cpp * sizeof(float); // 4 ó 8
        const NSUInteger rowBytesRaw   = (NSUInteger)W * bytesPerPixel;
        const NSUInteger rowBytes      = _align256(rowBytesRaw);
        const NSUInteger totalBytes    = rowBytes * (NSUInteger)H;

        id<MTLBuffer> buf = [dev newBufferWithLength:totalBytes options:MTLResourceStorageModeShared /* staging CPU<->textura */];
        float* dstBase = (float*)buf.contents;

        for (int y = 0; y < H; ++y) {
            float* dstRow = (float*)((uint8_t*)dstBase + y*rowBytes);
            if (cpp == 1) {
                for (int x = 0; x < W; ++x) {
                    dstRow[x] = nhwc[((size_t)y*W + x)*C + 0];
                }
            } else { // cpp == 2
                for (int x = 0; x < W; ++x) {
                    dstRow[2*x + 0] = nhwc[((size_t)y*W + x)*C + 0];
                    dstRow[2*x + 1] = nhwc[((size_t)y*W + x)*C + 1];
                }
            }
        }

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

        MTLRegion region = MTLRegionMake2D(0, 0, W, H);
        [be copyFromBuffer:buf
              sourceOffset:0
         sourceBytesPerRow:rowBytes
       sourceBytesPerImage:rowBytes * (NSUInteger)H
                sourceSize:region.size
                 toTexture:tex
          destinationSlice:0
          destinationLevel:0
         destinationOrigin:region.origin];
        [be endEncoding];

        double __t_up_1 = CFAbsoluteTimeGetCurrent();

        MF_COMMIT(cb);
        if (g_mf_auto_sync) {
            MF_SYNC_CB(cb);
        } else {
            g_mf_last_cb = cb;
        }

        double __t_up_2 = CFAbsoluteTimeGetCurrent();
        if (g_mf_debug >= 2) MLDBG("BLIT upload32F 2D: H=%d W=%d C=%d cpp=%d copy=%.3fms wait=%.3fms total=%.3fms",
              H, W, C, cpp,
              (__t_up_1-__t_up_0)*1000.0,
              (__t_up_2-__t_up_1)*1000.0,
              (__t_up_2-__t_up_0)*1000.0);
        return;
    } else {
        // 2DArray RGBA32F (C >= 3)
        const int slices = (C + 3) / 4;
        const NSUInteger bytesPerPixel = 4 * sizeof(float);
        const NSUInteger rowBytesRaw   = (NSUInteger)W * bytesPerPixel;
        const NSUInteger rowBytes      = _align256(rowBytesRaw);
        const NSUInteger imgBytes      = rowBytes * (NSUInteger)H;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

        for (int s = 0; s < slices; ++s) {
            id<MTLBuffer> buf = [dev newBufferWithLength:imgBytes options:MTLResourceStorageModeShared /* staging CPU<->textura */];
            float* dstBase = (float*)buf.contents;

            const int cBase = s * 4;
            const int comps = std::min<int>(4, C - cBase);

            for (int y = 0; y < H; ++y) {
                float* dstRow = (float*)((uint8_t*)dstBase + y*rowBytes);
                for (int x = 0; x < W; ++x) {
                    float r=0,g=0,b=0,a=0;
                    if (comps > 0) r = nhwc[((size_t)y*W + x)*C + (cBase + 0)];
                    if (comps > 1) g = nhwc[((size_t)y*W + x)*C + (cBase + 1)];
                    if (comps > 2) b = nhwc[((size_t)y*W + x)*C + (cBase + 2)];
                    if (comps > 3) a = nhwc[((size_t)y*W + x)*C + (cBase + 3)];
                    const size_t i4 = (size_t)x * 4;
                    dstRow[i4+0] = r;
                    dstRow[i4+1] = g;
                    dstRow[i4+2] = b;
                    dstRow[i4+3] = a;
                }
            }

            MTLRegion region = MTLRegionMake2D(0, 0, W, H);
            [be copyFromBuffer:buf
                  sourceOffset:0
             sourceBytesPerRow:rowBytes
           sourceBytesPerImage:imgBytes
                    sourceSize:region.size
                     toTexture:tex
              destinationSlice:(NSUInteger)s
              destinationLevel:0
             destinationOrigin:region.origin];
        }
        [be endEncoding];

        double __t_up_1 = CFAbsoluteTimeGetCurrent();

        MF_COMMIT(cb);
        if (g_mf_auto_sync) {
            MF_SYNC_CB(cb);
        } else {
            g_mf_last_cb = cb;
        }

        double __t_up_2 = CFAbsoluteTimeGetCurrent();
        if (g_mf_debug >= 2) MLDBG("BLIT upload32F 2DArray: H=%d W=%d C=%d slices=%d copy=%.3fms wait=%.3fms total=%.3fms",
              H, W, C, (int)((C+3)/4),
              (__t_up_1-__t_up_0)*1000.0,
              (__t_up_2-__t_up_1)*1000.0,
              (__t_up_2-__t_up_0)*1000.0);
    }
}


// -----------------------------
// NUEVO: Texture -> NHWC con blit a buffer alineado
// -----------------------------
static void
downloadTextureToNHWC32F(id<MTLDevice> dev,
                         id<MTLCommandQueue> q,
                         id<MTLTexture> tex, float* nhwc,
                         int H, int W, int C, int cpp)
{
    double __t_dn_0 = CFAbsoluteTimeGetCurrent();
    const MTLTextureType ttype = tex.textureType;

    if (ttype == MTLTextureType2D) {
        const NSUInteger bytesPerPixel = (NSUInteger)cpp * sizeof(float);
        const NSUInteger rowBytesRaw   = (NSUInteger)W * bytesPerPixel;
        const NSUInteger rowBytes      = _align256(rowBytesRaw);
        const NSUInteger totalBytes    = rowBytes * (NSUInteger)H;

        id<MTLBuffer> buf = [dev newBufferWithLength:totalBytes
                                             options:MTLResourceStorageModeShared /* staging CPU<->textura */];

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

        MTLRegion region = MTLRegionMake2D(0, 0, W, H);
        [be copyFromTexture:tex
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:region.origin
                  sourceSize:region.size
                    toBuffer:buf
           destinationOffset:0
      destinationBytesPerRow:rowBytes
    destinationBytesPerImage:rowBytes * (NSUInteger)H];

        [be endEncoding];

        MF_COMMIT(cb);
        if (g_mf_auto_sync) {
            MF_SYNC_CB(cb);
        } else {
            g_mf_last_cb = cb;
        }

        mf_readback_sync(cb);  // esperar el blit antes de leer staging
        double __t_dn_1 = CFAbsoluteTimeGetCurrent();
        const float* srcBase = (const float*)buf.contents;

        for (int y = 0; y < H; ++y) {
            const float* srcRow = (const float*)((const uint8_t*)srcBase + y*rowBytes);
            if (cpp == 1) {
                for (int x = 0; x < W; ++x) {
                    nhwc[((size_t)y*W + x)*C + 0] = srcRow[x];
                }
            } else {
                for (int x = 0; x < W; ++x) {
                    nhwc[((size_t)y*W + x)*C + 0] = srcRow[2*x + 0];
                    nhwc[((size_t)y*W + x)*C + 1] = srcRow[2*x + 1];
                }
            }
        }

        double __t_dn_2 = CFAbsoluteTimeGetCurrent();
        if (g_mf_debug >= 2)
            MLDBG("BLIT download32F 2D: H=%d W=%d C=%d cpp=%d copy=%.3fms cpu=%.3fms total=%.3fms",
              H, W, C, cpp,
              (__t_dn_1-__t_dn_0)*1000.0,
              (__t_dn_2-__t_dn_1)*1000.0,
              (__t_dn_2-__t_dn_0)*1000.0);
        return;
    }

    // -------- 2D ARRAY (C >= 3) --------
    const int slices = (C + 3) / 4;
    const NSUInteger bytesPerPixel = 4 * sizeof(float);
    const NSUInteger rowBytesRaw   = (NSUInteger)W * bytesPerPixel;
    const NSUInteger rowBytes      = _align256(rowBytesRaw);
    const NSUInteger imgBytes      = rowBytes * (NSUInteger)H;

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

    std::vector< id<MTLBuffer> > bufs;
    bufs.reserve(slices);

    for (int s = 0; s < slices; ++s) {
        id<MTLBuffer> buf = [dev newBufferWithLength:imgBytes
                                             options:MTLResourceStorageModeShared /* staging CPU<->textura */];
        bufs.push_back(buf);

        MTLRegion region = MTLRegionMake2D(0, 0, W, H);
        [be copyFromTexture:tex
                 sourceSlice:(NSUInteger)s
                 sourceLevel:0
                sourceOrigin:region.origin
                  sourceSize:region.size
                    toBuffer:buf
           destinationOffset:0
      destinationBytesPerRow:rowBytes
    destinationBytesPerImage:imgBytes];
    }

    [be endEncoding];

    MF_COMMIT(cb);
    if (g_mf_auto_sync) {
        MF_SYNC_CB(cb);
    } else {
        g_mf_last_cb = cb;
    }
    mf_readback_sync(cb);  // esperar el blit antes de leer staging

    double __t_dn_1 = CFAbsoluteTimeGetCurrent();

    for (int s = 0; s < slices; ++s) {
        const float* srcBase = (const float*)bufs[s].contents;
        const int cBase = s * 4;
        const int comps = std::min<int>(4, C - cBase);

        for (int y = 0; y < H; ++y) {
            const float* srcRow = (const float*)((const uint8_t*)srcBase + y*rowBytes);
            for (int x = 0; x < W; ++x) {
                const size_t i4 = (size_t)x * 4;
                for (int c = 0; c < comps; ++c) {
                    nhwc[((size_t)y*W + x)*C + (cBase + c)] = srcRow[i4 + c];
                }
            }
        }
    }

    double __t_dn_2 = CFAbsoluteTimeGetCurrent();
    if (g_mf_debug >= 2)
        MLDBG("BLIT download32F 2DArray: H=%d W=%d C=%d slices=%d copy=%.3fms cpu=%.3fms total=%.3fms",
              H, W, C, slices,
              (__t_dn_1-__t_dn_0)*1000.0,
              (__t_dn_2-__t_dn_1)*1000.0,
              (__t_dn_2-__t_dn_0)*1000.0);
}


// === Cola compartida por dispositivo (una sola vez) ===
static id<MTLCommandQueue> _sharedQueueForDevice(id<MTLDevice> dev) {
    static NSMutableDictionary<NSNumber*, id<MTLCommandQueue>> *queues;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        queues = [NSMutableDictionary new];
    });

    // registryID es estable por dispositivo
    NSNumber *key = @(dev.registryID);
    id<MTLCommandQueue> q = queues[key];
    if (!q) {
        // 1024 command buffers en vuelo (por defecto 64): cada op de buffers usa el suyo y el backward encola >100;
        // con 64 la CPU se bloqueaba en [q commandBuffer] esperando a que la GPU liberara uno.
        q = [dev newCommandQueueWithMaxCommandBufferCount:1024];
        MLDBG("created shared MTLCommandQueue for device id=%llu", (unsigned long long)dev.registryID);
        queues[key] = q; // ARC retiene; no recreará por llamada
    }
    return q;
}

// -----------------------------
// WRAPPERS retro-compatibles (firma antigua de 6 argumentos)
// Derivan device y usan la cola COMPARTIDA (no se crea por llamada).
// -----------------------------
static void
uploadNHWCToTexture32F(const float* nhwc, int H, int W, int C,
                       id<MTLTexture> tex, int cpp)
{
    id<MTLDevice> dev = tex.device;
    id<MTLCommandQueue> q = _sharedQueueForDevice(dev);
    // llama a tu versión de 8 args que ya tienes implementada
    uploadNHWCToTexture32F(nhwc, H, W, C, dev, q, tex, cpp);
}

static void
downloadTextureToNHWC32F(id<MTLTexture> tex, float* nhwc,
                         int H, int W, int C, int cpp)
{
    id<MTLDevice> dev = tex.device;
    id<MTLCommandQueue> q = _sharedQueueForDevice(dev);
    // llama a tu versión de 8 args que ya tienes implementada
    downloadTextureToNHWC32F(dev, q, tex, nhwc, H, W, C, cpp);
}


// // -----------------------------
// // WRAPPERS retro-compatibles (firma antigua de 6 argumentos)
// // Derivan device/queue desde la textura para no tocar callsites.
// // -----------------------------
// static void
// uploadNHWCToTexture32F(const float* nhwc, int H, int W, int C,
//                        id<MTLTexture> tex, int cpp)
// {
//     id<MTLDevice> dev = tex.device;
//     id<MTLCommandQueue> q = [dev newCommandQueue];
//     uploadNHWCToTexture32F(nhwc, H, W, C, dev, q, tex, cpp);
//     // ARC gestiona q
// }

// static void
// downloadTextureToNHWC32F(id<MTLTexture> tex, float* nhwc,
//                          int H, int W, int C, int cpp)
// {
//     id<MTLDevice> dev = tex.device;
//     id<MTLCommandQueue> q = [dev newCommandQueue];
//     downloadTextureToNHWC32F(dev, q, tex, nhwc, H, W, C, cpp);
//     // ARC gestiona q
// }


// === REUSO: helpers mínimos para elementwise ===
// Usa el cache que ya declaraste en SimpleMetalContext (ew_texA/ew_texB/ew_texO, ew_last_* , ew_cpp*)

static inline bool ew_ensure_textures(SimpleMetalContext* ctx,
                                      id<MTLDevice> dev,
                                      int H, int W, int C,
                                      int* outCppA, int* outCppO)
{
  bool shapeChanged = (ctx->ew_last_H != H) || (ctx->ew_last_W != W) || (ctx->ew_last_C != C);

  if (shapeChanged || ctx->ew_texA==nullptr || ctx->ew_texB==nullptr || ctx->ew_texO==nullptr) {
    // descartar anteriores (ARC gestiona id<MTLTexture>, aquí sólo soltamos punteros opacos)
    ctx->ew_texA = nullptr;
    ctx->ew_texB = nullptr;
    ctx->ew_texO = nullptr;

    int cppA = 0, cppO = 0;
    id<MTLTexture> tA = makeTextureForNHWC32F(dev, H, W, C, &cppA, /*canWrite=*/true);
    id<MTLTexture> tB = makeTextureForNHWC32F(dev, H, W, C, nullptr, /*canWrite=*/false);
    id<MTLTexture> tO = makeTextureForNHWC32F(dev, H, W, C, &cppO, /*canWrite=*/true);
    if (!tA || !tB || !tO) return false;

    // guarda en el contexto
    ctx->ew_texA = (__bridge_retained void*)tA;
    ctx->ew_texB = (__bridge_retained void*)tB;
    ctx->ew_texO = (__bridge_retained void*)tO;
    ctx->ew_cppA = cppA;
    ctx->ew_cppO = cppO;

    ctx->ew_last_H = H; ctx->ew_last_W = W; ctx->ew_last_C = C;
  }

  if (outCppA) *outCppA = ctx->ew_cppA;
  if (outCppO) *outCppO = ctx->ew_cppO;
  return true;
}

static inline id get_eltwise_kernel(SimpleMetalContext* ctx,
                                    id<MTLDevice> dev,
                                    int op /*0=add,1=sub,2=mul,3=div*/)
{
  // crea una vez y guarda en ctx->k_*
  switch(op){
    case 0: // add
      if (!ctx->k_add) ctx->k_add = (__bridge_retained void*)[[MPSImageAdd alloc] initWithDevice:dev];
      return (__bridge id)ctx->k_add;
    case 1: // sub
      if (!ctx->k_sub) ctx->k_sub = (__bridge_retained void*)[[MPSImageSubtract alloc] initWithDevice:dev];
      return (__bridge id)ctx->k_sub;
    case 2: // mul
      if (!ctx->k_mul) ctx->k_mul = (__bridge_retained void*)[[MPSImageMultiply alloc] initWithDevice:dev];
      return (__bridge id)ctx->k_mul;
    case 3: // div
      if (!ctx->k_div) ctx->k_div = (__bridge_retained void*)[[MPSImageDivide alloc] initWithDevice:dev];
      return (__bridge id)ctx->k_div;
    default:
      return nil;
  }
}

static inline id get_unary_sqrt_kernel(SimpleMetalContext* ctx, id<MTLDevice> dev)
{
  if (ctx->k_sqrt) return (__bridge id)ctx->k_sqrt;

  Class sqrtCls = NSClassFromString(@"MPSImageSquareRoot");
  if (sqrtCls) {
    id k = [[sqrtCls alloc] initWithDevice:dev];
    if (k) {
      ctx->k_sqrt = (__bridge_retained void*)k;
      return k;
    }
  }
  // Si faltara la clase en este SDK, podrías fallbackear a Power(0.5), pero
  // mantenemos el parche mínimo y devolvemos nil para que XS haga CPU.
  return nil;
}

// ======================================================================


#pragma mark - (D) Funciones base (availability, init, devices, ctx)

int mf_backend_available(void) {
  @autoreleasepool {
    NSArray<id<MTLDevice>> *arr = MTLCopyAllDevices();
    BOOL ok = (arr && [arr count] > 0);
    return ok ? 1 : 0;
  }
}

int mf_backend_init(void) {
  @autoreleasepool {
    g_default_device = MTLCreateSystemDefaultDevice();
    return g_default_device ? 1 : 0;
  }
}

void mf_backend_finalize(void) {
  @autoreleasepool {
    g_default_device = nil; // ARC
  }
}

void* mf_devices_get(void) {
  @autoreleasepool {
    NSArray<id<MTLDevice>> *arr = MTLCopyAllDevices();
    return (__bridge_retained void*)arr;  // retenido para mundo C
  }
}

void mf_devices_release(void* devices) {
  if (!devices) return;
  CFRelease((CFTypeRef)devices);
}

int get_device_count_impl(void* devices) {
  if (!devices) return 0;
  NSArray *arr = (__bridge NSArray*)devices;
  return (int)arr.count;
}

const char* get_device_name_impl(void* devices, int index) {
  if (!devices) return NULL;
  NSArray<id<MTLDevice>> *arr = (__bridge NSArray*)devices;
  if (index < 0 || index >= (int)arr.count) return NULL;
  NSString *name = [arr[index] name];
  const char *utf8 = [name UTF8String];
  if (!utf8) return NULL;
  size_t len = strlen(utf8);
  char *out = (char*)malloc(len + 1);
  if (!out) return NULL;
  memcpy(out, utf8, len + 1);
  return out;
}

void free_device_name_impl(const char* name) {
  if (name) free((void*)name);
}

uint64_t get_device_memory_impl(void* devices, int index) {
  if (!devices) return 0;
  NSArray<id<MTLDevice>> *arr = (__bridge NSArray*)devices;
  if (index < 0 || index >= (int)arr.count) return 0;
  id<MTLDevice> dev = arr[index];
  if ([dev respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
    return (uint64_t)[dev recommendedMaxWorkingSetSize];
  }
  return 0; // desconocido
}

int get_device_is_discrete_impl(void* devices, int index) {
  if (!devices) return 0;
  NSArray<id<MTLDevice>> *arr = (__bridge NSArray*)devices;
  if (index < 0 || index >= (int)arr.count) return 0;
  id<MTLDevice> dev = arr[index];

  if ([dev respondsToSelector:@selector(isLowPower)])
    return [dev isLowPower] ? 0 : 1;

  if ([dev respondsToSelector:@selector(hasUnifiedMemory)])
    return [dev hasUnifiedMemory] ? 0 : 1;

  return 1; // por defecto discreto
}


int get_device_is_headless_impl(void* devices, int index) {
  if (!devices) return 0;
  NSArray<id<MTLDevice>> *arr = (__bridge NSArray*)devices;
  if (index < 0 || index >= (int)arr.count) return 0;
  id<MTLDevice> dev = arr[index];
  return [dev respondsToSelector:@selector(isHeadless)] && [dev isHeadless] ? 1 : 0;
}

int get_device_has_unified_memory_impl(void* devices, int index) {
  if (!devices) return 0;
  NSArray<id<MTLDevice>> *arr = (__bridge NSArray*)devices;
  if (index < 0 || index >= (int)arr.count) return 0;
  id<MTLDevice> dev = arr[index];
  if ([dev respondsToSelector:@selector(hasUnifiedMemory)]) return [dev hasUnifiedMemory] ? 1 : 0;
  return 0;
}

static void _ew_cache_reset(SimpleMetalContext* ctx) {
  ctx->k_add  = NULL;
  ctx->k_sub  = NULL;
  ctx->k_mul  = NULL;
  ctx->k_div  = NULL;
  ctx->k_sqrt = NULL;

  ctx->ew_last_H = ctx->ew_last_W = ctx->ew_last_C = -1;
  ctx->ew_texA = ctx->ew_texB = ctx->ew_texO = NULL;
  ctx->ew_cppA = ctx->ew_cppO = 0;
}

static void _ew_cache_release(SimpleMetalContext* ctx) {
  @autoreleasepool {
    if (!ctx) return;
    id dev = (__bridge id)ctx->metal_device_ptr; (void)dev;

    if (ctx->k_add)  { CFBridgingRelease(ctx->k_add);  ctx->k_add  = NULL; }
    if (ctx->k_sub)  { CFBridgingRelease(ctx->k_sub);  ctx->k_sub  = NULL; }
    if (ctx->k_mul)  { CFBridgingRelease(ctx->k_mul);  ctx->k_mul  = NULL; }
    if (ctx->k_div)  { CFBridgingRelease(ctx->k_div);  ctx->k_div  = NULL; }
    if (ctx->k_sqrt) { CFBridgingRelease(ctx->k_sqrt); ctx->k_sqrt = NULL; }

    if (ctx->ew_texA){ CFBridgingRelease(ctx->ew_texA); ctx->ew_texA = NULL; }
    if (ctx->ew_texB){ CFBridgingRelease(ctx->ew_texB); ctx->ew_texB = NULL; }
    if (ctx->ew_texO){ CFBridgingRelease(ctx->ew_texO); ctx->ew_texO = NULL; }

    ctx->ew_cppA = ctx->ew_cppO = 0;
    ctx->ew_last_H = ctx->ew_last_W = ctx->ew_last_C = -1;
  }
}


void* mf_context_create(int device_id) {
  @autoreleasepool {
    NSArray<id<MTLDevice>> *arr = MTLCopyAllDevices();
    id<MTLDevice> dev = nil;
    if (arr.count > 0) {
      if (device_id >= 0 && device_id < (int)arr.count) dev = arr[device_id];
      else dev = arr.firstObject;
    } else {
      dev = MTLCreateSystemDefaultDevice();
    }
    if (!dev) return NULL;

    id<MTLCommandQueue> q = _sharedQueueForDevice(dev);  // misma cola que upload/download helpers
    if (!q) return NULL;

    SimpleMetalContext *ctx = (SimpleMetalContext*)calloc(1, sizeof(SimpleMetalContext));
    if (!ctx) return NULL;
    ctx->metal_device_ptr  = (__bridge_retained void*)dev;
    ctx->command_queue_ptr = (__bridge_retained void*)q;
    ctx->device_id         = device_id;
    ctx->is_valid          = 1;
    _ew_cache_reset(ctx);

#if METAL_ML_DEBUG
    LOG_VERBOSE("[MetalML] Using device: %@", dev.name);
#endif

    return (void*)ctx;
  }
}

void mf_context_destroy(void* context_ptr) {
  if (!context_ptr) return;
  SimpleMetalContext *ctx = (SimpleMetalContext*)context_ptr;

  /* 🔑 libera caché elementwise */
  _ew_cache_release(ctx);

  if (ctx->metal_device_ptr) {
    CFRelease((CFTypeRef)ctx->metal_device_ptr);
    ctx->metal_device_ptr = NULL;
  }
  if (ctx->command_queue_ptr) {
    CFRelease((CFTypeRef)ctx->command_queue_ptr);
    ctx->command_queue_ptr = NULL;
  }

  ctx->is_valid = 0;
  free(ctx);
}


static inline bool ctx_get_device_queue(void* ctx_ptr,
                                        id<MTLDevice>* outDev,
                                        id<MTLCommandQueue>* outQ)
{
  if (!ctx_ptr) return false;
  SimpleMetalContext* ctx = (SimpleMetalContext*)ctx_ptr;
  if (!ctx->metal_device_ptr || !ctx->command_queue_ptr) return false;
  if (outDev) *outDev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
  if (outQ)   *outQ   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
  return (*outDev && *outQ);
}



#pragma mark - (E) MatMul con MPS (FP32)



// ============================================================
//  Implementación: copia GPU→GPU de un batch (N=1) completo
// ============================================================

extern MT_Tensor *mt_tensor_clone_gpu_to_gpu(void *ctx_ptr, const MT_Tensor *src);

extern "C"
MT_Tensor *
mt_tensor_clone_gpu_to_gpu(void *ctx_ptr, const MT_Tensor *src)
{
    if (!ctx_ptr || !src) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: ctx o src nulos\n");
        return NULL;
    }

    SimpleMetalContext *ctx = (SimpleMetalContext *)ctx_ptr;
    id<MTLDevice> dev       = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;

    if (!dev || !q) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: device o queue nulos\n");
        return NULL;
    }

    if (!src->dev_buf) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: src->dev_buf NULL\n");
        return NULL;
    }

    size_t bytes = src->nbytes;
    if (bytes == 0) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: nbytes=0\n");
        return NULL;
    }

    fprintf(stderr, "[DEBUG] clone_gpu_to_gpu: preparando copia de %zu bytes\n", bytes);

    id<MTLBuffer> srcBuf = (__bridge id<MTLBuffer>)src->dev_buf;
    if (!srcBuf) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: srcBuf NULL\n");
        return NULL;
    }

    id<MTLBuffer> dstBuf = [dev newBufferWithLength:bytes
                                            options:mf_res_opt(dev)];
    if (!dstBuf) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: fallo al crear dstBuf\n");
        return NULL;
    }

    // Usa SIEMPRE 'cb' en este TU
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (!cb) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: fallo al crear commandBuffer\n");
        return NULL;
    }

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: fallo al crear blit encoder\n");
        return NULL;
    }

    fprintf(stderr, "[DEBUG] Ejecutando copyFromBuffer... (%zu bytes)\n", bytes);
    [blit copyFromBuffer:srcBuf sourceOffset:0
                toBuffer:dstBuf destinationOffset:0
                    size:bytes];
    [blit endEncoding];

    // id<MTLCommandBuffer> cb = [q commandBuffer];
    /* ... tus encoders/encodes aquí usando `cb` ... */
    MF_COMMIT(cb);
    if (g_mf_auto_sync) {
        MF_SYNC_CB(cb);
    } else {
        g_mf_last_cb = cb;
    }
    fprintf(stderr, "[OK] copyFromBuffer completado\n");

    MT_Tensor *dst = (MT_Tensor *)calloc(1, sizeof(MT_Tensor));
    if (!dst) {
        fprintf(stderr, "[ERR] clone_gpu_to_gpu: calloc falló\n");
        return NULL;
    }

    // copia metadata, pero el buffer se gestiona por dev_buf (no data CPU)
    memcpy(dst, src, sizeof(MT_Tensor));
    dst->dev_buf = (__bridge_retained void *)dstBuf;
    dst->data = NULL;
    dst->owns_data = 0;

    fprintf(stderr, "[OK] clone_gpu_to_gpu completado exitosamente (%zu bytes)\n", bytes);
    return dst;
}

// ============================================================
//  Implementación segura: mt_make_gpu_buffer_from_host()
//  Crea un MTLBuffer a partir de un bloque de memoria host
// ============================================================
extern "C"
void *mt_make_gpu_buffer_from_host(void *ctx_ptr,
                                   const void *host_buf,
                                   size_t nbytes)
{
    #if 0
    fprintf(stderr,
        "[DEBUG] mt_make_gpu_buffer_from_host(ctx=%p, host=%p, bytes=%zu)\n",
        ctx_ptr, host_buf, nbytes);
    #endif

    if (!ctx_ptr || !host_buf || nbytes == 0) {
        fprintf(stderr, "[ERROR] mt_make_gpu_buffer_from_host: argumento inválido\n");
        return NULL;
    }

    // 1️⃣ Verificar contexto
    SimpleMetalContext *ctx = (SimpleMetalContext *)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    if (!dev) {
        fprintf(stderr, "[ERROR] mt_make_gpu_buffer_from_host: device nulo\n");
        return NULL;
    }

    // 2️⃣ Validar lectura (previene segfaults por punteros colgados)
    const unsigned char *p = (const unsigned char *)host_buf;
    (void)p;
    

    // 3️⃣ Crear buffer GPU
    id<MTLBuffer> buf = nil;
    @try {
        buf = [dev newBufferWithBytes:host_buf
                               length:nbytes
                              options:mf_res_opt(dev)];
    }
    @catch (NSException *e) {
        fprintf(stderr, "[EXCEPTION] %s: %s\n",
                [[e name] UTF8String],
                [[e reason] UTF8String]);
        buf = nil;
    }

    if (!buf) {
        fprintf(stderr, "[ERROR] mt_make_gpu_buffer_from_host: fallo al crear buffer\n");
        return NULL;
    }

    // fprintf(stderr, "[DEBUG] GPU buffer creado OK: %p\n", buf);

    if (buf) g_mf_buf_make++;
    // Retenemos el objeto Metal con bridge (para liberarlo luego con __bridge_transfer)
    return (__bridge_retained void *)buf;
}

// ======================================================================
//  GPU→GPU slice de los primeros `n` batches de un tensor
//  Firma oficial (coincide con metal_impl.h):
//    MT_Tensor *mt_tensor_slice_n_batch_gpu(void *ctx_ptr,
//                                           const MT_Tensor *src,
//                                           size_t n);
//  - Si ctx_ptr == NULL, se toma src->ctx
// ======================================================================
extern "C"
MT_Tensor *
mt_tensor_slice_n_batch_gpu(void *ctx_ptr,
                            const MT_Tensor *src,
                            size_t n)
{
    if (!src) return NULL;
    if (n == 0) return NULL;
    if (src->ndims < 1) return NULL;

    if (!ctx_ptr)
        ctx_ptr = src->ctx;
    if (!ctx_ptr) {
        LOG_VERBOSE("[ERR slice] ctx_ptr NULL");
        return NULL;
    }

    int64_t N = src->dims[0];
    if (n > (size_t)N) return NULL;

    size_t total_bytes = src->nbytes;
    if (total_bytes == 0) {
        size_t elems = 1;
        for (int i = 0; i < src->ndims; ++i)
            elems *= (size_t)src->dims[i];
        total_bytes = elems * sizeof(float);
    }

    size_t bytes_per_batch = total_bytes / (size_t)N;
    size_t copy_bytes      = bytes_per_batch * n;

    MT_Tensor *dst = (MT_Tensor *)calloc(1, sizeof(MT_Tensor));
    if (!dst) return NULL;

    dst->ctx   = ctx_ptr;
    dst->ndims = src->ndims;
    dst->dims[0] = (int64_t)n;
    for (int i = 1; i < src->ndims; ++i)
        dst->dims[i] = src->dims[i];
    dst->nbytes    = copy_bytes;
    dst->owns_data = 0;
    dst->owner     = NULL;
    dst->dev_buf = NULL;
    dst->data      = NULL;

    SimpleMetalContext *ctx = (SimpleMetalContext *)ctx_ptr;
    bool can_gpu =
        (src->dev_buf != NULL) &&
        (ctx->metal_device_ptr  != NULL) &&
        (ctx->command_queue_ptr != NULL);

    if (can_gpu) {
        id<MTLDevice>       dev  = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
        id<MTLCommandQueue> q    = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
        id<MTLBuffer>       srcb = (__bridge id<MTLBuffer>)src->dev_buf;

        if (!dev || !q || !srcb) {
            free(dst);
            return NULL;
        }

        id<MTLBuffer> dstb =
            [dev newBufferWithLength:copy_bytes
                             options:mf_res_opt(dev)];
        if (!dstb) {
            free(dst);
            return NULL;
        }

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

        [be copyFromBuffer:srcb
              sourceOffset:0
                  toBuffer:dstb
         destinationOffset:0
                        size:copy_bytes];
        [be endEncoding];
        MF_COMMIT(cb);
        if (g_mf_auto_sync) {
          MF_SYNC_CB(cb);
        } else {
          g_mf_last_cb = cb;
        }

        dst->dev_buf = (__bridge_retained void *)dstb;
        return dst;
    }

    // CPU fallback
    if (!src->data) {
        free(dst);
        return NULL;
    }

    dst->data = (float *)malloc(copy_bytes);
    if (!dst->data) {
        free(dst);
        return NULL;
    }
    memcpy(dst->data, src->data, copy_bytes);
    dst->owns_data = 1;
    return dst;
}

// wrapper que llama usando el ctx del tensor
extern "C"
MT_Tensor *
tensor_slice_n_batch_impl(const MT_Tensor *src, size_t n)
{
    if (!src) return NULL;
    return mt_tensor_slice_n_batch_gpu(src->ctx, src, n);
}

// gpu → host necesario para el forward
int
mt_tensor_download_to_host(void *ctx_ptr, MT_Tensor *t)
{
  (void)ctx_ptr;

    if (!t) return 0;
    if (t->data && t->nbytes > 0) {
        // ya tiene host, nada que hacer
        return 1;
    }
    if (!t->dev_buf || t->nbytes == 0) {
        return 0;
    }

    // el buffer lo creamos con StorageModeShared,
    // así que podemos leerlo directo
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>) t->dev_buf;
    mf_managed_to_cpu(buf);   // GPU discreta: VRAM -> CPU (la cola es serial: espera también lo anterior)
    void *src = [buf contents];
    if (!src) return 0;

    void *dst = malloc(t->nbytes);
    if (!dst) return 0;

    memcpy(dst, src, t->nbytes);

    t->data = (float *) dst;
    t->owns_data = 1;
    return 1;
}


#pragma mark - (F) conv2d y maxpool (N=1, padding VALID)


// Conv2D con MPS (FP32, N=1, padding SAME/VALID/PAD explícito)
// - Input:  [1,H,W,C] NHWC
// - Kernel: [KH,KW,Cin,Cout] HWIO (Cin debe ser  igual a C)
extern "C"

// versión mejorada: acepta N>1, padding SAME/PAD/VALID, activaciones varias
// NOTA: no hace fallback CPU, siempre GPU (si sale todo 0, es legítimo con ReLU)
// NOTA2: el padding SAME se calcula explícitamente (no heurística)
// NOTA3: el padding explícito PAD se aplica tal cual (no heurística)
// NOTA4: el offset se calcula para que la salida no se desplace espacialmente
// NOTA5: si se usa SAME o PAD, el borde es Zero; si es VALID, es Clamp (o Zero, da igual)
// NOTA6: se ha añadido soporte para activaciones Leaky, Sigmoid y Tanh
// NOTA7: se ha eliminado el fallback CPU (si la salida es todo 0, puede ser legítimo con ReLU)
// NOTA9: se ha añadido soporte para N>1 (lotes, batches)
// NOTA10: se ha añadido soporte para C>=1 (canales de entrada, no solo 1 o 2)
// NOTA11: se ha añadido soporte para Cout>=1 (canales de salida, no solo 1 o 2)
// NOTA12: se ha añadido soporte para C y Cout arbitrarios (no solo múltiplos de 4)
  
extern "C"



// ============================================================
// dX = conv2d_backward_input  (GPU vía compute kernel Metal)
//
// Implementa:
//    dX[n,h,w,c] = Σ_{ky,kx,oc} dY[n,h-ky,w-kx,oc] * W_rot[ky,kx,c,oc]
// donde W_rot es el kernel rotado 180°.
//
// Layouts:
//    X,dY,dX → NHWC
//    W → HWIO  (convertido a OHWI rotado para GPU)
//
// EdgeMode = ZERO, Offset = (KW/2, KH/2)
// GPU 100%, validado contra gradiente numérico
// ============================================================
extern "C"


// ======================================================================
// === conv2d_mps_backward_dw and conv2d_mps_backward_db implementations
// ======================================================================

extern "C"
int conv2d_mps_backward_dw(
    void* ctx_ptr,
    const float* X, const float* dY,
    int N, int H, int W, int C,             // input NHWC (N must be 1)
    int KH, int KW, int Cin, int Cout,       // kernel dims
    int strideH, int strideW,
    int padTop, int padLeft, int padBottom, int padRight,
    float** out_data)
{
  @autoreleasepool {
    if (out_data) *out_data = nullptr;
    if (!ctx_ptr || !X || !dY || !out_data) return 0;
    if (N != 1) { MLDBG(@"[dW] only N=1 supported"); return 0; }
    if (Cin != C) { MLDBG(@"[dW] Cin(%d)!=C(%d)", Cin, C); return 0; }

    // ---- ctx/device/queue ----
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;

    // ---- OH/OW y padding efectivo (mismo criterio que conv2d_cpu_backward_dW) ----
    // pads = -1/-1/-1/-1 => SAME (TF): OH = ceil(H/stride), pT = floor(needH/2)
    const bool reqSAME = (padTop==-1 && padLeft==-1 && padBottom==-1 && padRight==-1);
    int OH, OW;
    if (reqSAME) {
      OH = (H + strideH - 1) / strideH;
      OW = (W + strideW - 1) / strideW;
      const int needH = (OH-1)*strideH + KH - H;
      const int needW = (OW-1)*strideW + KW - W;
      padTop  = (needH > 0) ? needH/2 : 0;
      padLeft = (needW > 0) ? needW/2 : 0;
    } else {
      OH = (H - KH + padTop + padBottom) / strideH + 1;
      OW = (W - KW + padLeft + padRight) / strideW + 1;
    }
    if (OH <= 0 || OW <= 0) { MLDBG(@"[dW] invalid OH/OW"); return 0; }

    // ---- buffers NHWC (lectura directa; vale para cualquier C) ----
    const NSUInteger bytesX  = (NSUInteger)((size_t)H  * W  * C    * sizeof(float));
    const NSUInteger bytesDY = (NSUInteger)((size_t)OH * OW * Cout * sizeof(float));
    id<MTLBuffer> bufX  = [dev newBufferWithBytes:X  length:bytesX  options:mf_res_opt(dev)];
    id<MTLBuffer> bufDY = [dev newBufferWithBytes:dY length:bytesDY options:mf_res_opt(dev)];
    if (!bufX || !bufDY) return 0;

    // ---- salida dW (heap via memcpy) ----
    const size_t outCount = (size_t)KH * (size_t)KW * (size_t)Cin * (size_t)Cout;
    const NSUInteger outBytes = (NSUInteger)(outCount * sizeof(float));
    id<MTLBuffer> outBuf = [dev newBufferWithLength:outBytes options:mf_res_opt(dev)];
    if (!outBuf) return 0;

    // ---- pipeline compute (compile-once static) ----
    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    static id<MTLLibrary> lib = nil;
    if (lib && lib.device != dev) lib = nil;   // compilado para otra GPU: recompilar
    NSError *err = nil;
    if (!ps) {
      static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      struct Params {
        uint H, W, Cin, Cout;
        uint KH, KW;
        uint OH, OW;
        uint sH, sW;
        int  pT, pL;
      };
      kernel void conv2d_dw_accum(
          device const float*                   xBuf   [[buffer(2)]],
          device const float*                   dyBuf  [[buffer(3)]],
          device float*                         dW     [[buffer(0)]],
          constant Params&                       P      [[buffer(1)]],
          uint gid [[thread_position_in_grid]])
      {
        const uint total = P.KH * P.KW * P.Cin * P.Cout;
        if (gid >= total) return;
        uint t = gid;
        const uint co = t % P.Cout; t /= P.Cout;
        const uint ci = t % P.Cin;  t /= P.Cin;
        const uint kw = t % P.KW;   t /= P.KW;
        const uint kh = t;

        float acc = 0.0f;
        for (uint oh=0; oh<P.OH; ++oh) {
          int iy = int(oh)*int(P.sH) - P.pT + int(kh);
          if (iy < 0 || iy >= int(P.H)) continue;
          for (uint ow=0; ow<P.OW; ++ow) {
            int ix = int(ow)*int(P.sW) - P.pL + int(kw);
            if (ix < 0 || ix >= int(P.W)) continue;

            const float xval = xBuf [ (uint(iy)*P.W  + uint(ix))*P.Cin  + ci ];
            const float gy   = dyBuf[ (oh*P.OW + ow)*P.Cout + co ];

            acc += xval * gy;
          }
        }
        dW[gid] = acc;
      }
      )MSL";
      lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      if (!lib || err) { MLDBG(@"[dW] lib err %@", err); return 0; }
      id<MTLFunction> fn = [lib newFunctionWithName:@"conv2d_dw_accum"];
      if (!fn) { MLDBG(@"[dW] fn missing"); return 0; }
      ps = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!ps || err) { MLDBG(@"[dW] ps err %@", err); return 0; }
    }

    struct Params { uint H,W,Cin,Cout,KH,KW,OH,OW,sH,sW; int pT,pL; } P =
      { (uint)H,(uint)W,(uint)Cin,(uint)Cout,(uint)KH,(uint)KW,(uint)OH,(uint)OW,(uint)strideH,(uint)strideW,padTop,padLeft };
    id<MTLBuffer> pbuf = [dev newBufferWithBytes:&P length:sizeof(P) options:mf_res_opt(dev)];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBuffer:bufX  offset:0 atIndex:2];
    [ce setBuffer:bufDY offset:0 atIndex:3];
    [ce setBuffer:outBuf offset:0 atIndex:0];
    [ce setBuffer:pbuf  offset:0 atIndex:1];

    const NSUInteger total = (NSUInteger)KH*(NSUInteger)KW*(NSUInteger)Cin*(NSUInteger)Cout;
    const NSUInteger tgW = 256;
    const NSUInteger numTg = (total + tgW - 1) / tgW;
    [ce dispatchThreadgroups:MTLSizeMake(numTg,1,1) threadsPerThreadgroup:MTLSizeMake(tgW,1,1)];
    [ce endEncoding];

    MF_COMMIT(cb);
    if (g_mf_auto_sync) {
      MF_SYNC_CB(cb);
    } else {
      g_mf_last_cb = cb;
    }

    float *host = (float*)malloc(outBytes);
    if (!host) return 0;
    mf_readback_sync(cb);
    mf_managed_to_cpu(outBuf);
    memcpy(host, [outBuf contents], outBytes);
    *out_data = host; // XS tomará propiedad

    MLDBG("[dW-backward] GPU OK  N=%d  dY:%dx%dx%d  X:%dx%dx%d  K:%dx%dx%d  stride=%dx%d  pad t/l/b/r=%d/%d/%d/%d",
          (int)N, (int)OH, (int)OW, (int)Cout,
          (int)H, (int)W, (int)C,
          (int)KH, (int)KW, (int)Cin,
          (int)strideH, (int)strideW,
          (int)padTop, (int)padLeft, (int)padBottom, (int)padRight);
    return 1;
  }
}

extern "C"
int conv2d_mps_backward_db(
    void* ctx_ptr,
    const float* dY,
    int N, int OH, int OW, int Cout,
    float** out_data)
{
  @autoreleasepool {
    if (out_data) *out_data = nullptr;
    if (!ctx_ptr || !dY || !out_data) return 0;
    if (N != 1) { MLDBG(@"[db] only N=1 supported"); return 0; }

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;

    int cppY=0;
    id<MTLTexture> texY = makeTextureForNHWC32F(dev, OH, OW, Cout, &cppY, /*canWrite=*/false);
    if (!texY) return 0;
    uploadNHWCToTexture32F(dY, OH, OW, Cout, dev, q, texY, cppY);

    const NSUInteger outBytes = (NSUInteger)Cout * sizeof(float);
    id<MTLBuffer> outBuf = [dev newBufferWithLength:outBytes options:mf_res_opt(dev)];
    if (!outBuf) return 0;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    static id<MTLLibrary> lib = nil;
    if (lib && lib.device != dev) lib = nil;   // compilado para otra GPU: recompilar
    NSError *err = nil;
    if (!ps) {
      static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      struct Params { uint OH, OW, Cout; };
      kernel void conv2d_db_reduce(
          texture2d_array<float, access::read>  dyTex [[texture(0)]],
          device float*                         db    [[buffer(0)]],
          constant Params&                       P     [[buffer(1)]],
          uint gid [[thread_position_in_grid]])
      {
        if (gid >= P.Cout) return;
        const uint co = gid;
        const uint s  = co / 4u;
        const uint c  = co % 4u;
        float acc = 0.0f;
        for (uint y=0; y<P.OH; ++y) {
          for (uint x=0; x<P.OW; ++x) {
            const float4 v = dyTex.read(uint2(x,y), s);
            const float gy = (c==0? v.x : (c==1? v.y : (c==2? v.z : v.w)));
            acc += gy;
          }
        }
        db[co] = acc;
      }
      )MSL";
      lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      if (!lib || err) { MLDBG(@"[db] lib err %@", err); return 0; }
      id<MTLFunction> fn = [lib newFunctionWithName:@"conv2d_db_reduce"];
      if (!fn) { MLDBG(@"[db] fn missing"); return 0; }
      ps = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!ps || err) { MLDBG(@"[db] ps err %@", err); return 0; }
    }

    struct Params { uint OH, OW, Cout; } P = { (uint)OH, (uint)OW, (uint)Cout };
    id<MTLBuffer> pbuf = [dev newBufferWithBytes:&P length:sizeof(P) options:mf_res_opt(dev)];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setTexture:(id<MTLTexture>)texY atIndex:0];
    [ce setBuffer:outBuf offset:0 atIndex:0];
    [ce setBuffer:pbuf  offset:0 atIndex:1];

    const NSUInteger tgW = 64;
    const NSUInteger numTg = (NSUInteger)((Cout + tgW - 1) / tgW);
    [ce dispatchThreadgroups:MTLSizeMake(numTg,1,1) threadsPerThreadgroup:MTLSizeMake(tgW,1,1)];
    [ce endEncoding];

    MF_COMMIT(cb);
    if (g_mf_auto_sync) {
      MF_SYNC_CB(cb);
    } else {
      g_mf_last_cb = cb;
    }

    float *host = (float*)malloc(outBytes);
    if (!host) return 0;
    mf_readback_sync(cb);
    mf_managed_to_cpu(outBuf);
    memcpy(host, [outBuf contents], outBytes);
    *out_data = host;

    MLDBG("[db-backward] GPU OK  N=%d  dY:%dx%dx%d",
          (int)N, (int)OH, (int)OW, (int)Cout);
    return 1;
  }
}


extern "C" {

/* ===============================
   Conv2D Backward - CPU (dX)  N>=1
   X:   [N,H,W,Cin]  dY:[N,OH,OW,Cout]  K:[KH,KW,Cin,Cout]
   Devuelve dX: [N,H,W,Cin]
================================== */

/* ===============================
   Conv2D Backward - CPU (dW)  N>=1
   X:   [N,H,W,Cin], dY: [N,OH,OW,Cout]
   Devuelve dW: [KH,KW,Cin,Cout]
================================== */
float* conv2d_cpu_backward_dW(
  const float* dY,   int N_dY,int OH,int OW,int Cout,
  const float* X,    int H,int W,int Cin,
  int KH,int KW,
  int strideH,int strideW,
  int padTop,int padLeft,int padBottom,int padRight)
{
  if (!X || !dY) return nullptr;
  if (N_dY<=0 || H<=0 || W<=0 || Cin<=0 || OH<=0 || OW<=0 || Cout<=0
      || KH<=0 || KW<=0 || strideH<=0 || strideW<=0) return nullptr;

  const size_t wCount = (size_t)KH*(size_t)KW*(size_t)Cin*(size_t)Cout;
  float* dW = (float*)calloc(wCount, sizeof(float));
  if (!dW) return nullptr;

  // Padding efectivo (igual criterio que forward/backward-dX)
  const bool reqSAME   = (padTop==-1 && padLeft==-1 && padBottom==-1 && padRight==-1);
  const bool hasExpPad = (!reqSAME) && (padTop||padLeft||padBottom||padRight);
  int pT=0, pL=0;
  if (reqSAME) {
    const int needH = ((OH-1)*strideH + KH - H);
    const int needW = ((OW-1)*strideW + KW - W);
    pT = (needH>0) ? needH/2 : 0;
    pL = (needW>0) ? needW/2 : 0;
  } else if (hasExpPad) {
    pT = padTop;  pL = padLeft;
  }

  // Indexado plano
  auto idxX = [&](int n,int y,int x,int c)->size_t {
    return ((((size_t)n*H + (size_t)y)*W + (size_t)x)*(size_t)Cin + (size_t)c);
  };
  auto idxY = [&](int n,int oh,int ow,int oc)->size_t {
    return ((((size_t)n*OH + (size_t)oh)*OW + (size_t)ow)*(size_t)Cout + (size_t)oc);
  };
  auto idxK = [&](int kh,int kw,int ic,int oc)->size_t {
    return ((((size_t)kh*KW + (size_t)kw)*(size_t)Cin + (size_t)ic)*(size_t)Cout + (size_t)oc);
  };

  // dW[kh,kw,ic,oc] = sum_{n,oh,ow} X[n, y, x, ic] * dY[n, oh, ow, oc]
  // donde y = oh*strideH - pT + kh   y   x = ow*strideW - pL + kw
  for (int kh=0; kh<KH; ++kh) {
    for (int kw=0; kw<KW; ++kw) {
      for (int ic=0; ic<Cin; ++ic) {
        for (int oc=0; oc<Cout; ++oc) {
          double acc = 0.0;
          for (int n=0; n<N_dY; ++n) {
            for (int oh=0; oh<OH; ++oh) {
              const int y = oh*strideH - pT + kh;
              if ((unsigned)y >= (unsigned)H) continue;
              for (int ow=0; ow<OW; ++ow) {
                const int x_ = ow*strideW - pL + kw;
                if ((unsigned)x_ >= (unsigned)W) continue;
                acc += (double)X[idxX(n,y,x_,ic)] * (double)dY[idxY(n,oh,ow,oc)];
              }
            }
          }
          dW[idxK(kh,kw,ic,oc)] = (float)acc;
        }
      }
    }
  }

  return dW;
}

/* ===============================
   Conv2D Backward - CPU (db)  N>=1
   Devuelve db: [Cout]  = sum_{n,oh,ow} dY[n,oh,ow,oc]
================================== */

} // extern "C"


// =========================== maxpool2d (GPU + Fallback) =====================
extern "C"




// =========================== maxpool2d backward (GPU + Fallback) =====================
// NOTA: el backward de maxpool2d es más sencillo que el forward, porque
// no hay modo SAME ni padding, y la salida es siempre VALID.

struct MPBwdParams2D {
  uint32_t inW, inH;
  uint32_t outW, outH;
  uint32_t poolW, poolH;
  uint32_t strideW, strideH;
};

struct MPBwdParamsArr {
  MPBwdParams2D P;
  uint32_t slices;
  uint32_t channels;
};

extern "C"


extern "C"



// ---------------------------------------------------------------------
// conv2d_transpose_mps_forward  (versión con rama RG(2ch) 1x1 por buffer)
// - Mantiene API pública: kernel [KH,KW,Cin(out),Cout(in)]
// - Calcula OH/OW (VALID / SAME sentinel -1)
// - Crea texturas NHWC32F con tus helpers (cppIn/cppOut = 1,2,4)
// - Rama NUEVA: cppIn==2 && cppOut==2 && KH==1 && KW==1  -> GPU con buffer W[4]
// - Otras combinaciones: return NULL (XS hará CPU fallback sin romper nada)
// ---------------------------------------------------------------------
extern "C"
void* conv2d_transpose_mps_forward(
  void* ctx_ptr,
  const float* input,  int N,int H,int W,int C,            // C == Cout (entrada API pública)
  const float* kernel, int KH,int KW,int Cin,int Cout,     // [KH,KW,Cin(out),Cout(in)]  (ya swappeado en XS)
  const float* bias,
  int strideH,int strideW,
  int padTop,int padLeft,int padBottom,int padRight,       // SAME => -1,-1,-1,-1  (XS ya lo traduce a pT/pL efectivos)
  int act_type, float act_param,
  float** out_data, int* outN,int* outH,int* outW,int* outC
) {
  @autoreleasepool {
    // --- validaciones mínimas ---
    // bias y activación se aplican en el kernel GPU (mismo criterio que la CPU)
    if (!ctx_ptr || !input || !kernel) { MLDBG("deconv: arg NULL"); return NULL; }
    if (N != 1)                          { MLDBG("deconv: N!=1 no soportado"); return NULL; }

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) { MLDBG("deconv: contexto metal invalido"); return NULL; }
    if (C != Cout)  { MLDBG("deconv: C(%d) != Cout(in)=%d", C, Cout); return NULL; }

    // --- salida y padding: MISMA regla que conv2d_transpose_cpu_forward_ex (Metal.xs) ---
    //     SAME: OH = H*s, pT = floor(pad/2) (regla TF; decidido 2026-11-19)
    //     VALID / explícito: OH = (H-1)*s - pT - pB + KH
    const bool reqSAME = (padTop==-1 && padLeft==-1 && padBottom==-1 && padRight==-1);
    int pT = 0, pL = 0, OH = 0, OW = 0;
    if (reqSAME) {
      OH = H * strideH;  OW = W * strideW;
      int pH = (H - 1)*strideH + KH - OH; if (pH < 0) pH = 0;
      int pW = (W - 1)*strideW + KW - OW; if (pW < 0) pW = 0;
      pT = pH / 2;  pL = pW / 2;
    } else {
      const int t = padTop    > 0 ? padTop    : 0;
      const int l = padLeft   > 0 ? padLeft   : 0;
      const int b = padBottom > 0 ? padBottom : 0;
      const int r = padRight  > 0 ? padRight  : 0;
      pT = t; pL = l;
      OH = (H - 1)*strideH - t - b + KH;
      OW = (W - 1)*strideW - l - r + KW;
    }
    if (OH <= 0 || OW <= 0) { MLDBG("deconv: salida invalida %dx%d", OH,OW); return NULL; }

    // --- buffers (lectura directa NHWC; vale para cualquier C, K, stride) ---
    const size_t inCount  = (size_t)H  * W  * C;
    const size_t kCount   = (size_t)KH * KW * Cin * Cout;
    const size_t outCount = (size_t)OH * OW * Cin;
    id<MTLBuffer> bufX = [dev newBufferWithBytes:input  length:inCount*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bufK = [dev newBufferWithBytes:kernel length:kCount *sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bufB = bias
      ? [dev newBufferWithBytes:bias length:(size_t)Cin*sizeof(float) options:mf_res_opt(dev)]
      : [dev newBufferWithLength:sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bufY = [dev newBufferWithLength:outCount*sizeof(float) options:mf_res_opt(dev)];
    if (!bufX || !bufK || !bufB || !bufY) { MLDBG("deconv: OOM buffers"); return NULL; }

    // --- pipeline (compilado una vez) ---
    // Un hilo por salida y[oy,ox,o] (forma "gather", sin atomics):
    //   y[oy,ox,o] = b[o] + sum_{ky,kx,c} x[iy,ix,c] * k[ky,kx,o,c]
    //   con iy = (oy + pT - ky)/s  si es entero y está en rango (ídem ix)
    // Kernel backend [KH,KW,Cin(out),Cout(in)] (swap ya hecho en XS), igual que la CPU.
    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      struct P {
        int H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL;
        int hasBias, act; float actParam;
      };
      kernel void deconv2d_gather(
          device const float* x  [[buffer(0)]],
          device const float* k  [[buffer(1)]],
          device const float* b  [[buffer(2)]],
          device float*       y  [[buffer(3)]],
          constant P&         p  [[buffer(4)]],
          uint gid [[thread_position_in_grid]])
      {
        const uint total = uint(p.OH) * uint(p.OW) * uint(p.CO);
        if (gid >= total) return;
        const int o  = int(gid % uint(p.CO));
        const int t  = int(gid / uint(p.CO));
        const int ox = t % p.OW;
        const int oy = t / p.OW;

        float acc = p.hasBias ? b[o] : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
          const int ny = oy + p.pT - ky;
          if (ny < 0 || (ny % p.sH) != 0) continue;
          const int iy = ny / p.sH;
          if (iy >= p.H) continue;
          for (int kx = 0; kx < p.KW; ++kx) {
            const int nx = ox + p.pL - kx;
            if (nx < 0 || (nx % p.sW) != 0) continue;
            const int ix = nx / p.sW;
            if (ix >= p.W) continue;
            device const float* xp = x + (iy * p.W + ix) * p.C;
            device const float* kp = k + ((ky * p.KW + kx) * p.CO + o) * p.C;
            for (int c = 0; c < p.C; ++c) acc += xp[c] * kp[c];
          }
        }
        switch (p.act) {
          case 1: acc = max(acc, 0.0f); break;
          case 2: acc = acc > 0.0f ? acc : p.actParam * acc; break;
          case 3: acc = 1.0f / (1.0f + exp(-acc)); break;
          case 4: acc = tanh(acc); break;
          default: break;
        }
        y[gid] = acc;
      }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      if (!lib) { MLDBG("deconv: lib err %s", [[err localizedDescription] UTF8String]); return NULL; }
      id<MTLFunction> fn = [lib newFunctionWithName:@"deconv2d_gather"];
      if (!fn) { MLDBG("deconv: fn missing"); return NULL; }
      ps = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!ps) { MLDBG("deconv: ps err %s", [[err localizedDescription] UTF8String]); return NULL; }
    }

    struct P { int H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL; int hasBias, act; float actParam; } prm =
      { H, W, C, OH, OW, Cin, KH, KW, strideH, strideW, pT, pL, bias ? 1 : 0, act_type, act_param };

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bufX offset:0 atIndex:0];
    [enc setBuffer:bufK offset:0 atIndex:1];
    [enc setBuffer:bufB offset:0 atIndex:2];
    [enc setBuffer:bufY offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof(prm) atIndex:4];
    const NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((outCount + tg - 1)/tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_commit_cb(cb);

    float *host = (float*)malloc(outCount * sizeof(float));
    if (!host) { MLDBG("deconv: OOM host"); return NULL; }
    mf_readback_sync(cb);
    if (cb.status == MTLCommandBufferStatusError) { free(host); return NULL; }
    mf_managed_to_cpu(bufY);
    memcpy(host, [bufY contents], outCount * sizeof(float));

    MLDBG("deconv GPU: %dx%dx%d -> %dx%dx%d  K=%dx%d s=%dx%d pT=%d pL=%d%s",
          H,W,C, OH,OW,Cin, KH,KW, strideH,strideW, pT,pL, reqSAME?" (SAME)":"");
    *out_data = host; *outN = 1; *outH = OH; *outW = OW; *outC = Cin;
    return (void*)host;
  }
}




// ============================================================
// upsample2x_forward (GPU, NHWC)
//
// Propósito
//   Escala espacialmente por 2× (nearest/replicate) un tensor NHWC:
//   cada píxel de entrada se replica a un bloque 2×2 en la salida.
//
// Definición
//   Y[n, 2h+i, 2w+j, c] = X[n, h, w, c],   con i,j ∈ {0,1}
//
// Formato / Layout
//   Tensores en NHWC. GPU vía texturas:
//     C=1  -> R32F (texture2d<float>)
//     C=2  -> RG32F (texture2d<float>)
//     C≥3  -> RGBA32F (texture2d_array<float>) por slices de 4 canales
//
// Kernels MSL
//   - upsample2x_r32f             (C==1)
//   - upsample2x_rg32f            (C==2)
//   - upsample2x_rgba32f_array    (C≥3, sliceado por 4)
//
// Entrada / Salida
//   X : [N, H, W, C]         (N=1 en la ruta actual)
//   Y : [N, 2H, 2W, C]
//
// Requisitos
//   - N=1 (se codifica una imagen por vez).
//   - Sin padding ni filtros; réplica nearest pura.
//   - Usa helpers NHWC32F (makeTextureForNHWC32F / upload / download).
//
// Rendimiento
//   - Dispatch por (OW,OH,ceil(C/4)) para la ruta 2DArray.
//   - Para C=1/2 se usan rutas R/RG 2D para minimizar sobrecosto.
//   - Workgroup típico 8×8.
//
// Notas
//   - La descarga a CPU se hace para compatibilidad con tests existentes.
//   - Para N&gt;1 en el futuro, mover N al grid.z o iterar externamente.
// ============================================================
extern "C"
void* upsample2x_forward(
  void* ctx_ptr,
  const float* input, int N,int H,int W,int C,
  float** out_data, int* outN,int* outH,int* outW,int* outC)
{
  @autoreleasepool {
    if (!ctx_ptr || !input) return NULL;
    if (N != 1 || H<=0 || W<=0 || C<=0) return NULL;

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    const int OH = H * 2;
    const int OW = W * 2;

    // 1) Texturas de entrada/salida en función de C (cpp=1,2,4 con 2D o 2DArray)
    int cppIn=0, cppOut=0;
    id<MTLTexture> texIn  = makeTextureForNHWC32F(dev, H,  W,  C, &cppIn,  false);
    id<MTLTexture> texOut = makeTextureForNHWC32F(dev, OH, OW, C, &cppOut, true );
    if (!texIn || !texOut) return NULL;

    // 2) Subimos datos (usa tus helpers actuales; no cambiamos su firma)
    uploadNHWCToTexture32F(input, H, W, C, texIn, cppIn);

    // 3) Compilamos kernels
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.fastMathEnabled = YES;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(program_source_upsample) options:opts error:&err];
    if (!lib) {
      MLDBG("upsample2x: compute lib error: %s", [[err localizedDescription] UTF8String]);
      return NULL;
    }

    id<MTLFunction> fnR   = [lib newFunctionWithName:@"upsample2x_r32f"];
    id<MTLFunction> fnRG  = [lib newFunctionWithName:@"upsample2x_rg32f"];
    id<MTLFunction> fnArr = [lib newFunctionWithName:@"upsample2x_rgba32f_array"];

    id<MTLComputePipelineState> psoR   = nil;
    id<MTLComputePipelineState> psoRG  = nil;
    id<MTLComputePipelineState> psoArr = nil;

    if (fnR)   psoR   = [dev newComputePipelineStateWithFunction:fnR   error:&err];
    if (fnRG)  psoRG  = [dev newComputePipelineStateWithFunction:fnRG  error:&err];
    if (fnArr) psoArr = [dev newComputePipelineStateWithFunction:fnArr error:&err];

    if ((C==1 && !psoR) || (C==2 && !psoRG) || (C>=4 && !psoArr)) {
      MLDBG("upsample2x: pipeline build failed");
      return NULL;
    }

    // 4) Command buffer / encoder
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    struct Params2D { uint32_t inW,inH,outW,outH; };
    struct ParamsArr { Params2D P; uint32_t slices; uint32_t channels; };

    // 5) Dispatch por ruta
    if (C == 1 && cppIn == 1 && cppOut == 1) {
      [enc setComputePipelineState:psoR];
      [enc setTexture:texIn  atIndex:0];
      [enc setTexture:texOut atIndex:1];
      Params2D P = { (uint32_t)W,(uint32_t)H,(uint32_t)OW,(uint32_t)OH };
      [enc setBytes:&P length:sizeof(P) atIndex:0];

      const NSUInteger tgx = 8, tgy = 8;
      MTLSize grid = MTLSizeMake((NSUInteger)OW, (NSUInteger)OH, 1);
      MTLSize tgs  = MTLSizeMake(tgx, tgy, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];

    } else if (C == 2 && cppIn == 2 && cppOut == 2) {
      [enc setComputePipelineState:psoRG];
      [enc setTexture:texIn  atIndex:0];
      [enc setTexture:texOut atIndex:1];
      Params2D P = { (uint32_t)W,(uint32_t)H,(uint32_t)OW,(uint32_t)OH };
      [enc setBytes:&P length:sizeof(P) atIndex:0];

      const NSUInteger tgx = 8, tgy = 8;
      MTLSize grid = MTLSizeMake((NSUInteger)OW, (NSUInteger)OH, 1);
      MTLSize tgs  = MTLSizeMake(tgx, tgy, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];

    } else {
      // C >= 4 → 2DArray RGBA32F (slices = ceil(C/4))
      [enc setComputePipelineState:psoArr];
      [enc setTexture:texIn  atIndex:0];
      [enc setTexture:texOut atIndex:1];

      const uint32_t slices = (uint32_t)((C + 3) / 4);
      ParamsArr A = { { (uint32_t)W,(uint32_t)H,(uint32_t)OW,(uint32_t)OH }, slices, (uint32_t)C };
      [enc setBytes:&A length:sizeof(A) atIndex:0];

      const NSUInteger tgx = 8, tgy = 8;
      MTLSize grid = MTLSizeMake((NSUInteger)OW, (NSUInteger)OH, (NSUInteger)slices);
      MTLSize tgs  = MTLSizeMake(tgx, tgy, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
    }

    [enc endEncoding];
    mf_commit_cb(cb);

    // 6) Descargar resultado a CPU (helpers actuales)
    const size_t outCount = (size_t)OH * (size_t)OW * (size_t)C;
    float *host = (float*)malloc(outCount * sizeof(float));
    if (!host) return NULL;
    mf_readback_sync(cb);
    downloadTextureToNHWC32F(texOut, host, OH, OW, C, cppOut);

    *out_data = host; *outN = 1; *outH = OH; *outW = OW; *outC = C;
    MLDBG("upsample2x: GPU done %dx%dx%d", OH, OW, C);
    return (void*)host;
  }
}


// -----------------------------------------------------------------------------
// Backward upsample2x (NHWC) — usa helpers de 6 args como en forward()
// Requiere que en program_source_upsample existan:
//   upsample2x_bwd_r32f, upsample2x_bwd_rg32f, upsample2x_bwd_rgba32f_array
// y que sus structs de parámetros coincidan con estos layouts.
// -----------------------------------------------------------------------------

// ============================================================
// upsample2x_backward (GPU, NHWC)
//
// Propósito
//   Calcula dX a partir de dY cuando la capa previa fue
//   upsample2x (nearest). Para cada píxel de X, suma el
//   gradiente de su bloque 2x2 en Y.
//
// Definición
//   dX[n,h,w,c] = dY[n, 2h,   2w,   c]
//                + dY[n, 2h,   2w+1, c]
//                + dY[n, 2h+1, 2w,   c]
//                + dY[n, 2h+1, 2w+1, c]
//
// Formato / Layout
//   Tensores en NHWC. GPU vía texturas:
//     C=1  -> R32F (texture2d<float>)
//     C=2  -> RG32F (texture2d<float>)
//     C>=3 -> RGBA32F (texture2d_array<float>) por slices de 4 canales
//
// Kernels MSL
//   - upsample2x_bwd_r32f            (C==1)
//   - upsample2x_bwd_rg32f           (C==2)
//   - upsample2x_bwd_rgba32f_array   (C>=3, sliceado por 4)
//
// Entrada / Salida
//   dY: [N, 2H, 2W, C]  (solo N=1 en estas rutas actuales)
//   dX: [N, H,  W,  C]
//
// Requisitos
//   - N=1 (la cola actual codifica por imagen).
//   - dY tamaño exactamente 2x en H y W respecto a X.
//   - Sin padding; mapeo directo por duplicación nearest.
//
// Rendimiento
//   - Dispatch por (W,H,ceil(C/4)) en el kernel array.
//   - Para el último slice, se enmascaran canales > C.
//   - Usa rutas R/RG para C=1/2 evitando sobrecosto RGBA.
//
// Notas
//   - Copia/descarga entre CPU<->GPU con blit alineado a 256 B.
//   - Si a futuro se soporta N>1, el índice n entra en el grid.z
//     o se procesa en un bucle externo por imagen.
// ============================================================


// Deben coincidir con los "constant" structs en MSL
struct Up2xBwdParams {
  uint32_t W;
  uint32_t H;
};

struct Up2xBwdArrParams {
  uint32_t WH[2];   // {W, H}
  uint32_t slices;  // (C+3)/4
  uint32_t C;       // canales reales
};

extern "C"
void* upsample2x_backward(
  void* ctx_ptr,
  const float* dY,     // grad output (OH x OW x C), NHWC
  int N, int OH, int OW, int C,
  float** out_dX, int* outN, int* outH, int* outW, int* outC)
{
  @autoreleasepool {
    if (!ctx_ptr || !dY) return NULL;
    if (N != 1 || OH<=0 || OW<=0 || C<=0) return NULL;
    if ((OH & 1) || (OW & 1)) return NULL; // OH y OW deben ser pares

    const int H = OH / 2;
    const int W = OW / 2;

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    int cppIn=0, cppOut=0;
    // In: dY (OH,OW,C), Out: dX (H,W,C)
    id<MTLTexture> texIn  = makeTextureForNHWC32F(dev, OH, OW, C, &cppIn,  /*isWrite*/false);
    id<MTLTexture> texOut = makeTextureForNHWC32F(dev, H,  W,  C, &cppOut, /*isWrite*/true );
    if (!texIn || !texOut) return NULL;

    // Subir dY (helpers 6 args, igual que en forward)
    uploadNHWCToTexture32F(dY, OH, OW, C, texIn, cppIn);

    // Compilar kernels
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.fastMathEnabled = YES;

    id<MTLLibrary> lib = [dev newLibraryWithSource:@(program_source_upsample) options:opts error:&err];
    if (!lib) {
      MLDBG("upsample2x_bwd: compute lib error: %s", [[err localizedDescription] UTF8String]);
      return NULL;
    }

    id<MTLFunction> fnR   = [lib newFunctionWithName:@"upsample2x_bwd_r32f"];
    id<MTLFunction> fnRG  = [lib newFunctionWithName:@"upsample2x_bwd_rg32f"];
    id<MTLFunction> fnArr = [lib newFunctionWithName:@"upsample2x_bwd_rgba32f_array"];

    id<MTLComputePipelineState> psoR  = fnR  ? [dev newComputePipelineStateWithFunction:fnR  error:&err] : nil;
    id<MTLComputePipelineState> psoRG = fnRG ? [dev newComputePipelineStateWithFunction:fnRG error:&err] : nil;
    id<MTLComputePipelineState> psoA  = fnArr? [dev newComputePipelineStateWithFunction:fnArr error:&err] : nil;

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    MLDBG("upsample2x_bwd: C=%d cppIn=%d cppOut=%d  | dY= %dx%dxC  dX= %dx%dxC",
          C, cppIn, cppOut, OH, OW, H, W);

    // Despacho en el espacio de dX (W x H x slices)
    if (cppIn==1 && cppOut==1) {
      // R32F
      if (!psoR) { [enc endEncoding]; 
      MF_COMMIT(cb);
      if (g_mf_auto_sync) {
          MF_SYNC_CB(cb);   // hace el wait y ya setea g_mf_last_cb
      } else {
          g_mf_last_cb = cb;
      }
      return NULL; }
      [enc setComputePipelineState:psoR];
      [enc setTexture:texIn  atIndex:0]; // dY
      [enc setTexture:texOut atIndex:1]; // dX
      struct Up2xBwdParams P = { (uint32_t)W, (uint32_t)H };
      [enc setBytes:&P length:sizeof(P) atIndex:0];
      MTLSize grid = MTLSizeMake((NSUInteger)W, (NSUInteger)H, 1);
      MTLSize tgs  = MTLSizeMake(8,8,1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];

    } else if (cppIn==2 && cppOut==2) {
      // RG32F
      if (!psoRG) { [enc endEncoding]; 
      MF_COMMIT(cb);
      if (g_mf_auto_sync) {
          MF_SYNC_CB(cb);   // hace el wait y ya setea g_mf_last_cb
      } else {
          g_mf_last_cb = cb;
      }
      return NULL; }
      [enc setComputePipelineState:psoRG];
      [enc setTexture:texIn  atIndex:0];
      [enc setTexture:texOut atIndex:1];
      struct Up2xBwdParams P = { (uint32_t)W, (uint32_t)H };
      [enc setBytes:&P length:sizeof(P) atIndex:0];
      MTLSize grid = MTLSizeMake((NSUInteger)W, (NSUInteger)H, 1);
      MTLSize tgs  = MTLSizeMake(8,8,1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];

    } else {
      // RGBA32F Array (C>=3)
      if (!psoA) { [enc endEncoding];
      MF_COMMIT(cb);
      if (g_mf_auto_sync) {
          MF_SYNC_CB(cb);   // hace el wait y ya setea g_mf_last_cb
      } else {
          g_mf_last_cb = cb;
      }
      return NULL; }
      [enc setComputePipelineState:psoA];
      [enc setTexture:texIn  atIndex:0];
      [enc setTexture:texOut atIndex:1];
      uint32_t slices = (uint32_t)((C + 3) / 4);
      struct Up2xBwdArrParams A = { { (uint32_t)W,(uint32_t)H }, slices, (uint32_t)C };
      [enc setBytes:&A length:sizeof(A) atIndex:0];
      MTLSize grid = MTLSizeMake((NSUInteger)W, (NSUInteger)H, (NSUInteger)slices);
      MTLSize tgs  = MTLSizeMake(8,8,1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tgs];
    }

    [enc endEncoding];
    mf_commit_cb(cb);

    // Descargar dX (helpers 6 args, igual que en forward)
    const size_t outCount = (size_t)H * (size_t)W * (size_t)C;
    float *host = (float*)malloc(outCount * sizeof(float));
    if (!host) return NULL;

    mf_readback_sync(cb);
    downloadTextureToNHWC32F(texOut, host, H, W, C, cppOut);

    *out_dX = host; *outN = 1; *outH = H; *outW = W; *outC = C;
    MLDBG("upsample2x_bwd: GPU done %dx%dx%d", H, W, C);
    return (void*)host;
  }
}




// ============================================================
// ReLU Backward (NHWC) – GPU vía compute
//
// Calcula:
//   dX = dY * 1[X &gt; 0]    (elementwise)
//
// Entradas/Salidas:
//   X   : float32 [N,H,W,C] (no se modifica)
//   dY  : float32 [N,H,W,C]
//   out : float32 [N,H,W,C] (malloc en host)
//
// Implementación:
//   – Compute kernel con buffers (StorageModeShared)
//   – Mapea 1D sobre N*H*W*C, con grupos de 256 hilos (clamp a max del device)
//   – Pipeline cacheado vía getReLUBwdPS()
//
// Notas:
//   – Variante in-place disponible: relu_mps_backward_inplace()
//   – Validado contra referencia CPU.


int relu_mps_backward_inplace(
  void* ctx_ptr,
  const float* X,
  float* dY_inout,
  int N,int H,int W,int C
) {
  if (!ctx_ptr || !X || !dY_inout || N<=0 || H<=0 || W<=0 || C<=0) {
    MLDBG("relu_bw_inplace: bad args");
    return 0;
  }

  id<MTLDevice> dev = nil; id<MTLCommandQueue> q = nil;
  if (!ctx_get_device_queue(ctx_ptr, &dev, &q)) {
    MLDBG("relu_bw_inplace: NO-DEVICE/QUEUE");
    return 0;
  }

  const uint64_t numel = (uint64_t)N * (uint64_t)H * (uint64_t)W * (uint64_t)C;
  const size_t   bytes = (size_t)numel * sizeof(float);

  id<MTLComputePipelineState> ps = get_relu_bw_inplace_ps(dev);
  if (!ps) { MLDBG("relu_bw_inplace: no pipeline"); return 0; }

  // Buffers sin copia: cero-copy sobre memoria host (StorageModeShared)
  MTLResourceOptions opts = MTLResourceStorageModeShared;
  id<MTLBuffer> bx  = [dev newBufferWithBytesNoCopy:(void*)X
                                             length:bytes
                                            options:opts
                                        deallocator:nil];
  id<MTLBuffer> bdy = [dev newBufferWithBytesNoCopy:(void*)dY_inout
                                             length:bytes
                                            options:opts
                                        deallocator:nil];
  if (!bx || !bdy) { MLDBG("relu_bw_inplace: buffer alloc failed"); return 0; }

  id<MTLBuffer> bN = [dev newBufferWithBytes:&numel length:sizeof(uint) options:opts];
  if (!bN) { MLDBG("relu_bw_inplace: const buffer failed"); return 0; }

  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  [enc setBuffer:bx  offset:0 atIndex:0];
  [enc setBuffer:bdy offset:0 atIndex:1];
  [enc setBuffer:bN  offset:0 atIndex:2];

  const NSUInteger tg = 256;
  const NSUInteger tpg = (NSUInteger)((numel + tg - 1) / tg);
  (void)tpg;
  MTLSize grid  = MTLSizeMake((NSUInteger)numel, 1, 1);
  MTLSize tsize = MTLSizeMake(tg, 1, 1);
  [enc dispatchThreads:grid threadsPerThreadgroup:tsize];
  [enc endEncoding];
  mf_commit_cb(cb);

  // MLDBG("relu_bw_inplace: GPU OK (N=%d H=%d W=%d C=%d, bytes=%zu)", N,H,W,C, bytes);
  return 1;
}


// -----------------------------------------------------------------------------
// Element-wise (binary/unary) usando MPSImage
// Requiere que el contexto Metal esté inicializado y que MPS esté disponible.
// Usa tus helpers NHWC (no NHWC32F) para maximizar compatibilidad con XS.
// -----------------------------------------------------------------------------

// ⬇️ IMPORTANTE: usa forward-decls "static" (coherentes con tus defs reales)
static id<MTLTexture> makeTextureForNHWC32F(id<MTLDevice> dev, int H,int W,int C, int* outCPP, bool canWrite);
static void uploadNHWCToTexture32F(const float* src, int H,int W,int C, id<MTLTexture> tex, int cpp);
static void downloadTextureToNHWC32F(id<MTLTexture> tex, float* dst, int H,int W,int C, int cpp);

/* ----- binary (add/sub/mul/div) ----- */
// -----------------------------------------------------------------------------
// Elementwise binario en GPU (add, sub, mul, div) con MPSImage
// Usa helpers NHWC 32F: makeTextureForNHWC32F / uploadNHWCToTexture32F / downloadTextureToNHWC32F
// -----------------------------------------------------------------------------

int eltwise_binary_mps(
  void* ctx_ptr,
  const float* A, const float* B,
  int N, int H, int W, int C,
  int op,
  float /*eps_min*/,
  float** out_data
){
  @autoreleasepool {
    if (!ctx_ptr || !A || !B || !out_data) return 0;
    if (N<=0 || H<=0 || W<=0 || C<=0) return 0;

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;

    // texturas reusables
    int cppA=0, cppO=0;
    if (!ew_ensure_textures(ctx, dev, H, W, C, &cppA, &cppO)) return 0;
    id<MTLTexture> texA = (__bridge id<MTLTexture>)ctx->ew_texA;
    id<MTLTexture> texB = (__bridge id<MTLTexture>)ctx->ew_texB;
    id<MTLTexture> texO = (__bridge id<MTLTexture>)ctx->ew_texO;

    id k = get_eltwise_kernel(ctx, dev, op);
    if (!k) return 0;

    const size_t perImg = (size_t)H * (size_t)W * (size_t)C;
    float *host = (float*)malloc((size_t)N * perImg * sizeof(float));
    if (!host) return 0;

    for (int n=0; n<N; ++n) {
      const float* a_n = A + (size_t)n * perImg;
      const float* b_n = B + (size_t)n * perImg;

      uploadNHWCToTexture32F(a_n, H, W, C, texA, cppA);
      uploadNHWCToTexture32F(b_n, H, W, C, texB, cppA);

      MPSImage *imgA = [[MPSImage alloc] initWithTexture:texA featureChannels:C];
      MPSImage *imgB = [[MPSImage alloc] initWithTexture:texB featureChannels:C];
      MPSImage *imgO = [[MPSImage alloc] initWithTexture:texO featureChannels:C];

      id<MTLCommandBuffer> cb = [q commandBuffer];
      [(MPSImageArithmetic*)k encodeToCommandBuffer:cb
                                      primaryImage:imgA
                                    secondaryImage:imgB
                                 destinationImage:imgO];
      mf_commit_cb(cb);

      float* o_n = host + (size_t)n * perImg;
      mf_readback_sync(cb);
      downloadTextureToNHWC32F(texO, o_n, H, W, C, cppO);
    }

    *out_data = host;
    return 1;
  }
}

// -----------------------------------------------------------------------------
// Elementwise unario sqrt en GPU (MPSImageSquareRoot / alternativa)
// -----------------------------------------------------------------------------

int eltwise_unary_sqrt_mps(
  void* ctx_ptr,
  const float* X,
  int N, int H, int W, int C,
  float** out_data
){
  @autoreleasepool {
    if (!ctx_ptr || !X || !out_data) return 0;
    if (N<=0 || H<=0 || W<=0 || C<=0) return 0;

    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;

    int cppX=0, cppO=0;
    if (!ew_ensure_textures(ctx, dev, H, W, C, &cppX, &cppO)) return 0;
    id<MTLTexture> texX = (__bridge id<MTLTexture>)ctx->ew_texA; // reutiliza slot A
    id<MTLTexture> texO = (__bridge id<MTLTexture>)ctx->ew_texO;

    id k = get_unary_sqrt_kernel(ctx, dev);
    if (!k) return 0;

    const size_t perImg = (size_t)H * (size_t)W * (size_t)C;
    float *host = (float*)malloc((size_t)N * perImg * sizeof(float));
    if (!host) return 0;

    for (int n=0; n<N; ++n) {
      const float* x_n = X + (size_t)n * perImg;

      uploadNHWCToTexture32F(x_n, H, W, C, texX, cppX);

      MPSImage *imgX = [[MPSImage alloc] initWithTexture:texX featureChannels:C];
      MPSImage *imgO = [[MPSImage alloc] initWithTexture:texO featureChannels:C];

      id<MTLCommandBuffer> cb = [q commandBuffer];
      [k encodeToCommandBuffer:cb sourceImage:imgX destinationImage:imgO];
      mf_commit_cb(cb);

      float* o_n = host + (size_t)n * perImg;
      mf_readback_sync(cb);
      downloadTextureToNHWC32F(texO, o_n, H, W, C, cppO);
    }

    *out_data = host;
    return 1;
  }
}




int elementwise_add_mps(void* ctx_ptr,
  const float* A,const float* B,
  int N,int H,int W,int C,
  float** out_data) {
    return eltwise_binary_mps(ctx_ptr,A,B,N,H,W,C,ELT_ADD,0.0f,out_data);
}

int elementwise_sub_mps(void* ctx_ptr,
  const float* A,const float* B,
  int N,int H,int W,int C,
  float** out_data) {
    return eltwise_binary_mps(ctx_ptr,A,B,N,H,W,C,ELT_SUB,0.0f,out_data);
}

int elementwise_mul_mps(void* ctx_ptr,
  const float* A,const float* B,
  int N,int H,int W,int C,
  float** out_data) {
    return eltwise_binary_mps(ctx_ptr,A,B,N,H,W,C,ELT_MUL,0.0f,out_data);
}

int elementwise_div_mps(void* ctx_ptr,
  const float* A,const float* B,
  int N,int H,int W,int C,
  float** out_data) {
    return eltwise_binary_mps(ctx_ptr,A,B,N,H,W,C,ELT_DIV,1e-8f,out_data);
}

int elementwise_sqrt_mps(void* ctx_ptr,
  const float* A,
  int N,int H,int W,int C,
  float** out_data) {
    return eltwise_unary_sqrt_mps(ctx_ptr,A,N,H,W,C,out_data);
}


// ============================================================
// InstanceNorm (NHWC) – GPU vía compute kernels Metal
//
// Implementa (por instancia n y canal c):
//   μ[n,c] = mean_{h,w} X[n,h,w,c]
//   σ²[n,c] = var_{h,w}  X[n,h,w,c]
//   Y[n,h,w,c] = ((X[n,h,w,c] - μ[n,c]) / sqrt(σ²[n,c] + eps)) * γ[c] + β[c]
//
// Layouts & tipos:
//   X,Y : float32 en NHWC (buffers lineales)
//   γ,β : float32 [C] (opcionales; si null → γ=1, β=0)
//   eps : float
//
// Pipeline:
//   Pass 1 (reduce): acumula μ y σ² por (n,c) sobre H*W
//   Pass 2 (apply) : normaliza y aplica affine (γ,β)
//   Compilación on-the-fly, pipelines cacheados por dispositivo.
//
// Notas:
//   – 100% GPU, sin texturas; strideC = C, perN = H*W*C.
//   – Maneja cualquier N,H,W,C; numéricamente estable con eps.
//   – Validado contra referencia CPU.

extern "C"


int mt_concat_forward(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, MT_Tensor **out, int axis)
{
    if (!A || !B || !out)
        return 0;

    // 1) sólo soportamos NHWC (4D)
    if (A->ndims != 4 || B->ndims != 4) {
        fprintf(stderr, "[mt_concat_forward] sólo rank-4 (NHWC) soportado: A.ndims=%d B.ndims=%d\n",
                A->ndims, B->ndims);
        return 0;
    }

    // 2) dims de A
    int64_t N  = A->dims[0];
    int64_t H  = A->dims[1];
    int64_t W  = A->dims[2];
    int64_t CA = A->dims[3];

    // 3) validar que B coincide en N,H,W
    if (B->dims[0] != N || B->dims[1] != H || B->dims[2] != W) {
        fprintf(stderr,
                "[mt_concat_forward] shape mismatch: A=[%lld,%lld,%lld,%lld] B=[%lld,%lld,%lld,%lld]\n",
                (long long)A->dims[0], (long long)A->dims[1],
                (long long)A->dims[2], (long long)A->dims[3],
                (long long)B->dims[0], (long long)B->dims[1],
                (long long)B->dims[2], (long long)B->dims[3]);
        return 0;
    }

    // 4) por ahora sólo concatenamos en canal
    if (!(axis == 3 || axis == -1)) {
        fprintf(stderr, "[mt_concat_forward] sólo axis=3 (o -1) soportado, recibido axis=%d\n", axis);
        return 0;
    }

    int64_t CB   = B->dims[3];
    int64_t Cout = CA + CB;

    // 5) crear salida IGUAL a A pero con más canales
    MT_Tensor *T = mt_tensor_create_like(ctx_ptr, A);   // ⬅️ firma correcta: (ctx_ptr, A)
    if (!T) {
        fprintf(stderr, "[mt_concat_forward] mt_tensor_create_like() falló\n");
        return 0;
    }

    T->dims[3] = Cout;
    size_t total_elems = (size_t)N * (size_t)H * (size_t)W * (size_t)Cout;
    size_t total_bytes = total_elems * sizeof(float);

    float *buf = (float*)malloc(total_bytes);
    if (!buf) {
        mt_tensor_free(ctx_ptr, T);
        fprintf(stderr, "[mt_concat_forward] OOM al reservar %zu bytes\n", total_bytes);
        return 0;
    }

    const float *a = A->data;
    const float *b = B->data;
    size_t idx_out = 0;

    // 6) concat CPU puro: para cada (n,h,w) copia canales de A y luego los de B
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                size_t offA = (((size_t)n * (size_t)H + (size_t)h) * (size_t)W + (size_t)w) * (size_t)CA;
                size_t offB = (((size_t)n * (size_t)H + (size_t)h) * (size_t)W + (size_t)w) * (size_t)CB;

                memcpy(&buf[idx_out], &a[offA], (size_t)CA * sizeof(float));
                idx_out += (size_t)CA;

                memcpy(&buf[idx_out], &b[offB], (size_t)CB * sizeof(float));
                idx_out += (size_t)CB;
            }
        }
    }

    // 7) rellenar tensor salida
    T->data      = buf;
    T->owns_data = 1;          // lo liberamos nosotros
    T->dev_buf = NULL;       // aún no hay buffer GPU
    T->nbytes    = total_bytes;

    *out = T;
    return 1;
}


// ---------------------------------------------------------------------------
// Declaradas en metal_impl.h y usadas por mt_concat_forward / tensor_copy_bytes (XS),
// pero nunca definidas: en Apple Silicon el bundle cargaba igual (enlace perezoso);
// en macOS 12 Intel el dlopen fallaba. (2026-11-21)
// ---------------------------------------------------------------------------

/* tensor con la misma forma que src, sin buffer (data = dev_buf = NULL, nbytes = 0) */
extern "C" MT_Tensor *mt_tensor_create_like(void *ctx_ptr, const MT_Tensor *src)
{
    if (!src) return NULL;
    MT_Tensor *t = (MT_Tensor *)calloc(1, sizeof(MT_Tensor));
    if (!t) return NULL;
    t->ctx     = ctx_ptr ? ctx_ptr : src->ctx;
    t->ndims   = src->ndims;
    for (int i = 0; i < 8; ++i) t->dims[i] = src->dims[i];
    t->storage = MT_STORAGE_HOST;
    return t;
}


// --- siempre al final del *.mm --- 
// silenciar avisos deprecados de MPS sin tocar la lógica de tu código
#pragma clang diagnostic pop
// Contadores de diagnóstico de MTLBuffer de tensores (fase 1)
extern "C" { unsigned long g_mf_buf_promote = 0, g_mf_buf_make = 0, g_mf_buf_release = 0; }

// Memoria asignada por Metal en el dispositivo del contexto (bytes). Diagnóstico de fugas.
extern "C" unsigned long long mf_device_allocated_bytes(void *ctx_ptr)
{
    if (!ctx_ptr) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    if (!dev) return 0;
    if ([dev respondsToSelector:@selector(currentAllocatedSize)]) return (unsigned long long)dev.currentAllocatedSize;
    return 0;
}

// Libera el MTLBuffer retenido del tensor (si tiene). Lo llama _destroy_tensor (DESTROY en Perl).
// Fase 0 (docs/DISENO-memoria-gpu.md): antes nunca se liberaba -> fuga de 1 buffer por forward.
extern "C" void mt_tensor_release_gpu(MT_Tensor *t)
{
    if (t && t->dev_buf) {
        @autoreleasepool {                     // proceso Perl: no hay pool de Cocoa que se vacíe solo
            CFRelease((CFTypeRef)t->dev_buf);
        }
        t->dev_buf = NULL;
        g_mf_buf_release++;
    }
}

// Libera un MT_Tensor según su propiedad (fase 1a). Única definición; la usa _destroy_tensor.
// Antes estaba declarada pero no definida (la ruta OOM de mt_concat_forward habría crasheado).
extern "C" void mt_tensor_free(void *ctx_ptr, MT_Tensor *t)
{
    (void)ctx_ptr;
    if (!t) return;
    if (t->pending) { @autoreleasepool { CFRelease((CFTypeRef)t->pending); } t->pending = NULL; }
    if (t->storage != MT_STORAGE_VIEW) {
        mt_tensor_release_gpu(t);                                   // MTLBuffer (HOST con copia, o METAL)
        if (t->storage == MT_STORAGE_HOST && t->data) free(t->data); // METAL: data es alias, no se libera
    }
    t->data = NULL;
    free(t);
}

// Fase 1b: mueve el almacenamiento de un tensor HOST a un MTLBuffer Shared.
// data pasa a ser alias de [buf contents] (CPU y GPU ven la misma memoria en Apple Silicon).
// Devuelve 1 si promovió, 0 si no aplica (sin ctx, ya METAL/VIEW, o ya tiene dev_buf).
extern "C" int mt_tensor_promote_device(MT_Tensor *t)
{
  @autoreleasepool {
    if (!t || t->storage != MT_STORAGE_HOST || !t->ctx || t->dev_buf) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)t->ctx;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    if (!dev) return 0;
    size_t numel = 1;
    for (int i = 0; i < t->ndims; ++i) numel *= (size_t)(t->dims[i] > 0 ? t->dims[i] : 1);
    const size_t bytes = numel * sizeof(float);
    id<MTLBuffer> buf = [dev newBufferWithLength:(bytes ? bytes : 4) options:mf_res_opt(dev)];
    if (!buf) return 0;
    float *dst = (float*)[buf contents];
    if (t->data) { memcpy(dst, t->data, bytes); free(t->data); }
    else         { memset(dst, 0, bytes); }
    mf_managed_cpu_wrote(buf, 0, bytes);
    g_mf_buf_promote++;
    t->dev_buf = (__bridge_retained void*)buf;
    t->data      = dst;
    t->storage   = MT_STORAGE_DEVICE;
    t->owns_data = 0;
    t->nbytes    = bytes;
  }
    return 1;
}

// ============================================================================
// Fase 1c: sincronización perezosa (docs/DISENO-memoria-gpu.md §3.2)
// ============================================================================

// Espera a que termine el command buffer que escribe t (si lo hay). Idempotente.
extern "C" void mt_tensor_sync_host(MT_Tensor *t)
{
    if (!t || !t->pending) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)t->pending;
        t->pending = NULL;
        if (cb.status == MTLCommandBufferStatusNotEnqueued) MF_COMMIT(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            const CFAbsoluteTime w0 = CFAbsoluteTimeGetCurrent();
            [cb waitUntilCompleted];
            g_mf_n_wait++; g_mf_wait_ms += (CFAbsoluteTimeGetCurrent() - w0) * 1000.0;
        }
        if (t->dev_buf) mf_managed_to_cpu((__bridge id<MTLBuffer>)t->dev_buf);   // GPU discreta: VRAM -> CPU
    }
}

// Punto de entrada de toda op que LEE un tensor desde CPU: sincroniza y devuelve el puntero.
extern "C" MT_Tensor *mt_tensor_in(MT_Tensor *t)
{
    mt_tensor_sync_host(t);
    return t;
}

// Vista con otra forma (mismo número de elementos): comparte data y MTLBuffer, sin copiar ni sincronizar.
// No libera nada del dueño (storage VIEW); retiene el pending para que leer la vista desde CPU espere
// al mismo command buffer. El llamador (Perl) mantiene vivo al dueño mientras exista la vista.
extern "C" MT_Tensor *mt_tensor_view_shape(MT_Tensor *A, int nd, const int64_t *dims)
{
    if (!A || nd < 1 || nd > 8) return NULL;
    size_t na = 1, nb = 1;
    for (int i = 0; i < A->ndims; ++i) na *= (size_t)A->dims[i];
    for (int i = 0; i < nd; ++i)      nb *= (size_t)dims[i];
    if (na != nb) return NULL;
    MT_Tensor *V = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!V) return NULL;
    V->ctx       = A->ctx;
    V->ndims     = nd;
    for (int i = 0; i < nd; ++i) V->dims[i] = dims[i];
    V->nbytes    = A->nbytes;
    V->data      = A->data;
    V->dev_buf = A->dev_buf;                 // prestado: mt_tensor_free no lo libera en una VIEW
    V->owns_data = 0;
    V->owner     = A;
    V->storage   = MT_STORAGE_VIEW;
    if (A->pending) V->pending = (void*)CFRetain((CFTypeRef)A->pending);
    return V;
}


// ============================================================================
// MPSGraph para conv2d (forward, dX, dW) sobre los mismos MTLBuffer (NHWC, pesos HWIO = [KH,KW,Ci,Co]).
// Se encola en la MISMA cola que el resto de las ops (orden garantizado, sin esperas).
// Si no aplica (macOS < 12, sin el framework, activación no soportada, padding inconsistente, excepción),
// devuelve NULL y el llamador sigue con los kernels propios (camino de las máquinas Intel/legacy).
// conv_backend(0) fuerza los kernels propios (comparación en tests).
// ============================================================================
#if __has_include(<MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>)
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#define MF_HAS_MPSG 1
#else
#define MF_HAS_MPSG 0
#endif

static int           g_mf_conv_backend = 1;     // 1: MPSGraph si está disponible; 0: kernels propios
static unsigned long g_mf_mpsg_hits    = 0;     // convs resueltas por MPSGraph
extern "C" int           mf_conv_backend(int v) { if (v >= 0) g_mf_conv_backend = v ? 1 : 0; return g_mf_conv_backend; }
static int           g_mf_deconv_backend = 1;     // 1: deconv con MPSGraph (requiere conv_backend 1); 0: kernels propios
extern "C" int           mf_deconv_backend(int v) { if (v >= 0) g_mf_deconv_backend = v ? 1 : 0; return g_mf_deconv_backend; }
static int           g_mf_in_backend = 0;         // 1: backward de InstanceNorm con MPSGraph (requiere conv_backend 1); 0: kernel propio.
                                                  // Por defecto 0: medido N=32 (2026-11-20) mismo tiempo que el propio (399 vs 399 ms/paso) y +690 MB de caché.
// Modo del dW de conv en MPSGraph: 0 = convolution2DWeightsGradient NHWC/HWIO (por defecto);
// 1 = lo mismo en NCHW/OIHW; 2 = dW como forward conv (x como [Ci,H,W,N], dY como pesos).
// Medido 2026-11-20, AE N=32 128x128, dW 3x3 total: modo 0 = 154 ms, 1 = 443 ms, 2 = 350 ms (+860 MB). Se queda el 0.
static int           g_mf_dw_nchw = 0;
extern "C" int           mf_dw_nchw(int v) { if (v >= 0 && v <= 2) g_mf_dw_nchw = v; return g_mf_dw_nchw; }

extern "C" int           mf_in_backend(int v) { if (v >= 0) g_mf_in_backend = v ? 1 : 0; return g_mf_in_backend; }
extern "C" unsigned long mf_mpsg_conv_hits(void) { return g_mf_mpsg_hits; }
extern "C" int           mf_mpsg_available(void)
{
#if MF_HAS_MPSG
  if (@available(macOS 12.0, *)) return 1;
#endif
  return 0;
}

#if MF_HAS_MPSG
API_AVAILABLE(macos(12.0))
@interface MFConvGraphEntry : NSObject
@property (strong) MPSGraph       *graph;
@property (strong) MPSGraphTensor *a;
@property (strong) MPSGraphTensor *b;
@property (strong) MPSGraphTensor *bias;
@property (strong) MPSGraphTensor *out;
@end
@implementation MFConvGraphEntry
@end
#endif

// mode 0: forward  A = X [N,H,W,Ci], B = W [KH,KW,Ci,Co], Bias [Co] opcional, act 0 none | 1 relu | 3 sigmoid | 4 tanh
// mode 1: dX       A = dY [N,OH,OW,Co], B = W;  H, W = alto/ancho de X
// mode 2: dW       A = X, B = dY;               KH, KW = tamaño del kernel
// pads -1 (todos) => SAME regla TF (pT = floor(total/2), el resto abajo/derecha), igual que los kernels propios.
static MT_Tensor *mf_mpsg_conv(int mode, void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, MT_Tensor *Bias,
                               int Hx, int Wx, int KHa, int KWa,
                               int sH, int sW, int pT, int pL, int pB, int pR, int act, int dH, int dW)
{
#if MF_HAS_MPSG
  if (!g_mf_conv_backend || !ctx_ptr || !A || !B || A->ndims != 4 || B->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
  if (dH < 1) dH = 1; if (dW < 1) dW = 1;   // dilatación (1 = conv normal)
  if (@available(macOS 12.0, *)) {
    @autoreleasepool {
      @try {
        SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
        id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
        id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
        if (!dev || !q) return NULL;

        int N, H, W, Ci, Co, KH, KW, OH, OW;
        if (mode == 0) {
          N = (int)A->dims[0]; H = (int)A->dims[1]; W = (int)A->dims[2]; Ci = (int)A->dims[3];
          KH = (int)B->dims[0]; KW = (int)B->dims[1]; if ((int)B->dims[2] != Ci) return NULL; Co = (int)B->dims[3];
          if (pT == -1 && pL == -1 && pB == -1 && pR == -1) { OH = (H + sH - 1)/sH; OW = (W + sW - 1)/sW; }
          else { if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
                 OH = (H + pT + pB - ((KH-1)*dH+1))/sH + 1; OW = (W + pL + pR - ((KW-1)*dW+1))/sW + 1; }
        } else if (mode == 1) {
          N = (int)A->dims[0]; OH = (int)A->dims[1]; OW = (int)A->dims[2]; Co = (int)A->dims[3];
          KH = (int)B->dims[0]; KW = (int)B->dims[1]; Ci = (int)B->dims[2]; if ((int)B->dims[3] != Co) return NULL;
          H = Hx; W = Wx;
        } else if (mode == 2) {
          N = (int)A->dims[0]; H = (int)A->dims[1]; W = (int)A->dims[2]; Ci = (int)A->dims[3];
          if ((int)B->dims[0] != N) return NULL;
          OH = (int)B->dims[1]; OW = (int)B->dims[2]; Co = (int)B->dims[3];
          KH = KHa; KW = KWa;
        } else return NULL;
        if (N <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || KH <= 0 || KW <= 0 || OH <= 0 || OW <= 0) return NULL;
        const int KHe = (KH - 1)*dH + 1, KWe = (KW - 1)*dW + 1;   // tamaño efectivo con dilatación

        // padding explícito coherente con OH/OW (SAME: total repartido como TF)
        if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
          int th = (OH - 1)*sH + KHe - H; if (th < 0) th = 0;
          int tw = (OW - 1)*sW + KWe - W; if (tw < 0) tw = 0;
          pT = th/2; pB = th - pT; pL = tw/2; pR = tw - pL;
        } else {
          if (pT < 0 || pL < 0) return NULL;
          if (mode != 0) {          // los kernels propios ignoran pB/pR en dX/dW: se deducen de OH/OW
            pB = (OH - 1)*sH + KHe - H - pT; if (pB < 0) pB = 0;
            pR = (OW - 1)*sW + KWe - W - pL; if (pR < 0) pR = 0;
          }
        }
        if ((H + pT + pB - KHe)/sH + 1 != OH || (W + pL + pR - KWe)/sW + 1 != OW) return NULL;
        if (mode == 0 && !(act == 0 || act == 1 || act == 3 || act == 4)) return NULL;
        const int has_bias = (mode == 0 && Bias) ? 1 : 0;
        if (has_bias) { size_t nb = 1; for (int k = 0; k < Bias->ndims; ++k) nb *= (size_t)Bias->dims[k]; if (nb != (size_t)Co) return NULL; }

        NSArray<NSNumber*> *shX = @[@(N), @(H),  @(W),  @(Ci)];
        NSArray<NSNumber*> *shY = @[@(N), @(OH), @(OW), @(Co)];
        NSArray<NSNumber*> *shK = @[@(KH), @(KW), @(Ci), @(Co)];
        NSArray<NSNumber*> *shA = (mode == 1) ? shY : shX;
        NSArray<NSNumber*> *shB = (mode == 2) ? shY : shK;
        NSArray<NSNumber*> *shO = (mode == 0) ? shY : (mode == 1) ? shX : shK;

        static NSMutableDictionary<NSString*, MFConvGraphEntry*> *cache = nil;
        if (!cache) cache = [NSMutableDictionary new];
        const int nchw = (mode == 2 && dH == 1 && dW == 1) ? g_mf_dw_nchw : 0;   // 0, 1 o 2 (ver g_mf_dw_nchw)
        NSString *key = [NSString stringWithFormat:@"%d|%d,%d,%d,%d|%d,%d,%d|%d,%d|%d,%d,%d,%d|%d,%d|%d,%d|%d|%d,%d",
                         mode, N, H, W, Ci, KH, KW, Co, sH, sW, pT, pL, pB, pR, has_bias, act, OH, OW, nchw, dH, dW];
        key = [NSString stringWithFormat:@"%p|%@", (__bridge void *)dev, key];   // grafo por GPU
        MFConvGraphEntry *e = cache[key];
        if (!e) {
          MPSGraphConvolution2DOpDescriptor *d =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:sW strideInY:sH
                                                       dilationRateInX:dW dilationRateInY:dH groups:1
                                                           paddingLeft:pL paddingRight:pR paddingTop:pT paddingBottom:pB
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
          if (!d) return NULL;
          e = [MFConvGraphEntry new];
          e.graph = [MPSGraph new];
          e.a = [e.graph placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:nil];
          e.b = [e.graph placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:nil];
          MPSGraphTensor *o = nil;
          if (mode == 0) {
            o = [e.graph convolution2DWithSourceTensor:e.a weightsTensor:e.b descriptor:d name:nil];
            if (has_bias) {
              e.bias = [e.graph placeholderWithShape:@[@(Co)] dataType:MPSDataTypeFloat32 name:nil];
              o = [e.graph additionWithPrimaryTensor:o secondaryTensor:e.bias name:nil];
            }
            if      (act == 1) o = [e.graph reLUWithTensor:o name:nil];
            else if (act == 3) o = [e.graph sigmoidWithTensor:o name:nil];
            else if (act == 4) o = [e.graph tanhWithTensor:o name:nil];
          } else if (mode == 1) {
            o = [e.graph convolution2DDataGradientWithIncomingGradientTensor:e.a weightsTensor:e.b
                                                                  outputShape:shX forwardConvolutionDescriptor:d name:nil];
          } else if (nchw == 2) {
            // dW como forward conv: entrada x' = [Ci,H,W,N] (swap 0,3), pesos dY' = [OH,OW,N,Co] (swap 0,1; 1,2),
            // stride 1, dilatación s, mismos pads => [Ci,KH,KW,Co] -> (swap 0,1; 1,2) -> [KH,KW,Ci,Co]
            MPSGraph *gr = e.graph;
            MPSGraphTensor *xs = [gr transposeTensor:e.a dimension:0 withDimension:3 name:nil];
            MPSGraphTensor *ws = [gr transposeTensor:[gr transposeTensor:e.b dimension:0 withDimension:1 name:nil] dimension:1 withDimension:2 name:nil];
            MPSGraphConvolution2DOpDescriptor *d3 =
              [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
                                                         dilationRateInX:sW dilationRateInY:sH groups:1
                                                             paddingLeft:pL paddingRight:pR paddingTop:pT paddingBottom:pB
                                                            paddingStyle:MPSGraphPaddingStyleExplicit
                                                              dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                           weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
            MPSGraphTensor *r = [gr convolution2DWithSourceTensor:xs weightsTensor:ws descriptor:d3 name:nil];   // [Ci,KH,KW,Co]
            o = [gr transposeTensor:[gr transposeTensor:r dimension:0 withDimension:1 name:nil] dimension:1 withDimension:2 name:nil];
          } else if (!nchw) {
            o = [e.graph convolution2DWeightsGradientWithIncomingGradientTensor:e.b sourceTensor:e.a
                                                                     outputShape:shK forwardConvolutionDescriptor:d name:nil];
          } else {
            // NHWC -> NCHW: (1,3) da N,C,W,H; (2,3) da N,C,H,W
            MPSGraph *gr = e.graph;
            MPSGraphTensor *xa = [gr transposeTensor:[gr transposeTensor:e.a dimension:1 withDimension:3 name:nil] dimension:2 withDimension:3 name:nil];
            MPSGraphTensor *ga = [gr transposeTensor:[gr transposeTensor:e.b dimension:1 withDimension:3 name:nil] dimension:2 withDimension:3 name:nil];
            MPSGraphConvolution2DOpDescriptor *d2 =
              [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:sW strideInY:sH
                                                         dilationRateInX:1 dilationRateInY:1 groups:1
                                                             paddingLeft:pL paddingRight:pR paddingTop:pT paddingBottom:pB
                                                            paddingStyle:MPSGraphPaddingStyleExplicit
                                                              dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                           weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
            MPSGraphTensor *wo = [gr convolution2DWeightsGradientWithIncomingGradientTensor:ga sourceTensor:xa
                                                                                 outputShape:@[@(Co), @(Ci), @(KH), @(KW)]
                                                                forwardConvolutionDescriptor:d2 name:nil];
            // OIHW -> HWIO: (0,2) da H,I,O,W; (1,3) da H,W,O,I; (2,3) da H,W,I,O
            o = [gr transposeTensor:[gr transposeTensor:[gr transposeTensor:wo dimension:0 withDimension:2 name:nil]
                                               dimension:1 withDimension:3 name:nil] dimension:2 withDimension:3 name:nil];
          }

          if (!o) return NULL;
          e.out = o;
          cache[key] = e;
        }

        auto bufOf = [&](MT_Tensor *t) -> id<MTLBuffer> {
          size_t n = 1; for (int k = 0; k < t->ndims; ++k) n *= (size_t)t->dims[k];
          if (t->dev_buf) return (__bridge id<MTLBuffer>)t->dev_buf;
          return t->data ? [dev newBufferWithBytes:t->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil;
        };
        id<MTLBuffer> bA = bufOf(A), bB = bufOf(B), bBias = has_bias ? bufOf(Bias) : nil;
        if (!bA || !bB || (has_bias && !bBias)) return NULL;

        size_t nO = 1; for (NSNumber *v in shO) nO *= (size_t)v.longLongValue;
        id<MTLBuffer> bO = [dev newBufferWithLength:nO*sizeof(float) options:mf_res_opt(dev)];
        if (!bO) return NULL;

        NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*> *feeds = [NSMutableDictionary new];
        feeds[e.a] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bA shape:shA dataType:MPSDataTypeFloat32];
        feeds[e.b] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bB shape:shB dataType:MPSDataTypeFloat32];
        if (has_bias) feeds[e.bias] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bBias shape:@[@(Co)] dataType:MPSDataTypeFloat32];
        NSDictionary<MPSGraphTensor*, MPSGraphTensorData*> *results =
          @{ e.out : [[MPSGraphTensorData alloc] initWithMTLBuffer:bO shape:shO dataType:MPSDataTypeFloat32] };

        // Cada convolución usa su propio command buffer. Probado dentro del lote de operaciones: más lento
        // (CNN de MNIST: 10,75 contra 8,29 ms/paso, tools/bench_mnist_conv.pl), porque los envíos frecuentes
        // hacen que la GPU empiece mientras la CPU sigue encolando.
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [e.graph encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:nil];
        MF_COMMIT(mcb);
        id<MTLCommandBuffer> pend = mcb;

        MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        if (!Y) return NULL;
        Y->ndims = 4; for (int k = 0; k < 4; ++k) Y->dims[k] = (int64_t)shO[k].longLongValue;
        Y->ctx = ctx_ptr; Y->nbytes = nO*sizeof(float);
        Y->dev_buf = (__bridge_retained void*)bO; Y->data = (float*)[bO contents]; Y->storage = MT_STORAGE_DEVICE;
        Y->pending = (__bridge_retained void*)pend;
        g_mf_mpsg_hits++;
        return Y;
      } @catch (NSException *ex) {
        MLDBG("mpsg_conv mode=%d: excepción %s", mode, [[ex reason] UTF8String]);
        return NULL;
      }
    }
  }
#endif
  return NULL;
}


// ============================================================================
// MPSGraph para la transpuesta (deconv): forward, dX, dW. Pesos de usuario [KH,KW,in,out].
// La transpuesta es el gradiente-respecto-de-la-entrada de una conv directa con pesos
// Wᵀ = W con ejes 2↔3 ([KH,KW,out,in] = HWIO de esa conv), mismos pads y stride:
//   forward: y  = convolution2DDataGradient(x, Wᵀ)            (+ bias, act)
//   dX:      dx = convolution2D(dY, Wᵀ)
//   dW:      dW = transpose( convolution2DWeightsGradient(incoming = x, source = dY) )
// Padding: -1 => SAME de la transpuesta (OH = H*s, pT = floor(total/2)); explícito: OH = (H-1)s - pT - pB + K.
// NULL si no aplica (el llamador sigue con los kernels propios).
// mode 0: A = X [N,H,W,Ci], B = W, Bias opcional, act 0|1|3|4
// mode 1: A = dY [N,OH,OW,Co], B = W;   Hx, Wx = alto/ancho de X
// mode 2: A = X, B = dY;                KHa, KWa = tamaño del kernel
// ============================================================================
#if MF_HAS_MPSG
API_AVAILABLE(macos(12.0))
@interface MFDeconvGraphEntry : NSObject
@property (strong) MPSGraph       *graph;
@property (strong) MPSGraphTensor *a;
@property (strong) MPSGraphTensor *b;
@property (strong) MPSGraphTensor *bias;
@property (strong) MPSGraphTensor *out;
@end
@implementation MFDeconvGraphEntry
@end
#endif

static MT_Tensor *mf_mpsg_deconv(int mode, void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, MT_Tensor *Bias,
                                 int Hx, int Wx, int KHa, int KWa,
                                 int sH, int sW, int pT, int pL, int pB, int pR, int act)
{
#if MF_HAS_MPSG
  if (!g_mf_conv_backend || !g_mf_deconv_backend || !ctx_ptr || !A || !B || A->ndims != 4 || B->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
  if (@available(macOS 12.0, *)) {
    @autoreleasepool {
      @try {
        SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
        id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
        id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
        if (!dev || !q) return NULL;

        int N, H, W, Ci, Co, KH, KW, OH, OW;
        const int same = (pT == -1 && pL == -1 && pB == -1 && pR == -1);
        if (mode == 0) {
          N = (int)A->dims[0]; H = (int)A->dims[1]; W = (int)A->dims[2]; Ci = (int)A->dims[3];
          KH = (int)B->dims[0]; KW = (int)B->dims[1]; if ((int)B->dims[2] != Ci) return NULL; Co = (int)B->dims[3];
          if (same) { OH = H*sH; OW = W*sW; }
          else { if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
                 OH = (H - 1)*sH - pT - pB + KH; OW = (W - 1)*sW - pL - pR + KW; }
        } else if (mode == 1) {
          N = (int)A->dims[0]; OH = (int)A->dims[1]; OW = (int)A->dims[2]; Co = (int)A->dims[3];
          KH = (int)B->dims[0]; KW = (int)B->dims[1]; Ci = (int)B->dims[2]; if ((int)B->dims[3] != Co) return NULL;
          H = Hx; W = Wx;
        } else if (mode == 2) {
          N = (int)A->dims[0]; H = (int)A->dims[1]; W = (int)A->dims[2]; Ci = (int)A->dims[3];
          if ((int)B->dims[0] != N) return NULL;
          OH = (int)B->dims[1]; OW = (int)B->dims[2]; Co = (int)B->dims[3];
          KH = KHa; KW = KWa;
        } else return NULL;
        if (N <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || KH <= 0 || KW <= 0 || OH <= 0 || OW <= 0) return NULL;

        if (same) {
          int th = (H - 1)*sH + KH - OH; if (th < 0) th = 0;
          int tw = (W - 1)*sW + KW - OW; if (tw < 0) tw = 0;
          pT = th/2; pB = th - pT; pL = tw/2; pR = tw - pL;
        } else {
          if (pT < 0 || pL < 0) return NULL;
          if (mode != 0) {          // dX/dW propios ignoran pB/pR: se deducen de OH/OW
            pB = (H - 1)*sH + KH - OH - pT; if (pB < 0) pB = 0;
            pR = (W - 1)*sW + KW - OW - pL; if (pR < 0) pR = 0;
          }
        }
        // la conv directa equivalente debe llevar OH -> H con estos pads
        if ((OH + pT + pB - KH)/sH + 1 != H || (OW + pL + pR - KW)/sW + 1 != W) return NULL;
        if (mode == 0 && !(act == 0 || act == 1 || act == 3 || act == 4)) return NULL;
        const int has_bias = (mode == 0 && Bias) ? 1 : 0;
        if (has_bias) { size_t nb = 1; for (int k = 0; k < Bias->ndims; ++k) nb *= (size_t)Bias->dims[k]; if (nb != (size_t)Co) return NULL; }

        NSArray<NSNumber*> *shX  = @[@(N), @(H),  @(W),  @(Ci)];
        NSArray<NSNumber*> *shY  = @[@(N), @(OH), @(OW), @(Co)];
        NSArray<NSNumber*> *shK  = @[@(KH), @(KW), @(Ci), @(Co)];   // usuario
        NSArray<NSNumber*> *shKt = @[@(KH), @(KW), @(Co), @(Ci)];   // Wᵀ (HWIO de la conv directa)
        NSArray<NSNumber*> *shA = (mode == 1) ? shY : shX;
        NSArray<NSNumber*> *shB = (mode == 2) ? shY : shK;
        NSArray<NSNumber*> *shO = (mode == 0) ? shY : (mode == 1) ? shX : shK;

        static NSMutableDictionary<NSString*, MFDeconvGraphEntry*> *cache = nil;
        if (!cache) cache = [NSMutableDictionary new];
        NSString *key = [NSString stringWithFormat:@"%d|%d,%d,%d,%d|%d,%d,%d|%d,%d|%d,%d,%d,%d|%d,%d|%d,%d",
                         mode, N, H, W, Ci, KH, KW, Co, sH, sW, pT, pL, pB, pR, has_bias, act, OH, OW];
        key = [NSString stringWithFormat:@"%p|%@", (__bridge void *)dev, key];   // grafo por GPU
        MFDeconvGraphEntry *e = cache[key];
        if (!e) {
          MPSGraphConvolution2DOpDescriptor *d =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:sW strideInY:sH
                                                       dilationRateInX:1 dilationRateInY:1 groups:1
                                                           paddingLeft:pL paddingRight:pR paddingTop:pT paddingBottom:pB
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
          if (!d) return NULL;
          e = [MFDeconvGraphEntry new];
          e.graph = [MPSGraph new];
          e.a = [e.graph placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:nil];
          e.b = [e.graph placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:nil];
          MPSGraphTensor *o = nil;
          if (mode == 0) {
            MPSGraphTensor *wt = [e.graph transposeTensor:e.b dimension:2 withDimension:3 name:nil];
            o = [e.graph convolution2DDataGradientWithIncomingGradientTensor:e.a weightsTensor:wt
                                                                  outputShape:shY forwardConvolutionDescriptor:d name:nil];
            if (has_bias) {
              e.bias = [e.graph placeholderWithShape:@[@(Co)] dataType:MPSDataTypeFloat32 name:nil];
              o = [e.graph additionWithPrimaryTensor:o secondaryTensor:e.bias name:nil];
            }
            if      (act == 1) o = [e.graph reLUWithTensor:o name:nil];
            else if (act == 3) o = [e.graph sigmoidWithTensor:o name:nil];
            else if (act == 4) o = [e.graph tanhWithTensor:o name:nil];
          } else if (mode == 1) {
            MPSGraphTensor *wt = [e.graph transposeTensor:e.b dimension:2 withDimension:3 name:nil];
            o = [e.graph convolution2DWithSourceTensor:e.a weightsTensor:wt descriptor:d name:nil];
          } else {
            MPSGraphTensor *gt = [e.graph convolution2DWeightsGradientWithIncomingGradientTensor:e.a sourceTensor:e.b
                                                                                  outputShape:shKt forwardConvolutionDescriptor:d name:nil];
            o = [e.graph transposeTensor:gt dimension:2 withDimension:3 name:nil];
          }
          if (!o) return NULL;
          e.out = o;
          cache[key] = e;
        }

        auto bufOf = [&](MT_Tensor *t) -> id<MTLBuffer> {
          size_t n = 1; for (int k = 0; k < t->ndims; ++k) n *= (size_t)t->dims[k];
          if (t->dev_buf) return (__bridge id<MTLBuffer>)t->dev_buf;
          return t->data ? [dev newBufferWithBytes:t->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil;
        };
        id<MTLBuffer> bA = bufOf(A), bB = bufOf(B), bBias = has_bias ? bufOf(Bias) : nil;
        if (!bA || !bB || (has_bias && !bBias)) return NULL;
        size_t nO = 1; for (NSNumber *v in shO) nO *= (size_t)v.longLongValue;
        id<MTLBuffer> bO = [dev newBufferWithLength:nO*sizeof(float) options:mf_res_opt(dev)];
        if (!bO) return NULL;

        NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*> *feeds = [NSMutableDictionary new];
        feeds[e.a] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bA shape:shA dataType:MPSDataTypeFloat32];
        feeds[e.b] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bB shape:shB dataType:MPSDataTypeFloat32];
        if (has_bias) feeds[e.bias] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bBias shape:@[@(Co)] dataType:MPSDataTypeFloat32];
        NSDictionary<MPSGraphTensor*, MPSGraphTensorData*> *results =
          @{ e.out : [[MPSGraphTensorData alloc] initWithMTLBuffer:bO shape:shO dataType:MPSDataTypeFloat32] };

        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [e.graph encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:nil];
        MF_COMMIT(mcb);

        MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        if (!Y) return NULL;
        Y->ndims = 4; for (int k = 0; k < 4; ++k) Y->dims[k] = (int64_t)shO[k].longLongValue;
        Y->ctx = ctx_ptr; Y->nbytes = nO*sizeof(float);
        Y->dev_buf = (__bridge_retained void*)bO; Y->data = (float*)[bO contents]; Y->storage = MT_STORAGE_DEVICE;
        Y->pending = (__bridge_retained void*)mcb;
        g_mf_mpsg_hits++;
        return Y;
      } @catch (NSException *ex) {
        MLDBG("mpsg_deconv mode=%d: excepción %s", mode, [[ex reason] UTF8String]);
        return NULL;
      }
    }
  }
#endif
  return NULL;
}


// ============================================================================
// MPSGraph para el backward de InstanceNorm (varianza sesgada, igual que in_stats), con ReLU fusionada opcional:
//   g   = Ym ? dY·[Ym>0] : dY
//   μ, σ² = mean_{H,W} x, mean_{H,W} (x-μ)²;  inv = 1/sqrt(σ²+eps);  x̂ = (x-μ)·inv
//   dx  = γ·inv·(g - mean_{H,W} g - x̂·mean_{H,W}(g·x̂))
//   dγ  = Σ_{N,H,W} g·x̂;   dβ = Σ_{N,H,W} g
// Devuelve 1 y deja dX [N,H,W,C], dG [C], dB [C] (METAL, pendientes); 0 si no aplica (kernel propio).
// ============================================================================
#if MF_HAS_MPSG
API_AVAILABLE(macos(12.0))
@interface MFInBwdGraphEntry : NSObject
@property (strong) MPSGraph       *graph;
@property (strong) MPSGraphTensor *x;
@property (strong) MPSGraphTensor *dy;
@property (strong) MPSGraphTensor *g;
@property (strong) MPSGraphTensor *ym;
@property (strong) MPSGraphTensor *dx;
@property (strong) MPSGraphTensor *dg;
@property (strong) MPSGraphTensor *db;
@end
@implementation MFInBwdGraphEntry
@end
#endif

static int mf_mpsg_in_bwd(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *Ym, float eps,
                          MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out)
{
#if MF_HAS_MPSG
  if (!g_mf_conv_backend || !g_mf_in_backend || !ctx_ptr || !X || !dY || X->ndims != 4 || dY->ndims != 4) return 0;
  if (@available(macOS 12.0, *)) {
    @autoreleasepool {
      @try {
        SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
        id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
        id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
        if (!dev || !q) return 0;
        const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];
        if (N <= 0 || H <= 0 || W <= 0 || C <= 0) return 0;
        for (int k = 0; k < 4; ++k) if (dY->dims[k] != X->dims[k] || (Ym && Ym->dims[k] != X->dims[k])) return 0;
        if (Ym && Ym->ndims != 4) return 0;
        if (G) { size_t ng = 1; for (int k = 0; k < G->ndims; ++k) ng *= (size_t)G->dims[k]; if (ng != (size_t)C) return 0; }

        NSArray<NSNumber*> *shX = @[@(N), @(H), @(W), @(C)];
        NSArray<NSNumber*> *shC = @[@(C)];
        static NSMutableDictionary<NSString*, MFInBwdGraphEntry*> *cache = nil;
        if (!cache) cache = [NSMutableDictionary new];
        NSString *key = [NSString stringWithFormat:@"%d,%d,%d,%d|%d%d|%.9g", N, H, W, C, G ? 1 : 0, Ym ? 1 : 0, eps];
        key = [NSString stringWithFormat:@"%p|%@", (__bridge void *)dev, key];   // grafo por GPU
        MFInBwdGraphEntry *e = cache[key];
        if (!e) {
          e = [MFInBwdGraphEntry new];
          MPSGraph *gr = [MPSGraph new]; e.graph = gr;
          e.x  = [gr placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:nil];
          e.dy = [gr placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:nil];
          MPSGraphTensor *g = e.dy;
          if (Ym) {
            e.ym = [gr placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *zero = [gr constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *pos  = [gr greaterThanWithPrimaryTensor:e.ym secondaryTensor:zero name:nil];
            g = [gr selectWithPredicateTensor:pos truePredicateTensor:e.dy falsePredicateTensor:zero name:nil];
          }
          NSArray<NSNumber*> *hw = @[@1, @2];
          MPSGraphTensor *mu  = [gr meanOfTensor:e.x axes:hw name:nil];                                   // [N,1,1,C]
          MPSGraphTensor *xc  = [gr subtractionWithPrimaryTensor:e.x secondaryTensor:mu name:nil];
          MPSGraphTensor *var = [gr meanOfTensor:[gr multiplicationWithPrimaryTensor:xc secondaryTensor:xc name:nil] axes:hw name:nil];
          MPSGraphTensor *inv = [gr reciprocalWithTensor:[gr squareRootWithTensor:   // 1/sqrt (reverseSquareRoot: obsoleta en macOS 15)
                                   [gr additionWithPrimaryTensor:var
                                                 secondaryTensor:[gr constantWithScalar:eps dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
          MPSGraphTensor *xh  = [gr multiplicationWithPrimaryTensor:xc secondaryTensor:inv name:nil];
          MPSGraphTensor *gxh = [gr multiplicationWithPrimaryTensor:g secondaryTensor:xh name:nil];
          MPSGraphTensor *m1  = [gr meanOfTensor:g   axes:hw name:nil];
          MPSGraphTensor *m2  = [gr meanOfTensor:gxh axes:hw name:nil];
          MPSGraphTensor *t   = [gr subtractionWithPrimaryTensor:
                                   [gr subtractionWithPrimaryTensor:g secondaryTensor:m1 name:nil]
                                                 secondaryTensor:[gr multiplicationWithPrimaryTensor:xh secondaryTensor:m2 name:nil] name:nil];
          MPSGraphTensor *dx  = [gr multiplicationWithPrimaryTensor:t secondaryTensor:inv name:nil];
          if (G) {
            e.g = [gr placeholderWithShape:shC dataType:MPSDataTypeFloat32 name:nil];
            dx  = [gr multiplicationWithPrimaryTensor:dx secondaryTensor:e.g name:nil];               // broadcast [C]
          }
          NSArray<NSNumber*> *nhw = @[@0, @1, @2];
          e.dx = dx;
          e.dg = [gr reshapeTensor:[gr reductionSumWithTensor:gxh axes:nhw name:nil] withShape:shC name:nil];
          e.db = [gr reshapeTensor:[gr reductionSumWithTensor:g   axes:nhw name:nil] withShape:shC name:nil];
          cache[key] = e;
        }

        const size_t n = (size_t)N*H*W*C;
        auto bufOf = [&](MT_Tensor *t, size_t cnt) -> id<MTLBuffer> {
          if (t->dev_buf) return (__bridge id<MTLBuffer>)t->dev_buf;
          return t->data ? [dev newBufferWithBytes:t->data length:cnt*sizeof(float) options:mf_res_opt(dev)] : nil;
        };
        id<MTLBuffer> bX = bufOf(X, n), bD = bufOf(dY, n);
        id<MTLBuffer> bG = G ? bufOf(G, C) : nil, bM = Ym ? bufOf(Ym, n) : nil;
        if (!bX || !bD || (G && !bG) || (Ym && !bM)) return 0;
        id<MTLBuffer> oX = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
        id<MTLBuffer> oG = [dev newBufferWithLength:C*sizeof(float) options:mf_res_opt(dev)];
        id<MTLBuffer> oB = [dev newBufferWithLength:C*sizeof(float) options:mf_res_opt(dev)];
        if (!oX || !oG || !oB) return 0;

        NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*> *feeds = [NSMutableDictionary new];
        feeds[e.x]  = [[MPSGraphTensorData alloc] initWithMTLBuffer:bX shape:shX dataType:MPSDataTypeFloat32];
        feeds[e.dy] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bD shape:shX dataType:MPSDataTypeFloat32];
        if (G)  feeds[e.g]  = [[MPSGraphTensorData alloc] initWithMTLBuffer:bG shape:shC dataType:MPSDataTypeFloat32];
        if (Ym) feeds[e.ym] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bM shape:shX dataType:MPSDataTypeFloat32];
        NSDictionary<MPSGraphTensor*, MPSGraphTensorData*> *results = @{
          e.dx : [[MPSGraphTensorData alloc] initWithMTLBuffer:oX shape:shX dataType:MPSDataTypeFloat32],
          e.dg : [[MPSGraphTensorData alloc] initWithMTLBuffer:oG shape:shC dataType:MPSDataTypeFloat32],
          e.db : [[MPSGraphTensorData alloc] initWithMTLBuffer:oB shape:shC dataType:MPSDataTypeFloat32] };

        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [e.graph encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:nil];
        MF_COMMIT(mcb);

        MT_Tensor *tX = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        MT_Tensor *tG = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        MT_Tensor *tB = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        if (!tX || !tG || !tB) { free(tX); free(tG); free(tB); return 0; }
        tX->ndims = 4; for (int k = 0; k < 4; ++k) tX->dims[k] = X->dims[k];
        tX->ctx = ctx_ptr; tX->nbytes = n*sizeof(float);
        tX->dev_buf = (__bridge_retained void*)oX; tX->data = (float*)[oX contents]; tX->storage = MT_STORAGE_DEVICE;
        tG->ndims = 1; tG->dims[0] = C; tG->ctx = ctx_ptr; tG->nbytes = C*sizeof(float);
        tG->dev_buf = (__bridge_retained void*)oG; tG->data = (float*)[oG contents]; tG->storage = MT_STORAGE_DEVICE;
        tB->ndims = 1; tB->dims[0] = C; tB->ctx = ctx_ptr; tB->nbytes = C*sizeof(float);
        tB->dev_buf = (__bridge_retained void*)oB; tB->data = (float*)[oB contents]; tB->storage = MT_STORAGE_DEVICE;
        tX->pending = (__bridge_retained void*)mcb;
        tG->pending = (__bridge_retained void*)mcb;
        tB->pending = (__bridge_retained void*)mcb;
        *dX_out = tX; *dG_out = tG; *dB_out = tB;
        g_mf_mpsg_hits++;
        return 1;
      } @catch (NSException *ex) {
        MLDBG("mpsg_in_bwd: excepción %s", [[ex reason] UTF8String]);
        return 0;
      }
    }
  }
#endif
  return 0;
}

// ============================================================================
// Fase 2 (primera op): elementwise binario sobre buffers, sin readback.
//   op: 0 add, 1 sub, 2 mul, 3 div, 4 sqrt, 5 +bias[C], 6 relu, 7 relu_bwd. Salida DEVICE con pending (no espera).
//   Entradas METAL se usan directo (misma cola => orden garantizado aunque estén pendientes);
//   entradas HOST se copian a un buffer temporal (retenido por el command buffer).
// ============================================================================
extern "C" MT_Tensor *mt_eltwise_binary_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int op)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || !B || op < 0 || op > 7) return NULL;   // 4 sqrt, 6 relu (solo A); 5 A+bias[C]; 7 relu_bwd (A=x, B=dy)
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    size_t nA = 1, nB = 1;
    for (int i = 0; i < A->ndims; ++i) nA *= (size_t)A->dims[i];
    for (int i = 0; i < B->ndims; ++i) nB *= (size_t)B->dims[i];
    // op 5: B es un vector [C] con C = última dim de A (broadcast por canal)
    const uint32_t cdim = (op == 5) ? (uint32_t)A->dims[A->ndims - 1] : 0;
    if (op == 5) { if (cdim == 0 || nB != cdim || nA % cdim) return NULL; }
    else if (nA != nB) return NULL;
    if (nA == 0 || nA > 0xFFFFFFFFu) return NULL;
    const size_t bytes  = nA * sizeof(float);
    const size_t bytesB = nB * sizeof(float);

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void ew_binary(device const float* a [[buffer(0)]],
                              device const float* b [[buffer(1)]],
                              device float*       y [[buffer(2)]],
                              constant uint&      n [[buffer(3)]],
                              constant int&      op [[buffer(4)]],
                              constant uint&     c  [[buffer(5)]],
                              uint i [[thread_position_in_grid]])
        {
          if (i >= n) return;
          float x = a[i], z = (op == 5) ? b[i % c] : b[i];
          y[i] = (op == 0) ? x + z : (op == 1) ? x - z : (op == 2) ? x * z :
                 (op == 3) ? x / z : (op == 4) ? sqrt(max(x, 0.0f))   // 4: sqrt, igual que la CPU
                                          : (op == 5) ? x + z                  // 5: + bias por canal
                 : (op == 6) ? max(x, 0.0f)           // 6: relu
                 : (x > 0.0f ? z : 0.0f);            // 7: relu backward (dy si x>0)
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"ew_binary"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("ew_binary: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }
    // Variante float4: la misma cuenta, 4 elementos por hilo (lecturas y escrituras vectoriales). Es una operación
    // limitada por memoria y con un float por hilo no llenaba el ancho de banda: relu backward [128,1,400,32]
    // tardaba ~0,48 ms contra ~0,17 ms en PyTorch (examples/genomica/06_ops_gpu_telar.pl). Mismo resultado bit a bit.
    static id<MTLComputePipelineState> ps4 = nil;
    if (ps4 && ps4.device != dev) ps4 = nil;
    if (!ps4) {
      static const char *src4 = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void ew_binary4(device const float4* a [[buffer(0)]],
                               device const float4* b [[buffer(1)]],
                               device float4*       y [[buffer(2)]],
                               constant uint&      n4 [[buffer(3)]],
                               constant int&       op [[buffer(4)]],
                               constant uint&      c4 [[buffer(5)]],
                               uint i [[thread_position_in_grid]])
        {
          if (i >= n4) return;
          float4 x = a[i], z = (op == 5) ? b[i % c4] : b[i];
          float4 r;
          if      (op == 0) r = x + z;
          else if (op == 1) r = x - z;
          else if (op == 2) r = x * z;
          else if (op == 3) r = x / z;
          else if (op == 4) r = sqrt(max(x, 0.0f));
          else if (op == 5) r = x + z;
          else if (op == 6) r = max(x, 0.0f);
          else              r = select(float4(0.0f), z, x > 0.0f);   // 7: relu backward
          y[i] = r;
        }
      )MSL";
      NSError *err4 = nil;
      id<MTLLibrary> lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:src4] options:nil error:&err4];
      id<MTLFunction> fn4 = lib4 ? [lib4 newFunctionWithName:@"ew_binary4"] : nil;
      ps4 = fn4 ? [dev newComputePipelineStateWithFunction:fn4 error:&err4] : nil;
      if (!ps4) MLDBG("ew_binary4: pipeline err %s (se usa la versión escalar)", err4 ? [[err4 localizedDescription] UTF8String] : "?");
    }
    const bool vec4 = ps4 && (nA % 4 == 0) && (op != 5 || cdim % 4 == 0);

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : [dev newBufferWithBytes:A->data length:bytes options:mf_res_opt(dev)];
    id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                    : [dev newBufferWithBytes:B->data length:bytesB options:mf_res_opt(dev)];
    id<MTLBuffer> bY = mf_out_buf(dev, bytes);
    if (!bA || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = A->ndims;
    for (int i = 0; i < 8; ++i) Y->dims[i] = A->dims[i];
    Y->ctx       = ctx_ptr;
    Y->nbytes    = bytes;
    Y->dev_buf = (__bridge_retained void*)bY;
    Y->data      = (float*)[bY contents];
    Y->storage   = MT_STORAGE_DEVICE;

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:(vec4 ? ps4 : ps)];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bY offset:0 atIndex:2];
    uint32_t n32 = (uint32_t)(vec4 ? nA / 4 : nA); int32_t op32 = op;
    [enc setBytes:&n32  length:sizeof(n32)  atIndex:3];
    [enc setBytes:&op32 length:sizeof(op32) atIndex:4];
    uint32_t c32 = cdim ? (vec4 ? cdim / 4 : cdim) : 1;
    [enc setBytes:&c32  length:sizeof(c32)  atIndex:5];
    const NSUInteger tg = MIN((NSUInteger)256, (vec4 ? ps4 : ps).maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);                                       // no espera: la lectura en CPU sincroniza
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Primitivas generales (paso 1a, 2026-11-22): binario elemento a elemento con broadcast
// tipo NumPy (alineado a la derecha), rango ≤ 8, sobre buffers y sin readback.
//   op: 0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 maximum, 6 minimum, 7 gt, 8 lt, 9 eq (1.0/0.0)
//   Devuelve NULL si las formas no son compatibles o no hay GPU (el llamador decide).
// ============================================================================
extern "C" MT_Tensor *mt_ew_bcast_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int op)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || !B || op < 0 || op > 9) return NULL;
    if (A->ndims < 1 || B->ndims < 1 || A->ndims > 8 || B->ndims > 8) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    struct EWP { uint32_t nd, n, op, pad; uint32_t od[8], sa[8], sb[8]; uint32_t ka, pa, kb, pb; } P;
    memset(&P, 0, sizeof(P));
    const int nd = A->ndims > B->ndims ? A->ndims : B->ndims;
    int64_t od[8];
    size_t nA = 1, nB = 1, nY = 1;
    for (int i = 0; i < A->ndims; ++i) nA *= (size_t)A->dims[i];
    for (int i = 0; i < B->ndims; ++i) nB *= (size_t)B->dims[i];
    // forma de salida y strides (0 en ejes con broadcast)
    size_t stA = 1, stB = 1;
    for (int k = nd - 1; k >= 0; --k) {
      const int ia = k - (nd - A->ndims), ib = k - (nd - B->ndims);
      const int64_t da = ia >= 0 ? A->dims[ia] : 1, db = ib >= 0 ? B->dims[ib] : 1;
      if (da != db && da != 1 && db != 1) return NULL;
      od[k] = da > db ? da : db;
      P.sa[k] = (da == 1) ? 0 : (uint32_t)stA;
      P.sb[k] = (db == 1) ? 0 : (uint32_t)stB;
      stA *= (size_t)da; stB *= (size_t)db;
      P.od[k] = (uint32_t)od[k];
      nY *= (size_t)od[k];
    }
    if (nY == 0 || nY > 0xFFFFFFFFu) return NULL;
    P.nd = (uint32_t)nd; P.n = (uint32_t)nY; P.op = (uint32_t)op;
    // atajos de índice (2026-11-24): el caso general calcula el índice de cada entrada con división y resto por eje,
    // lento en la GPU (7-9 us por op de 256 KB contra 1,9 us de una suma directa, tools/prof_autograd.pl por_op).
    // Por entrada: 0 general, 1 igual a la salida (i), 2 escalar (0), 3 se repite hacia adelante (i % p), es decir
    // ejes iniciales en 1 y el resto igual a la salida; 4 se repite hacia atrás (i / p): ejes finales en 1.
    {
      const MT_Tensor *X[2] = { A, B }; uint32_t kind[2] = {0, 0}, par[2] = {1, 1};
      for (int w = 0; w < 2; ++w) {
        int64_t xd[8]; const int off = nd - X[w]->ndims;
        for (int k = 0; k < nd; ++k) xd[k] = k < off ? 1 : X[w]->dims[k - off];
        int k0 = 0; while (k0 < nd && xd[k0] == 1) ++k0;                   // ejes iniciales en 1
        int k1 = nd; while (k1 > 0 && xd[k1 - 1] == 1) --k1;               // ejes finales en 1 (desde k1)
        bool tail_full = true, head_full = true;
        for (int k = k0; k < nd; ++k) if (xd[k] != od[k]) tail_full = false;
        for (int k = 0; k < k1; ++k) if (xd[k] != od[k]) head_full = false;
        size_t nx = 1; for (int k = 0; k < nd; ++k) nx *= (size_t)xd[k];
        if (nx == nY && tail_full)  { kind[w] = 1; }
        else if (nx == 1)           { kind[w] = 2; }
        else if (tail_full)         { kind[w] = 3; par[w] = (uint32_t)nx; }
        else if (head_full)         { size_t d = 1; for (int k = k1; k < nd; ++k) d *= (size_t)od[k]; kind[w] = 4; par[w] = (uint32_t)d; }
      }
      P.ka = kind[0]; P.pa = par[0]; P.kb = kind[1]; P.pb = par[1];
      if (!g_mf_fast) P.ka = P.kb = 0;
    }

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct EWP { uint nd, n, op, pad; uint od[8], sa[8], sb[8]; uint ka, pa, kb, pb; };
        kernel void ew_bcast(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float*       y [[buffer(2)]],
                             constant EWP&       p [[buffer(3)]],
                             uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          uint ia = 0, ib = 0;
          if (p.ka == 0 || p.kb == 0) {                        // general: índice por eje
            uint r = i;
            for (int k = int(p.nd) - 1; k >= 0; --k) {
              uint c = r % p.od[k]; r /= p.od[k];
              ia += c * p.sa[k]; ib += c * p.sb[k];
            }
          }
          if (p.ka != 0) ia = p.ka == 1 ? i : p.ka == 2 ? 0u : p.ka == 3 ? i % p.pa : i / p.pa;
          if (p.kb != 0) ib = p.kb == 1 ? i : p.kb == 2 ? 0u : p.kb == 3 ? i % p.pb : i / p.pb;
          float x = a[ia], z = b[ib], v;
          switch (p.op) {
            case 0: v = x + z; break;
            case 1: v = x - z; break;
            case 2: v = x * z; break;
            case 3: v = x / z; break;
            case 4: v = pow(x, z); break;
            case 5: v = max(x, z); break;
            case 6: v = min(x, z); break;
            case 7: v = x >  z ? 1.0f : 0.0f; break;
            case 8: v = x <  z ? 1.0f : 0.0f; break;
            default: v = x == z ? 1.0f : 0.0f; break;
          }
          y[i] = v;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"ew_bcast"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("ew_bcast: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : (A->data ? [dev newBufferWithBytes:A->data length:nA*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                    : (B->data ? [dev newBufferWithBytes:B->data length:nB*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = mf_out_buf(dev, nY*sizeof(float));
    if (!bA || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = nd;
    for (int k = 0; k < nd; ++k) Y->dims[k] = od[k];
    Y->ctx       = ctx_ptr;
    Y->nbytes    = nY * sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY;
    Y->data      = (float*)[bY contents];
    Y->storage   = MT_STORAGE_DEVICE;

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    if (g_mf_gpu_prof == 2) {   // perfil por op: detalle de la llamada
      static const char *opn[] = { "add", "sub", "mul", "div", "pow", "max", "min", "gt", "lt", "eq" };
      g_mf_prof_label = [NSString stringWithFormat:@"ew_bcast %s y=%zu a=%zu b=%zu", opn[op], nY, nA, nB];
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:&P length:sizeof(P) atIndex:3];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nY, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Primitivas generales (paso 1b, 2026-11-22): unario elemento a elemento, cualquier forma,
// sobre buffers y sin readback.
//   op: 0 exp, 1 log (x>=1e-9), 2 neg, 3 abs, 4 sigmoid, 5 tanh, 6 relu, 7 sqrt (x>=0), 8 rsqrt,
//       9 square, 10 sign, 11 leaky_relu(alpha), 12 gelu (aprox. tanh), 13 reciprocal
// ============================================================================
extern "C" MT_Tensor *mt_ew_unary_buf(void *ctx_ptr, MT_Tensor *A, int op, float alpha)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || op < 0 || op > 14) return NULL;
    if (A->ndims < 1 || A->ndims > 8) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    size_t n = 1;
    for (int i = 0; i < A->ndims; ++i) n *= (size_t)A->dims[i];
    if (n == 0 || n > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct EUP { uint n, op; float alpha, pad; };
        kernel void ew_unary(device const float* a [[buffer(0)]],
                             device float*       y [[buffer(1)]],
                             constant EUP&       p [[buffer(2)]],
                             uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          float x = a[i], v;
          switch (p.op) {
            case 0:  v = precise::exp(x); break;
            case 1:  v = precise::log(max(x, 1e-9f)); break;
            case 2:  v = -x; break;
            case 3:  v = fabs(x); break;
            case 4:  v = 1.0f / (1.0f + precise::exp(-x)); break;
            case 5:  v = precise::tanh(clamp(x, -20.0f, 20.0f)); break;
            case 6:  v = max(x, 0.0f); break;
            case 7:  v = precise::sqrt(max(x, 0.0f)); break;
            case 8:  v = precise::rsqrt(x); break;
            case 9:  v = x * x; break;
            case 10: v = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); break;
            case 11: v = x > 0.0f ? x : p.alpha * x; break;
            case 12: { float u = 0.7978845608f * (x + 0.044715f * x * x * x);
                       v = 0.5f * x * (1.0f + precise::tanh(clamp(u, -20.0f, 20.0f))); } break;
            case 14: { float t = 1.0f / (1.0f + 0.3275911f * fabs(x));            // erf: Abramowitz-Stegun 7.1.26
                       float e = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                                          - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);   // |error| < 1.5e-7
                       v = x < 0.0f ? -e : e; } break;
            case 15: v = precise::sin(x); break;
            case 16: v = precise::cos(x); break;
            default: v = 1.0f / x; break;
          }
          y[i] = v;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"ew_unary"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("ew_unary: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : (A->data ? [dev newBufferWithBytes:A->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = mf_out_buf(dev, n*sizeof(float));
    if (!bA || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = A->ndims;
    for (int k = 0; k < A->ndims; ++k) Y->dims[k] = A->dims[k];
    Y->ctx       = ctx_ptr;
    Y->nbytes    = n * sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY;
    Y->data      = (float*)[bY contents];
    Y->storage   = MT_STORAGE_DEVICE;

    struct EUP { uint32_t n, op; float alpha, pad; } P = { (uint32_t)n, (uint32_t)op, alpha, 0.0f };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&P length:sizeof(P) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Primitivas generales (paso 1c, 2026-11-22): reducción sobre un conjunto de ejes, rango ≤ 8.
//   op: 0 sum, 1 mean, 2 max, 3 min.  axes_mask: bit k => se reduce el eje k.
//   keepdims=1 deja los ejes reducidos con tamaño 1; keepdims=0 los quita (si no queda ninguno: [1]).
//   Un threadgroup por elemento de salida; sus hilos recorren los elementos reducidos y combinan en
//   memoria del threadgroup. Sobre buffers, sin readback.
// ============================================================================
extern "C" MT_Tensor *mt_reduce_buf(void *ctx_ptr, MT_Tensor *A, unsigned axes_mask, int op, int keepdims)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || op < 0 || op > 3) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8 || (axes_mask >> nd) || !axes_mask) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    struct RP { uint32_t nk, nr, nout, nred, op, pad0, pad1, pad2; uint32_t kd[8], ks[8], rd[8], rs[8]; } P;
    memset(&P, 0, sizeof(P));
    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (n == 0 || n > 0xFFFFFFFFu) return NULL;
    size_t nout = 1, nred = 1;
    for (int k = 0; k < nd; ++k) {
      if (axes_mask & (1u << k)) { P.rd[P.nr] = (uint32_t)A->dims[k]; P.rs[P.nr++] = (uint32_t)st[k]; nred *= (size_t)A->dims[k]; }
      else                       { P.kd[P.nk] = (uint32_t)A->dims[k]; P.ks[P.nk++] = (uint32_t)st[k]; nout *= (size_t)A->dims[k]; }
    }
    P.nout = (uint32_t)nout; P.nred = (uint32_t)nred; P.op = (uint32_t)op;

    static id<MTLComputePipelineState> ps = nil, ps_small = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct RP { uint nk, nr, nout, nred, op, pad0, pad1, pad2; uint kd[8], ks[8], rd[8], rs[8]; };
        kernel void reduce_axes(device const float* a [[buffer(0)]],
                                device float*       y [[buffer(1)]],
                                constant RP&        p [[buffer(2)]],
                                uint o   [[threadgroup_position_in_grid]],
                                uint t   [[thread_index_in_threadgroup]],
                                uint tgn [[threads_per_threadgroup]])
        {
          threadgroup float sh[256];
          if (o >= p.nout) return;
          uint base = 0, r = o;
          for (int k = int(p.nk) - 1; k >= 0; --k) { uint c = r % p.kd[k]; r /= p.kd[k]; base += c * p.ks[k]; }
          const bool mx = p.op == 2, mn = p.op == 3;
          float acc = mx ? -INFINITY : (mn ? INFINITY : 0.0f);
          for (uint j = t; j < p.nred; j += tgn) {
            uint off = base, s = j;
            for (int k = int(p.nr) - 1; k >= 0; --k) { uint c = s % p.rd[k]; s /= p.rd[k]; off += c * p.rs[k]; }
            float v = a[off];
            acc = mx ? max(acc, v) : (mn ? min(acc, v) : acc + v);
          }
          sh[t] = acc;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint w = tgn / 2; w > 0; w >>= 1) {
            if (t < w) { float u = sh[t + w]; sh[t] = mx ? max(sh[t], u) : (mn ? min(sh[t], u) : sh[t] + u); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (t == 0) y[o] = (p.op == 1) ? sh[0] / float(p.nred) : sh[0];
        }
        // pocos elementos por salida (nred <= 64, p. ej. la suma por fila de un softmax): un hilo por salida, sin
        // threadgroup ni barreras (antes: 8192 grupos de 32 hilos para reducir 32 números, 56 us)
        kernel void reduce_axes_small(device const float* a [[buffer(0)]],
                                      device float*       y [[buffer(1)]],
                                      constant RP&        p [[buffer(2)]],
                                      uint o [[thread_position_in_grid]])
        {
          if (o >= p.nout) return;
          uint base = 0, r = o;
          for (int k = int(p.nk) - 1; k >= 0; --k) { uint c = r % p.kd[k]; r /= p.kd[k]; base += c * p.ks[k]; }
          const bool mx = p.op == 2, mn = p.op == 3;
          float acc = mx ? -INFINITY : (mn ? INFINITY : 0.0f);
          if (p.nr == 1) {                                     // un eje reducido: paso constante
            const uint st = p.rs[0];
            for (uint j = 0; j < p.nred; ++j) { float v = a[base + j * st]; acc = mx ? max(acc, v) : (mn ? min(acc, v) : acc + v); }
          } else {
            for (uint j = 0; j < p.nred; ++j) {
              uint off = base, s = j;
              for (int k = int(p.nr) - 1; k >= 0; --k) { uint c = s % p.rd[k]; s /= p.rd[k]; off += c * p.rs[k]; }
              float v = a[off];
              acc = mx ? max(acc, v) : (mn ? min(acc, v) : acc + v);
            }
          }
          y[o] = (p.op == 1) ? acc / float(p.nred) : acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"reduce_axes"] : nil;
      id<MTLFunction> fs = lib ? [lib newFunctionWithName:@"reduce_axes_small"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      ps_small = fs ? [dev newComputePipelineStateWithFunction:fs error:&err] : nil;
      if (!ps || !ps_small) { ps = nil; MLDBG("reduce_axes: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : (A->data ? [dev newBufferWithBytes:A->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = mf_out_buf(dev, nout*sizeof(float));
    if (!bA || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    int ond = 0;
    for (int k = 0; k < nd; ++k) {
      if (!(axes_mask & (1u << k))) Y->dims[ond++] = A->dims[k];
      else if (keepdims)            Y->dims[ond++] = 1;
    }
    if (ond == 0) Y->dims[ond++] = 1;
    Y->ndims     = ond;
    Y->ctx       = ctx_ptr;
    Y->nbytes    = nout * sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY;
    Y->data      = (float*)[bY contents];
    Y->storage   = MT_STORAGE_DEVICE;

    // hilos por threadgroup: potencia de 2 en [32, 256], según cuántos elementos se reducen
    NSUInteger tg = 32;
    while (tg < 256 && tg < nred) tg <<= 1;
    tg = MIN(tg, ps.maxTotalThreadsPerThreadgroup);
    { NSUInteger p2 = 1; while ((p2 << 1) <= tg) p2 <<= 1; tg = p2; }   // la reducción en árbol pide potencia de 2

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    if (g_mf_gpu_prof == 2)     // perfil por op: detalle de la llamada
      g_mf_prof_label = [NSString stringWithFormat:@"reduce op=%u salidas=%zu reduce=%zu", (unsigned)P.op, (size_t)nout, (size_t)nred];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const bool small = g_mf_fast && nred <= 64;
    [enc setComputePipelineState:(small ? ps_small : ps)];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&P length:sizeof(P) atIndex:2];
    if (small) [enc dispatchThreads:MTLSizeMake(nout, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, ps_small.maxTotalThreadsPerThreadgroup), 1, 1)];
    else       [enc dispatchThreadgroups:MTLSizeMake(nout, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// matmul por lotes con kernel propio (2026-11-22): bloques de 16x16 en memoria del threadgroup.
// En la FirePro D300 (Mac Pro 2013) MPSMatrixMultiplication cuesta ~1,2 ms por llamada con matrices chicas
// en lote (50x el M5; 95% del paso del transformer); este kernel cuesta como las demás ops.
//   g_mf_mm_impl: 0 auto, 1 MPS, 2 kernel. auto: kernel en GPU sin memoria unificada; en Apple Silicon, kernel si el
//   trabajo total (lote·M·N·K) es <= 2^22 y la dimensión interior K <= 1024, y MPS si no (tools/sweep_bmm.pl y
//   tools/sweep_bmm_shapes.pl en un M5: el kernel gana con trabajos chicos por la preparación de ~0,04 ms que MPS
//   paga en cada llamada; desde 1,7e7, o con K largo como en los gradientes de pesos (K = lote·T), gana MPS).
//   B sin lote (rango 2) se comparte entre todos los lotes de A (stride 0), con o sin transpuestas.
// ============================================================================
static int g_mf_mm_impl = 0;
extern "C" int mf_matmul_impl(int v) { if (v >= 0 && v <= 2) g_mf_mm_impl = v; return g_mf_mm_impl; }
static int g_mf_splitk = 1;   // split-K para matmul 2D con K largo (mf_bmm_splitk); 0 para comparar
extern "C" int mf_matmul_splitk(int v) { if (v >= 0) g_mf_splitk = v ? 1 : 0; return g_mf_splitk; }

static const double MF_MM_KERNEL_MAX_WORK = 4194304.0;   // 2^22 = lote·M·N·K
static bool mf_mm_use_kernel(id<MTLDevice> dev, double work, int64_t K)
{
  if (g_mf_mm_impl == 1) return false;
  if (g_mf_mm_impl == 2) return true;
  if (@available(macOS 10.15, *)) { if (!dev.hasUnifiedMemory) return true; }
  else return true;
  return work <= MF_MM_KERNEL_MAX_WORK && K <= 1024;         // Apple Silicon: kernel para trabajos chicos
}

static id<MTLComputePipelineState> mf_bmm_ps(id<MTLDevice> dev)
{
  static id<MTLComputePipelineState> ps = nil;
  if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
  if (!ps) {
    static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      struct MMP { uint M, N, K, ac, bc, ta, tb, sA, sB, sY; };
      kernel void bmm_tiled(device const float* A [[buffer(0)]],
                            device const float* B [[buffer(1)]],
                            device float*       Y [[buffer(2)]],
                            constant MMP&       p [[buffer(3)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint3 lt [[thread_position_in_threadgroup]])   // misma dimensión que tg (Metal lo exige)
      {
        threadgroup float As[16][17], Bs[16][17];        // +1: sin conflictos de banco
        const uint row = tg.y * 16 + lt.y, col = tg.x * 16 + lt.x;
        device const float* a = A + tg.z * p.sA;
        device const float* b = B + tg.z * p.sB;
        float acc = 0.0f;
        for (uint t = 0; t < p.K; t += 16) {
          uint ka = t + lt.x, kb = t + lt.y;
          As[lt.y][lt.x] = (row < p.M && ka < p.K) ? (p.ta ? a[ka * p.ac + row] : a[row * p.ac + ka]) : 0.0f;
          Bs[lt.y][lt.x] = (col < p.N && kb < p.K) ? (p.tb ? b[col * p.bc + kb] : b[kb * p.bc + col]) : 0.0f;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint k = 0; k < 16; ++k) acc += As[lt.y][k] * Bs[k][lt.x];
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row < p.M && col < p.N) Y[tg.z * p.sY + row * p.N + col] = acc;
      }
    )MSL";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"bmm_tiled"] : nil;
    ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!ps) { MLDBG("bmm_tiled: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return nil; }
    if (ps.maxTotalThreadsPerThreadgroup < 256) { ps = nil; return nil; }
  }
  return ps;
}

static MT_Tensor *mf_bmm_kernel(void *ctx_ptr, id<MTLDevice> dev, id<MTLCommandQueue> q, MT_Tensor *A, MT_Tensor *B,
                                int ta, int tb, int64_t M, int64_t N, int64_t K, int64_t batch, int bshared)
{
  id<MTLComputePipelineState> ps = mf_bmm_ps(dev);
  if (!ps) return NULL;
  const int na = A->ndims, nb = B->ndims;
  const int64_t ar = A->dims[na-2], ac = A->dims[na-1], br = B->dims[nb-2], bc = B->dims[nb-1];
  const size_t nA = (size_t)batch * ar * ac, nB = (size_t)(bshared ? 1 : batch) * br * bc, nY = (size_t)batch * M * N;
  if (nY > 0xFFFFFFFFu || nA > 0xFFFFFFFFu || nB > 0xFFFFFFFFu || batch > 65535) return NULL;
  id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                  : (A->data ? [dev newBufferWithBytes:A->data length:nA*sizeof(float) options:mf_res_opt(dev)] : nil);
  id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                  : (B->data ? [dev newBufferWithBytes:B->data length:nB*sizeof(float) options:mf_res_opt(dev)] : nil);
  id<MTLBuffer> bY = mf_out_buf(dev, nY*sizeof(float));
  if (!bA || !bB || !bY) return NULL;

  // B compartida y A sin transponer: el lote de A es una sola matriz [lote·M, K] (como la ruta MPS). Con lote 64 de
  // 32x32 y W compartida, 64 grupos de 2x2 bloques ocupaban mal la GPU (tools/sweep_bmm_shapes.pl).
  const int64_t Mk = (bshared && !ta) ? M * batch : M, Bk = (bshared && !ta) ? 1 : batch;
  struct { uint32_t M, N, K, ac, bc, ta, tb, sA, sB, sY; } P = {
    (uint32_t)Mk, (uint32_t)N, (uint32_t)K, (uint32_t)ac, (uint32_t)bc, (uint32_t)(ta ? 1 : 0), (uint32_t)(tb ? 1 : 0),
    (uint32_t)(ar * ac), (uint32_t)(bshared ? 0 : br * bc), (uint32_t)(M * N) };
  id<MTLCommandBuffer> cb = mf_op_cb(q);
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  [enc setBuffer:bA offset:0 atIndex:0];
  [enc setBuffer:bB offset:0 atIndex:1];
  [enc setBuffer:bY offset:0 atIndex:2];
  [enc setBytes:&P length:sizeof(P) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, (Mk + 15) / 16, Bk) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  [enc endEncoding];
  mf_op_done(cb);

  MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
  if (!Y) return NULL;
  Y->ndims = na;
  for (int i = 0; i < na - 2; ++i) Y->dims[i] = A->dims[i];
  Y->dims[na-2] = M; Y->dims[na-1] = N;
  Y->ctx = ctx_ptr; Y->nbytes = nY * sizeof(float);
  Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;
  Y->pending = (__bridge_retained void*)cb;
  return Y;
}

// ============================================================================
// matmul 2D con K largo y salida chica (2026-11-24): K partido en S trozos ("split-K"). Es el caso de los gradientes
// de pesos, dW = X^T dY con K = lote·T: con salida 32x32 el kernel de bloques tenía 4 threadgroups recorriendo K = 2048
// (53 us de GPU) y MPS pagaba ~31 us de CPU por llamada (tools/prof_op_cpu.pl). Aquí el kernel de bloques corre con
// el trozo de K como eje de lote (S·bloques threadgroups) y escribe S parciales [S, M, N]; un segundo kernel los suma
// en orden fijo (resultado determinista). Sirve cualquier ta/tb: el trozo z empieza en z·Kc filas de A si ta (A es
// [K, M]) o z·Kc columnas si no (A es [M, K]; las filas siguen ac aparte); igual para B.
// ============================================================================
static MT_Tensor *mf_bmm_splitk(void *ctx_ptr, id<MTLDevice> dev, id<MTLCommandQueue> q, MT_Tensor *A, MT_Tensor *B,
                                int ta, int tb, int64_t M, int64_t N, int64_t K)
{
  if (A->ndims != 2 || B->ndims != 2) return NULL;
  const int64_t tiles = ((M + 15) / 16) * ((N + 15) / 16);
  int64_t S = (256 + tiles - 1) / tiles;                      // ~256 threadgroups en total
  if (S > K / 64) S = K / 64;                                 // trozos de al menos 64
  while (S > 1 && K % S) --S;                                 // trozos iguales
  if (S < 2) return NULL;
  const int64_t Kc = K / S;
  id<MTLComputePipelineState> ps = mf_bmm_ps(dev);
  static id<MTLComputePipelineState> psr = nil;
  if (psr && psr.device != dev) psr = nil;
  if (!psr) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void splitk_sum(device const float* P [[buffer(0)]], device float* Y [[buffer(1)]],"
        " constant uint2& ns [[buffer(2)]], uint i [[thread_position_in_grid]])"
        " { if (i >= ns.x) return; float s = 0.0f; for (uint z = 0; z < ns.y; ++z) s += P[z * ns.x + i]; Y[i] = s; }"
        options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"splitk_sum"] : nil;
    psr = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
  }
  if (!ps || !psr) return NULL;
  const int64_t ac = A->dims[1], bc = B->dims[1];
  const size_t nY = (size_t)M * N, nP = (size_t)S * nY;
  if (nP > 0xFFFFFFFFu || (size_t)A->dims[0] * ac > 0xFFFFFFFFu || (size_t)B->dims[0] * bc > 0xFFFFFFFFu) return NULL;
  id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                  : (A->data ? [dev newBufferWithBytes:A->data length:A->dims[0]*ac*sizeof(float) options:mf_res_opt(dev)] : nil);
  id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                  : (B->data ? [dev newBufferWithBytes:B->data length:B->dims[0]*bc*sizeof(float) options:mf_res_opt(dev)] : nil);
  id<MTLBuffer> bP = mf_out_buf(dev, nP * sizeof(float));     // cada trozo escribe toda su salida [M, N]
  id<MTLBuffer> bY = mf_out_buf(dev, nY * sizeof(float));
  if (!bA || !bB || !bP || !bY) return NULL;
  struct { uint32_t M, N, K, ac, bc, ta, tb, sA, sB, sY; } P = {
    (uint32_t)M, (uint32_t)N, (uint32_t)Kc, (uint32_t)ac, (uint32_t)bc, (uint32_t)(ta ? 1 : 0), (uint32_t)(tb ? 1 : 0),
    (uint32_t)(ta ? Kc * ac : Kc), (uint32_t)(tb ? Kc : Kc * bc), (uint32_t)nY };
  const uint32_t ns[2] = { (uint32_t)nY, (uint32_t)S };
  id<MTLCommandBuffer> cb = mf_op_cb(q);
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  [enc setBuffer:bA offset:0 atIndex:0];
  [enc setBuffer:bB offset:0 atIndex:1];
  [enc setBuffer:bP offset:0 atIndex:2];
  [enc setBytes:&P length:sizeof(P) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, (M + 15) / 16, S) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  [enc setComputePipelineState:psr];
  [enc setBuffer:bP offset:0 atIndex:0];
  [enc setBuffer:bY offset:0 atIndex:1];
  [enc setBytes:ns length:sizeof(ns) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(nY, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, psr.maxTotalThreadsPerThreadgroup), 1, 1)];
  [enc endEncoding];
  mf_op_done(cb);

  MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
  if (!Y) return NULL;
  Y->ndims = 2; Y->dims[0] = M; Y->dims[1] = N;
  Y->ctx = ctx_ptr; Y->nbytes = nY * sizeof(float);
  Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;
  Y->pending = (__bridge_retained void*)cb;
  return Y;
}

// ============================================================================
// Primitivas generales (paso 1d, 2026-11-22): matmul por lotes con MPS, sobre buffers.
//   A: [..., M, K] (o [..., K, M] con ta=1),  B: [..., K, N] (o [..., N, K] con tb=1)
//   Ejes de lote: iguales en A y B, o B sin lote (rango 2): entonces, si ta=0, A se trata como
//   una sola matriz [lote*M, K]. Salida [lote..., M, N]. NULL si no aplica.
// ============================================================================
extern "C" MT_Tensor *mt_bmm_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B, int ta, int tb)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || !B) return NULL;
    if (A->ndims < 2 || B->ndims < 2 || A->ndims > 8 || B->ndims > 8) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    const int na = A->ndims, nb = B->ndims;
    const int64_t ar = A->dims[na-2], ac = A->dims[na-1], br = B->dims[nb-2], bc = B->dims[nb-1];
    const int64_t M = ta ? ac : ar, K = ta ? ar : ac;
    const int64_t K2 = tb ? bc : br, N = tb ? br : bc;
    if (K != K2 || M <= 0 || N <= 0 || K <= 0) return NULL;

    int64_t batch = 1;
    for (int i = 0; i < na - 2; ++i) batch *= A->dims[i];
    int64_t bbatch = 1;
    for (int i = 0; i < nb - 2; ++i) bbatch *= B->dims[i];
    // 2D con K largo y salida chica (gradientes de pesos): split-K, salvo matmul_impl('mps')
    if (g_mf_mm_impl != 1 && g_mf_splitk && na == 2 && nb == 2 && K > 1024 && M * N <= 65536) {
      MT_Tensor *Ys = mf_bmm_splitk(ctx_ptr, dev, q, A, B, ta, tb, M, N, K);
      if (Ys) return Ys;
    }
    if (mf_mm_use_kernel(dev, (double)batch * M * N * K, K)) {   // kernel propio (GPU discreta, trabajo chico o forzado)
      int bshared = (nb == 2);
      if (!bshared) {
        if (na != nb) return NULL;
        for (int i = 0; i < na - 2; ++i) if (A->dims[i] != B->dims[i]) return NULL;
      }
      MT_Tensor *Yk = mf_bmm_kernel(ctx_ptr, dev, q, A, B, ta, tb, M, N, K, batch, bshared);
      if (Yk || g_mf_mm_impl == 2) return Yk;
    }
    int64_t rowsA = ar, nmat = batch;
    if (nb == 2 && na > 2) {
      if (ta) return NULL;                          // A con lote transpuesta contra B sin lote: no aplica
      rowsA = ar * batch; nmat = 1;                 // [lote*M, K] x [K, N]
    } else {
      if (na != nb) return NULL;
      for (int i = 0; i < na - 2; ++i) if (A->dims[i] != B->dims[i]) return NULL;
      if (bbatch != batch) return NULL;
    }
    const int64_t Mo = (nmat == 1 && na > 2) ? rowsA : M;   // filas de la matriz resultado en MPS
    if (batch * M * N > 0xFFFFFFFFLL) return NULL;

    const size_t nA = (size_t)batch * ar * ac, nB = (size_t)bbatch * br * bc, nY = (size_t)batch * M * N;
    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : (A->data ? [dev newBufferWithBytes:A->data length:nA*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                    : (B->data ? [dev newBufferWithBytes:B->data length:nB*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = [dev newBufferWithLength:nY*sizeof(float) options:mf_res_opt(dev)];
    if (!bA || !bB || !bY) return NULL;

    @try {
      const NSUInteger rbA = (NSUInteger)(ac * sizeof(float)), rbB = (NSUInteger)(bc * sizeof(float)), rbY = (NSUInteger)(N * sizeof(float));
      MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)(nmat == 1 ? rowsA : ar) columns:(NSUInteger)ac
                                   matrices:(NSUInteger)nmat rowBytes:rbA matrixBytes:(NSUInteger)((nmat == 1 ? rowsA : ar) * rbA) dataType:MPSDataTypeFloat32];
      MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)br columns:(NSUInteger)bc
                                   matrices:(NSUInteger)nmat rowBytes:rbB matrixBytes:(NSUInteger)(br * rbB) dataType:MPSDataTypeFloat32];
      MPSMatrixDescriptor *dY = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Mo columns:(NSUInteger)N
                                   matrices:(NSUInteger)nmat rowBytes:rbY matrixBytes:(NSUInteger)(Mo * rbY) dataType:MPSDataTypeFloat32];
      MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
      MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
      MPSMatrix *mY = [[MPSMatrix alloc] initWithBuffer:bY descriptor:dY];
      // Crear el kernel MPS cuesta ~50 us de CPU por llamada (tools/prof_bmm.pl): se reutiliza por GPU, transpuestas y
      // forma (el tamaño del lote se fija en cada llamada). Acotado: se vacía al pasar de 256 formas distintas.
      static NSMutableDictionary<NSString*, MPSMatrixMultiplication*> *mmCache = nil;
      if (!mmCache) mmCache = [NSMutableDictionary new];
      NSString *mmKey = [NSString stringWithFormat:@"%p|%d%d|%lld|%lld|%lld", (__bridge void *)dev, ta ? 1 : 0, tb ? 1 : 0,
                                                   (long long)Mo, (long long)N, (long long)K];
      MPSMatrixMultiplication *mm = mmCache[mmKey];
      if (!mm) {
        if (mmCache.count >= 256) [mmCache removeAllObjects];
        mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
            transposeLeft:(ta ? YES : NO) transposeRight:(tb ? YES : NO)
            resultRows:(NSUInteger)Mo resultColumns:(NSUInteger)N interiorColumns:(NSUInteger)K alpha:1.0 beta:0.0];
        mmCache[mmKey] = mm;
      }
      mm.batchStart = 0;
      mm.batchSize  = (NSUInteger)nmat;

      id<MTLCommandBuffer> cb = mf_op_cb(q);
      [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mY];
      mf_op_done(cb);

      MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
      if (!Y) return NULL;
      Y->ndims = na;
      for (int i = 0; i < na - 2; ++i) Y->dims[i] = A->dims[i];
      Y->dims[na-2] = M; Y->dims[na-1] = N;
      Y->ctx       = ctx_ptr;
      Y->nbytes    = nY * sizeof(float);
      Y->dev_buf = (__bridge_retained void*)bY;
      Y->data      = (float*)[bY contents];
      Y->storage   = MT_STORAGE_DEVICE;
      Y->pending = (__bridge_retained void*)cb;
      return Y;
    } @catch (NSException *ex) {
      MLDBG("bmm: excepción %s", [[ex reason] UTF8String]);
      return NULL;
    }
  }
}

// ============================================================================
// Primitivas generales (paso 1d): permute de ejes, rango ≤ 8, sobre buffers.
//   Y.shape[k] = A.shape[perm[k]].
// ============================================================================
extern "C" MT_Tensor *mt_permute_buf(void *ctx_ptr, MT_Tensor *A, const int *perm)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || !perm) return NULL;
    const int nd = A->ndims;
    if (nd < 1 || nd > 8) return NULL;
    { int seen = 0; for (int k = 0; k < nd; ++k) { if (perm[k] < 0 || perm[k] >= nd || (seen & (1 << perm[k]))) return NULL; seen |= 1 << perm[k]; } }
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;

    size_t st[8], n = 1;
    for (int k = nd - 1; k >= 0; --k) { st[k] = n; n *= (size_t)A->dims[k]; }
    if (n == 0 || n > 0xFFFFFFFFu) return NULL;
    struct PP { uint32_t nd, n, pad0, pad1; uint32_t od[8], is[8]; } P;
    memset(&P, 0, sizeof(P));
    P.nd = (uint32_t)nd; P.n = (uint32_t)n;
    for (int k = 0; k < nd; ++k) { P.od[k] = (uint32_t)A->dims[perm[k]]; P.is[k] = (uint32_t)st[perm[k]]; }

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct PP { uint nd, n, pad0, pad1; uint od[8], is[8]; };
        kernel void permute_nd(device const float* a [[buffer(0)]],
                               device float*       y [[buffer(1)]],
                               constant PP&        p [[buffer(2)]],
                               uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          uint r = i, off = 0;
          for (int k = int(p.nd) - 1; k >= 0; --k) { uint c = r % p.od[k]; r /= p.od[k]; off += c * p.is[k]; }
          y[i] = a[off];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"permute_nd"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("permute_nd: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : (A->data ? [dev newBufferWithBytes:A->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = mf_out_buf(dev, n*sizeof(float));
    if (!bA || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = nd;
    for (int k = 0; k < nd; ++k) Y->dims[k] = A->dims[perm[k]];
    Y->ctx       = ctx_ptr;
    Y->nbytes    = n * sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY;
    Y->data      = (float*)[bY contents];
    Y->storage   = MT_STORAGE_DEVICE;

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&P length:sizeof(P) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Paso 3a (2026-11-22): embedding (gather de filas), su backward (suma por índice con CSR,
// determinista, sin atómicos) y LayerNorm sobre el último eje. Sobre buffers, sin readback.
// ============================================================================
static id<MTLComputePipelineState> mf_pipeline_3a(id<MTLDevice> dev, NSString *name)
{
  static NSMutableDictionary<NSString*, id<MTLComputePipelineState>> *cache = nil;
  static id<MTLLibrary> lib = nil;
  if (!cache) cache = [NSMutableDictionary new];
  if (lib && lib.device != dev) { lib = nil; [cache removeAllObjects]; }   // otra GPU: recompilar todo
  id<MTLComputePipelineState> ps = cache[name];
  if (ps) return ps;
  if (!lib) {
    static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      // y[n, d] = T[idx[n], d]
      kernel void gather_rows(device const float* T   [[buffer(0)]],
                              device const int*   idx [[buffer(1)]],
                              device float*       y   [[buffer(2)]],
                              constant uint2&     nd  [[buffer(3)]],      // (n, D)
                              uint i [[thread_position_in_grid]])
      {
        if (i >= nd.x * nd.y) return;
        uint n = i / nd.y, d = i % nd.y;
        y[i] = T[uint(idx[n]) * nd.y + d];
      }
      // dT[v, d] = sum_{n : idx[n] = v} g[n, d]   con CSR: pos[off[v] .. off[v+1]) = filas n de la fila v
      kernel void scatter_rows_csr(device const float* g   [[buffer(0)]],
                                   device const int*   off [[buffer(1)]],
                                   device const int*   pos [[buffer(2)]],
                                   device float*       dT  [[buffer(3)]],
                                   constant uint2&     vd  [[buffer(4)]],  // (V, D)
                                   uint i [[thread_position_in_grid]])
      {
        if (i >= vd.x * vd.y) return;
        uint v = i / vd.y, d = i % vd.y;
        float s = 0.0f;
        for (int k = off[v]; k < off[v + 1]; ++k) s += g[uint(pos[k]) * vd.y + d];
        dT[i] = s;
      }
      // LayerNorm por fila (último eje D): un threadgroup por fila. Guarda media y 1/std.
      struct LNP { uint rows, D; float eps; uint affine; };
      kernel void layernorm_fwd(device const float* x  [[buffer(0)]],
                                device const float* gm [[buffer(1)]],
                                device const float* bt [[buffer(2)]],
                                device float*       y  [[buffer(3)]],
                                device float*       mu [[buffer(4)]],
                                device float*       rs [[buffer(5)]],
                                constant LNP&       p  [[buffer(6)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint tn [[threads_per_threadgroup]])
      {
        threadgroup float sh[256];
        if (r >= p.rows) return;
        device const float* xr = x + r * p.D;
        float s = 0.0f;
        for (uint j = t; j < p.D; j += tn) s += xr[j];
        sh[t] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = tn / 2; w > 0; w >>= 1) { if (t < w) sh[t] += sh[t + w]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        const float m = sh[0] / float(p.D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q = 0.0f;
        for (uint j = t; j < p.D; j += tn) { float c = xr[j] - m; q += c * c; }
        sh[t] = q; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = tn / 2; w > 0; w >>= 1) { if (t < w) sh[t] += sh[t + w]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        const float ri = precise::rsqrt(sh[0] / float(p.D) + p.eps);
        for (uint j = t; j < p.D; j += tn) {
          float h = (xr[j] - m) * ri;
          y[r * p.D + j] = p.affine ? h * gm[j] + bt[j] : h;
        }
        if (t == 0) { mu[r] = m; rs[r] = ri; }
      }
      // dx = rstd · (ĝ - mean(ĝ) - x̂ · mean(ĝ·x̂)),  ĝ = g·gamma
      kernel void layernorm_bwd(device const float* x  [[buffer(0)]],
                                device const float* g  [[buffer(1)]],
                                device const float* gm [[buffer(2)]],
                                device const float* mu [[buffer(3)]],
                                device const float* rs [[buffer(4)]],
                                device float*       dx [[buffer(5)]],
                                constant LNP&       p  [[buffer(6)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint tn [[threads_per_threadgroup]])
      {
        threadgroup float s1[256], s2[256];
        if (r >= p.rows) return;
        const float m = mu[r], ri = rs[r];
        device const float* xr = x + r * p.D;
        device const float* gr = g + r * p.D;
        float a = 0.0f, b = 0.0f;
        for (uint j = t; j < p.D; j += tn) {
          float gh = p.affine ? gr[j] * gm[j] : gr[j];
          float h  = (xr[j] - m) * ri;
          a += gh; b += gh * h;
        }
        s1[t] = a; s2[t] = b; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = tn / 2; w > 0; w >>= 1) {
          if (t < w) { s1[t] += s1[t + w]; s2[t] += s2[t + w]; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float ma = s1[0] / float(p.D), mb = s2[0] / float(p.D);
        for (uint j = t; j < p.D; j += tn) {
          float gh = p.affine ? gr[j] * gm[j] : gr[j];
          float h  = (xr[j] - m) * ri;
          dx[r * p.D + j] = ri * (gh - ma - h * mb);
        }
      }
    )MSL";
    NSError *err = nil;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
    if (!lib) { MLDBG("3a: library err %s", err ? [[err localizedDescription] UTF8String] : "?"); return nil; }
  }
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
  if (ps) cache[name] = ps;
  return ps;
}

static id<MTLBuffer> mf3_buf_of(id<MTLDevice> dev, MT_Tensor *T, size_t n)
{
  if (T->dev_buf) return (__bridge id<MTLBuffer>)T->dev_buf;
  return T->data ? [dev newBufferWithBytes:T->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil;
}

static MT_Tensor *mf3_new_tensor(void *ctx_ptr, id<MTLBuffer> b, int nd, const int64_t *dims, size_t n)
{
  MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
  if (!Y) return NULL;
  Y->ndims = nd;
  for (int k = 0; k < nd; ++k) Y->dims[k] = dims[k];
  Y->ctx = ctx_ptr; Y->nbytes = n * sizeof(float);
  Y->dev_buf = (__bridge_retained void*)b; Y->data = (float*)[b contents]; Y->storage = MT_STORAGE_DEVICE;
  return Y;
}

// T [V, D], idx (int32, n): Y [n, D]. Los índices se validan en Perl.
extern "C" MT_Tensor *mt_gather_rows_buf(void *ctx_ptr, MT_Tensor *T, const int *idx, size_t n)
{
  @autoreleasepool {
    if (!ctx_ptr || !T || !idx || !n || T->ndims != 2) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const size_t V = (size_t)T->dims[0], D = (size_t)T->dims[1];
    if (n * D > 0xFFFFFFFFu) return NULL;
    id<MTLComputePipelineState> ps = mf_pipeline_3a(dev, @"gather_rows");
    id<MTLBuffer> bT = mf3_buf_of(dev, T, V * D);
    id<MTLBuffer> bI = [dev newBufferWithBytes:idx length:n*sizeof(int) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = mf_out_buf(dev, n*D*sizeof(float));
    if (!ps || !bT || !bI || !bY) return NULL;
    int64_t od[2] = { (int64_t)n, (int64_t)D };
    MT_Tensor *Y = mf3_new_tensor(ctx_ptr, bY, 2, od, n * D);
    if (!Y) return NULL;
    uint32_t nd2[2] = { (uint32_t)n, (uint32_t)D };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bT offset:0 atIndex:0]; [enc setBuffer:bI offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:nd2 length:sizeof(nd2) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup), 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// G [n, D], CSR (off [V+1], pos [n]) -> dT [V, D]
extern "C" MT_Tensor *mt_scatter_rows_buf(void *ctx_ptr, MT_Tensor *G, const int *off, const int *pos, size_t V)
{
  @autoreleasepool {
    if (!ctx_ptr || !G || !off || !pos || !V || G->ndims != 2) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const size_t n = (size_t)G->dims[0], D = (size_t)G->dims[1];
    if (V * D > 0xFFFFFFFFu || (size_t)off[V] != n) return NULL;
    id<MTLComputePipelineState> ps = mf_pipeline_3a(dev, @"scatter_rows_csr");
    id<MTLBuffer> bG = mf3_buf_of(dev, G, n * D);
    id<MTLBuffer> bO = [dev newBufferWithBytes:off length:(V + 1)*sizeof(int) options:mf_res_opt(dev)];
    id<MTLBuffer> bP = [dev newBufferWithBytes:pos length:(n ? n : 1)*sizeof(int) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = mf_out_buf(dev, V*D*sizeof(float));
    if (!ps || !bG || !bO || !bP || !bY) return NULL;
    int64_t od[2] = { (int64_t)V, (int64_t)D };
    MT_Tensor *Y = mf3_new_tensor(ctx_ptr, bY, 2, od, V * D);
    if (!Y) return NULL;
    uint32_t vd[2] = { (uint32_t)V, (uint32_t)D };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bG offset:0 atIndex:0]; [enc setBuffer:bO offset:0 atIndex:1]; [enc setBuffer:bP offset:0 atIndex:2];
    [enc setBuffer:bY offset:0 atIndex:3];
    [enc setBytes:vd length:sizeof(vd) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(V * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup), 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

static NSUInteger mf_tg_pow2(NSUInteger want, id<MTLComputePipelineState> ps)
{
  NSUInteger tg = 32;
  while (tg < 256 && tg < want) tg <<= 1;
  NSUInteger mx = ps.maxTotalThreadsPerThreadgroup;
  while (tg > mx) tg >>= 1;
  return tg;
}

// LayerNorm sobre el último eje. X [..., D]; G, B [D] u omitidos (NULL). Devuelve Y y deja media y 1/std [filas].
extern "C" int mt_layernorm_fwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B, float eps,
                                    MT_Tensor **Y_out, MT_Tensor **M_out, MT_Tensor **R_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1 || X->ndims > 8) return 0;
    if ((G && !B) || (!G && B)) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    const size_t D = (size_t)X->dims[X->ndims - 1];
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    if (!D || !n || n > 0xFFFFFFFFu) return 0;
    const size_t rows = n / D;
    if (G && (size_t)(G->ndims == 1 ? G->dims[0] : 0) != D) return 0;
    if (B && (size_t)(B->ndims == 1 ? B->dims[0] : 0) != D) return 0;
    id<MTLComputePipelineState> ps = mf_pipeline_3a(dev, @"layernorm_fwd");
    id<MTLBuffer> bX = mf3_buf_of(dev, X, n);
    id<MTLBuffer> bG = G ? mf3_buf_of(dev, G, D) : bX, bB = B ? mf3_buf_of(dev, B, D) : bX;
    id<MTLBuffer> bY = mf_out_buf(dev, n*sizeof(float));
    id<MTLBuffer> bM = mf_out_buf(dev, rows*sizeof(float));
    id<MTLBuffer> bR = mf_out_buf(dev, rows*sizeof(float));
    if (!ps || !bX || !bG || !bB || !bY || !bM || !bR) return 0;
    struct { uint32_t rows, D; float eps; uint32_t affine; } P = { (uint32_t)rows, (uint32_t)D, eps, G ? 1u : 0u };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bG offset:0 atIndex:1]; [enc setBuffer:bB offset:0 atIndex:2];
    [enc setBuffer:bY offset:0 atIndex:3]; [enc setBuffer:bM offset:0 atIndex:4]; [enc setBuffer:bR offset:0 atIndex:5];
    [enc setBytes:&P length:sizeof(P) atIndex:6];
    const NSUInteger tg = mf_tg_pow2(D, ps);
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    int64_t rd[1] = { (int64_t)rows };
    MT_Tensor *Y = mf3_new_tensor(ctx_ptr, bY, X->ndims, X->dims, n);
    MT_Tensor *M = mf3_new_tensor(ctx_ptr, bM, 1, rd, rows);
    MT_Tensor *R = mf3_new_tensor(ctx_ptr, bR, 1, rd, rows);
    if (!Y || !M || !R) { free(Y); free(M); free(R); return 0; }
    Y->pending = (__bridge_retained void*)cb;
    M->pending = (__bridge_retained void*)cb;
    R->pending = (__bridge_retained void*)cb;
    *Y_out = Y; *M_out = M; *R_out = R;
    return 1;
  }
}

// dX de LayerNorm. G (gamma) puede ser NULL.
extern "C" MT_Tensor *mt_layernorm_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *M, MT_Tensor *R)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !dY || !M || !R || X->ndims < 1 || X->ndims > 8) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const size_t D = (size_t)X->dims[X->ndims - 1];
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    size_t ng = 1; for (int k = 0; k < dY->ndims; ++k) ng *= (size_t)dY->dims[k];
    if (!D || n != ng || n > 0xFFFFFFFFu) return NULL;
    const size_t rows = n / D;
    id<MTLComputePipelineState> ps = mf_pipeline_3a(dev, @"layernorm_bwd");
    id<MTLBuffer> bX = mf3_buf_of(dev, X, n), bD = mf3_buf_of(dev, dY, n);
    id<MTLBuffer> bG = G ? mf3_buf_of(dev, G, D) : bX;
    id<MTLBuffer> bM = mf3_buf_of(dev, M, rows), bR = mf3_buf_of(dev, R, rows);
    id<MTLBuffer> bY = mf_out_buf(dev, n*sizeof(float));
    if (!ps || !bX || !bD || !bG || !bM || !bR || !bY) return NULL;
    struct { uint32_t rows, D; float eps; uint32_t affine; } P = { (uint32_t)rows, (uint32_t)D, 0.0f, G ? 1u : 0u };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bD offset:0 atIndex:1]; [enc setBuffer:bG offset:0 atIndex:2];
    [enc setBuffer:bM offset:0 atIndex:3]; [enc setBuffer:bR offset:0 atIndex:4]; [enc setBuffer:bY offset:0 atIndex:5];
    [enc setBytes:&P length:sizeof(P) atIndex:6];
    const NSUInteger tg = mf_tg_pow2(D, ps);
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    MT_Tensor *Y = mf3_new_tensor(ctx_ptr, bY, X->ndims, X->dims, n);
    if (!Y) return NULL;
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// LSTM / GRU fusionadas (2026-12-11): toda la recurrencia en un command encoder, un dispatch por paso en el
// forward y dos en el backward (los dispatches de un encoder serial se ejecutan en orden). Mismo contrato y mismo
// cache que cpu_impl.c: Hs [N,1,L,H]; Cache [N,1,L,(G+2)H] = compuertas | estado (c o hr_ĥ) | h_prev.
// ============================================================================
static id<MTLComputePipelineState> mf_pipeline_rnn(id<MTLDevice> dev, NSString *name)
{
  static NSMutableDictionary<NSString*, id<MTLComputePipelineState>> *cache = nil;
  static id<MTLLibrary> lib = nil;
  if (!cache) cache = [NSMutableDictionary new];
  if (lib && lib.device != dev) { lib = nil; [cache removeAllObjects]; }
  id<MTLComputePipelineState> ps = cache[name];
  if (ps) return ps;
  if (!lib) {
    static const char *src = R"MSL(
      #include <metal_stdlib>
      using namespace metal;
      struct RNNP { uint N, L, H, t, tp, cell, first, begin, seq; };
      inline float rsig(float v) { return 1.0f / (1.0f + precise::exp(-v)); }
      // un hilo por (n, j): las G preactivaciones del lado de h (h_prev·U, + b_h en GRU) y la celda
      kernel void rnn_fwd_step(device const float* Xp [[buffer(0)]], device const float* U  [[buffer(1)]],
                               device const float* Bh [[buffer(2)]], device float*       Hs [[buffer(3)]],
                               device float*       Ca [[buffer(4)]], constant RNNP&      p  [[buffer(5)]],
                               uint i [[thread_position_in_grid]])
      {
        if (i >= p.N * p.H) return;
        const uint H = p.H, n = i / H, j = i % H, G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        device const float* hp = Hs + (n * p.L + p.tp) * H;
        float z[4];
        for (uint g = 0; g < G; ++g) z[g] = p.cell == 1 ? Bh[g * H + j] : 0.0f;
        if (!p.first)
          for (uint k = 0; k < H; ++k) { const float hk = hp[k]; device const float* ur = U + k * GH + j;
                                         for (uint g = 0; g < G; ++g) z[g] += hk * ur[g * H]; }
        device const float* xt = Xp + (n * p.L + p.t) * GH;
        device float* ca = Ca + (n * p.L + p.t) * CW;
        const float hprev = p.first ? 0.0f : hp[j];
        ca[(G + 1) * H + j] = hprev;
        float hn;
        if (p.cell == 0) {
          const float ig = rsig(xt[j] + z[0]), f = rsig(xt[H + j] + z[1]),
                      g = precise::tanh(xt[2 * H + j] + z[2]), o = rsig(xt[3 * H + j] + z[3]);
          const float cp = p.first ? 0.0f : Ca[(n * p.L + p.tp) * CW + 4 * H + j];
          const float cn = f * cp + ig * g;
          ca[j] = ig; ca[H + j] = f; ca[2 * H + j] = g; ca[3 * H + j] = o; ca[4 * H + j] = cn;
          hn = o * precise::tanh(cn);
        } else {
          const float zg = rsig(xt[j] + z[0]), r = rsig(xt[H + j] + z[1]), hrh = z[2];
          const float hh = precise::tanh(xt[2 * H + j] + r * hrh);
          ca[j] = zg; ca[H + j] = r; ca[2 * H + j] = hh; ca[3 * H + j] = hrh;
          hn = hh + zg * (hprev - hh);
        }
        Hs[(n * p.L + p.t) * H + j] = hn;
      }
      // backward, paso t, hilo (n, j): dh = dh_next + dH_t; gradientes de las compuertas (dXp y dZh del paso)
      kernel void rnn_bwd_gates(device const float* dH  [[buffer(0)]], device const float* Ca [[buffer(1)]],
                                device float*       dX  [[buffer(2)]], device float*       dZ [[buffer(3)]],
                                device const float* dhn [[buffer(4)]], device float*       dcn [[buffer(5)]],
                                device float*       dhc [[buffer(6)]], constant RNNP&      p  [[buffer(7)]],
                                uint i [[thread_position_in_grid]])
      {
        if (i >= p.N * p.H) return;
        const uint H = p.H, n = i / H, j = i % H, G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        float dh = p.first ? 0.0f : dhn[i];
        if (p.seq) dh += dH[(n * p.L + p.t) * H + j];
        else if (p.first) dh += dH[n * H + j];
        dhc[i] = dh;
        device const float* ca = Ca + (n * p.L + p.t) * CW;
        device float* dx = dX + (n * p.L + p.t) * GH;
        device float* dz = dZ + (n * p.L + p.t) * GH;
        if (p.cell == 0) {
          const float ig = ca[j], f = ca[H + j], g = ca[2 * H + j], o = ca[3 * H + j], cn = ca[4 * H + j];
          const float cp = p.begin ? 0.0f : Ca[(n * p.L + p.tp) * CW + 4 * H + j];
          const float th = precise::tanh(cn);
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
      // backward, paso t, hilo (n, k): dh_prev = dZh_t·Uᵀ (+ dh·z en GRU)
      kernel void rnn_bwd_dh(device const float* dZ  [[buffer(0)]], device const float* U  [[buffer(1)]],
                             device const float* Ca  [[buffer(2)]], device const float* dhc [[buffer(3)]],
                             device float*       dhn [[buffer(4)]], constant RNNP&      p  [[buffer(5)]],
                             uint i [[thread_position_in_grid]])
      {
        if (i >= p.N * p.H) return;
        const uint H = p.H, n = i / H, k = i % H, G = p.cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
        device const float* dz = dZ + (n * p.L + p.t) * GH;
        device const float* ur = U + k * GH;
        float s = 0.0f;
        for (uint g = 0; g < GH; ++g) s += dz[g] * ur[g];
        if (p.cell == 1) s += dhc[i] * Ca[(n * p.L + p.t) * CW + k];
        dhn[i] = s;
      }
    )MSL";
    NSError *err = nil;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
    if (!lib) { MLDBG("rnn: library err %s", err ? [[err localizedDescription] UTF8String] : "?"); return nil; }
  }
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
  if (ps) cache[name] = ps;
  return ps;
}

static size_t mf_rnn_numel(const MT_Tensor *T) { size_t n = 1; for (int k = 0; k < T->ndims; ++k) n *= (size_t)T->dims[k]; return n; }
struct mf_rnn_p { uint32_t N, L, H, t, tp, cell, first, begin, seq; };

extern "C" int mt_rnn_seq_fwd_buf(void *ctx_ptr, MT_Tensor *Xp, MT_Tensor *U, MT_Tensor *Bh, int cell, int reverse,
                                  int N, int L, int H, MT_Tensor **Hs_out, MT_Tensor **Cache_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !Xp || !U || !Hs_out || !Cache_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const size_t G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H;
    if (mf_rnn_numel(Xp) != (size_t)N * L * GH || mf_rnn_numel(U) != (size_t)H * GH) return 0;
    if (cell == 1 && (!Bh || mf_rnn_numel(Bh) != GH)) return 0;
    if ((size_t)N * L * CW > 0xFFFFFFFFu) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    id<MTLComputePipelineState> ps = mf_pipeline_rnn(dev, @"rnn_fwd_step");
    id<MTLBuffer> bX = mf3_buf_of(dev, Xp, (size_t)N * L * GH), bU = mf3_buf_of(dev, U, (size_t)H * GH);
    id<MTLBuffer> bB = cell == 1 ? mf3_buf_of(dev, Bh, GH) : bU;
    id<MTLBuffer> bH = mf_out_buf(dev, (size_t)N * L * H * sizeof(float)), bC = mf_out_buf(dev, (size_t)N * L * CW * sizeof(float));
    if (!ps || !bX || !bU || !bB || !bH || !bC) return 0;
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bU offset:0 atIndex:1]; [enc setBuffer:bB offset:0 atIndex:2];
    [enc setBuffer:bH offset:0 atIndex:3]; [enc setBuffer:bC offset:0 atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    for (int k = 0; k < L; ++k) {
      const int t = reverse ? L - 1 - k : k, tp = reverse ? t + 1 : t - 1;
      mf_rnn_p P = { (uint32_t)N, (uint32_t)L, (uint32_t)H, (uint32_t)t, (uint32_t)(k ? tp : t), (uint32_t)cell, k == 0 ? 1u : 0u, 0u, 0u };
      [enc setBytes:&P length:sizeof(P) atIndex:5];
      [enc dispatchThreads:MTLSizeMake((NSUInteger)N * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    mf_op_done(cb);
    const int64_t dh[4] = { N, 1, L, H }, dc[4] = { N, 1, L, (int64_t)CW };
    MT_Tensor *Hs = mf3_new_tensor(ctx_ptr, bH, 4, dh, (size_t)N * L * H);
    MT_Tensor *Ca = mf3_new_tensor(ctx_ptr, bC, 4, dc, (size_t)N * L * CW);
    if (!Hs || !Ca) { free(Hs); free(Ca); return 0; }
    Hs->pending = (__bridge_retained void*)cb;
    Ca->pending = (__bridge_retained void*)cb;
    *Hs_out = Hs; *Cache_out = Ca;
    return 1;
  }
}

extern "C" int mt_rnn_seq_bwd_buf(void *ctx_ptr, MT_Tensor *dH, MT_Tensor *Cache, MT_Tensor *U, int cell, int reverse,
                                  int N, int L, int H, MT_Tensor **dXp_out, MT_Tensor **dZh_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !dH || !Cache || !U || !dXp_out || !dZh_out || N < 1 || L < 1 || H < 1 || (cell != 0 && cell != 1)) return 0;
    const size_t G = cell == 0 ? 4 : 3, GH = G * H, CW = (G + 2) * H, nd = mf_rnn_numel(dH);
    const int seq = nd == (size_t)N * L * H;
    if ((!seq && nd != (size_t)N * H) || mf_rnn_numel(Cache) != (size_t)N * L * CW || mf_rnn_numel(U) != (size_t)H * GH) return 0;
    if ((size_t)N * L * CW > 0xFFFFFFFFu) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    id<MTLComputePipelineState> pa = mf_pipeline_rnn(dev, @"rnn_bwd_gates"), pb = mf_pipeline_rnn(dev, @"rnn_bwd_dh");
    id<MTLBuffer> bD = mf3_buf_of(dev, dH, nd), bC = mf3_buf_of(dev, Cache, (size_t)N * L * CW), bU = mf3_buf_of(dev, U, (size_t)H * GH);
    const size_t nh = (size_t)N * H * sizeof(float);
    id<MTLBuffer> bX = mf_out_buf(dev, (size_t)N * L * GH * sizeof(float)), bZ = mf_out_buf(dev, (size_t)N * L * GH * sizeof(float));
    id<MTLBuffer> bhn = mf_out_buf(dev, nh), bcn = mf_out_buf(dev, nh), bhc = mf_out_buf(dev, nh);
    if (!pa || !pb || !bD || !bC || !bU || !bX || !bZ || !bhn || !bcn || !bhc) return 0;
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const NSUInteger ta = MIN((NSUInteger)256, pa.maxTotalThreadsPerThreadgroup), tb = MIN((NSUInteger)256, pb.maxTotalThreadsPerThreadgroup);
    const MTLSize grid = MTLSizeMake((NSUInteger)N * H, 1, 1);
    for (int k = L - 1; k >= 0; --k) {
      const int t = reverse ? L - 1 - k : k, tp = reverse ? t + 1 : t - 1;
      mf_rnn_p P = { (uint32_t)N, (uint32_t)L, (uint32_t)H, (uint32_t)t, (uint32_t)(k ? tp : t), (uint32_t)cell,
                     k == L - 1 ? 1u : 0u, k == 0 ? 1u : 0u, (uint32_t)seq };
      [enc setComputePipelineState:pa];
      [enc setBuffer:bD offset:0 atIndex:0]; [enc setBuffer:bC offset:0 atIndex:1]; [enc setBuffer:bX offset:0 atIndex:2];
      [enc setBuffer:bZ offset:0 atIndex:3]; [enc setBuffer:bhn offset:0 atIndex:4]; [enc setBuffer:bcn offset:0 atIndex:5];
      [enc setBuffer:bhc offset:0 atIndex:6]; [enc setBytes:&P length:sizeof(P) atIndex:7];
      [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(ta, 1, 1)];
      if (k == 0) break;                                       /* el dh del paso anterior al primero no se usa */
      [enc setComputePipelineState:pb];
      [enc setBuffer:bZ offset:0 atIndex:0]; [enc setBuffer:bU offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2];
      [enc setBuffer:bhc offset:0 atIndex:3]; [enc setBuffer:bhn offset:0 atIndex:4]; [enc setBytes:&P length:sizeof(P) atIndex:5];
      [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(tb, 1, 1)];
    }
    [enc endEncoding];
    mf_op_done(cb);
    const int64_t dd[4] = { N, 1, L, (int64_t)GH };
    MT_Tensor *dX = mf3_new_tensor(ctx_ptr, bX, 4, dd, (size_t)N * L * GH);
    MT_Tensor *dZ = mf3_new_tensor(ctx_ptr, bZ, 4, dd, (size_t)N * L * GH);
    if (!dX || !dZ) { free(dX); free(dZ); return 0; }
    dX->pending = (__bridge_retained void*)cb;
    dZ->pending = (__bridge_retained void*)cb;
    *dXp_out = dX; *dZh_out = dZ;
    return 1;
  }
}

// ============================================================================
// Optimizador fusionado (2026-11-22): un kernel actualiza w, m y v de un parámetro en una pasada, y
// todos los parámetros van en un solo command buffer (antes: ~16 ops y 16 envíos por parámetro).
//   mode 0 SGD (m = momentum), 1 Adam (weight_decay como L2 en g), 2 AdamW (decaimiento desacoplado).
//   Devuelve tensores nuevos (w', m', v'): no modifica las entradas.
// ============================================================================
extern "C" int mt_optim_step_multi(void *ctx_ptr, int np, MT_Tensor **W, MT_Tensor **G, MT_Tensor **M, MT_Tensor **V,
                                   const float *c1, const float *c2, int mode, float lr, float b1, float b2,
                                   float eps, float wd, float mom,
                                   MT_Tensor **Wo, MT_Tensor **Mo, MT_Tensor **Vo)
{
  @autoreleasepool {
    if (!ctx_ptr || np <= 0 || mode < 0 || mode > 2) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct OP { uint n, mode; float lr, b1, b2, eps, wd, mom, c1, c2; };
        kernel void optim_step(device const float* w  [[buffer(0)]],
                               device const float* g  [[buffer(1)]],
                               device const float* m  [[buffer(2)]],
                               device const float* v  [[buffer(3)]],
                               device float*       wo [[buffer(4)]],
                               device float*       mo [[buffer(5)]],
                               device float*       vo [[buffer(6)]],
                               constant OP&        p  [[buffer(7)]],
                               uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          float wi = w[i], gi = g[i];
          if (p.mode != 2) gi += p.wd * wi;                       // SGD / Adam: L2 sobre el gradiente
          if (p.mode == 0) {
            float mi = p.mom * m[i] + gi;
            mo[i] = mi; vo[i] = 0.0f;
            wo[i] = wi - p.lr * (p.mom > 0.0f ? mi : gi);
            return;
          }
          float mi = p.b1 * m[i] + (1.0f - p.b1) * gi;
          float vi = p.b2 * v[i] + (1.0f - p.b2) * gi * gi;
          mo[i] = mi; vo[i] = vi;
          float upd = p.lr * (mi * p.c1) / (precise::sqrt(vi * p.c2) + p.eps);
          if (p.mode == 2) upd += p.lr * p.wd * wi;              // AdamW
          wo[i] = wi - upd;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"optim_step"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("optim_step: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
    }

    auto bufOf = [&](MT_Tensor *T, size_t n) -> id<MTLBuffer> {
      if (T->dev_buf) return (__bridge id<MTLBuffer>)T->dev_buf;
      return T->data ? [dev newBufferWithBytes:T->data length:n*sizeof(float) options:mf_res_opt(dev)] : nil;
    };
    std::vector<size_t> ns(np);
    std::vector<id<MTLBuffer>> bw(np), bg(np), bm(np), bv(np), ow(np), om(np), ov(np);
    for (int k = 0; k < np; ++k) {
      if (!W[k] || !G[k] || !M[k] || !V[k]) return 0;
      size_t n = 1; for (int d = 0; d < W[k]->ndims; ++d) n *= (size_t)W[k]->dims[d];
      size_t ng = 1, nm = 1, nv = 1;
      for (int d = 0; d < G[k]->ndims; ++d) ng *= (size_t)G[k]->dims[d];
      for (int d = 0; d < M[k]->ndims; ++d) nm *= (size_t)M[k]->dims[d];
      for (int d = 0; d < V[k]->ndims; ++d) nv *= (size_t)V[k]->dims[d];
      if (!n || n != ng || n != nm || n != nv || n > 0xFFFFFFFFu) return 0;
      ns[k] = n;
      bw[k] = bufOf(W[k], n); bg[k] = bufOf(G[k], n); bm[k] = bufOf(M[k], n); bv[k] = bufOf(V[k], n);
      ow[k] = mf_out_buf(dev, n*sizeof(float));
      om[k] = mf_out_buf(dev, n*sizeof(float));
      ov[k] = mf_out_buf(dev, n*sizeof(float));
      if (!bw[k] || !bg[k] || !bm[k] || !bv[k] || !ow[k] || !om[k] || !ov[k]) return 0;
    }

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    for (int k = 0; k < np; ++k) {
      struct { uint32_t n, mode; float lr, b1, b2, eps, wd, mom, c1, c2; } P =
        { (uint32_t)ns[k], (uint32_t)mode, lr, b1, b2, eps, wd, mom, c1[k], c2[k] };
      [enc setBuffer:bw[k] offset:0 atIndex:0]; [enc setBuffer:bg[k] offset:0 atIndex:1];
      [enc setBuffer:bm[k] offset:0 atIndex:2]; [enc setBuffer:bv[k] offset:0 atIndex:3];
      [enc setBuffer:ow[k] offset:0 atIndex:4]; [enc setBuffer:om[k] offset:0 atIndex:5];
      [enc setBuffer:ov[k] offset:0 atIndex:6];
      [enc setBytes:&P length:sizeof(P) atIndex:7];
      [enc dispatchThreads:MTLSizeMake(ns[k], 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    mf_op_done(cb);

    for (int k = 0; k < np; ++k) {
      MT_Tensor *outs[3] = { NULL, NULL, NULL };
      id<MTLBuffer> bufs[3] = { ow[k], om[k], ov[k] };
      for (int j = 0; j < 3; ++j) {
        MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
        if (!Y) return 0;
        Y->ndims = W[k]->ndims;
        for (int d = 0; d < W[k]->ndims; ++d) Y->dims[d] = W[k]->dims[d];
        Y->ctx = ctx_ptr; Y->nbytes = ns[k] * sizeof(float);
        Y->dev_buf = (__bridge_retained void*)bufs[j]; Y->data = (float*)[bufs[j] contents];
        Y->storage = MT_STORAGE_DEVICE;
        Y->pending = (__bridge_retained void*)cb;
        outs[j] = Y;
      }
      Wo[k] = outs[0]; Mo[k] = outs[1]; Vo[k] = outs[2];
    }
    return 1;
  }
}

// ============================================================================
// Fase 2: upsample2x (nearest) sobre buffers, NHWC, N >= 1. Sin readback.
//   backward = 0: Y[n,oy,ox,c] = X[n,oy/2,ox/2,c]            X:[N,H,W,C] -> Y:[N,2H,2W,C]
//   backward = 1: dX[n,y,x,c]  = sum dY[n,2y+a,2x+b,c] (a,b∈{0,1})  dY:[N,OH,OW,C] -> dX:[N,OH/2,OW/2,C]
// ============================================================================
extern "C" MT_Tensor *mt_upsample2x_buf(void *ctx_ptr, MT_Tensor *A, int backward)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || A->ndims != 4) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t N = (uint32_t)A->dims[0], H = (uint32_t)A->dims[1], W = (uint32_t)A->dims[2], C = (uint32_t)A->dims[3];
    if (!N || !H || !W || !C) return NULL;
    if (backward && ((H & 1) || (W & 1))) return NULL;
    const uint32_t OH = backward ? H/2 : H*2, OW = backward ? W/2 : W*2;
    const size_t nIn = (size_t)N*H*W*C, nOut = (size_t)N*OH*OW*C;
    if (nOut > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C, OH, OW, bwd; };
        kernel void upsample2x_buf(device const float* x [[buffer(0)]],
                                   device float*       y [[buffer(1)]],
                                   constant P&         p [[buffer(2)]],
                                   uint i [[thread_position_in_grid]])
        {
          const uint total = p.N * p.OH * p.OW * p.C;
          if (i >= total) return;
          const uint c  = i % p.C;      uint t = i / p.C;
          const uint ox = t % p.OW;     t /= p.OW;
          const uint oy = t % p.OH;     const uint n = t / p.OH;
          if (!p.bwd) {
            y[i] = x[((n*p.H + oy/2)*p.W + ox/2)*p.C + c];
          } else {
            const uint y0 = 2*oy, x0 = 2*ox;
            float s = x[((n*p.H + y0  )*p.W + x0  )*p.C + c] + x[((n*p.H + y0  )*p.W + x0+1)*p.C + c]
                    + x[((n*p.H + y0+1)*p.W + x0  )*p.C + c] + x[((n*p.H + y0+1)*p.W + x0+1)*p.C + c];
            y[i] = s;
          }
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"upsample2x_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("upsample2x_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : [dev newBufferWithBytes:A->data length:nIn*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = N; Y->dims[1] = OH; Y->dims[2] = OW; Y->dims[3] = C;
    Y->ctx = ctx_ptr; Y->nbytes = nOut*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct P { uint32_t N, H, W, C, OH, OW, bwd; } prm = { N, H, W, C, OH, OW, (uint32_t)(backward ? 1 : 0) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// pad_crop2d (2026-12-07): X [N,H,W,C] -> Y [N,OH,OW,C], Y[n,oy,ox,c] = X[n, oy+top, ox+left, c] y 0 fuera de X.
// top/left < 0 rellenan (ZeroPadding2D), > 0 recortan (Cropping2D); el adjunto es la misma op con (-top, -left).
// ============================================================================
extern "C" MT_Tensor *mt_pad_crop2d_buf(void *ctx_ptr, MT_Tensor *X, int top, int left, int OH, int OW)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims != 4 || OH < 1 || OW < 1) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t N = (uint32_t)X->dims[0], H = (uint32_t)X->dims[1], W = (uint32_t)X->dims[2], C = (uint32_t)X->dims[3];
    if (!N || !H || !W || !C) return NULL;
    const size_t nIn = (size_t)N*H*W*C, nOut = (size_t)N*OH*OW*C;
    if (nOut > 0xFFFFFFFFu || nIn > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C, OH, OW; int top, left; };
        kernel void pad_crop2d_buf(device const float* x [[buffer(0)]],
                                   device float*       y [[buffer(1)]],
                                   constant P&         p [[buffer(2)]],
                                   uint i [[thread_position_in_grid]])
        {
          const uint total = p.N * p.OH * p.OW * p.C;
          if (i >= total) return;
          const uint c  = i % p.C;      uint t = i / p.C;
          const uint ox = t % p.OW;     t /= p.OW;
          const uint oy = t % p.OH;     const uint n = t / p.OH;
          const int iy = int(oy) + p.top, ix = int(ox) + p.left;
          y[i] = (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) ? x[((n*p.H + uint(iy))*p.W + uint(ix))*p.C + c] : 0.0f;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"pad_crop2d_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("pad_crop2d_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = X->dev_buf ? (__bridge id<MTLBuffer>)X->dev_buf
                                  : (X->data ? [dev newBufferWithBytes:X->data length:nIn*sizeof(float) options:mf_res_opt(dev)] : nil);
    id<MTLBuffer> bY = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = N; Y->dims[1] = OH; Y->dims[2] = OW; Y->dims[3] = C;
    Y->ctx = ctx_ptr; Y->nbytes = nOut*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct P { uint32_t N, H, W, C, OH, OW; int32_t top, left; } prm = { N, H, W, C, (uint32_t)OH, (uint32_t)OW, top, left };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase 2: InstanceNorm forward sobre buffers, NHWC, N >= 1. Sin readback.
//   Por (n,c): media y varianza (sesgada) sobre H*W, reducción en dos pasadas (estable).
//   y = (x - mean) * rsqrt(var + eps) * gamma[c] + beta[c]   (affine=0: gamma=1, beta=0)
//   Pasada 1: un threadgroup por (n,c) -> stats[2*(n*C+c)] = {mean, invstd}
//   Pasada 2: un hilo por elemento. Ambas en el mismo command buffer (orden garantizado).
// ============================================================================
extern "C" MT_Tensor *mt_instance_norm_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, MT_Tensor *B,
                                           float eps, int use_affine)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims != 4) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t N = (uint32_t)X->dims[0], H = (uint32_t)X->dims[1], W = (uint32_t)X->dims[2], C = (uint32_t)X->dims[3];
    if (!N || !H || !W || !C) return NULL;
    const size_t n = (size_t)N*H*W*C;
    if (n > 0xFFFFFFFFu) return NULL;
    if (use_affine && (!G || !B)) return NULL;

    static id<MTLComputePipelineState> psS = nil, psN = nil;
    if (psS && psS.device != dev) { psS = nil; psN = nil; }   // otra GPU: recompilar
    if (!psS) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C; float eps; uint affine; };
        constant uint TG = 256;
        // in_stats: lectura contigua. Threadgroup = (n, bloque de 32 canales); hilo = (canal cl = tid&31, fila rl = tid>>5).
        // Los 32 hilos de una fila leen 32 canales contiguos (NHWC); las R filas se reparten las H·W posiciones.
        kernel void in_stats(device const float* x     [[buffer(0)]],
                             device float*       stats [[buffer(1)]],
                             constant P&         p     [[buffer(2)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint ntg [[threads_per_threadgroup]])
        {
          threadgroup float sh[1024];
          const uint CB = (p.C + 31) / 32, M = p.H * p.W, R = ntg >> 5, rl = tid >> 5;
          const uint n = gid / CB, c = (gid % CB) * 32 + (tid & 31);
          const bool ok = c < p.C;
          device const float* base = x + (size_t)n * M * p.C + c;
          float s = 0.0f;
          if (ok) for (uint k = rl; k < M; k += R) s += base[(size_t)k * p.C];
          sh[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = R/2; o > 0; o >>= 1) { if (rl < o) sh[tid] += sh[tid + o*32]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          const float mean = sh[tid & 31] / (float)M;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float v = 0.0f;
          if (ok) for (uint k = rl; k < M; k += R) { float d = base[(size_t)k * p.C] - mean; v += d*d; }
          sh[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = R/2; o > 0; o >>= 1) { if (rl < o) sh[tid] += sh[tid + o*32]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          if (rl == 0 && ok) { const uint nc = n * p.C + c; stats[2*nc] = mean; stats[2*nc+1] = rsqrt(sh[tid] / (float)M + p.eps); }
        }
        kernel void in_norm(device const float* x     [[buffer(0)]],
                            device const float* stats [[buffer(1)]],
                            device const float* g     [[buffer(2)]],
                            device const float* b     [[buffer(3)]],
                            device float*       y     [[buffer(4)]],
                            constant P&         p     [[buffer(5)]],
                            uint i [[thread_position_in_grid]])
        {
          const uint total = p.N * p.H * p.W * p.C;
          if (i >= total) return;
          const uint c = i % p.C, n = i / (p.H * p.W * p.C), nc = n * p.C + c;
          float z = (x[i] - stats[2*nc]) * stats[2*nc+1];
          y[i] = p.affine ? z * g[c] + b[c] : z;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fS = lib ? [lib newFunctionWithName:@"in_stats"] : nil;
      id<MTLFunction> fN = lib ? [lib newFunctionWithName:@"in_norm"]  : nil;
      psS = fS ? [dev newComputePipelineStateWithFunction:fS error:&err] : nil;
      psN = fN ? [dev newComputePipelineStateWithFunction:fN error:&err] : nil;
      if (!psS || !psN || psS.maxTotalThreadsPerThreadgroup < 256) {
        MLDBG("instance_norm_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "tg<256");
        psS = nil; psN = nil; return NULL;
      }
    }

    id<MTLBuffer> bX = X->dev_buf ? (__bridge id<MTLBuffer>)X->dev_buf
                                    : [dev newBufferWithBytes:X->data length:n*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bS = [dev newBufferWithLength:(size_t)N*C*2*sizeof(float) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bG = nil, bB = nil;
    if (use_affine) {
      bG = G->dev_buf ? (__bridge id<MTLBuffer>)G->dev_buf : [dev newBufferWithBytes:G->data length:C*sizeof(float) options:mf_res_opt(dev)];
      bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf : [dev newBufferWithBytes:B->data length:C*sizeof(float) options:mf_res_opt(dev)];
    } else {
      bG = bB = [dev newBufferWithLength:sizeof(float) options:mf_res_opt(dev)];
    }
    id<MTLBuffer> bY = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bS || !bG || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; for (int i = 0; i < 4; ++i) Y->dims[i] = X->dims[i];
    Y->ctx = ctx_ptr; Y->nbytes = n*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct P { uint32_t N, H, W, C; float eps; uint32_t affine; } prm = { N, H, W, C, eps, (uint32_t)(use_affine ? 1 : 0) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
    [e1 setComputePipelineState:psS];
    [e1 setBuffer:bX offset:0 atIndex:0]; [e1 setBuffer:bS offset:0 atIndex:1]; [e1 setBytes:&prm length:sizeof(prm) atIndex:2];
    NSUInteger tgs = 1024; while (tgs > psS.maxTotalThreadsPerThreadgroup) tgs >>= 1;   // potencia de 2, >= 256
    [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)N*((C + 31)/32), 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
    [e1 endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
    [e2 setComputePipelineState:psN];
    [e2 setBuffer:bX offset:0 atIndex:0]; [e2 setBuffer:bS offset:0 atIndex:1];
    [e2 setBuffer:bG offset:0 atIndex:2]; [e2 setBuffer:bB offset:0 atIndex:3];
    [e2 setBuffer:bY offset:0 atIndex:4]; [e2 setBytes:&prm length:sizeof(prm) atIndex:5];
    const NSUInteger tg = MIN((NSUInteger)256, psN.maxTotalThreadsPerThreadgroup);
    [e2 dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e2 endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase 2: conv2d_transpose sobre buffers, NHWC, N >= 1. Sin readback ni reordenar pesos en CPU.
//   Pesos en layout de USUARIO [KH,KW,in,out]. Gather (un hilo por salida, sin atomics):
//     y[n,oy,ox,o] = b[o] + sum_{ky,kx,c} x[n,iy,ix,c] * w[ky,kx,c,o],  iy=(oy+pT-ky)/s si es entero
//   Padding: pT/pL/pB/pR = -1 => SAME (regla TF: OH=H*s, pT=floor(pad/2)); >=0 => explícito/VALID.
//   act: 0 none, 1 relu, 2 leaky(act_param), 3 sigmoid, 4 tanh.
// ============================================================================
extern "C" MT_Tensor *mt_conv2d_transpose_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias,
                                              int sH, int sW, int pT, int pL, int pB, int pR,
                                              int act, float act_param)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !Wt || X->ndims != 4 || Wt->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
    { MT_Tensor *r_ = mf_mpsg_deconv(0, ctx_ptr, X, Wt, Bias, 0, 0, 0, 0, sH, sW, pT, pL, pB, pR, act); if (r_) return r_; }
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], CI = (int)Wt->dims[2], CO = (int)Wt->dims[3];
    if (CI != C || N <= 0 || KH <= 0 || KW <= 0 || CO <= 0) return NULL;
    if (Bias) { size_t nb = 1; for (int i = 0; i < Bias->ndims; ++i) nb *= (size_t)Bias->dims[i]; if (nb != (size_t)CO) return NULL; }

    int OH, OW;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
      OH = H * sH; OW = W * sW;
      int ph = (H - 1)*sH + KH - OH; if (ph < 0) ph = 0;
      int pw = (W - 1)*sW + KW - OW; if (pw < 0) pw = 0;
      pT = ph / 2; pL = pw / 2;
    } else {
      if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
      OH = (H - 1)*sH - pT - pB + KH; OW = (W - 1)*sW - pL - pR + KW;
    }
    if (OH <= 0 || OW <= 0) return NULL;
    const size_t nOut = (size_t)N*OH*OW*CO, nX = (size_t)N*H*W*C, nK = (size_t)KH*KW*CI*CO;
    if (nOut > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { int N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, hasBias, act; float actParam; };
        kernel void deconv2d_gather_u(device const float* x [[buffer(0)]],
                                      device const float* w [[buffer(1)]],
                                      device const float* b [[buffer(2)]],
                                      device float*       y [[buffer(3)]],
                                      constant P&         p [[buffer(4)]],
                                      uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.N) * uint(p.OH) * uint(p.OW) * uint(p.CO);
          if (gid >= total) return;
          const int o  = int(gid % uint(p.CO)); uint t = gid / uint(p.CO);
          const int ox = int(t % uint(p.OW));   t /= uint(p.OW);
          const int oy = int(t % uint(p.OH));   const int n = int(t / uint(p.OH));
          float acc = p.hasBias ? b[o] : 0.0f;
          for (int ky = 0; ky < p.KH; ++ky) {
            const int ny = oy + p.pT - ky;
            if (ny < 0 || (ny % p.sH) != 0) continue;
            const int iy = ny / p.sH; if (iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
              const int nx = ox + p.pL - kx;
              if (nx < 0 || (nx % p.sW) != 0) continue;
              const int ix = nx / p.sW; if (ix >= p.W) continue;
              device const float* xp = x + ((n * p.H + iy) * p.W + ix) * p.C;
              device const float* wp = w + ((ky * p.KW + kx) * p.C) * p.CO + o;   // [KH,KW,in,out]
              for (int c = 0; c < p.C; ++c) acc += xp[c] * wp[c * p.CO];
            }
          }
          switch (p.act) {
            case 1: acc = max(acc, 0.0f); break;
            case 2: acc = acc > 0.0f ? acc : p.actParam * acc; break;
            case 3: acc = 1.0f / (1.0f + exp(-acc)); break;
            case 4: acc = tanh(acc); break;
            default: break;
          }
          y[gid] = acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"deconv2d_gather_u"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("conv2d_transpose_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = X->dev_buf  ? (__bridge id<MTLBuffer>)X->dev_buf
                                     : [dev newBufferWithBytes:X->data  length:nX*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bW = Wt->dev_buf ? (__bridge id<MTLBuffer>)Wt->dev_buf
                                     : [dev newBufferWithBytes:Wt->data length:nK*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bB = !Bias ? [dev newBufferWithLength:sizeof(float) options:mf_res_opt(dev)]
                     : Bias->dev_buf ? (__bridge id<MTLBuffer>)Bias->dev_buf
                                       : [dev newBufferWithBytes:Bias->data length:(size_t)CO*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bW || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = N; Y->dims[1] = OH; Y->dims[2] = OW; Y->dims[3] = CO;
    Y->ctx = ctx_ptr; Y->nbytes = nOut*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct P { int N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, hasBias, act; float actParam; } prm =
      { N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, Bias ? 1 : 0, act, act_param };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bB offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof(prm) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase 2: conv2d backward dW sobre buffers, NHWC, N >= 1 (suma sobre el batch). Sin readback.
//   dW[kh,kw,ci,co] = sum_{n,oh,ow} X[n, oh*sH-pT+kh, ow*sW-pL+kw, ci] * dY[n,oh,ow,co]
//   Un hilo por peso (sin atomics). OH/OW se toman de dY. Pads -1 => SAME (regla TF).
// ============================================================================
extern "C" MT_Tensor *mt_conv2d_dw_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY,
                                       int KH, int KW, int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !dY || X->ndims != 4 || dY->ndims != 4 || KH <= 0 || KW <= 0 || sH <= 0 || sW <= 0) return NULL;
    { MT_Tensor *r_ = mf_mpsg_conv(2, ctx_ptr, X, dY, NULL, 0, 0, KH, KW, sH, sW, pT, pL, pB, pR, 0, dH, dW); if (r_) return r_; }
    if (dH > 1 || dW > 1) return NULL;   // dilatación: solo MPSGraph
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], Ci = (int)X->dims[3];
    const int N2 = (int)dY->dims[0], OH = (int)dY->dims[1], OW = (int)dY->dims[2], Co = (int)dY->dims[3];
    if (N != N2 || N <= 0 || OH <= 0 || OW <= 0 || Ci <= 0 || Co <= 0) return NULL;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
      int nh = (OH - 1)*sH + KH - H; if (nh < 0) nh = 0;
      int nw = (OW - 1)*sW + KW - W; if (nw < 0) nw = 0;
      pT = nh / 2; pL = nw / 2;
    } else if (pT < 0 || pL < 0) return NULL;
    const size_t nW = (size_t)KH*KW*Ci*Co, nX = (size_t)N*H*W*Ci, nD = (size_t)N*OH*OW*Co;
    if (nW > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil, psSum = nil;
    if (ps && ps.device != dev) { ps = nil; psSum = nil; }   // otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL, S; };
        // Hilo (peso, tramo): co es el índice más rápido (lecturas de dY contiguas entre hilos vecinos, x común);
        // las R = N·OH·OW posiciones se reparten en S tramos para tener paralelismo aunque la capa tenga pocos pesos.
        kernel void conv2d_dw_part(device const float* x    [[buffer(0)]],
                                   device const float* dy   [[buffer(1)]],
                                   device float*       part [[buffer(2)]],
                                   constant P&         p    [[buffer(3)]],
                                   uint2 g [[thread_position_in_grid]])
        {
          const uint total = uint(p.KH) * uint(p.KW) * uint(p.Ci) * uint(p.Co);
          const uint gid = g.x, s = g.y;
          if (gid >= total || s >= uint(p.S)) return;
          const int co = int(gid % uint(p.Co)); uint t = gid / uint(p.Co);
          const int ci = int(t % uint(p.Ci));   t /= uint(p.Ci);
          const int kw = int(t % uint(p.KW));   const int kh = int(t / uint(p.KW));
          const uint R = uint(p.N) * uint(p.OH) * uint(p.OW);
          const uint chunk = (R + uint(p.S) - 1) / uint(p.S);
          const uint r0 = s * chunk, r1 = min(R, r0 + chunk);
          float acc = 0.0f;
          if (r0 < r1) {
            int ow = int(r0 % uint(p.OW)); uint q = r0 / uint(p.OW);
            int oh = int(q % uint(p.OH));  int n  = int(q / uint(p.OH));
            for (uint r = r0; r < r1; ++r) {
              const int iy = oh * p.sH - p.pT + kh;
              const int ix = ow * p.sW - p.pL + kw;
              if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                acc += x[((n * p.H + iy) * p.W + ix) * p.Ci + ci] * dy[(size_t)r * p.Co + co];
              if (++ow == p.OW) { ow = 0; if (++oh == p.OH) { oh = 0; ++n; } }
            }
          }
          part[(size_t)s * total + gid] = acc;
        }
        kernel void conv2d_dw_sum(device const float* part [[buffer(0)]],
                                  device float*       dw   [[buffer(1)]],
                                  constant P&         p    [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.KH) * uint(p.KW) * uint(p.Ci) * uint(p.Co);
          if (gid >= total) return;
          float acc = 0.0f;
          for (int s = 0; s < p.S; ++s) acc += part[(size_t)s * total + gid];
          dw[gid] = acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"conv2d_dw_part"] : nil;
      id<MTLFunction> fs = lib ? [lib newFunctionWithName:@"conv2d_dw_sum"]  : nil;
      ps    = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      psSum = fs ? [dev newComputePipelineStateWithFunction:fs error:&err] : nil;
      if (!ps || !psSum) { ps = nil; psSum = nil; }
      if (!ps) { MLDBG("conv2d_dw_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = X->dev_buf  ? (__bridge id<MTLBuffer>)X->dev_buf
                                     : [dev newBufferWithBytes:X->data  length:nX*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bD = dY->dev_buf ? (__bridge id<MTLBuffer>)dY->dev_buf
                                     : [dev newBufferWithBytes:dY->data length:nD*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bW = [dev newBufferWithLength:nW*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bD || !bW) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = KH; Y->dims[1] = KW; Y->dims[2] = Ci; Y->dims[3] = Co;
    Y->ctx = ctx_ptr; Y->nbytes = nW*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bW; Y->data = (float*)[bW contents]; Y->storage = MT_STORAGE_DEVICE;

    // tramos: ~64k hilos en vuelo, cada tramo con al menos 32 posiciones
    const size_t Rr = (size_t)N*OH*OW;
    size_t S = (65536 + nW - 1) / nW; if (S > Rr / 32) S = Rr / 32; if (S < 1) S = 1; if (S > 4096) S = 4096;
    id<MTLBuffer> bP = [dev newBufferWithLength:S*nW*sizeof(float) options:MTLResourceStorageModePrivate];
    if (!bP) return NULL;
    struct { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL, S; } prm = { N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL, (int)S };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bD offset:0 atIndex:1]; [enc setBuffer:bP offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nW, S, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
    [e2 setComputePipelineState:psSum];
    [e2 setBuffer:bP offset:0 atIndex:0]; [e2 setBuffer:bW offset:0 atIndex:1];
    [e2 setBytes:&prm length:sizeof(prm) atIndex:2];
    const NSUInteger tg2 = MIN((NSUInteger)256, psSum.maxTotalThreadsPerThreadgroup);
    [e2 dispatchThreads:MTLSizeMake(nW, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
    [e2 endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase 3: conv2d forward sobre buffers, fp32 exacto, NHWC, N >= 1. Sin readback ni MPS.
//   Pesos [KH,KW,Cin,Cout]. Un hilo por salida (n,oy,ox,co):
//     y = b[co] + sum_{ky,kx,ci} x[n, oy*sH-pT+ky, ox*sW-pL+kx, ci] * w[ky,kx,ci,co]
//   Pads -1 => SAME (TF: OH=ceil(H/s), pT=floor(pad/2)); >=0 => explícito (0 = VALID).
//   act: 0 none, 1 relu, 2 leaky(act_param), 3 sigmoid, 4 tanh.
// ============================================================================
extern "C" MT_Tensor *mt_conv2d_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *Bias,
                                    int sH, int sW, int pT, int pL, int pB, int pR, int act, float act_param, int dH, int dW)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !Wt || X->ndims != 4 || Wt->ndims != 4 || sH <= 0 || sW <= 0) return NULL;
    { MT_Tensor *r_ = mf_mpsg_conv(0, ctx_ptr, X, Wt, Bias, 0, 0, 0, 0, sH, sW, pT, pL, pB, pR, act, dH, dW); if (r_) return r_; }
    if (dH > 1 || dW > 1) return NULL;   // dilatación: solo MPSGraph
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], CI = (int)Wt->dims[2], CO = (int)Wt->dims[3];
    if (CI != C || N <= 0 || KH <= 0 || KW <= 0 || CO <= 0) return NULL;
    if (Bias) { size_t nb = 1; for (int i = 0; i < Bias->ndims; ++i) nb *= (size_t)Bias->dims[i]; if (nb != (size_t)CO) return NULL; }

    int OH, OW;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
      OH = (H + sH - 1) / sH; OW = (W + sW - 1) / sW;
      int ph = (OH - 1)*sH + KH - H; if (ph < 0) ph = 0;
      int pw = (OW - 1)*sW + KW - W; if (pw < 0) pw = 0;
      pT = ph / 2; pL = pw / 2;
    } else {
      if (pT < 0 || pL < 0 || pB < 0 || pR < 0) return NULL;
      OH = (H + pT + pB - KH) / sH + 1; OW = (W + pL + pR - KW) / sW + 1;
    }
    if (OH <= 0 || OW <= 0) return NULL;
    const size_t nOut = (size_t)N*OH*OW*CO, nX = (size_t)N*H*W*C, nK = (size_t)KH*KW*CI*CO;
    if (nOut > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { int N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, hasBias, act; float actParam; };
        kernel void conv2d_fwd_buf(device const float* x [[buffer(0)]],
                                   device const float* w [[buffer(1)]],
                                   device const float* b [[buffer(2)]],
                                   device float*       y [[buffer(3)]],
                                   constant P&         p [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.N) * uint(p.OH) * uint(p.OW) * uint(p.CO);
          if (gid >= total) return;
          const int co = int(gid % uint(p.CO)); uint t = gid / uint(p.CO);
          const int ox = int(t % uint(p.OW));   t /= uint(p.OW);
          const int oy = int(t % uint(p.OH));   const int n = int(t / uint(p.OH));
          float acc = p.hasBias ? b[co] : 0.0f;
          for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.sH - p.pT + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
              const int ix = ox * p.sW - p.pL + kx;
              if (ix < 0 || ix >= p.W) continue;
              device const float* xp = x + ((n * p.H + iy) * p.W + ix) * p.C;
              device const float* wp = w + ((ky * p.KW + kx) * p.C) * p.CO + co;   // [KH,KW,Cin,Cout]
              for (int c = 0; c < p.C; ++c) acc += xp[c] * wp[c * p.CO];
            }
          }
          switch (p.act) {
            case 1: acc = max(acc, 0.0f); break;
            case 2: acc = acc > 0.0f ? acc : p.actParam * acc; break;
            case 3: acc = 1.0f / (1.0f + exp(-acc)); break;
            case 4: acc = tanh(acc); break;
            default: break;
          }
          y[gid] = acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"conv2d_fwd_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("conv2d_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = X->dev_buf  ? (__bridge id<MTLBuffer>)X->dev_buf
                                     : [dev newBufferWithBytes:X->data  length:nX*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bW = Wt->dev_buf ? (__bridge id<MTLBuffer>)Wt->dev_buf
                                     : [dev newBufferWithBytes:Wt->data length:nK*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bB = !Bias ? [dev newBufferWithLength:sizeof(float) options:mf_res_opt(dev)]
                     : Bias->dev_buf ? (__bridge id<MTLBuffer>)Bias->dev_buf
                                       : [dev newBufferWithBytes:Bias->data length:(size_t)CO*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bW || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = N; Y->dims[1] = OH; Y->dims[2] = OW; Y->dims[3] = CO;
    Y->ctx = ctx_ptr; Y->nbytes = nOut*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct P { int N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, hasBias, act; float actParam; } prm =
      { N, H, W, C, OH, OW, CO, KH, KW, sH, sW, pT, pL, Bias ? 1 : 0, act, act_param };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bB offset:0 atIndex:2]; [enc setBuffer:bY offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof(prm) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase 3: concat por canales (eje 3, NHWC) sobre buffers, N >= 1. Sin readback.
//   Y[p, c] = c < CA ? A[p, c] : B[p, c-CA]   con p = índice de píxel (n,h,w)
// ============================================================================
extern "C" MT_Tensor *mt_concat_ch_buf(void *ctx_ptr, MT_Tensor *A, MT_Tensor *B)
{
  @autoreleasepool {
    if (!ctx_ptr || !A || !B || A->ndims != 4 || B->ndims != 4) return NULL;
    for (int k = 0; k < 3; ++k) if (A->dims[k] != B->dims[k]) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t CA = (uint32_t)A->dims[3], CB = (uint32_t)B->dims[3], C = CA + CB;
    const size_t P = (size_t)A->dims[0]*A->dims[1]*A->dims[2], nOut = P*C;
    if (!P || !CA || !CB || nOut > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void concat_ch_buf(device const float* a [[buffer(0)]],
                                  device const float* b [[buffer(1)]],
                                  device float*       y [[buffer(2)]],
                                  constant uint3&     d [[buffer(3)]],   // (CA, CB, total)
                                  uint i [[thread_position_in_grid]])
        {
          if (i >= d.z) return;
          const uint C = d.x + d.y, p = i / C, c = i % C;
          y[i] = (c < d.x) ? a[p * d.x + c] : b[p * d.y + (c - d.x)];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"concat_ch_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("concat_ch_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bA = A->dev_buf ? (__bridge id<MTLBuffer>)A->dev_buf
                                    : [dev newBufferWithBytes:A->data length:P*CA*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bB = B->dev_buf ? (__bridge id<MTLBuffer>)B->dev_buf
                                    : [dev newBufferWithBytes:B->data length:P*CB*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bY = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bA || !bB || !bY) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; for (int k = 0; k < 3; ++k) Y->dims[k] = A->dims[k]; Y->dims[3] = C;
    Y->ctx = ctx_ptr; Y->nbytes = nOut*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    uint32_t d[4] = { CA, CB, (uint32_t)nOut, 0 };   // uint3 en MSL ocupa 16 bytes
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:d length:sizeof(d) atIndex:3];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase B del backward (docs/DISENO-backward-grafo.md §5–6)
// ============================================================================

// Toma el buffer de un tensor: METAL directo; HOST se copia a un temporal (lo retiene el command buffer).
static id<MTLBuffer> mf_buf_of(id<MTLDevice> dev, MT_Tensor *t, size_t bytes)
{
  if (t->dev_buf) return (__bridge id<MTLBuffer>)t->dev_buf;
  if (!t->data) return nil;
  return [dev newBufferWithBytes:t->data length:bytes options:mf_res_opt(dev)];
}

// Reemplaza el pending de un tensor modificado en el lugar (la cola es serial: basta esperar al último).
static void mf_set_pending(MT_Tensor *t, id<MTLCommandBuffer> cb)
{
  if (t->pending) CFRelease((CFTypeRef)t->pending);
  t->pending = (__bridge_retained void*)cb;
}

// MSE con máscara: P,T [N,H,W,C], M [N,H,W,1] (broadcast a C).
//   dP[i]   = 2*M*(P-T)*inv_den
//   part[g] = Σ_{i en grupo g} M*(P-T)^2          (pérdida = inv_den * Σ part)
// Devuelve 1 y deja *dP_out (METAL [N,H,W,C]) y *part_out (METAL [G]), ambos pendientes; 0 si no aplica.
extern "C" int mt_mse_mask_buf(void *ctx_ptr, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float inv_den,
                               MT_Tensor **dP_out, MT_Tensor **part_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !P || !T || !M || !dP_out || !part_out) return 0;
    if (P->ndims != 4 || T->ndims != 4 || M->ndims != 4) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    for (int k = 0; k < 4; ++k) if (P->dims[k] != T->dims[k]) return 0;
    for (int k = 0; k < 3; ++k) if (P->dims[k] != M->dims[k]) return 0;
    if (M->dims[3] != 1) return 0;
    const size_t C = (size_t)P->dims[3];
    const size_t n = (size_t)P->dims[0]*P->dims[1]*P->dims[2]*C;
    if (!n || !C || n > 0xFFFFFFFFu) return 0;
    const NSUInteger TG = 256;
    const size_t G = (n + TG - 1) / TG;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        kernel void mse_mask_buf(device const float* p    [[buffer(0)]],
                                 device const float* t    [[buffer(1)]],
                                 device const float* m    [[buffer(2)]],
                                 device float*       dp   [[buffer(3)]],
                                 device float*       part [[buffer(4)]],
                                 constant uint&      n    [[buffer(5)]],
                                 constant uint&      C    [[buffer(6)]],
                                 constant float&     inv  [[buffer(7)]],
                                 uint i   [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint gid [[threadgroup_position_in_grid]])
        {
          threadgroup float sh[256];
          float l = 0.0f;
          if (i < n) {
            const float mm = m[i / C];
            const float e  = p[i] - t[i];
            dp[i] = 2.0f * mm * e * inv;
            l = mm * e * e;
          }
          sh[tid] = l;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid+o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          if (tid == 0) part[gid] = sh[0];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"mse_mask_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("mse_mask_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
    }
    if (ps.maxTotalThreadsPerThreadgroup < TG) return 0;

    id<MTLBuffer> bP = mf_buf_of(dev, P, n*sizeof(float));
    id<MTLBuffer> bT = mf_buf_of(dev, T, n*sizeof(float));
    id<MTLBuffer> bM = mf_buf_of(dev, M, (n/C)*sizeof(float));
    id<MTLBuffer> bD = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bG = [dev newBufferWithLength:G*sizeof(float) options:mf_res_opt(dev)];
    if (!bP || !bT || !bM || !bD || !bG) return 0;

    MT_Tensor *D  = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    MT_Tensor *GT = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!D || !GT) { free(D); free(GT); return 0; }
    D->ndims = 4; for (int k = 0; k < 4; ++k) D->dims[k] = P->dims[k];
    D->ctx = ctx_ptr; D->nbytes = n*sizeof(float);
    D->dev_buf = (__bridge_retained void*)bD; D->data = (float*)[bD contents]; D->storage = MT_STORAGE_DEVICE;
    GT->ndims = 1; GT->dims[0] = (int64_t)G;
    GT->ctx = ctx_ptr; GT->nbytes = G*sizeof(float);
    GT->dev_buf = (__bridge_retained void*)bG; GT->data = (float*)[bG contents]; GT->storage = MT_STORAGE_DEVICE;

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bP offset:0 atIndex:0];
    [enc setBuffer:bT offset:0 atIndex:1];
    [enc setBuffer:bM offset:0 atIndex:2];
    [enc setBuffer:bD offset:0 atIndex:3];
    [enc setBuffer:bG offset:0 atIndex:4];
    uint32_t n32 = (uint32_t)n, c32 = (uint32_t)C;
    [enc setBytes:&n32     length:sizeof(n32)     atIndex:5];
    [enc setBytes:&c32     length:sizeof(c32)     atIndex:6];
    [enc setBytes:&inv_den length:sizeof(inv_den) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    D->pending  = (__bridge_retained void*)cb;
    GT->pending = (__bridge_retained void*)cb;
    *dP_out = D; *part_out = GT;
    return 1;
  }
}

// Adam en el lugar (formulación PyTorch):
//   m = b1*m + (1-b1)*g ;  v = b2*v + (1-b2)*g^2 ;  θ -= lr * (m*c1) / (sqrt(v*c2) + eps)
//   c1 = 1/(1-b1^t), c2 = 1/(1-b2^t) (los calcula el llamador en doble precisión)
// θ, m, v deben ser METAL (se escriben en el lugar); g puede ser HOST o METAL. Devuelve 1, o 0 si no aplica.
extern "C" int mt_adam_step_buf(void *ctx_ptr, MT_Tensor *Th, MT_Tensor *Gr, MT_Tensor *Mo, MT_Tensor *Vo,
                                float lr, float b1, float b2, float eps, float c1, float c2, float wd)
{
  @autoreleasepool {
    if (!ctx_ptr || !Th || !Gr || !Mo || !Vo) return 0;
    if (Th->storage != MT_STORAGE_DEVICE || Mo->storage != MT_STORAGE_DEVICE || Vo->storage != MT_STORAGE_DEVICE) return 0;
    if (!Th->dev_buf || !Mo->dev_buf || !Vo->dev_buf) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    size_t n = 1, ng = 1, nm = 1, nv = 1;
    for (int k = 0; k < Th->ndims; ++k) n  *= (size_t)Th->dims[k];
    for (int k = 0; k < Gr->ndims; ++k) ng *= (size_t)Gr->dims[k];
    for (int k = 0; k < Mo->ndims; ++k) nm *= (size_t)Mo->dims[k];
    for (int k = 0; k < Vo->ndims; ++k) nv *= (size_t)Vo->dims[k];
    if (!n || n != ng || n != nm || n != nv || n > 0xFFFFFFFFu) return 0;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct AP { uint n; float lr, b1, b2, eps, c1, c2, wd; };
        kernel void adam_step_buf(device float*       th [[buffer(0)]],
                                  device const float* g  [[buffer(1)]],
                                  device float*       m  [[buffer(2)]],
                                  device float*       v  [[buffer(3)]],
                                  constant AP&        p  [[buffer(4)]],
                                  uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          const float gi = g[i];
          const float mi = p.b1 * m[i] + (1.0f - p.b1) * gi;
          const float vi = p.b2 * v[i] + (1.0f - p.b2) * gi * gi;
          m[i] = mi; v[i] = vi;
          float t = th[i];
          t -= p.lr * p.wd * t;                              // AdamW: weight decay desacoplado (wd = 0: Adam)
          th[i] = t - p.lr * (mi * p.c1) / (sqrt(vi * p.c2) + p.eps);
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"adam_step_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("adam_step_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
    }

    id<MTLBuffer> bG = mf_buf_of(dev, Gr, n*sizeof(float));
    if (!bG) return 0;
    struct { uint32_t n; float lr, b1, b2, eps, c1, c2, wd; } prm = { (uint32_t)n, lr, b1, b2, eps, c1, c2, wd };

    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:(__bridge id<MTLBuffer>)Th->dev_buf offset:0 atIndex:0];
    [enc setBuffer:bG                                    offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)Mo->dev_buf offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Vo->dev_buf offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof(prm) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    mf_set_pending(Th, cb); mf_set_pending(Mo, cb); mf_set_pending(Vo, cb);
    return 1;
  }
}

// ============================================================================
// Fase C.1 (docs/DISENO-backward-grafo.md §7): conv2d dX sobre buffers, NHWC, N >= 1, sin readback.
//   forward: y[n,oh,ow,co] = Σ x[n, oh*sH - pT + kh, ow*sW - pL + kw, ci] · w[kh,kw,ci,co]
//   dX[n,iy,ix,ci] = Σ_{kh,kw,co} dY[n,oh,ow,co] · w[kh,kw,ci,co]   con oh*sH = iy + pT - kh (entero, en rango)
//   H, W: alto y ancho de X. pads = -1 (todos) => SAME regla TF, igual que conv2d_fwd_buf / conv2d_dw_buf.
// ============================================================================
extern "C" MT_Tensor *mt_conv2d_dx_buf(void *ctx_ptr, MT_Tensor *dY, MT_Tensor *Wt, int H, int W,
                                       int sH, int sW, int pT, int pL, int pB, int pR, int dH, int dW)
{
  @autoreleasepool {
    (void)pB; (void)pR;
    if (!ctx_ptr || !dY || !Wt || dY->ndims != 4 || Wt->ndims != 4 || H <= 0 || W <= 0 || sH <= 0 || sW <= 0) return NULL;
    { MT_Tensor *r_ = mf_mpsg_conv(1, ctx_ptr, dY, Wt, NULL, H, W, 0, 0, sH, sW, pT, pL, pB, pR, 0, dH, dW); if (r_) return r_; }
    if (dH > 1 || dW > 1) return NULL;   // dilatación: solo MPSGraph
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const int N  = (int)dY->dims[0], OH = (int)dY->dims[1], OW = (int)dY->dims[2], Co = (int)dY->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], Ci = (int)Wt->dims[2], Co2 = (int)Wt->dims[3];
    if (Co != Co2 || N <= 0 || OH <= 0 || OW <= 0 || Ci <= 0 || Co <= 0 || KH <= 0 || KW <= 0) return NULL;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
      int nh = (OH - 1)*sH + KH - H; if (nh < 0) nh = 0;
      int nw = (OW - 1)*sW + KW - W; if (nw < 0) nw = 0;
      pT = nh / 2; pL = nw / 2;
    } else if (pT < 0 || pL < 0) return NULL;
    const size_t nX = (size_t)N*H*W*Ci, nD = (size_t)N*OH*OW*Co, nK = (size_t)KH*KW*Ci*Co;
    if (nX > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL; };
        kernel void conv2d_dx_buf(device const float* dy [[buffer(0)]],
                                  device const float* w  [[buffer(1)]],
                                  device float*       dx [[buffer(2)]],
                                  constant P&         p  [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.N) * uint(p.H) * uint(p.W) * uint(p.Ci);
          if (gid >= total) return;
          const int ci = int(gid % uint(p.Ci)); uint t = gid / uint(p.Ci);
          const int ix = int(t % uint(p.W));    t /= uint(p.W);
          const int iy = int(t % uint(p.H));    const int n = int(t / uint(p.H));
          float acc = 0.0f;
          for (int kh = 0; kh < p.KH; ++kh) {
            const int ty = iy + p.pT - kh;
            if (ty < 0 || (ty % p.sH) != 0) continue;
            const int oh = ty / p.sH;
            if (oh >= p.OH) continue;
            for (int kw = 0; kw < p.KW; ++kw) {
              const int tx = ix + p.pL - kw;
              if (tx < 0 || (tx % p.sW) != 0) continue;
              const int ow = tx / p.sW;
              if (ow >= p.OW) continue;
              device const float* g  = dy + ((n * p.OH + oh) * p.OW + ow) * p.Co;
              device const float* wk = w  + ((kh * p.KW + kw) * p.Ci + ci) * p.Co;
              for (int co = 0; co < p.Co; ++co) acc += g[co] * wk[co];
            }
          }
          dx[gid] = acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"conv2d_dx_buf"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("conv2d_dx_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bD = mf_buf_of(dev, dY, nD*sizeof(float));
    id<MTLBuffer> bK = mf_buf_of(dev, Wt, nK*sizeof(float));
    id<MTLBuffer> bX = [dev newBufferWithLength:nX*sizeof(float) options:mf_res_opt(dev)];
    if (!bD || !bK || !bX) return NULL;

    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 4; Y->dims[0] = N; Y->dims[1] = H; Y->dims[2] = W; Y->dims[3] = Ci;
    Y->ctx = ctx_ptr; Y->nbytes = nX*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bX; Y->data = (float*)[bX contents]; Y->storage = MT_STORAGE_DEVICE;

    struct { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL; } prm = { N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bD offset:0 atIndex:0];
    [enc setBuffer:bK offset:0 atIndex:1];
    [enc setBuffer:bX offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nX, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Fase C.2 (docs/DISENO-backward-grafo.md §7): reducciones del backward sobre buffers, NHWC, N >= 1.
// ============================================================================

// Suma por canal (último eje): X [..., C] -> [C]. Gradiente de bias (conv, deconv) y de beta.
// Un threadgroup de 256 por canal; cada hilo recorre filas con paso 256.
extern "C" MT_Tensor *mt_reduce_ch_buf(void *ctx_ptr, MT_Tensor *X)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    const size_t C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || n > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        constant uint TG = 256;
        kernel void reduce_ch(device const float* x [[buffer(0)]],
                              device float*       y [[buffer(1)]],
                              constant uint&      R [[buffer(2)]],
                              constant uint&      C [[buffer(3)]],
                              uint c   [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]])
        {
          threadgroup float sh[TG];
          float s = 0.0f;
          for (uint r = tid; r < R; r += TG) s += x[(size_t)r * C + c];
          sh[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = TG/2; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid+o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          if (tid == 0) y[c] = sh[0];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"reduce_ch"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps || ps.maxTotalThreadsPerThreadgroup < 256) {
        MLDBG("reduce_ch: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "tg<256");
        ps = nil; return NULL;
      }
    }

    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    id<MTLBuffer> bY = [dev newBufferWithLength:C*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bY) return NULL;
    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = 1; Y->dims[0] = (int64_t)C;
    Y->ctx = ctx_ptr; Y->nbytes = C*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    uint32_t R32 = (uint32_t)(n / C), C32 = (uint32_t)C;
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&R32 length:sizeof(R32) atIndex:2];
    [enc setBytes:&C32 length:sizeof(C32) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// Backward de InstanceNorm (varianza sesgada, igual que in_stats):
//   x̂ = (x-μ)·inv,  inv = 1/sqrt(var+eps)   por (n,c) sobre H·W
//   s1 = Σ dy,  s2 = Σ dy·x̂                 por (n,c)
//   dx = γ·inv·(dy - s1/M - x̂·s2/M);  dγ[c] = Σ_n s2;  dβ[c] = Σ_n s1
// G (gamma [C]) puede ser NULL => γ = 1. Devuelve 1 y deja dX, dG, dB (METAL, pendientes); 0 si no aplica.
extern "C" int mt_instance_norm_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *G, MT_Tensor *Ym, float eps,
                                        MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !dY || X->ndims != 4 || dY->ndims != 4 || !dX_out || !dG_out || !dB_out) return 0;
    for (int k = 0; k < 4; ++k) if (X->dims[k] != dY->dims[k]) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    const uint32_t N = (uint32_t)X->dims[0], H = (uint32_t)X->dims[1], W = (uint32_t)X->dims[2], C = (uint32_t)X->dims[3];
    if (!N || !H || !W || !C) return 0;
    const size_t n = (size_t)N*H*W*C;
    if (n > 0xFFFFFFFFu) return 0;
    if (Ym) { if (Ym->ndims != 4) return 0; for (int k = 0; k < 4; ++k) if (Ym->dims[k] != X->dims[k]) return 0; }
    if (G) { size_t ng = 1; for (int k = 0; k < G->ndims; ++k) ng *= (size_t)G->dims[k]; if (ng != C) return 0; }
    if (mf_mpsg_in_bwd(ctx_ptr, X, dY, G, Ym, eps, dX_out, dG_out, dB_out)) return 1;   // MPSGraph (macOS 12+)

    static id<MTLComputePipelineState> psS = nil, psD = nil, psP = nil;
    if (psS && psS.device != dev) { psS = nil; psD = nil; psP = nil; }   // otra GPU: recompilar
    if (!psS) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C; float eps; uint has_g; uint has_m; };   // has_m: dy efectivo = dy·[y>0] (ReLU fusionada)
        constant uint TG = 256;
        // in_bwd_stats: lectura contigua (mismo esquema que in_stats). st[4*nc] = (mean, inv, s1 = Σg, s2 = Σg·x̂).
        kernel void in_bwd_stats(device const float* x  [[buffer(0)]],
                                 device const float* dy [[buffer(1)]],
                                 device float*       st [[buffer(2)]],
                                 constant P&         p  [[buffer(3)]],
                                 device const float* ym [[buffer(4)]],
                                 uint gid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint ntg [[threads_per_threadgroup]])
        {
          threadgroup float sa[1024];
          threadgroup float sb[1024];
          const uint CB = (p.C + 31) / 32, M = p.H * p.W, R = ntg >> 5, rl = tid >> 5;
          const uint n = gid / CB, c = (gid % CB) * 32 + (tid & 31);
          const bool ok = c < p.C;
          const size_t off = (size_t)n * M * p.C + c;
          device const float* bx = x + off;
          device const float* bd = dy + off;
          device const float* bm = ym + off;
          float s = 0.0f;
          if (ok) for (uint k = rl; k < M; k += R) s += bx[(size_t)k * p.C];
          sa[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = R/2; o > 0; o >>= 1) { if (rl < o) sa[tid] += sa[tid + o*32]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          const float mean = sa[tid & 31] / (float)M;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float v = 0.0f;
          if (ok) for (uint k = rl; k < M; k += R) { float d = bx[(size_t)k * p.C] - mean; v += d*d; }
          sa[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = R/2; o > 0; o >>= 1) { if (rl < o) sa[tid] += sa[tid + o*32]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          const float inv = rsqrt(sa[tid & 31] / (float)M + p.eps);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float a = 0.0f, b = 0.0f;
          if (ok) for (uint k = rl; k < M; k += R) {
            const float g = (p.has_m && bm[(size_t)k * p.C] <= 0.0f) ? 0.0f : bd[(size_t)k * p.C];
            a += g; b += g * (bx[(size_t)k * p.C] - mean) * inv;
          }
          sa[tid] = a; sb[tid] = b; threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = R/2; o > 0; o >>= 1) {
            if (rl < o) { sa[tid] += sa[tid + o*32]; sb[tid] += sb[tid + o*32]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (rl == 0 && ok) { const uint nc = n * p.C + c; st[4*nc] = mean; st[4*nc+1] = inv; st[4*nc+2] = sa[tid]; st[4*nc+3] = sb[tid]; }
        }
        kernel void in_bwd_dx(device const float* x  [[buffer(0)]],
                              device const float* dy [[buffer(1)]],
                              device const float* st [[buffer(2)]],
                              device const float* g  [[buffer(3)]],
                              device float*       dx [[buffer(4)]],
                              constant P&         p  [[buffer(5)]],
                              device const float* ym [[buffer(6)]],
                              uint i [[thread_position_in_grid]])
        {
          const uint total = p.N * p.H * p.W * p.C;
          if (i >= total) return;
          const uint c = i % p.C, n = i / (p.H * p.W * p.C), nc = n * p.C + c;
          const float M = (float)(p.H * p.W);
          const float mean = st[4*nc], inv = st[4*nc+1], s1 = st[4*nc+2], s2 = st[4*nc+3];
          const float gm = p.has_g ? g[c] : 1.0f;
          const float xh = (x[i] - mean) * inv;
          const float gv = (p.has_m && ym[i] <= 0.0f) ? 0.0f : dy[i];
          dx[i] = gm * inv * (gv - s1 / M - xh * s2 / M);
        }
        kernel void in_bwd_param(device const float* st [[buffer(0)]],
                                 device float*       dg [[buffer(1)]],
                                 device float*       db [[buffer(2)]],
                                 constant P&         p  [[buffer(3)]],
                                 uint c [[thread_position_in_grid]])
        {
          if (c >= p.C) return;
          float a = 0.0f, b = 0.0f;
          for (uint n = 0; n < p.N; ++n) { const uint nc = n * p.C + c; a += st[4*nc+3]; b += st[4*nc+2]; }
          dg[c] = a; db[c] = b;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fS = lib ? [lib newFunctionWithName:@"in_bwd_stats"] : nil;
      id<MTLFunction> fD = lib ? [lib newFunctionWithName:@"in_bwd_dx"]    : nil;
      id<MTLFunction> fP = lib ? [lib newFunctionWithName:@"in_bwd_param"] : nil;
      psS = fS ? [dev newComputePipelineStateWithFunction:fS error:&err] : nil;
      psD = fD ? [dev newComputePipelineStateWithFunction:fD error:&err] : nil;
      psP = fP ? [dev newComputePipelineStateWithFunction:fP error:&err] : nil;
      if (!psS || !psD || !psP || psS.maxTotalThreadsPerThreadgroup < 256) {
        MLDBG("instance_norm_bwd_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "tg<256");
        psS = nil; psD = nil; psP = nil; return 0;
      }
    }

    id<MTLBuffer> bX = mf_buf_of(dev, X,  n*sizeof(float));
    id<MTLBuffer> bD = mf_buf_of(dev, dY, n*sizeof(float));
    id<MTLBuffer> bG = G ? mf_buf_of(dev, G, C*sizeof(float))
                         : [dev newBufferWithLength:sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bM  = Ym ? mf_buf_of(dev, Ym, n*sizeof(float)) : bD;     // sin máscara: cualquier buffer válido (no se lee)
    id<MTLBuffer> bS  = [dev newBufferWithLength:(size_t)N*C*4*sizeof(float) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bDX = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bDG = [dev newBufferWithLength:C*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bDB = [dev newBufferWithLength:C*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bD || !bG || !bM || !bS || !bDX || !bDG || !bDB) return 0;

    MT_Tensor *tX = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    MT_Tensor *tG = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    MT_Tensor *tB = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!tX || !tG || !tB) { free(tX); free(tG); free(tB); return 0; }
    tX->ndims = 4; for (int k = 0; k < 4; ++k) tX->dims[k] = X->dims[k];
    tX->ctx = ctx_ptr; tX->nbytes = n*sizeof(float);
    tX->dev_buf = (__bridge_retained void*)bDX; tX->data = (float*)[bDX contents]; tX->storage = MT_STORAGE_DEVICE;
    tG->ndims = 1; tG->dims[0] = C; tG->ctx = ctx_ptr; tG->nbytes = C*sizeof(float);
    tG->dev_buf = (__bridge_retained void*)bDG; tG->data = (float*)[bDG contents]; tG->storage = MT_STORAGE_DEVICE;
    tB->ndims = 1; tB->dims[0] = C; tB->ctx = ctx_ptr; tB->nbytes = C*sizeof(float);
    tB->dev_buf = (__bridge_retained void*)bDB; tB->data = (float*)[bDB contents]; tB->storage = MT_STORAGE_DEVICE;

    struct { uint32_t N, H, W, C; float eps; uint32_t has_g; uint32_t has_m; } prm = { N, H, W, C, eps, (uint32_t)(G ? 1 : 0), (uint32_t)(Ym ? 1 : 0) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
    [e1 setComputePipelineState:psS];
    [e1 setBuffer:bX offset:0 atIndex:0]; [e1 setBuffer:bD offset:0 atIndex:1];
    [e1 setBuffer:bS offset:0 atIndex:2]; [e1 setBytes:&prm length:sizeof(prm) atIndex:3]; [e1 setBuffer:bM offset:0 atIndex:4];
    NSUInteger tgs = 1024; while (tgs > psS.maxTotalThreadsPerThreadgroup) tgs >>= 1;   // potencia de 2, >= 256
    [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)N*((C + 31)/32), 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
    [e1 endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
    [e2 setComputePipelineState:psD];
    [e2 setBuffer:bX offset:0 atIndex:0]; [e2 setBuffer:bD offset:0 atIndex:1];
    [e2 setBuffer:bS offset:0 atIndex:2]; [e2 setBuffer:bG offset:0 atIndex:3];
    [e2 setBuffer:bDX offset:0 atIndex:4]; [e2 setBytes:&prm length:sizeof(prm) atIndex:5]; [e2 setBuffer:bM offset:0 atIndex:6];
    const NSUInteger tg = MIN((NSUInteger)256, psD.maxTotalThreadsPerThreadgroup);
    [e2 dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e2 endEncoding];
    id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoder];
    [e3 setComputePipelineState:psP];
    [e3 setBuffer:bS offset:0 atIndex:0]; [e3 setBuffer:bDG offset:0 atIndex:1];
    [e3 setBuffer:bDB offset:0 atIndex:2]; [e3 setBytes:&prm length:sizeof(prm) atIndex:3];
    const NSUInteger tgp = MIN((NSUInteger)256, psP.maxTotalThreadsPerThreadgroup);
    [e3 dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgp, 1, 1)];
    [e3 endEncoding];
    mf_op_done(cb);
    tX->pending = (__bridge_retained void*)cb;
    tG->pending = (__bridge_retained void*)cb;
    tB->pending = (__bridge_retained void*)cb;
    *dX_out = tX; *dG_out = tG; *dB_out = tB;
    return 1;
  }
}

// ============================================================================
// Fase C.3 (docs/DISENO-backward-grafo.md §7): split de concat y backward de la deconv, sobre buffers.
// ============================================================================

// Corte por canales: Y[..., k] = X[..., c0 + k], k < Cs.   (backward de ConcatCh)
extern "C" MT_Tensor *mt_slice_ch_buf(void *ctx_ptr, MT_Tensor *X, int c0, int Cs)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1 || c0 < 0 || Cs <= 0) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const size_t C = (size_t)X->dims[X->ndims - 1];
    if ((size_t)(c0 + Cs) > C) return NULL;
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    const size_t R = n / C, nY = R * (size_t)Cs;
    if (!nY || n > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint nY, C, c0, Cs; };
        kernel void slice_ch(device const float* x [[buffer(0)]],
                             device float*       y [[buffer(1)]],
                             constant P&         p [[buffer(2)]],
                             uint i [[thread_position_in_grid]])
        {
          if (i >= p.nY) return;
          const uint r = i / p.Cs, k = i % p.Cs;
          y[i] = x[r * p.C + p.c0 + k];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"slice_ch"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("slice_ch: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    id<MTLBuffer> bY = [dev newBufferWithLength:nY*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bY) return NULL;
    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = X->ndims; for (int k = 0; k < X->ndims; ++k) Y->dims[k] = X->dims[k];
    Y->dims[X->ndims - 1] = Cs;
    Y->ctx = ctx_ptr; Y->nbytes = nY*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct { uint32_t nY, C, c0, Cs; } prm = { (uint32_t)nY, (uint32_t)C, (uint32_t)c0, (uint32_t)Cs };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bY offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nY, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Pooling 2D (max / average) sobre buffers, NHWC, N >= 1. Padding con (pT, pL) explícitos (el llamador
// aplica la regla TF de SAME); las posiciones de relleno no participan del max, y en el average cuentan
// solo si incl = 1 (estilo PyTorch count_include_pad; Keras/TF: 0).
//   dY == NULL: forward  -> Y [N,OH,OW,C]
//   dY != NULL: backward -> dX [N,H,W,C], por gather (cada x junta lo de las ventanas que lo cubren; sin
//               atómicos). En max el gradiente va al primer máximo de la ventana (orden fila a fila).
// mode: 0 = max, 1 = average.
// ============================================================================
extern "C" MT_Tensor *mt_pool2d_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, int mode,
                                    int kh, int kw, int sh, int sw, int pT, int pL, int OH, int OW, int incl)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims != 4) return NULL;
    if (kh < 1 || kw < 1 || sh < 1 || sw < 1 || OH < 1 || OW < 1 || (mode != 0 && mode != 1)) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t N = (uint32_t)X->dims[0], H = (uint32_t)X->dims[1], W = (uint32_t)X->dims[2], C = (uint32_t)X->dims[3];
    const size_t nX = (size_t)N*H*W*C, nY = (size_t)N*OH*OW*C;
    if (!nX || !nY || nX > 0xFFFFFFFFu || nY > 0xFFFFFFFFu) return NULL;
    if (dY && (dY->ndims != 4 || dY->dims[0] != N || dY->dims[1] != OH || dY->dims[2] != OW || dY->dims[3] != C)) return NULL;

    static id<MTLComputePipelineState> psF = nil, psBmax = nil, psBavg = nil;
    if (psF && psF.device != dev) { psF = nil; psBmax = nil; psBavg = nil; }   // otra GPU: recompilar
    if (!psF) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C, OH, OW; uint kh, kw, sh, sw; int pT, pL; uint mode, incl; };

        kernel void pool_fwd(device const float* x [[buffer(0)]],
                             device float*       y [[buffer(1)]],
                             constant P&         p [[buffer(2)]],
                             uint i [[thread_position_in_grid]])
        {
          const uint nY = p.N * p.OH * p.OW * p.C;
          if (i >= nY) return;
          const uint c = i % p.C; uint r = i / p.C;
          const uint ow = r % p.OW; r /= p.OW;
          const uint oh = r % p.OH; const uint n = r / p.OH;
          const int h0 = int(oh * p.sh) - p.pT, w0 = int(ow * p.sw) - p.pL;
          float acc = (p.mode == 0) ? -INFINITY : 0.0f; uint cnt = 0;
          for (uint ky = 0; ky < p.kh; ++ky) { const int h = h0 + int(ky); if (h < 0 || h >= int(p.H)) continue;
            for (uint kx = 0; kx < p.kw; ++kx) { const int w = w0 + int(kx); if (w < 0 || w >= int(p.W)) continue;
              const float v = x[((n * p.H + uint(h)) * p.W + uint(w)) * p.C + c];
              if (p.mode == 0) acc = max(acc, v); else acc += v;
              ++cnt;
            }
          }
          if (p.mode == 1) acc /= float(p.incl ? p.kh * p.kw : max(cnt, 1u));
          if (p.mode == 0 && cnt == 0) acc = 0.0f;
          y[i] = acc;
        }

        // rango de ventanas (oh) que cubren la fila h: oh*sh - pT <= h <= oh*sh - pT + kh - 1
        inline void cover(int h, int pT, uint kh, uint sh, uint OH, thread int& lo, thread int& hi) {
          const int a = h + pT - int(kh) + 1;
          lo = a <= 0 ? 0 : (a + int(sh) - 1) / int(sh);
          hi = min(int(OH) - 1, (h + pT) / int(sh));
        }

        kernel void pool_bwd_max(device const float* x  [[buffer(0)]],
                                 device const float* dy [[buffer(1)]],
                                 device float*       dx [[buffer(2)]],
                                 constant P&         p  [[buffer(3)]],
                                 uint i [[thread_position_in_grid]])
        {
          const uint nX = p.N * p.H * p.W * p.C;
          if (i >= nX) return;
          const uint c = i % p.C; uint r = i / p.C;
          const int w = int(r % p.W); r /= p.W;
          const int h = int(r % p.H); const uint n = r / p.H;
          int ohl, ohh, owl, owh;
          cover(h, p.pT, p.kh, p.sh, p.OH, ohl, ohh);
          cover(w, p.pL, p.kw, p.sw, p.OW, owl, owh);
          float g = 0.0f;
          for (int oh = ohl; oh <= ohh; ++oh) { for (int ow = owl; ow <= owh; ++ow) {
            // primer máximo de la ventana (oh, ow)
            const int h0 = oh * int(p.sh) - p.pT, w0 = ow * int(p.sw) - p.pL;
            float best = -INFINITY; int bh = -1, bw = -1;
            for (uint ky = 0; ky < p.kh; ++ky) { const int hh = h0 + int(ky); if (hh < 0 || hh >= int(p.H)) continue;
              for (uint kx = 0; kx < p.kw; ++kx) { const int ww = w0 + int(kx); if (ww < 0 || ww >= int(p.W)) continue;
                const float v = x[((n * p.H + uint(hh)) * p.W + uint(ww)) * p.C + c];
                if (v > best) { best = v; bh = hh; bw = ww; }
              }
            }
            if (bh == h && bw == w) g += dy[((n * p.OH + uint(oh)) * p.OW + uint(ow)) * p.C + c];
          } }
          dx[i] = g;
        }

        kernel void pool_bwd_avg(device const float* dy [[buffer(0)]],
                                 device float*       dx [[buffer(1)]],
                                 constant P&         p  [[buffer(2)]],
                                 uint i [[thread_position_in_grid]])
        {
          const uint nX = p.N * p.H * p.W * p.C;
          if (i >= nX) return;
          const uint c = i % p.C; uint r = i / p.C;
          const int w = int(r % p.W); r /= p.W;
          const int h = int(r % p.H); const uint n = r / p.H;
          int ohl, ohh, owl, owh;
          cover(h, p.pT, p.kh, p.sh, p.OH, ohl, ohh);
          cover(w, p.pL, p.kw, p.sw, p.OW, owl, owh);
          float g = 0.0f;
          for (int oh = ohl; oh <= ohh; ++oh) {
            const int h0 = oh * int(p.sh) - p.pT;
            const int ch = min(h0 + int(p.kh), int(p.H)) - max(h0, 0);
            for (int ow = owl; ow <= owh; ++ow) {
              const int w0 = ow * int(p.sw) - p.pL;
              const int cw = min(w0 + int(p.kw), int(p.W)) - max(w0, 0);
              const float cnt = p.incl ? float(p.kh * p.kw) : float(max(ch * cw, 1));
              g += dy[((n * p.OH + uint(oh)) * p.OW + uint(ow)) * p.C + c] / cnt;
            }
          }
          dx[i] = g;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      if (!lib) { MLDBG("pool2d: compile err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
      id<MTLFunction> f0 = [lib newFunctionWithName:@"pool_fwd"];
      id<MTLFunction> f1 = [lib newFunctionWithName:@"pool_bwd_max"];
      id<MTLFunction> f2 = [lib newFunctionWithName:@"pool_bwd_avg"];
      psBmax = f1 ? [dev newComputePipelineStateWithFunction:f1 error:&err] : nil;
      psBavg = f2 ? [dev newComputePipelineStateWithFunction:f2 error:&err] : nil;
      psF    = f0 ? [dev newComputePipelineStateWithFunction:f0 error:&err] : nil;
      if (!psF || !psBmax || !psBavg) { psF = nil; MLDBG("pool2d: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }

    const size_t nOut = dY ? nX : nY;
    id<MTLBuffer> bX  = mf_buf_of(dev, X, nX*sizeof(float));
    id<MTLBuffer> bDY = dY ? mf_buf_of(dev, dY, nY*sizeof(float)) : nil;
    id<MTLBuffer> bO  = [dev newBufferWithLength:nOut*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bO || (dY && !bDY)) return NULL;
    MT_Tensor *O = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!O) return NULL;
    O->ndims = 4; O->dims[0] = N; O->dims[3] = C;
    O->dims[1] = dY ? H : (uint32_t)OH; O->dims[2] = dY ? W : (uint32_t)OW;
    O->ctx = ctx_ptr; O->nbytes = nOut*sizeof(float);
    O->dev_buf = (__bridge_retained void*)bO; O->data = (float*)[bO contents]; O->storage = MT_STORAGE_DEVICE;

    struct { uint32_t N, H, W, C, OH, OW, kh, kw, sh, sw; int32_t pT, pL; uint32_t mode, incl; } prm =
      { N, H, W, C, (uint32_t)OH, (uint32_t)OW, (uint32_t)kh, (uint32_t)kw, (uint32_t)sh, (uint32_t)sw, pT, pL,
        (uint32_t)mode, (uint32_t)(incl ? 1 : 0) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> ps;
    if (!dY) {
      ps = psF;
      [enc setComputePipelineState:ps];
      [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bO offset:0 atIndex:1];
      [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    } else if (mode == 0) {
      ps = psBmax;
      [enc setComputePipelineState:ps];
      [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bDY offset:0 atIndex:1]; [enc setBuffer:bO offset:0 atIndex:2];
      [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    } else {
      ps = psBavg;
      [enc setComputePipelineState:ps];
      [enc setBuffer:bDY offset:0 atIndex:0]; [enc setBuffer:bO offset:0 atIndex:1];
      [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    }
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(nOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    O->pending = (__bridge_retained void*)cb;
    return O;
  }
}

// ============================================================================
// Softmax por el último eje (canales) y entropía cruzada fusionada, sobre buffers. Un hilo por fila
// (R = numel / K filas de K clases).
// ============================================================================
static id<MTLComputePipelineState> g_ps_smax_f = nil, g_ps_smax_b = nil, g_ps_smax_ce = nil;

static int mf_softmax_pipelines(id<MTLDevice> dev)
{
  if (g_ps_smax_f && g_ps_smax_f.device != dev) { g_ps_smax_f = nil; g_ps_smax_b = nil; g_ps_smax_ce = nil; }   // otra GPU
  if (g_ps_smax_f) return 1;
  static const char *src = R"MSL(
    #include <metal_stdlib>
    using namespace metal;
    struct P { uint R, K, sparse; float inv_den; uint has_m; };

    kernel void smax_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant P& p [[buffer(2)]], uint r [[thread_position_in_grid]])
    {
      if (r >= p.R) return;
      device const float* xr = x + r * p.K; device float* yr = y + r * p.K;
      float m = -INFINITY; for (uint k = 0; k < p.K; ++k) m = max(m, xr[k]);
      float s = 0.0f;      for (uint k = 0; k < p.K; ++k) { const float e = exp(xr[k] - m); yr[k] = e; s += e; }
      const float is = 1.0f / s; for (uint k = 0; k < p.K; ++k) yr[k] *= is;
    }

    // dX = Y ⊙ (G - Σ_k G·Y)
    kernel void smax_bwd(device const float* y [[buffer(0)]], device const float* g [[buffer(1)]],
                         device float* dx [[buffer(2)]], constant P& p [[buffer(3)]],
                         uint r [[thread_position_in_grid]])
    {
      if (r >= p.R) return;
      const uint o = r * p.K;
      float d = 0.0f; for (uint k = 0; k < p.K; ++k) d += g[o + k] * y[o + k];
      for (uint k = 0; k < p.K; ++k) dx[o + k] = y[o + k] * (g[o + k] - d);
    }

    // logits z [R,K]; etiqueta t: sparse [R] (índice de clase) o densa [R,K]; máscara m [R] opcional.
    //   CE_r = Σ_k t_k (lse - z_k)          (sparse: lse - z_label)
    //   dz   = m · (softmax(z)·Σt - t) · inv_den
    //   part[2r] = m·CE_r ; part[2r+1] = m·[argmax z == clase]
    kernel void smax_ce(device const float* z [[buffer(0)]], device const float* t [[buffer(1)]],
                        device const float* msk [[buffer(2)]], device float* dz [[buffer(3)]],
                        device float* part [[buffer(4)]], constant P& p [[buffer(5)]],
                        uint r [[thread_position_in_grid]])
    {
      if (r >= p.R) return;
      const uint o = r * p.K;
      const float w = p.has_m ? msk[r] : 1.0f;
      float m = -INFINITY; uint am = 0;
      for (uint k = 0; k < p.K; ++k) { const float v = z[o + k]; if (v > m) { m = v; am = k; } }
      float s = 0.0f; for (uint k = 0; k < p.K; ++k) s += exp(z[o + k] - m);
      const float lse = m + log(s), is = 1.0f / s;
      float ce = 0.0f, st = 0.0f; uint cls = 0;
      if (p.sparse) {
        cls = uint(max(t[r], 0.0f) + 0.5f); if (cls >= p.K) cls = p.K - 1;
        ce = lse - z[o + cls]; st = 1.0f;
      } else {
        float tb = -INFINITY;
        for (uint k = 0; k < p.K; ++k) { const float tk = t[o + k]; ce += tk * (lse - z[o + k]); st += tk; if (tk > tb) { tb = tk; cls = k; } }
      }
      const float sc = w * p.inv_den;
      for (uint k = 0; k < p.K; ++k) {
        const float pk = exp(z[o + k] - m) * is;
        const float tk = p.sparse ? (k == cls ? 1.0f : 0.0f) : t[o + k];
        dz[o + k] = sc * (pk * st - tk);
      }
      part[2 * r]     = w * ce;
      part[2 * r + 1] = (am == cls) ? w : 0.0f;
    }
  )MSL";
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
  if (!lib) { MLDBG("softmax: compile err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
  id<MTLFunction> f0 = [lib newFunctionWithName:@"smax_fwd"], f1 = [lib newFunctionWithName:@"smax_bwd"],
                  f2 = [lib newFunctionWithName:@"smax_ce"];
  id<MTLComputePipelineState> a = f0 ? [dev newComputePipelineStateWithFunction:f0 error:&err] : nil;
  id<MTLComputePipelineState> b = f1 ? [dev newComputePipelineStateWithFunction:f1 error:&err] : nil;
  id<MTLComputePipelineState> c = f2 ? [dev newComputePipelineStateWithFunction:f2 error:&err] : nil;
  if (!a || !b || !c) { MLDBG("softmax: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
  g_ps_smax_b = b; g_ps_smax_ce = c; g_ps_smax_f = a;
  return 1;
}

static MT_Tensor *mf_new_metal_tensor(void *ctx_ptr, id<MTLDevice> dev, int nd, const int64_t *dims)
{
  size_t n = 1; for (int k = 0; k < nd; ++k) n *= (size_t)dims[k];
  id<MTLBuffer> b = [dev newBufferWithLength:(n ? n : 1)*sizeof(float) options:mf_res_opt(dev)];
  if (!b) return NULL;
  MT_Tensor *T = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
  if (!T) return NULL;
  T->ndims = nd; for (int k = 0; k < nd; ++k) T->dims[k] = dims[k];
  T->ctx = ctx_ptr; T->nbytes = n*sizeof(float);
  T->dev_buf = (__bridge_retained void*)b; T->data = (float*)[b contents]; T->storage = MT_STORAGE_DEVICE;
  return T;
}

// G == NULL: Y = softmax(X).  G != NULL: X es Y (salida del forward) y devuelve dX = Y ⊙ (G - Σ G·Y).
extern "C" MT_Tensor *mt_softmax_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q || !mf_softmax_pipelines(dev)) return NULL;
    const uint32_t K = (uint32_t)X->dims[X->ndims - 1];
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    if (!K || !n || n > 0xFFFFFFFFu) return NULL;
    const uint32_t R = (uint32_t)(n / K);
    if (G) { size_t ng = 1; for (int k = 0; k < G->ndims; ++k) ng *= (size_t)G->dims[k]; if (ng != n) return NULL; }
    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    id<MTLBuffer> bG = G ? mf_buf_of(dev, G, n*sizeof(float)) : nil;
    MT_Tensor *O = mf_new_metal_tensor(ctx_ptr, dev, X->ndims, X->dims);
    if (!bX || (G && !bG) || !O) return NULL;
    struct { uint32_t R, K, sparse; float inv_den; uint32_t has_m; } prm = { R, K, 0, 0.0f, 0 };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> ps = G ? g_ps_smax_b : g_ps_smax_f;
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    if (G) { [enc setBuffer:bG offset:0 atIndex:1]; [enc setBuffer:(__bridge id<MTLBuffer>)O->dev_buf offset:0 atIndex:2];
             [enc setBytes:&prm length:sizeof(prm) atIndex:3]; }
    else   { [enc setBuffer:(__bridge id<MTLBuffer>)O->dev_buf offset:0 atIndex:1]; [enc setBytes:&prm length:sizeof(prm) atIndex:2]; }
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    O->pending = (__bridge_retained void*)cb;
    return O;
  }
}

// Entropía cruzada sobre logits Z [..., K]. T: sparse [..., 1] (clase) o densa [..., K]. M [..., 1] o NULL.
// Deja *dZ_out [..., K] y *part_out [R, 2] (m·CE, m·acierto por fila). Devuelve 1, o 0 si no aplica.
extern "C" int mt_softmax_ce_buf(void *ctx_ptr, MT_Tensor *Z, MT_Tensor *T, MT_Tensor *M, int sparse, float inv_den,
                                 MT_Tensor **dZ_out, MT_Tensor **part_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !Z || !T || Z->ndims < 1) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q || !mf_softmax_pipelines(dev)) return 0;
    const uint32_t K = (uint32_t)Z->dims[Z->ndims - 1];
    size_t n = 1; for (int k = 0; k < Z->ndims; ++k) n *= (size_t)Z->dims[k];
    if (!K || !n || n > 0xFFFFFFFFu) return 0;
    const uint32_t R = (uint32_t)(n / K);
    size_t nt = 1; for (int k = 0; k < T->ndims; ++k) nt *= (size_t)T->dims[k];
    if (nt != (sparse ? (size_t)R : n)) return 0;
    if (M) { size_t nm = 1; for (int k = 0; k < M->ndims; ++k) nm *= (size_t)M->dims[k]; if (nm != R) return 0; }
    id<MTLBuffer> bZ = mf_buf_of(dev, Z, n*sizeof(float));
    id<MTLBuffer> bT = mf_buf_of(dev, T, nt*sizeof(float));
    id<MTLBuffer> bM = M ? mf_buf_of(dev, M, (size_t)R*sizeof(float)) : bT;   // sin máscara: buffer cualquiera (no se lee)
    MT_Tensor *dZ = mf_new_metal_tensor(ctx_ptr, dev, Z->ndims, Z->dims);
    int64_t pd[2] = { R, 2 };
    MT_Tensor *Pt = mf_new_metal_tensor(ctx_ptr, dev, 2, pd);
    if (!bZ || !bT || !bM || !dZ || !Pt) return 0;
    struct { uint32_t R, K, sparse; float inv_den; uint32_t has_m; } prm = { R, K, (uint32_t)(sparse ? 1 : 0), inv_den, (uint32_t)(M ? 1 : 0) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_ps_smax_ce];
    [enc setBuffer:bZ offset:0 atIndex:0]; [enc setBuffer:bT offset:0 atIndex:1]; [enc setBuffer:bM offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dZ->dev_buf offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)Pt->dev_buf offset:0 atIndex:4];
    [enc setBytes:&prm length:sizeof(prm) atIndex:5];
    const NSUInteger tg = MIN((NSUInteger)256, g_ps_smax_ce.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    dZ->pending = (__bridge_retained void*)cb;
    Pt->pending = (void*)CFRetain((CFTypeRef)dZ->pending);
    *dZ_out = dZ; *part_out = Pt;
    return 1;
  }
}

// ============================================================================
// Dropout invertido sobre buffers: y = x · keep / (1-p), keep = [u(i, seed) >= p], u por hash PCG.
// La máscara no se guarda: el backward aplica la misma operación a dY con la misma semilla.
// Mismo hash que AI::Telar::Backward::dropout_keep (referencia en host).
// ============================================================================
extern "C" MT_Tensor *mt_dropout_buf(void *ctx_ptr, MT_Tensor *X, float p, uint32_t seed)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1 || !(p >= 0.0f && p < 1.0f)) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    if (!n || n > 0xFFFFFFFFu) return NULL;

    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint n, seed; float p, scale; };
        inline uint pcg(uint v) {
          const uint st = v * 747796405u + 2891336453u;
          const uint w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
          return (w >> 22u) ^ w;
        }
        kernel void dropout(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                            constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          const float u = float(pcg(i ^ pcg(p.seed)) >> 8) * (1.0f / 16777216.0f);
          y[i] = (u >= p.p) ? x[i] * p.scale : 0.0f;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"dropout"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("dropout: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }
    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    MT_Tensor *Y = mf_new_metal_tensor(ctx_ptr, dev, X->ndims, X->dims);
    if (!bX || !Y) return NULL;
    struct { uint32_t n, seed; float p, scale; } prm = { (uint32_t)n, seed, p, 1.0f / (1.0f - p) };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y->dev_buf offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Afín por canal: y = x · s[c] + b[c]  (BatchNorm en inferencia con las medias móviles)
// ============================================================================
extern "C" MT_Tensor *mt_affine_ch_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *S, MT_Tensor *Bv)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !S || !Bv || X->ndims < 1) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    const uint32_t C = (uint32_t)X->dims[X->ndims - 1];
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    size_t ns = 1; for (int k = 0; k < S->ndims; ++k) ns *= (size_t)S->dims[k];
    size_t nb = 1; for (int k = 0; k < Bv->ndims; ++k) nb *= (size_t)Bv->dims[k];
    if (!C || !n || n > 0xFFFFFFFFu || ns != C || nb != C) return NULL;
    static id<MTLComputePipelineState> ps = nil;
    if (ps && ps.device != dev) ps = nil;   // compilado para otra GPU: recompilar
    if (!ps) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint n, C; };
        kernel void affine_ch(device const float* x [[buffer(0)]], device const float* s [[buffer(1)]],
                              device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
                              constant P& p [[buffer(4)]], uint i [[thread_position_in_grid]])
        {
          if (i >= p.n) return;
          const uint c = i % p.C;
          y[i] = x[i] * s[c] + b[c];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"affine_ch"] : nil;
      ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!ps) { MLDBG("affine_ch: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
    }
    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    id<MTLBuffer> bS = mf_buf_of(dev, S, C*sizeof(float));
    id<MTLBuffer> bB = mf_buf_of(dev, Bv, C*sizeof(float));
    MT_Tensor *Y = mf_new_metal_tensor(ctx_ptr, dev, X->ndims, X->dims);
    if (!bX || !bS || !bB || !Y) return NULL;
    struct { uint32_t n, C; } prm = { (uint32_t)n, C };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bS offset:0 atIndex:1]; [enc setBuffer:bB offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)Y->dev_buf offset:0 atIndex:3];
    [enc setBytes:&prm length:sizeof(prm) atIndex:4];
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// BatchNorm y reducciones por canal con reducción paralela sobre R = numel/C filas (NHWC).
//   A (bn_partial): grupos de 32 canales x 8 carriles, cada grupo cubre BN_RPG filas -> parciales [G][C][2]
//      mode 0: Σ(x - shift), Σ(x - shift)²   (shift = x de la fila 0: varianza estable)
//      mode 1: Σg, Σg·x̂   con g = dY (·[y>0] si ReLU fusionada), x̂ = (x - mean)·invstd
//      mode 2: Σx   (reduce_channels)
//   B (bn_final): por canal, junta las G parciales
//      mode 0: stats [3C] = media, varianza (sesgada), invstd     mode 1: dgamma, dbeta     mode 2: suma
//   C (bn_norm): y = (x - media)·invstd·gamma + beta  (ReLU opcional)
//   D (bn_dx):   dx = gamma·invstd·(g - dbeta/R - x̂·dgamma/R)
// ============================================================================
#define BN_RPG 256u
static id<MTLComputePipelineState> g_ps_bnA = nil, g_ps_bnB = nil, g_ps_bnC = nil, g_ps_bnD = nil;

static int mf_bn_pipelines(id<MTLDevice> dev)
{
  if (g_ps_bnA && g_ps_bnA.device != dev) { g_ps_bnA = nil; g_ps_bnB = nil; g_ps_bnC = nil; g_ps_bnD = nil; }   // otra GPU
  if (g_ps_bnA) return 1;
  static const char *src = R"MSL(
    #include <metal_stdlib>
    using namespace metal;
    struct P { uint R, C, G, rpg, mode, relu; float eps; };

    kernel void bn_partial(device const float* x    [[buffer(0)]],
                           device const float* dy   [[buffer(1)]],
                           device const float* y    [[buffer(2)]],
                           device const float* st   [[buffer(3)]],
                           device float*       part [[buffer(4)]],
                           constant P&         p    [[buffer(5)]],
                           uint2 tg  [[threadgroup_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]])
    {
      threadgroup float s1[8][32], s2[8][32];
      const uint c = tg.x * 32u + tid.x, g = tg.y, lane = tid.y;
      float a1 = 0.0f, a2 = 0.0f;
      if (c < p.C) {
        const uint r0 = g * p.rpg, r1 = min(p.R, r0 + p.rpg);
        if (p.mode == 0) {
          const float sh = x[c];
          for (uint r = r0 + lane; r < r1; r += 8u) { const float v = x[r * p.C + c] - sh; a1 += v; a2 += v * v; }
        } else if (p.mode == 1) {
          const float mu = st[c], is = st[2u * p.C + c];
          for (uint r = r0 + lane; r < r1; r += 8u) {
            const uint i = r * p.C + c;
            float gv = dy[i]; if (p.relu && y[i] <= 0.0f) gv = 0.0f;
            a1 += gv; a2 += gv * (x[i] - mu) * is;
          }
        } else {
          for (uint r = r0 + lane; r < r1; r += 8u) a1 += x[r * p.C + c];
        }
      }
      s1[lane][tid.x] = a1; s2[lane][tid.x] = a2;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0 && c < p.C) {
        float t1 = 0.0f, t2 = 0.0f;
        for (uint k = 0; k < 8u; ++k) { t1 += s1[k][tid.x]; t2 += s2[k][tid.x]; }
        part[(g * p.C + c) * 2u]      = t1;
        part[(g * p.C + c) * 2u + 1u] = t2;
      }
    }

    kernel void bn_final(device const float* part [[buffer(0)]],
                         device const float* x    [[buffer(1)]],
                         device float*       out  [[buffer(2)]],
                         constant P&         p    [[buffer(3)]],
                         uint c [[thread_position_in_grid]])
    {
      if (c >= p.C) return;
      float t1 = 0.0f, t2 = 0.0f;
      for (uint g = 0; g < p.G; ++g) { t1 += part[(g * p.C + c) * 2u]; t2 += part[(g * p.C + c) * 2u + 1u]; }
      if (p.mode == 0) {
        const float m1 = t1 / float(p.R);
        const float var = max(t2 / float(p.R) - m1 * m1, 0.0f);
        out[c] = x[c] + m1; out[p.C + c] = var; out[2u * p.C + c] = rsqrt(var + p.eps);
      } else if (p.mode == 1) {
        out[c] = t2; out[p.C + c] = t1;                  // dgamma, dbeta
      } else {
        out[c] = t1;
      }
    }

    kernel void bn_norm(device const float* x  [[buffer(0)]], device const float* st [[buffer(1)]],
                        device const float* gm [[buffer(2)]], device const float* bt [[buffer(3)]],
                        device float*       y  [[buffer(4)]], constant P& p [[buffer(5)]],
                        uint i [[thread_position_in_grid]])
    {
      if (i >= p.R * p.C) return;
      const uint c = i % p.C;
      float v = (x[i] - st[c]) * st[2u * p.C + c] * gm[c] + bt[c];
      if (p.relu) v = max(v, 0.0f);
      y[i] = v;
    }

    kernel void bn_dx(device const float* x  [[buffer(0)]], device const float* dy [[buffer(1)]],
                      device const float* y  [[buffer(2)]], device const float* st [[buffer(3)]],
                      device const float* gm [[buffer(4)]], device const float* dgb [[buffer(5)]],
                      device float*       dx [[buffer(6)]], constant P& p [[buffer(7)]],
                      uint i [[thread_position_in_grid]])
    {
      if (i >= p.R * p.C) return;
      const uint c = i % p.C;
      float gv = dy[i]; if (p.relu && y[i] <= 0.0f) gv = 0.0f;
      const float is = st[2u * p.C + c], xh = (x[i] - st[c]) * is, iR = 1.0f / float(p.R);
      dx[i] = gm[c] * is * (gv - dgb[p.C + c] * iR - xh * dgb[c] * iR);
    }
  )MSL";
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
  if (!lib) { MLDBG("bn: compile err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
  id<MTLComputePipelineState> a = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bn_partial"] error:&err];
  id<MTLComputePipelineState> b = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bn_final"] error:&err];
  id<MTLComputePipelineState> c = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bn_norm"] error:&err];
  id<MTLComputePipelineState> d = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bn_dx"] error:&err];
  if (!a || !b || !c || !d) { MLDBG("bn: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); return 0; }
  g_ps_bnB = b; g_ps_bnC = c; g_ps_bnD = d; g_ps_bnA = a;
  return 1;
}

struct mf_bnP { uint32_t R, C, G, rpg, mode, relu; float eps; };

// encola A + B en enc: deja en bOut el resultado de B (stats [3C], dgamma/dbeta [2C] o suma [C])
static void mf_bn_reduce(id<MTLComputeCommandEncoder> enc, id<MTLDevice> dev, struct mf_bnP *prm,
                         id<MTLBuffer> bX, id<MTLBuffer> bDY, id<MTLBuffer> bY, id<MTLBuffer> bSt, id<MTLBuffer> bOut)
{
  id<MTLBuffer> part = [dev newBufferWithLength:(size_t)prm->G * prm->C * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
  [enc setComputePipelineState:g_ps_bnA];
  [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:(bDY ? bDY : bX) offset:0 atIndex:1];
  [enc setBuffer:(bY ? bY : bX) offset:0 atIndex:2]; [enc setBuffer:(bSt ? bSt : bX) offset:0 atIndex:3];
  [enc setBuffer:part offset:0 atIndex:4]; [enc setBytes:prm length:sizeof(*prm) atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake((prm->C + 31) / 32, prm->G, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  [enc setComputePipelineState:g_ps_bnB];
  [enc setBuffer:part offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
  [enc setBuffer:bOut offset:0 atIndex:2]; [enc setBytes:prm length:sizeof(*prm) atIndex:3];
  [enc dispatchThreads:MTLSizeMake(prm->C, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, (NSUInteger)prm->C), 1, 1)];
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static int mf_bn_dims(MT_Tensor *X, uint32_t *R, uint32_t *C)
{
  if (!X || X->ndims < 1) return 0;
  size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
  *C = (uint32_t)X->dims[X->ndims - 1];
  if (!*C || !n || n > 0xFFFFFFFFu) return 0;
  *R = (uint32_t)(n / *C);
  return 1;
}

// Forward de entrenamiento: *Y_out = BN(X) (ReLU opcional), *St_out [3C] = media, varianza, invstd
extern "C" int mt_bn_fwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Gm, MT_Tensor *Bt, float eps, int relu,
                             MT_Tensor **Y_out, MT_Tensor **St_out)
{
  @autoreleasepool {
    uint32_t R, C;
    if (!ctx_ptr || !Gm || !Bt || !mf_bn_dims(X, &R, &C)) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q || !mf_bn_pipelines(dev)) return 0;
    id<MTLBuffer> bX = mf_buf_of(dev, X, (size_t)R*C*sizeof(float));
    id<MTLBuffer> bG = mf_buf_of(dev, Gm, C*sizeof(float)), bB = mf_buf_of(dev, Bt, C*sizeof(float));
    int64_t sd[1] = { 3 * (int64_t)C };
    MT_Tensor *Y = mf_new_metal_tensor(ctx_ptr, dev, X->ndims, X->dims), *St = mf_new_metal_tensor(ctx_ptr, dev, 1, sd);
    if (!bX || !bG || !bB || !Y || !St) return 0;
    struct mf_bnP prm = { R, C, (R + BN_RPG - 1) / BN_RPG, BN_RPG, 0, (uint32_t)(relu ? 1 : 0), eps };
    id<MTLBuffer> bSt = (__bridge id<MTLBuffer>)St->dev_buf, bY = (__bridge id<MTLBuffer>)Y->dev_buf;
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    mf_bn_reduce(enc, dev, &prm, bX, nil, nil, nil, bSt);
    [enc setComputePipelineState:g_ps_bnC];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bSt offset:0 atIndex:1];
    [enc setBuffer:bG offset:0 atIndex:2]; [enc setBuffer:bB offset:0 atIndex:3];
    [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&prm length:sizeof(prm) atIndex:5];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)R*C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending  = (__bridge_retained void*)cb;
    St->pending = (void*)CFRetain((CFTypeRef)Y->pending);
    *Y_out = Y; *St_out = St;
    return 1;
  }
}

// Backward: *dX_out, *dG_out [C], *dB_out [C]. Yr: salida del forward si la ReLU va fusionada (o NULL).
extern "C" int mt_bn_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *dY, MT_Tensor *Gm, MT_Tensor *St, MT_Tensor *Yr,
                             MT_Tensor **dX_out, MT_Tensor **dG_out, MT_Tensor **dB_out)
{
  @autoreleasepool {
    uint32_t R, C;
    if (!ctx_ptr || !dY || !Gm || !St || !mf_bn_dims(X, &R, &C)) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q || !mf_bn_pipelines(dev)) return 0;
    const size_t n = (size_t)R*C;
    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float)), bDY = mf_buf_of(dev, dY, n*sizeof(float));
    id<MTLBuffer> bY = Yr ? mf_buf_of(dev, Yr, n*sizeof(float)) : nil;
    id<MTLBuffer> bG = mf_buf_of(dev, Gm, C*sizeof(float)), bSt = mf_buf_of(dev, St, 3*C*sizeof(float));
    id<MTLBuffer> bGB = [dev newBufferWithLength:2*C*sizeof(float) options:mf_res_opt(dev)];
    int64_t cd[1] = { (int64_t)C };
    MT_Tensor *dX = mf_new_metal_tensor(ctx_ptr, dev, X->ndims, X->dims);
    MT_Tensor *dG = mf_new_metal_tensor(ctx_ptr, dev, 1, cd), *dB = mf_new_metal_tensor(ctx_ptr, dev, 1, cd);
    if (!bX || !bDY || (Yr && !bY) || !bG || !bSt || !bGB || !dX || !dG || !dB) return 0;
    struct mf_bnP prm = { R, C, (R + BN_RPG - 1) / BN_RPG, BN_RPG, 1, (uint32_t)(Yr ? 1 : 0), 0.0f };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    mf_bn_reduce(enc, dev, &prm, bX, bDY, bY, bSt, bGB);
    [enc setComputePipelineState:g_ps_bnD];
    [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bDY offset:0 atIndex:1]; [enc setBuffer:(bY ? bY : bX) offset:0 atIndex:2];
    [enc setBuffer:bSt offset:0 atIndex:3]; [enc setBuffer:bG offset:0 atIndex:4]; [enc setBuffer:bGB offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)dX->dev_buf offset:0 atIndex:6]; [enc setBytes:&prm length:sizeof(prm) atIndex:7];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    // dgamma, dbeta a sus tensores (blit, mismo command buffer)
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:bGB sourceOffset:0 toBuffer:(__bridge id<MTLBuffer>)dG->dev_buf destinationOffset:0 size:C*sizeof(float)];
    [bl copyFromBuffer:bGB sourceOffset:C*sizeof(float) toBuffer:(__bridge id<MTLBuffer>)dB->dev_buf destinationOffset:0 size:C*sizeof(float)];
    [bl endEncoding];
    mf_op_done(cb);
    dX->pending = (__bridge_retained void*)cb;
    dG->pending = (void*)CFRetain((CFTypeRef)dX->pending);
    dB->pending = (void*)CFRetain((CFTypeRef)dX->pending);
    *dX_out = dX; *dG_out = dG; *dB_out = dB;
    return 1;
  }
}

// Suma por canal (último eje) con reducción paralela: [C]   (reduce_channels)
extern "C" MT_Tensor *mt_chsum_buf(void *ctx_ptr, MT_Tensor *X)
{
  @autoreleasepool {
    uint32_t R, C;
    if (!ctx_ptr || !mf_bn_dims(X, &R, &C)) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q || !mf_bn_pipelines(dev)) return NULL;
    id<MTLBuffer> bX = mf_buf_of(dev, X, (size_t)R*C*sizeof(float));
    int64_t cd[1] = { (int64_t)C };
    MT_Tensor *S = mf_new_metal_tensor(ctx_ptr, dev, 1, cd);
    if (!bX || !S) return NULL;
    struct mf_bnP prm = { R, C, (R + BN_RPG - 1) / BN_RPG, BN_RPG, 2, 0, 0.0f };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    mf_bn_reduce(enc, dev, &prm, bX, nil, nil, nil, (__bridge id<MTLBuffer>)S->dev_buf);
    [enc endEncoding];
    mf_op_done(cb);
    S->pending = (__bridge_retained void*)cb;
    return S;
  }
}

// Backward de la transpuesta (pesos [KH,KW,in,out], igual que deconv2d_gather_u):
//   forward: y[n, i*sH + ky - pT, j*sW + kx - pL, co] += x[n,i,j,ci] · w[ky,kx,ci,co]
//   dX[n,i,j,ci]    = Σ_{ky,kx,co} dY[n, i*sH+ky-pT, j*sW+kx-pL, co] · w[ky,kx,ci,co]
//   dW[ky,kx,ci,co] = Σ_{n,i,j}    x[n,i,j,ci] · dY[n, i*sH+ky-pT, j*sW+kx-pL, co]
//   pads = -1 (todos) => SAME regla TF de la transpuesta: OH = H*s, pT = floor(max(0,(H-1)s+K-OH)/2).
// Devuelve 1 y deja dX [N,H,W,Ci] y dW [KH,KW,Ci,Co] (METAL, pendientes); 0 si no aplica.
extern "C" int mt_deconv2d_bwd_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *Wt, MT_Tensor *dY,
                                   int sH, int sW, int pT, int pL, int pB, int pR,
                                   MT_Tensor **dX_out, MT_Tensor **dW_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || !Wt || !dY || X->ndims != 4 || Wt->ndims != 4 || dY->ndims != 4) return 0;
    if (sH <= 0 || sW <= 0 || !dX_out || !dW_out) return 0;
    {   // MPSGraph: dX y dW, ambos o ninguno
      MT_Tensor *mx = mf_mpsg_deconv(1, ctx_ptr, dY, Wt, NULL, (int)X->dims[1], (int)X->dims[2], 0, 0, sH, sW, pT, pL, pB, pR, 0);
      MT_Tensor *mw = mx ? mf_mpsg_deconv(2, ctx_ptr, X, dY, NULL, 0, 0, (int)Wt->dims[0], (int)Wt->dims[1], sH, sW, pT, pL, pB, pR, 0) : NULL;
      if (mx && mw) { *dX_out = mx; *dW_out = mw; return 1; }
      if (mx) mt_tensor_free(NULL, mx);
    }
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    const int N  = (int)X->dims[0],  H  = (int)X->dims[1],  W  = (int)X->dims[2],  Ci = (int)X->dims[3];
    const int KH = (int)Wt->dims[0], KW = (int)Wt->dims[1], Ci2 = (int)Wt->dims[2], Co = (int)Wt->dims[3];
    const int N2 = (int)dY->dims[0], OH = (int)dY->dims[1], OW = (int)dY->dims[2], Co2 = (int)dY->dims[3];
    if (N != N2 || Ci != Ci2 || Co != Co2 || N <= 0 || H <= 0 || W <= 0 || Ci <= 0 || Co <= 0 || OH <= 0 || OW <= 0) return 0;
    if (pT == -1 && pL == -1 && pB == -1 && pR == -1) {
      int nh = (H - 1)*sH + KH - OH; if (nh < 0) nh = 0;
      int nw = (W - 1)*sW + KW - OW; if (nw < 0) nw = 0;
      pT = nh / 2; pL = nw / 2;
    } else if (pT < 0 || pL < 0) return 0;
    const size_t nX = (size_t)N*H*W*Ci, nD = (size_t)N*OH*OW*Co, nK = (size_t)KH*KW*Ci*Co;
    if (nX > 0xFFFFFFFFu || nD > 0xFFFFFFFFu) return 0;

    static id<MTLComputePipelineState> psX = nil, psW = nil;
    if (psX && psX.device != dev) { psX = nil; psW = nil; }   // otra GPU: recompilar
    if (!psX) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL; };
        kernel void deconv_dx(device const float* dy [[buffer(0)]],
                              device const float* w  [[buffer(1)]],
                              device float*       dx [[buffer(2)]],
                              constant P&         p  [[buffer(3)]],
                              uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.N) * uint(p.H) * uint(p.W) * uint(p.Ci);
          if (gid >= total) return;
          const int ci = int(gid % uint(p.Ci)); uint t = gid / uint(p.Ci);
          const int j  = int(t % uint(p.W));    t /= uint(p.W);
          const int i  = int(t % uint(p.H));    const int n = int(t / uint(p.H));
          float acc = 0.0f;
          for (int ky = 0; ky < p.KH; ++ky) {
            const int oh = i * p.sH + ky - p.pT;
            if (oh < 0 || oh >= p.OH) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
              const int ow = j * p.sW + kx - p.pL;
              if (ow < 0 || ow >= p.OW) continue;
              device const float* g  = dy + ((n * p.OH + oh) * p.OW + ow) * p.Co;
              device const float* wk = w  + ((ky * p.KW + kx) * p.Ci + ci) * p.Co;
              for (int co = 0; co < p.Co; ++co) acc += g[co] * wk[co];
            }
          }
          dx[gid] = acc;
        }
        kernel void deconv_dw(device const float* x  [[buffer(0)]],
                              device const float* dy [[buffer(1)]],
                              device float*       dw [[buffer(2)]],
                              constant P&         p  [[buffer(3)]],
                              uint gid [[thread_position_in_grid]])
        {
          const uint total = uint(p.KH) * uint(p.KW) * uint(p.Ci) * uint(p.Co);
          if (gid >= total) return;
          const int co = int(gid % uint(p.Co)); uint t = gid / uint(p.Co);
          const int ci = int(t % uint(p.Ci));   t /= uint(p.Ci);
          const int kx = int(t % uint(p.KW));   const int ky = int(t / uint(p.KW));
          float acc = 0.0f;
          for (int n = 0; n < p.N; ++n) {
            for (int i = 0; i < p.H; ++i) {
              const int oh = i * p.sH + ky - p.pT;
              if (oh < 0 || oh >= p.OH) continue;
              for (int j = 0; j < p.W; ++j) {
                const int ow = j * p.sW + kx - p.pL;
                if (ow < 0 || ow >= p.OW) continue;
                acc += x[((n * p.H + i) * p.W + j) * p.Ci + ci] * dy[((n * p.OH + oh) * p.OW + ow) * p.Co + co];
              }
            }
          }
          dw[gid] = acc;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fX = lib ? [lib newFunctionWithName:@"deconv_dx"] : nil;
      id<MTLFunction> fW = lib ? [lib newFunctionWithName:@"deconv_dw"] : nil;
      psX = fX ? [dev newComputePipelineStateWithFunction:fX error:&err] : nil;
      psW = fW ? [dev newComputePipelineStateWithFunction:fW error:&err] : nil;
      if (!psX || !psW) {
        MLDBG("deconv2d_bwd_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?");
        psX = nil; psW = nil; return 0;
      }
    }

    id<MTLBuffer> bX  = mf_buf_of(dev, X,  nX*sizeof(float));
    id<MTLBuffer> bK  = mf_buf_of(dev, Wt, nK*sizeof(float));
    id<MTLBuffer> bD  = mf_buf_of(dev, dY, nD*sizeof(float));
    id<MTLBuffer> bDX = [dev newBufferWithLength:nX*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bDW = [dev newBufferWithLength:nK*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || !bK || !bD || !bDX || !bDW) return 0;

    MT_Tensor *tX = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    MT_Tensor *tW = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!tX || !tW) { free(tX); free(tW); return 0; }
    tX->ndims = 4; for (int k = 0; k < 4; ++k) tX->dims[k] = X->dims[k];
    tX->ctx = ctx_ptr; tX->nbytes = nX*sizeof(float);
    tX->dev_buf = (__bridge_retained void*)bDX; tX->data = (float*)[bDX contents]; tX->storage = MT_STORAGE_DEVICE;
    tW->ndims = 4; for (int k = 0; k < 4; ++k) tW->dims[k] = Wt->dims[k];
    tW->ctx = ctx_ptr; tW->nbytes = nK*sizeof(float);
    tW->dev_buf = (__bridge_retained void*)bDW; tW->data = (float*)[bDW contents]; tW->storage = MT_STORAGE_DEVICE;

    struct { int N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL; } prm = { N, H, W, Ci, OH, OW, Co, KH, KW, sH, sW, pT, pL };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
    [e1 setComputePipelineState:psX];
    [e1 setBuffer:bD offset:0 atIndex:0]; [e1 setBuffer:bK offset:0 atIndex:1];
    [e1 setBuffer:bDX offset:0 atIndex:2]; [e1 setBytes:&prm length:sizeof(prm) atIndex:3];
    NSUInteger tg = MIN((NSUInteger)256, psX.maxTotalThreadsPerThreadgroup);
    [e1 dispatchThreads:MTLSizeMake(nX, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e1 endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
    [e2 setComputePipelineState:psW];
    [e2 setBuffer:bX offset:0 atIndex:0]; [e2 setBuffer:bD offset:0 atIndex:1];
    [e2 setBuffer:bDW offset:0 atIndex:2]; [e2 setBytes:&prm length:sizeof(prm) atIndex:3];
    tg = MIN((NSUInteger)256, psW.maxTotalThreadsPerThreadgroup);
    [e2 dispatchThreads:MTLSizeMake(nK, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e2 endEncoding];
    mf_op_done(cb);
    tX->pending = (__bridge_retained void*)cb;
    tW->pending = (__bridge_retained void*)cb;
    *dX_out = tX; *dW_out = tW;
    return 1;
  }
}

// ============================================================================
// Pérdida combinada (MXNet baseline_direct_mask_mse_b0p1), NHWC, máscara M [N,H,W,1]:
//   L = Σ M e²/D0 + β·( Σ_{x<W-1} M(x)(Δx e)²/Dx + Σ_{y<H-1} M(y)(Δy e)²/Dy ),  e = P - T, Δ = diferencia hacia adelante
//   D0 = max(1, C·ΣM), Dx = max(1, C·Σ_{x<W-1}M), Dy = max(1, C·Σ_{y<H-1}M)   (calculadas en GPU, sin sincronizar)
// dP por "gather" (cada hilo junta sus vecinos; sin atómicos). part[g] = suma del threadgroup g (L = Σ part).
// Devuelve 1 y deja dP [N,H,W,C] y part [G] (METAL, pendientes); 0 si no aplica.
// ============================================================================
extern "C" int mt_masked_loss_buf(void *ctx_ptr, MT_Tensor *P, MT_Tensor *T, MT_Tensor *M, float beta,
                                  MT_Tensor **dP_out, MT_Tensor **part_out)
{
  @autoreleasepool {
    if (!ctx_ptr || !P || !T || !M || !dP_out || !part_out) return 0;
    if (P->ndims != 4 || T->ndims != 4 || M->ndims != 4) return 0;
    for (int k = 0; k < 4; ++k) if (P->dims[k] != T->dims[k]) return 0;
    for (int k = 0; k < 3; ++k) if (P->dims[k] != M->dims[k]) return 0;
    if (M->dims[3] != 1) return 0;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return 0;
    const uint32_t N = (uint32_t)P->dims[0], H = (uint32_t)P->dims[1], W = (uint32_t)P->dims[2], C = (uint32_t)P->dims[3];
    const size_t n = (size_t)N*H*W*C, nm = (size_t)N*H*W;
    if (!n || n > 0xFFFFFFFFu) return 0;
    const NSUInteger TG = 256;
    const size_t G = (n + TG - 1) / TG;

    static id<MTLComputePipelineState> psS = nil, psL = nil;
    if (psS && psS.device != dev) { psS = nil; psL = nil; }   // otra GPU: recompilar
    if (!psS) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint N, H, W, C; float beta; };
        // una sola threadgroup: sums = (ΣM, Σ_{x<W-1} M, Σ_{y<H-1} M)
        kernel void mloss_sums(device const float* m    [[buffer(0)]],
                               device float*       sums [[buffer(1)]],
                               constant P&         p    [[buffer(2)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint ntg [[threads_per_threadgroup]])
        {
          threadgroup float a[1024], b[1024], c[1024];
          const uint nm = p.N * p.H * p.W;
          float s0 = 0.0f, sx = 0.0f, sy = 0.0f;
          for (uint i = tid; i < nm; i += ntg) {
            const float v = m[i];
            const uint x = i % p.W, y = (i / p.W) % p.H;
            s0 += v; if (x + 1 < p.W) sx += v; if (y + 1 < p.H) sy += v;
          }
          a[tid] = s0; b[tid] = sx; c[tid] = sy;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = ntg/2; o > 0; o >>= 1) {
            if (tid < o) { a[tid] += a[tid+o]; b[tid] += b[tid+o]; c[tid] += c[tid+o]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (tid == 0) { sums[0] = a[0]; sums[1] = b[0]; sums[2] = c[0]; }
        }
        kernel void mloss_main(device const float* pr   [[buffer(0)]],
                               device const float* tg   [[buffer(1)]],
                               device const float* m    [[buffer(2)]],
                               device const float* sums [[buffer(3)]],
                               device float*       dp   [[buffer(4)]],
                               device float*       part [[buffer(5)]],
                               constant P&         p    [[buffer(6)]],
                               uint i   [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint gid [[threadgroup_position_in_grid]])
        {
          threadgroup float sh[256];
          const uint total = p.N * p.H * p.W * p.C;
          float l = 0.0f;
          if (i < total) {
            const float C = (float)p.C;
            const float D0 = max(1.0f, C*sums[0]), Dx = max(1.0f, C*sums[1]), Dy = max(1.0f, C*sums[2]);
            const uint c = i % p.C, pix = i / p.C, x = pix % p.W, y = (pix / p.W) % p.H;
            const uint sx = p.C, sy = p.W * p.C;                 // pasos en el índice NHWC
            const float e  = pr[i] - tg[i];
            const float mi = m[pix];
            float g = 2.0f * mi * e / D0;
            l = mi * e * e / D0;
            if (x + 1 < p.W) { const float d = (pr[i+sx] - tg[i+sx]) - e; g -= p.beta * 2.0f * mi * d / Dx; l += p.beta * mi * d * d / Dx; }
            if (x >= 1)      { const float d = e - (pr[i-sx] - tg[i-sx]); g += p.beta * 2.0f * m[pix-1] * d / Dx; }
            if (y + 1 < p.H) { const float d = (pr[i+sy] - tg[i+sy]) - e; g -= p.beta * 2.0f * mi * d / Dy; l += p.beta * mi * d * d / Dy; }
            if (y >= 1)      { const float d = e - (pr[i-sy] - tg[i-sy]); g += p.beta * 2.0f * m[pix-p.W] * d / Dy; }
            dp[i] = g;
          }
          sh[tid] = l;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid+o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
          if (tid == 0) part[gid] = sh[0];
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fS = lib ? [lib newFunctionWithName:@"mloss_sums"] : nil;
      id<MTLFunction> fL = lib ? [lib newFunctionWithName:@"mloss_main"] : nil;
      psS = fS ? [dev newComputePipelineStateWithFunction:fS error:&err] : nil;
      psL = fL ? [dev newComputePipelineStateWithFunction:fL error:&err] : nil;
      if (!psS || !psL || psL.maxTotalThreadsPerThreadgroup < 256 || psS.maxTotalThreadsPerThreadgroup < 256) {
        MLDBG("masked_loss_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "tg<256");
        psS = nil; psL = nil; return 0;
      }
    }

    id<MTLBuffer> bP = mf_buf_of(dev, P, n*sizeof(float));
    id<MTLBuffer> bT = mf_buf_of(dev, T, n*sizeof(float));
    id<MTLBuffer> bM = mf_buf_of(dev, M, nm*sizeof(float));
    id<MTLBuffer> bS = [dev newBufferWithLength:4*sizeof(float) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bD = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
    id<MTLBuffer> bG = [dev newBufferWithLength:G*sizeof(float) options:mf_res_opt(dev)];
    if (!bP || !bT || !bM || !bS || !bD || !bG) return 0;

    MT_Tensor *D  = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    MT_Tensor *GT = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!D || !GT) { free(D); free(GT); return 0; }
    D->ndims = 4; for (int k = 0; k < 4; ++k) D->dims[k] = P->dims[k];
    D->ctx = ctx_ptr; D->nbytes = n*sizeof(float);
    D->dev_buf = (__bridge_retained void*)bD; D->data = (float*)[bD contents]; D->storage = MT_STORAGE_DEVICE;
    GT->ndims = 1; GT->dims[0] = (int64_t)G; GT->ctx = ctx_ptr; GT->nbytes = G*sizeof(float);
    GT->dev_buf = (__bridge_retained void*)bG; GT->data = (float*)[bG contents]; GT->storage = MT_STORAGE_DEVICE;

    struct { uint32_t N, H, W, C; float beta; } prm = { N, H, W, C, beta };
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
    [e1 setComputePipelineState:psS];
    [e1 setBuffer:bM offset:0 atIndex:0]; [e1 setBuffer:bS offset:0 atIndex:1]; [e1 setBytes:&prm length:sizeof(prm) atIndex:2];
    NSUInteger ts = 1024; while (ts > psS.maxTotalThreadsPerThreadgroup) ts >>= 1;
    [e1 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(ts, 1, 1)];
    [e1 endEncoding];
    id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
    [e2 setComputePipelineState:psL];
    [e2 setBuffer:bP offset:0 atIndex:0]; [e2 setBuffer:bT offset:0 atIndex:1]; [e2 setBuffer:bM offset:0 atIndex:2];
    [e2 setBuffer:bS offset:0 atIndex:3]; [e2 setBuffer:bD offset:0 atIndex:4]; [e2 setBuffer:bG offset:0 atIndex:5];
    [e2 setBytes:&prm length:sizeof(prm) atIndex:6];
    [e2 dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
    [e2 endEncoding];
    mf_op_done(cb);
    D->pending  = (__bridge_retained void*)cb;
    GT->pending = (__bridge_retained void*)cb;
    *dP_out = D; *part_out = GT;
    return 1;
  }
}

// ============================================================================
// Normalización L2 por píxel sobre los canales (salida del AE de MXNet: (cos,sin)/|(cos,sin)|):
//   forward  (G == NULL): y = v / r,              r = sqrt(Σ_c v_c² + eps)
//   backward (G = dY):    dv = (g - y·(y·g)) / r  (exacto también con eps)
// Un hilo por píxel (recorre los C canales). Devuelve Y o dV (METAL, pendiente); NULL si no aplica.
// ============================================================================
extern "C" MT_Tensor *mt_l2norm_ch_buf(void *ctx_ptr, MT_Tensor *X, MT_Tensor *G, float eps)
{
  @autoreleasepool {
    if (!ctx_ptr || !X || X->ndims < 1) return NULL;
    SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
    id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
    id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
    if (!dev || !q) return NULL;
    size_t n = 1; for (int k = 0; k < X->ndims; ++k) n *= (size_t)X->dims[k];
    const size_t C = (size_t)X->dims[X->ndims - 1];
    if (!n || !C || n > 0xFFFFFFFFu) return NULL;
    if (G) { size_t ng = 1; for (int k = 0; k < G->ndims; ++k) ng *= (size_t)G->dims[k]; if (ng != n) return NULL; }
    const size_t npix = n / C;

    static id<MTLComputePipelineState> psF = nil, psB = nil;
    if (psF && psF.device != dev) { psF = nil; psB = nil; }   // otra GPU: recompilar
    if (!psF) {
      static const char *src = R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint npix, C; float eps; };
        kernel void l2n_fwd(device const float* v [[buffer(0)]],
                            device float*       y [[buffer(1)]],
                            constant P&         p [[buffer(2)]],
                            uint pix [[thread_position_in_grid]])
        {
          if (pix >= p.npix) return;
          device const float* a = v + (size_t)pix * p.C;
          float s = p.eps; for (uint c = 0; c < p.C; ++c) s += a[c]*a[c];
          const float ir = rsqrt(s);
          for (uint c = 0; c < p.C; ++c) y[(size_t)pix*p.C + c] = a[c] * ir;
        }
        kernel void l2n_bwd(device const float* v  [[buffer(0)]],
                            device const float* g  [[buffer(1)]],
                            device float*       dv [[buffer(2)]],
                            constant P&         p  [[buffer(3)]],
                            uint pix [[thread_position_in_grid]])
        {
          if (pix >= p.npix) return;
          const size_t o = (size_t)pix * p.C;
          float s = p.eps; for (uint c = 0; c < p.C; ++c) s += v[o+c]*v[o+c];
          const float ir = rsqrt(s);
          float yg = 0.0f; for (uint c = 0; c < p.C; ++c) yg += v[o+c] * ir * g[o+c];
          for (uint c = 0; c < p.C; ++c) dv[o+c] = (g[o+c] - v[o+c] * ir * yg) * ir;
        }
      )MSL";
      NSError *err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
      id<MTLFunction> fF = lib ? [lib newFunctionWithName:@"l2n_fwd"] : nil;
      id<MTLFunction> fB = lib ? [lib newFunctionWithName:@"l2n_bwd"] : nil;
      psF = fF ? [dev newComputePipelineStateWithFunction:fF error:&err] : nil;
      psB = fB ? [dev newComputePipelineStateWithFunction:fB error:&err] : nil;
      if (!psF || !psB) { MLDBG("l2norm_ch_buf: pipeline err %s", err ? [[err localizedDescription] UTF8String] : "?"); psF = nil; psB = nil; return NULL; }
    }

    id<MTLBuffer> bX = mf_buf_of(dev, X, n*sizeof(float));
    id<MTLBuffer> bG = G ? mf_buf_of(dev, G, n*sizeof(float)) : nil;
    id<MTLBuffer> bY = [dev newBufferWithLength:n*sizeof(float) options:mf_res_opt(dev)];
    if (!bX || (G && !bG) || !bY) return NULL;
    MT_Tensor *Y = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!Y) return NULL;
    Y->ndims = X->ndims; for (int k = 0; k < X->ndims; ++k) Y->dims[k] = X->dims[k];
    Y->ctx = ctx_ptr; Y->nbytes = n*sizeof(float);
    Y->dev_buf = (__bridge_retained void*)bY; Y->data = (float*)[bY contents]; Y->storage = MT_STORAGE_DEVICE;

    struct { uint32_t npix, C; float eps; } prm = { (uint32_t)npix, (uint32_t)C, eps };
    id<MTLComputePipelineState> ps = G ? psB : psF;
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bX offset:0 atIndex:0];
    if (G) { [enc setBuffer:bG offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&prm length:sizeof(prm) atIndex:3]; }
    else   { [enc setBuffer:bY offset:0 atIndex:1]; [enc setBytes:&prm length:sizeof(prm) atIndex:2]; }
    const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(npix, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    Y->pending = (__bridge_retained void*)cb;
    return Y;
  }
}

// ============================================================================
// Diagnóstico (2026-11-24): costo de CPU de las piezas de una op sobre buffers, en µs por repetición.
//   out[0] newBufferWithLength + liberarlo           out[1] @autoreleasepool vacío
//   out[2] encoder vacío en el lote (crear + endEncoding)
//   out[3] encoder + 3 setBuffer + setBytes + dispatch de un kernel trivial
//   out[4] lo mismo que out[3] más un buffer nuevo de salida y retener el command buffer (como una op real)
//   out[5] buffer de 256 KB sacado de un MTLHeap (crear y liberar); -1 si la GPU no tiene heaps compartidos
//   out[6] tiempo de GPU por dispatch: 64 dispatches del kernel trivial, cada uno en su encoder, en un command buffer
//   out[7] lo mismo con los 64 en un solo encoder (con memoryBarrier entre uno y otro, como dependerían en un modelo)
//   out[8] lo mismo en un solo encoder sin barreras (cota inferior)
// Lo usa tools/prof_op_cpu.pl; no cambia nada del estado salvo encolar trabajo trivial.
// ============================================================================
extern "C" void mt_diag_op_cost(void *ctx_ptr, int n, size_t bytes, double *out)
{
  for (int i = 0; i < 9; ++i) out[i] = 0;
  if (!ctx_ptr || n <= 0) return;
  SimpleMetalContext *ctx = (SimpleMetalContext*)ctx_ptr;
  id<MTLDevice>       dev = (__bridge id<MTLDevice>)ctx->metal_device_ptr;
  id<MTLCommandQueue> q   = (__bridge id<MTLCommandQueue>)ctx->command_queue_ptr;
  if (!dev || !q) return;
  static id<MTLComputePipelineState> ps = nil;
  if (ps && ps.device != dev) ps = nil;
  if (!ps) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void diag_noop(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],"
        " device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]])"
        " { if (i < n) y[i] = a[i] + b[i]; }" options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"diag_noop"] : nil;
    ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!ps) return;
  }
  const uint32_t ne = (uint32_t)(bytes / sizeof(float));
  id<MTLBuffer> bA = [dev newBufferWithLength:bytes options:mf_res_opt(dev)];
  id<MTLBuffer> bB = [dev newBufferWithLength:bytes options:mf_res_opt(dev)];
  id<MTLBuffer> bY = [dev newBufferWithLength:bytes options:mf_res_opt(dev)];
  const NSUInteger tg = MIN((NSUInteger)256, ps.maxTotalThreadsPerThreadgroup);
  double t0;

  t0 = CFAbsoluteTimeGetCurrent();
  for (int i = 0; i < n; ++i) { @autoreleasepool { id<MTLBuffer> b = [dev newBufferWithLength:bytes options:mf_res_opt(dev)]; (void)b; } }
  out[0] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;

  t0 = CFAbsoluteTimeGetCurrent();
  for (int i = 0; i < n; ++i) { @autoreleasepool { } }
  out[1] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;

  t0 = CFAbsoluteTimeGetCurrent();
  for (int i = 0; i < n; ++i) { @autoreleasepool {
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder]; [enc endEncoding];
    mf_op_done(cb);
  } }
  out[2] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;

  t0 = CFAbsoluteTimeGetCurrent();
  for (int i = 0; i < n; ++i) { @autoreleasepool {
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:&ne length:sizeof(ne) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
  } }
  out[3] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;

  t0 = CFAbsoluteTimeGetCurrent();
  for (int i = 0; i < n; ++i) { @autoreleasepool {
    id<MTLBuffer> y = [dev newBufferWithLength:bytes options:mf_res_opt(dev)];
    id<MTLCommandBuffer> cb = mf_op_cb(q);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&ne length:sizeof(ne) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    mf_op_done(cb);
    void *keep = (__bridge_retained void*)cb; CFRelease((CFTypeRef)keep);
  } }
  out[4] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;
  mt_queue_sync(ctx_ptr);

  out[5] = -1;
  if (dev.hasUnifiedMemory) {
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.storageMode = MTLStorageModeShared;
    hd.size = 64u << 20;
    if (@available(macOS 10.15, *)) hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    if (heap) {
      t0 = CFAbsoluteTimeGetCurrent();
      for (int i = 0; i < n; ++i) { @autoreleasepool {
        id<MTLBuffer> b = [heap newBufferWithLength:bytes options:MTLResourceStorageModeShared]; (void)b; } }
      out[5] = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / n;
    }
  }

  // tiempo de GPU (GPUEndTime - GPUStartTime) de 64 dispatches, mediana de 20 command buffers
  for (int modo = 0; modo < 3; ++modo) {
    double tms[20];
    for (int r = 0; r < 20; ++r) { @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = nil;
      for (int d = 0; d < 64; ++d) {
        if (!enc) enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2];
        [enc setBytes:&ne length:sizeof(ne) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        if (modo == 0) { [enc endEncoding]; enc = nil; }
        else if (modo == 1) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      if (enc) [enc endEncoding];
      [cb commit]; [cb waitUntilCompleted];
      tms[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 64;
    } }
    for (int i = 1; i < 20; ++i) for (int j = i; j > 0 && tms[j] < tms[j-1]; --j) { double x = tms[j]; tms[j] = tms[j-1]; tms[j-1] = x; }
    out[6 + modo] = (tms[9] + tms[10]) / 2;
  }
}
