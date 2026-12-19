# backend.xsh — cuerpo XS común de los backends (B1, 2026-11-26).
# Lo incluye <Backend>.xs con INCLUDE:, después de su línea MODULE.


SV *
fallback_stats()
  CODE:
  {
    HV *hv = newHV();
    for (int i = 0; i < g_mf_fb_used; ++i)
      (void)hv_store(hv, g_mf_fb[i].op, (I32)strlen(g_mf_fb[i].op), newSVuv(g_mf_fb[i].n), 0);
    RETVAL = newRV_noinc((SV*)hv);
  }
  OUTPUT:
    RETVAL

void
fallback_reset()
  CODE:
    for (int i = 0; i < g_mf_fb_used; ++i) free((void*)g_mf_fb[i].op);
    g_mf_fb_used = 0;

void
fallback_hit(op)
    const char *op
  CODE:
    mf_fb_hit(op);   /* fallbacks que ocurren en Perl (p. ej. eltwise en CPU) */

void
conv_cache_clear()
  CODE:
    mf_conv_cache_clear();

UV
conv_cache_size()
  CODE:
    RETVAL = (UV)mf_conv_cache_stats();
  OUTPUT:
    RETVAL

void
add_cache_clear()
  CODE:
    mf_add_cache_clear();

int
get_debug()
  CODE:
    RETVAL = mf_get_debug();
  OUTPUT:
    RETVAL

void
set_debug(v)
    int v
  CODE:
    mf_set_debug(v);

SV *
buffer_stats()
  CODE:
  {
    HV *hv = newHV();
    hv_store(hv, "promote", 7, newSVuv(g_mf_buf_promote), 0);
    hv_store(hv, "make",    4, newSVuv(g_mf_buf_make),    0);
    hv_store(hv, "release", 7, newSVuv(g_mf_buf_release), 0);
    RETVAL = newRV_noinc((SV*)hv);
  }
  OUTPUT:
    RETVAL

SV *
queue_stats()
  CODE:
  {
    /* envíos a la GPU (commit), esperas de la CPU por un tensor pendiente y ms esperando */
    HV *hv = newHV();
    hv_store(hv, "commits", 7, newSVuv(g_mf_n_commit), 0);
    hv_store(hv, "waits",   5, newSVuv(g_mf_n_wait),   0);
    hv_store(hv, "wait_ms", 7, newSVnv(g_mf_wait_ms),  0);
    hv_store(hv, "batch_ops", 9, newSVuv(g_mf_n_batch_ops), 0);
    RETVAL = newRV_noinc((SV*)hv);
  }
  OUTPUT:
    RETVAL

void
batch(on, max_ops = 0, wait_us = -1)
    int on
    int max_ops
    double wait_us
  CODE:
  {
    /* lotes de operaciones: 1 = las ops *_buf comparten command buffer (por defecto), 0 = uno por op.
       max_ops > 0 cambia cuántas ops caben en un lote antes de enviarlo (64 por defecto);
       wait_us >= 0 fija cuánto puede esperar un lote abierto antes de enviarse (0 = sin límite, por defecto) */
    mf_batch_set(on, max_ops, wait_us);
  }

int
_matmul_impl(v = -1)
    int v
  CODE:
    RETVAL = mf_matmul_impl(v);
  OUTPUT:
    RETVAL

void
batch_flush()
  CODE:
  {
    mf_batch_flush_c();
  }

void
_tensor_sync(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *T = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
    mt_queue_sync(T ? T->ctx : NULL);
  }

int
fast_paths(on = -1)
    int on
  CODE:
    /* atajos de índice en ew_bcast y reducción corta (1, por omisión) o el cálculo general (0); -1 solo consulta */
    RETVAL = mf_fast_paths(on);
  OUTPUT:
    RETVAL

int
matmul_splitk(on = -1)
    int on
  CODE:
    /* split-K para matmul 2D con K > 1024 y salida <= 65536 elementos (1, por omisión) o no (0); -1 solo consulta */
    RETVAL = mf_matmul_splitk(on);
  OUTPUT:
    RETVAL

int
heap_alloc(on = -1)
    int on
  CODE:
    /* buffers de salida desde MTLHeap (1, por omisión) o pedidos a Metal uno a uno (0); -1 solo consulta */
    RETVAL = mf_heap_set(on);
  OUTPUT:
    RETVAL

void
heap_stats()
  PPCODE:
  {
    /* (buffers sacados del heap, buffers pedidos a Metal) por mf_out_buf desde que se cargó el módulo */
    unsigned long h = 0, d = 0;
    mf_heap_stats(&h, &d);
    EXTEND(SP, 2);
    mPUSHu(h);
    mPUSHu(d);
  }

void
_diag_op_cost(tensor_sv, n = 2000, bytes = 262144)
    SV *tensor_sv
    int n
    UV bytes
  PPCODE:
  {
    /* diagnóstico: costo de CPU de las piezas de una op (ver mt_diag_op_cost); usa el contexto del tensor */
    MT_Tensor *T = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
    double out[9];
    mt_diag_op_cost(T ? T->ctx : NULL, n, (size_t)bytes, out);
    EXTEND(SP, 9);
    for (int i = 0; i < 9; ++i) mPUSHn(out[i]);
  }

void
queue_stats_reset()
  CODE:
  {
    g_mf_n_commit = 0; g_mf_n_wait = 0; g_mf_wait_ms = 0.0;
    g_mf_n_batch_ops = 0;
  }

SV *
_tensor_concat_ch_buf(a_sv, b_sv)
    SV *a_sv
    SV *b_sv
  CODE:
  {
    /* fase 3: concat por canales en GPU sobre buffers; undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv), *B = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = (A && B && A->ctx) ? mt_concat_ch_buf(A->ctx, A, B) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_conv2d_buf(x_sv, w_sv, b_sv, strideH, strideW, padTop, padLeft, padBottom, padRight, act_type = 0, act_param = 0.0, dilH = 1, dilW = 1)
    SV *x_sv
    SV *w_sv
    SV *b_sv
    int strideH
    int strideW
    int padTop
    int padLeft
    int padBottom
    int padRight
    int act_type
    double act_param
    int dilH
    int dilW
  CODE:
  {
    /* fase 3: conv2d forward en GPU sobre buffers (fp32 exacto, N>=1); undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *Wt = sv_to_tensor_raw(w_sv);
    MT_Tensor *Bi = (b_sv && SvOK(b_sv)) ? sv_to_tensor_raw(b_sv) : NULL;
    MT_Tensor *Y = (X && Wt && X->ctx) ? mt_conv2d_buf(X->ctx, X, Wt, Bi, strideH, strideW, padTop, padLeft, padBottom, padRight, act_type, (float)act_param, dilH, dilW) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_conv2d_backward_dw_buf(x_sv, dy_sv, KH, KW, strideH, strideW, padTop, padLeft, padBottom, padRight, dilH = 1, dilW = 1)
    SV *x_sv
    SV *dy_sv
    int KH
    int KW
    int strideH
    int strideW
    int padTop
    int padLeft
    int padBottom
    int padRight
    int dilH
    int dilW
  CODE:
  {
    /* fase 2: dW en GPU sobre buffers (suma sobre el batch); undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *D = sv_to_tensor_raw(dy_sv);
    MT_Tensor *Y = (X && D && X->ctx) ? mt_conv2d_dw_buf(X->ctx, X, D, KH, KW, strideH, strideW, padTop, padLeft, padBottom, padRight, dilH, dilW) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_conv2d_transpose_buf(x_sv, w_sv, b_sv, strideH, strideW, padding_sv, act_type = 0, act_param = 0.0)
    SV *x_sv
    SV *w_sv
    SV *b_sv
    int strideH
    int strideW
    SV *padding_sv
    int act_type
    double act_param
  CODE:
  {
    /* fase 2: conv2d_transpose en GPU sobre buffers, pesos [KH,KW,in,out]; undef si no aplica */
    int pT = 0, pL = 0, pB = 0, pR = 0;
    if (padding_sv && SvOK(padding_sv)) {
      if (!SvROK(padding_sv)) {
        STRLEN n = 0; const char *p = SvPV(padding_sv, n);
        if (p && n >= 4 && strncasecmp(p, "SAME", 4) == 0) pT = pL = pB = pR = -1;
      } else if (SvTYPE(SvRV(padding_sv)) == SVt_PVAV) {
        AV *pa = (AV*)SvRV(padding_sv);
        SV **a0 = av_fetch(pa,0,0), **a1 = av_fetch(pa,1,0), **a2 = av_fetch(pa,2,0), **a3 = av_fetch(pa,3,0);
        if (!(a0 && a1 && a2 && a3)) XSRETURN_UNDEF;
        pT = SvIV(*a0); pL = SvIV(*a1); pB = SvIV(*a2); pR = SvIV(*a3);
      }
    }
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *Wt = sv_to_tensor_raw(w_sv);
    MT_Tensor *Bi = (b_sv && SvOK(b_sv)) ? sv_to_tensor_raw(b_sv) : NULL;
    MT_Tensor *Y = (X && Wt && X->ctx) ? mt_conv2d_transpose_buf(X->ctx, X, Wt, Bi, strideH, strideW, pT, pL, pB, pR, act_type, (float)act_param) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_pad_crop2d_buf(x_sv, top, left, OH, OW)
    SV *x_sv
    int top
    int left
    int OH
    int OW
  CODE:
  {
    /* ventana desplazada con ceros: Y[n,oy,ox,c] = X[n, oy+top, ox+left, c] (top/left < 0 rellena, > 0 recorta);
     * undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *Y = (X && X->ctx) ? mt_pad_crop2d_buf(X->ctx, X, top, left, OH, OW) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_upsample2x_buf(a_sv, backward = 0)
    SV *a_sv
    int backward
  CODE:
  {
    /* fase 2: upsample2x fwd/bwd en GPU sobre buffers; undef si no aplica (el llamador usa la ruta clásica) */
    MT_Tensor *A = sv_to_tensor_raw(a_sv);
    MT_Tensor *Y = (A && A->ctx) ? mt_upsample2x_buf(A->ctx, A, backward) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL


void
_tensor_mse_mask_buf(p_sv, t_sv, m_sv, inv_den)
    SV *p_sv
    SV *t_sv
    SV *m_sv
    double inv_den
  PPCODE:
  {
    /* fase B: MSE con máscara en GPU. Devuelve (dP, part) o lista vacía si no aplica (el llamador cae a host) */
    MT_Tensor *P = sv_to_tensor_raw(p_sv), *T = sv_to_tensor_raw(t_sv), *M = sv_to_tensor_raw(m_sv);
    MT_Tensor *D = NULL, *G = NULL;
    if (P && T && M && P->ctx && mt_mse_mask_buf(P->ctx, P, T, M, (float)inv_den, &D, &G)) {
      EXTEND(SP, 2);
      PUSHs(sv_2mortal(newSViv(PTR2IV(D))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(G))));
    }
  }

int
_tensor_adam_step_buf(th_sv, g_sv, m_sv, v_sv, lr, b1, b2, eps, c1, c2, wd = 0.0)
    SV *th_sv
    SV *g_sv
    SV *m_sv
    SV *v_sv
    double lr
    double b1
    double b2
    double eps
    double c1
    double c2
    double wd
  CODE:
  {
    /* fase B: paso de Adam en el lugar sobre buffers; 0 si no aplica (el llamador cae a host) */
    MT_Tensor *Th = sv_to_tensor_raw(th_sv), *G = sv_to_tensor_raw(g_sv);
    MT_Tensor *Mo = sv_to_tensor_raw(m_sv),  *V = sv_to_tensor_raw(v_sv);
    RETVAL = (Th && G && Mo && V && Th->ctx)
           ? mt_adam_step_buf(Th->ctx, Th, G, Mo, V, (float)lr, (float)b1, (float)b2, (float)eps, (float)c1, (float)c2, (float)wd)
           : 0;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_conv2d_backward_dx_buf(dy_sv, w_sv, H, W, sH, sW, pT, pL, pB, pR, dilH = 1, dilW = 1)
    SV *dy_sv
    SV *w_sv
    int H
    int W
    int sH
    int sW
    int pT
    int pL
    int pB
    int pR
    int dilH
    int dilW
  CODE:
  {
    /* fase C.1: conv2d dX en GPU sobre buffers; undef si no aplica (el llamador usa la ruta clásica) */
    MT_Tensor *D = sv_to_tensor_raw(dy_sv), *K = sv_to_tensor_raw(w_sv);
    MT_Tensor *Y = (D && K && D->ctx) ? mt_conv2d_dx_buf(D->ctx, D, K, H, W, sH, sW, pT, pL, pB, pR, dilH, dilW) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_reduce_ch_buf(x_sv)
    SV *x_sv
  CODE:
  {
    /* fase C.2: suma por canal (último eje) en GPU; undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *Y = (X && X->ctx) ? mt_reduce_ch_buf(X->ctx, X) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_instance_norm_bwd_buf(x_sv, dy_sv, g_sv, eps, ym_sv = &PL_sv_undef)
    SV *x_sv
    SV *dy_sv
    SV *g_sv
    double eps
    SV *ym_sv
  PPCODE:
  {
    /* fase C.2: backward de InstanceNorm en GPU. (dX, dGamma, dBeta) o lista vacía si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *D = sv_to_tensor_raw(dy_sv);
    MT_Tensor *Gm = SvOK(g_sv) ? sv_to_tensor_raw(g_sv) : NULL;
    MT_Tensor *Ym = SvOK(ym_sv) ? sv_to_tensor_raw(ym_sv) : NULL;   /* salida de la ReLU fusionada (opcional) */
    MT_Tensor *oX = NULL, *oG = NULL, *oB = NULL;
    if (X && D && X->ctx && mt_instance_norm_bwd_buf(X->ctx, X, D, Gm, Ym, (float)eps, &oX, &oG, &oB)) {
      EXTEND(SP, 3);
      PUSHs(sv_2mortal(newSViv(PTR2IV(oX))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(oG))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(oB))));
    }
  }

SV *
_tensor_slice_ch_buf(x_sv, c0, cs)
    SV *x_sv
    int c0
    int cs
  CODE:
  {
    /* fase C.3: corte por canales en GPU; undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *Y = (X && X->ctx) ? mt_slice_ch_buf(X->ctx, X, c0, cs) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_bn_fwd_buf(x_sv, g_sv, b_sv, eps, relu)
    SV *x_sv
    SV *g_sv
    SV *b_sv
    float eps
    int relu
  PPCODE:
  {
    /* BatchNorm de entrenamiento: (Y, stats[3C]) o lista vacía si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *G = sv_to_tensor_raw(g_sv), *B = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = NULL, *St = NULL;
    if (X && X->ctx && mt_bn_fwd_buf(X->ctx, X, G, B, eps, relu, &Y, &St)) {
      XPUSHs(sv_2mortal(newSViv(PTR2IV(Y)))); XPUSHs(sv_2mortal(newSViv(PTR2IV(St))));
    }
  }

void
_tensor_bn_bwd_buf(x_sv, dy_sv, g_sv, st_sv, yr_sv)
    SV *x_sv
    SV *dy_sv
    SV *g_sv
    SV *st_sv
    SV *yr_sv
  PPCODE:
  {
    /* backward de BatchNorm: (dX, dGamma, dBeta) o lista vacía */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *dY = sv_to_tensor_raw(dy_sv), *G = sv_to_tensor_raw(g_sv);
    MT_Tensor *St = sv_to_tensor_raw(st_sv), *Yr = SvOK(yr_sv) ? sv_to_tensor_raw(yr_sv) : NULL;
    MT_Tensor *dX = NULL, *dG = NULL, *dB = NULL;
    if (X && X->ctx && mt_bn_bwd_buf(X->ctx, X, dY, G, St, Yr, &dX, &dG, &dB)) {
      XPUSHs(sv_2mortal(newSViv(PTR2IV(dX)))); XPUSHs(sv_2mortal(newSViv(PTR2IV(dG)))); XPUSHs(sv_2mortal(newSViv(PTR2IV(dB))));
    }
  }

SV *
_tensor_chsum_buf(x_sv)
    SV *x_sv
  CODE:
  {
    /* suma por canal (último eje) con reducción paralela; undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *S = (X && X->ctx) ? mt_chsum_buf(X->ctx, X) : NULL;
    RETVAL = S ? newSViv(PTR2IV(S)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_affine_ch_buf(x_sv, s_sv, b_sv)
    SV *x_sv
    SV *s_sv
    SV *b_sv
  CODE:
  {
    /* y = x·s[c] + b[c] en GPU; undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *S = sv_to_tensor_raw(s_sv), *Bv = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = (X && X->ctx) ? mt_affine_ch_buf(X->ctx, X, S, Bv) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_dropout_buf(x_sv, p, seed)
    SV *x_sv
    float p
    UV seed
  CODE:
  {
    /* dropout invertido en GPU (máscara por hash de la semilla); undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *Y = (X && X->ctx) ? mt_dropout_buf(X->ctx, X, p, (uint32_t)seed) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_softmax_buf(x_sv, g_sv)
    SV *x_sv
    SV *g_sv
  CODE:
  {
    /* softmax por el último eje en GPU: g undef = forward (Y); si no, x es Y y devuelve dX. undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *G = SvOK(g_sv) ? sv_to_tensor_raw(g_sv) : NULL;
    MT_Tensor *O = (X && X->ctx) ? mt_softmax_buf(X->ctx, X, G) : NULL;
    RETVAL = O ? newSViv(PTR2IV(O)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_softmax_ce_buf(z_sv, t_sv, m_sv, sparse, inv_den)
    SV *z_sv
    SV *t_sv
    SV *m_sv
    int sparse
    float inv_den
  PPCODE:
  {
    /* entropía cruzada fusionada: devuelve (dZ, part [R,2]) o lista vacía si no aplica */
    MT_Tensor *Z = sv_to_tensor_raw(z_sv), *T = sv_to_tensor_raw(t_sv);
    MT_Tensor *M = SvOK(m_sv) ? sv_to_tensor_raw(m_sv) : NULL;
    MT_Tensor *dZ = NULL, *Pt = NULL;
    if (Z && Z->ctx && T && mt_softmax_ce_buf(Z->ctx, Z, T, M, sparse, inv_den, &dZ, &Pt)) {
      XPUSHs(sv_2mortal(newSViv(PTR2IV(dZ))));
      XPUSHs(sv_2mortal(newSViv(PTR2IV(Pt))));
    }
  }

SV *
_tensor_pool2d_buf(x_sv, dy_sv, mode, kh, kw, sh, sw, pT, pL, OH, OW, incl)
    SV *x_sv
    SV *dy_sv
    int mode
    int kh
    int kw
    int sh
    int sw
    int pT
    int pL
    int OH
    int OW
    int incl
  CODE:
  {
    /* pooling max (0) / average (1) en GPU; dy undef = forward, si no backward (dX). undef si no aplica */
    MT_Tensor *X  = sv_to_tensor_raw(x_sv);
    MT_Tensor *dY = SvOK(dy_sv) ? sv_to_tensor_raw(dy_sv) : NULL;
    MT_Tensor *O  = (X && X->ctx) ? mt_pool2d_buf(X->ctx, X, dY, mode, kh, kw, sh, sw, pT, pL, OH, OW, incl) : NULL;
    RETVAL = O ? newSViv(PTR2IV(O)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_deconv2d_bwd_buf(x_sv, w_sv, dy_sv, sH, sW, pT, pL, pB, pR)
    SV *x_sv
    SV *w_sv
    SV *dy_sv
    int sH
    int sW
    int pT
    int pL
    int pB
    int pR
  PPCODE:
  {
    /* fase C.3: backward de la transpuesta en GPU. (dX, dW) o lista vacía si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *K = sv_to_tensor_raw(w_sv), *D = sv_to_tensor_raw(dy_sv);
    MT_Tensor *oX = NULL, *oW = NULL;
    if (X && K && D && X->ctx && mt_deconv2d_bwd_buf(X->ctx, X, K, D, sH, sW, pT, pL, pB, pR, &oX, &oW)) {
      EXTEND(SP, 2);
      PUSHs(sv_2mortal(newSViv(PTR2IV(oX))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(oW))));
    }
  }

#ifdef MF_BACKEND_METAL   /* ajustes exclusivos de Metal (mf_backend_metal.h) */

int
conv_backend(v = -1)
    int v
  CODE:
    /* 1: MPSGraph para conv (si está disponible); 0: kernels propios. -1: solo consulta */
    RETVAL = mf_conv_backend(v);
  OUTPUT:
    RETVAL

unsigned long
mpsg_conv_hits()
  CODE:
    RETVAL = mf_mpsg_conv_hits();
  OUTPUT:
    RETVAL

int
deconv_backend(v = -1)
    int v
  CODE:
    /* 1: deconv con MPSGraph; 0: kernels propios. -1: solo consulta */
    RETVAL = mf_deconv_backend(v);
  OUTPUT:
    RETVAL

int
in_backend(v = -1)
    int v
  CODE:
    /* 1: backward de InstanceNorm con MPSGraph; 0: kernel propio. -1: solo consulta */
    RETVAL = mf_in_backend(v);
  OUTPUT:
    RETVAL

#endif /* MF_BACKEND_METAL */

void
gpu_prof(on)
    int on
  CODE:
    /* 1: activa (y reinicia) el perfil de GPU por etiqueta; 2: por op (cada op en su command buffer, etiquetado con
       la función que la encola; el tiempo de pared deja de ser representativo); 0: lo detiene */
    mf_gpu_prof(on);

void
gpu_prof_label(lab)
    const char *lab
  CODE:
    mf_gpu_prof_label(lab);

SV *
gpu_prof_report()
  CODE:
  {
    /* { etiqueta => [ms_gpu_total, n_command_buffers] } (llamar después de sincronizar) */
    HV *hv = newHV();
    int k = mf_gpu_prof_snapshot();
    for (int i = 0; i < k; ++i) {
      double ms = 0; int n = 0;
      const char *lab = mf_gpu_prof_entry(i, &ms, &n);
      if (!lab) continue;
      AV *av = newAV();
      av_push(av, newSVnv(ms));
      av_push(av, newSViv(n));
      hv_store(hv, lab, (I32)strlen(lab), newRV_noinc((SV*)av), 0);
    }
    RETVAL = newRV_noinc((SV*)hv);
  }
  OUTPUT:
    RETVAL

SV *
gpu_prof_timeline()
  CODE:
  {
    /* [ [etiqueta, envío, inicio GPU, fin GPU], ... ] en segundos del reloj del sistema, ordenado por inicio
       (llamar después de sincronizar; host_time() da la misma base) */
    AV *out = newAV();
    int k = mf_gpu_prof_tl_snapshot();
    for (int i = 0; i < k; ++i) {
      double tc = 0, ts = 0, te = 0;
      const char *lab = mf_gpu_prof_tl_entry(i, &tc, &ts, &te);
      if (!lab) continue;
      AV *e = newAV();
      av_push(e, newSVpv(lab, 0)); av_push(e, newSVnv(tc)); av_push(e, newSVnv(ts)); av_push(e, newSVnv(te));
      av_push(out, newRV_noinc((SV*)e));
    }
    RETVAL = newRV_noinc((SV*)out);
  }
  OUTPUT:
    RETVAL

double
host_time()
  CODE:
    RETVAL = mf_host_time();
  OUTPUT:
    RETVAL

#ifdef MF_BACKEND_METAL   /* ajustes exclusivos de Metal (mf_backend_metal.h) */

int
dw_nchw(v = -1)
    int v
  CODE:
    /* dW de conv en MPSGraph: 0 = NHWC/HWIO (por defecto); 1 = NCHW/OIHW; 2 = como forward conv */
    RETVAL = mf_dw_nchw(v);
  OUTPUT:
    RETVAL

int
mpsg_available()
  CODE:
    RETVAL = mf_mpsg_available();
  OUTPUT:
    RETVAL

#endif /* MF_BACKEND_METAL */

void
_tensor_masked_loss_buf(p_sv, t_sv, m_sv, beta)
    SV *p_sv
    SV *t_sv
    SV *m_sv
    double beta
  PPCODE:
  {
    /* pérdida combinada (MSE enmascarado + beta·gradientes espaciales) en GPU: (dP, part) o lista vacía */
    MT_Tensor *P = sv_to_tensor_raw(p_sv), *T = sv_to_tensor_raw(t_sv), *M = sv_to_tensor_raw(m_sv);
    MT_Tensor *D = NULL, *G = NULL;
    if (P && T && M && P->ctx && mt_masked_loss_buf(P->ctx, P, T, M, (float)beta, &D, &G)) {
      EXTEND(SP, 2);
      PUSHs(sv_2mortal(newSViv(PTR2IV(D))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(G))));
    }
  }

SV *
_tensor_l2norm_ch_buf(x_sv, g_sv, eps)
    SV *x_sv
    SV *g_sv
    double eps
  CODE:
  {
    /* normalización L2 por píxel sobre canales: g undef = forward; g = dY => backward (dV). undef si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *G = SvOK(g_sv) ? sv_to_tensor_raw(g_sv) : NULL;
    MT_Tensor *Y = (X && X->ctx) ? mt_l2norm_ch_buf(X->ctx, X, G, (float)eps) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_optim_step(w_av, g_av, m_av, v_av, c1_av, c2_av, mode, lr, b1, b2, eps, wd, mom)
    AV *w_av
    AV *g_av
    AV *m_av
    AV *v_av
    AV *c1_av
    AV *c2_av
    int mode
    float lr
    float b1
    float b2
    float eps
    float wd
    float mom
  PPCODE:
  {
    /* optimizador fusionado: todos los parámetros en un command buffer. Devuelve (w'..., m'..., v'...) o () */
    int np = (int)(av_len(w_av) + 1);
    if (np > 0 && av_len(g_av) + 1 == np && av_len(m_av) + 1 == np && av_len(v_av) + 1 == np
        && av_len(c1_av) + 1 == np && av_len(c2_av) + 1 == np) {
      MT_Tensor **W = (MT_Tensor**)calloc(np * 7, sizeof(MT_Tensor*));
      float *c1 = (float*)calloc(np * 2, sizeof(float));
      if (W && c1) {
        MT_Tensor **G = W + np, **M = W + 2*np, **V = W + 3*np, **Wo = W + 4*np, **Mo = W + 5*np, **Vo = W + 6*np;
        float *c2 = c1 + np;
        void *ctx = NULL;
        for (int k = 0; k < np; ++k) {
          SV **e;
          e = av_fetch(w_av, k, 0); W[k] = e ? sv_to_tensor_raw(*e) : NULL;
          e = av_fetch(g_av, k, 0); G[k] = e ? sv_to_tensor_raw(*e) : NULL;
          e = av_fetch(m_av, k, 0); M[k] = e ? sv_to_tensor_raw(*e) : NULL;
          e = av_fetch(v_av, k, 0); V[k] = e ? sv_to_tensor_raw(*e) : NULL;
          e = av_fetch(c1_av, k, 0); c1[k] = e ? (float)SvNV(*e) : 1.0f;
          e = av_fetch(c2_av, k, 0); c2[k] = e ? (float)SvNV(*e) : 1.0f;
          if (W[k] && !ctx) ctx = W[k]->ctx;
        }
        if (ctx && mt_optim_step_multi(ctx, np, W, G, M, V, c1, c2, mode, lr, b1, b2, eps, wd, mom, Wo, Mo, Vo)) {
          EXTEND(SP, 3 * np);
          for (int k = 0; k < np; ++k) PUSHs(sv_2mortal(newSViv(PTR2IV(Wo[k]))));
          for (int k = 0; k < np; ++k) PUSHs(sv_2mortal(newSViv(PTR2IV(Mo[k]))));
          for (int k = 0; k < np; ++k) PUSHs(sv_2mortal(newSViv(PTR2IV(Vo[k]))));
        }
      }
      free(W); free(c1);
    }
  }

SV *
_tensor_gather_rows(t_sv, idx_packed)
    SV *t_sv
    SV *idx_packed
  CODE:
  {
    /* paso 3a: embedding. idx_packed = pack('l*', ...) (validado en Perl); undef si no aplica */
    MT_Tensor *T = sv_to_tensor_raw(t_sv);
    STRLEN len; const char *p = SvPV(idx_packed, len);
    MT_Tensor *Y = (T && T->ctx && len >= sizeof(int)) ? mt_gather_rows_buf(T->ctx, T, (const int*)p, len / sizeof(int)) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_scatter_rows_idx(g_sv, idx_packed, V)
    SV *g_sv
    SV *idx_packed
    int V
  CODE:
  {
    /* backward del embedding: arma el CSR en C a partir de los índices (pack 'l*'); antes se armaba en Perl
       (~0,5 ms por paso con 2048 índices). Índice fuera de 0..V-1: croak. undef si la GPU no aplica. */
    MT_Tensor *G = sv_to_tensor_raw(g_sv);
    STRLEN li; const int *ix = (const int*)SvPV(idx_packed, li);
    const size_t n = li / sizeof(int);
    MT_Tensor *Y = NULL;
    if (G && G->ctx && V > 0 && n > 0) {
      int *off = (int*)calloc((size_t)V + 1, sizeof(int)), *pos = (int*)malloc(n * sizeof(int)), *fill = (int*)malloc((size_t)V * sizeof(int));
      if (!off || !pos || !fill) { free(off); free(pos); free(fill); croak("scatter_rows: sin memoria"); }
      for (size_t k = 0; k < n; ++k) {
        if (ix[k] < 0 || ix[k] >= V) { int b = ix[k]; free(off); free(pos); free(fill); croak("scatter_rows: índice %d fuera de 0..%d", b, V - 1); }
        off[ix[k] + 1]++;
      }
      for (int v = 1; v <= V; ++v) off[v] += off[v - 1];
      memcpy(fill, off, (size_t)V * sizeof(int));
      for (size_t k = 0; k < n; ++k) pos[fill[ix[k]]++] = (int)k;
      Y = mt_scatter_rows_buf(G->ctx, G, off, pos, (size_t)V);
      free(off); free(pos); free(fill);
    }
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

UV
_tensor_nbytes(t_sv)
    SV *t_sv
  CODE:
    /* bytes del tensor (para la contabilidad del contexto sin pedir la forma desde Perl) */
    {
      MT_Tensor *T = (t_sv && SvOK(t_sv)) ? INT2PTR(MT_Tensor*, SvIV(t_sv)) : NULL;
      RETVAL = T ? (UV)T->nbytes : 0;
    }
  OUTPUT:
    RETVAL

SV *
_tensor_scatter_rows(g_sv, off_packed, pos_packed, V)
    SV *g_sv
    SV *off_packed
    SV *pos_packed
    int V
  CODE:
  {
    /* paso 3a: backward del embedding con CSR (off: V+1 enteros, pos: n enteros) */
    MT_Tensor *G = sv_to_tensor_raw(g_sv);
    STRLEN lo, lp; const char *po = SvPV(off_packed, lo); const char *pp = SvPV(pos_packed, lp);
    MT_Tensor *Y = NULL;
    if (G && G->ctx && V > 0 && lo == (STRLEN)(V + 1) * sizeof(int))
      Y = mt_scatter_rows_buf(G->ctx, G, (const int*)po, (const int*)pp, (size_t)V);
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_layernorm_fwd(x_sv, g_sv, b_sv, eps)
    SV *x_sv
    SV *g_sv
    SV *b_sv
    float eps
  PPCODE:
  {
    /* paso 3a: LayerNorm (último eje). Devuelve (Y, media, 1/std) o lista vacía si no aplica */
    MT_Tensor *X = sv_to_tensor_raw(x_sv);
    MT_Tensor *G = SvOK(g_sv) ? sv_to_tensor_raw(g_sv) : NULL;
    MT_Tensor *B = SvOK(b_sv) ? sv_to_tensor_raw(b_sv) : NULL;
    MT_Tensor *Y = NULL, *M = NULL, *R = NULL;
    if (X && X->ctx && mt_layernorm_fwd_buf(X->ctx, X, G, B, eps, &Y, &M, &R)) {
      EXTEND(SP, 3);
      PUSHs(sv_2mortal(newSViv(PTR2IV(Y))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(M))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(R))));
    }
  }

SV *
_tensor_layernorm_bwd(x_sv, dy_sv, g_sv, m_sv, r_sv)
    SV *x_sv
    SV *dy_sv
    SV *g_sv
    SV *m_sv
    SV *r_sv
  CODE:
  {
    MT_Tensor *X = sv_to_tensor_raw(x_sv), *dY = sv_to_tensor_raw(dy_sv);
    MT_Tensor *G = SvOK(g_sv) ? sv_to_tensor_raw(g_sv) : NULL;
    MT_Tensor *M = sv_to_tensor_raw(m_sv), *R = sv_to_tensor_raw(r_sv);
    MT_Tensor *Y = (X && dY && M && R && X->ctx) ? mt_layernorm_bwd_buf(X->ctx, X, dY, G, M, R) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

void
_tensor_rnn_seq_fwd(xp_sv, u_sv, bh_sv, cell, reverse, N, L, H)
    SV *xp_sv
    SV *u_sv
    SV *bh_sv
    int cell
    int reverse
    int N
    int L
    int H
  PPCODE:
  {
    /* LSTM / GRU fusionadas: (Hs, Cache) o lista vacía si el backend no la tiene */
    MT_Tensor *Xp = sv_to_tensor_raw(xp_sv), *U = sv_to_tensor_raw(u_sv);
    MT_Tensor *Bh = SvOK(bh_sv) ? sv_to_tensor_raw(bh_sv) : NULL;
    MT_Tensor *Hs = NULL, *Ca = NULL;
    if (Xp && U && Xp->ctx && mt_rnn_seq_fwd_buf(Xp->ctx, Xp, U, Bh, cell, reverse, N, L, H, &Hs, &Ca)) {
      EXTEND(SP, 2);
      PUSHs(sv_2mortal(newSViv(PTR2IV(Hs))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(Ca))));
    }
  }

void
_tensor_rnn_seq_bwd(dh_sv, ca_sv, u_sv, cell, reverse, N, L, H)
    SV *dh_sv
    SV *ca_sv
    SV *u_sv
    int cell
    int reverse
    int N
    int L
    int H
  PPCODE:
  {
    MT_Tensor *dH = sv_to_tensor_raw(dh_sv), *Ca = sv_to_tensor_raw(ca_sv), *U = sv_to_tensor_raw(u_sv);
    MT_Tensor *dX = NULL, *dZ = NULL;
    if (dH && Ca && U && Ca->ctx && mt_rnn_seq_bwd_buf(Ca->ctx, dH, Ca, U, cell, reverse, N, L, H, &dX, &dZ)) {
      EXTEND(SP, 2);
      PUSHs(sv_2mortal(newSViv(PTR2IV(dX))));
      PUSHs(sv_2mortal(newSViv(PTR2IV(dZ))));
    }
  }

SV *
_tensor_bmm(a_sv, b_sv, ta = 0, tb = 0)
    SV *a_sv
    SV *b_sv
    int ta
    int tb
  CODE:
  {
    /* paso 1d: matmul por lotes en GPU (MPS) con transpuestas; undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv), *B = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = (A && B && A->ctx) ? mt_bmm_buf(A->ctx, A, B, ta, tb) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_permute(a_sv, perm_av)
    SV *a_sv
    AV *perm_av
  CODE:
  {
    /* paso 1d: permute de ejes en GPU; undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv);
    int perm[8], np = (int)(av_len(perm_av) + 1);
    MT_Tensor *Y = NULL;
    if (A && A->ctx && np == A->ndims && np >= 1 && np <= 8) {
      for (int i = 0; i < np; ++i) { SV **e = av_fetch(perm_av, i, 0); perm[i] = e ? (int)SvIV(*e) : -1; }
      Y = mt_permute_buf(A->ctx, A, perm);
    }
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_reduce(a_sv, axes_mask, op, keepdims = 0)
    SV *a_sv
    int axes_mask
    int op
    int keepdims
  CODE:
  {
    /* paso 1c: reducción por ejes en GPU (op: 0 sum, 1 mean, 2 max, 3 min); undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv);
    MT_Tensor *Y = (A && A->ctx) ? mt_reduce_buf(A->ctx, A, (unsigned)axes_mask, op, keepdims) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_ew_unary(a_sv, op, alpha = 0.0)
    SV *a_sv
    int op
    float alpha
  CODE:
  {
    /* paso 1b: unario en GPU para cualquier forma (op: 0 exp .. 13 reciprocal); undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv);
    MT_Tensor *Y = (A && A->ctx) ? mt_ew_unary_buf(A->ctx, A, op, alpha) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_ew_bcast(a_sv, b_sv, op)
    SV *a_sv
    SV *b_sv
    int op
  CODE:
  {
    /* paso 1a: binario con broadcast NumPy en GPU (op: 0 add .. 9 eq); undef si no aplica */
    MT_Tensor *A = sv_to_tensor_raw(a_sv), *B = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = (A && B && A->ctx) ? mt_ew_bcast_buf(A->ctx, A, B, op) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_bias_add(a_sv, b_sv)
    SV *a_sv
    SV *b_sv
  CODE:
  {
    /* fase 2: A[...,C] + b[C] en GPU sobre buffers (devuelve undef si no aplica: el llamador cae a CPU) */
    MT_Tensor *A = sv_to_tensor_raw(a_sv), *B = sv_to_tensor_raw(b_sv);
    MT_Tensor *Y = (A && B && A->ctx) ? mt_eltwise_binary_buf(A->ctx, A, B, 5) : NULL;
    RETVAL = Y ? newSViv(PTR2IV(Y)) : &PL_sv_undef;
  }
  OUTPUT:
    RETVAL

int
_tensor_pending(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *t = (tensor_sv && SvOK(tensor_sv)) ? INT2PTR(MT_Tensor*, SvIV(tensor_sv)) : NULL;
    RETVAL = (t && t->pending) ? 1 : 0;   /* no sincroniza */
  }
  OUTPUT:
    RETVAL

int
_tensor_storage(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *t = (tensor_sv && SvOK(tensor_sv)) ? INT2PTR(MT_Tensor*, SvIV(tensor_sv)) : NULL;
    RETVAL = t ? t->storage : -1;   /* 0 HOST, 1 METAL, 2 VIEW */
  }
  OUTPUT:
    RETVAL

int
_tensor_has_metal_buf(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *t = (tensor_sv && SvOK(tensor_sv)) ? INT2PTR(MT_Tensor*, SvIV(tensor_sv)) : NULL;
    RETVAL = (t && t->dev_buf) ? 1 : 0;
  }
  OUTPUT:
    RETVAL

UV
device_allocated_bytes(ctx_sv)
    SV *ctx_sv
  CODE:
  {
    void *ctx_ptr = NULL;
    if (SvROK(ctx_sv) && SvTYPE(SvRV(ctx_sv)) == SVt_PVHV) {
        SV **svp = hv_fetch((HV*)SvRV(ctx_sv), "_native_context", strlen("_native_context"), 0);
        if (svp && *svp) ctx_ptr = INT2PTR(void*, SvIV(*svp));
    } else {
        ctx_ptr = INT2PTR(void*, SvIV(ctx_sv));
    }
    RETVAL = (UV)mf_device_allocated_bytes(ctx_ptr);
  }
  OUTPUT:
    RETVAL




int
is_available()
  CODE:
    RETVAL = mf_backend_available();
  OUTPUT:
    RETVAL

int
initialize()
  CODE:
    RETVAL = mf_backend_init();
  OUTPUT:
    RETVAL

void
finalize()
  CODE:
    mf_backend_finalize();
    

void
mf_flush_last_cb()
  CODE:
    mf_flush_last_cb();

int
mf_get_auto_sync()
  CODE:
    RETVAL = mf_get_auto_sync();
  OUTPUT:
    RETVAL

void
mf_set_auto_sync(v)
    int v
  CODE:
    mf_set_auto_sync(v);

void
mf_set_auto_sync_logged(v)
    int v
  CODE:
    mf_set_auto_sync_logged(v);

void
mf_prewarm_all(ctx_sv, do_sync = 1)
    SV *ctx_sv
    int do_sync
  CODE:
  {
    void *ctx_ptr = NULL;
    if (SvROK(ctx_sv) && SvTYPE(SvRV(ctx_sv)) == SVt_PVHV) {
        HV *hv = (HV*)SvRV(ctx_sv);
        SV **svp = hv_fetch(hv, "_native_context", 15, 0);
        if (svp && *svp) ctx_ptr = INT2PTR(void*, SvIV(*svp));
    } else {
        ctx_ptr = INT2PTR(void*, SvIV(ctx_sv));
    }
    if (!ctx_ptr) croak("mf_prewarm_all: ctx nulo");
    mf_prewarm_all_ctx(ctx_ptr, do_sync);
  }


AV *
list_devices()
  CODE:
  {
    RETVAL = newAV();
    sv_2mortal((SV*)RETVAL);

    void *devices = mf_devices_get();
    if (devices) {
      int n = get_device_count_impl(devices);
      int i;
      for (i = 0; i < n; ++i) {
        HV *info = newHV();

        /* name */
        {
          const char *name = get_device_name_impl(devices, i);
          if (name) {
            hv_store(info, "name", 4, newSVpv(name, 0), 0);
            free_device_name_impl(name);
          }
        }

        /* memory */
        {
          UV mem = (UV)get_device_memory_impl(devices, i);
          hv_store(info, "memory", 6, newSVuv(mem), 0);
        }

        /* is_discrete */
        {
          IV disc = (IV)get_device_is_discrete_impl(devices, i);
          hv_store(info, "is_discrete", 11, newSViv(disc), 0);
        }
        hv_store(info, "headless", 8, newSViv((IV)get_device_is_headless_impl(devices, i)), 0);
        hv_store(info, "unified_memory", 14, newSViv((IV)get_device_has_unified_memory_impl(devices, i)), 0);

        av_push(RETVAL, newRV_noinc((SV*)info));
      }
      mf_devices_release(devices);
    }
  }
  OUTPUT:
    RETVAL

SV *
_create_metal_context(device_id = 0)
    int device_id
  CODE:
  {
    void *ctx = mf_context_create(device_id);
    if (!ctx) {
      croak("mf_context_create failed (device_id=%d)", device_id);
    }
    RETVAL = newSViv(PTR2IV(ctx));
  }
  OUTPUT:
    RETVAL

void
_destroy_metal_context(ctx_sv)
    SV *ctx_sv
  CODE:
  {
    if (!ctx_sv || !SvOK(ctx_sv)) XSRETURN_EMPTY;
    mf_context_destroy(INT2PTR(void*, SvIV(ctx_sv)));
  }


SV *
_create_tensor_from_array_nd(AV *input_av, SV *ctx_sv, AV *shape_av)
  CODE:
  {
    /* 1) shape → total elems */
    const size_t total = _product_of_shape(shape_av);
    size_t inN = av_len(input_av) + 1;
    if (inN != total)
        croak("from_array_nd: data length (%zu) != shape product (%zu)", inN, total);

    /* 2) copiar datos Perl -> buffer host */
    float *buf = (float *)malloc(total * sizeof(float));
    if (!buf) croak("OOM");
    for (size_t i = 0; i < total; ++i) {
        SV **svp = av_fetch(input_av, (SSize_t)i, 0);
        buf[i] = svp ? (float)SvNV(*svp) : 0.0f;
    }

    /* 3) crear tensor nativo */
    MT_Tensor *T = (MT_Tensor *)calloc(1, sizeof(MT_Tensor));
    if (!T) {
        free(buf);
        croak("OOM tensor");
    }

    /* 4) dims */
    SSize_t nd = av_len(shape_av) + 1;
    T->ndims = (int)nd;
    for (SSize_t i = 0; i < nd; ++i) {
        SV **svp = av_fetch(shape_av, i, 0);
        T->dims[i] = (int64_t)SvIV(*svp);
    }

    /* 5) data en CPU */
    T->data      = buf;
    T->owns_data = 1;

    /* 6) ctx: puede venir como objeto o como IV */
    void *ctx_ptr = NULL;
    if (SvROK(ctx_sv)) {
        ctx_ptr = INT2PTR(void*, SvIV(SvRV(ctx_sv)));
    } else {
        ctx_ptr = INT2PTR(void*, SvIV(ctx_sv));
    }
    T->ctx = ctx_ptr;

    /* 7) nbytes correctos */
    T->nbytes = total * sizeof(float);

    /* 8) sin buffer GPU todavía */
    T->dev_buf = NULL;
    T->owner     = NULL;

    /* 9) devolver puntero */
    mt_tensor_promote_device(T);   /* fase 1b: almacenamiento en MTLBuffer Shared */
    RETVAL = newSViv(PTR2IV(T));
  }
  OUTPUT:
    RETVAL

SV *
_create_tensor_from_packed_f32(ctx_sv, shape_av, data_sv)
    SV *ctx_sv
    AV *shape_av
    SV *data_sv
  CODE:
  {
    const size_t total = _product_of_shape(shape_av);
    const size_t need_bytes = total * sizeof(float);

    STRLEN nbytes = 0;
    const char *src = SvPVbyte(data_sv, nbytes);   

    if (nbytes < need_bytes) {
      croak("from_packed_f32: buffer too small: got %lu, need %lu",
            (unsigned long)nbytes, (unsigned long)need_bytes);
    }

    float *buf = (float*)malloc(need_bytes);
    if (!buf) croak("OOM");
    memcpy(buf, (const void*)src, need_bytes);

    MT_Tensor *T = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!T) { free(buf); croak("OOM tensor"); }

    SSize_t nd = av_len(shape_av) + 1;
    if (nd > (SSize_t)(sizeof(T->dims)/sizeof(T->dims[0]))) {
      free(buf);
      croak("from_packed_f32: ndims=%ld exceeds internal limit", (long)nd);
    }
    T->ndims = (int)nd;
    for (SSize_t i=0; i<nd; ++i) {
      SV **svp = av_fetch(shape_av, i, 0);
      T->dims[i] = (int)SvIV(*svp);
    }

    T->data = buf;
    T->nbytes = need_bytes;   /* B3: no depender de promote (CPU no promueve) */
    T->owns_data = 1;    
    T->owner = NULL;

    // soporte  hash bendecido e IV plano
    void *ctx_ptr = NULL;

    if (SvROK(ctx_sv) && SvTYPE(SvRV(ctx_sv)) == SVt_PVHV) {
        HV *hv = (HV*)SvRV(ctx_sv);
        SV **svp = hv_fetch(hv, "_native_context", 15, 0);
        if (svp && *svp)
            ctx_ptr = INT2PTR(void*, SvIV(*svp));
    } else {
        ctx_ptr = INT2PTR(void*, SvIV(ctx_sv));
    }

    if (!ctx_ptr)
        croak("create_tensor_from_packed_f32: contexto inválido o nulo");

    T->ctx = ctx_ptr;

    //fprintf(stderr, "[DEBUG] create_tensor_from_packed_f32: ctx_sv=%p ctx_ptr=%p\n", ctx_sv, ctx_ptr);
    mt_tensor_promote_device(T);   /* fase 1b: almacenamiento en MTLBuffer Shared */
    RETVAL = newSViv(PTR2IV(T));
  }
  OUTPUT:
    RETVAL


SV *
_make_gpu_buffer_from_host(SV *ctx_sv, SV *tensor_sv)
  CODE:
  {
      void *ctx_ptr = NULL;
      MT_Tensor *t  = NULL;

      /* === 1. Contexto === */
      if (SvROK(ctx_sv) && SvTYPE(SvRV(ctx_sv)) == SVt_PVHV) {
          HV *hv = (HV *)SvRV(ctx_sv);
          SV **svp = hv_fetch(hv, "_native_context", strlen("_native_context"), 0);
          if (svp && *svp) ctx_ptr = INT2PTR(void*, SvIV(*svp));
      } else {
          ctx_ptr = INT2PTR(void*, SvIV(ctx_sv));
      }

      /* === 2. Tensor === */
      if (SvROK(tensor_sv) && SvTYPE(SvRV(tensor_sv)) == SVt_PVHV) {
          HV *hv = (HV *)SvRV(tensor_sv);
          SV **svp = hv_fetch(hv, "_native_tensor", strlen("_native_tensor"), 0);
          if (svp && *svp) t = (MT_Tensor *)SvIV(*svp);
      } else if (SvROK(tensor_sv)) {
          t = (MT_Tensor *)SvIV(SvRV(tensor_sv));
      } else {
          t = (MT_Tensor *)SvIV(tensor_sv);
      }

      //fprintf(stderr, "[DEBUG] _make_gpu_buffer_from_host: ctx_ptr=%p tensor=%p data=%p\n",
      //        ctx_ptr, t, (t ? t->data : NULL));

      if (!ctx_ptr) croak("_make_gpu_buffer_from_host: ctx nulo");
      if (!t) croak("_make_gpu_buffer_from_host: tensor nulo");

      /* === 3. Comprobación previa === */
      if (!t->data) {
          //fprintf(stderr, "[WARN] tensor->data es NULL, creando buffer vacío de debug\n");
      }

      size_t numel = 1;
      for (int i = 0; i < t->ndims; ++i)
          numel *= (size_t)t->dims[i];
      size_t bytes = numel * sizeof(float);
      if (bytes == 0) bytes = 4; // evita crash por length=0

      /* === 4. Idempotente: si ya tiene buffer, no crear otro (fase 0: fuga por forward) === */
      if (t->dev_buf) {
          RETVAL = newSViv(PTR2IV(t->dev_buf));
      } else {
          /* sin datos en el host: ceros propios del tensor (B3). Antes se pasaba un buffer temporal que se liberaba
           * enseguida; un backend cuyo buffer de dispositivo es el mismo del host (CPU) quedaría apuntando a él. */
          if (!t->data) {
              t->data = (float*)calloc(1, bytes);
              if (!t->data) croak("_make_gpu_buffer_from_host: OOM");
              if (t->storage == MT_STORAGE_HOST) t->owns_data = 1;
          }
          void *buf = mt_make_gpu_buffer_from_host(ctx_ptr, (void*)t->data, bytes);
          if (!buf) croak("_make_gpu_buffer_from_host: fallo al crear buffer GPU");

          /* === 5. Guardar (owns_data no se toca: el host sigue siendo del tensor) === */
          t->dev_buf = buf;
          t->ctx       = ctx_ptr;
          t->nbytes    = bytes;
          RETVAL = newSViv(PTR2IV(buf));
      }
  }
  OUTPUT:
    RETVAL



AV *
_get_tensor_shape_nd(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *T = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
    if (!T) croak("_get_tensor_shape_nd: null tensor");
    AV *out = newAV();
    av_extend(out, T->ndims - 1);
    for (int i=0; i<T->ndims; ++i) {
      av_store(out, i, newSViv(T->dims[i]));
    }
    RETVAL = out;
  }
  OUTPUT:
    RETVAL

SV *
_tensor_to_array(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *t = mt_tensor_in(INT2PTR(MT_Tensor*, SvIV(tensor_sv)));
    if (!t || !t->data) croak("Invalid tensor");
    if (t->ndims == 1) {
      AV *a = build_perl_array_1d(t->data, t->dims[0]);
      RETVAL = newRV_noinc((SV*)a);
    } else if (t->ndims == 2) {
      AV *a = build_perl_array_2d(t->data, t->dims[0], t->dims[1]);
      RETVAL = newRV_noinc((SV*)a);
    } else if (t->ndims == 4) {
      AV *a = build_perl_array_4d_nhwc(t->data, t->dims[0], t->dims[1], t->dims[2], t->dims[3]);
      RETVAL = newRV_noinc((SV*)a);
    } else {
      croak("Only 1D/2D/4D supported in _tensor_to_array");
    }
  }
  OUTPUT:
    RETVAL

SV *
_tensor_to_packed_f32(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    MT_Tensor *T = mt_tensor_in(INT2PTR(MT_Tensor*, SvIV(tensor_sv)));
    if (!T)
      croak("_tensor_to_packed_f32: tensor nulo (SV no apunta a MT_Tensor)");
    if (!T->data)
      croak("_tensor_to_packed_f32: tensor sin data (probable tensor vacío)");

    /* producto seguro en 64-bit */
    size_t numel = 1;
    if (T->ndims <= 0 || T->ndims > 8) {
      croak("_tensor_to_packed_f32: ndims inválido = %d", T->ndims);
    }
    for (int i = 0; i < T->ndims; ++i) {
      if (T->dims[i] <= 0) {
        croak("_tensor_to_packed_f32: dim[%d] = %lld inválida",
              i, (long long)T->dims[i]);
      }
      numel *= (size_t) T->dims[i];
    }

    size_t bytes = numel * sizeof(float);

    /* copia a SV plano (f32 contiguos, NHWC o lo que sea que tenga el tensor) */
    RETVAL = newSVpvn((const char *)T->data, (STRLEN)bytes);
  }
  OUTPUT:
    RETVAL


SV *
_tensor_debug_as_string(SV *tensor_sv)
  CODE:
  {
      MT_Tensor *t = NULL;
      if (SvROK(tensor_sv)) {
          t = INT2PTR(MT_Tensor*, SvIV(SvRV(tensor_sv)));
      } else {
          t = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
      }

      if (!t) {
          RETVAL = newSVpv("[tensor_debug_as_string] tensor NULL\n", 0);
      } else {
          SV *s = newSVpv("", 0);
          sv_catpv(s, "[tensor_debug_info]\n");
          sv_catpvf(s, "  ndims: %d\n", t->ndims);
          sv_catpv(s, "  dims:");
          for (int i = 0; i < t->ndims && i < 8; ++i)
              sv_catpvf(s, " %lld", (long long)t->dims[i]);
          sv_catpv(s, " \n");
          sv_catpvf(s, "  nbytes: %zu\n", (size_t)t->nbytes);
          sv_catpvf(s, "  ctx_ptr: %p\n", t->ctx);
          sv_catpvf(s, "  dev_buf: %p\n", t->dev_buf);
          RETVAL = s;
      }
  }
  OUTPUT:
      RETVAL


SV *
_tensor_relu_forward(a_sv)
    SV *a_sv
CODE:
{
  /* fase 2: relu sobre buffers (op 6), sin readback ni espera */
  {
    MT_Tensor *Ar = sv_to_tensor_raw(a_sv);
    MT_Tensor *Yg = (Ar && Ar->ctx) ? mt_eltwise_binary_buf(Ar->ctx, Ar, Ar, 6) : NULL;
    if (Yg) { ST(0) = sv_2mortal(newSViv(PTR2IV(Yg))); XSRETURN(1); }
  }
  MT_Tensor *A = sv_to_tensor(a_sv);
  if (!A || !A->data) croak("relu_forward: null tensor");

  size_t total = mt_count_elems(A);
  float *out = (float*)malloc(total*sizeof(float));
  if (!out) croak("oom");

  int used_gpu = 0;   /* la ruta GPU es la de buffers (arriba); aquí solo CPU */
  if (!used_gpu) { /* CPU fallback simple */
      mf_fb_hit("relu");
    for (size_t i=0;i<total;i++) out[i] = A->data[i] > 0.f ? A->data[i] : 0.f;
  }

  MT_Tensor *R = _mt_tensor_from_buf_like(A, out);
  RETVAL = newSViv(PTR2IV(R));
}
OUTPUT:
  RETVAL
  

SV *
_tensor_relu_backward(a_sv, dy_sv)
    SV *a_sv
    SV *dy_sv
  CODE:
  {
    /* fase 2: relu backward sobre buffers (op 7: dy si x>0), sin readback ni espera */
    {
      MT_Tensor *Ar = sv_to_tensor_raw(a_sv), *Dr = sv_to_tensor_raw(dy_sv);
      MT_Tensor *Yg = (Ar && Dr && Ar->ctx && mt_same_shape(Ar, Dr)) ? mt_eltwise_binary_buf(Ar->ctx, Ar, Dr, 7) : NULL;
      if (Yg) { ST(0) = sv_2mortal(newSViv(PTR2IV(Yg))); XSRETURN(1); }
    }
    MT_Tensor *A  = sv_to_tensor(a_sv);
    MT_Tensor *dY = sv_to_tensor(dy_sv);
    if (!A || !A->data || !dY || !dY->data)
      croak("relu_backward: null tensor");
    if (!mt_same_shape(A, dY)) {
      croak("relu_backward: shape mismatch: X[%dD:%lldx%lldx%lldx%lld] vs dY[%dD:%lldx%lldx%lldx%lld]",
            A->ndims,(long long)A->dims[0],(long long)A->dims[1],(long long)A->dims[2],(long long)A->dims[3],
            dY->ndims,(long long)dY->dims[0],(long long)dY->dims[1],(long long)dY->dims[2],(long long)dY->dims[3]);
    }


    const size_t total = mt_count_elems(A);
    float *out = (float*)malloc(total * sizeof(float));
    if (!out) croak("oom");

    int used_gpu = 0;   /* la ruta GPU es la de buffers (arriba); aquí solo CPU */

    if (!used_gpu) {
        mf_fb_hit("relu_backward");
      XSDBG(1, "relu_backward(xs): fallback CPU (total=%zu)", (size_t)total);
      relu_cpu_backward(A->data, dY->data, out, total);
    }

    MT_Tensor *Cout = _mt_tensor_from_buf_like(A, out);
    RETVAL = newSViv(PTR2IV(Cout));
  }
  OUTPUT:
    RETVAL

SV *
_tensor_instance_norm_forward(x_sv, gamma_sv, beta_sv, eps, use_affine)
    SV   *x_sv
    SV   *gamma_sv
    SV   *beta_sv
    double eps
    int  use_affine
  CODE:
  {
    /* fase 2: InstanceNorm sobre buffers (stats + normalización en un CB), sin readback ni espera */
    {
      const char *fc = getenv("AI_METAL_IN_FORCE_CPU");
      MT_Tensor *Xr = sv_to_tensor_raw(x_sv);
      MT_Tensor *Gr = use_affine ? sv_to_tensor_raw(gamma_sv) : NULL;
      MT_Tensor *Br = use_affine ? sv_to_tensor_raw(beta_sv)  : NULL;
      int shp_ok = Xr && Xr->ndims == 4;
      if (shp_ok && use_affine) {
        int64_t C = Xr->dims[3];
        shp_ok = Gr && Br
          && ((Gr->ndims==1 && Gr->dims[0]==C) || (Gr->ndims==4 && Gr->dims[0]==1 && Gr->dims[1]==1 && Gr->dims[2]==1 && Gr->dims[3]==C))
          && ((Br->ndims==1 && Br->dims[0]==C) || (Br->ndims==4 && Br->dims[0]==1 && Br->dims[1]==1 && Br->dims[2]==1 && Br->dims[3]==C));
      }
      if (shp_ok && Xr->ctx && !(fc && *fc && fc[0] != '0')) {
        MT_Tensor *Yg = mt_instance_norm_buf(Xr->ctx, Xr, Gr, Br, (float)eps, use_affine);
        if (Yg) { ST(0) = sv_2mortal(newSViv(PTR2IV(Yg))); XSRETURN(1); }
      }
    }
    MT_Tensor *X = sv_to_tensor(x_sv);
    if (!X || X->ndims != 4) croak("instance_norm: expected NHWC rank-4");
    int N = (int)X->dims[0], H = (int)X->dims[1], W = (int)X->dims[2], C = (int)X->dims[3];

    (void)N; (void)H; (void)W; (void)C;
    {   /* respaldo CPU en C (la ruta GPU es la de buffers, arriba) */
      /* CPU fallback (XS nativo ya validado en tus tests) */
      {
        MT_Tensor *X2 = sv_to_tensor(x_sv);
        MT_Tensor *G2 = use_affine ? sv_to_tensor(gamma_sv) : NULL;
        MT_Tensor *B2 = use_affine ? sv_to_tensor(beta_sv)  : NULL;
        mf_fb_hit("instance_norm");
        MT_Tensor *Y2 = _instance_norm_forward_cpu_impl(X2, G2, B2, eps, use_affine);
        RETVAL = newSViv(PTR2IV(Y2));
      }
    }
  }
  OUTPUT:
    RETVAL

SV *
_tensor_zeros(shape_av, ctx_sv)
    AV *shape_av
    SV *ctx_sv
  CODE:
  {
    MT_Tensor *t = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!t) croak("oom");
    t->ctx = (void*)SvIV(ctx_sv);

    /* leer shape: rango 1..8 (antes se truncaba a 2D sin aviso) */
    SSize_t nd = av_len(shape_av) + 1;
    if (nd <= 0 || nd > 8) { free(t); croak("zeros: rango %d fuera de 1..8", (int)nd); }

    t->ndims = (int)nd;
    for (SSize_t i=0;i<nd;i++) {
      SV **ps = av_fetch(shape_av, i, 0);
      t->dims[i] = (ps && SvOK(*ps)) ? (int64_t)SvIV(*ps) : 0;
      if (t->dims[i] <= 0) { free(t); croak("invalid dim"); }
    }

    size_t total = mt_count_elems(t);
    t->data = (float*)calloc(total, sizeof(float));
    if (!t->data) { free(t); croak("oom"); }
    t->nbytes = total * sizeof(float);   /* B3: no depender de promote (CPU no promueve) */

    mt_tensor_promote_device(t);   /* fase 1b: almacenamiento en MTLBuffer Shared */
    RETVAL = newSViv(PTR2IV(t));
  }
  OUTPUT:
    RETVAL




SV *
_tensor_view_2d_as_nhwc1(t_sv)
    SV *t_sv
  CODE:
  {
    MT_Tensor *A = mt_tensor_in(INT2PTR(MT_Tensor*, SvIV(t_sv)));
    if (!A || !A->data || A->ndims != 2) croak("view_2d_as_nhwc1: expects 2D [B,D]");
    int B = (int)A->dims[0], D = (int)A->dims[1];

    MT_Tensor *V = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!V) croak("OOM");
    MT_ASSIGN(V, A);  /* comparte data/ctx, no copia */
    V->storage = MT_STORAGE_VIEW;   /* vista: no libera data al destruirse */
    V->ndims = 4; V->dims[0] = 1; V->dims[1] = 1; V->dims[2] = B; V->dims[3] = D;
    RETVAL = newSViv(PTR2IV(V));
  }
  OUTPUT:
    RETVAL

SV *
_tensor_view_shape(t_sv, shape_av)
    SV *t_sv
    AV *shape_av
  CODE:
  {
    /* vista con otra forma: comparte data y MTLBuffer (sin copiar ni sincronizar la GPU) */
    MT_Tensor *A = INT2PTR(MT_Tensor*, SvIV(t_sv));
    if (!A) croak("view_shape: tensor nulo");
    int nd = (int)(av_len(shape_av) + 1);
    if (nd < 1 || nd > 8) croak("view_shape: ndims %d fuera de rango", nd);
    int64_t dims[8];
    for (int i = 0; i < nd; ++i) { SV **e = av_fetch(shape_av, i, 0); dims[i] = e ? (int64_t)SvIV(*e) : 0; }
    MT_Tensor *V = mt_tensor_view_shape(A, nd, dims);
    if (!V) croak("view_shape: número de elementos distinto");
    RETVAL = newSViv(PTR2IV(V));
  }
  OUTPUT:
    RETVAL

SV *
_tensor_view_nhwc1_as_2d(t_sv)
    SV *t_sv
  CODE:
  {
    MT_Tensor *A = mt_tensor_in(INT2PTR(MT_Tensor*, SvIV(t_sv)));
    if (!A || !A->data || A->ndims != 4 || A->dims[0] != 1 || A->dims[1] != 1)
      croak("view_nhwc1_as_2d: expects [1,1,B,D]");
    int B = (int)A->dims[2], D = (int)A->dims[3];

    MT_Tensor *V = (MT_Tensor*)calloc(1, sizeof(MT_Tensor));
    if (!V) croak("OOM");
    MT_ASSIGN(V, A);  /* comparte data/ctx, no copia */
    V->storage = MT_STORAGE_VIEW;   /* vista: no libera data al destruirse */
    V->ndims = 2; V->dims[0] = B; V->dims[1] = D;
    RETVAL = newSViv(PTR2IV(V));
  }
  OUTPUT:
    RETVAL

SV *
_tensor_reshape_nd(tensor_sv, shape_av)
    SV *tensor_sv
    AV *shape_av
  CODE:
  {
    /* solo cambia la forma (metadatos): no espera a la GPU. Antes pasaba por mt_tensor_in, que sincroniza,
       y un reshape en medio del forward frenaba el encolado (examples/genomica/06_ops_gpu_telar.pl). */
    MT_Tensor *T = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
    if (!T) croak("reshape_nd: null tensor");

    const size_t curN =
      (size_t)T->dims[0] *
      (size_t)(T->ndims>1 ? T->dims[1] : 1) *
      (size_t)(T->ndims>2 ? T->dims[2] : 1) *
      (size_t)(T->ndims>3 ? T->dims[3] : 1);

    const size_t newN = _product_of_shape(shape_av);
    if (curN != newN) croak("reshape_nd: size mismatch (%zu vs %zu)", curN, newN);

    /* aplica nuevo shape */
    const SSize_t nd = av_len(shape_av) + 1;
    if (nd > 4) {
      /* si MT_Tensor admite más dims, ajústalo aquí */
      croak("reshape_nd: ndims>4 no soportado en esta build");
    }
    T->ndims = (int)nd;
    for (SSize_t i=0; i<nd; ++i) {
      SV **svp = av_fetch(shape_av, i, 0);
      T->dims[i] = (int)SvIV(*svp);
    }

    /* devuelve el mismo puntero (como tus otros XSUBs) */
    RETVAL = newSViv(PTR2IV(T));
  }
  OUTPUT:
    RETVAL

void
tensor_debug_info(SV *tensor_sv)
  CODE:
  {
      MT_Tensor *t = (MT_Tensor *)SvIV(SvRV(tensor_sv));
      if (!t) {
          printf("[tensor_debug_info] tensor nulo\n");
          XSRETURN_EMPTY;
      }

      printf("[tensor_debug_info]\n");
      printf("  ndims: %d\n", t->ndims);
      printf("  dims: ");
      for (int i = 0; i < t->ndims; ++i)
          printf("%d ", (int)t->dims[i]);
      printf("\n");
      printf("  nbytes: %zu\n", t->nbytes);
      printf("  ctx_ptr: %p\n", t->ctx);
      printf("  dev_buf: %p\n", t->dev_buf);
  }



void
_destroy_tensor(tensor_sv)
    SV *tensor_sv
  CODE:
  {
    if (!tensor_sv || !SvOK(tensor_sv)) XSRETURN_EMPTY;
    MT_Tensor *t = INT2PTR(MT_Tensor*, SvIV(tensor_sv));
    if (!t) XSRETURN_EMPTY;
    mt_tensor_free(NULL, t);    /* libera según t->storage (HOST / METAL / VIEW) */
  }

SV *
get_version()
  CODE:
    RETVAL = newSVpv("0.01", 0);
  OUTPUT:
    RETVAL
