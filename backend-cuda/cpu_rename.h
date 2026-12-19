/* cpu_rename.h — renombra los símbolos del contrato (mf_backend.h) con el prefijo cpu_ (C1, 2026-12-06).
 * Lo incluye cpu_bridge.c antes de ../backend-cpu/cpu_impl.c, para que el backend de CPU viva dentro del módulo CUDA
 * sin chocar con cuda_impl.cu: las operaciones que CUDA aún no tiene se calculan con él (puente, ver cuda_impl.cu).
 * Generado desde mf_backend.h (todos sus identificadores mt_*, mf_*, get_device_*_impl, free_device_name_impl y
 * g_mf_*); regenerar si el contrato cambia, con la orden de abajo. */
// perl -ne 'next if m{^\s*(/\*|\*|//)}; s{/\*.*?\*/}{}g; $s{$1}=1 while /\b((?:mt|mf)_\w+|get_device_\w+_impl|free_device_name_impl|g_mf_\w+)\b/g;
//   END { printf "#define %-40s cpu_%s\n", $_, $_ for sort keys %s }' ../mf_backend.h
#ifndef CPU_RENAME_H
#define CPU_RENAME_H
#define free_device_name_impl                    cpu_free_device_name_impl
#define g_mf_buf_make                            cpu_g_mf_buf_make
#define g_mf_buf_promote                         cpu_g_mf_buf_promote
#define g_mf_buf_release                         cpu_g_mf_buf_release
#define g_mf_n_batch_ops                         cpu_g_mf_n_batch_ops
#define g_mf_n_commit                            cpu_g_mf_n_commit
#define g_mf_n_wait                              cpu_g_mf_n_wait
#define g_mf_wait_ms                             cpu_g_mf_wait_ms
#define get_device_count_impl                    cpu_get_device_count_impl
#define get_device_has_unified_memory_impl       cpu_get_device_has_unified_memory_impl
#define get_device_is_discrete_impl              cpu_get_device_is_discrete_impl
#define get_device_is_headless_impl              cpu_get_device_is_headless_impl
#define get_device_memory_impl                   cpu_get_device_memory_impl
#define get_device_name_impl                     cpu_get_device_name_impl
#define mf_add_cache_clear                       cpu_mf_add_cache_clear
#define mf_backend_available                     cpu_mf_backend_available
#define mf_backend_finalize                      cpu_mf_backend_finalize
#define mf_backend_init                          cpu_mf_backend_init
#define mf_batch_flush_c                         cpu_mf_batch_flush_c
#define mf_batch_get                             cpu_mf_batch_get
#define mf_batch_set                             cpu_mf_batch_set
#define mf_context_create                        cpu_mf_context_create
#define mf_context_destroy                       cpu_mf_context_destroy
#define mf_conv_cache_clear                      cpu_mf_conv_cache_clear
#define mf_conv_cache_stats                      cpu_mf_conv_cache_stats
#define mf_device_allocated_bytes                cpu_mf_device_allocated_bytes
#define mf_devices_get                           cpu_mf_devices_get
#define mf_devices_release                       cpu_mf_devices_release
#define mf_fast_paths                            cpu_mf_fast_paths
#define mf_flush_last_cb                         cpu_mf_flush_last_cb
#define mf_get_auto_sync                         cpu_mf_get_auto_sync
#define mf_get_debug                             cpu_mf_get_debug
#define mf_gpu_prof                              cpu_mf_gpu_prof
#define mf_gpu_prof_entry                        cpu_mf_gpu_prof_entry
#define mf_gpu_prof_label                        cpu_mf_gpu_prof_label
#define mf_gpu_prof_snapshot                     cpu_mf_gpu_prof_snapshot
#define mf_gpu_prof_tl_entry                     cpu_mf_gpu_prof_tl_entry
#define mf_gpu_prof_tl_snapshot                  cpu_mf_gpu_prof_tl_snapshot
#define mf_heap_set                              cpu_mf_heap_set
#define mf_heap_stats                            cpu_mf_heap_stats
#define mf_host_time                             cpu_mf_host_time
#define mf_matmul_impl                           cpu_mf_matmul_impl
#define mf_matmul_splitk                         cpu_mf_matmul_splitk
#define mf_prewarm_all_ctx                       cpu_mf_prewarm_all_ctx
#define mf_set_auto_sync                         cpu_mf_set_auto_sync
#define mf_set_auto_sync_logged                  cpu_mf_set_auto_sync_logged
#define mf_set_debug                             cpu_mf_set_debug
#define mt_adam_step_buf                         cpu_mt_adam_step_buf
#define mt_affine_ch_buf                         cpu_mt_affine_ch_buf
#define mt_bmm_buf                               cpu_mt_bmm_buf
#define mt_bn_bwd_buf                            cpu_mt_bn_bwd_buf
#define mt_bn_fwd_buf                            cpu_mt_bn_fwd_buf
#define mt_chsum_buf                             cpu_mt_chsum_buf
#define mt_concat_ch_buf                         cpu_mt_concat_ch_buf
#define mt_conv2d_buf                            cpu_mt_conv2d_buf
#define mt_conv2d_dw_buf                         cpu_mt_conv2d_dw_buf
#define mt_conv2d_dx_buf                         cpu_mt_conv2d_dx_buf
#define mt_conv2d_transpose_buf                  cpu_mt_conv2d_transpose_buf
#define mt_deconv2d_bwd_buf                      cpu_mt_deconv2d_bwd_buf
#define mt_diag_op_cost                          cpu_mt_diag_op_cost
#define mt_dropout_buf                           cpu_mt_dropout_buf
#define mt_eltwise_binary_buf                    cpu_mt_eltwise_binary_buf
#define mt_ew_bcast_buf                          cpu_mt_ew_bcast_buf
#define mt_ew_unary_buf                          cpu_mt_ew_unary_buf
#define mt_gather_rows_buf                       cpu_mt_gather_rows_buf
#define mt_instance_norm_buf                     cpu_mt_instance_norm_buf
#define mt_instance_norm_bwd_buf                 cpu_mt_instance_norm_bwd_buf
#define mt_l2norm_ch_buf                         cpu_mt_l2norm_ch_buf
#define mt_layernorm_bwd_buf                     cpu_mt_layernorm_bwd_buf
#define mt_layernorm_fwd_buf                     cpu_mt_layernorm_fwd_buf
#define mt_make_gpu_buffer_from_host             cpu_mt_make_gpu_buffer_from_host
#define mt_masked_loss_buf                       cpu_mt_masked_loss_buf
#define mt_mse_mask_buf                          cpu_mt_mse_mask_buf
#define mt_optim_step_multi                      cpu_mt_optim_step_multi
#define mt_pad_crop2d_buf                        cpu_mt_pad_crop2d_buf
#define mt_permute_buf                           cpu_mt_permute_buf
#define mt_pool2d_buf                            cpu_mt_pool2d_buf
#define mt_queue_sync                            cpu_mt_queue_sync
#define mt_reduce_buf                            cpu_mt_reduce_buf
#define mt_reduce_ch_buf                         cpu_mt_reduce_ch_buf
#define mt_rnn_seq_bwd_buf                       cpu_mt_rnn_seq_bwd_buf
#define mt_rnn_seq_fwd_buf                       cpu_mt_rnn_seq_fwd_buf
#define mt_scatter_rows_buf                      cpu_mt_scatter_rows_buf
#define mt_slice_ch_buf                          cpu_mt_slice_ch_buf
#define mt_softmax_buf                           cpu_mt_softmax_buf
#define mt_softmax_ce_buf                        cpu_mt_softmax_ce_buf
#define mt_tensor_free                           cpu_mt_tensor_free
#define mt_tensor_in                             cpu_mt_tensor_in
#define mt_tensor_promote_device                 cpu_mt_tensor_promote_device
#define mt_tensor_release_gpu                    cpu_mt_tensor_release_gpu
#define mt_tensor_sync_host                      cpu_mt_tensor_sync_host
#define mt_tensor_view_shape                     cpu_mt_tensor_view_shape
#define mt_upsample2x_buf                        cpu_mt_upsample2x_buf
#endif
