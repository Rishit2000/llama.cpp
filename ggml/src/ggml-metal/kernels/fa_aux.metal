#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;

// =============================================================================
// RocketKV Stage 1 & Stage 2 Native Fused Metal Kernels
// =============================================================================

static inline float rocket_read_k_elem(device const char * row_ptr, int d, int kv_type) {
    switch (kv_type) {
        case GGML_METAL_ROCKET_KV_F16:
            return (float) ((device const half *) row_ptr)[d];
        case GGML_METAL_ROCKET_KV_F32:
            return ((device const float *) row_ptr)[d];
        case GGML_METAL_ROCKET_KV_Q8_0: {
            device const block_q8_0 * blk = (device const block_q8_0 *) row_ptr + (d >> 5);
            return (float) blk->d * (float) blk->qs[d & 31];
        }
        case GGML_METAL_ROCKET_KV_Q4_0: {
            device const block_q4_0 * blk = (device const block_q4_0 *) row_ptr + (d >> 5);
            const int lane = d & 31;
            const uint8_t byte_val = blk->qs[lane & 15];
            const int q = (lane < 16) ? ((int)(byte_val & 0x0F) - 8) : ((int)(byte_val >> 4) - 8);
            return (float) blk->d * (float) q;
        }
#if defined(GGML_METAL_HAS_BF16)
        case GGML_METAL_ROCKET_KV_BF16:
            return (float) ((device const bfloat *) row_ptr)[d];
#endif
        default:
            return 0.0f;
    }
}

// Helper: threadgroup sum of int across 256 threads (8 simdgroups of 32)
static inline int rocket_wg_sum_int(int val, ushort tiisg, ushort sgitg, threadgroup int * sg_buf) {
    const int s = simd_sum(val);
    if (tiisg == 0) {
        sg_buf[sgitg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int total = 0;
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        total += sg_buf[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Helper: threadgroup exclusive prefix scan of int across 256 threads, also returning block total
static inline int rocket_wg_excl_scan_int(int val, ushort tiisg, ushort sgitg, threadgroup int * sg_buf, thread int & out_total) {
    int incl = val;
    FOR_UNROLL (short d = 1; d < 32; d <<= 1) {
        const int up = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += up;
        }
    }
    if (tiisg == 31) {
        sg_buf[sgitg] = incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += sg_buf[s];
    }
    int total = 0;
    FOR_UNROLL (short s = 0; s < 8; ++s) {
        total += sg_buf[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_total = total;
    return sg_base + (incl - val);
}

// =============================================================================
// RocketKV Stage 1 (Fused Prefill Compaction — ZERO logits DRAM buffer)
// =============================================================================

// Stage 1 Pass 0: Zero raw_u32 accumulator buffer
// Grid = ((n_head_kv * n_tokens + 255)/256, 1, 1), Threadgroup = (256, 1, 1)
kernel void kernel_rocket_stage1_zero(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device uint * raw_u32,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]]) {
    const int idx = (int)tgpig.x * 256 + (int)tid;
    const int total = args.n_head_kv * args.n_tokens;
    if (idx < total) {
        raw_u32[idx] = 0u;
    }
}

// Stage 1 Pass 1: Fused online-softmax observation-window scoring + GQA atomic_uint accumulation
// Eliminates materializing the [n_head, obs_w, n_tokens] logits matrix in DRAM.
// Grid = (obs_w, n_head, 1), Threadgroup = (256, 1, 1)
kernel void kernel_rocket_stage1_score(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device const char        * q_obs,
        device const char        * k,
        device       atomic_uint * raw_u32,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int w   = (int)tgpig.x;
    const int h_q = (int)tgpig.y;
    const int G   = args.n_head / args.n_head_kv;
    const int h_kv = h_q / G;
    const int non_obs_k  = max(0, args.n_tokens - args.obs_w);
    const int causal_len = min(args.n_tokens, non_obs_k + w + 1);

    threadgroup float sh_q[256];
    threadgroup float sg_f[8];

    device const float * q_ptr = (device const float *)(q_obs + (uint64_t)w * args.nb01 + (uint64_t)h_q * args.nb02);
    for (int d = tid; d < args.dk && d < 256; d += 256) {
        sh_q[d] = q_ptr[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online max + sum across [0 .. causal_len - 1]
    float l_max = -FLT_MAX;
    float l_sum = 0.0f;
    for (int k_idx = tid; k_idx < causal_len; k_idx += 256) {
        device const char * k_row = k + (uint64_t)k_idx * args.nb11 + (uint64_t)h_kv * args.nb12;
        float dot = 0.0f;
        for (int d = 0; d < args.dk && d < 256; ++d) {
            dot = fma(sh_q[d], rocket_read_k_elem(k_row, d, args.kv_type), dot);
        }
        const float val = dot * args.scale;
        if (val > l_max) {
            l_sum = (l_max > -1e30f) ? (l_sum * exp(l_max - val) + 1.0f) : 1.0f;
            l_max = val;
        } else {
            l_sum += exp(val - l_max);
        }
    }

    float sg_m = simd_max(l_max);
    if (tiisg == 0) sg_f[sgitg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = -FLT_MAX;
    FOR_UNROLL (short s = 0; s < 8; ++s) row_max = max(row_max, sg_f[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float adj_sum = (l_max > -1e30f) ? (l_sum * exp(l_max - row_max)) : 0.0f;
    float sg_s = simd_sum(adj_sum);
    if (tiisg == 0) sg_f[sgitg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_sum = 0.0f;
    FOR_UNROLL (short s = 0; s < 8; ++s) row_sum += sg_f[s];
    const float inv_sum = 1.0f / (row_sum + 1e-9f);

    // Second pass over L2-resident K to accumulate exact softmax probabilities into raw_u32
    // Scale = 2^20 (1048576.0f): 20-bit mantissa precision, overflow-free up to G * obs_w <= 4095
    device atomic_uint * dst_head = raw_u32 + (int64_t)h_kv * args.n_tokens;
    for (int k_idx = tid; k_idx < non_obs_k; k_idx += 256) {
        device const char * k_row = k + (uint64_t)k_idx * args.nb11 + (uint64_t)h_kv * args.nb12;
        float dot = 0.0f;
        for (int d = 0; d < args.dk && d < 256; ++d) {
            dot = fma(sh_q[d], rocket_read_k_elem(k_row, d, args.kv_type), dot);
        }
        const float prob = exp(dot * args.scale - row_max) * inv_sum;
        const uint q_prob = (uint) max(0.0f, prob * 1048576.0f);
        if (q_prob > 0u) {
            atomic_fetch_add_explicit(&dst_head[k_idx], q_prob, memory_order_relaxed);
        }
    }
}

// Stage 1 Pass 2: Fused 1D sliding max-pooling + 3-pass IEEE-754 radix Top-K selection
// Grid = (n_head_kv, 1, 1), Threadgroup = (256, 1, 1)
kernel void kernel_rocket_stage1_maxpool_select(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device const uint  * raw_u32,
        device       uint  * pooled_u32,
        device       int   * kept_buf,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int h_kv        = (int)tgpig.x;
    const int obs_w       = min(args.obs_w, args.n_tokens);
    const int non_obs_k   = args.n_tokens - obs_w;
    const int final_kept  = min(args.n_tokens, max(obs_w, args.prompt_budget));
    const int target_keep = final_kept - obs_w;

    device const uint * raw_ptr    = raw_u32    + (int64_t)h_kv * args.n_tokens;
    device       uint * pool_ptr   = pooled_u32 + (int64_t)h_kv * args.n_tokens;
    device       int  * kept_ptr   = kept_buf   + (int64_t)h_kv * final_kept;

    if (target_keep >= non_obs_k) {
        for (int i = tid; i < final_kept; i += 256) {
            kept_ptr[i] = i;
        }
        return;
    }
    if (target_keep <= 0) {
        for (int w = tid; w < obs_w; w += 256) {
            kept_ptr[w] = non_obs_k + w;
        }
        return;
    }

    // 1. 1D Max-Pooling across non-observation prefix tokens (shared-memory tiled)
    const int pad = args.kernel_size / 2;
    threadgroup uint sh_raw[512];
    if (pad <= 128) {
        for (int blk_base = 0; blk_base < non_obs_k; blk_base += 256) {
            const int halo_start = blk_base - pad;
            const int halo_len   = 256 + 2 * pad;
            for (int idx = tid; idx < halo_len; idx += 256) {
                const int g_idx = halo_start + idx;
                sh_raw[idx] = (g_idx >= 0 && g_idx < non_obs_k) ? raw_ptr[g_idx] : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int k_idx = blk_base + (int)tid;
            if (k_idx < non_obs_k) {
                uint m = 0u;
                for (int j = (int)tid; j <= (int)tid + 2 * pad; ++j) {
                    m = max(m, sh_raw[j]);
                }
                pool_ptr[k_idx] = m;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int k_idx = tid; k_idx < non_obs_k; k_idx += 256) {
            const int start = max(0, k_idx - pad);
            const int end   = min(non_obs_k - 1, k_idx + pad);
            uint m = 0u;
            for (int j = start; j <= end; ++j) {
                m = max(m, raw_ptr[j]);
            }
            pool_ptr[k_idx] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

    // 2. 4-pass 8-bit exact uint32 radix selection (4 passes instead of 24 binary search iters)
    threadgroup atomic_uint hist[256];
    threadgroup int sg_i[8];
    threadgroup int sh_crit_bin;
    threadgroup int sh_strict_add;

    uint prefix    = 0u;
    int  remaining = target_keep;

    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = (uint)(24 - pass * 8);
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tid; i < non_obs_k; i += 256) {
            const uint v = pool_ptr[i];
            if (pass == 0 || (v >> (shift + 8u)) == prefix) {
                const uint b = (v >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int bin_desc = 255 - (int)tid;
        const int val = (int) atomic_load_explicit(&hist[bin_desc], memory_order_relaxed);
        int total_tmp = 0;
        const int excl = rocket_wg_excl_scan_int(val, tiisg, sgitg, sg_i, total_tmp);
        if (excl < remaining && excl + val >= remaining) {
            sh_crit_bin   = bin_desc;
            sh_strict_add = excl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix    = (prefix << 8u) | (uint)sh_crit_bin;
        remaining = max(0, remaining - sh_strict_add);
    }

    const uint thresh = prefix;
    int rem_ties   = remaining;
    int out_offset = 0;

    for (int base_i = 0; base_i < non_obs_k; base_i += 256) {
        const int i = base_i + (int)tid;
        const bool valid     = (i < non_obs_k);
        const uint v         = valid ? pool_ptr[i] : 0u;
        const bool is_strict = valid && (v > thresh);
        const bool is_tie    = valid && (v == thresh);

        int tie_blk_total = 0;
        const int tie_excl = rocket_wg_excl_scan_int(is_tie ? 1 : 0, tiisg, sgitg, sg_i, tie_blk_total);
        const int take = is_strict ? 1 : ((is_tie && tie_excl < rem_ties) ? 1 : 0);
        rem_ties = max(0, rem_ties - tie_blk_total);

        int take_blk_total = 0;
        const int take_excl = rocket_wg_excl_scan_int(take, tiisg, sgitg, sg_i, take_blk_total);
        if (take && (out_offset + take_excl) < target_keep) {
            kept_ptr[out_offset + take_excl] = i;
        }
        out_offset += take_blk_total;
    }

    for (int w = tid; w < obs_w; w += 256) {
        kept_ptr[target_keep + w] = non_obs_k + w;
    }
}

// Stage 1 Pass 3: Parallel SIMD gather of kept K & V rows into contiguous scratch
// Grid = ((final_kept + 7)/8, n_head_kv, 1), Threadgroup = (256, 1, 1)
kernel void kernel_rocket_stage1_gather(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device const char * k,
        device const char * v,
        device const int  * kept_buf,
        device       char * comp_k,
        device       char * comp_v,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int obs_w      = min(args.obs_w, args.n_tokens);
    const int final_kept = min(args.n_tokens, max(obs_w, args.prompt_budget));
    const int t          = (int)tgpig.x * 8 + (int)sgitg;
    const int h_kv       = (int)tgpig.y;
    if (t >= final_kept) return;

    const int src_idx = kept_buf[(int64_t)h_kv * final_kept + t];

    device const ushort * k_src = (device const ushort *)(k + (uint64_t)src_idx * args.nb11 + (uint64_t)h_kv * args.nb12);
    device       ushort * k_dst = (device       ushort *)(comp_k + ((uint64_t)h_kv * final_kept + t) * args.head_row_bytes_k);
    const uint64_t n16_k = args.head_row_bytes_k >> 1;
    for (uint64_t idx = tiisg; idx < n16_k; idx += 32) {
        k_dst[idx] = k_src[idx];
    }

    device const ushort * v_src = (device const ushort *)(v + (uint64_t)src_idx * args.nb21 + (uint64_t)h_kv * args.nb22);
    device       ushort * v_dst = (device       ushort *)(comp_v + ((uint64_t)h_kv * final_kept + t) * args.head_row_bytes_v);
    const uint64_t n16_v = args.head_row_bytes_v >> 1;
    for (uint64_t idx = tiisg; idx < n16_v; idx += 32) {
        v_dst[idx] = v_src[idx];
    }
}

// Stage 1 Pass 4: Fused scatter of compacted K & V back into [0 .. final_kept - 1]
// AND simultaneous initialization of transposed [k_min, k_max] kt_cache (zero extra K reads!)
// Grid = (num_chunks, n_head_kv, 1), Threadgroup = (128, 1, 1)
kernel void kernel_rocket_stage1_scatter_init_kt(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device const char * comp_k,
        device const char * comp_v,
        device       char * k,
        device       char * v,
        device       half * kt,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]]) {
    const int obs_w      = min(args.obs_w, args.n_tokens);
    const int final_kept = min(args.n_tokens, max(obs_w, args.prompt_budget));
    const int num_chunks = (final_kept + args.chunk_size - 1) / args.chunk_size;
    const int c          = (int)tgpig.x;
    const int h_kv       = (int)tgpig.y;
    if (c >= num_chunks) return;

    const int t_start = c * args.chunk_size;
    const int t_end   = min(t_start + args.chunk_size, final_kept);
    const uint64_t n16_k = args.head_row_bytes_k >> 1;
    const uint64_t n16_v = args.head_row_bytes_v >> 1;

    // 1. Scatter compacted K and V rows back into slots [t_start .. t_end - 1]
    for (int t = t_start; t < t_end; ++t) {
        device const ushort * k_src = (device const ushort *)(comp_k + ((uint64_t)h_kv * final_kept + t) * args.head_row_bytes_k);
        device       ushort * k_dst = (device       ushort *)(k + (uint64_t)t * args.nb11 + (uint64_t)h_kv * args.nb12);
        for (uint64_t idx = tid; idx < n16_k; idx += 128) {
            k_dst[idx] = k_src[idx];
        }

        device const ushort * v_src = (device const ushort *)(comp_v + ((uint64_t)h_kv * final_kept + t) * args.head_row_bytes_v);
        device       ushort * v_dst = (device       ushort *)(v + (uint64_t)t * args.nb21 + (uint64_t)h_kv * args.nb22);
        for (uint64_t idx = tid; idx < n16_v; idx += 128) {
            v_dst[idx] = v_src[idx];
        }
    }

    // 2. Compute [k_min, k_max] from L1-hot comp_k and write transposed kt_cache
    const int kt_rows = (args.chunk_size >= 2) ? (2 * args.dk) : args.dk;
    device half * kt_head = kt + (int64_t)h_kv * kt_rows * args.max_chunks;

    for (int d = tid; d < args.dk; d += 128) {
        float c_min =  FLT_MAX;
        float c_max = -FLT_MAX;
        for (int t = t_start; t < t_end; ++t) {
            device const char * k_row = comp_k + ((uint64_t)h_kv * final_kept + t) * args.head_row_bytes_k;
            const float kv = rocket_read_k_elem(k_row, d, args.kv_type);
            c_min = min(c_min, kv);
            c_max = max(c_max, kv);
        }
        kt_head[(int64_t)d * args.max_chunks + c] = (half) c_min;
        if (args.chunk_size >= 2) {
            kt_head[(int64_t)(args.dk + d) * args.max_chunks + c] = (half) c_max;
        }
    }
}

// Standalone init_kt for the no-eviction fast path (when prompt fits within prompt_budget)
// Grid = (num_chunks, n_head_kv, 1), Threadgroup = (128, 1, 1)
kernel void kernel_rocket_stage1_init_kt(
        constant ggml_metal_kargs_rocket_stage1 & args,
        device const char * k,
        device       half * kt,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]]) {
    const int obs_w      = min(args.obs_w, args.n_tokens);
    const int final_kept = min(args.n_tokens, max(obs_w, args.prompt_budget));
    const int num_chunks = (final_kept + args.chunk_size - 1) / args.chunk_size;
    const int c          = (int)tgpig.x;
    const int h_kv       = (int)tgpig.y;
    if (c >= num_chunks) return;

    const int t_start = c * args.chunk_size;
    const int t_end   = min(t_start + args.chunk_size, final_kept);
    const int kt_rows = (args.chunk_size >= 2) ? (2 * args.dk) : args.dk;
    device half * kt_head = kt + (int64_t)h_kv * kt_rows * args.max_chunks;

    for (int d = tid; d < args.dk; d += 128) {
        float c_min =  FLT_MAX;
        float c_max = -FLT_MAX;
        for (int t = t_start; t < t_end; ++t) {
            device const char * k_row = k + (uint64_t)t * args.nb11 + (uint64_t)h_kv * args.nb12;
            const float kv = rocket_read_k_elem(k_row, d, args.kv_type);
            c_min = min(c_min, kv);
            c_max = max(c_max, kv);
        }
        kt_head[(int64_t)d * args.max_chunks + c] = (half) c_min;
        if (args.chunk_size >= 2) {
            kt_head[(int64_t)(args.dk + d) * args.max_chunks + c] = (half) c_max;
        }
    }
}

// =============================================================================
// RocketKV Stage 2 (Fused 2-Kernel Sparse Selection + Single-Pass fa_vec)
// =============================================================================

// Stage 2 Pass 1: Fused incremental kt_cache update (in owning threadgroup) +
// top-r query dimension selection + half4 vectorized coalesced chunk scoring.
// Grid = ((max_chunks + 511)/512, n_head_kv, ne03), Threadgroup = (128, 1, 1) (4 chunks/thread)
kernel void kernel_rocket_stage2_scores(
        constant ggml_metal_kargs_rocket_stage2_select & args,
        device const char    * q,
        device const char    * k,
        device       half    * kt,
        device const int64_t * k_idxs,
        device       float   * scratch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]]) {
    const int slot       = (int)k_idxs[0];
    const int n_valid_kv = slot + 1;
    const int h_kv       = (int)tgpig.y;
    const int i_stream   = (int)tgpig.z;
    const int blk_base   = (int)tgpig.x * 512;
    const int kt_rows    = (args.chunk_size >= 2) ? (2 * args.dk) : args.dk;
    device half * kt_head = kt + (int64_t)h_kv * kt_rows * args.max_chunks;

    // 1. Fused incremental update of chunk c_new = slot / chunk_size (executed only by owning TG)
    if (slot >= 0) {
        const int c_new = slot / args.chunk_size;
        if (c_new >= blk_base && c_new < blk_base + 512 && c_new < args.max_chunks) {
            const bool is_chunk_start = ((slot % args.chunk_size) == 0);
            device const char * k_row = k + (uint64_t)slot * args.nb11 + (uint64_t)h_kv * args.nb12;
            for (int d = tid; d < args.dk; d += 128) {
                const half val = (half) rocket_read_k_elem(k_row, d, args.kv_type);
                if (args.chunk_size == 1) {
                    kt_head[(int64_t)d * args.max_chunks + c_new] = val;
                } else {
                    device half * p_min = kt_head + (int64_t)d * args.max_chunks + c_new;
                    device half * p_max = kt_head + (int64_t)(args.dk + d) * args.max_chunks + c_new;
                    if (is_chunk_start) {
                        *p_min = val;
                        *p_max = val;
                    } else {
                        *p_min = min(*p_min, val);
                        *p_max = max(*p_max, val);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
        }
    }

    if (n_valid_kv <= args.topk) return;

    const int num_chunks = min(args.max_chunks, (n_valid_kv + args.chunk_size - 1) / args.chunk_size);
    if (blk_base >= num_chunks) return;

    const int G       = min(16, args.n_head / args.n_head_kv);
    const int dk_cap  = min(args.dk, 256);
    const int r_bound = min(args.r_dim, dk_cap);

    threadgroup float shmem_q_abs[256];
    threadgroup int   shmem_q_sign[256];
    threadgroup int   shmem_top_d[256];
    threadgroup int   shmem_top_row[256];
    threadgroup float shmem_q_hat[16][128];
    threadgroup float shmem_inv_scale[16];

    device const char * q_group = q + (uint64_t)i_stream * args.nb03 + (uint64_t)(h_kv * G) * args.nb02;

    for (int d = tid; d < dk_cap; d += 128) {
        float sum_abs = 0.0f;
        float sum_val = 0.0f;
        for (int h = 0; h < G; ++h) {
            const float qv = ((device const float *)(q_group + (uint64_t)h * args.nb02))[d];
            sum_abs += abs(qv);
            sum_val += qv;
        }
        shmem_q_abs[d]  = sum_abs;
        shmem_q_sign[d] = (sum_val > 0.0f) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int d = tid; d < dk_cap; d += 128) {
        const float my_val = shmem_q_abs[d];
        int rank = 0;
        for (int j = 0; j < dk_cap; ++j) {
            const float other = shmem_q_abs[j];
            if (other > my_val || (other == my_val && j < d)) {
                rank++;
            }
        }
        if (rank < r_bound) {
            shmem_top_d[rank]   = d;
            shmem_top_row[rank] = (args.chunk_size >= 2 && shmem_q_sign[d] != 0) ? (args.dk + d) : d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < G) {
        device const float * q_h = (device const float *)(q_group + (uint64_t)tid * args.nb02);
        float sum_all  = 0.0f;
        float sum_kept = 0.0f;
        for (int d = 0; d < dk_cap; ++d) {
            sum_all += abs(q_h[d]);
        }
        for (int m = 0; m < r_bound; ++m) {
            const float qv = q_h[shmem_top_d[m]];
            sum_kept += abs(qv);
            if (m < 128) {
                shmem_q_hat[tid][m] = qv;
            }
        }
        const float scale_h = sqrt((float)args.dk * (sum_kept / (sum_all + 1e-9f)));
        shmem_inv_scale[tid] = 1.0f / (scale_h + 1e-9f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Vectorized half4 chunk dot products (4 consecutive chunks per thread; max_chunks is 32-padded)
    const int c0 = blk_base + (int)tid * 4;
    if (c0 >= num_chunks) return;

    device const half * kt_col = kt_head + c0;
    device float * logit_buf   = scratch + ((int64_t)i_stream * args.n_head_kv + h_kv) * (G + 1) * args.max_chunks;
    const int n_write = min(4, num_chunks - c0);

    if (r_bound <= 128 && G == 3) {
        float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f);
        for (int m = 0; m < r_bound; ++m) {
            const float4 kv = float4(*(device const half4 *)(kt_col + (int64_t)shmem_top_row[m] * args.max_chunks));
            d0 = fma(float4(shmem_q_hat[0][m]), kv, d0);
            d1 = fma(float4(shmem_q_hat[1][m]), kv, d1);
            d2 = fma(float4(shmem_q_hat[2][m]), kv, d2);
        }
        d0 *= shmem_inv_scale[0];
        d1 *= shmem_inv_scale[1];
        d2 *= shmem_inv_scale[2];
        for (int j = 0; j < n_write; ++j) {
            logit_buf[0 * (int64_t)args.max_chunks + c0 + j] = d0[j];
            logit_buf[1 * (int64_t)args.max_chunks + c0 + j] = d1[j];
            logit_buf[2 * (int64_t)args.max_chunks + c0 + j] = d2[j];
        }
    } else if (r_bound <= 128 && G == 4) {
        float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
        for (int m = 0; m < r_bound; ++m) {
            const float4 kv = float4(*(device const half4 *)(kt_col + (int64_t)shmem_top_row[m] * args.max_chunks));
            d0 = fma(float4(shmem_q_hat[0][m]), kv, d0);
            d1 = fma(float4(shmem_q_hat[1][m]), kv, d1);
            d2 = fma(float4(shmem_q_hat[2][m]), kv, d2);
            d3 = fma(float4(shmem_q_hat[3][m]), kv, d3);
        }
        d0 *= shmem_inv_scale[0];
        d1 *= shmem_inv_scale[1];
        d2 *= shmem_inv_scale[2];
        d3 *= shmem_inv_scale[3];
        for (int j = 0; j < n_write; ++j) {
            logit_buf[0 * (int64_t)args.max_chunks + c0 + j] = d0[j];
            logit_buf[1 * (int64_t)args.max_chunks + c0 + j] = d1[j];
            logit_buf[2 * (int64_t)args.max_chunks + c0 + j] = d2[j];
            logit_buf[3 * (int64_t)args.max_chunks + c0 + j] = d3[j];
        }
    } else {
        for (int h = 0; h < G; ++h) {
            device const float * q_h = (device const float *)(q_group + (uint64_t)h * args.nb02);
            float4 acc = float4(0.0f);
            for (int m = 0; m < r_bound; ++m) {
                const float4 kv = float4(*(device const half4 *)(kt_col + (int64_t)shmem_top_row[m] * args.max_chunks));
                const float qv = (m < 128) ? shmem_q_hat[h][m] : q_h[shmem_top_d[m]];
                acc = fma(float4(qv), kv, acc);
            }
            acc *= shmem_inv_scale[h];
            for (int j = 0; j < n_write; ++j) {
                logit_buf[(int64_t)h * args.max_chunks + c0 + j] = acc[j];
            }
        }
    }
}

// Stage 2 Pass 2: SRAM-resident token-weighted scaled softmax GQA consensus +
// 3-pass IEEE-754 radix Top-K selection (3 barriers instead of 48!) emitting `idx`.
// Grid = (n_head_kv, ne03, 1), Threadgroup = (256, 1, 1)
kernel void kernel_rocket_stage2_select(
        constant ggml_metal_kargs_rocket_stage2_select & args,
        device const int64_t * k_idxs,
        device       float   * scratch,
        device       int     * idx,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int h_kv       = (int)tgpig.x;
    const int i_stream   = (int)tgpig.y;
    const int n_valid_kv = (int)k_idxs[0] + 1;

    device int * pidx = idx + ((int64_t)i_stream * args.n_head_kv + h_kv) * args.n_kv_max_padded;

    if (n_valid_kv <= args.topk) {
        for (int i = tid; i < n_valid_kv; i += 256) {
            pidx[i] = i;
        }
        for (int i = max(0, n_valid_kv) + tid; i < args.n_kv_max_padded; i += 256) {
            pidx[i] = -1;
        }
        return;
    }

    const int G          = min(16, args.n_head / args.n_head_kv);
    const int num_chunks = min(args.max_chunks, (n_valid_kv + args.chunk_size - 1) / args.chunk_size);

    threadgroup float       sh_scores[4096];
    threadgroup atomic_uint hist[256];
    threadgroup float       sg_f[8];
    threadgroup int         sg_i[8];
    threadgroup int         sh_crit_bin;
    threadgroup int         sh_strict_add;

    device const float * logit_buf = scratch + ((int64_t)i_stream * args.n_head_kv + h_kv) * (G + 1) * args.max_chunks;
    device       float * score_buf = scratch + ((int64_t)i_stream * args.n_head_kv + h_kv) * (G + 1) * args.max_chunks + (int64_t)G * args.max_chunks;

    const bool use_sram = (num_chunks <= 4096);

    if (use_sram) {
        for (int c = tid; c < num_chunks; c += 256) {
            sh_scores[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = 0; h < G; ++h) {
            device const float * h_logits = logit_buf + (int64_t)h * args.max_chunks;

            float l_max = -FLT_MAX;
            for (int c = tid; c < num_chunks; c += 256) {
                l_max = max(l_max, h_logits[c]);
            }
            l_max = simd_max(l_max);
            if (tiisg == 0) sg_f[sgitg] = l_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float max_l = -FLT_MAX;
            FOR_UNROLL (short s = 0; s < 8; ++s) max_l = max(max_l, sg_f[s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float l_sum = 0.0f;
            for (int c = tid; c < num_chunks; c += 256) {
                const int w_c = min(args.chunk_size, n_valid_kv - c * args.chunk_size);
                l_sum += (float)w_c * exp(h_logits[c] - max_l);
            }
            l_sum = simd_sum(l_sum);
            if (tiisg == 0) sg_f[sgitg] = l_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum_exp = 0.0f;
            FOR_UNROLL (short s = 0; s < 8; ++s) sum_exp += sg_f[s];
            const float inv_sum = 1.0f / (sum_exp + 1e-9f);

            for (int c = tid; c < num_chunks; c += 256) {
                sh_scores[c] += exp(h_logits[c] - max_l) * inv_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3-pass IEEE-754 positive-float radix selection (24-bit precision, 3 passes total)
        uint prefix    = 0u;
        int  remaining = args.topk;

        for (int pass = 0; pass < 3; ++pass) {
            const uint shift = (uint)(23 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int c = tid; c < num_chunks; c += 256) {
                const uint key = as_type<uint>(max(0.0f, sh_scores[c]));
                if (pass == 0 || (key >> (shift + 8u)) == prefix) {
                    const uint b   = (key >> shift) & 0xFFu;
                    const int  w_c = min(args.chunk_size, n_valid_kv - c * args.chunk_size);
                    atomic_fetch_add_explicit(&hist[b], (uint)w_c, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int bin_desc = 255 - (int)tid;
            const int val = (int) atomic_load_explicit(&hist[bin_desc], memory_order_relaxed);
            int total_tmp = 0;
            const int excl = rocket_wg_excl_scan_int(val, tiisg, sgitg, sg_i, total_tmp);
            if (excl < remaining && excl + val >= remaining) {
                sh_crit_bin   = bin_desc;
                sh_strict_add = excl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix    = (prefix << 8u) | (uint)sh_crit_bin;
            remaining = max(0, remaining - sh_strict_add);
        }

        const uint key_prefix_crit = prefix;
        int rem_ties   = remaining;
        int out_offset = 0;

        for (int base_c = 0; base_c < num_chunks; base_c += 256) {
            const int c = base_c + (int)tid;
            const bool valid = (c < num_chunks);
            const int  w_c   = valid ? min(args.chunk_size, n_valid_kv - c * args.chunk_size) : 0;
            const uint kp    = valid ? (as_type<uint>(max(0.0f, sh_scores[c])) >> 7u) : 0u;
            const bool is_strict = valid && (kp > key_prefix_crit);
            const bool is_tie    = valid && (kp == key_prefix_crit);

            int tie_blk_total = 0;
            const int tie_excl = rocket_wg_excl_scan_int(is_tie ? w_c : 0, tiisg, sgitg, sg_i, tie_blk_total);
            const int take_w = is_strict ? w_c : (is_tie ? clamp(rem_ties - tie_excl, 0, w_c) : 0);
            rem_ties = max(0, rem_ties - tie_blk_total);

            int take_blk_total = 0;
            const int take_excl = rocket_wg_excl_scan_int(take_w, tiisg, sgitg, sg_i, take_blk_total);
            const int base_tok = c * args.chunk_size;
            const int dst_pos  = out_offset + take_excl;
            for (int t = 0; t < take_w; ++t) {
                if (dst_pos + t < args.topk) {
                    pidx[dst_pos + t] = base_tok + t;
                }
            }
            out_offset += take_blk_total;
        }
    } else {
        for (int c = tid; c < num_chunks; c += 256) {
            score_buf[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device_and_threadgroup);

        for (int h = 0; h < G; ++h) {
            device const float * h_logits = logit_buf + (int64_t)h * args.max_chunks;

            float l_max = -FLT_MAX;
            for (int c = tid; c < num_chunks; c += 256) {
                l_max = max(l_max, h_logits[c]);
            }
            l_max = simd_max(l_max);
            if (tiisg == 0) sg_f[sgitg] = l_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float max_l = -FLT_MAX;
            FOR_UNROLL (short s = 0; s < 8; ++s) max_l = max(max_l, sg_f[s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float l_sum = 0.0f;
            for (int c = tid; c < num_chunks; c += 256) {
                const int w_c = min(args.chunk_size, n_valid_kv - c * args.chunk_size);
                l_sum += (float)w_c * exp(h_logits[c] - max_l);
            }
            l_sum = simd_sum(l_sum);
            if (tiisg == 0) sg_f[sgitg] = l_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum_exp = 0.0f;
            FOR_UNROLL (short s = 0; s < 8; ++s) sum_exp += sg_f[s];
            const float inv_sum = 1.0f / (sum_exp + 1e-9f);

            for (int c = tid; c < num_chunks; c += 256) {
                score_buf[c] += exp(h_logits[c] - max_l) * inv_sum;
            }
            threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
        }

        uint prefix    = 0u;
        int  remaining = args.topk;

        for (int pass = 0; pass < 3; ++pass) {
            const uint shift = (uint)(23 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int c = tid; c < num_chunks; c += 256) {
                const uint key = as_type<uint>(max(0.0f, score_buf[c]));
                if (pass == 0 || (key >> (shift + 8u)) == prefix) {
                    const uint b   = (key >> shift) & 0xFFu;
                    const int  w_c = min(args.chunk_size, n_valid_kv - c * args.chunk_size);
                    atomic_fetch_add_explicit(&hist[b], (uint)w_c, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int bin_desc = 255 - (int)tid;
            const int val = (int) atomic_load_explicit(&hist[bin_desc], memory_order_relaxed);
            int total_tmp = 0;
            const int excl = rocket_wg_excl_scan_int(val, tiisg, sgitg, sg_i, total_tmp);
            if (excl < remaining && excl + val >= remaining) {
                sh_crit_bin   = bin_desc;
                sh_strict_add = excl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix    = (prefix << 8u) | (uint)sh_crit_bin;
            remaining = max(0, remaining - sh_strict_add);
        }

        const uint key_prefix_crit = prefix;
        int rem_ties   = remaining;
        int out_offset = 0;

        for (int base_c = 0; base_c < num_chunks; base_c += 256) {
            const int c = base_c + (int)tid;
            const bool valid = (c < num_chunks);
            const int  w_c   = valid ? min(args.chunk_size, n_valid_kv - c * args.chunk_size) : 0;
            const uint kp    = valid ? (as_type<uint>(max(0.0f, score_buf[c])) >> 7u) : 0u;
            const bool is_strict = valid && (kp > key_prefix_crit);
            const bool is_tie    = valid && (kp == key_prefix_crit);

            int tie_blk_total = 0;
            const int tie_excl = rocket_wg_excl_scan_int(is_tie ? w_c : 0, tiisg, sgitg, sg_i, tie_blk_total);
            const int take_w = is_strict ? w_c : (is_tie ? clamp(rem_ties - tie_excl, 0, w_c) : 0);
            rem_ties = max(0, rem_ties - tie_blk_total);

            int take_blk_total = 0;
            const int take_excl = rocket_wg_excl_scan_int(take_w, tiisg, sgitg, sg_i, take_blk_total);
            const int base_tok = c * args.chunk_size;
            const int dst_pos  = out_offset + take_excl;
            for (int t = 0; t < take_w; ++t) {
                if (dst_pos + t < args.topk) {
                    pidx[dst_pos + t] = base_tok + t;
                }
            }
            out_offset += take_blk_total;
        }
    }

    for (int i = args.topk + tid; i < args.n_kv_max_padded; i += 256) {
        pidx[i] = -1;
    }
}
