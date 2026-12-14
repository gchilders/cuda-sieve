/* ---- constants from bench.h, lifted by name (portlib.lift_used_defines) ---- */
#ifndef FILL_S0_CHUNK
#define FILL_S0_CHUNK 4u
#endif
#ifndef NORM_CONST
#define NORM_CONST 0
#endif
#ifndef NORM_HORNER
#define NORM_HORNER 1
#endif
#ifndef NORM_INTERP
#define NORM_INTERP 2
#endif
#ifndef NORM_INTERP_CURV_TOL
#define NORM_INTERP_CURV_TOL 0.25f
#endif
#ifndef NORM_INTERP_SLOPE_TOL
#define NORM_INTERP_SLOPE_TOL 4.0f
#endif
#ifndef ROWRT_NONE
#define ROWRT_NONE 0xFFFFFFFFu
#endif
#ifndef SS_BLOCK_CUT_DEFAULT
#define SS_BLOCK_CUT_DEFAULT 36u
#endif
#ifndef SS_BLOCK_CUT_MAX
#define SS_BLOCK_CUT_MAX 128u
#endif
#ifndef SS_BLOCK_CUT_MIN
#define SS_BLOCK_CUT_MIN 33u
#endif
#ifndef SS_WARP_CUT_DEFAULT
#define SS_WARP_CUT_DEFAULT 256u
#endif
#ifndef SS_WARP_CUT_MAX
#define SS_WARP_CUT_MAX 32768u
#endif

static inline int norm_interp_shape_ok(int logI, int log_region, uint32_t nth)
{
    if (log_region < 7 || log_region > logI) return 0;
    if (nth < 32u || (nth & 31u) != 0u) return 0;
    const uint32_t nword = 1u << (log_region - 1);
    const uint32_t nwarps = nth >> 5;
    const uint32_t w_per_warp = nword / nwarps;
    return nwarps * w_per_warp == nword &&
           (w_per_warp & 63u) == 0u &&
           w_per_warp >= 64u && w_per_warp <= 960u;
}

/* Optional buffer arguments: see metal/portlib.py, emit_kernels.
 * metal_rt supplies bit i = "kernel argument i is bound". */
constant uint mtl_bound_mask [[function_constant(0)]];
constant bool mtl_bound_9 = (mtl_bound_mask & (1u << 9)) != 0;
constant bool mtl_bound_10 = (mtl_bound_mask & (1u << 10)) != 0;
constant bool mtl_bound_11 = (mtl_bound_mask & (1u << 11)) != 0;
constant bool mtl_bound_12 = (mtl_bound_mask & (1u << 12)) != 0;
constant bool mtl_bound_13 = (mtl_bound_mask & (1u << 13)) != 0;
constant bool mtl_bound_14 = (mtl_bound_mask & (1u << 14)) != 0;
constant bool mtl_bound_15 = (mtl_bound_mask & (1u << 15)) != 0;
constant bool mtl_bound_16 = (mtl_bound_mask & (1u << 16)) != 0;
constant bool mtl_bound_17 = (mtl_bound_mask & (1u << 17)) != 0;
constant bool mtl_bound_18 = (mtl_bound_mask & (1u << 18)) != 0;
constant bool mtl_bound_25 = (mtl_bound_mask & (1u << 25)) != 0;
constant bool mtl_bound_26 = (mtl_bound_mask & (1u << 26)) != 0;

template <bool SLABBED>
static inline void k_transform_body(
    device const uint32_t * primes,
    device const uint32_t * roots,
    device plat_t * out,
    constant uint32_t &n,
    constant int &logI,
    constant uint32_t &J,
    constant int64_t &a0,
    constant int64_t &a1,
    constant int64_t &b0,
    constant int64_t &b1,
    device uint32_t * nproj,
    device uint32_t * nlost,
    device uint64_t * walk_cur,
    device uint32_t * rt_out,
    constant uint32_t &n_rt,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t kk = bench_grid_thread_x(); kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        const uint32_t q = primes[k];
        uint32_t rt, g, m = pl_transform_fast(q, roots[k], a0, a1, b0, b1, &rt, &g);
        /* --fill-rows: the row tier walks i == rt*j (mod q) row by row, which
         * is the same lattice pl_make reduces whenever g == 1 (then m == q). */
        if (k < n_rt) rt_out[k] = (g > 1) ? ROWRT_NONE : rt;
        if (g > 1) {                         /* rows only: emit an empty walk */
            plat_t P; P.inc_warp = PL_INVALID; P.inc_step = PL_VERTICAL;
            P.bound_warp = 0; P.bound_step = 0;
            out[k] = P;
            if constexpr (SLABBED) walk_cur[k] = UINT64_MAX;
            atomicAdd(nproj, 1u);
            atomicAdd64(nlost, (ulong)(J / g) * ((1u << logI) / m));
        } else {
            const plat_t P = pl_make(m, rt, logI);
            out[k] = P;
            if constexpr (SLABBED) walk_cur[k] = pl_first64(&P, logI);
        }
    }
}

kernel void k_transform_0(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * roots [[buffer(1)]],
    device plat_t * out [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant uint32_t &J [[buffer(5)]],
    constant int64_t &a0 [[buffer(6)]],
    constant int64_t &a1 [[buffer(7)]],
    constant int64_t &b0 [[buffer(8)]],
    constant int64_t &b1 [[buffer(9)]],
    device uint32_t * nproj [[buffer(10)]],
    device uint32_t * nlost [[buffer(11)]],
    device uint64_t * walk_cur [[buffer(12), function_constant(mtl_bound_12)]],
    device uint32_t * rt_out [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &n_rt [[buffer(14)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_12) walk_cur_opt = walk_cur;
    device uint32_t * rt_out_opt = nullptr;
    if (mtl_bound_13) rt_out_opt = rt_out;
    k_transform_body<false>(primes, roots, out, n, logI, J, a0, a1, b0, b1, nproj, nlost, walk_cur_opt, rt_out_opt, n_rt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_transform_1(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * roots [[buffer(1)]],
    device plat_t * out [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant uint32_t &J [[buffer(5)]],
    constant int64_t &a0 [[buffer(6)]],
    constant int64_t &a1 [[buffer(7)]],
    constant int64_t &b0 [[buffer(8)]],
    constant int64_t &b1 [[buffer(9)]],
    device uint32_t * nproj [[buffer(10)]],
    device uint32_t * nlost [[buffer(11)]],
    device uint64_t * walk_cur [[buffer(12), function_constant(mtl_bound_12)]],
    device uint32_t * rt_out [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &n_rt [[buffer(14)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_12) walk_cur_opt = walk_cur;
    device uint32_t * rt_out_opt = nullptr;
    if (mtl_bound_13) rt_out_opt = rt_out;
    k_transform_body<true>(primes, roots, out, n, logI, J, a0, a1, b0, b1, nproj, nlost, walk_cur_opt, rt_out_opt, n_rt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* ---- positions gcd(i,j) already rules out (--sieve-skip, finding 100) ----
 *
 * x = j*I + (i + I/2) and I/2 is even, so parity(i) == parity(x). Every stage
 * that skips a both-even position -- fill, apply's init, the small sieve and
 * the scan -- asks these two helpers, because they must agree exactly: fill
 * dropping a record for a cell apply still scans in would lose relations
 * silently, and no gate compares the four sites with each other.
 *
 * pos_row is the GLOBAL row. Slabbed kernels add j_base; unslabbed ones do not,
 * so they stay correct whatever j_base a caller passes. */
template <bool SLABBED>
static inline uint32_t pos_row(uint32_t x, int logI, uint32_t j_base)
{
    uint32_t j = x >> logI;
    if constexpr (SLABBED) j += j_base;
    return j;
}

static inline int pos_both_even(uint32_t x, uint32_t j)
{
    return ((x | j) & 1u) == 0u;
}

/* --fill-skip57: 5 | gcd(i,j) or 7 | gcd(i,j), at offset o = i + I/2 in row j;
 * ih5 and ih7 are I/2 mod 5 and 7. Fill only: unlike the helpers above, nothing
 * else needs to agree with it, since a position it drops gets no large-prime
 * logs and k_intersect_compact's gcd test rejects it either way (finding 148). */
static inline int pos_gcd_57(uint32_t j, uint32_t o, uint32_t ih5, uint32_t ih7)
{
    return (j % 5u == 0u && o % 5u == ih5) || (j % 7u == 0u && o % 7u == ih7);
}

/* --fill-gate: the side filled SECOND stores a record only where the side
 * filled first has a survivor within the same 2^gate_shift positions. A
 * position the first side rejected is dropped by k_intersect_compact whatever
 * the second side's sum is, so the records that matter are all still written
 * and the relations are unchanged. gate == NULL is the ungated fill. */
static inline int fill_gate_drops(const device uint32_t * gate,
                                               int gate_shift, uint32_t x)
{
    if (!gate) return 0;
    const uint32_t g = x >> gate_shift;
    return !((gate[g >> 5] >> (g & 31u)) & 1u);
}

/* --resieve-scan (finding 118): INDEX fills also store each record's
 * factor-base index, ibase + k, at the record's own slot `at` of a second
 * array laid out as the bucket array, for k_record_scan. So every stored
 * record has an index slot (finding 132), unless a test's --resieve-scan-cap
 * makes icap smaller than its region: a slot at or past icap is counted in
 * index_ovf instead, and the host then walks that slab's resieve. The record
 * itself is stored exactly as without INDEX. */
static inline void fill_store_index(device uint32_t * index,
                                                 uint32_t icap,
                                                 device uint32_t * index_ovf,
                                                 uint32_t at, uint32_t slot,
                                                 uint32_t fbi)
{
    if (slot < icap) index[at] = fbi;
    else atomicAdd(index_ovf, 1u);
}

/* ---- stage (a): naive single-level atomic append ---------------------- */

/* One atomicAdd per record into a 2^log_nbuckets-way split. This is the
 * baseline the design doc says to beat. One thread's share, the entries kk0,
 * kk0 + stride, ...: k_fill_atomic and k_fill_merged differ only in those.
 *
 * U2 (side 0 under --fill-u2, finding 179 section 8): each record and its
 * factor-base index go out as ONE interleaved uint2 {rec, ibase + k} at
 * out_u2[base + slot], exactly as k_fill_s0_dyn<true, true> writes them, in
 * place of a 4-byte store to out and a 4-byte store to index. out and index
 * are then unused. Needs an unbounded index (no icap test), so the caller
 * grants it only with icap == UINT32_MAX. */
template <int RECBYTES, bool SLABBED, bool INDEX, bool U2 = false>
static inline void fill_walk_thread(uint64_t kk0, uint64_t stride,
                                                 const device plat_t * plat,
                                                 const device uint8_t * logp,
                                                 uint32_t n, uint32_t xmax, int logI,
                                                 int log_region,
                                                 device uint32_t * cursor,
                                                 device uint8_t * out, bklay_t lay,
                                                 device uint32_t * overflow,
                                                 const device uint64_t * walk_cur,
                                                 device uint64_t * walk_next,
                                                 int sieve_skip, uint32_t j_base,
                                                 const device uint32_t * gate,
                                                 int gate_shift,
                                                 device uint32_t * index,
                                                 uint32_t icap, uint32_t ibase,
                                                 device uint32_t * index_ovf,
                                                 int skip57,
                                                 device uint2 * out_u2 = nullptr)
{
    static_assert(!U2 || (INDEX && RECBYTES == 4),
                  "interleaved uint2 records need INDEX and 4-byte records");
    const uint32_t Imask = (1u << logI) - 1;
    const uint32_t offmask = (1u << log_region) - 1;
    /* --sieve-skip: 3 | i  <=>  (x & Imask) == I/2 (mod 3), since i = (x & Imask) - I/2. */
    const uint32_t ih3 = (1u << (logI - 1)) % 3u;
    const uint32_t ih5 = (1u << (logI - 1)) % 5u, ih7 = (1u << (logI - 1)) % 7u;

    for (uint64_t kk = kk0; kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        plat_t P = plat[k];
        if (P.inc_warp == PL_INVALID) {
            if constexpr (SLABBED) walk_next[k] = walk_cur[k];
            continue;
        }
        /* one read per prime, not per record: the prime's log, which the
         * record carries in its high bits for k_apply to add as is (finding
         * 130; it used to be a slice ID k_apply looked up in shared memory).
         * It does not identify the prime, as CADO's shorthint does; the
         * side-0 resieve keeps its own index for that. */
        const uint32_t sl = logp[k];
        /* MEASURED 2026-08-24: the walk runs in 64 bits in BOTH specialisations,
         * and the legacy 32-bit form is the slow one. pl_next routes every
         * increment through pl_add32_sat -- `if (hi || x > UINT32_MAX - lo)` --
         * which is a BRANCH per increment, up to two per step, in the hottest
         * loop in the program. pl_next64 is a plain 64-bit add: two IADDs, no
         * control flow. Converting the slabbed path to 32-bit cost 6.0% of fill
         * (116.8 -> 123.8 ms/q, n=4 vs n=5, non-overlapping ranges, c147
         * I14/J65536) -- that experiment ran on a CONTENDED card and its
         * absolutes are ~2x the idle ones, so treat the 6.0% as directional
         * only; it was not repeated once the card freed up. Converting the
         * unslabbed path to 64-bit is what actually pays -- but ONLY there.
         * The slabbed path was already 64-bit before this change, so it gains
         * nothing: measured -6.1% on c147 I14/J8192 (unslabbed) against -0.7%
         * on c147 I14/J65536 and +0.3% on c194 I16/J32768 (both slabbed).
         * Every production geometry at I16 and above is slabbed, so this
         * conversion buys real jobs nothing; it is kept because it also removes
         * a duplicated loop and because sub-2^30 geometries do benefit.
         *
         * Correctness of the narrowing, which is the part to read before
         * touching the walk width: local positions stay below 2^31 either way,
         * so (uint32_t)x is exact for the record and the bucket index.
         *
         * What survives from the 32-bit attempt is the shape: one loop here
         * instead of two. An explicit `x >= xmax` early-out does NOT survive --
         * it was load-bearing only while x was 32-bit and could not hold the
         * continuation. With a 64-bit x the loop below simply does not execute
         * and the store after it writes the identical value, so the branch was
         * pure added divergence. (An exhausted walk holds UINT64_MAX and decays
         * by xmax per slab; pre-existing, and stays far above xmax for any
         * reachable slab count.) */
        uint64_t x;
        if constexpr (SLABBED) x = walk_cur[k];   /* may already be past xmax */
        else                   x = pl_first64(&P, logI);
        for (; x < xmax; x = pl_next64(x, &P, Imask)) {
            const uint32_t xl = (uint32_t)x;
            /* --sieve-skip: a position k_intersect_compact's gcd(i,j) test will
             * reject gets no record. Fill is L2-bound with the ALU nearly idle,
             * so the test is free and every skipped record is one write and one
             * cursor atomic fewer. parity(i) == parity(x) because I/2 is even. */
            if (sieve_skip) {
                const uint32_t j = pos_row<SLABBED>(xl, logI, j_base);
                if (pos_both_even(xl, j)) continue;
                if (sieve_skip > 1 && (j % 3u) == 0u && ((xl & Imask) % 3u) == ih3)
                    continue;
                if (skip57 && pos_gcd_57(j, xl & Imask, ih5, ih7))
                    continue;
            }
            if (fill_gate_drops(gate, gate_shift, xl)) continue;
            const uint32_t b = xl >> log_region;
            uint32_t capb;
            const uint32_t base = bklay_base(lay, b, &capb);
            const uint32_t slot = atomicAdd(&cursor[b], 1u);
            if (slot >= capb) { atomicAdd(overflow, 1u); continue; }
            if constexpr (U2) {
                out_u2[base + slot] = make_uint2((xl & offmask) | (sl << 16), ibase + k);
                continue;
            }
            const size_t at = (size_t)(base + slot) * RECBYTES;
            if (RECBYTES == 2) {
                *(device uint16_t *)(out + at) = (uint16_t)(xl & offmask);
            } else if (RECBYTES == 4) {
                *(device uint32_t *)(out + at) = (xl & offmask) | (sl << 16);
            } else {
                *(device uint64_t *)(out + at) = (uint64_t)(xl & offmask) | ((uint64_t)sl << 32);
            }
            if constexpr (INDEX) fill_store_index(index, icap, index_ovf, base + slot, slot, ibase + k);
        }
        /* x is already the exact first hit at/after the slab end. */
        if constexpr (SLABBED) walk_next[k] = x - xmax;
    }
}

template <int RECBYTES, bool SLABBED, bool INDEX, bool U2>
static inline void k_fill_atomic_body(
    device const plat_t * plat,
    device const uint8_t * logp,
    constant uint32_t &n,
    constant uint32_t &xmax,
    constant int &logI,
    constant int &log_region,
    device uint32_t * cursor,
    device uint8_t * out,
    constant bklay_t &lay,
    device uint32_t * overflow,
    device const uint64_t * walk_cur,
    device uint64_t * walk_next,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * gate,
    constant int &gate_shift,
    device uint32_t * index,
    constant uint32_t &icap,
    constant uint32_t &ibase,
    device uint32_t * index_ovf,
    constant int &skip57,
    device uint2 * out_u2,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    fill_walk_thread<RECBYTES, SLABBED, INDEX, U2>(bench_grid_thread_x(), bench_grid_stride_x(),
                                                   plat, logp, n, xmax, logI, log_region,
                                                   cursor, out, lay, overflow, walk_cur, walk_next,
                                                   sieve_skip, j_base, gate, gate_shift,
                                                   index, icap, ibase, index_ovf, skip57,
                                                   out_u2);
}

kernel void k_fill_atomic_2_0_0_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<2, false, false, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_4_0_0_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<4, false, false, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_4_0_1_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<4, false, true, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_4_1_0_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<4, true, false, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_4_1_1_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<4, true, true, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_4_1_1_1(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<4, true, true, true>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_atomic_8_0_0_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    constant bklay_t &lay [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    device const uint64_t * walk_cur [[buffer(10), function_constant(mtl_bound_10)]],
    device uint64_t * walk_next [[buffer(11), function_constant(mtl_bound_11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    device uint32_t * index_ovf [[buffer(19)]],
    constant int &skip57 [[buffer(20)]],
    device uint2 * out_u2 [[buffer(21)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint64_t * walk_cur_opt = nullptr;
    if (mtl_bound_10) walk_cur_opt = walk_cur;
    device uint64_t * walk_next_opt = nullptr;
    if (mtl_bound_11) walk_next_opt = walk_next;
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_atomic_body<8, false, false, false>(plat, logp, n, xmax, logI, log_region, cursor, out, lay, overflow, walk_cur_opt, walk_next_opt, sieve_skip, j_base, gate_opt, gate_shift, index, icap, ibase, index_ovf, skip57, out_u2, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* ---- dedicated gated slabbed side-0 fill (k_fill_s0_dyn) --------------- *
 *
 * Baseline k_fill_atomic<4, true, true> on 4608 x 32 runs at 46% occupancy
 * (24 blks/SM x 32 thr on sm_120), stalls on 1-in-flight L1-cached gate loads
 * (4.7-6.0% L1 hit rate, 70-73% L2 throughput), spends ~34% of instructions on
 * % 3/% 5/% 7, writes out[at] and index[at] as two separate 32B L2 sectors,
 * and fills all 24 block slots/SM, starving concurrent stream-0 TD.
 *
 * k_fill_s0_dyn fixes all five for slabbed gated side-0 fills (4-byte records,
 * unbounded index):
 *   1. UNROLL=4 predicated __ldcg (L1-bypass) gate[] loads: 4x MLP, no L1
 *      thrashing, lockstep lanes.
 *   2. Short-circuit Granlund-Montgomery exact divisibility tests for 3, 5, 7
 *      (exact for all uint32_t; bit-identical to pos_both_even/mod3/pos_gcd_57).
 *   3. atomicAdd(&cursor[b], 1u) issued before bklay_base so address math
 *      hides under the L2 atomic round-trip; early walk_cur[k] >= xmax exit
 *      skips plat[k] loads while preserving UINT64_MAX for PL_INVALID entries.
 *   4. Optional interleaved uint2 {rec, fbi} output (U2=true, single STG.E.64
 *      = 1 L2 sector instead of 2) into bk->index when free VRAM permits.
 *   5. Confined 1-wave dynamic warp work-stealing (8 blocks/SM x 128 thr on
 *      >= 1536-thr SMs = 67% occupancy, leaving 512 thr + 24K regs + 100 KB
 *      SMEM/SM free so TD co-resides inside fill_s0 instead of stalling).
 *
 * __launch_bounds__(FILL_S0_THREADS, 12) holds <= 40 regs / 0 B stack on
 * sm_80..120 (40*1024 + 40*512 = 61,440 <= 65,536 regs/SM alongside
 * k_resieve_scatter_coarse). */
static inline bool fill_s0_skip_gm(uint32_t xl, uint32_t Imask, int logI,
                                                uint32_t j_base, int sieve_skip, int skip57,
                                                uint32_t c3, uint32_t c5, uint32_t c7)
{
    if (!sieve_skip) return false;
    const uint32_t j = (xl >> logI) + j_base;
    if (((xl | j) & 1u) == 0u) return true;
    const uint32_t o = xl & Imask;
    if (sieve_skip > 1 && (j * 0xAAAAAAABu <= 0x55555555u) &&
        (((o + c3) * 0xAAAAAAABu) <= 0x55555555u))
        return true;
    if (skip57) {
        if ((j * 0xCCCCCCCDu <= 0x33333333u) &&
            (((o + c5) * 0xCCCCCCCDu) <= 0x33333333u))
            return true;
        if ((j * 0xB6DB6DB7u <= 0x24924924u) &&
            (((o + c7) * 0xB6DB6DB7u) <= 0x24924924u))
            return true;
    }
    return false;
}

template <bool INDEX, bool U2>
static inline void fill_s0_emit(uint32_t xl, uint32_t k, uint32_t sl,
                                             int log_region, uint32_t offmask,
                                             device uint32_t * cursor,
                                             device uint32_t * out32,
                                             device uint2 * out_u2,
                                             bklay_t lay,
                                             device uint32_t * overflow,
                                             device uint32_t * index,
                                             uint32_t ibase)
{
    const uint32_t b = xl >> log_region;
    const uint32_t slot = atomicAdd(&cursor[b], 1u);
    uint32_t capb;
    const uint32_t base = bklay_base(lay, b, &capb);
    if (slot >= capb) { atomicAdd(overflow, 1u); return; }
    const uint32_t at = base + slot;
    const uint32_t rec = (xl & offmask) | (sl << 16);
    if constexpr (U2) {
        out_u2[at] = make_uint2(rec, ibase + k);
    } else {
        out32[at] = rec;
        if constexpr (INDEX) index[at] = ibase + k;
    }
}

template <bool INDEX, bool U2>
static inline void k_fill_s0_dyn_body(
    device const plat_t * plat,
    device const uint8_t * logp,
    constant uint32_t &n,
    constant uint32_t &xmax,
    constant int &logI,
    constant int &log_region,
    device uint32_t * cursor,
    device uint8_t * out,
    device uint2 * out_u2,
    constant bklay_t &lay,
    device uint32_t * overflow,
    device const uint64_t * walk_cur,
    device uint64_t * walk_next,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * gate,
    constant int &gate_shift,
    device uint32_t * index,
    constant uint32_t &ibase,
    constant int &skip57,
    device uint32_t * d_next,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    static_assert(!U2 || INDEX, "interleaved uint2 requires INDEX");
    const uint32_t Imask = (1u << logI) - 1u;
    const uint32_t offmask = (1u << log_region) - 1u;
    const uint32_t half_v = 1u << (logI - 1);
    const uint32_t c3 = (3u - (half_v % 3u)) % 3u;
    const uint32_t c5 = (5u - (half_v % 5u)) % 5u;
    const uint32_t c7 = (7u - (half_v % 7u)) % 7u;
    device uint32_t *const out32 = (device uint32_t *)out;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nw_blk = blockDim.x >> 5;
    const uint32_t tot_w = gridDim.x * nw_blk;
    const uint32_t nwarps = (n + 31u) >> 5;

    /* Round-robin initial seeding across blocks spreads the smallest bucketed
     * primes evenly across all SMs; subsequent work is claimed dynamically. */
    uint32_t w_cur = warp * gridDim.x + blockIdx.x;
    uint32_t w_end = (w_cur < nwarps) ? (w_cur + 1u) : 0u;

    for (;;) {
        for (uint32_t w = w_cur; w < w_end; w++) {
            const uint32_t k = (w << 5) + lane;
            if (k >= n) continue;
            uint64_t x = walk_cur[k];
            if (x >= xmax) {
                walk_next[k] = (x == UINT64_MAX) ? UINT64_MAX : (x - xmax);
                continue;
            }
            const plat_t P = plat[k];
            if (P.inc_warp == PL_INVALID) {
                walk_next[k] = x;
                continue;
            }
            const uint32_t sl = logp[k];
            const uint32_t NONE = 0xFFFFFFFFu;
            while (x < xmax) {
                uint32_t xs[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    uint32_t v = NONE;
                    if (x < xmax) {
                        const uint32_t xl = (uint32_t)x;
                        x = pl_next64(x, &P, Imask);
                        if (!fill_s0_skip_gm(xl, Imask, logI, j_base, sieve_skip, skip57,
                                             c3, c5, c7))
                            v = xl;
                    }
                    xs[u] = v;
                }
                uint32_t gw[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    const uint32_t xl = xs[u];
                    if (xl != NONE) {
                        const uint32_t g = xl >> gate_shift;
                        gw[u] = (__ldcg(gate + (g >> 5)) >> (g & 31u)) & 1u;
                    } else {
                        gw[u] = 0u;
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    if (gw[u]) {
                        fill_s0_emit<INDEX, U2>(xs[u], k, sl, log_region, offmask,
                            cursor, out32, out_u2, lay, overflow, index, ibase);
                    }
                }
            }
            walk_next[k] = x - xmax;
        }
        uint32_t base_w = 0u;
        if (lane == 0u) base_w = tot_w + atomicAdd(d_next, FILL_S0_CHUNK);
        base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
        if (base_w >= nwarps) break;
        w_cur = base_w;
        w_end = base_w + FILL_S0_CHUNK;
        if (w_end > nwarps) w_end = nwarps;
    }
}

kernel void k_fill_s0_dyn_0_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    device uint2 * out_u2 [[buffer(8)]],
    constant bklay_t &lay [[buffer(9)]],
    device uint32_t * overflow [[buffer(10)]],
    device const uint64_t * walk_cur [[buffer(11)]],
    device uint64_t * walk_next [[buffer(12)]],
    constant int &sieve_skip [[buffer(13)]],
    constant uint32_t &j_base [[buffer(14)]],
    device const uint32_t * gate [[buffer(15)]],
    constant int &gate_shift [[buffer(16)]],
    device uint32_t * index [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    device uint32_t * d_next [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    k_fill_s0_dyn_body<false, false>(plat, logp, n, xmax, logI, log_region, cursor, out, out_u2, lay, overflow, walk_cur, walk_next, sieve_skip, j_base, gate, gate_shift, index, ibase, skip57, d_next, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_s0_dyn_1_0(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    device uint2 * out_u2 [[buffer(8)]],
    constant bklay_t &lay [[buffer(9)]],
    device uint32_t * overflow [[buffer(10)]],
    device const uint64_t * walk_cur [[buffer(11)]],
    device uint64_t * walk_next [[buffer(12)]],
    constant int &sieve_skip [[buffer(13)]],
    constant uint32_t &j_base [[buffer(14)]],
    device const uint32_t * gate [[buffer(15)]],
    constant int &gate_shift [[buffer(16)]],
    device uint32_t * index [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    device uint32_t * d_next [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    k_fill_s0_dyn_body<true, false>(plat, logp, n, xmax, logI, log_region, cursor, out, out_u2, lay, overflow, walk_cur, walk_next, sieve_skip, j_base, gate, gate_shift, index, ibase, skip57, d_next, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_s0_dyn_1_1(
    device const plat_t * plat [[buffer(0)]],
    device const uint8_t * logp [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint8_t * out [[buffer(7)]],
    device uint2 * out_u2 [[buffer(8)]],
    constant bklay_t &lay [[buffer(9)]],
    device uint32_t * overflow [[buffer(10)]],
    device const uint64_t * walk_cur [[buffer(11)]],
    device uint64_t * walk_next [[buffer(12)]],
    constant int &sieve_skip [[buffer(13)]],
    constant uint32_t &j_base [[buffer(14)]],
    device const uint32_t * gate [[buffer(15)]],
    constant int &gate_shift [[buffer(16)]],
    device uint32_t * index [[buffer(17)]],
    constant uint32_t &ibase [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    device uint32_t * d_next [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    k_fill_s0_dyn_body<true, true>(plat, logp, n, xmax, logI, log_region, cursor, out, out_u2, lay, overflow, walk_cur, walk_next, sieve_skip, j_base, gate, gate_shift, index, ibase, skip57, d_next, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* ---- --fill-rows: the smallest bucketed moduli, row by row ------------ *
 *
 * k_fill_atomic gives each modulus ONE thread, and that thread visits all of
 * its xmax/q hits in sequence, each a cursor atomic whose returned slot the
 * store must wait for. The smallest bucketed modulus is ~I, so its thread
 * runs xmax/I = J dependent atomic->store steps while the average thread
 * runs a few hundred: the kernel's tail is a handful of warps on an
 * otherwise idle card. (C143: fill +60% from I14 to I13 for +14% records.)
 *
 * For q >= I a row holds at most one hit, at i + I/2 == (rt*j + I/2) mod q,
 * so the strip can be enumerated by row instead of by FK step, and the rows
 * split into bands that start independently. A warp takes 32 consecutive
 * moduli over one band of rows; its hits in a row land in one or two
 * regions, so one atomic per region per row reserves slots for all of them
 * (CADO's fill_row_kernel does the same). Same records as the FK walk; only
 * their order inside a bucket changes, which k_apply's sum does not see.
 *
 * rts[k] is k_transform's rt_out: the root, or ROWRT_NONE where k_fill_atomic
 * would skip the entry (PL_INVALID). The row tier needs no walk state; when
 * k_resieve_scatter still walks it (--no-resieve-rows), k_rows_walk_next
 * supplies the cursor. j_base counts only under SLABBED, as in pos_row. One
 * warp's share, the warp'th (moduli, band); k_fill_rows and k_fill_merged
 * differ only in how a warp finds that number. */
template <bool SLABBED, bool INDEX>
static inline void fill_rows_warp(uint _tid, uint _ntid, uint _bid, uint _lid, uint _bdim, uint _gdim, uint64_t warp,
                                               const device uint32_t * primes,
                                               const device uint32_t * rts,
                                               const device uint8_t * logp,
                                               uint32_t n, uint32_t nbands, uint32_t rows,
                                               int logI, int log_region,
                                               device uint32_t * cursor,
                                               device uint8_t * out, bklay_t lay,
                                               device uint32_t * overflow,
                                               int sieve_skip, uint32_t j_base,
                                               const device uint32_t * gate, int gate_shift,
                                               device uint32_t * index,
                                               uint32_t icap,
                                               device uint32_t * index_ovf,
                                               int skip57)
{
    CUDA_KERNEL_IDS
    const uint32_t I = 1u << logI;
    const uint32_t offmask = (1u << log_region) - 1;
    const uint32_t jb = SLABBED ? j_base : 0u;
    const uint32_t ih3 = (I >> 1) % 3u;
    const uint32_t ih5 = (I >> 1) % 5u, ih7 = (I >> 1) % 7u;
    const uint32_t lane = threadIdx.x & 31u;
    /* whole warps only (blockDim % 32 == 0), so this exit is warp-uniform and
     * the full-mask ballot below stays legal */
    if (warp >= (uint64_t)((n + 31u) >> 5) * nbands) return;
    const uint32_t band = (uint32_t)(warp % nbands);
    const uint32_t k = (uint32_t)(warp / nbands) * 32u + lane;
    const uint32_t r0 = (uint32_t)((uint64_t)band * rows / nbands);
    const uint32_t r1 = (uint32_t)((uint64_t)(band + 1) * rows / nbands);

    uint32_t q = 1, rt = 0, sl = 0;
    const bool active = k < n && rts[k] != ROWRT_NONE;
    if (active) { q = primes[k]; rt = rts[k]; sl = logp[k]; }
    uint32_t off = active
        ? (uint32_t)(((uint64_t)rt * (jb + r0) + (I >> 1)) % q) : I;

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t j = jb + r;
        /* (0,0) is the only lattice point of row 0 and is never sieved */
        bool hit = off < I && j != 0;
        if (hit && sieve_skip) {
            /* row bases are multiples of I, so parity(x) == parity(off) and
             * x & Imask == off: the same tests as k_fill_atomic */
            if (((off | j) & 1u) == 0u) hit = false;
            else if (sieve_skip > 1 && j % 3u == 0u && off % 3u == ih3) hit = false;
            else if (skip57 && pos_gcd_57(j, off, ih5, ih7)) hit = false;
        }
        const uint32_t xl = (r << logI) + off;
        if (hit && fill_gate_drops(gate, gate_shift, xl)) hit = false;
        /* every lane runs every row (the band is warp-uniform), so the
         * full-mask ballot is legal */
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) {
            const uint32_t b = xl >> log_region;
            uint32_t slot;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            /* __match_any_sync needs sm_70; before it, one atomic per hit */
            (void)mask; (void)lane;
            slot = atomicAdd(&cursor[b], 1u);
#else
            const uint32_t peers = __match_any_sync(mask, b);
            const uint32_t leader = __ffs(peers) - 1;
            slot = 0;
            if (lane == leader) slot = atomicAdd(&cursor[b], __popc(peers));
            slot = __shfl_sync(peers, slot, leader) +
                   __popc(peers & ((1u << lane) - 1u));
#endif
            uint32_t capb;
            const uint32_t base = bklay_base(lay, b, &capb);
            if (slot >= capb) atomicAdd(overflow, 1u);
            else {
                *(device uint32_t *)(out + (size_t)(base + slot) * 4) =
                    (xl & offmask) | (sl << 16);
                /* the row tier is the factor base's first n entries */
                if constexpr (INDEX) fill_store_index(index, icap, index_ovf, base + slot, slot, k);
            }
        }
        if (active) { off += rt; if (off >= q) off -= q; }
    }
}

template <bool SLABBED, bool INDEX>
static inline void k_fill_rows_body(
    device const uint32_t * primes,
    device const uint32_t * rts,
    device const uint8_t * logp,
    constant uint32_t &n,
    constant uint32_t &nbands,
    constant uint32_t &rows,
    constant int &logI,
    constant int &log_region,
    device uint32_t * cursor,
    device uint8_t * out,
    constant bklay_t &lay,
    device uint32_t * overflow,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * gate,
    constant int &gate_shift,
    device uint32_t * index,
    constant uint32_t &icap,
    device uint32_t * index_ovf,
    constant int &skip57,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    fill_rows_warp<SLABBED, INDEX>(_tid, _ntid, _bid, _lid, _bdim, _gdim, ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5,
                                   primes, rts, logp, n, nbands, rows, logI, log_region,
                                   cursor, out, lay, overflow, sieve_skip, j_base,
                                   gate, gate_shift, index, icap, index_ovf, skip57);
}

kernel void k_fill_rows_0_0(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant uint32_t &nbands [[buffer(4)]],
    constant uint32_t &rows [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    device uint32_t * cursor [[buffer(8)]],
    device uint8_t * out [[buffer(9)]],
    constant bklay_t &lay [[buffer(10)]],
    device uint32_t * overflow [[buffer(11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    device uint32_t * index_ovf [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_rows_body<false, false>(primes, rts, logp, n, nbands, rows, logI, log_region, cursor, out, lay, overflow, sieve_skip, j_base, gate_opt, gate_shift, index, icap, index_ovf, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_rows_0_1(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant uint32_t &nbands [[buffer(4)]],
    constant uint32_t &rows [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    device uint32_t * cursor [[buffer(8)]],
    device uint8_t * out [[buffer(9)]],
    constant bklay_t &lay [[buffer(10)]],
    device uint32_t * overflow [[buffer(11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    device uint32_t * index_ovf [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_rows_body<false, true>(primes, rts, logp, n, nbands, rows, logI, log_region, cursor, out, lay, overflow, sieve_skip, j_base, gate_opt, gate_shift, index, icap, index_ovf, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_rows_1_0(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant uint32_t &nbands [[buffer(4)]],
    constant uint32_t &rows [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    device uint32_t * cursor [[buffer(8)]],
    device uint8_t * out [[buffer(9)]],
    constant bklay_t &lay [[buffer(10)]],
    device uint32_t * overflow [[buffer(11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    device uint32_t * index_ovf [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_rows_body<true, false>(primes, rts, logp, n, nbands, rows, logI, log_region, cursor, out, lay, overflow, sieve_skip, j_base, gate_opt, gate_shift, index, icap, index_ovf, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_rows_1_1(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    constant uint32_t &n [[buffer(3)]],
    constant uint32_t &nbands [[buffer(4)]],
    constant uint32_t &rows [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    device uint32_t * cursor [[buffer(8)]],
    device uint8_t * out [[buffer(9)]],
    constant bklay_t &lay [[buffer(10)]],
    device uint32_t * overflow [[buffer(11)]],
    constant int &sieve_skip [[buffer(12)]],
    constant uint32_t &j_base [[buffer(13)]],
    device const uint32_t * gate [[buffer(14), function_constant(mtl_bound_14)]],
    constant int &gate_shift [[buffer(15)]],
    device uint32_t * index [[buffer(16)]],
    constant uint32_t &icap [[buffer(17)]],
    device uint32_t * index_ovf [[buffer(18)]],
    constant int &skip57 [[buffer(19)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_14) gate_opt = gate;
    k_fill_rows_body<true, true>(primes, rts, logp, n, nbands, rows, logI, log_region, cursor, out, lay, overflow, sieve_skip, j_base, gate_opt, gate_shift, index, icap, index_ovf, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* --fill-merge (finding 150): the row tier and the walk as one launch, for a
 * one-slab plan. The walk is bound by L2 requests and hardly uses the SMs; the
 * row tier is bound by issue. As two launches they run in turn, since a launch
 * waits behind the blocks another has yet to dispatch (finding 134), and as one
 * they share the card. Each block is row work or walk, evenly interleaved so
 * that neither tier waits for the other's blocks to dispatch: rblocks of row work
 * among rblocks + nwalkblk, and block i has rb of them before it. The division
 * is plain on purpose. It is exact by construction, reaching rblocks at the last
 * block, where a fixed-point ratio has to be rounded the right way: rounded down,
 * the last row block never ran (finding 148). Blocks hold whole warps, so a
 * row warp's ballot stays legal. nrow entries go to the row tier and nwalk to the
 * walk. */
template <bool INDEX>
static inline void k_fill_merged_body(
    device const uint32_t * primes,
    device const uint32_t * rts,
    device const uint8_t * logp,
    device const plat_t * plat,
    constant uint32_t &nrow,
    constant uint32_t &nwalk,
    constant uint32_t &nbands,
    constant uint32_t &rows,
    constant uint32_t &xmax,
    constant int &logI,
    constant int &log_region,
    device uint32_t * cursor,
    device uint8_t * out,
    constant bklay_t &lay,
    device uint32_t * overflow,
    constant int &sieve_skip,
    device const uint32_t * gate,
    constant int &gate_shift,
    device uint32_t * index,
    constant uint32_t &icap,
    device uint32_t * index_ovf,
    constant uint32_t &rblocks,
    constant uint32_t &nwalkblk,
    constant int &skip57,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint64_t i = blockIdx.x, nblk = (uint64_t)rblocks + nwalkblk;
    const uint64_t rb = i * rblocks / nblk, ra = (i + 1) * rblocks / nblk;
    if (ra != rb) {
        fill_rows_warp<false, INDEX>(_tid, _ntid, _bid, _lid, _bdim, _gdim, rb * (blockDim.x >> 5) + (threadIdx.x >> 5),
                                     primes, rts, logp, nrow, nbands, rows, logI, log_region,
                                     cursor, out, lay, overflow, sieve_skip, 0u,
                                     gate, gate_shift, index, icap, index_ovf, skip57);
    } else {
        fill_walk_thread<4, false, INDEX>((i - rb) * blockDim.x + threadIdx.x,
                                          bench_grid_product_u64(nwalkblk, blockDim.x),
                                          plat + nrow, logp + nrow, nwalk, xmax, logI, log_region,
                                          cursor, out, lay, overflow, nullptr, nullptr,
                                          sieve_skip, 0u, gate, gate_shift,
                                          index, icap, nrow, index_ovf, skip57);
    }
}

kernel void k_fill_merged_0(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    device const plat_t * plat [[buffer(3)]],
    constant uint32_t &nrow [[buffer(4)]],
    constant uint32_t &nwalk [[buffer(5)]],
    constant uint32_t &nbands [[buffer(6)]],
    constant uint32_t &rows [[buffer(7)]],
    constant uint32_t &xmax [[buffer(8)]],
    constant int &logI [[buffer(9)]],
    constant int &log_region [[buffer(10)]],
    device uint32_t * cursor [[buffer(11)]],
    device uint8_t * out [[buffer(12)]],
    constant bklay_t &lay [[buffer(13)]],
    device uint32_t * overflow [[buffer(14)]],
    constant int &sieve_skip [[buffer(15)]],
    device const uint32_t * gate [[buffer(16), function_constant(mtl_bound_16)]],
    constant int &gate_shift [[buffer(17)]],
    device uint32_t * index [[buffer(18)]],
    constant uint32_t &icap [[buffer(19)]],
    device uint32_t * index_ovf [[buffer(20)]],
    constant uint32_t &rblocks [[buffer(21)]],
    constant uint32_t &nwalkblk [[buffer(22)]],
    constant int &skip57 [[buffer(23)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_16) gate_opt = gate;
    k_fill_merged_body<false>(primes, rts, logp, plat, nrow, nwalk, nbands, rows, xmax, logI, log_region, cursor, out, lay, overflow, sieve_skip, gate_opt, gate_shift, index, icap, index_ovf, rblocks, nwalkblk, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_merged_1(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    device const uint8_t * logp [[buffer(2)]],
    device const plat_t * plat [[buffer(3)]],
    constant uint32_t &nrow [[buffer(4)]],
    constant uint32_t &nwalk [[buffer(5)]],
    constant uint32_t &nbands [[buffer(6)]],
    constant uint32_t &rows [[buffer(7)]],
    constant uint32_t &xmax [[buffer(8)]],
    constant int &logI [[buffer(9)]],
    constant int &log_region [[buffer(10)]],
    device uint32_t * cursor [[buffer(11)]],
    device uint8_t * out [[buffer(12)]],
    constant bklay_t &lay [[buffer(13)]],
    device uint32_t * overflow [[buffer(14)]],
    constant int &sieve_skip [[buffer(15)]],
    device const uint32_t * gate [[buffer(16), function_constant(mtl_bound_16)]],
    constant int &gate_shift [[buffer(17)]],
    device uint32_t * index [[buffer(18)]],
    constant uint32_t &icap [[buffer(19)]],
    device uint32_t * index_ovf [[buffer(20)]],
    constant uint32_t &rblocks [[buffer(21)]],
    constant uint32_t &nwalkblk [[buffer(22)]],
    constant int &skip57 [[buffer(23)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * gate_opt = nullptr;
    if (mtl_bound_16) gate_opt = gate;
    k_fill_merged_body<true>(primes, rts, logp, plat, nrow, nwalk, nbands, rows, xmax, logI, log_region, cursor, out, lay, overflow, sieve_skip, gate_opt, gate_shift, index, icap, index_ovf, rblocks, nwalkblk, skip57, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* Slabbed --fill-rows with --no-resieve-rows: k_resieve_scatter replays
 * walk_cur for the row tier as for every other entry, so each needs the first
 * lattice point at or past the slab end, as k_fill_atomic leaves it for the
 * rest. Stepping row by row to it can take ~q - I rows (rt == 1), which is the
 * single-thread tail the tier exists to remove, so pl_rows_to_hit jumps there
 * in O(log q). row_end is the GLOBAL row after this slab. */
kernel void k_rows_walk_next(
    device const uint32_t * primes [[buffer(0)]],
    device const uint32_t * rts [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &row_end [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    device const uint64_t * walk_cur [[buffer(5)]],
    device uint64_t * walk_next [[buffer(6)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t I = 1u << logI;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t kk = bench_grid_thread_x(); kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        const uint32_t rt = rts[k];
        if (rt == ROWRT_NONE) { walk_next[k] = walk_cur[k]; continue; }
        const uint32_t q = primes[k];
        const uint32_t off = (uint32_t)(((uint64_t)rt * row_end + (I >> 1)) % q);
        const uint64_t t = pl_rows_to_hit(off, rt, q, I);
        if (t == UINT64_MAX) { walk_next[k] = UINT64_MAX; continue; }
        const uint32_t o = (uint32_t)((off + (uint64_t)rt * (t % q)) % q);
        walk_next[k] = (t << logI) + o;   /* x - xmax, as k_fill_atomic */
    }
}


/* --fill-gate-shift > 0: fold the first side's survivor bitmap to one bit per
 * 2^shift positions, set when any of them survived. A superset of the bitmap,
 * so the gated fill stores somewhat more records than shift 0 would but the
 * gate is 2^shift times smaller to keep in L2. One thread per gate word. */
kernel void k_gate_fold(
    device const uint32_t * bits [[buffer(0)]],
    device uint32_t * gate [[buffer(1)]],
    constant int &shift [[buffer(2)]],
    constant uint32_t &ngword [[buffer(3)]],
    constant uint32_t &nbitword [[buffer(4)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t span = 1u << shift;          /* bitmap words per gate word */
    const uint32_t per = 32u >> shift;          /* gate bits per bitmap word */
    const uint32_t low = span == 32u ? 0xFFFFFFFFu : (1u << span) - 1u;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t w = bench_grid_thread_x(); w < ngword; w += stride) {
        uint32_t g = 0;
        for (uint32_t k = 0; k < span; k++) {
            /* the last gate word may cover past the bitmap's end: no
             * survivors there, so no gate bits */
            const uint64_t wi = (w << shift) + k;
            const uint32_t word = wi < nbitword ? bits[wi] : 0u;
            for (uint32_t c = 0; c < per; c++)
                if ((word >> (c << shift)) & low) g |= 1u << (k * per + c);
        }
        gate[w] = g;
    }
}


/* ---- small-prime line sieve, fused into apply -------------------------- */

/* Primes below bkthresh are not bucketed: they hit so often that a record per
 * hit costs more than recomputing the entry point per region. On this job they
 * are only 1,969 factor-base entries but **2.92e9 updates per special-q, 9.4x
 * the entire bucket-sieve volume** -- and 84% of that comes from the 52 entries
 * with p < 64. So the load balance across primes, not the update count, is what
 * has to be engineered.
 *
 * The region is chosen to lie inside a single j-row (log_region <= logI), which
 * makes the entry point one multiply and one remainder: within a row, hits are
 * the arithmetic progression i == rt*j (mod p). No walk state has to be carried
 * between regions, so every block is independent.
 *
 * Three tiers, sized so each entry's hit count matches the number of threads
 * assigned to it. The cut is on the entry's effective MODULUS m = q/g, not on
 * the prime: row-divisor and projective entries have a large q and a small m.
 *   m <  36:  the whole block
 *   m < 256:  one warp per entry
 *   m >= 256: one thread per entry
 * The two lower tiers share each entry's setup across a warp by shuffle
 * (RESULTS findings 101-102); see sieve_small. The cuts were 64 and 1024
 * until --tiny-fold and --tiny-table took the powers of two up to 32, and 3,
 * 5, 7 and 9, out of the walk; re-swept then, 36 and 256 are 1.1-5.3% faster
 * on six jobs (finding 145). 36 is as low as the block cut goes: the folded
 * moduli must stay below it (SS_FOLD_MAX), and no modulus, a prime power,
 * lies in 33-35. So by default the block tier walks only the moduli 11-31,
 * plus 3, 5, 7 and 9 on a side whose tables do not pay (ss_tab_count: a
 * rational side, or x^7 + 2); --no-tiny-fold and --no-tiny-table put the
 * rest back.
 * Those are the defaults, measured on a 5070 only; --ss-block-cut and
 * --ss-warp-cut set others (bench.h: SS_BLOCK_CUT_DEFAULT and the limits).
 */

template <int CELLBITS, int ATOMIC>
static inline void ss_add(threadgroup uint32_t *S, uint32_t c, uint32_t lp)
{
    const uint32_t CPW = 32 / CELLBITS;
    uint32_t v = lp << ((c % CPW) * CELLBITS);
    if (ATOMIC) atomicAdd(&S[c / CPW], v);
    else        S[c / CPW] += v;
}

/* First offset within [0,width) whose i is congruent to rt*j (mod p). TWO
 * selects the two-step reduction, for the thread tier's tail range only (see
 * the magic path below and ss_bound_ok in td.cuh). */
template <bool TWO = false>
static inline uint32_t ss_first(uint32_t p, uint32_t rt,
                                             uint32_t j, int32_t ilo,
                                             uint32_t magic, uint32_t kshift)
{
    /* Magic path: no integer division at all, just __umulhi + shift + mad.
     *
     * ONE table lookup, not three. Only `magic` has to be stored -- it needs a
     * 64-bit divide to build, so the host has to. The other two values used to
     * be stored beside it and are now derived here for free, because the extra
     * global loads cost more than the arithmetic they saved (measured: the
     * three-value form left two thirds of the available win on the table,
     * concentrated in the thread tier that has the fewest hits to amortize a
     * load over):
     *
     *   bias  p << SS_KSHIFT(logI), the same macro the host builds its bound
     *         against. Any multiple of p that is >= Ihalf will do -- it only
     *         has to make the numerator non-negative without moving the
     *         residue -- and p >= 2 gives p<<(logI-2) >= 2^(logI-1) == Ihalf.
     *         The stored "least multiple" was never worth a load; neither was
     *         a per-p shift, which is smaller still but costs more per hit
     *         than the coverage is worth (measured; see SS_KSHIFT in td.cuh).
     *   sh    floor(log2 p) == 31 - clz(p), one instruction.
     *
     * Powers of two take an AND instead: td_magic_build has to special-case
     * them (their general-form magic would be 2^32, which does not fit), and
     * the AND is cheaper than the reciprocal anyway. p == 1 never reaches this
     * branch -- ss_magic_build refuses m < 2 outright, so it takes the
     * fallback below (t % 1 == 0). Do not relax that guard on the theory that
     * the AND covers p == 1: td_magic_build's power-of-two case would then
     * evaluate 1u << 32, which is undefined.
     *
     * The uint32 arithmetic is exact because the true value is non-negative
     * and < 2^31; the host refuses the magic (magic == 0) for any entry where
     * it could not prove that, matching tdsmall_t's convention in td.cuh.
     * td_mod_magic is exact only for dividends < 2^31, which is that bound. */
    if (magic) {
        if constexpr (TWO) {
            /* TWO-STEP: the host could not prove rt*j + bias - ilo < 2^31
             * (at I16/J32768, every p above ~43,690), but did prove rt*j and
             * (rt*j mod p) + bias - ilo each are. Same magic, applied twice:
             * a few instructions, against the 64-bit remainder call below
             * that these entries took in every region (findings 110-111). A power
             * of two needs no bound at all -- p divides 2^32, so the AND is
             * exact even if the 32-bit sum wraps. */
            if ((p & (p - 1)) == 0)
                return (rt * j + (p << kshift) - (uint32_t)ilo) & (p - 1);
            const uint32_t sh = 31u - (uint32_t)__clz((int)p);
            const uint32_t r  = td_mod_magic(rt * j, p, magic, sh);
            return td_mod_magic(r + (p << kshift) - (uint32_t)ilo, p, magic, sh);
        }
        const uint32_t w = rt * j + (p << kshift) - (uint32_t)ilo;
        if ((p & (p - 1)) == 0) return w & (p - 1);
        return td_mod_magic(w, p, magic, 31u - (uint32_t)__clz((int)p));
    }
    /* ONE reduction, not two. base == rt*j (mod p), so (base - ilo) mod p is
     * just (rt*j - ilo) mod p -- the intermediate reduction to `base` buys
     * nothing. The bias makes the numerator unsigned so the sign fixup goes
     * too: p<<20 is a multiple of p (leaves the residue alone) and is >= 2^21
     * for any p >= 2, while |ilo| <= 2^(logI-1) <= 2^19 because main() pins
     * logI to [2,20]. No overflow: the uint32 product is < 2^64 and the bias
     * is < 2^52 for any bkthresh a real job sets.
     *
     * Motivation is AMD-specific: there is no integer-divide instruction, so
     * every % here is a software sequence. Removing one is removing real ALU
     * work, not one op. */
    const uint64_t t = (uint64_t)rt * j + ((uint64_t)p << 20) - (uint64_t)(int64_t)ilo;
    return (uint32_t)(t % p);
}

/* ss_magic_build (the host side of the above) and SS_KSHIFT live in td.cuh,
 * next to the td_magic_build they call -- shared by both builds rather than
 * forked, and reachable from pipeline.cuh without depending on include order. */

/* One entry's per-row setup, shared by all three tiers of sieve_small: returns
 * the first hit c0 (< 2m) and sets *mm_out to the step, or to 0 when the entry
 * has no hits in this row -- g does not divide j, or under --sieve-skip an even
 * modulus whose hits in an even row all fall on even i. */
template <bool TWO = false>
static inline uint32_t ss_setup(uint32_t e,
                                             const device uint32_t * sp,
                                             const device uint32_t * srt,
                                             const device uint32_t * sg,
                                             const device uint32_t * smag,
                                             uint32_t j, int32_t ilo,
                                             uint32_t kshift, int evenrow,
                                             thread uint32_t *mm_out)
{
    /* All four loads before the g test, so they go out together: an entry
     * costs one L2 round trip, not two. The tables do not fit in the L1 left
     * beside apply's shared memory, and the thread tier pays this once per
     * entry per region (finding 110). An entry with g not dividing j loads
     * two words it does not use; they share its lines anyway. */
    const uint32_t m = sp[e], g = sg[e], rt = srt[e];
    const uint32_t mg = smag ? smag[e] : 0u;
    *mm_out = 0;
    if (g > 1 && (j % g)) return 0;
    uint32_t c0 = ss_first<TWO>(m, rt, g > 1 ? j / g : j, ilo, mg, kshift);
    uint32_t mm = m;
    if (evenrow) {
        if (m & 1u) { if (!(c0 & 1u)) c0 += m; mm = 2u * m; }
        else if (!(c0 & 1u)) return 0;
    }
    *mm_out = mm;
    return c0;
}

/* The tier split, for BOTH callers (the pipeline and run_bench). hsp must be
 * sorted by modulus; the counts are the leading runs below each cut, which is
 * what sieve_small's packing relies on: every e < nblk has m < the block cut
 * <= SS_BLOCK_CUT_MAX and every e < nwrp has m < the warp cut <=
 * SS_WARP_CUT_MAX (bench_main checks the flags against those limits). One
 * copy, so the two callers cannot drift apart and hand the block tier a
 * modulus its 8-bit fields cannot hold. */
/* ss_tiers: host code, see the CUDA source */
static_assert(SS_BLOCK_CUT_MIN <= SS_BLOCK_CUT_DEFAULT && SS_BLOCK_CUT_DEFAULT <= SS_BLOCK_CUT_MAX
              && SS_BLOCK_CUT_DEFAULT < SS_WARP_CUT_DEFAULT && SS_WARP_CUT_DEFAULT <= SS_WARP_CUT_MAX,
              "the default cuts must pass bench_main's checks on the flags: a 0 in cfg"
              " resolves to them unchecked, and ss_tiers trusts what it gets");

/* --tiny-fold (STATUS 8b stage A, finding 129): the moduli whose hits are one constant
 * word per thread. In k_apply's init loop thread tid writes the cells
 * CPW*tid + c + k*CPW*nth, so an entry whose step in a row divides CPW*nth
 * meets the same cells of every word that thread writes. A power of two up to
 * 32 has step m in every row (an even modulus keeps its step under
 * --sieve-skip), and m == 1 has step 1, or 2 in a skipped even row; nth is a
 * multiple of 32 and CPW >= 2, so 64 divides CPW*nth and every such step does. */
#define SS_FOLD_MAX 32u
static_assert(SS_FOLD_MAX < SS_BLOCK_CUT_MIN,
              "every folded modulus must sit in the block tier's leading run, or"
              " the warp tier walks entries k_apply already added (nfold > nblk)");
/* ss_folds: host code, see the CUDA source */

/* --tiny-table (STATUS 8b stage B, finding 131): moduli 3, 5, 9 and 7, whose
 * hits k_apply's init adds from two periodic tables of 32-bit words it builds
 * per region beside the cells: table A (45 words) for m in {3, 5, 9}, table B
 * (7 words) for m == 7. Every step such an entry can have in a row -- m, or
 * 2m in a --sieve-skip even row: 3, 5, 9, 6, 10, 18 and 7, 14 -- divides
 * CPW*45 or CPW*7, so init's word w meets the cells of table words w % 45 and
 * w % 7. 208 B of the 256 B the cells leave at --region 14, so 48 B remain
 * (k_apply's comment); 9 is in because it fits, 25, 27 and 49 would not. */
#define SS_TAB_A_WORDS 45u
#define SS_TAB_B_WORDS 7u
#define SS_TAB_WORDS   (SS_TAB_A_WORDS + SS_TAB_B_WORDS)

/* Which table a modulus goes to: 0 = A, 1 = B, -1 = not tabled. The one
 * definition both the host's ss_tabled and the device's build read. */
static inline constexpr int ss_tab_of(uint32_t m)
{
    return (m == 3u || m == 5u || m == 9u) ? 0 : (m == 7u) ? 1 : -1;
}
/* Every tabled m must sit in the block tier's leading run, and its table's
 * period must cover every step it can take -- m, or 2m in a --sieve-skip even
 * row. CPW >= 2, so 2 * words cells is the smallest period; larger CPW are
 * multiples. Checked over every m below 2 * SS_BLOCK_CUT_MAX, far past any
 * modulus a table could hold, so adding one to ss_tab_of that its table
 * cannot hold (25, 27, 49: finding 131's review) fails to compile. The bound
 * stays small on purpose: build_windows.bat compiles this file with cl.exe
 * as nvcc's host compiler, and MSVC stops constexpr evaluation at 100,000
 * steps by default, which a loop to SS_WARP_CUT_MAX would pass. */
static inline constexpr bool ss_tab_set_ok()
{
    for (uint32_t m = 1; m < 2u * SS_BLOCK_CUT_MAX; m++) {
        const int t = ss_tab_of(m);
        if (t < 0) continue;
        if (m >= SS_BLOCK_CUT_MIN) return false;
        if ((2u * (t ? SS_TAB_B_WORDS : SS_TAB_A_WORDS)) % (2u * m) != 0u) return false;
    }
    return true;
}
static_assert(ss_tab_set_ok(), "a tabled modulus is outside the block tier, or its"
              " step (m or 2m) does not divide its table's period");
/* ss_tabled: host code, see the CUDA source */

/* k_apply's dynamic shared memory: the cells, plus --tiny-table's two tables
 * whenever the caller may hand it ntab > 0. One definition for both callers
 * (run_bench and pipe_side_init), so they cannot size it differently. */
/* k_apply_smem: host code, see the CUDA source */

/* The small-sieve table's order, for BOTH callers' stable sort: by modulus,
 * with --tiny-fold's entries (ss_folds) first and --tiny-table's (ss_tabled)
 * next, so k_apply can skip both as leading runs [0, nfold) and
 * [nfold, nfold + ntab). The rest stay sorted, so ss_tiers' leading runs and
 * ss_two_step_from see what they saw before (every folded or tabled m is
 * below SS_BLOCK_CUT_MIN), and the reciprocals are built afterwards by index as
 * always. Without either it is the plain modulus order. One definition, so
 * the two callers cannot drift. */
/* ss_group: host code, see the CUDA source */
/* ss_order_before: host code, see the CUDA source */

/* nfold and ntab: the lengths of those leading runs (0 when off). */
/* ss_fold_count: host code, see the CUDA source */
/* ntab is 0 unless the tabled entries are worth their cost: init reads two
 * table words per word whatever they hold, so the tables pay only where the
 * walk they replace is heavier. Expected hits per position must reach
 * SS_TAB_MIN_HITS: sum of 1/(m g), times 3/4 under --sieve-skip, which halves
 * an odd modulus's hits in even rows (every tabled m is odd, and so is its g,
 * a power of 3, 5 or 7). One root each of 3, 5, 7 and 9 is 0.79 before that
 * factor -- a rational side, or 2,1147+'s x^7 + 2, where tabling every side
 * cost apply 2.9% -- so in practice the tables go to algebraic sides with
 * several roots (c183's side 1: 16 entries, about 1.9 hits per position).
 * Below it the entries stay where the sort put them and the block tier walks
 * them like the rest. The tolerance keeps a sum that is exactly the bar from
 * rounding below it. */
#define SS_TAB_MIN_HITS 1.0
/* ss_tab_count: host code, see the CUDA source */

/* The folded entries' hits for this thread, as the word its init writes are
 * offset by. Per-row setup is ss_setup, as in every tier, so the position set
 * cannot differ from the walk's: hits are the cells c == c0 (mod mm) of the
 * region, c0 < mm, and the thread owns cell CPW*tid + c of every word it
 * writes. Lane k sets up entry base+k and the warp reads them by shuffle, as
 * the block tier does; callers launch whole warps. Sums are integer adds, so
 * adding them at init rather than by atomics is output-identical. */
template <int CELLBITS>
static inline uint32_t ss_fold_word(const device uint32_t * sp,
                                                 const device uint32_t * srt,
                                                 const device uint32_t * sg,
                                                 const device uint16_t * slp,
                                                 const device uint32_t * smag,
                                                 uint32_t nfold, uint32_t j,
                                                 int32_t ilo, int logI,
                                                 int evenrow, uint32_t tid)
{
    const uint32_t CPW = 32 / CELLBITS;
    const uint32_t kshift = SS_KSHIFT(logI);
    const uint32_t lane = tid & 31u;
    uint32_t fw = 0;
    for (uint32_t base = 0; base < nfold; base += 32u) {
        const uint32_t e = base + lane;
        uint32_t pk = 0;
        if (e < nfold) {
            uint32_t mm;
            const uint32_t c0 = ss_setup(e, sp, srt, sg, smag, j, ilo, kshift,
                                         evenrow, &mm);
            if (mm) pk = c0 | (mm << 8) | ((uint32_t)slp[e] << 16);
        }
        const uint32_t ne = (nfold - base < 32u) ? nfold - base : 32u;
        for (uint32_t k = 0; k < ne; k++) {
            const uint32_t q  = __shfl_sync(0xFFFFFFFFu, pk, k);
            const uint32_t mm = (q >> 8) & 0xFFu;
            if (!mm) continue;
            const uint32_t d = CPW * tid - (q & 0xFFu);
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++)
                if (!((d + c) & (mm - 1u))) fw += (q >> 16) << (c * CELLBITS);
        }
    }
    return fw;
}

/* --tiny-table: build tables A and B (SS_TAB_WORDS words at T) for this
 * region. Entries [e0, e0 + ntab) are the tabled ones; table A (words
 * [0, 45)) holds the hits of m in {3, 5, 9} on its CPW*45 cells, table B
 * (words [45, 52)) those of m == 7 on its CPW*7. Per-row setup is ss_setup, so
 * the position set is the walk's: a cell X is hit iff X == c0 (mod mm), c0 < mm,
 * and init's word w reads A[w % 45], B[w % 7] (see SS_TAB_A_WORDS).
 *
 * Every warp takes an equal share, so all of them reach the barrier after it
 * together: clear, barrier, then warp w takes entries e0 + w, e0 + w + nwarps,
 * ... -- each lane runs the same setup, lane k adds hit k with a shared
 * atomic (<= 30 hits per entry for CPW 2). The first version had warps 0-1
 * build every word while the rest waited: 6% fewer instructions on I16's
 * side 1 but 4 points of issue slots lost to the barrier (finding 131). The
 * caller's barrier publishes the tables before init reads them. */
template <int CELLBITS>
static inline void ss_table_build(threadgroup uint32_t *T,
                                               const device uint32_t * sp,
                                               const device uint32_t * srt,
                                               const device uint32_t * sg,
                                               const device uint16_t * slp,
                                               const device uint32_t * smag,
                                               uint32_t e0, uint32_t ntab,
                                               uint32_t j, int32_t ilo, int logI,
                                               int evenrow, uint32_t tid,
                                               uint32_t nth)
{
    const uint32_t CPW = 32 / CELLBITS;
    const uint32_t kshift = SS_KSHIFT(logI);
    const uint32_t lane = tid & 31u, warp = tid >> 5, nwarps = nth >> 5;
    for (uint32_t t = tid; t < SS_TAB_WORDS; t += nth) T[t] = 0u;
    __syncthreads();
    for (uint32_t i = warp; i < ntab; i += nwarps) {
        const uint32_t e = e0 + i;
        uint32_t mm;
        const uint32_t c0 = ss_setup(e, sp, srt, sg, smag, j, ilo, kshift,
                                     evenrow, &mm);
        if (!mm) continue;
        const bool inB = ss_tab_of(sp[e]) == 1;
        const uint32_t ncell = CPW * (inB ? SS_TAB_B_WORDS : SS_TAB_A_WORDS);
        const uint32_t lp = slp[e];
        threadgroup uint32_t *Tb = T + (inB ? SS_TAB_A_WORDS : 0u);
        for (uint32_t cell = c0 + lane * mm; cell < ncell; cell += 32u * mm)
            ss_add<CELLBITS, 1>(Tb, cell, lp);
    }
}

template <int CELLBITS, int ATOMIC, bool SLABBED = false, bool SSTAIL = true>
static inline void sieve_small(threadgroup uint32_t *S, uint32_t region, int logI, int log_region,
                            const device uint32_t * sp,
                            const device uint32_t * srt,
                            const device uint32_t * sg,
                            const device uint16_t * slp,
                            const device uint32_t * smag,
                            uint32_t nsmall, uint32_t nblk, uint32_t nwrp,
                            uint32_t nsplit, uint32_t nlead,
                            uint32_t tid, uint32_t nth, uint32_t j_base,
                            int skipeven)
{
    const uint32_t width = 1u << log_region;
    const uint32_t x0    = region << log_region;
    const uint32_t jlocal = x0 >> logI;
    uint32_t j = jlocal;
    if constexpr (SLABBED) j += j_base;
    const int32_t  ilo   = (int32_t)(x0 & ((1u << logI) - 1)) - (int32_t)(1u << (logI - 1));
    /* Loop-invariant, so it is derived once here rather than per hit: the
     * host proves its bound against SS_KSHIFT(logI) too, so both sides read
     * the same definition. */
    const uint32_t kshift = SS_KSHIFT(logI);
    const uint32_t warp = tid >> 5, lane = tid & 31, nwarps = nth >> 5;
    /* --sieve-skip: in an even row only odd i can ever be a relation -- the
     * row half of pos_both_even -- and parity(c) == parity(i) because ilo is
     * even (x0 is even, I/2 is even). An odd modulus alternates parity, so
     * start at the first odd hit and step 2m; an even one never changes it, so
     * the entry either keeps every hit or contributes nothing to this row.
     * 2m cannot wrap: bench_main caps --bkthresh, and so every line-sieved
     * modulus, at 2^30. */
    const int evenrow = skipeven && !(j & 1u);

    /* Callers launch whole warps -- bench_main refuses an --apply-threads that
     * is not a multiple of 32 -- and every tier below depends on it: the two
     * shuffle tiers need full warps, and the warp tier's stride nth >> 5 would
     * be 0 otherwise. */

    /* Every entry is (m, rt, g): hits this row only when g | j, and then at
     * i == rt*(j/g) (mod m). g == 1 is the ordinary case; m == 1 means every
     * position in the row. See pl_transform_gen. ss_setup is that per-row
     * setup, shared by all three tiers so they cannot sieve different position
     * sets. */
    #define SS_SETUP(e, MM) ss_setup((e), sp, srt, sg, smag, j, ilo, kshift, evenrow, &(MM))

    /* WHOLE-BLOCK TIER (m < the block cut), setup shared by shuffle. An entry's
     * setup is the same for every thread in the block, and the per-warp form
     * computed it in all nth/32 warps for every entry: ncu on the c183
     * algebraic side (95 entries) put that replicated setup at ~19% of
     * k_apply's samples, against ~15% for the hits (finding 101). Lane k of
     * each warp now sets up entry base+k and the warp walks those 32 entries
     * with ONE __shfl_sync each: ceil(nblk/32) setups per warp, not nblk.
     *
     * One register carries it all: m < the block cut <= SS_BLOCK_CUT_MAX <=
     * 128 bounds c0 (< 2m after the even-row shift) and the step mm (<= 2m)
     * to 8 bits each, and the log is 16. mm == 0 means "no hits in this row".
     * The host guarantees m < the block cut for every e < nblk (ss_tiers);
     * the static_assert keeps the limit inside the packing. Cell sums are integer adds, so the
     * reordering is output-identical.
     *
     * Leftover hits always land on the lowest tids, so warp 0 runs the most
     * iterations of each entry. Rotating the start thread per entry evens that
     * out and was measured SLOWER (apply +3.6%, finding 102): leave it.
     *
     * Entries [0, nlead) are not walked: k_apply added them at init
     * (--tiny-fold's ss_fold_word, then --tiny-table's tables). nlead <= nblk:
     * all are leading runs of the same table, and SS_FOLD_MAX and 9 below
     * SS_BLOCK_CUT_MIN are static_asserts. */
    static_assert(SS_BLOCK_CUT_MAX <= 128u, "block-tier fields are packed in 8 bits");
    for (uint32_t base = nlead; base < nblk; base += 32u) {
        const uint32_t e = base + lane;
        uint32_t pk = 0;
        if (e < nblk) {
            uint32_t mm;
            const uint32_t c0 = SS_SETUP(e, mm);
            if (mm) pk = c0 | (mm << 8) | ((uint32_t)slp[e] << 16);
        }
        const uint32_t ne = (nblk - base < 32u) ? nblk - base : 32u;
        for (uint32_t k = 0; k < ne; k++) {
            const uint32_t q  = __shfl_sync(0xFFFFFFFFu, pk, k);
            const uint32_t mm = (q >> 8) & 0xFFu;
            if (!mm) continue;
            const uint32_t lp = q >> 16;
            for (uint32_t c = (q & 0xFFu) + tid * mm; c < width; c += nth * mm)
                ss_add<CELLBITS,ATOMIC>(S, c, lp);
        }
    }

    /* WARP TIER (the block cut <= m < the warp cut), setup shared by shuffle
     * too. Warp w still owns entries nblk + w + i*nwarps, but instead of
     * running each entry's setup as a whole-warp sequence for its 0.5-8 hits
     * per lane, lane k sets up the warp's k-th next entry and the warp walks
     * them: apply −7.0% on c183 (finding 102). c0 and mm are < 2m < 2^16. */
    {
        static_assert(SS_WARP_CUT_MAX <= 32768u, "warp-tier c0/mm are packed in 16 bits");
        for (uint32_t base = 0; ; base += 32u) {
            const uint32_t e0 = nblk + warp + base * nwarps;
            if (e0 >= nwrp) break;
            const uint32_t e = e0 + lane * nwarps;
            uint32_t pk = 0, lp = 0;
            if (e < nwrp) {
                uint32_t mm;
                const uint32_t c0 = SS_SETUP(e, mm);
                if (mm) { pk = c0 | (mm << 16); lp = slp[e]; }
            }
            const uint32_t left = (nwrp - e0 + nwarps - 1) / nwarps;
            const uint32_t ne = left < 32u ? left : 32u;
            for (uint32_t k = 0; k < ne; k++) {
                const uint32_t q  = __shfl_sync(0xFFFFFFFFu, pk, k);
                const uint32_t kl = __shfl_sync(0xFFFFFFFFu, lp, k);
                const uint32_t mm = q >> 16;
                if (!mm) continue;
                for (uint32_t c = (q & 0xFFFFu) + lane * mm; c < width; c += 32u * mm)
                    ss_add<CELLBITS,ATOMIC>(S, c, kl);
            }
        }
    }

    /* THREAD TIER (m >= the warp cut): one thread per entry, so the setup is
     * already lane-parallel. The log is loaded with the setup's four words,
     * not after c0 is known: three dependent L2 round trips per entry became
     * one. At I16 this tier has ~6,500 entries per side, each paid in every
     * quarter-row region; the hoist is apply -2.7% there, -2.0% at c183, and
     * no more because apply is issue-bound and co-resident blocks were
     * already hiding most of the wait (finding 110).
     *
     * THE TWO-STEP TAIL. Entries at or past nsplit (ss_two_step_from) are
     * the large moduli whose one-step numerator the host could not bound --
     * at I16/J32768 every m above ~43,690 -- and take the two-step setup
     * instead of the 64-bit fallback. SSTAIL is a template constant: false
     * (no tail, nsplit == nsmall: every geometry up to logI 15 at the default
     * J) folds the select away and runs the one-step loop alone; true tests
     * e >= nsplit per entry, which is warp-uniform except in the one warp
     * that straddles it.
     *
     * One thread-tier loop per kernel instance, ON PURPOSE. Two loops in one
     * kernel -- back to back over [nwrp, nsplit) and [nsplit, nsmall), or as
     * the two arms of a runtime branch -- made ptxas compile one of them
     * without reconvergence (a YIELD and a plain BSSY in its hit loop): lanes
     * drifted apart and the block waited at the scan's barrier, apply +24%
     * at I16 for the same instructions. And testing e < nsplit in the I15
     * loop, where it is always true, cost apply +0.8% at c183 (finding 111).
     * An edit here should recount YIELD/BSSY per k_apply instance
     * (oracle/ss-two-step-20261014/sass-structure.txt, in commit cadcf3c).
     *
     * The one-step instance TRAPS on a table with a tail. Its entries past
     * nsplit carry magics proved only for the two-step form, and the
     * one-step reduction would give them silently wrong residues
     * (ss_magic_build); a launch site that skipped ss_needs_tail must fail
     * loudly instead. */
    if constexpr (!SSTAIL) {
        if (nsplit < nsmall) __trap();
    }
    for (uint32_t e = nwrp + tid; e < nsmall; e += nth) {
        const uint32_t lp = slp[e];
        uint32_t mm;
        const uint32_t c0 = (SSTAIL && e >= nsplit)
            ? ss_setup<true>(e, sp, srt, sg, smag, j, ilo, kshift, evenrow, &mm)
            : SS_SETUP(e, mm);
        if (!mm) continue;
        for (uint32_t c = c0; c < width; c += mm)
            ss_add<CELLBITS,ATOMIC>(S, c, lp);
    }
    #undef SS_SETUP
}

/* ---- stage (A): apply -- accumulate logs into a shared-memory region ---- */

/* One position's survivor test. Factored out because the threshold scan below
 * has two shapes (warp-ballot and the small-region fallback) and a predicate
 * that drifts between them would produce results that depend on --region and
 * --apply-threads -- which the --verify gate does not vary, since it compares
 * CELLS rather than survivor counts.
 *
 * las's `not_both_even` filter: x = j*I + (i + I/2) and I/2 is a power of two
 * >= 2, so parity(i) == parity(x) and parity(j) == parity(x >> logI). Both even
 * means (a,b) are both even and the relation is a duplicate of (a/2, b/2); las
 * marks these 255 so they can never survive. Off by default so that every
 * survivor count recorded before 2026-08-03 still reproduces -- except that
 * k_apply ORs in its sieve_skip argument, because the cells --sieve-skip
 * leaves unsieved must never be scanned in. */
/* The per-cell side effects that accompany the predicate: the gate-5 probe and
 * the optional dump byte. They live here for the same reason apply_keep does --
 * the threshold scan has two shapes and anything duplicated between them drifts.
 * Splitting the predicate out but leaving these inline was the first version of
 * this refactor and it left both explanatory comments stranded in the fallback,
 * which is the branch that essentially never runs. */
static inline void apply_cell_side_effects(
        uint32_t x, uint32_t v, uint32_t CINIT,
        uint32_t probe_x, device uint32_t * probe_out,
        device uint8_t * dump)
{
    /* Gate 5's GPU half: this value has been through the root transform, the FK
     * walk, the tiering, the bucket fill, the small sieve and this kernel's
     * apply. probe_out[0] is the initialised norm, so the sieved log sum the
     * PIPELINE actually produced is v - (CINIT - probe_out[0]). */
    if (probe_out && x == probe_x) probe_out[1] = v;
    /* las's byte: S = max(T - sum(logp), 0), and our cell holds
     * CINIT - T + sum, so S = CINIT - cell. */
    if (dump) {
        int32_t sv = (int32_t)CINIT - (int32_t)v;
        dump[x] = (uint8_t)(sv < 0 ? 0 : (sv > 255 ? 255 : sv));
    }
}

/* j is x's global row. The packed scan computes it once per 64 positions,
 * which is why the row is a parameter rather than derived here. */
static inline int apply_keep_row(uint32_t x, uint32_t j, uint32_t v,
                                              uint32_t THRESH, int not_both_even)
{
    return (v >= THRESH) && !(not_both_even && pos_both_even(x, j));
}

template <bool SLABBED>
static inline int apply_keep(uint32_t x, uint32_t v,
                                          uint32_t THRESH, int logI,
                                          uint32_t j_base, int not_both_even)
{
    return apply_keep_row(x, pos_row<SLABBED>(x, logI, j_base), v, THRESH,
                          not_both_even);
}

/* Whether k_apply's threshold scan takes its store path, which writes EVERY
 * survbits word of the regions it covers with a plain store, so a caller
 * whose launch covers the whole bitmap need not clear it first. One
 * definition, read by the kernel to pick its path and by the pipeline to
 * skip the clear, so the two cannot disagree. 16-bit cells take 64 positions
 * per warp step (two survbits words), 8-bit cells 32. The logI test is the
 * packed scan's: it computes one row per 64 positions, which is exact only
 * when 64 aligned positions never straddle a row. */
template <int CELLBITS>
static inline bool apply_scan_stores(int logI, int log_region,
                                                           uint32_t nth)
{
    const int min_region = (CELLBITS == 16) ? 6 : 5;
    return log_region >= min_region && (CELLBITS != 16 || logI >= 6)
        && nth >= 32u && (nth & 31u) == 0u;
}

/* Exact single-position log norm for NORM_INTERP's knots and rare Pass-2
 * fallback (row 57, finding 167). Same fp32 Horner + NORM_CANCEL_TOL fp64
 * cancellation guard + log2f as NORM_HORNER; also returns the sign bit (bit 0)
 * and cancellation flag (bit 1) for the span guard. */
template <int DEG>
static inline void apply_eval_norm(const constant norm_t &N, int32_t ii, uint32_t jj,
                                                thread float *lg_out, thread uint32_t *flags_out)
{
    const int deg = DEG > 0 ? DEG : N.deg;
    const float fi = (float)ii;
    const float fj = (float)jj;
    const float u = fmaf(N.ua, fi, N.ub * fj);
    const float v = fmaf(N.va, fi, N.vb * fj);
    float acc = N.d[deg], vp = 1.0f;
    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
    const float au = fabsf(u), av = fabsf(v);
    #pragma unroll
    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
        if (k < deg) {
            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
        }
    float s = fabsf(acc);
    uint32_t sign = (acc < 0.0f) ? 1u : 0u;
    uint32_t bad  = (s < NORM_CANCEL_TOL * aabs) ? 2u : 0u;
    if (bad) {
        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
         * integer ops (Phase 2 gate). Same computation, same rounding. */
        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
        #pragma unroll
        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
            if (k < deg) {
                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
            }
        s = sf_to_f32(sf_abs(accd));
        sign = sf_lt(accd, sf_zero(0u)) ? 1u : 0u;
    }
#ifdef NORM_FAST_LOG2
    const float l2 = __log2f(fmaxf(s, 1e-30f));
#else
    const float l2 = log2f(fmaxf(s, 1e-30f));
#endif
    *lg_out = N.scale * (N.log2M + l2 - N.bias);
    if (flags_out) *flags_out = sign | bad;
}

/* One block owns one bucket region for its entire life: it initialises the
 * cells to the log-norm bound in shared memory, accumulates every log p that
 * landed in the region, scans for survivors, and writes only the survivors
 * back. The region itself never touches global memory in either direction.
 * That is the structural advantage over CPU las, which must stream the region
 * through cache.
 *
 * Sign convention. GPU atomics are add-only, and a 16-bit half-word subtract
 * would borrow into its neighbour. So instead of "start at the norm and
 * subtract logs until small", we start at CINIT - T(x) and add, where
 * T(x) = log2|F(a,b)| - log2(q) - allowance. A position is a survivor exactly
 * when its cell reaches CINIT. Identical test, no borrow, no CAS.
 *
 * CELLBITS 16 is the doc's recommendation and is exactly correct: an
 * accumulated log cannot reach 65536. CELLBITS 8 packs four cells per word,
 * halving the shared memory a region needs -- it is measured here only to
 * price what correctness costs, since a byte cell overflows into its
 * neighbour (accumulated logs do exceed 255) and cannot be used for real.
 */
/* A polynomial degree as a type, for k_apply's init (finding 144). */

template <int CELLBITS, int ATOMIC, int NORMMODE, bool SLABBED = false,
          bool SSTAIL = true, bool NGATE = false>
/* NGATE: --norm-gate's instance, which reads ngate (the init comment). A
 * template parameter, not a test of ngate, because the test alone cost both
 * sides' apply 2.5-4.0% with the gate off (finding 141) -- SSTAIL's lesson
 * (td.cuh) again. Without it ngate is ignored and the kernel is the one
 * that predates the option.
 *
 * __launch_bounds__(512, 3): ptxas otherwise settles on 45-46 registers, which
 * fits only TWO 512-thread blocks per SM and pins theoretical occupancy at
 * 66.67%. ncu on a 5070 (sm_120) reports the limiter explicitly -- Block Limit
 * Registers 2 against Block Limit Shared Mem 3 and Block Limit Warps 3 -- so
 * registers, not the 32 KB of cells, are what cost the third block. Measured
 * paired and idle: apply -12.6%, wall -4.6% on the C194 (finding 75).
 *
 * **The budget is 40 registers, not the 42 the naive division gives.** Three
 * blocks need 65536/(512*3) = 42.67 per thread, but registers are allocated
 * per warp in units of 256 -- 8 per thread -- so a 42-register kernel is
 * charged 48, giving 65536/(48*512) = 2.67 -> two blocks and no gain at all.
 * 40 is the first value that actually yields three, and it is where ptxas
 * lands. Anyone reusing this recipe on another kernel must round DOWN to a
 * multiple of 8 before believing the arithmetic.
 *
 * ptxas lands on 40 with NO spill for all 15 instantiations (nine before
 * --norm-gate's NGATE doubled the pipeline's four; finding 141's fat build
 * shows 30-40 registers and no stack or local memory for every one on all six
 * targets, sm_75 to sm_120); total spill bytes across the whole TU stay at 0.
 * This is the mirror image of k_fill_l1, where the same annotation had to be
 * REVERTED because a widened walk pushed it past the cap into 12 spill stores:
 * check `-Xptxas -v` before assuming a cap is free, in both directions.
 *
 * **VALIDITY WINDOW -- the three-block premise is not universal.** Apply's
 * dynamic shared memory is k_apply_smem: the cells, (1 << log_region) *
 * CELLBITS / 8, plus --tiny-table's 208 B of tables (finding 131) whenever
 * that option is on. Three blocks must fit the SM's 102,400 B AFTER the
 * driver adds 1,024 B to each block and rounds it up to a 128 B granule (the
 * 5070 reports both; NVIDIA's cuda_occupancy.h applies them; sm_86 and sm_89
 * have the same 100 KB, reserve and granule). That caps a block at 33,024 B:
 * the default --region 14 is 32,976 B with the tables, **48 B to spare**
 * (256 B without them). Bucket records carry log p itself (finding 130), so
 * no factor base moves this any more. Until finding 128 a
 * per-slice log table sat beside the cells and its slices grew with the
 * factor base: I16, C194 and AS276 had zero bytes to spare and 2,1147+ ran on
 * two blocks, apply 18% slower. (This comment once said 512 slices fit, which
 * left out the reserve.) Anything that takes more than those 48 B costs the
 * third block and the whole -12.6% with clean output -- run_pipeline's banner
 * prints apply's blocks per SM and says when shared memory is the limit.
 * At --region 15 (~64 KB/block) only ONE block ever fits, so the cap
 * constrains ptxas for no occupancy gain there. It costs nothing in either
 * case, since there is no spill at 40, but do not assume the win survives a
 * larger region -- re-measure occupancy with ncu if it changes.
 *
 * The 512 is a hard ceiling, not a hint: a launch with more than 512 threads
 * per block fails outright, which is why --apply-threads is capped at
 * APPLY_THREADS_MAX rather than the 1024 a block could otherwise carry. */
static inline void apply_region_dense(uint _tid, uint _ntid, uint _bid, uint _lid, uint _bdim, uint _gdim, 
                        threadgroup uint32_t *sm, uint32_t b,
                        const device uint32_t * buckets,
                        const device uint32_t * cnt, bklay_t lay,
                        int logI, int log_region,
                        const constant norm_t &N, uint32_t CINIT, uint32_t THRESH, uint32_t tconst,
                        device uint8_t * dump,
                        device uint32_t * nsurv,
                        device uint16_t * dbg_cells,
                        uint32_t dbg_region,
                        const device uint32_t * sp, const device uint32_t * srt,
                        const device uint32_t * sg, const device uint16_t * slp,
                        const device uint32_t * smag,
                        uint32_t nsmall, uint32_t nblk, uint32_t nwrp,
                        uint32_t nsplit, uint32_t nfold, uint32_t ntab,
                        uint32_t probe_x, device uint32_t * probe_out,
                        device uint32_t * survbits, int not_both_even,
                        int sieve_skip, uint32_t j_base,
                        const device uint32_t * ngate,
                        int rec_shift = 0)
{
    CUDA_KERNEL_IDS
    const uint32_t ncell  = 1u << log_region;
    const uint32_t nword  = ncell / (32 / CELLBITS);
    const uint32_t CPW    = 32 / CELLBITS;          /* cells per 32-bit word */
    threadgroup uint32_t *S   = sm;               /* the cells are all of the shared memory */

    const uint32_t tid = threadIdx.x, nth = blockDim.x;
    const uint32_t Imask = (1u << logI) - 1;
    const int32_t  Ihalf = 1 << (logI - 1);
    const uint32_t xbase = b << log_region;
    /* --sieve-skip: both-even cells get no norm, no small-prime hits and are
     * never scanned in. The region lies in one row -- bench_main refuses
     * --region > --logI under --pipeline -- so the row is one value per block. */
    const uint32_t jblk = pos_row<SLABBED>(xbase, logI, j_base);
    const int drop_both_even = not_both_even || sieve_skip;

    /* --tiny-fold: the small sieve's power-of-two moduli <= 32, as one word
     * this thread adds to every word it initialises (ss_fold_word). nfold is
     * 0 without small primes or under --no-tiny-fold. */
    const uint32_t fw = nfold
        ? ss_fold_word<CELLBITS>(sp, srt, sg, slp, smag, nfold, jblk,
                                 (int32_t)(xbase & Imask) - Ihalf, logI,
                                 sieve_skip && !(jblk & 1u), tid)
        : 0u;

    /* --tiny-table: moduli 3, 5, 9 and 7 from two periodic tables built just
     * past the cells (ss_table_build), read by every word init writes. ntab
     * is a kernel argument, so the barrier is block-uniform; it is 0 without
     * small primes, under --no-tiny-table, or when no tabled modulus hits. */
    threadgroup const uint32_t *T = sm + nword;
    if (ntab) {
        ss_table_build<CELLBITS>(sm + nword, sp, srt, sg, slp, smag, nfold, ntab,
                                 jblk, (int32_t)(xbase & Imask) - Ihalf, logI,
                                 sieve_skip && !(jblk & 1u), tid, nth);
        __syncthreads();
    }

    /* ---- init: log-norm bound, computed in shared memory ---- */
    /* The degree as a compile-time constant (finding 144): the loop below is
     * written once over DEG and the switch after it picks the copy for this
     * side's N.deg, once per block. With DEG fixed the `k < deg` guards fold
     * away, the first Horner step's vp and vpa start from 1.0 so its two
     * multiplies fold (exactly: x * 1.0f == x), and N.d[deg] is a constant
     * index. The arithmetic and its order are unchanged, so the cells are
     * bit-identical. k_apply 5-11% faster under ncu, wall 1.5-3.0% on six
     * jobs, for 17% more compile time. EVERY legal degree has its copy: a
     * runtime-degree loop compiled beside them ran 4.5% slower than base's
     * (C1147, degree 7, when only 1, 5 and 6 were specialised), so DEG 0 --
     * the loop over N.deg -- is left only for a degree outside 1..8, which
     * poly.c refuses. NORM_CONST evaluates no norm and keeps one copy. */
    /* init_words: inlined per degree below (portlib.inline_degree_lambdas) */
    static_assert(BENCH_MAX_DEGREE == 8,
                  "one init_words copy per degree 1..BENCH_MAX_DEGREE");
    if constexpr (NORMMODE == NORM_CONST || NORMMODE == NORM_INTERP) do { /* init_words, degree 0 */
        constexpr int DEG = 0;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0);
    else switch (N.deg) {
        case 1: do { /* init_words, degree 1 */
        constexpr int DEG = 1;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 2: do { /* init_words, degree 2 */
        constexpr int DEG = 2;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 3: do { /* init_words, degree 3 */
        constexpr int DEG = 3;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 4: do { /* init_words, degree 4 */
        constexpr int DEG = 4;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 5: do { /* init_words, degree 5 */
        constexpr int DEG = 5;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 6: do { /* init_words, degree 6 */
        constexpr int DEG = 6;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 7: do { /* init_words, degree 7 */
        constexpr int DEG = 7;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        case 8: do { /* init_words, degree 8 */
        constexpr int DEG = 8;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
        default: do { /* init_words, degree 0 */
        constexpr int DEG = 0;
        const int deg = DEG > 0 ? DEG : N.deg;
        if constexpr (NORMMODE == NORM_INTERP && CELLBITS == 16 && !NGATE) {
            /* Guarded 128-cell warp quadratic norm interpolation (row 57,
             * finding 167): each warp owns a contiguous run of w_per_warp words
             * (512 words = 1024 cells at R14/512 thr), preserving w % 32 ==
             * tid % 32 so --tiny-fold (even-row period 64 cells = 32 words) is
             * exact and S[w] stores are conflict-free. Pass 0 evaluates all
             * 2*n_spans+1 knots (17 at R14) in one parallel warp step and packs
             * sign/cancel flags with __ballot_sync. Pass 1 interpolates safe
             * spans directly in cell space c(u) = CINIT - g(u) with incremental
             * tiny-table indices (no per-word % 45 / % 7). Pass 2 runs exact
             * Horner on any flagged span after the hot loop's state is dead. */
            if (norm_interp_shape_ok(logI, log_region, nth)) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t w_per_warp = nword / (nth >> 5);
                const uint32_t n_spans = w_per_warp >> 6;
                const uint32_t w_warp0 = warp * w_per_warp;
                const uint32_t x_warp0 = xbase + (w_warp0 << 1);
                const int32_t  ii_warp0 = (int32_t)(x_warp0 & Imask) - Ihalf;
                const bool skip_c0 = sieve_skip && !(jblk & 1u);

                float k_lg = 0.0f;
                uint32_t k_fl = 0u;
                if (lane <= (n_spans << 1)) {
                    apply_eval_norm<DEG>(N, ii_warp0 + (int32_t)(lane << 6), jblk,
                                         &k_lg, &k_fl);
                }
                const uint32_t sgn_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 1u) != 0u);
                const uint32_t bad_mask = __ballot_sync(0xFFFFFFFFu, (k_fl & 2u) != 0u);

                const float u0 = ((float)((int)(lane << 1) - 64)) * (1.0f / 64.0f);
                const float ctol = NORM_INTERP_CURV_TOL;
                const float stol = NORM_INTERP_SLOPE_TOL;
                const float margin_lo = stol + ctol + 2.0f;
                const float margin_hi = (float)CINIT - margin_lo;
                const float fCINIT = (float)CINIT;
                uint32_t wL = w_warp0 + lane;
                uint32_t ta = ntab ? (wL % SS_TAB_A_WORDS) : 0u;
                uint32_t tb = ntab ? (wL % SS_TAB_B_WORDS) : 0u;
                uint32_t fb_mask = 0u;

                for (uint32_t s = 0; s < n_spans; s++) {
                    const uint32_t taL = ta, tbL = tb;
                    uint32_t taR = taL + (32u % SS_TAB_A_WORDS);
                    if (taR >= SS_TAB_A_WORDS) taR -= SS_TAB_A_WORDS;
                    uint32_t tbR = tbL + (32u % SS_TAB_B_WORDS);
                    if (tbR >= SS_TAB_B_WORDS) tbR -= SS_TAB_B_WORDS;
                    ta = taR + (32u % SS_TAB_A_WORDS);
                    if (ta >= SS_TAB_A_WORDS) ta -= SS_TAB_A_WORDS;
                    tb = tbR + (32u % SS_TAB_B_WORDS);
                    if (tb >= SS_TAB_B_WORDS) tb -= SS_TAB_B_WORDS;

                    const uint32_t kL = s << 1;
                    const float gL = __shfl_sync(0xFFFFFFFFu, k_lg, (int)kL);
                    const float gM = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 1u));
                    const float gR = __shfl_sync(0xFFFFFFFFu, k_lg, (int)(kL + 2u));

                    const float a = 0.5f * (gL + gR) - gM;
                    const float b = 0.5f * (gR - gL);
                    const uint32_t m3 = 7u << kL;
                    const uint32_t sm = sgn_mask & m3;
                    const bool exact_span = ((sm != 0u) && (sm != m3)) ||
                                            ((bad_mask & m3) != 0u) ||
                                            (fabsf(a) > ctol) || (fabsf(b) > stol) ||
                                            (gM < margin_lo) || (gM > margin_hi);
                    if (exact_span) {
                        fb_mask |= (1u << s);
                        wL += 64u;
                        continue;
                    }

                    const float cM = fCINIT - gM;
                    const float ca = -a;
                    const float cb = -b;
                    const float u1 = u0 + (1.0f / 64.0f);
                    const float v0 = u0 + 1.0f;
                    const float v1 = u1 + 1.0f;

                    const uint32_t cL0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(u0, fmaf(ca, u0, cb), cM));
                    const uint32_t cL1 = (uint32_t)__float2int_rn(fmaf(u1, fmaf(ca, u1, cb), cM));
                    const uint32_t cR0 = skip_c0 ? 0u : (uint32_t)__float2int_rn(fmaf(v0, fmaf(ca, v0, cb), cM));
                    const uint32_t cR1 = (uint32_t)__float2int_rn(fmaf(v1, fmaf(ca, v1, cb), cM));

                    if (probe_out) {
                        const uint32_t xL = xbase + (wL << 1);
                        if (xL == probe_x) probe_out[0] = CINIT - cL0;
                        if (xL + 1u == probe_x) probe_out[0] = CINIT - cL1;
                        if (xL + 64u == probe_x) probe_out[0] = CINIT - cR0;
                        if (xL + 65u == probe_x) probe_out[0] = CINIT - cR1;
                    }

                    const uint32_t wR = wL + 32u;
                    S[wL] = (cL0 | (cL1 << 16)) + fw + (ntab ? (T[taL] + T[SS_TAB_A_WORDS + tbL]) : 0u);
                    S[wR] = (cR0 | (cR1 << 16)) + fw + (ntab ? (T[taR] + T[SS_TAB_A_WORDS + tbR]) : 0u);
                    wL += 64u;
                }

                if (fb_mask != 0u) {
                    while (fb_mask != 0u) {
                        const uint32_t s = (uint32_t)__ffs((int)fb_mask) - 1u;
                        fb_mask &= fb_mask - 1u;
                        for (uint32_t half_v = 0u; half_v < 2u; half_v++) {
                            const uint32_t w = w_warp0 + (s << 6) + (half_v << 5) + lane;
                            const uint32_t x0 = xbase + (w << 1);
                            const int32_t ii0 = (int32_t)(x0 & Imask) - Ihalf;
                            uint32_t t0, t1;
                            if (skip_c0) {
                                t0 = CINIT;
                            } else {
                                float ex0; apply_eval_norm<DEG>(N, ii0, jblk, &ex0, nullptr);
                                const int ti0 = (int)floorf(ex0 + 0.5f);
                                t0 = (ti0 < 0) ? 0u : ((uint32_t)ti0 > CINIT ? CINIT : (uint32_t)ti0);
                            }
                            float ex1; apply_eval_norm<DEG>(N, ii0 + 1, jblk, &ex1, nullptr);
                            const int ti1 = (int)floorf(ex1 + 0.5f);
                            t1 = (ti1 < 0) ? 0u : ((uint32_t)ti1 > CINIT ? CINIT : (uint32_t)ti1);
                            if (probe_out) {
                                if (x0 == probe_x) probe_out[0] = t0;
                                if (x0 + 1u == probe_x) probe_out[0] = t1;
                            }
                            S[w] = ((CINIT - t0) | ((CINIT - t1) << 16)) + fw +
                                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
                        }
                    }
                }
                break;
            }
        }
        for (uint32_t w = tid; w < nword; w += nth) {
            uint32_t word = 0;
            /* --norm-gate (NGATE): ngate is the OTHER side's survivor bitmap for
             * this slab. A cell whose bit is clear can never be a two-sided
             * survivor, so it gets no norm and starts at 0, like a both-even one;
             * the intersection drops whatever it scans to. The word's CPW cells
             * share one bitmap word, since CPW divides 32 and x is CPW-aligned.
             * Not warp-uniform, and need not be: a warp runs the norm below when
             * any lane's cell has a bit, and skips it when none does -- 84% of
             * side 0's 64-position groups at c135, 77% at I16 (finding 140).
             * One load per word, used at once: gathering 16 words' bits ahead in
             * one batch of loads was slower (finding 141). */
            const uint32_t xw = xbase + w * CPW;
            const uint32_t gw = NGATE ? ngate[xw >> 5] >> (xw & 31u) : ~0u;
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                uint32_t t;
                const uint32_t x = xbase + w * CPW + c;
                /* Warp-uniform: cell c has the same parity in every word, because
                 * xbase and CPW are even. */
                if (sieve_skip && pos_both_even(x, jblk)) {
                    t = CINIT;                       /* cell starts at 0 */
                } else if (NGATE && !((gw >> c) & 1u)) {
                    t = CINIT;                       /* --norm-gate: likewise */
                } else if (NORMMODE == NORM_CONST) {
                    t = tconst;
                } else {
                    const int32_t  ii = (int32_t)(x & Imask) - Ihalf;
                    const uint32_t jlocal = x >> logI;
                    uint32_t jj = jlocal;
                    if constexpr (SLABBED) jj += j_base;
                    const float fi = (float)ii;
                    const float fj = (float)jj;
                    const float u = fmaf(N.ua, fi, N.ub * fj);
                    const float v = fmaf(N.va, fi, N.vb * fj);
                    float acc = N.d[deg], vp = 1.0f;
                    /* The same Horner on |.|, which bounds the cancellation. The
                     * normalisation gives fp32 ample dynamic RANGE, but near a root
                     * line of F the terms are O(1) and cancel to something tiny, so
                     * what is left is mostly rounding noise. Measured before this
                     * guard: 144 of 63,497 positions in a band along the three real
                     * root lines rounded to the wrong sieve-log value, -3.31 to
                     * +2.57 units and BOTH SIGNS -- false survivors and lost
                     * relations alike. */
                    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
                    const float au = fabsf(u), av = fabsf(v);
                    #pragma unroll
                    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                        if (k < deg) {
                            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
                            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
                        }
                    float s = fabsf(acc);
                    if (s < NORM_CANCEL_TOL * aabs) {
                        /* redo in fp64: (a,b) exactly in int64, sum at 2^-53.
                         * Doubles are 1/64 rate on this part, but this fires on
                         * well under one cell in a thousand. */
                        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
                         * integer ops (Phase 2 gate). Same computation, same rounding. */
                        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
                        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
                        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
                        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
                        #pragma unroll
                        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
                            if (k < deg) {
                                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
                            }
                        s = sf_to_f32(sf_abs(accd));
                    }
                    /* las: S = fb_log(|F|) = floor(log2|F| * scale + 0.5).
                     * las clamps here at 255 because its cell IS a byte, and that
                     * is the whole reason `scale` exists (1.28 * 196.61 = 251.7).
                     * Our cell is 16 bits, so the ceiling is CINIT, not 255, and
                     * scale becomes a free parameter rather than a constraint --
                     * at scale 1.28 las discards 0.39 bits of resolution per
                     * position that we can keep. Clamping at 255 threw that away
                     * and, worse, would have silently flattened every norm above
                     * 255/scale into one bucket the moment anyone raised scale. */
                    /* log2f, NOT __log2f. The fast intrinsic is ~2 ulp and has no
                     * host equivalent, so the CPU replay could not mirror this
                     * expression exactly and "0 cells differ" was measuring two
                     * slightly different functions. Accurate log2f is reproducible
                     * on both sides. It was priced when norm init was 1.76 ms of a
                     * 27 ms apply; the norm is far more of apply now (32-41% of side
                     * 0's launch before --norm-gate, finding 140), so re-price it
                     * with NORM_FAST_LOG2 below -- parity keeps the accurate one
                     * either way. */
#ifdef NORM_FAST_LOG2
#warning "NORM_FAST_LOG2: __log2f breaks CPU parity; --verify and dumpcmp will \
    report spurious cell mismatches. Pricing builds only, never for relations."
                    /* PRICING SWITCH, not a shipping option: __log2f is one MUFU
                     * instruction against log2f's software sequence, and the point
                     * of building with it is to measure what the accurate version
                     * costs -- see the paragraph above for why the accurate one is
                     * the default.
                     *
                     * This SILENTLY INVALIDATES THE PARITY GATE, which is why the
                     * #warning above exists. poly.c's norm_target_host mirrors the
                     * device expression deliberately -- same float type, same
                     * clamp, same log2f -- so that "0 cells differ" means
                     * something. Building with this breaks the mirror on the
                     * device side only, and the ~2 ulp difference shows up as
                     * scattered mismatches at threshold boundaries that read
                     * exactly like a kernel regression. */
                    float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
                    float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
                    int ti = (int)floorf(lg + 0.5f);
                    const uint32_t TMAX = (CELLBITS == 8) ? 255u : CINIT;
                    t = (ti < 0) ? 0u : ((uint32_t)ti > TMAX ? TMAX : (uint32_t)ti);
                }
                if (probe_out && x == probe_x) probe_out[0] = t;
                word |= (CINIT - t) << (c * CELLBITS);
            }
            S[w] = word + fw +
                   (ntab ? T[w % SS_TAB_A_WORDS] + T[SS_TAB_A_WORDS + w % SS_TAB_B_WORDS] : 0u);
        }
    } while (0); break;
    }
    __syncthreads();

    /* ---- small primes: line-sieved straight into the same shared region ---- */
    if (nsmall)
        sieve_small<CELLBITS, ATOMIC, SLABBED, SSTAIL>(S, b, logI, log_region, sp, srt, sg, slp,
                                               smag,
                                               nsmall, nblk, nwrp, nsplit, nfold + ntab,
                                               tid, nth, j_base,
                                               sieve_skip);

    /* ---- apply ---- */
    uint32_t cap;
    device const uint32_t *const rec = buckets + ((size_t)bklay_base(lay, b, &cap) << rec_shift);
    uint32_t n = cnt[b];
    if (n > cap) n = cap;
    for (uint32_t i = tid; i < n; i += nth) {
        const uint32_t r = rec[(size_t)i << rec_shift];
        const uint32_t off = r & (ncell - 1);
        const uint32_t lp  = r >> 16;               /* the prime's log (finding 130) */
        const uint32_t w   = off / CPW;
        const uint32_t sh  = (off % CPW) * CELLBITS;
        if (ATOMIC) atomicAdd(&S[w], lp << sh);
        else        S[w] += lp << sh;               /* racy: speed-of-light probe */
    }
    __syncthreads();

    /* ---- threshold scan ----
     *
     * A WARP covers 32 consecutive positions per ballot, which is exactly one
     * survbits word, so the bitmap is written with ONE unconditional 32-bit
     * store per group instead of one atomicOr per survivor. (16-bit cells take
     * two ballots per step, positions k and k + 32 in lane k; see below.)
     * Adjacent lanes read the same shared word (CPW cells share a word), so
     * the read broadcasts rather than conflicting.
     *
     * MEASURED idle, paired, relations byte-identical throughout:
     *
     *   c147 I14/J65536  n=3   apply 83.3  -> 72.5   -12.9%
     *   c147 I14/J8192   n=3   apply 10.54 -> 9.13   -13.4%
     *   c194 I16/J32768  n=7   apply 158.1 -> 149.6   -5.4%
     *
     * **c194 is the representative job and it gets less than half the c147
     * win.** The gap is unexplained: c194 has 2x the area and 7x the two-sided
     * survivors yet a smaller ABSOLUTE saving (8.00 vs 10.78 ms), so the win
     * tracks neither positions nor survivors. Do not quote -13% as the figure.
     * (An earlier contended-card pass reported -15.0%/-9.8%; superseded.)
     *
     * ncu profiling on 2026-08-25 (finding 75) ruled out the obvious causes
     * without replacing them: all three geometries profile nearly identically
     * (DRAM 8.5-8.9%, IPC 2.88-2.91, occupancy 66.3-66.5%) and per-launch
     * instruction counts differ by 3% for the same 2^29 positions. It also
     * showed this scan is only ~3% of the kernel's instructions, so the win
     * was contention on the global atomics, not instruction count -- there is
     * no more to get by shaving the scan itself.
     *
     * The store is only race-free across blocks when a block owns whole
     * survbits words -- log_region >= 5, and >= 6 for the packed 16-bit scan,
     * whose step is two words -- so smaller regions keep the atomicOr form.
     * (The full-warp half of the guard is belt-and-braces: bench_main
     * already rejects an --apply-threads that is not a multiple of 32, but this
     * kernel is also launched directly by the standalone harness.) The whole
     * condition is apply_scan_stores, which the pipeline also reads to skip
     * its clear: the fast path makes the clear redundant, the fallback does
     * not. The standalone harness still clears unconditionally.
     *
     * **CALLER CONTRACT, unenforceable from inside the kernel.** The fast path
     * OVERWRITES survbits words rather than OR-ing into them, which is correct
     * only when every region `b` is written by at most one block and any
     * multi-launch scheme writes disjoint sets of regions (words):
     *   - `k_apply` launches `<<<nregion, athr>>>` with `b = blockIdx.x`,
     *     covering the whole slab in one launch with private per-region words.
     *   - `k_apply_sparse` + `k_apply_ovf_dense` partition the slab by whole
     *     rows: non-overflowing blocks in `k_apply_sparse` overwrite their own
     *     rows' words and overflowing blocks leave theirs untouched, after
     *     which `k_apply_ovf_dense` grid-strides over only the disjoint
     *     regions belonging to those overflowing rows.
     * A caller that assigns the same region twice or accumulates two slabs into
     * one bitmap would get a bitmap where only the last-written words are
     * correct, and only when log_region >= 5, so it would pass --region 4 and
     * fail the default --region 14. The kernel cannot check this: it never
     * sees nregion.
     *
     * nsurv is accumulated per warp and committed once. The old per-survivor
     * atomicAdd had its RETURN VALUE consumed by surv[at] = x, which forces a
     * serialising atom.global.add on one address; the list it indexed was
     * write-only in both callers and is gone, so what is left is a single
     * non-returning red.global.add per warp.
     */
    const uint32_t CMASK = (CELLBITS == 16) ? 0xFFFFu : 0xFFu;
    if (apply_scan_stores<CELLBITS>(logI, log_region, nth)) {
        const uint32_t lane = tid & 31u;
        uint32_t nlocal = 0;
        if constexpr (CELLBITS == 16) {
            /* TWO cells per lane, 32 positions apart: lane k takes positions
             * k and k + 32 of a 64-position step, so each ballot is one
             * survbits word as it stands and lanes 0 and 1 store the pair.
             * Lane k's cells sit in the same half of their words (k & 1) in
             * every step, so the shift is fixed per lane, and the row is one
             * value per step (apply_scan_stores requires logI >= 6). One cell
             * per lane spent 14-20% of this kernel's instructions at I16
             * (finding 110); this is half the steps and half the per-step
             * overhead. */
            const uint32_t ngrp = ncell >> 6;
            const uint32_t sh   = (lane & 1u) * 16u;
            /* Only the standalone harness passes either. Tested once here, the
             * per-cell pointer and position tests leave the step: they were
             * ~11 of its ~51 warp instructions. */
            const bool side_fx = probe_out || dump;
            for (uint32_t g = tid >> 5; g < ngrp; g += (nth >> 5)) {
                const uint32_t xg = xbase + (g << 6);
                const uint32_t j  = pos_row<SLABBED>(xg, logI, j_base);
                const uint32_t xa = xg + lane, xb = xa + 32u;
                const uint32_t wa = (g << 5) + (lane >> 1);
                const uint32_t va = (S[wa] >> sh) & CMASK;
                const uint32_t vb = (S[wa + 16u] >> sh) & CMASK;
                const uint32_t ma = __ballot_sync(0xFFFFFFFFu,
                    apply_keep_row(xa, j, va, THRESH, drop_both_even));
                const uint32_t mb = __ballot_sync(0xFFFFFFFFu,
                    apply_keep_row(xb, j, vb, THRESH, drop_both_even));
                /* The masks are warp-uniform, so every lane counts both and
                 * lane 0 commits; the store is predicated, not a branch (a
                 * lane-0/1 branch cost a BSSY/BSYNC pair per step). */
                nlocal += __popc(ma) + __popc(mb);
                if (survbits && lane < 2u)
                    survbits[(xg >> 5) + lane] = lane ? mb : ma;
                if (side_fx) {
                    apply_cell_side_effects(xa, va, CINIT, probe_x, probe_out, dump);
                    apply_cell_side_effects(xb, vb, CINIT, probe_x, probe_out, dump);
                }
            }
        } else {
            const uint32_t ngrp = ncell >> 5;
            for (uint32_t g = tid >> 5; g < ngrp; g += (nth >> 5)) {
                const uint32_t off = (g << 5) + lane;
                const uint32_t x   = xbase + off;
                const uint32_t v   =
                    (S[off / CPW] >> ((off % CPW) * CELLBITS)) & CMASK;
                const int keep = apply_keep<SLABBED>(x, v, THRESH, logI,
                                                     j_base, drop_both_even);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                if (lane == 0) {
                    if (survbits) survbits[x >> 5] = mask;
                    nlocal += __popc(mask);
                }
                apply_cell_side_effects(x, v, CINIT, probe_x, probe_out, dump);
            }
        }
        if (lane == 0 && nlocal) atomicAdd(nsurv, nlocal);
    } else {
        /* Fallback: the store path's launch-shape condition fails
         * (apply_scan_stores). survbits words may then be shared between
         * blocks, so the store has to be an atomicOr into a pre-cleared
         * bitmap. */
        for (uint32_t w = tid; w < nword; w += nth) {
            const uint32_t word = S[w];
            #pragma unroll
            for (uint32_t c = 0; c < CPW; c++) {
                const uint32_t v = (word >> (c * CELLBITS)) & CMASK;
                const uint32_t x = xbase + w * CPW + c;
                if (apply_keep<SLABBED>(x, v, THRESH, logI, j_base,
                                        drop_both_even)) {
                    atomicAdd(nsurv, 1u);
                    if (survbits) atomicOr(&survbits[x >> 5], 1u << (x & 31u));
                }
                apply_cell_side_effects(x, v, CINIT, probe_x, probe_out, dump);
            }
        }
    }

    /* ---- optional: dump one region for the CPU cross-check ---- */
    if (dbg_cells && b == dbg_region && CELLBITS == 16)
        for (uint32_t w = tid; w < nword; w += nth) {
            dbg_cells[2 * w]     = (uint16_t)(S[w] & 0xFFFFu);
            dbg_cells[2 * w + 1] = (uint16_t)(S[w] >> 16);
        }
}

template <int CELLBITS, int ATOMIC, int NORMMODE, bool SLABBED, bool SSTAIL, bool NGATE>
static inline void k_apply_body(
    device const uint32_t * buckets,
    device const uint32_t * cnt,
    constant bklay_t &lay,
    constant int &logI,
    constant int &log_region,
    constant norm_t &N,
    constant uint32_t &CINIT,
    constant uint32_t &THRESH,
    constant uint32_t &tconst,
    device uint8_t * dump,
    device uint32_t * nsurv,
    device uint16_t * dbg_cells,
    constant uint32_t &dbg_region,
    device const uint32_t * sp,
    device const uint32_t * srt,
    device const uint32_t * sg,
    device const uint16_t * slp,
    device const uint32_t * smag,
    constant uint32_t &nsmall,
    constant uint32_t &nblk,
    constant uint32_t &nwrp,
    constant uint32_t &nsplit,
    constant uint32_t &nfold,
    constant uint32_t &ntab,
    constant uint32_t &probe_x,
    device uint32_t * probe_out,
    device uint32_t * survbits,
    constant int &not_both_even,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * ngate,
    constant int &rec_shift,
    threadgroup uint32_t *sm,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    
    apply_region_dense<CELLBITS, ATOMIC, NORMMODE, SLABBED, SSTAIL, NGATE>(_tid, _ntid, _bid, _lid, _bdim, _gdim, 
        sm, blockIdx.x, buckets, cnt, lay, logI, log_region,
        N, CINIT, THRESH, tconst, dump, nsurv, dbg_cells, dbg_region,
        sp, srt, sg, slp, smag, nsmall, nblk, nwrp, nsplit, nfold, ntab,
        probe_x, probe_out, survbits, not_both_even, sieve_skip, j_base, ngate,
        rec_shift);
}

/* k_apply has 32 parameters, more than Metal's 31 buffer bindings, so
 * parameters 30.. travel together at buffer(30): metal_rt.h mtl_launch,
 * "THE TAIL". Generated from the kernel's own declaration. */
struct k_apply_tail_t {
    device const uint32_t * ngate;
    int rec_shift;
};
kernel void k_apply_16_0_0_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 0, 0, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_0_1_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 0, 1, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_0_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 0, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_0_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, false, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_0_0_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, false, false, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_0_1_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, false, true, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_1_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, true, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_1_0_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, true, false, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_1_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, true, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_1_1_1_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 1, true, true, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_2_0_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 2, false, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_2_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 2, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_2_1_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 2, true, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_16_1_2_1_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<16, 1, 2, true, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_8_0_0_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<8, 0, 0, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_8_0_1_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<8, 0, 1, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_8_1_0_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<8, 1, 0, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_8_1_1_0_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    constant uint32_t &tconst [[buffer(8)]],
    device uint8_t * dump [[buffer(9), function_constant(mtl_bound_9)]],
    device uint32_t * nsurv [[buffer(10)]],
    device uint16_t * dbg_cells [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &dbg_region [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    constant uint32_t &probe_x [[buffer(24)]],
    device uint32_t * probe_out [[buffer(25), function_constant(mtl_bound_25)]],
    device uint32_t * survbits [[buffer(26), function_constant(mtl_bound_26)]],
    constant int &not_both_even [[buffer(27)]],
    constant int &sieve_skip [[buffer(28)]],
    constant uint32_t &j_base [[buffer(29)]],
    constant k_apply_tail_t &_tail [[buffer(30)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint8_t * dump_opt = nullptr;
    if (mtl_bound_9) dump_opt = dump;
    device uint16_t * dbg_cells_opt = nullptr;
    if (mtl_bound_11) dbg_cells_opt = dbg_cells;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    device uint32_t * probe_out_opt = nullptr;
    if (mtl_bound_25) probe_out_opt = probe_out;
    device uint32_t * survbits_opt = nullptr;
    if (mtl_bound_26) survbits_opt = survbits;
    k_apply_body<8, 1, 1, false, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, dump_opt, nsurv, dbg_cells_opt, dbg_region, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, probe_x, probe_out_opt, survbits_opt, not_both_even, sieve_skip, j_base, _tail.ngate, _tail.rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* ---- --sparse-apply (row 53): row-wide sparse side-0 apply + fallback --- *
 *
 * Under --norm-gate, side 1's survivors are known before side 0's apply runs
 * (0.24-0.56% of positions on GNFS, 1.8-3.0% on SNFS deg-6). Dense k_apply
 * still runs per-quarter-row blocks (--region 14), repeating all ~6,500
 * thread-tier ss_setup calls 4x per row, walking block/warp atomics into
 * dead cells, and diverging in norm init when a 64-position group holds 1-2
 * survivors.
 *
 * k_apply_sparse gives one 512-thread block NROWS whole rows in <= 32.2 KB
 * static shared memory (3 blocks/SM on 100 KB SMEM, 40 regs):
 *   NROWS=1, MAX_NS=9728 -> 32,160 B smem (SNFS deg-6: ~0.1% row fallback)
 *   NROWS=2, MAX_NS=3328 -> 31,968 B smem (GNFS & logI<=15: ~0.0% fallback)
 * Any block whose survivor count exceeds MAX_NS appends its row base to
 * d_ovf_rows and returns; k_apply_ovf_dense runs apply_region_dense on only
 * those regions (zero host sync; exits immediately when *d_novf == 0). */

template <bool SLABBED, bool SSTAIL>
static inline void k_apply_ovf_dense_body(
    device const uint32_t * d_novf,
    device const uint32_t * d_ovf_rows,
    constant uint32_t &nrows_per_blk,
    device const uint32_t * buckets,
    device const uint32_t * cnt,
    constant bklay_t &lay,
    constant int &logI,
    constant int &log_region,
    constant norm_t &N,
    constant uint32_t &CINIT,
    constant uint32_t &THRESH,
    constant uint32_t &tconst,
    device uint32_t * nsurv,
    device const uint32_t * sp,
    device const uint32_t * srt,
    device const uint32_t * sg,
    device const uint16_t * slp,
    device const uint32_t * smag,
    constant uint32_t &nsmall,
    constant uint32_t &nblk,
    constant uint32_t &nwrp,
    constant uint32_t &nsplit,
    constant uint32_t &nfold,
    constant uint32_t &ntab,
    device uint32_t * survbits,
    constant int &not_both_even,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * ngate,
    constant int &rec_shift,
    threadgroup uint32_t *sm,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint32_t novf = *d_novf;
    if (!novf) return;
    
    const uint32_t rpr = 1u << (logI - log_region);
    const uint32_t regs_per_blk = nrows_per_blk * rpr;
    const uint32_t total = novf * regs_per_blk;
    for (uint32_t idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const uint32_t r0 = d_ovf_rows[idx / regs_per_blk];
        const uint32_t b  = (r0 << (logI - log_region)) + (idx % regs_per_blk);
        apply_region_dense<16, 1, NORM_HORNER, SLABBED, SSTAIL, true>(_tid, _ntid, _bid, _lid, _bdim, _gdim, 
            sm, b, buckets, cnt, lay, logI, log_region,
            N, CINIT, THRESH, tconst, nullptr, nsurv, nullptr, 0xFFFFFFFFu,
            sp, srt, sg, slp, smag, nsmall, nblk, nwrp, nsplit, nfold, ntab,
            0xFFFFFFFFu, nullptr, survbits, not_both_even, sieve_skip, j_base, ngate,
            rec_shift);
        __syncthreads();
    }
}

kernel void k_apply_ovf_dense_0_0(
    device const uint32_t * d_novf [[buffer(0)]],
    device const uint32_t * d_ovf_rows [[buffer(1)]],
    constant uint32_t &nrows_per_blk [[buffer(2)]],
    device const uint32_t * buckets [[buffer(3)]],
    device const uint32_t * cnt [[buffer(4)]],
    constant bklay_t &lay [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    constant norm_t &N [[buffer(8)]],
    constant uint32_t &CINIT [[buffer(9)]],
    constant uint32_t &THRESH [[buffer(10)]],
    constant uint32_t &tconst [[buffer(11)]],
    device uint32_t * nsurv [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    device uint32_t * survbits [[buffer(24)]],
    constant int &not_both_even [[buffer(25)]],
    constant int &sieve_skip [[buffer(26)]],
    constant uint32_t &j_base [[buffer(27)]],
    device const uint32_t * ngate [[buffer(28)]],
    constant int &rec_shift [[buffer(29)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    k_apply_ovf_dense_body<false, false>(d_novf, d_ovf_rows, nrows_per_blk, buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, survbits, not_both_even, sieve_skip, j_base, ngate, rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_ovf_dense_0_1(
    device const uint32_t * d_novf [[buffer(0)]],
    device const uint32_t * d_ovf_rows [[buffer(1)]],
    constant uint32_t &nrows_per_blk [[buffer(2)]],
    device const uint32_t * buckets [[buffer(3)]],
    device const uint32_t * cnt [[buffer(4)]],
    constant bklay_t &lay [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    constant norm_t &N [[buffer(8)]],
    constant uint32_t &CINIT [[buffer(9)]],
    constant uint32_t &THRESH [[buffer(10)]],
    constant uint32_t &tconst [[buffer(11)]],
    device uint32_t * nsurv [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    device uint32_t * survbits [[buffer(24)]],
    constant int &not_both_even [[buffer(25)]],
    constant int &sieve_skip [[buffer(26)]],
    constant uint32_t &j_base [[buffer(27)]],
    device const uint32_t * ngate [[buffer(28)]],
    constant int &rec_shift [[buffer(29)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    k_apply_ovf_dense_body<false, true>(d_novf, d_ovf_rows, nrows_per_blk, buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, survbits, not_both_even, sieve_skip, j_base, ngate, rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_ovf_dense_1_0(
    device const uint32_t * d_novf [[buffer(0)]],
    device const uint32_t * d_ovf_rows [[buffer(1)]],
    constant uint32_t &nrows_per_blk [[buffer(2)]],
    device const uint32_t * buckets [[buffer(3)]],
    device const uint32_t * cnt [[buffer(4)]],
    constant bklay_t &lay [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    constant norm_t &N [[buffer(8)]],
    constant uint32_t &CINIT [[buffer(9)]],
    constant uint32_t &THRESH [[buffer(10)]],
    constant uint32_t &tconst [[buffer(11)]],
    device uint32_t * nsurv [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    device uint32_t * survbits [[buffer(24)]],
    constant int &not_both_even [[buffer(25)]],
    constant int &sieve_skip [[buffer(26)]],
    constant uint32_t &j_base [[buffer(27)]],
    device const uint32_t * ngate [[buffer(28)]],
    constant int &rec_shift [[buffer(29)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    k_apply_ovf_dense_body<true, false>(d_novf, d_ovf_rows, nrows_per_blk, buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, survbits, not_both_even, sieve_skip, j_base, ngate, rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_ovf_dense_1_1(
    device const uint32_t * d_novf [[buffer(0)]],
    device const uint32_t * d_ovf_rows [[buffer(1)]],
    constant uint32_t &nrows_per_blk [[buffer(2)]],
    device const uint32_t * buckets [[buffer(3)]],
    device const uint32_t * cnt [[buffer(4)]],
    constant bklay_t &lay [[buffer(5)]],
    constant int &logI [[buffer(6)]],
    constant int &log_region [[buffer(7)]],
    constant norm_t &N [[buffer(8)]],
    constant uint32_t &CINIT [[buffer(9)]],
    constant uint32_t &THRESH [[buffer(10)]],
    constant uint32_t &tconst [[buffer(11)]],
    device uint32_t * nsurv [[buffer(12)]],
    device const uint32_t * sp [[buffer(13), function_constant(mtl_bound_13)]],
    device const uint32_t * srt [[buffer(14), function_constant(mtl_bound_14)]],
    device const uint32_t * sg [[buffer(15), function_constant(mtl_bound_15)]],
    device const uint16_t * slp [[buffer(16), function_constant(mtl_bound_16)]],
    device const uint32_t * smag [[buffer(17), function_constant(mtl_bound_17)]],
    constant uint32_t &nsmall [[buffer(18)]],
    constant uint32_t &nblk [[buffer(19)]],
    constant uint32_t &nwrp [[buffer(20)]],
    constant uint32_t &nsplit [[buffer(21)]],
    constant uint32_t &nfold [[buffer(22)]],
    constant uint32_t &ntab [[buffer(23)]],
    device uint32_t * survbits [[buffer(24)]],
    constant int &not_both_even [[buffer(25)]],
    constant int &sieve_skip [[buffer(26)]],
    constant uint32_t &j_base [[buffer(27)]],
    device const uint32_t * ngate [[buffer(28)]],
    constant int &rec_shift [[buffer(29)]],
    threadgroup uint32_t *sm [[threadgroup(0)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_13) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_14) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_15) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_16) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_17) smag_opt = smag;
    k_apply_ovf_dense_body<true, true>(d_novf, d_ovf_rows, nrows_per_blk, buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, tconst, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, nfold, ntab, survbits, not_both_even, sieve_skip, j_base, ngate, rec_shift, sm, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* Exact norm evaluation for one survivor (ii, jj): bit-identical to k_apply. */
template <int DEG>
static inline uint32_t sparse_norm_eval(const constant norm_t &N, int32_t ii,
                                                     uint32_t jj, uint32_t CINIT)
{
    const int deg = DEG > 0 ? DEG : N.deg;
    const float fi = (float)ii;
    const float fj = (float)jj;
    const float u = fmaf(N.ua, fi, N.ub * fj);
    const float v = fmaf(N.va, fi, N.vb * fj);
    float acc = N.d[deg], vp = 1.0f;
    float aabs = fabsf(N.d[deg]), vpa = 1.0f;
    const float au = fabsf(u), av = fabsf(v);
    #pragma unroll
    for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
        if (k < deg) {
            vp  *= v;  acc  = fmaf(acc,  u,  N.d[k] * vp);
            vpa *= av; aabs = fmaf(aabs, au, fabsf(N.d[k]) * vpa);
        }
    float s = fabsf(acc);
    if (s < NORM_CANCEL_TOL * aabs) {
        /* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in
         * integer ops (Phase 2 gate). Same computation, same rounding. */
        const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);
        const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);
        const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);
        sf64 accd = N.dd[deg], vpd = SF_ONE_D;
        #pragma unroll
        for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)
            if (k < deg) {
                vpd = sf_mul(vpd, vd);
#ifdef NORM_FP64_NO_FMA
                accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));
#else
                accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));
#endif
            }
        s = sf_to_f32(sf_abs(accd));
    }
#ifdef NORM_FAST_LOG2
    const float lg = N.scale * (N.log2M + __log2f(fmaxf(s, 1e-30f)) - N.bias);
#else
    const float lg = N.scale * (N.log2M + log2f(fmaxf(s, 1e-30f)) - N.bias);
#endif
    const int ti = (int)floorf(lg + 0.5f);
    return (ti < 0) ? 0u : ((uint32_t)ti > CINIT ? CINIT : (uint32_t)ti);
}

static inline void sparse_add(const threadgroup uint32_t *s_gate,
                                           const threadgroup uint16_t *s_rank,
                                           threadgroup uint32_t *s_sum,
                                           uint32_t w_off, uint32_t c,
                                           uint32_t lp)
{
    const uint32_t w = w_off + (c >> 5);
    const uint32_t bit = 1u << (c & 31u);
    const uint32_t gw = s_gate[w];
    if (!(gw & bit)) return;
    const uint32_t idx = (uint32_t)s_rank[w] + __popc(gw & (bit - 1u));
    atomicAdd(&s_sum[idx >> 1], lp << ((idx & 1u) * 16u));
}

/* Row 61: sparse warp-tier cutoff shift (wcut = I >> SPARSE_WRP_SHIFT, e.g.
 * 1024 at I16 -> >=64 hits/row = >=2 iters/lane in warp tier, balancing the
 * serpentine warp tier against the stripe-0-reversed thread tier with zero
 * atomics). Clamped to [nwrp, nsplit]. */
#ifndef SPARSE_WRP_SHIFT
#define SPARSE_WRP_SHIFT 6
#endif
static_assert(SPARSE_WRP_SHIFT >= 1 && SPARSE_WRP_SHIFT <= 16,
              "SPARSE_WRP_SHIFT must be in [1, 16]");

/* TEST-ONLY (0 everywhere else): cap k_apply_sparse's survivor limit to a
 * smaller value so k_apply_ovf_dense runs on ordinary jobs without raising
 * the survivor threshold. Set through DEFS (pricing build). */
#ifndef PIPE_TEST_SPARSE_MAX_NS
#define PIPE_TEST_SPARSE_MAX_NS 0
#endif

/* Caller contract: blockDim.x == 512, logI in [12, 16], log_region <= logI,
 * and gridDim.x * NROWS == rows (so rows must be even for NROWS == 2). */
template <int NROWS, int MAX_NS, bool SLABBED, bool SSTAIL>
union k_apply_sparse_s_buf_tg {
        uint16_t pos[MAX_NS];
        uint32_t sum[(MAX_NS + 1) / 2];
    };

template <int NROWS, int MAX_NS, bool SLABBED, bool SSTAIL>
static inline void k_apply_sparse_body(
    device const uint32_t * buckets,
    device const uint32_t * cnt,
    constant bklay_t &lay,
    constant int &logI,
    constant int &log_region,
    constant norm_t &N,
    constant uint32_t &CINIT,
    constant uint32_t &THRESH,
    device uint32_t * nsurv,
    device const uint32_t * sp,
    device const uint32_t * srt,
    device const uint32_t * sg,
    device const uint16_t * slp,
    device const uint32_t * smag,
    constant uint32_t &nsmall,
    constant uint32_t &nblk,
    constant uint32_t &nwrp,
    constant uint32_t &nsplit,
    device uint32_t * survbits,
    constant int &not_both_even,
    constant int &sieve_skip,
    constant uint32_t &j_base,
    device const uint32_t * ngate,
    device uint32_t * d_novf,
    device uint32_t * d_ovf_rows,
    constant int &rec_shift,
    threadgroup uint32_t *s_gate,
    threadgroup uint16_t *s_rank,
    threadgroup uint32_t *s_warp,
    threadgroup uint32_t *s_tiny_c0mm,
    threadgroup uint32_t *s_tiny_inv,
    threadgroup uint16_t *s_tiny_lp,
    threadgroup uint32_t *s_ntiny,
    threadgroup uint32_t *s_base_add,
    threadgroup k_apply_sparse_s_buf_tg<NROWS, MAX_NS, SLABBED, SSTAIL> &s_buf,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS


    const uint32_t tid = threadIdx.x, nth = 512u;
    const uint32_t lane = tid & 31u, warp = tid >> 5;
    const uint32_t I = 1u << logI;
    const int32_t  Ihalf = (int32_t)(1u << (logI - 1));
    const uint32_t wpr = 1u << (logI - 5);          /* words per row (2048 at I16) */
    const uint32_t nw = (uint32_t)NROWS * wpr;
    const uint32_t r_base = blockIdx.x * (uint32_t)NROWS;
    const uint32_t j0 = (SLABBED ? j_base : 0u) + r_base;
    const uint32_t wbase = r_base * wpr;
    const int drop_both_even = not_both_even || sieve_skip;
    const uint32_t kshift = SS_KSHIFT(logI);
    const uint32_t ntiny_lim = (nblk < 32u) ? nblk : 32u;

    /* ---- Phase 0: coalesced s_gate load, prefix popcount, overflow check ---- */
    for (uint32_t w = tid; w < nw; w += nth) {
        const uint32_t rr = (NROWS == 2 && w >= wpr) ? 1u : 0u;
        uint32_t gw = ngate[wbase + w];
        if (drop_both_even && !((j0 + rr) & 1u)) gw &= 0xAAAAAAAAu;
        s_gate[w] = gw;
    }
    __syncthreads();

    const uint32_t ngrp4 = nw >> 2;
    const uint32_t K = (ngrp4 > 512u) ? 2u : 1u;
    const uint32_t g0 = tid * K;
    uint32_t gc0 = 0u, gc1 = 0u;
    if (g0 < ngrp4) {
        const uint32_t w0 = g0 << 2;
        gc0 = __popc(s_gate[w0]) + __popc(s_gate[w0 + 1u])
            + __popc(s_gate[w0 + 2u]) + __popc(s_gate[w0 + 3u]);
    }
    if (K == 2u && (g0 + 1u) < ngrp4) {
        const uint32_t w1 = (g0 + 1u) << 2;
        gc1 = __popc(s_gate[w1]) + __popc(s_gate[w1 + 1u])
            + __popc(s_gate[w1 + 2u]) + __popc(s_gate[w1 + 3u]);
    }
    const uint32_t tsum = gc0 + gc1;
    uint32_t wscan = tsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
        if (lane >= (uint32_t)off) wscan += v;
    }
    if (lane == 31u) s_warp[warp] = wscan;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t v = (lane < 16u) ? s_warp[lane] : 0u;
        uint32_t inc = v;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t u = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= (uint32_t)off) inc += u;
        }
        if (lane < 16u) s_warp[lane] = inc - v;
        if (lane == 15u) s_warp[16] = inc;
    }
    __syncthreads();

    const uint32_t ns_tot = s_warp[16];
    if (ns_tot == 0u) {
        for (uint32_t w = tid; w < nw; w += nth) survbits[wbase + w] = 0u;
        return;
    }
    constexpr uint32_t ovf_lim =
        (PIPE_TEST_SPARSE_MAX_NS > 0 && PIPE_TEST_SPARSE_MAX_NS < MAX_NS)
        ? (uint32_t)PIPE_TEST_SPARSE_MAX_NS : (uint32_t)MAX_NS;
    if (ns_tot > ovf_lim) {
        if (tid == 0u) {
            const uint32_t slot = atomicAdd(d_novf, 1u);
            d_ovf_rows[slot] = r_base;
        }
        return;
    }

    /* Write per-word s_rank and compact survivor column offsets into s_buf.pos. */
    const uint32_t rbase = s_warp[warp] + (wscan - tsum);
    if (g0 < ngrp4) {
        uint32_t pos = rbase;
        const uint32_t w0 = g0 << 2;
        if (gc0) {
            #pragma unroll
            for (uint32_t u = 0; u < 4u; u++) {
                s_rank[w0 + u] = (uint16_t)pos;
                uint32_t gw = s_gate[w0 + u];
                const uint32_t col_hi = ((w0 + u) & (wpr - 1u)) << 5;
                while (gw) {
                    const uint32_t bit = (uint32_t)__ffs((int)gw) - 1u;
                    gw &= gw - 1u;
                    s_buf.pos[pos++] = (uint16_t)(col_hi | bit);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0; u < 4u; u++) s_rank[w0 + u] = (uint16_t)pos;
        }
    }
    if (K == 2u && (g0 + 1u) < ngrp4) {
        uint32_t pos = rbase + gc0;
        const uint32_t w1 = (g0 + 1u) << 2;
        if (gc1) {
            #pragma unroll
            for (uint32_t u = 0; u < 4u; u++) {
                s_rank[w1 + u] = (uint16_t)pos;
                uint32_t gw = s_gate[w1 + u];
                const uint32_t col_hi = ((w1 + u) & (wpr - 1u)) << 5;
                while (gw) {
                    const uint32_t bit = (uint32_t)__ffs((int)gw) - 1u;
                    gw &= gw - 1u;
                    s_buf.pos[pos++] = (uint16_t)(col_hi | bit);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0; u < 4u; u++) s_rank[w1 + u] = (uint16_t)pos;
        }
    }

    /* Piggyback sparse warp-tier cutoff search on the same barrier. */
    if (tid == 0u) {
        uint32_t lo = nwrp;
        uint32_t wcut = I >> SPARSE_WRP_SHIFT;
        if (wcut > SS_WARP_CUT_MAX) wcut = SS_WARP_CUT_MAX;
        if (wcut > 256u && nsplit > nwrp) {
            uint32_t hi = nsplit;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (sp[mid] < wcut) lo = mid + 1u;
                else hi = mid;
            }
        }
        s_warp[19] = lo;
    }

    /* Piggyback tiny-prime setup ([0, ntiny_lim)) on the same barrier.
     * For col < 65536 and 2 <= mm <= 65535, inv = ceil(2^32 / mm) gives exact
     * floor(col / mm) = __umulhi(col, inv) with no correction step. */
    if (warp < (uint32_t)NROWS) {
        const uint32_t rr = warp;
        const uint32_t jr = j0 + rr;
        const int evenrow_r = sieve_skip && !(jr & 1u);
        uint32_t c0 = 0u, mm = 0u, lp = 0u;
        if (nsmall && lane < ntiny_lim) {
            c0 = ss_setup(lane, sp, srt, sg, smag, jr, -Ihalf, kshift, evenrow_r, &mm);
            if (mm) lp = slp[lane];
        }
        uint32_t badd = (mm == 1u) ? lp : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            badd += __shfl_down_sync(0xFFFFFFFFu, badd, off);
        if (lane == 0u) s_base_add[rr] = badd;

        const uint32_t act = __ballot_sync(0xFFFFFFFFu, mm >= 2u);
        if (mm >= 2u) {
            const uint32_t slot = rr * 32u + (uint32_t)__popc(act & ((1u << lane) - 1u));
            s_tiny_c0mm[slot] = c0 | (mm << 16);
            s_tiny_inv[slot]  = (uint32_t)((0x100000000ull + mm - 1u) / mm);
            s_tiny_lp[slot]   = (uint16_t)lp;
        }
        if (lane == 0u) s_ntiny[rr] = (uint32_t)__popc(act);
    }
    __syncthreads();

    const uint32_t ns0 = (NROWS == 2) ? (uint32_t)s_rank[wpr] : ns_tot;

    /* ---- Phase 1: compacted norm init + tiny-prime register accumulation ----
     * One survivor per thread halves tail imbalance at the Phase-1 barrier
     * (especially on 2-row blocks with ns_tot ~ 600-1400). Writes uint16_t sum
     * directly over s_buf.pos[idx] (little-endian alias of s_buf.sum[idx>>1]). */
    /* init_sparse: inlined per degree below (portlib.inline_degree_lambdas) */
    /* Side 0 is degree 1 on every standard GNFS/SNFS job; specialise deg 1
     * and keep the generic loop for higher-degree side-0 polynomials so ptxas
     * holds 40 registers without spilling the 2-row instance. */
    if (N.deg == 1) do { /* init_sparse, degree 1 */
        constexpr int DEG = 1;
        for (uint32_t idx = tid; idx < ns_tot; idx += nth) {
            const uint32_t col = s_buf.pos[idx];
            const uint32_t rr  = (NROWS == 2 && idx >= ns0) ? 1u : 0u;
            const uint32_t t   = sparse_norm_eval<DEG>(N, (int32_t)col - Ihalf,
                                                       j0 + rr, CINIT);
            uint32_t val = (CINIT - t) + s_base_add[rr];
            const uint32_t nt = s_ntiny[rr];
            const uint32_t tb = rr * 32u;
            for (uint32_t k = 0; k < nt; k++) {
                const uint32_t cm  = s_tiny_c0mm[tb + k];
                const uint32_t c0  = cm & 0xFFFFu;
                const uint32_t mm  = cm >> 16;
                const uint32_t inv = s_tiny_inv[tb + k];
                if (col - __umulhi(col, inv) * mm == c0)
                    val += s_tiny_lp[tb + k];
            }
            s_buf.pos[idx] = (uint16_t)val;
        }
    } while (0);
    else            do { /* init_sparse, degree 0 */
        constexpr int DEG = 0;
        for (uint32_t idx = tid; idx < ns_tot; idx += nth) {
            const uint32_t col = s_buf.pos[idx];
            const uint32_t rr  = (NROWS == 2 && idx >= ns0) ? 1u : 0u;
            const uint32_t t   = sparse_norm_eval<DEG>(N, (int32_t)col - Ihalf,
                                                       j0 + rr, CINIT);
            uint32_t val = (CINIT - t) + s_base_add[rr];
            const uint32_t nt = s_ntiny[rr];
            const uint32_t tb = rr * 32u;
            for (uint32_t k = 0; k < nt; k++) {
                const uint32_t cm  = s_tiny_c0mm[tb + k];
                const uint32_t c0  = cm & 0xFFFFu;
                const uint32_t mm  = cm >> 16;
                const uint32_t inv = s_tiny_inv[tb + k];
                if (col - __umulhi(col, inv) * mm == c0)
                    val += s_tiny_lp[tb + k];
            }
            s_buf.pos[idx] = (uint16_t)val;
        }
    } while (0);
    __syncthreads();

    /* ---- Phase 2: batched serpentine warp tier ([ntiny_lim, nwrp_sp)) &
     * dynamic warp-stolen thread tier ([nwrp_sp, nsmall)) -- keeps 32-wide
     * parallel ss_setup while eliminating the 33-40% barrier tail. */
    if (nsmall) {
        const uint32_t nwrp_sp = s_warp[19];
        const uint32_t nwarps = 16u;
        if (ntiny_lim < nwrp_sp) {
            const uint32_t w_even = warp;
            const uint32_t w_odd  = (nwarps - 1u) - warp;
            const uint32_t my_w   = (lane & 1u) ? w_odd : w_even;
            #pragma unroll
            for (uint32_t rr = 0; rr < (uint32_t)NROWS; rr++) {
                const uint32_t jr = j0 + rr;
                const int evenrow_r = sieve_skip && !(jr & 1u);
                const uint32_t w_off = rr * wpr;
                for (uint32_t base = 0; ; base += 32u) {
                    const uint32_t b0 = ntiny_lim + base * nwarps;
                    if (b0 >= nwrp_sp) break;
                    const uint32_t e = b0 + lane * nwarps + my_w;
                    uint32_t pk = 0u, lp = 0u;
                    if (e < nwrp_sp) {
                        uint32_t mm;
                        const uint32_t c0 = ss_setup(e, sp, srt, sg, smag, jr, -Ihalf,
                                                     kshift, evenrow_r, &mm);
                        if (mm) { pk = c0 | (mm << 16); lp = slp[e]; }
                    }
                    const uint32_t left = (nwrp_sp - b0 + nwarps - 1u) / nwarps;
                    const uint32_t ne = left < 32u ? left : 32u;
                    for (uint32_t k = 0; k < ne; k++) {
                        const uint32_t q  = __shfl_sync(0xFFFFFFFFu, pk, k);
                        const uint32_t kl = __shfl_sync(0xFFFFFFFFu, lp, k);
                        const uint32_t mm = q >> 16;
                        if (!mm) continue;
                        for (uint32_t c = (q & 0xFFFFu) + lane * mm; c < I; c += 32u * mm)
                            sparse_add(s_gate, s_rank, s_buf.sum, w_off, c, kl);
                    }
                }
            }
        }

        if constexpr (!SSTAIL) {
            if (nsplit < nsmall) __trap();
        }
        /* Thread tier: static 512-prime stripes, coalesced per warp. Stripe 0
         * reverses warp order so warp 15 takes the smallest thread-tier m
         * while warp 0 carried the heaviest warp-tier m; remaining stripes run
         * forward. Cuts 16-warp skew from ~60% to ~11% with zero atomics. */
        const uint32_t tid_rev = ((15u - warp) << 5) | lane;
        for (uint32_t base = nwrp_sp; base < nsmall; base += nth) {
            const uint32_t e = base + ((base == nwrp_sp) ? tid_rev : tid);
            if (e >= nsmall) continue;
            const uint32_t lp = slp[e];
            const uint32_t m = sp[e], g = sg[e], rt = srt[e];
            const uint32_t mg = smag ? smag[e] : 0u;
            uint32_t c0_0 = 0u, mm_0 = 0u, c0_1 = 0u, mm_1 = 0u;
            if (g == 1u) {
                uint32_t raw = (SSTAIL && e >= nsplit)
                    ? ss_first<true>(m, rt, j0, -Ihalf, mg, kshift)
                    : ss_first<false>(m, rt, j0, -Ihalf, mg, kshift);
                c0_0 = raw; mm_0 = m;
                if (sieve_skip && !(j0 & 1u)) {
                    if (m & 1u) { if (!(c0_0 & 1u)) c0_0 += m; mm_0 = 2u * m; }
                    else if (!(c0_0 & 1u)) mm_0 = 0u;
                }
                if constexpr (NROWS == 2) {
                    raw += rt; if (raw >= m) raw -= m;
                    c0_1 = raw; mm_1 = m;
                    if (sieve_skip && !((j0 + 1u) & 1u)) {
                        if (m & 1u) { if (!(c0_1 & 1u)) c0_1 += m; mm_1 = 2u * m; }
                        else if (!(c0_1 & 1u)) mm_1 = 0u;
                    }
                }
            } else {
                if ((j0 % g) == 0u) {
                    c0_0 = (SSTAIL && e >= nsplit)
                        ? ss_first<true>(m, rt, j0 / g, -Ihalf, mg, kshift)
                        : ss_first<false>(m, rt, j0 / g, -Ihalf, mg, kshift);
                    mm_0 = m;
                    if (sieve_skip && !(j0 & 1u)) {
                        if (m & 1u) { if (!(c0_0 & 1u)) c0_0 += m; mm_0 = 2u * m; }
                        else if (!(c0_0 & 1u)) mm_0 = 0u;
                    }
                }
                if constexpr (NROWS == 2) {
                    const uint32_t j1 = j0 + 1u;
                    if ((j1 % g) == 0u) {
                        c0_1 = (SSTAIL && e >= nsplit)
                            ? ss_first<true>(m, rt, j1 / g, -Ihalf, mg, kshift)
                            : ss_first<false>(m, rt, j1 / g, -Ihalf, mg, kshift);
                        mm_1 = m;
                        if (sieve_skip && !(j1 & 1u)) {
                            if (m & 1u) { if (!(c0_1 & 1u)) c0_1 += m; mm_1 = 2u * m; }
                            else if (!(c0_1 & 1u)) mm_1 = 0u;
                        }
                    }
                }
            }
            if (mm_0) {
                for (uint32_t c = c0_0; c < I; c += mm_0)
                    sparse_add(s_gate, s_rank, s_buf.sum, 0u, c, lp);
            }
            if constexpr (NROWS == 2) {
                if (mm_1) {
                    for (uint32_t c = c0_1; c < I; c += mm_1)
                        sparse_add(s_gate, s_rank, s_buf.sum, wpr, c, lp);
                }
            }
        }
    }

    /* ---- Phase 3: bucket records across all NROWS * RPR regions ---- */
    {
        const uint32_t ncell = 1u << log_region;
        const uint32_t rpr = 1u << (logI - log_region);
        #pragma unroll
        for (uint32_t rr = 0; rr < (uint32_t)NROWS; rr++) {
            const uint32_t b_start = (r_base + rr) << (logI - log_region);
            const uint32_t w_off = rr * wpr;
            for (uint32_t q = 0; q < rpr; q++) {
                const uint32_t b = b_start + q;
                uint32_t cap;
                device const uint32_t *const rec = buckets + ((size_t)bklay_base(lay, b, &cap) << rec_shift);
                uint32_t n = cnt[b];
                if (n > cap) n = cap;
                const uint32_t col_base = q << log_region;
                for (uint32_t i = tid; i < n; i += nth) {
                    const uint32_t r  = rec[(size_t)i << rec_shift];
                    const uint32_t c  = col_base + (r & (ncell - 1u));
                    const uint32_t lp = r >> 16;
                    sparse_add(s_gate, s_rank, s_buf.sum, w_off, c, lp);
                }
            }
        }
    }
    __syncthreads();

    /* ---- Phase 4: direct threshold scan over s_gate (no s_pos, no atomicOr,
     * two fewer barriers; s_rank[w] gives exact starting compacted index). ---- */
    uint32_t nlocal = 0u;
    for (uint32_t w = tid; w < nw; w += nth) {
        uint32_t gw = s_gate[w];
        uint32_t out = 0u;
        if (gw) {
            uint32_t idx = s_rank[w];
            do {
                const uint32_t bit = (uint32_t)__ffs((int)gw) - 1u;
                gw &= gw - 1u;
                const uint32_t sw = s_buf.sum[idx >> 1];
                const uint32_t v = (sw >> ((idx & 1u) * 16u)) & 0xFFFFu;
                if (v >= THRESH) { out |= (1u << bit); nlocal++; }
                idx++;
            } while (gw);
        }
        survbits[wbase + w] = out;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        nlocal += __shfl_down_sync(0xFFFFFFFFu, nlocal, off);
    if (lane == 0u && nlocal) atomicAdd(nsurv, nlocal);
}

kernel void k_apply_sparse_1_9728_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[1 * 2048];
    threadgroup uint16_t s_rank[1 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[1 * 32];
    threadgroup uint32_t s_tiny_inv[1 * 32];
    threadgroup uint16_t s_tiny_lp[1 * 32];
    threadgroup uint32_t s_ntiny[1];
    threadgroup uint32_t s_base_add[1];
    threadgroup k_apply_sparse_s_buf_tg<1, 9728, false, false> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<1, 9728, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_1_9728_0_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[1 * 2048];
    threadgroup uint16_t s_rank[1 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[1 * 32];
    threadgroup uint32_t s_tiny_inv[1 * 32];
    threadgroup uint16_t s_tiny_lp[1 * 32];
    threadgroup uint32_t s_ntiny[1];
    threadgroup uint32_t s_base_add[1];
    threadgroup k_apply_sparse_s_buf_tg<1, 9728, false, true> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<1, 9728, false, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_1_9728_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[1 * 2048];
    threadgroup uint16_t s_rank[1 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[1 * 32];
    threadgroup uint32_t s_tiny_inv[1 * 32];
    threadgroup uint16_t s_tiny_lp[1 * 32];
    threadgroup uint32_t s_ntiny[1];
    threadgroup uint32_t s_base_add[1];
    threadgroup k_apply_sparse_s_buf_tg<1, 9728, true, false> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<1, 9728, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_1_9728_1_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[1 * 2048];
    threadgroup uint16_t s_rank[1 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[1 * 32];
    threadgroup uint32_t s_tiny_inv[1 * 32];
    threadgroup uint16_t s_tiny_lp[1 * 32];
    threadgroup uint32_t s_ntiny[1];
    threadgroup uint32_t s_base_add[1];
    threadgroup k_apply_sparse_s_buf_tg<1, 9728, true, true> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<1, 9728, true, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_2_3328_0_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[2 * 2048];
    threadgroup uint16_t s_rank[2 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[2 * 32];
    threadgroup uint32_t s_tiny_inv[2 * 32];
    threadgroup uint16_t s_tiny_lp[2 * 32];
    threadgroup uint32_t s_ntiny[2];
    threadgroup uint32_t s_base_add[2];
    threadgroup k_apply_sparse_s_buf_tg<2, 3328, false, false> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<2, 3328, false, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_2_3328_0_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[2 * 2048];
    threadgroup uint16_t s_rank[2 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[2 * 32];
    threadgroup uint32_t s_tiny_inv[2 * 32];
    threadgroup uint16_t s_tiny_lp[2 * 32];
    threadgroup uint32_t s_ntiny[2];
    threadgroup uint32_t s_base_add[2];
    threadgroup k_apply_sparse_s_buf_tg<2, 3328, false, true> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<2, 3328, false, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_2_3328_1_0(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[2 * 2048];
    threadgroup uint16_t s_rank[2 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[2 * 32];
    threadgroup uint32_t s_tiny_inv[2 * 32];
    threadgroup uint16_t s_tiny_lp[2 * 32];
    threadgroup uint32_t s_ntiny[2];
    threadgroup uint32_t s_base_add[2];
    threadgroup k_apply_sparse_s_buf_tg<2, 3328, true, false> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<2, 3328, true, false>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_apply_sparse_2_3328_1_1(
    device const uint32_t * buckets [[buffer(0)]],
    device const uint32_t * cnt [[buffer(1)]],
    constant bklay_t &lay [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    constant norm_t &N [[buffer(5)]],
    constant uint32_t &CINIT [[buffer(6)]],
    constant uint32_t &THRESH [[buffer(7)]],
    device uint32_t * nsurv [[buffer(8)]],
    device const uint32_t * sp [[buffer(9), function_constant(mtl_bound_9)]],
    device const uint32_t * srt [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint32_t * sg [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint16_t * slp [[buffer(12), function_constant(mtl_bound_12)]],
    device const uint32_t * smag [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &nsmall [[buffer(14)]],
    constant uint32_t &nblk [[buffer(15)]],
    constant uint32_t &nwrp [[buffer(16)]],
    constant uint32_t &nsplit [[buffer(17)]],
    device uint32_t * survbits [[buffer(18)]],
    constant int &not_both_even [[buffer(19)]],
    constant int &sieve_skip [[buffer(20)]],
    constant uint32_t &j_base [[buffer(21)]],
    device const uint32_t * ngate [[buffer(22)]],
    device uint32_t * d_novf [[buffer(23)]],
    device uint32_t * d_ovf_rows [[buffer(24)]],
    constant int &rec_shift [[buffer(25)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_gate[2 * 2048];
    threadgroup uint16_t s_rank[2 * 2048];
    threadgroup uint32_t s_warp[20];
    threadgroup uint32_t s_tiny_c0mm[2 * 32];
    threadgroup uint32_t s_tiny_inv[2 * 32];
    threadgroup uint16_t s_tiny_lp[2 * 32];
    threadgroup uint32_t s_ntiny[2];
    threadgroup uint32_t s_base_add[2];
    threadgroup k_apply_sparse_s_buf_tg<2, 3328, true, true> s_buf;
    device const uint32_t * sp_opt = nullptr;
    if (mtl_bound_9) sp_opt = sp;
    device const uint32_t * srt_opt = nullptr;
    if (mtl_bound_10) srt_opt = srt;
    device const uint32_t * sg_opt = nullptr;
    if (mtl_bound_11) sg_opt = sg;
    device const uint16_t * slp_opt = nullptr;
    if (mtl_bound_12) slp_opt = slp;
    device const uint32_t * smag_opt = nullptr;
    if (mtl_bound_13) smag_opt = smag;
    k_apply_sparse_body<2, 3328, true, true>(buckets, cnt, lay, logI, log_region, N, CINIT, THRESH, nsurv, sp_opt, srt_opt, sg_opt, slp_opt, smag_opt, nsmall, nblk, nwrp, nsplit, survbits, not_both_even, sieve_skip, j_base, ngate, d_novf, d_ovf_rows, rec_shift, s_gate, s_rank, s_warp, s_tiny_c0mm, s_tiny_inv, s_tiny_lp, s_ntiny, s_base_add, s_buf, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* ---- stage (c) level 1: shared-memory staged split into super-buckets -- */

/* NBUF open output streams per block. The doc's rule: fan-out per pass is
 * bounded by how many buffers fit in shared memory, and each flush is one
 * atomic and one full-cache-line store, not one atomic per record. */
#define L1_NBUF   128
#define L1_CAP     61        /* uint32 slots = 256 B; 128*64*4 = 32 KB static smem */
#define L1_RUNMAX   8        /* max positions aggregated per reservation   */
#define L1_FLUSH  (L1_CAP - L1_RUNMAX)

/* Run-aggregated variant. A (p,r) walk emits positions in monotone
 * increasing order, so consecutive hits usually land in the SAME
 * super-bucket -- for the smallest bucket-sieved primes, which produce most
 * of the volume, many in a row do. Collect a run and reserve it with ONE
 * shared atomic, which also cuts the number of block barriers by the same
 * factor. The barrier-per-record version this replaces spent 30% of its
 * issue slots stalled on barriers at 7.5% of DRAM peak. */
kernel void k_fill_l1(
    device const plat_t * plat [[buffer(0)]],
    constant uint32_t &n [[buffer(1)]],
    constant uint32_t &xmax [[buffer(2)]],
    constant int &logI [[buffer(3)]],
    constant int &log_super [[buffer(4)]],
    device uint32_t * cursor [[buffer(5)]],
    device uint32_t * out [[buffer(6)]],
    constant uint32_t &cap [[buffer(7)]],
    device uint32_t * overflow [[buffer(8)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS
    threadgroup uint _sync_or_flag[1];

    threadgroup uint32_t buf[L1_NBUF * L1_CAP];
    threadgroup uint32_t cnt[L1_NBUF];
    threadgroup uint32_t base[L1_NBUF];

    const uint32_t Imask = (1u << logI) - 1;
    const uint32_t tid = threadIdx.x, nth = blockDim.x;

    for (uint32_t i = tid; i < L1_NBUF; i += nth) cnt[i] = 0;
    __syncthreads();

    const uint64_t stride = bench_grid_product_u64(gridDim.x, nth);
    uint64_t k = bench_grid_product_u64(blockIdx.x, nth) + tid;
    plat_t P; P.inc_warp = PL_INVALID;
    /* This walk stays 32-bit, unlike k_fill_atomic's. Converting it to
     * pl_next64 was tried on 2026-08-24 and REVERTED: __launch_bounds__(512, 3)
     * above caps this kernel at 40 registers, HEAD fits in exactly 40 with no
     * spill, and the two extra 64-bit live values push it over -- ptxas honours
     * the bound by spilling rather than by dropping to 2 blocks/SM.
     *
     *     HEAD:      40 regs, 0 stack,  0 spill st,  0 spill ld
     *     converted: 40 regs, 8 stack, 12 spill st,  8 spill ld
     *
     * The conversion existed only to keep the fill-strategy A/B honest, and
     * buying that with local-memory traffic in one strategy defeats its own
     * purpose. If this kernel is ever revisited, raise or drop the launch bound
     * first and re-measure; do not widen the walk underneath it. */
    uint32_t x = 0;
    int active = 0;

    for (;;) {
        if (!active) {                       /* pick up the next prime */
            while (k < n) {
                P = plat[(uint32_t)k];
                if (P.inc_warp != PL_INVALID) { x = pl_first(&P, logI); active = (x < xmax); }
                k += stride;
                if (active) break;
            }
        }
        if (!__syncthreads_or(active)) break;

        if (active) {
            /* gather a run of consecutive positions in one super-bucket */
            uint32_t run[L1_RUNMAX];
            const uint32_t b = x >> log_super;
            uint32_t nrun = 0, xn = x;
            do {
                run[nrun++] = xn;
                xn = pl_next(xn, &P, Imask);
            } while (nrun < L1_RUNMAX && xn < xmax && (xn >> log_super) == b);

            uint32_t slot = atomicAdd(&cnt[b], nrun);
            if (slot + nrun <= L1_CAP) {
                for (uint32_t t = 0; t < nrun; t++) buf[b * L1_CAP + slot + t] = run[t];
                x = xn;
                active = (x < xmax);
            } else {
                atomicSub(&cnt[b], nrun);    /* keep cnt exact; retry after flush */
            }
        }
        __syncthreads();

        /* flush buffers at/over the high-water mark. One warp per buffer. */
        const uint32_t warp = tid >> 5, lane = tid & 31, nwarp = nth >> 5;
        for (uint32_t b = warp; b < L1_NBUF; b += nwarp) {
            uint32_t c = cnt[b];
            if (c < L1_FLUSH) continue;
            if (lane == 0) base[b] = atomicAdd(&cursor[b], c);
            __syncwarp();
            uint32_t dst = base[b];
            if (dst + c <= cap) {
                for (uint32_t t = lane; t < c; t += 32)
                    out[(size_t)b * cap + dst + t] = buf[b * L1_CAP + t];
            } else if (lane == 0) atomicAdd(overflow, c);
            __syncwarp();
            if (lane == 0) cnt[b] = 0;
        }
        __syncthreads();
    }

    /* drain partial buffers */
    {
        const uint32_t warp = tid >> 5, lane = tid & 31, nwarp = nth >> 5;
        for (uint32_t b = warp; b < L1_NBUF; b += nwarp) {
            uint32_t c = cnt[b];
            if (c == 0) continue;
            if (lane == 0) base[b] = atomicAdd(&cursor[b], c);
            __syncwarp();
            uint32_t dst = base[b];
            if (dst + c <= cap) {
                for (uint32_t t = lane; t < c; t += 32)
                    out[(size_t)b * cap + dst + t] = buf[b * L1_CAP + t];
            } else if (lane == 0) atomicAdd(overflow, c);
            __syncwarp();
            if (lane == 0) cnt[b] = 0;
        }
    }
}


/* ---- stage (c) level 2: split one super-bucket into regions ----------- */

#define L2_NBUF 128
#define L2_CAP   61

template <int RECBYTES>
static inline void k_fill_l2_body(
    device const uint32_t * in,
    device const uint32_t * incnt,
    constant uint32_t &in_cap,
    constant int &log_region,
    constant int &log_super,
    device uint32_t * cursor,
    device uint8_t * out,
    constant uint32_t &cap,
    device uint32_t * overflow,
    threadgroup uint *_sync_or_flag,
    threadgroup uint32_t *buf,
    threadgroup uint32_t *cnt,
    threadgroup uint32_t *base,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint32_t sb = blockIdx.x;              /* one block per super-bucket */
    uint32_t nrec = incnt[sb];
    if (nrec > in_cap) nrec = in_cap;   /* L1 cursor may overrun on overflow */
    const uint32_t offmask = (1u << log_region) - 1;
    const uint32_t regions_per_super = 1u << (log_super - log_region);
    const uint32_t tid = threadIdx.x, nth = blockDim.x;

    for (uint32_t i = tid; i < L2_NBUF; i += nth) cnt[i] = 0;
    __syncthreads();

    uint32_t idx = tid;
    uint32_t pending = 0, prec = 0;
    for (;;) {
        int have = 0;
        if (pending) { have = 1; }
        else if (idx < nrec) { prec = in[(size_t)sb * in_cap + idx]; have = 1; }
        if (!__syncthreads_or(have)) break;

        if (have) {
            uint32_t b = (prec >> log_region) & (regions_per_super - 1);
            uint32_t slot = atomicAdd(&cnt[b], 1u);
            if (slot < L2_CAP) {
                buf[b * L2_CAP + slot] = prec;
                pending = 0; idx += nth;
            } else pending = 1;
        }
        __syncthreads();

        const uint32_t warp = tid >> 5, lane = tid & 31, nwarp = nth >> 5;
        for (uint32_t b = warp; b < regions_per_super; b += nwarp) {
            uint32_t c = cnt[b];
            if (c < L2_CAP) continue;
            uint32_t gb = sb * regions_per_super + b;
            if (lane == 0) base[b] = atomicAdd(&cursor[gb], L2_CAP);
            __syncwarp();
            uint32_t dst = base[b];
            if (dst + L2_CAP <= cap) {
                for (uint32_t t = lane; t < L2_CAP; t += 32) {
                    uint32_t v = buf[b * L2_CAP + t];
                    size_t at = ((size_t)gb * cap + dst + t) * RECBYTES;
                    if (RECBYTES == 2) *(device uint16_t *)(out + at) = (uint16_t)(v & offmask);
                    else               *(device uint32_t *)(out + at) = (v & offmask);
                }
            } else if (lane == 0) atomicAdd(overflow, L2_CAP);
            __syncwarp();
            if (lane == 0) cnt[b] = 0;
        }
        __syncthreads();
    }

    const uint32_t warp = tid >> 5, lane = tid & 31, nwarp = nth >> 5;
    for (uint32_t b = warp; b < regions_per_super; b += nwarp) {
        uint32_t c = cnt[b];
        if (c == 0) continue;
        if (c > L2_CAP) c = L2_CAP;
        uint32_t gb = sb * regions_per_super + b;
        if (lane == 0) base[b] = atomicAdd(&cursor[gb], c);
        __syncwarp();
        uint32_t dst = base[b];
        if (dst + c <= cap) {
            for (uint32_t t = lane; t < c; t += 32) {
                uint32_t v = buf[b * L2_CAP + t];
                size_t at = ((size_t)gb * cap + dst + t) * RECBYTES;
                if (RECBYTES == 2) *(device uint16_t *)(out + at) = (uint16_t)(v & offmask);
                else               *(device uint32_t *)(out + at) = (v & offmask);
            }
        } else if (lane == 0) atomicAdd(overflow, c);
        __syncwarp();
    }
}

kernel void k_fill_l2_2(
    device const uint32_t * in [[buffer(0)]],
    device const uint32_t * incnt [[buffer(1)]],
    constant uint32_t &in_cap [[buffer(2)]],
    constant int &log_region [[buffer(3)]],
    constant int &log_super [[buffer(4)]],
    device uint32_t * cursor [[buffer(5)]],
    device uint8_t * out [[buffer(6)]],
    constant uint32_t &cap [[buffer(7)]],
    device uint32_t * overflow [[buffer(8)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint _sync_or_flag[1];
    threadgroup uint32_t buf[L2_NBUF * L2_CAP];
    threadgroup uint32_t cnt[L2_NBUF];
    threadgroup uint32_t base[L2_NBUF];
    k_fill_l2_body<2>(in, incnt, in_cap, log_region, log_super, cursor, out, cap, overflow, _sync_or_flag, buf, cnt, base, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_fill_l2_4(
    device const uint32_t * in [[buffer(0)]],
    device const uint32_t * incnt [[buffer(1)]],
    constant uint32_t &in_cap [[buffer(2)]],
    constant int &log_region [[buffer(3)]],
    constant int &log_super [[buffer(4)]],
    device uint32_t * cursor [[buffer(5)]],
    device uint8_t * out [[buffer(6)]],
    constant uint32_t &cap [[buffer(7)]],
    device uint32_t * overflow [[buffer(8)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint _sync_or_flag[1];
    threadgroup uint32_t buf[L2_NBUF * L2_CAP];
    threadgroup uint32_t cnt[L2_NBUF];
    threadgroup uint32_t base[L2_NBUF];
    k_fill_l2_body<4>(in, incnt, in_cap, log_region, log_super, cursor, out, cap, overflow, _sync_or_flag, buf, cnt, base, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


static inline uint32_t bgcd(uint32_t u, uint32_t v)
{
    /* gcd(u,0) = u. k_intersect_compact drops row j = 0 before it gets here
     * (finding 156), but the function stays a plain gcd. */
    if (!u) return v;
    if (!v) return u;
    int s = __ffs(u | v) - 1;
    u >>= __ffs(u) - 1;
    do {
        v >>= __ffs(v) - 1;
        if (u > v) { uint32_t t = u; u = v; v = t; }
        v -= u;
    } while (v);
    return u << s;
}


/* ---- recovery: the A/B ------------------------------------------------- *
 *
 * A: re-walk the factor base and test each hit against a hierarchical
 *    survivor filter. Touches no bucket memory at all.
 * B: stream the retained bucket array and keep the records that land on a
 *    survivor -- CADO's `purge`. Our 4 B record carries log p (finding 130;
 *    a slice index before) rather than a within-slice offset, so it cannot
 *    name the prime; that is a
 *    correctness gap, NOT a cost one. The memory traffic being measured here
 *    is exactly the traffic layout B would have, because the record is 4 B
 *    either way and every record is read exactly once.
 */
/* One summary bit per `wper` words of the full bitmap. wper == 2 reproduces
 * k_build_summary's 1-bit-per-64-positions table. Whole output words are built
 * by one thread, including a zero-padded partial final word, so unlike
 * k_build_summary this needs neither atomics nor a cudaMemset between slabs. */
kernel void k_build_summary_g(
    device const uint32_t * bits [[buffer(0)]],
    constant uint32_t &nword [[buffer(1)]],
    constant uint32_t &wper [[buffer(2)]],
    device uint32_t * summary [[buffer(3)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t span = wper * 32u;
    const uint32_t nsw = (nword + span - 1u) / span;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t ww = bench_grid_thread_x(); ww < nsw; ww += stride) {
        const uint32_t w = (uint32_t)ww;
        uint32_t out = 0;
        for (uint32_t b = 0; b < 32; b++) {
            uint32_t o = 0;
            const uint32_t base = (w * 32u + b) * wper;
            if (base >= nword) break;
            for (uint32_t k = 0; k < wper && base + k < nword; k++)
                o |= bits[base + k];
            if (o) out |= 1u << b;
        }
        summary[w] = out;
    }
}


kernel void k_build_summary(
    device const uint32_t * bits [[buffer(0)]],
    constant uint32_t &nword [[buffer(1)]],
    device uint32_t * summary [[buffer(2)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    /* one summary bit per 64 positions == per 2 words of the full bitmap */
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t ss = bench_grid_thread_x(); ss < nword / 2; ss += stride) {
        const uint32_t s = (uint32_t)ss;
        uint32_t occupied = (bits[2 * s] | bits[2 * s + 1]) != 0u;
        if (occupied) atomicOr(&summary[s >> 5], 1u << (s & 31u));
    }
}


kernel void k_resieve_rewalk(
    device const plat_t * plat [[buffer(0)]],
    device const uint32_t * primes [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    device const uint32_t * summary [[buffer(5)]],
    device const uint32_t * bits [[buffer(6)]],
    device uint32_t * out_x [[buffer(7)]],
    device uint32_t * out_p [[buffer(8)]],
    constant uint32_t &cap [[buffer(9)]],
    device uint32_t * nout [[buffer(10)]],
    device uint32_t * nprobe [[buffer(11)]],
    device uint32_t * npass1 [[buffer(12)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t Imask = (1u << logI) - 1;
    const uint64_t stride = bench_grid_stride_x();
    ulong probes = 0, pass1 = 0;
    for (uint64_t kk = bench_grid_thread_x(); kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        plat_t P = plat[k];
        if (P.inc_warp == PL_INVALID) continue;
        uint32_t p = primes[k];
        for (uint64_t x = pl_first64(&P, logI); x < xmax; x = pl_next64(x, &P, Imask)) {
            probes++;
            const uint32_t xn = (uint32_t)x;   /* narrow ONCE: every probe
                                                * below indexes with it, and a
                                                * 64-bit index is pure extra
                                                * address math on the dependent
                                                * load this loop waits on. */
            uint32_t sb = xn >> 6;
            if (!((summary[sb >> 5] >> (sb & 31u)) & 1u)) continue;
            pass1++;
            if (!((bits[xn >> 5] >> (xn & 31u)) & 1u)) continue;
            uint32_t slot = atomicAdd(nout, 1u);
            if (slot < cap) { out_x[slot] = xn; out_p[slot] = p; }
        }
    }
    if (probes) atomicAdd64(nprobe, probes);
    if (pass1)  atomicAdd64(npass1, pass1);
}


kernel void k_purge(
    device const uint32_t * recs [[buffer(0)]],
    device const uint32_t * cursor [[buffer(1)]],
    constant uint32_t &nregion [[buffer(2)]],
    constant uint32_t &cap [[buffer(3)]],
    constant int &log_region [[buffer(4)]],
    device const uint32_t * bits [[buffer(5)]],
    device uint32_t * out_x [[buffer(6)]],
    constant uint32_t &cap_out [[buffer(7)]],
    device uint32_t * nout [[buffer(8)]],
    device uint32_t * nread [[buffer(9)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t offmask = (1u << log_region) - 1;
    ulong rd = 0;
    for (uint32_t b = blockIdx.x; b < nregion; b += gridDim.x) {
        uint32_t nrec = cursor[b];
        if (nrec > cap) nrec = cap;
        rd += (threadIdx.x == 0) ? nrec : 0;
        for (uint32_t t = threadIdx.x; t < nrec; t += blockDim.x) {
            uint32_t rec = recs[(size_t)b * cap + t];
            uint32_t x = (b << log_region) | (rec & offmask);
            if (!((bits[x >> 5] >> (x & 31u)) & 1u)) continue;
            uint32_t slot = atomicAdd(nout, 1u);
            if (slot < cap_out) out_x[slot] = x;
        }
    }
    if (rd) atomicAdd64(nread, rd);
}



/* Slice cut for LAYOUT B, a harness experiment with its own record format:
 * the record's high 16 bits hold the offset WITHIN a slice, where production
 * records hold the prime's log (finding 130). Both differences from how the
 * production path used to slice are forced by that format:
 *
 *  - slices hold at most 65536 entries, because a 16-bit offset can address
 *    no more. CADO has the same constraint and asserts on it
 *    (`fb.hpp:356`: size() <= numeric_limits<slice_offset_t>::max()).
 *  - the slice start indices are kept, because the fill is launched one slice
 *    at a time and the purge needs them to turn (slice, offset) back into a
 *    factor-base index.
 *
 * The cap is what makes B's segment count ~3x the 39 that the production
 * path's old 262,144-entry slices made -- see the launch-cost discussion.
 */
/* build_slices_b: host code, see the CUDA source */

/* Fill one slice. Identical walk to k_fill_atomic<4>, but the record carries
 * the offset of the prime within this slice instead of a slice index, which is
 * what lets the purge name the prime. Slice identity comes from segmentation:
 * the driver snapshots cursor[] after each launch, giving per-(bucket, slice)
 * boundaries for free -- no counting pass. */
kernel void k_fill_segmented(
    device const plat_t * plat [[buffer(0)]],
    constant uint32_t &kbeg [[buffer(1)]],
    constant uint32_t &kend [[buffer(2)]],
    constant uint32_t &xmax [[buffer(3)]],
    constant int &logI [[buffer(4)]],
    constant int &log_region [[buffer(5)]],
    device uint32_t * cursor [[buffer(6)]],
    device uint32_t * out [[buffer(7)]],
    constant uint32_t &cap [[buffer(8)]],
    device uint32_t * overflow [[buffer(9)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t Imask = (1u << logI) - 1;
    const uint32_t offmask = (1u << log_region) - 1;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t kk = (uint64_t)kbeg + bench_grid_thread_x();
         kk < kend; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        plat_t P = plat[k];
        if (P.inc_warp == PL_INVALID) continue;
        const uint32_t soff = k - kbeg;          /* < 65536 by construction */
        for (uint64_t x64 = pl_first64(&P, logI); x64 < xmax;
             x64 = pl_next64(x64, &P, Imask)) {
            const uint32_t x = (uint32_t)x64;
            uint32_t b = x >> log_region;
            uint32_t slot = atomicAdd(&cursor[b], 1u);
            if (slot >= cap) { atomicAdd(overflow, 1u); continue; }
            out[(size_t)b * cap + slot] = (x & offmask) | (soff << 16);
        }
    }
}


/* Snapshot cursor[] into column `sl` of the bucket-major boundary table.
 * This replaced a cudaMemcpy2D: a 2D copy 4 bytes wide over 32768 rows is
 * pathological (it was costing ~0.7 ms per slice, 88 ms over 126 slices),
 * whereas this is a plain coalesced read and a strided write. */
kernel void k_snapshot_bounds(
    device const uint32_t * cursor [[buffer(0)]],
    device uint32_t * bounds [[buffer(1)]],
    constant uint32_t &nregion [[buffer(2)]],
    constant uint32_t &nslice [[buffer(3)]],
    constant uint32_t &sl [[buffer(4)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t bb = bench_grid_thread_x(); bb < nregion; bb += stride) {
        const uint32_t b = (uint32_t)bb;
        bounds[(size_t)b * nslice + sl] = cursor[b];
    }
}


/* Purge, layout B: stream the retained records, keep the ones on a survivor,
 * and name the prime. bounds[b*nslice + s] is the cursor value after slice s
 * finished bucket b, so the slice a slot belongs to is found by binary search
 * over that row -- contiguous per bucket, which is why the table is laid out
 * bucket-major. */
kernel void k_purge_prime(
    device const uint32_t * recs [[buffer(0)]],
    device const uint32_t * cursor [[buffer(1)]],
    device const uint32_t * bounds [[buffer(2)]],
    device const uint32_t * starts [[buffer(3)]],
    device const uint32_t * primes [[buffer(4)]],
    constant uint32_t &nregion [[buffer(5)]],
    constant uint32_t &cap [[buffer(6)]],
    constant uint32_t &nslice [[buffer(7)]],
    constant int &log_region [[buffer(8)]],
    device const uint32_t * bits [[buffer(9)]],
    device uint32_t * out_x [[buffer(10)]],
    device uint32_t * out_p [[buffer(11)]],
    constant uint32_t &cap_out [[buffer(12)]],
    device uint32_t * nout [[buffer(13)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint32_t offmask = (1u << log_region) - 1;
    for (uint32_t b = blockIdx.x; b < nregion; b += gridDim.x) {
        uint32_t nrec = cursor[b];
        if (nrec > cap) nrec = cap;
        device const uint32_t *row = bounds + (size_t)b * nslice;
        for (uint32_t t = threadIdx.x; t < nrec; t += blockDim.x) {
            uint32_t rec = recs[(size_t)b * cap + t];
            uint32_t x = (b << log_region) | (rec & offmask);
            if (!((bits[x >> 5] >> (x & 31u)) & 1u)) continue;
            /* which slice does slot t belong to? row[] is non-decreasing. */
            uint32_t lo = 0, hi = nslice - 1;
            while (lo < hi) { uint32_t mid = (lo + hi) >> 1;
                              if (row[mid] <= t) lo = mid + 1; else hi = mid; }
            uint32_t p = primes[starts[lo] + (rec >> 16)];
            uint32_t slot = atomicAdd(nout, 1u);
            if (slot < cap_out) { out_x[slot] = x; out_p[slot] = p; }
        }
    }
}


template <int AGG, bool SLABBED>
static inline void k_intersect_compact_body(
    device const uint32_t * A,
    device const uint32_t * B,
    constant uint32_t &nword,
    constant uint32_t &logI,
    constant int64_t &a0,
    constant int64_t &a1,
    constant int64_t &b0,
    constant int64_t &b1,
    constant int64_t &q,
    device uint32_t * out_x,
    device int64_t  * out_a,
    device int64_t  * out_b,
    constant uint32_t &cap,
    device uint32_t * nout,
    device uint32_t * npre,
    device uint32_t * twosided,
    device uint32_t * nqb,
    constant uint32_t &j_base,
    device uint32_t * nrow0,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint32_t Imask = (1u << logI) - 1;
    const int32_t  Ihalf = (int32_t)(1u << (logI - 1));
    const uint64_t stride = bench_grid_stride_x();
    const uint32_t lane = threadIdx.x & 31u;
    ulong pre = 0;
    /* Counted separately so the gcd(i,j)-only population stays recoverable.
     * That is the population CADO's after_sieve holds and dumpcmp --and
     * reproduces, so the parity gate must be able to name it; folding the
     * q|b rejections into the survivor count silently compares two different
     * populations, which is RESULTS finding 40's mistake. */
    ulong qbrej = 0;

    /* Round the trip count up so every lane of a warp runs the same number of
     * iterations: the warp-aggregated atomic below needs a converged warp, and
     * lanes past the end simply contribute nothing. */
    const uint64_t tid = bench_grid_thread_x();
    const uint64_t iters = ((uint64_t)nword + stride - 1) / stride;

    for (uint64_t it = 0; it < iters; it++) {
        const uint64_t ww = tid + it * stride;
        const uint32_t w = (uint32_t)ww;
        uint32_t m = (ww < nword) ? (A[w] & B[w]) : 0u;
        uint32_t keep = 0;
        pre += __popc(m);
        while (m) {
            uint32_t k = __ffs(m) - 1;
            m &= m - 1;
            uint32_t x = (w << 5) + k;
            int32_t  i = (int32_t)(x & Imask) - Ihalf;
            uint32_t jlocal = x >> logI;
            uint32_t j = jlocal;
            if constexpr (SLABBED) j += j_base;
            uint32_t ai = (uint32_t)(i < 0 ? -i : i);
            if (bgcd(ai, j) != 1) continue;
            /* the second test: q | b makes (a,b) = q*(a',b'). One 64-bit
             * modulo per two-sided survivor, which is ~1 position in 400. */
            if (q > 1 && ((int64_t)i * a1 + (int64_t)j * b1) % q == 0) {
                qbrej++;
                continue;
            }
            /* row 0, after both tests: see "ROW j = 0 IS DROPPED OUTRIGHT"
             * above. What reaches here is (+-1, 0), at most 2 per q, so the
             * atomic is all but free; it is counted, not emitted. */
            if (j == 0) {
                if (nrow0) atomicAdd(nrow0, 1u);
                continue;
            }
            keep |= 1u << k;
        }

        /* Warp-aggregated allocation: one atomicAdd per warp instead of one
         * per survivor. Survivors are ~1 in 400 positions, so a warp covering
         * 32 words holds only a few -- but they all serialise on the same
         * global counter, and that, not the 134 MB of bitmap, is what this
         * kernel spends its time on. */
        /* Each thread owns a whole 32-position word, so the primitive
         * two-sided bitmap can be stored outright -- no atomics needed. This
         * is what the resieve filters against. */
        if (twosided && ww < nword) twosided[w] = keep;

        uint32_t slot;
        if (AGG) {
            uint32_t n = __popc(keep), scan = n;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t v = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= (uint32_t)off) scan += v;
            }
            uint32_t total = __shfl_sync(0xffffffffu, scan, 31);
            uint32_t base = 0;
            if (lane == 31 && total) base = atomicAdd(nout, total);
            base = __shfl_sync(0xffffffffu, base, 31);
            slot = base + (scan - n);   /* exclusive prefix */
        } else {
            /* the naive form, kept for the A/B: one global atomic per
             * non-empty word. Measured 0.567 ms against 0.447 ms aggregated,
             * so the ~10 lines above buy 21%. */
            slot = keep ? atomicAdd(nout, __popc(keep)) : 0;
        }

        while (keep) {
            uint32_t k = __ffs(keep) - 1;
            keep &= keep - 1;
            uint32_t x = (w << 5) + k;
            int32_t  i = (int32_t)(x & Imask) - Ihalf;
            uint32_t jlocal = x >> logI;
            uint32_t j = jlocal;
            if constexpr (SLABBED) j += j_base;
            if (slot < cap) {
                out_x[slot] = x;
                out_a[slot] = (int64_t)i * a0 + (int64_t)j * b0;
                out_b[slot] = (int64_t)i * a1 + (int64_t)j * b1;
            }
            slot++;
        }
    }
    /* one atomic per thread, not one per survivor */
    if (pre) atomicAdd64(npre, pre);
    if (nqb && qbrej) atomicAdd64(nqb, qbrej);
}

kernel void k_intersect_compact_1_0(
    device const uint32_t * A [[buffer(0)]],
    device const uint32_t * B [[buffer(1)]],
    constant uint32_t &nword [[buffer(2)]],
    constant uint32_t &logI [[buffer(3)]],
    constant int64_t &a0 [[buffer(4)]],
    constant int64_t &a1 [[buffer(5)]],
    constant int64_t &b0 [[buffer(6)]],
    constant int64_t &b1 [[buffer(7)]],
    constant int64_t &q [[buffer(8)]],
    device uint32_t * out_x [[buffer(9), function_constant(mtl_bound_9)]],
    device int64_t  * out_a [[buffer(10), function_constant(mtl_bound_10)]],
    device int64_t  * out_b [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &cap [[buffer(12)]],
    device uint32_t * nout [[buffer(13)]],
    device uint32_t * npre [[buffer(14)]],
    device uint32_t * twosided [[buffer(15), function_constant(mtl_bound_15)]],
    device uint32_t * nqb [[buffer(16), function_constant(mtl_bound_16)]],
    constant uint32_t &j_base [[buffer(17)]],
    device uint32_t * nrow0 [[buffer(18), function_constant(mtl_bound_18)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint32_t * out_x_opt = nullptr;
    if (mtl_bound_9) out_x_opt = out_x;
    device int64_t  * out_a_opt = nullptr;
    if (mtl_bound_10) out_a_opt = out_a;
    device int64_t  * out_b_opt = nullptr;
    if (mtl_bound_11) out_b_opt = out_b;
    device uint32_t * twosided_opt = nullptr;
    if (mtl_bound_15) twosided_opt = twosided;
    device uint32_t * nqb_opt = nullptr;
    if (mtl_bound_16) nqb_opt = nqb;
    device uint32_t * nrow0_opt = nullptr;
    if (mtl_bound_18) nrow0_opt = nrow0;
    k_intersect_compact_body<1, false>(A, B, nword, logI, a0, a1, b0, b1, q, out_x_opt, out_a_opt, out_b_opt, cap, nout, npre, twosided_opt, nqb_opt, j_base, nrow0_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_intersect_compact_1_1(
    device const uint32_t * A [[buffer(0)]],
    device const uint32_t * B [[buffer(1)]],
    constant uint32_t &nword [[buffer(2)]],
    constant uint32_t &logI [[buffer(3)]],
    constant int64_t &a0 [[buffer(4)]],
    constant int64_t &a1 [[buffer(5)]],
    constant int64_t &b0 [[buffer(6)]],
    constant int64_t &b1 [[buffer(7)]],
    constant int64_t &q [[buffer(8)]],
    device uint32_t * out_x [[buffer(9), function_constant(mtl_bound_9)]],
    device int64_t  * out_a [[buffer(10), function_constant(mtl_bound_10)]],
    device int64_t  * out_b [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &cap [[buffer(12)]],
    device uint32_t * nout [[buffer(13)]],
    device uint32_t * npre [[buffer(14)]],
    device uint32_t * twosided [[buffer(15), function_constant(mtl_bound_15)]],
    device uint32_t * nqb [[buffer(16), function_constant(mtl_bound_16)]],
    constant uint32_t &j_base [[buffer(17)]],
    device uint32_t * nrow0 [[buffer(18), function_constant(mtl_bound_18)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device uint32_t * out_x_opt = nullptr;
    if (mtl_bound_9) out_x_opt = out_x;
    device int64_t  * out_a_opt = nullptr;
    if (mtl_bound_10) out_a_opt = out_a;
    device int64_t  * out_b_opt = nullptr;
    if (mtl_bound_11) out_b_opt = out_b;
    device uint32_t * twosided_opt = nullptr;
    if (mtl_bound_15) twosided_opt = twosided;
    device uint32_t * nqb_opt = nullptr;
    if (mtl_bound_16) nqb_opt = nqb;
    device uint32_t * nrow0_opt = nullptr;
    if (mtl_bound_18) nrow0_opt = nrow0;
    k_intersect_compact_body<1, true>(A, B, nword, logI, a0, a1, b0, b1, q, out_x_opt, out_a_opt, out_b_opt, cap, nout, npre, twosided_opt, nqb_opt, j_base, nrow0_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


/* Bitmap-only intersection fused with TD bitmap prep (row 68): the pipeline
 * emits coordinates later in rank order via k_emit_ranked_sum, so this kernel
 * drops k_intersect_compact's dead warp-scan slot allocation and coordinate
 * stores, accumulates survivor counts per block (one atomicAdd per block), and
 * computes both d_cnt (8 TD_GROUP_W=8 group popcounts via XOR shuffles) and
 * d_sum (1 summary bit per 2 words via __ballot_sync) in the same 64-word
 * warp-tile pass -- eliminating k_group_counts and the 64 MB k_build_summary_g.
 * Launch with <= 256 threads/block (multiple of 32); nword must be a multiple
 * of TD_GROUP_W. */
template <bool SLABBED>
static inline uint32_t
isect_filter_word(uint32_t w, uint32_t m, uint32_t logI, uint32_t Imask,
                  int32_t Ihalf, int64_t a1, int64_t b1, int64_t q,
                  uint32_t j_base, thread uint32_t &row0_acc)
{
    uint32_t keep = 0u;
    while (m) {
        const uint32_t k = (uint32_t)__ffs((int)m) - 1u;
        m &= m - 1u;
        const uint32_t x = (w << 5) + k;
        const int32_t  i = (int32_t)(x & Imask) - Ihalf;
        uint32_t j = x >> logI;
        if constexpr (SLABBED) j += j_base;
        const uint32_t ai = (uint32_t)(i < 0 ? -i : i);
        if (bgcd(ai, j) != 1u) continue;
        if (q > 1 && ((int64_t)i * a1 + (int64_t)j * b1) % q == 0) continue;
        if (j == 0u) {
            row0_acc++;
            continue;
        }
        keep |= 1u << k;
    }
    return keep;
}

template <bool SLABBED>
static inline void k_intersect_bitmap_body(
    device const uint32_t * A,
    device const uint32_t * B,
    constant uint32_t &nword,
    constant uint32_t &logI,
    constant int64_t &a1,
    constant int64_t &b1,
    constant int64_t &q,
    device uint32_t * nout,
    device uint32_t * twosided,
    constant uint32_t &j_base,
    device uint32_t * nrow0,
    device uint32_t * d_cnt,
    device uint32_t * d_sum,
    threadgroup uint32_t *s_wsum,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    static_assert(TD_GROUP_W == 8, "k_intersect_bitmap assumes TD_GROUP_W == 8");
    const uint32_t Imask  = (1u << logI) - 1u;
    const int32_t  Ihalf  = (int32_t)(1u << (logI - 1u));
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t wpb    = blockDim.x >> 5;
    const uint32_t ngroup = nword >> 3;
    const uint32_t nsw    = (nword + 63u) >> 6;
    const uint64_t nwarps = (uint64_t)gridDim.x * wpb;
    const uint64_t w0_id  = (uint64_t)blockIdx.x * wpb + warp;
    uint32_t my_n = 0u;
    uint32_t my_row0 = 0u;

    /* 64 words per warp tile = 8 TD_GROUP_W=8 groups = 1 d_sum word. */
    for (uint64_t tt = w0_id; tt < nsw; tt += nwarps) {
        const uint32_t tile = (uint32_t)tt;
        const uint32_t base = tile << 6;
        const uint32_t w0 = base + lane;
        const uint32_t w1 = base + 32u + lane;
        const uint32_t m0 = (w0 < nword) ? (A[w0] & B[w0]) : 0u;
        const uint32_t m1 = (w1 < nword) ? (A[w1] & B[w1]) : 0u;
        const uint32_t keep0 = m0
            ? isect_filter_word<SLABBED>(w0, m0, logI, Imask, Ihalf,
                                         a1, b1, q, j_base, my_row0)
            : 0u;
        const uint32_t keep1 = m1
            ? isect_filter_word<SLABBED>(w1, m1, logI, Imask, Ihalf,
                                         a1, b1, q, j_base, my_row0)
            : 0u;
        if (w0 < nword) twosided[w0] = keep0;
        if (w1 < nword) twosided[w1] = keep1;

        uint32_t c0 = __popc(keep0);
        uint32_t c1 = __popc(keep1);
        my_n += c0 + c1;

        /* 8-lane sub-warp reductions for the 8 TD_GROUP_W=8 groups. */
        c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 1, 8);
        c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 2, 8);
        c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 4, 8);
        c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 1, 8);
        c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 2, 8);
        c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 4, 8);
        const uint32_t gc0 = __shfl_sync(0xFFFFFFFFu, c0, (lane & 3u) << 3);
        const uint32_t gc1 = __shfl_sync(0xFFFFFFFFu, c1, (lane & 3u) << 3);
        if (lane < 8u) {
            const uint32_t g = (tile << 3) + lane;
            if (g < ngroup) d_cnt[g] = (lane < 4u) ? gc0 : gc1;
        }

        /* 1 summary bit per 2 words -> 32 bits = 1 d_sum[tile] word. */
        const uint32_t p0 = keep0 | __shfl_xor_sync(0xFFFFFFFFu, keep0, 1);
        const uint32_t p1 = keep1 | __shfl_xor_sync(0xFFFFFFFFu, keep1, 1);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, p0, (lane & 15u) << 1);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, p1, (lane & 15u) << 1);
        const uint32_t sv = (lane < 16u) ? s0 : s1;
        const uint32_t sw = __ballot_sync(0xFFFFFFFFu, sv != 0u);
        if (lane == 0u) d_sum[tile] = sw;
    }

    /* Block-level reduction: at most one atomicAdd(nout) per block. */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        my_n += __shfl_down_sync(0xFFFFFFFFu, my_n, off);

    if (lane == 0u) s_wsum[warp] = my_n;
    __syncthreads();
    if (warp == 0u) {
        uint32_t v = (lane < wpb) ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u && v) atomicAdd(nout, v);
    }
    if (my_row0 && nrow0) atomicAdd(nrow0, my_row0);
}

kernel void k_intersect_bitmap_0(
    device const uint32_t * A [[buffer(0)]],
    device const uint32_t * B [[buffer(1)]],
    constant uint32_t &nword [[buffer(2)]],
    constant uint32_t &logI [[buffer(3)]],
    constant int64_t &a1 [[buffer(4)]],
    constant int64_t &b1 [[buffer(5)]],
    constant int64_t &q [[buffer(6)]],
    device uint32_t * nout [[buffer(7)]],
    device uint32_t * twosided [[buffer(8)]],
    constant uint32_t &j_base [[buffer(9)]],
    device uint32_t * nrow0 [[buffer(10), function_constant(mtl_bound_10)]],
    device uint32_t * d_cnt [[buffer(11)]],
    device uint32_t * d_sum [[buffer(12)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_wsum[8];
    device uint32_t * nrow0_opt = nullptr;
    if (mtl_bound_10) nrow0_opt = nrow0;
    k_intersect_bitmap_body<false>(A, B, nword, logI, a1, b1, q, nout, twosided, j_base, nrow0_opt, d_cnt, d_sum, s_wsum, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_intersect_bitmap_1(
    device const uint32_t * A [[buffer(0)]],
    device const uint32_t * B [[buffer(1)]],
    constant uint32_t &nword [[buffer(2)]],
    constant uint32_t &logI [[buffer(3)]],
    constant int64_t &a1 [[buffer(4)]],
    constant int64_t &b1 [[buffer(5)]],
    constant int64_t &q [[buffer(6)]],
    device uint32_t * nout [[buffer(7)]],
    device uint32_t * twosided [[buffer(8)]],
    constant uint32_t &j_base [[buffer(9)]],
    device uint32_t * nrow0 [[buffer(10), function_constant(mtl_bound_10)]],
    device uint32_t * d_cnt [[buffer(11)]],
    device uint32_t * d_sum [[buffer(12)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_wsum[8];
    device uint32_t * nrow0_opt = nullptr;
    if (mtl_bound_10) nrow0_opt = nrow0;
    k_intersect_bitmap_body<true>(A, B, nword, logI, a1, b1, q, nout, twosided, j_base, nrow0_opt, d_cnt, d_sum, s_wsum, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


typedef struct {
    uint32_t w, m, magic, sh, ref;
} td_mod_case_t;

kernel void k_verify_td_mod_cases(
    device const td_mod_case_t * v [[buffer(0)]],
    constant uint32_t &n [[buffer(1)]],
    device uint32_t * first_bad [[buffer(2)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t kk = bench_grid_thread_x(); kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        const td_mod_case_t c = v[k];
        if (td_mod_magic(c.w, c.m, c.magic, c.sh) != c.ref)
            atomicMin(first_bad, k);
    }
}


typedef struct {
    uint32_t p, rt, j, magic, kshift, two, ref;
    int32_t  ilo;
} ss_first_case_t;

kernel void k_verify_ss_first_cases(
    device const ss_first_case_t * v [[buffer(0)]],
    constant uint32_t &n [[buffer(1)]],
    device uint32_t * first_bad [[buffer(2)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t kk = bench_grid_thread_x(); kk < n; kk += stride) {
        const uint32_t k = (uint32_t)kk;
        const ss_first_case_t c = v[k];
        const uint32_t got = c.two
            ? ss_first<true>(c.p, c.rt, c.j, c.ilo, c.magic, c.kshift)
            : ss_first<false>(c.p, c.rt, c.j, c.ilo, c.magic, c.kshift);
        if (got != c.ref) atomicMin(first_bad, k);
    }
}

