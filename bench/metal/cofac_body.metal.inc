/* ---- constants from cofac.cuh / bench.h, lifted by name (portlib.lift_used_defines) ---- */
#ifndef CF_DEAD
#define CF_DEAD 1
#endif
#ifndef CF_INCOMPLETE
#define CF_INCOMPLETE 2
#endif
#ifndef CF_MAXFAC
#define CF_MAXFAC 4
#endif
#ifndef CF_OK
#define CF_OK 0
#endif
#ifndef CF_OVERFLOW
#define CF_OVERFLOW 3
#endif
#ifndef COFAC_THREADS_MAX
#define COFAC_THREADS_MAX 256
#endif

/* Optional buffer arguments: see metal/portlib.py, emit_kernels.
 * metal_rt supplies bit i = "kernel argument i is bound". */
constant uint mtl_bound_mask [[function_constant(0)]];
constant bool mtl_bound_3 = (mtl_bound_mask & (1u << 3)) != 0;
constant bool mtl_bound_4 = (mtl_bound_mask & (1u << 4)) != 0;
constant bool mtl_bound_5 = (mtl_bound_mask & (1u << 5)) != 0;
constant bool mtl_bound_6 = (mtl_bound_mask & (1u << 6)) != 0;
constant bool mtl_bound_10 = (mtl_bound_mask & (1u << 10)) != 0;
constant bool mtl_bound_11 = (mtl_bound_mask & (1u << 11)) != 0;
constant bool mtl_bound_13 = (mtl_bound_mask & (1u << 13)) != 0;
constant bool mtl_bound_14 = (mtl_bound_mask & (1u << 14)) != 0;
constant bool mtl_bound_15 = (mtl_bound_mask & (1u << 15)) != 0;
constant bool mtl_bound_18 = (mtl_bound_mask & (1u << 18)) != 0;
constant bool mtl_bound_19 = (mtl_bound_mask & (1u << 19)) != 0;

/* lifted from cofac.cuh by name */
constant uint8_t CF_MASKED_L3 = 0xFEu;


/* Binary GCD. Both arguments are destroyed. n is odd, which removes half the
 * usual bookkeeping: the common power of two is always 1. */
template <int L> static inline void mz_gcd(thread mz<L> *g, mz<L> a, mz<L> b)
{
    if (mz_is_zero<L>(&a)) { *g = b; return; }
    while ((a.v[0] & 1u) == 0u) mz_rshift1<L>(&a);
    for (;;) {
        while ((b.v[0] & 1u) == 0u) mz_rshift1<L>(&b);
        if (mz_cmp<L>(&a, &b) > 0) { mz<L> t = a; a = b; b = t; }
        mz_sub_fast<L>(&b, &a);                  /* b >= a, so no borrow */
        if (mz_is_zero<L>(&b)) { *g = a; return; }
    }
}

/* Montgomery modular division: res = (num / den) * R mod n given Montgomery
 * inputs num_mont = num*R and den_mont = den*R mod n, for odd n.
 *
 * Reducing den_mont by 1*R^{-1} gives plain u = den mod n, and running the
 * binary extended GCD with x1 = num_mont, x2 = 0 maintains
 *     u * num_mont == x1 * den (mod n)   and   v * num_mont == x2 * den (mod n).
 * When u == v == 1, x1 == num_mont * den^{-1} == (num / den) * R mod n directly,
 * with no post-multiply or power-of-2 correction.
 *
 * Returns 0 on success (*res set), 1 on a nontrivial factor (*g_out set), or
 * -1 on a degenerate gcd == n. Flat loop (no nested while) keeps warp
 * divergence low; static inline keeps one copy per L out of k_cofac's register
 * and icache budget. */
template <int L>
static inline int mz_div_mod_mont(thread mz<L> *res, thread mz<L> *g_out,
                                const thread mz<L> *num_mont, const thread mz<L> *den_mont,
                                const thread mz<L> *n, uint32_t n0inv)
{
    mz<L> plain1, u, v, x1, x2;
    #pragma unroll
    for (int i = 0; i < L; i++) { plain1.v[i] = 0; x2.v[i] = 0; }
    plain1.v[0] = 1u;
    mz_mul<L>(&u, den_mont, &plain1, n, n0inv);
    if (mz_is_zero<L>(&u)) { *g_out = *n; return -1; }
    v = *n;
    x1 = *num_mont;
    for (;;) {
        if ((u.v[0] & 1u) == 0u) {
            mz_rshift1<L>(&u);
            mz_half_mod<L>(&x1, n);
        } else if ((v.v[0] & 1u) == 0u) {
            mz_rshift1<L>(&v);
            mz_half_mod<L>(&x2, n);
        } else {
            const int cmp = mz_cmp<L>(&u, &v);
            if (cmp == 0) {
                if (mz_is_one<L>(&u)) { *res = x1; return 0; }
                *g_out = u;
                return (mz_cmp<L>(&u, n) == 0) ? -1 : 1;
            }
            if (cmp > 0) {
                mz_sub_fast<L>(&u, &v);
                mz_rshift1<L>(&u);
                mz_sub_mod<L>(&x1, &x2, n);
                mz_half_mod<L>(&x1, n);
            } else {
                mz_sub_fast<L>(&v, &u);
                mz_rshift1<L>(&v);
                mz_sub_mod<L>(&x2, &x1, n);
                mz_half_mod<L>(&x2, n);
            }
        }
    }
}

/* q = n / d, EXACT. Hensel: d is odd, so d has an inverse mod 2^(32L), and for
 * an exact quotient the low 32L bits of n * d^-1 are the whole answer. This is
 * the only division in the stage, and it is a few multiplies. */
template <int L> static inline void mz_divexact(thread mz<L> *q, const thread mz<L> *n, const thread mz<L> *d)
{
    mz<L> inv, t;
    uint32_t i0 = d->v[0];
    uint32_t x = i0;
    for (int k = 0; k < 5; k++) x *= 2u - i0 * x;   /* d^-1 mod 2^32 */
    #pragma unroll
    for (int i = 0; i < L; i++) inv.v[i] = 0;
    inv.v[0] = x;
    /* lift to 2^(32L): inv <- inv * (2 - d*inv), low L limbs only */
    for (int step = 1; step < L; step <<= 1) {
        mz<L> p;
        #pragma unroll
        for (int i = 0; i < L; i++) p.v[i] = 0;
        #pragma unroll
        for (int i = 0; i < L; i++) {           /* p = d*inv mod 2^(32L) */
            uint64_t C = 0;
            #pragma unroll
            for (int j = 0; i + j < L; j++) {
                uint64_t s = (uint64_t)d->v[j] * inv.v[i] + p.v[i + j] + C;
                p.v[i + j] = (uint32_t)s;
                C = s >> 32;
            }
        }
        {   /* p = 2 - p, mod 2^(32L) */
            uint64_t borrow = 0;
            mz<L> two;
            #pragma unroll
            for (int i = 0; i < L; i++) two.v[i] = 0;
            two.v[0] = 2u;
            #pragma unroll
            for (int i = 0; i < L; i++) {
                uint64_t s = (uint64_t)two.v[i] - p.v[i] - borrow;
                p.v[i] = (uint32_t)s;
                borrow = (s >> 32) & 1u;
            }
        }
        #pragma unroll
        for (int i = 0; i < L; i++) t.v[i] = 0;
        #pragma unroll
        for (int i = 0; i < L; i++) {           /* t = inv*p mod 2^(32L) */
            uint64_t C = 0;
            #pragma unroll
            for (int j = 0; i + j < L; j++) {
                uint64_t s = (uint64_t)inv.v[j] * p.v[i] + t.v[i + j] + C;
                t.v[i + j] = (uint32_t)s;
                C = s >> 32;
            }
        }
        inv = t;
    }
    #pragma unroll
    for (int i = 0; i < L; i++) q->v[i] = 0;
    #pragma unroll
    for (int i = 0; i < L; i++) {               /* q = n*inv mod 2^(32L) */
        uint64_t C = 0;
        #pragma unroll
        for (int j = 0; i + j < L; j++) {
            uint64_t s = (uint64_t)n->v[j] * inv.v[i] + q->v[i + j] + C;
            q->v[i + j] = (uint32_t)s;
            C = s >> 32;
        }
    }
}

/* Strong probable prime test, base 2, entirely in the Montgomery domain.
 * Same argument as prp.cuh: a composite called prime loses a relation at a rate
 * around 2^-40, it never emits one with a composite ideal. */
template <int L> static inline int mz_sprp2(const thread mz<L> *n)
{
    mz<L> one, nm1, x, d;
    uint32_t n0inv = mz_n0inv(n->v[0]);
    const int nbits = mz_bits<L>(n);
    int r = 0, dbits;

    const int topw = (nbits - 1) >> 5;
    const uint32_t topb = 1u << ((nbits - 1) & 31);
    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = (i == topw) ? topb : 0u;
    for (int i = nbits - 1; i < 32 * L; i++) mz_dbl_mod<L>(&one, n); /* R mod n */

    nm1 = *n; { mz<L> t = one; mz_sub_fast<L>(&nm1, &t); }

    d = *n; d.v[0] -= 1u;
    while ((d.v[0] & 1u) == 0u) { mz_rshift1<L>(&d); r++; }
    dbits = mz_bits<L>(&d);

    x = one; mz_dbl_mod<L>(&x, n);
    for (int i = dbits - 2; i >= 0; i--) {
        mz<L> t;
        mz_mul<L>(&t, &x, &x, n, n0inv); x = t;
        if ((d.v[i >> 5] >> (i & 31)) & 1u) mz_dbl_mod<L>(&x, n);
    }
    if (mz_cmp<L>(&x, &one) == 0 || mz_cmp<L>(&x, &nm1) == 0) return 1;
    for (int i = 1; i < r; i++) {
        mz<L> t;
        mz_mul<L>(&t, &x, &x, n, n0inv); x = t;
        if (mz_cmp<L>(&x, &nm1) == 0) return 1;
    }
    return 0;
}

/* ---- Pollard-Brent rho, with a hard iteration budget ------------------- *
 *
 * The whole loop runs in the Montgomery domain and never leaves it. f(y) =
 * y^2 + c maps Montgomery representatives to Montgomery representatives, and
 * the accumulated product carries a power of R that gcd cannot see: gcd(qR^k,
 * n) = gcd(q, n) because n is odd and R is a power of two. So there is no
 * conversion in or out anywhere in the hot loop.
 *
 * `budget` bounds the iteration count so a warp's cost is bounded by the
 * budget rather than by its unluckiest lane. Returning 0 means "not yet",
 * never "cannot".
 */
#define CF_BATCH 128       /* modmuls between gcds; the gcd is ~L*192 ops, so
                            * batching it under the modmuls keeps it off the
                            * critical path without delaying detection much */

/* `acc` accumulates iterations actually consumed, for the instrumentation that
 * asks where rho's time goes (dead records vs splitting ones). The re-walk in
 * the `found` tail is not counted: it is at most CF_BATCH steps against a
 * budget of tens of thousands. */
template <int L>
static inline int mz_rho(thread mz<L> *fac, const thread mz<L> *n, uint32_t c0, uint32_t budget,
                 thread uint64_t *acc)
{
    const uint32_t n0inv = mz_n0inv(n->v[0]);
    mz<L> one, y, x, ys, q, g, c;
    uint32_t steps = 0, r = 1;
    bool rho_found = false;   /* stands in for the CUDA source's goto */

    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = 0;
    one.v[0] = 1;
    for (int i = 0; i < 32 * L; i++) mz_dbl_mod<L>(&one, n);   /* R mod n */

    c = one;
    for (uint32_t k = 1; k < c0; k++) mz_add_mod<L>(&c, &one, n);  /* c0 * R */
    y = one; mz_add_mod<L>(&y, &one, n);                            /* 2 * R */
    q = one;
    x = y; ys = y;

    for (;;) {
        uint32_t k = 0;
        x = y;
        for (uint32_t i = 0; i < r; i++) {
            mz<L> t;
            mz_mul<L>(&t, &y, &y, n, n0inv);
            mz_add_mod<L>(&t, &c, n);
            y = t;
        }
        steps += r;
        while (k < r) {
            uint32_t lim = r - k; if (lim > CF_BATCH) lim = CF_BATCH;
            ys = y;
            for (uint32_t i = 0; i < lim; i++) {
                mz<L> t, d;
                mz_mul<L>(&t, &y, &y, n, n0inv);
                mz_add_mod<L>(&t, &c, n);
                y = t;
                d = x; mz_sub_mod<L>(&d, &y, n);
                if (mz_is_zero<L>(&d)) { d = one; }   /* cycle closed on x */
                mz_mul<L>(&t, &q, &d, n, n0inv);
                q = t;
            }
            k += lim; steps += lim;
            mz_gcd<L>(&g, q, *n);
            if (!mz_is_one<L>(&g)) { rho_found = true; break; }
            if (steps >= budget) { *acc += steps; return 0; }
        }
        if (rho_found) break;
        r <<= 1;
        if (steps >= budget) { *acc += steps; return 0; }
    }

    if (mz_cmp<L>(&g, n) == 0) {
        /* the batch swallowed the factor: re-walk it one step at a time */
        y = ys;
        for (uint32_t i = 0; i < CF_BATCH; i++) {
            mz<L> t, d;
            mz_mul<L>(&t, &y, &y, n, n0inv);
            mz_add_mod<L>(&t, &c, n);
            y = t;
            d = x; mz_sub_mod<L>(&d, &y, n);
            if (mz_is_zero<L>(&d)) { *acc += steps; return 0; }  /* degenerate */
            mz_gcd<L>(&g, d, *n);
            if (!mz_is_one<L>(&g)) break;
        }
        if (mz_is_one<L>(&g) || mz_cmp<L>(&g, n) == 0) { *acc += steps; return 0; }
    }
    *fac = g;
    *acc += steps;
    return 1;
}

/* ---- ECM, stages 1 and 2 ------------------------------------------------ *
 *
 * Montgomery curves By^2 = x^3 + Ax^2 + x in XZ coordinates, which is the form
 * whose differential addition needs no y and no inversion.
 *
 * Three algorithmic improvements (row 58, finding 168):
 *   (a) Affine curve constant a24 = (v-u)^3*(3u+v) / (16 u^3 v) mod n, computed
 *       once per curve by flat-loop binary extended GCD (mz_div_mod_mont, ~179
 *       mz_mul equivalents at L=4). Cuts x_dbl from 6 to 5 mz_muls (~600 muls
 *       saved per curve at B1=400); a non-invertible denominator immediately
 *       yields a factor of n.
 *   (b) Host-precomputed PRAC Lucas chains for stage 1 (warp-uniform because B1
 *       is per side), run by an inlined fused-op interpreter without PRAC_R1
 *       (only 3 live points A, B, C). Cuts stage-1 muls at B1=400 from 6,286
 *       (affine ladder) to 5,514 (-12.3%) while keeping 128 regs / 2 blk/SM.
 *   (c) Stage 2 at D = 60 with 8 unsigned baby residues {1,7,11,13,17,19,23,29}
 *       stored in bank-conflict-free striped shared memory (24 KB at L=3,
 *       32 KB at L=4; 2 blocks/SM on sm_80..120), built in a 15-op differential
 *       chain + peeled shared denominator, with x_mul_pair computing both
 *       [vmin](60Q) and [vmin+1](60Q) in one ladder. Halves giant steps while
 *       preserving uint8_t masks. Stage 2 reaches no prime below D/2 = 30;
 *       cf_ecm_s2_lo folds those into stage 1, so B1 may be anything from 2
 *       up and the domain restriction is on the CONTINUATION, not on B1.
 */

#define CF_ECM_D       60u
#define CF_ECM_NBABY    8u
#define CF_ECM_MAX_B1   1000000u
#define CF_ECM_MAX_B2  10000000u

/* One definition supplies both the host mask-bit mapping and the device baby
 * scalar. A duplicated host/device table can compile and test cleanly while
 * silently assigning different meanings to the same mask bit. */
static inline uint8_t cf_ecm_baby(uint32_t k)
{
    switch (k) {
    case 0: return 1u;
    case 1: return 7u;
    case 2: return 11u;
    case 3: return 13u;
    case 4: return 17u;
    case 5: return 19u;
    case 6: return 23u;
    default: return 29u;
    }
}

/* Shared composite sieve for both ECM plans. Bounds live here as well as in
 * the CLI: these helpers are also called by tests and must be safe on their
 * own. */
/* cf_ecm_sieve: host code, see the CUDA source */

/* PRAC Lucas-chain opcodes for stage 1 (no PRAC_R1: only 3 live points A,B,C,
 * avoiding local-memory register spills while giving up only ~15 muls out of
 * 5,500 at B1=400). */
enum cf_prac_op_t : uint8_t {
    CF_PRAC_DBL_A = 0,  /* A <- 2A */
    CF_PRAC_INIT  = 1,  /* B <- 2A; C <- A */
    CF_PRAC_FIN   = 2,  /* A <- A + B (diff C) */
    CF_PRAC_SWAP  = 3,  /* swap(A, B) */
    CF_PRAC_R2    = 4,  /* B <- A + B (diff C); A <- 2A */
    CF_PRAC_R4    = 5,  /* C <- A + C (diff B); A <- 2A */
    CF_PRAC_R5    = 6,  /* T <- A + B (diff C); C <- B; B <- T */
    CF_PRAC_R6    = 7   /* C <- B + C (diff A); B <- 2B */
};

/* cf_gcd_u32: host code, see the CUDA source */

/* Exact integer verification of a PRAC opcode sequence: confirms that starting
 * from A = 1 every differential addition has valid difference |P-Q| or P+Q and
 * the chain ends at A == k. */
/* cf_prac_verify: host code, see the CUDA source */

/* Build a minimum-mul PRAC Lucas chain (affine cost: x_add=6, x_dbl=5) for an
 * odd multiplier k >= 3. Writes ops into best_ops (capacity >= 512) and returns
 * the op count (0 on failure), with mul cost in *cost_out. */
/* cf_prac_build_odd: host code, see the CUDA source */

/* Stage 2's first giant step is v >= 1 and every prime is written q = vD +/- u
 * with 0 < u < D/2, so stage 2 can only reach primes above D/2. A B1 below
 * that would leave (B1, D/2] covered by NEITHER stage. cf_ecm_s2_lo is where
 * stage 2 actually starts; the primes between B1 and it are folded into
 * stage 1 instead, one power each, so every prime up to B2 is still covered
 * exactly once.
 *
 * Ported from origin/main 924e62b, whose version sits on the D=210 prime-power
 * stage 1. Here stage 1 is Kyle's PRAC opcode stream, so the fold lands in
 * cf_ecm_prac_plan's loop rather than in an exponent array. Without this the
 * build simply REFUSES a B1 below D/2 -- cf_ecm_dev_init prints "empty ECM
 * stage-2 plan" and fails -- which is loud but is a capability origin/main
 * has and this tree did not. */
/* cf_ecm_s2_lo: host code, see the CUDA source */

/* Host stage-1 PRAC schedule for lcm(1..B1) -- times the primes in (B1, D/2]
 * when stage 2 is on and B1 < D/2, see cf_ecm_s2_lo: emits the flat opcode
 * stream into *ops_out (caller frees) and stores the prime-power count in
 * *npp_out. b2 == 0 means stage 1 alone, and then nothing is folded.
 * Returns the opcode count (0 on invalid B1 or allocation failure). */
/* cf_ecm_prac_plan: host code, see the CUDA source */

/* Build the stage-2 prime-pair schedule for D = 60. For every prime q in
 * (lo, B2], where lo = cf_ecm_s2_lo(B1) >= D/2 = 30, write q = vD +/- u with
 * 0 < u < D/2. THE LOWER BOUND IS lo, NOT B1 -- that is what makes the
 * residue mapping total, and it holds however small B1 is. Since q > 30,
 * q >= 31 is coprime to 60, v >= 1, and u is one of the 8 residues
 * {1,7,11,13,17,19,23,29} (one uint8_t mask bit each): a q whose u matched
 * none of them would be dropped from the schedule in silence, so the bound
 * is load-bearing rather than decorative. One x-coordinate comparison covers
 * both signs. Empty giant steps remain in the schedule so the device
 * advances with one differential addition. */
/* Returns 0 on success -- with *nv_out possibly 0, meaning every prime in
 * (B1, B2] was folded into stage 1 and there is no stage 2 to run, which the
 * launch already handles by dispatching k_cofac<L,1,0> on s2nv -- or -1 on
 * bad bounds or an allocation failure. The count is an out-param because 0
 * stopped being a failure when B1 below D/2 became legal (924e62b). */
/* cf_ecm_stage2_plan: host code, see the CUDA source */

template <int L> struct mpt { mz<L> X, Z; };

/* r = k * one, for a small k, by double-and-add on the Montgomery form of 1. */
template <int L>
static inline void mz_small(thread mz<L> *r, uint32_t k, const thread mz<L> *one, const thread mz<L> *n)
{
    int b = 31;
    #pragma unroll
    for (int i = 0; i < L; i++) r->v[i] = 0;
    if (!k) return;
    while (b > 0 && !((k >> b) & 1u)) b--;
    *r = *one;
    for (b--; b >= 0; b--) {
        mz_dbl_mod<L>(r, n);
        if ((k >> b) & 1u) mz_add_mod<L>(r, one, n);
    }
}

/* 2P with affine a24 = (A+2)/4 mod n (5 mz_muls). r must not alias p. */
template <int L>
static inline void x_dbl(thread mpt<L> *r, const thread mpt<L> *p, const thread mz<L> *a24,
                 const thread mz<L> *n, uint32_t n0inv)
{
    mz<L> t1, t2, s1, s2, d, w, z;
    t1 = p->X; mz_add_mod<L>(&t1, &p->Z, n);
    t2 = p->X; mz_sub_mod<L>(&t2, &p->Z, n);
    mz_mul<L>(&s1, &t1, &t1, n, n0inv);            /* (X+Z)^2 */
    mz_mul<L>(&s2, &t2, &t2, n, n0inv);            /* (X-Z)^2 */
    d = s1; mz_sub_mod<L>(&d, &s2, n);             /* 4XZ     */
    mz_mul<L>(&r->X, &s1, &s2, n, n0inv);          /* (X+Z)^2*(X-Z)^2 */
    mz_mul<L>(&w, a24, &d, n, n0inv);              /* a24*4XZ */
    z = s2; mz_add_mod<L>(&z, &w, n);
    mz_mul<L>(&r->Z, &d, &z, n, n0inv);
}

/* P+Q given the difference D = P-Q. r must not alias p, q or dif. */
template <int L>
static inline void x_add(thread mpt<L> *r, const thread mpt<L> *p, const thread mpt<L> *q, const thread mpt<L> *dif,
                 const thread mz<L> *n, uint32_t n0inv)
{
    mz<L> a, b, c, e, t1, t2, s, t;
    a = p->X; mz_add_mod<L>(&a, &p->Z, n);
    b = p->X; mz_sub_mod<L>(&b, &p->Z, n);
    c = q->X; mz_add_mod<L>(&c, &q->Z, n);
    e = q->X; mz_sub_mod<L>(&e, &q->Z, n);
    mz_mul<L>(&t1, &b, &c, n, n0inv);              /* (XP-ZP)(XQ+ZQ) */
    mz_mul<L>(&t2, &a, &e, n, n0inv);              /* (XP+ZP)(XQ-ZQ) */
    s = t1; mz_add_mod<L>(&s, &t2, n);
    t = t1; mz_sub_mod<L>(&t, &t2, n);
    mz_mul<L>(&a, &s, &s, n, n0inv);
    mz_mul<L>(&b, &t, &t, n, n0inv);
    mz_mul<L>(&r->X, &dif->Z, &a, n, n0inv);
    mz_mul<L>(&r->Z, &dif->X, &b, n, n0inv);
}

/* Compute both [k]P and [k+1]P in one Montgomery ladder (k >= 1). Used to seed
 * stage 2's starting giant steps [vmin](60Q) and [vmin+1](60Q) in one call. */
template <int L>
static inline void x_mul_pair(thread mpt<L> *r0_out, thread mpt<L> *r1_out, const thread mpt<L> *p,
                            uint32_t k, const thread mz<L> *a24,
                            const thread mz<L> *n, uint32_t n0inv, thread uint64_t *work)
{
    mpt<L> r0 = *p, r1, t;
    int b = 31;
    if (k == 1u) {
        *r0_out = *p;
        x_dbl<L>(r1_out, p, a24, n, n0inv);
        (*work)++;
        return;
    }
    while (b > 0 && !((k >> b) & 1u)) b--;
    x_dbl<L>(&r1, p, a24, n, n0inv);
    for (b--; b >= 0; b--) {
        if ((k >> b) & 1u) {
            x_add<L>(&t, &r1, &r0, p, n, n0inv); r0 = t;
            x_dbl<L>(&t, &r1, a24, n, n0inv);    r1 = t;
        } else {
            x_add<L>(&t, &r1, &r0, p, n, n0inv); r1 = t;
            x_dbl<L>(&t, &r0, a24, n, n0inv);    r0 = t;
        }
        (*work)++;
    }
    *r0_out = r0;
    *r1_out = r1;
}

/* Execute the host-precomputed PRAC stage-1 Lucas chain. Inlined (CF_FN) so
 * A, B, C stay in registers rather than spilling behind an ABI boundary. */
template <int L>
static inline void x_prac_run(thread mpt<L> *P, const device uint8_t * ops, uint32_t nops,
                      const thread mz<L> *a24, const thread mz<L> *n, uint32_t n0inv,
                      thread uint64_t *work)
{
    mpt<L> A = *P, B, C, T;
    for (uint32_t i = 0; i < nops; i++) {
        switch (ops[i]) {
        case CF_PRAC_DBL_A:
            x_dbl<L>(&T, &A, a24, n, n0inv); A = T;
            break;
        case CF_PRAC_INIT:
            x_dbl<L>(&B, &A, a24, n, n0inv); C = A;
            break;
        case CF_PRAC_FIN:
            x_add<L>(&T, &A, &B, &C, n, n0inv); A = T;
            break;
        case CF_PRAC_SWAP:
            T = A; A = B; B = T;
            break;
        case CF_PRAC_R2:
            x_add<L>(&T, &A, &B, &C, n, n0inv); B = T;
            x_dbl<L>(&T, &A, a24, n, n0inv);    A = T;
            break;
        case CF_PRAC_R4:
            x_add<L>(&T, &A, &C, &B, n, n0inv); C = T;
            x_dbl<L>(&T, &A, a24, n, n0inv);    A = T;
            break;
        case CF_PRAC_R5:
            x_add<L>(&T, &A, &B, &C, n, n0inv); C = B; B = T;
            break;
        default: /* CF_PRAC_R6 */
            x_add<L>(&T, &B, &C, &A, n, n0inv); C = T;
            x_dbl<L>(&T, &B, a24, n, n0inv);    B = T;
            break;
        }
        (*work)++;
    }
    *P = A;
}

/* mz_ecm_stage2_pass_load_bx: mz_ecm_stage2_pass's `load_bx` lambda (CUDA branch), hoisted to a
 * function because MSL has no lambdas; it captured s_bx and tid. */
template <int L>
static inline mz<L> mz_ecm_stage2_pass_load_bx(threadgroup uint32_t *s_bx, uint32_t tid, int k)
{
        mz<L> r;
        #pragma unroll
        for (int l = 0; l < L; l++)
            r.v[l] = s_bx[(k * L + l) * COFAC_THREADS_MAX + tid];
        return r;
    }

/* mz_ecm_stage2_pass_save_bx: mz_ecm_stage2_pass's `save_bx` lambda (CUDA branch), hoisted to a
 * function because MSL has no lambdas; it captured s_bx and tid. */
template <int L>
static inline void mz_ecm_stage2_pass_save_bx(threadgroup uint32_t *s_bx, uint32_t tid, int k, const thread mz<L> &v)
{
        #pragma unroll
        for (int l = 0; l < L; l++)
            s_bx[(k * L + l) * COFAC_THREADS_MAX + tid] = v.v[l];
    }

/* One pass over the D = 60 baby-step/giant-step continuation.
 *
 * The 8 baby steps {1,7,11,13,17,19,23,29}Q and the giant step 60Q are built
 * once in a 15-op differential chain, then put on a shared denominator
 * bz = prod_j Z_j with rescaled x-coordinates bx[k] = X_k * prod_{j!=k} Z_j
 * stored in bank-conflict-free striped shared memory (24 KB at L=3, 32 KB at
 * L=4 per 256-thread block) so they do not bloat the thread's local stack.
 * Every active giant step hoists G->X * bz once and evaluates selected pairs
 * with one multiply each. If the batched product's gcd equals n, replay the
 * giant-step walk (reusing the already-computed baby table in s_bx) and gcd
 * each selected difference individually. */
template <int L>
static inline int mz_ecm_stage2_pass(thread mz<L> *fac, const thread mpt<L> *Q,
                                   const thread mz<L> *a24, const thread mz<L> *one,
                                   const thread mz<L> *n, uint32_t n0inv,
                                   const device uint8_t * masks,
                                   uint32_t vmin, uint32_t nv,
                                   thread uint64_t *work,
                                   threadgroup uint32_t *s_bx, uint32_t tid)
{
/* the stage-2 baby table: CUDA branch taken, its two lambdas
     * hoisted above this function (gen_cofac_metal.py) */

    mz<L> bz, prod, g;
    mpt<L> step, prev, cur, next;

    /* Build {1,7,11,13,17,19,23,29}Q and 60Q once (invariant across replay),
     * then rescale bx[0..7] onto the shared denominator bz = prod Z_k. */
    {
        mz<L> bzs[CF_ECM_NBABY], acc, t;
        mpt<L> q2, q3, q5, q6, q7, q11, q13, q17, q19, q23, q29, q10, q20, q30;
        mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 0, Q->X); bzs[0] = Q->Z;
        x_dbl<L>(&q2, Q, a24, n, n0inv);
        x_add<L>(&q3, &q2, Q, Q, n, n0inv);
        x_add<L>(&q5, &q3, &q2, Q, n, n0inv);
        x_dbl<L>(&q6, &q3, a24, n, n0inv);
        x_add<L>(&q7,  &q6,  Q,   &q5,  n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 1, q7.X);  bzs[1] = q7.Z;
        x_add<L>(&q11, &q6,  &q5, Q,    n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 2, q11.X); bzs[2] = q11.Z;
        x_add<L>(&q13, &q7,  &q6, Q,    n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 3, q13.X); bzs[3] = q13.Z;
        x_add<L>(&q17, &q11, &q6, &q5,  n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 4, q17.X); bzs[4] = q17.Z;
        x_add<L>(&q19, &q13, &q6, &q7,  n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 5, q19.X); bzs[5] = q19.Z;
        x_add<L>(&q23, &q17, &q6, &q11, n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 6, q23.X); bzs[6] = q23.Z;
        x_add<L>(&q29, &q23, &q6, &q17, n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, 7, q29.X); bzs[7] = q29.Z;
        x_dbl<L>(&q10, &q5,  a24, n, n0inv);
        x_dbl<L>(&q20, &q10, a24, n, n0inv);
        x_add<L>(&q30, &q20, &q10, &q10, n, n0inv);
        x_dbl<L>(&step, &q30, a24, n, n0inv);
        (*work) += 15u;

        /* Peeled forward/backward prefix products (4*NBABY - 5 = 27 muls). */
        acc = bzs[0];
        for (int k = 1; k < (int)CF_ECM_NBABY; k++) {
            mz<L> bk = mz_ecm_stage2_pass_load_bx<L>(s_bx, tid, k);
            mz_mul<L>(&t, &bk, &acc, n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, k, t);
            mz_mul<L>(&t, &acc, &bzs[k], n, n0inv); acc = t;
        }
        bz = acc;
        acc = bzs[CF_ECM_NBABY - 1];
        for (int k = (int)CF_ECM_NBABY - 2; k >= 0; k--) {
            mz<L> bk = mz_ecm_stage2_pass_load_bx<L>(s_bx, tid, k);
            mz_mul<L>(&t, &bk, &acc, n, n0inv); mz_ecm_stage2_pass_save_bx<L>(s_bx, tid, k, t);
            if (k > 0) { mz_mul<L>(&t, &acc, &bzs[k], n, n0inv); acc = t; }
        }
    }

    for (int replay = 0; replay < 2; replay++) {
        prod = *one;
        x_mul_pair<L>(&prev, &cur, &step, vmin, a24, n, n0inv, work);

        for (uint32_t vi = 0; vi < nv; vi++) {
            thread const mpt<L> *G = vi ? &cur : &prev;
            const uint32_t mask = masks[vi];
            if (mask) {
                /* One denominator for every baby step, so this term is the
                 * same for all k -- hoisted out of the loop below, and not
                 * computed at all on a giant step that selects nothing. */
                mz<L> gx;
                mz_mul<L>(&gx, &G->X, &bz, n, n0inv);
                #pragma unroll
                for (uint32_t k = 0; k < CF_ECM_NBABY; k++)
                    if (mask & (1u << k)) {
                        mz<L> bk = mz_ecm_stage2_pass_load_bx<L>(s_bx, tid, (int)k), b, d;
                        mz_mul<L>(&b, &bk, &G->Z, n, n0inv);
                        d = gx; mz_sub_mod<L>(&d, &b, n);
                        (*work)++;              /* one selected stage-2 pair */
                        if (replay) {
                            mz_gcd<L>(&g, d, *n);
                            if (!mz_is_one<L>(&g) && mz_cmp<L>(&g, n) != 0) {
                                *fac = g; return 1;
                            }
                        } else {
                            mz_mul<L>(&b, &prod, &d, n, n0inv); prod = b;
                        }
                    }
            }
            if (vi + 1 < nv && vi) {
                x_add<L>(&next, &cur, &step, &prev, n, n0inv);
                (*work)++;                      /* one stage-2 giant step */
                prev = cur; cur = next;
            }
        }
        if (replay) return 0;
        mz_gcd<L>(&g, prod, *n);
        if (mz_is_one<L>(&g)) return 0;
        if (mz_cmp<L>(&g, n) != 0) { *fac = g; return 1; }
    }
    return 0;
}

/* One curve of ECM (stage 1 via PRAC + optional D = 60 stage 2).
 * Returns 1 and a nontrivial factor when Suyama inversion, stage 1, or stage 2
 * splits n. */
template <int L, int STAGE2>
static inline int mz_ecm(thread mz<L> *fac, const thread mz<L> *n, uint32_t sigma,
                 const device uint8_t * prac, uint32_t nprac,
                 const device uint8_t * s2mask, uint32_t s2vmin,
                 uint32_t s2nv, thread uint64_t *work,
                 threadgroup uint32_t *s_bx, uint32_t tid)
{
    const uint32_t n0inv = mz_n0inv(n->v[0]);
    mz<L> one, sig, u, v, t, w, an, ad, a24, g;
    mpt<L> P;

    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = 0;
    one.v[0] = 1;
    for (int i = 0; i < 32 * L; i++) mz_dbl_mod<L>(&one, n);      /* R mod n */

    mz_small<L>(&sig, sigma, &one, n);
    mz_mul<L>(&u, &sig, &sig, n, n0inv);                          /* sigma^2 */
    mz_small<L>(&t, 5, &one, n);
    mz_sub_mod<L>(&u, &t, n);                                     /* u = s^2-5 */
    v = sig; mz_dbl_mod<L>(&v, n); mz_dbl_mod<L>(&v, n);          /* v = 4s   */
    if (mz_is_zero<L>(&u) || mz_is_zero<L>(&v)) return 0;

    mz_mul<L>(&t, &u, &u, n, n0inv);
    mz_mul<L>(&P.X, &t, &u, n, n0inv);                            /* x0 = u^3 */
    mz_mul<L>(&t, &v, &v, n, n0inv);
    mz_mul<L>(&P.Z, &t, &v, n, n0inv);                            /* z0 = v^3 */

    t = v; mz_sub_mod<L>(&t, &u, n);                              /* v-u      */
    mz_mul<L>(&w, &t, &t, n, n0inv);
    mz_mul<L>(&an, &w, &t, n, n0inv);                             /* (v-u)^3  */
    mz_small<L>(&t, 3, &one, n);
    mz_mul<L>(&w, &t, &u, n, n0inv);
    mz_add_mod<L>(&w, &v, n);                                     /* 3u+v     */
    mz_mul<L>(&t, &an, &w, n, n0inv); an = t;                     /* numerator*/

    mz_small<L>(&t, 16, &one, n);
    mz_mul<L>(&w, &t, &P.X, n, n0inv);                            /* 16*u^3   */
    mz_mul<L>(&ad, &w, &v, n, n0inv);                             /* *v       */
    if (mz_is_zero<L>(&ad)) return 0;

    {
        const int rc = mz_div_mod_mont<L>(&a24, &g, &an, &ad, n, n0inv);
        if (rc == 1) { *fac = g; return 1; }
        if (rc < 0) return 0;
    }

    x_prac_run<L>(&P, prac, nprac, &a24, n, n0inv, work);

    mz_gcd<L>(&g, P.Z, *n);
    if (mz_is_one<L>(&g)) {
        if constexpr (STAGE2) {
            if (mz_ecm_stage2_pass<L>(fac, &P, &a24, &one, n, n0inv,
                                      s2mask, s2vmin, s2nv, work,
                                      s_bx, tid)) return 1;
        }
        return 0;
    }
    if (mz_cmp<L>(&g, n) == 0) return 0;
    *fac = g;
    return 1;
}

/* ---- full split of one cofactor ---------------------------------------- *
 *
 * `lim2` is lim^2 for the side. Anything below it is PRIME by construction --
 * trial division removed every factor below lim, so a composite needs two of
 * them -- which is why this makes far fewer primality calls than a general
 * cofactorizer would. On this job that threshold is 2^54 on the algebraic side,
 * so only the middle part of a 3LP split is ever tested.
 *
 * "By construction" holds only if trial division saw EVERY factor-base prime
 * dividing the norm. Row j = 0 broke that (finding 156): bucketed primes with
 * a projective transformed root were never offered there, and the product of
 * two of them went out as one large prime. k_intersect_compact now drops row
 * 0. Any future path that skips a prime's hits must either drop the point or
 * make this rule test primality; `--check-relations` catches the symptom.
 */
/* Pollard-Brent rho only: `budget` is an iteration count, bounded per launch,
 * and an exhausted budget is never turned into a proof, so the requeue
 * structure around it is unchanged.
 *
 * On CF_INCOMPLETE, *nout is the number of splits this call made before the
 * budget ran out (0: it found nothing). The round driver's abort rule reads
 * it; see cf_sched_t's abort_after.
 *
 * ECM SPLITS IN k_cofac_ecm (finding 174). This function had an ECM path too
 * (METHOD 1: `budget` curves per composite, sigma `c0*1000 + cv + 6`), run by
 * k_cofac one record per thread until k_cofac_ecm replaced it. Nothing
 * launched it after that, so it was removed rather than kept as a copy that
 * no build would compile; k_cofac_ecm states the sequence it keeps. The
 * template keeps METHOD and STAGE2 so k_cofac's signature is unchanged, and
 * the static_assert stops anyone instantiating the missing path. */
template <int L, int METHOD, int STAGE2>
static inline int mz_split(const thread mz<L> *n0, const thread mz<L> *lim2, uint32_t lpb,
                   uint32_t c0, uint32_t budget, thread uint64_t *out, thread int *nout,
                   thread uint64_t *acc, const device uint8_t * prac, uint32_t nprac,
                   const device uint8_t * s2mask, uint32_t s2vmin,
                   uint32_t s2nv, threadgroup uint32_t *s_bx, uint32_t tid)
{
    static_assert(METHOD == 0 && STAGE2 == 0,
                  "mz_split is rho only: ECM runs in k_cofac_ecm (finding 174)");
    mz<L> st[CF_MAXFAC];
    int sp = 0, nf = 0;
    st[sp++] = *n0;
    while (sp) {
        mz<L> m = st[--sp], g, h;
        if (mz_is_one<L>(&m)) continue;
        if (mz_cmp<L>(&m, lim2) < 0) {              /* prime by size */
            if ((uint32_t)mz_bits<L>(&m) > lpb) return CF_DEAD;
            if (nf >= CF_MAXFAC) return CF_OVERFLOW;
            /* Two limbs. The bound just checked is lpb, not 32, so at
             * lpb > 32 this factor legitimately needs 64 bits; m.v[0] alone
             * used to emit its low half. L is 2 or 3 at every instantiation,
             * but the guard costs nothing and makes the assumption explicit. */
            if constexpr (L >= 2) out[nf++] = ((uint64_t)m.v[1] << 32) | m.v[0];
            else                  out[nf++] = (uint64_t)m.v[0];
            continue;
        }
        if (mz_sprp2<L>(&m)) return CF_DEAD;        /* prime, and >= lim2 > 2^lpb */
        if (!mz_rho<L>(&g, &m, c0, budget, acc)) { *nout = nf + sp; return CF_INCOMPLETE; }
        mz_divexact<L>(&h, &m, &g);
        if (sp + 2 > CF_MAXFAC) return CF_OVERFLOW;
        st[sp++] = g; st[sp++] = h;
    }
    *nout = nf;
    return CF_OK;
}



template <int L, int METHOD, int STAGE2>
static inline void k_cofac_body(
    device const mz<L> * n,
    mz<L> lim2,
    constant uint32_t &lpb,
    constant uint32_t &c0,
    constant uint32_t &budget,
    device const uint32_t * sel,
    device const uint32_t * njp,
    device uint8_t * status,
    device uint64_t * fac,
    device uint8_t * nfac,
    device ulong * iters,
    device const uint8_t * prac,
    constant uint32_t &nprac,
    device const uint8_t * s2mask,
    constant uint32_t &s2vmin,
    constant uint32_t &s2nv,
    constant uint32_t &ibeg,
    constant uint32_t &iend,
    device uint8_t * part,
    threadgroup uint32_t *s_bx_arr,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    /* Striped bank-conflict-free shared memory for D=60 stage-2 baby table
     * (24 KB at L=3, 32 KB at L=4; 4 B dummy for rho or stage-1-only). */

    threadgroup uint32_t *const s_bx = (METHOD == 1 && STAGE2 == 1) ? s_bx_arr : NULL;
    const uint32_t tid = threadIdx.x;
    /* [ibeg, iend) is this launch's slice of the compacted list; cf_sched_t's
     * `chunk` comment says why the caller may split a round this way. The
     * count is still read on the device, so the host never has to know it and
     * the round loop stays free of synchronisation: a slice that starts past
     * the live count simply runs an empty loop, which is what the later rounds
     * (a few percent of the jobs) mostly do. */
    const uint32_t cnt = *njp;
    const uint32_t hi = (iend < cnt) ? iend : cnt;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t ii = ibeg + bench_grid_thread_x(); ii < hi; ii += stride) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t t = sel[i];
        uint64_t o[CF_MAXFAC];
        uint64_t acc = 0;
        int k = 0, st;
        mz<L> v;
        if (status[t] != CF_INCOMPLETE) continue;
        v = n[t];
        st = mz_split<L, METHOD, STAGE2>(&v, &lim2, lpb, c0, budget, o, &k,
                                         &acc, prac, nprac, s2mask, s2vmin,
                                         s2nv, s_bx, tid);
        if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
        /* Sticky: a record that has split once is a record worth more rounds.
         * NULL when the side has no abort rule, so nothing is stored. */
        if (part && st == CF_INCOMPLETE && k) part[t] = 1;
        status[t] = (uint8_t)st;
        if (st == CF_OK) {
            nfac[t] = (uint8_t)k;
            for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_2_0_0(
    device const mz<2> * n [[buffer(0)]],
    constant mz<2> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint8_t * status [[buffer(7)]],
    device uint64_t * fac [[buffer(8)]],
    device uint8_t * nfac [[buffer(9)]],
    device ulong * iters [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint8_t * prac [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &nprac [[buffer(12)]],
    device const uint8_t * s2mask [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &s2vmin [[buffer(14)]],
    constant uint32_t &s2nv [[buffer(15)]],
    constant uint32_t &ibeg [[buffer(16)]],
    constant uint32_t &iend [[buffer(17)]],
    device uint8_t * part [[buffer(18), function_constant(mtl_bound_18)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[(0 == 1 && 0 == 1)
                                 ? (CF_ECM_NBABY * 2 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_10) iters_opt = iters;
    device const uint8_t * prac_opt = nullptr;
    if (mtl_bound_11) prac_opt = prac;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_13) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_18) part_opt = part;
    k_cofac_body<2, 0, 0>(n, lim2, lpb, c0, budget, sel, njp, status, fac, nfac, iters_opt, prac_opt, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_3_0_0(
    device const mz<3> * n [[buffer(0)]],
    constant mz<3> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint8_t * status [[buffer(7)]],
    device uint64_t * fac [[buffer(8)]],
    device uint8_t * nfac [[buffer(9)]],
    device ulong * iters [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint8_t * prac [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &nprac [[buffer(12)]],
    device const uint8_t * s2mask [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &s2vmin [[buffer(14)]],
    constant uint32_t &s2nv [[buffer(15)]],
    constant uint32_t &ibeg [[buffer(16)]],
    constant uint32_t &iend [[buffer(17)]],
    device uint8_t * part [[buffer(18), function_constant(mtl_bound_18)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[(0 == 1 && 0 == 1)
                                 ? (CF_ECM_NBABY * 3 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_10) iters_opt = iters;
    device const uint8_t * prac_opt = nullptr;
    if (mtl_bound_11) prac_opt = prac;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_13) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_18) part_opt = part;
    k_cofac_body<3, 0, 0>(n, lim2, lpb, c0, budget, sel, njp, status, fac, nfac, iters_opt, prac_opt, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_4_0_0(
    device const mz<4> * n [[buffer(0)]],
    constant mz<4> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint8_t * status [[buffer(7)]],
    device uint64_t * fac [[buffer(8)]],
    device uint8_t * nfac [[buffer(9)]],
    device ulong * iters [[buffer(10), function_constant(mtl_bound_10)]],
    device const uint8_t * prac [[buffer(11), function_constant(mtl_bound_11)]],
    constant uint32_t &nprac [[buffer(12)]],
    device const uint8_t * s2mask [[buffer(13), function_constant(mtl_bound_13)]],
    constant uint32_t &s2vmin [[buffer(14)]],
    constant uint32_t &s2nv [[buffer(15)]],
    constant uint32_t &ibeg [[buffer(16)]],
    constant uint32_t &iend [[buffer(17)]],
    device uint8_t * part [[buffer(18), function_constant(mtl_bound_18)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[(0 == 1 && 0 == 1)
                                 ? (CF_ECM_NBABY * 4 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_10) iters_opt = iters;
    device const uint8_t * prac_opt = nullptr;
    if (mtl_bound_11) prac_opt = prac;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_13) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_18) part_opt = part;
    k_cofac_body<4, 0, 0>(n, lim2, lpb, c0, budget, sel, njp, status, fac, nfac, iters_opt, prac_opt, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


template <int L, int STAGE2>
static inline void k_cofac_ecm_body(
    device const mz<L> * n,
    mz<L> lim2,
    constant uint32_t &lpb,
    constant uint32_t &c0,
    constant uint32_t &budget,
    device const uint32_t * sel,
    device const uint32_t * njp,
    device uint32_t * next,
    device uint8_t * status,
    device uint64_t * fac,
    device uint8_t * nfac,
    device ulong * iters,
    device const uint8_t * prac,
    constant uint32_t &nprac,
    device const uint8_t * s2mask,
    constant uint32_t &s2vmin,
    constant uint32_t &s2nv,
    constant uint32_t &ibeg,
    constant uint32_t &iend,
    device uint8_t * part,
    constant uint32_t &rlanes,
    threadgroup uint32_t *s_bx_arr,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    /* k_cofac's stage-2 baby table, striped by tid in the same way. */

    threadgroup uint32_t *const s_bx = STAGE2 ? s_bx_arr : NULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    /* This warp's lanes: all 32 unless the block is not a whole number of
     * warps. No lane leaves the loop below before the others, so the mask
     * stays exact for every vote. */
    const uint32_t nl = blockDim.x - (tid & ~31u);
    const unsigned wm = (nl >= 32u) ? 0xffffffffu : ((1u << nl) - 1u);
    const uint32_t cnt = *njp;
    const uint32_t hi = (iend < cnt) ? iend : cnt;
    /* G lanes per record (see GROUPS above). The same on every thread, so
     * uniform. Groups need whole warps: a partial-warp block keeps G = 1. */
    const uint32_t live = (hi > ibeg) ? hi - ibeg : 0u;
    uint32_t G = 1;
    if (!(blockDim.x & 31u))
        while (G < 8u && 2u * G <= budget && (uint64_t)live * (2u * G) <= rlanes)
            G <<= 1;
    const uint32_t gj = lane & (G - 1u);             /* my curve within the group */
    const uint32_t gbase = lane & ~(G - 1u);         /* the group's first lane */
    const unsigned gm = ((1u << G) - 1u) << gbase;   /* the group's lanes */

    /* One record's split state, kept across the warp's passes. */
    mz<L> st[CF_MAXFAC], m;
    uint64_t o[CF_MAXFAC];
    uint64_t acc = 0;
    uint32_t t = 0, cv = 0;
    int sp = 0, nf = 0;
    int mode = 0;          /* 0 no record, 1 bookkeeping, 2 at a curve */
    int exhausted = 0;     /* the counter has passed `hi` for this lane */

    /* k_cofac's epilogue, for a record that has resolved this round. Every
     * lane of a group holds the same state; its first lane writes. */
    /* finish: inlined at each call (portlib.inline_lambdas) */

    for (;;) {
        /* Bookkeep and refill until every lane is at a curve or out of
         * records. A record that resolves in bookkeeping frees its lane for
         * the next refill in the same pass. */
        for (;;) {
            /* the split's loop up to its next curve */
            while (mode == 1) {
                if (!sp) { do { /* finish(CF_OK, nf) */ int stt = (CF_OK); int k = (nf);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0); break; }
                m = st[--sp];
                if (mz_is_one<L>(&m)) continue;
                if (mz_cmp<L>(&m, &lim2) < 0) {              /* prime by size */
                    if ((uint32_t)mz_bits<L>(&m) > lpb) { do { /* finish(CF_DEAD, 0) */ int stt = (CF_DEAD); int k = (0);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0); break; }
                    if (nf >= CF_MAXFAC) { do { /* finish(CF_OVERFLOW, 0) */ int stt = (CF_OVERFLOW); int k = (0);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0); break; }
                    if constexpr (L >= 2) o[nf++] = ((uint64_t)m.v[1] << 32) | m.v[0];
                    else                  o[nf++] = (uint64_t)m.v[0];
                    continue;
                }
                if (mz_sprp2<L>(&m)) { do { /* finish(CF_DEAD, 0) */ int stt = (CF_DEAD); int k = (0);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0); break; }
                cv = 0; mode = 2;
                if (cv == budget) do { /* finish(CF_INCOMPLETE, nf + sp) */ int stt = (CF_INCOMPLETE); int k = (nf + sp);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0);  /* budget 0 */
            }
            const unsigned need = __ballot_sync(wm, mode == 0 && !exhausted);
            if (!need) break;
            const int leader = __ffs(need) - 1;
            uint32_t base = 0;
            if ((int)lane == leader) base = atomicAdd(next, (uint32_t)__popc(need) / G);
            base = __shfl_sync(wm, base, leader);
            if ((need >> lane) & 1u) {         /* a group's lanes agree: whole groups */
                const uint64_t ii = (uint64_t)ibeg + base
                                  + (uint32_t)__popc(need & ((1u << gbase) - 1u)) / G;
                if (ii >= hi) exhausted = 1;
                else {
                    t = sel[(uint32_t)ii];
                    if (status[t] == CF_INCOMPLETE) {   /* else: refill again */
                        st[0] = n[t]; sp = 1; nf = 0; acc = 0; mode = 1;
                    }
                }
            }
        }
        /* Here every lane is at a curve (mode 2) or out of records (mode 0). */
        if (!__any_sync(wm, mode == 2)) break;
        if (mode == 2) {           /* one curve per lane: the group's cv + gj */
            mz<L> g, h;
            const uint32_t mycv = cv + gj;
            uint64_t a = 0;          /* this curve's work (mz_ecm only adds) */
            int found = 0;
            if (mycv < budget)
                found = mz_ecm<L, STAGE2>(&g, &m, c0 * 1000u + mycv + 6u, prac,
                                          nprac, s2mask, s2vmin, s2nv, &a, s_bx, tid);
            /* Commit the lowest curve that split and count work up to it. */
            const unsigned fm = (__ballot_sync(gm, found) >> gbase) & ((1u << G) - 1u);
            const uint32_t jw = fm ? (uint32_t)(__ffs(fm) - 1) : G - 1u;
            uint64_t v = (gj <= jw) ? a : 0;
            for (uint32_t off = G >> 1; off; off >>= 1) v += __shfl_xor_sync(gm, v, off, G);
            acc += v;
            if (fm) {
                #pragma unroll
                for (int i = 0; i < L; i++) g.v[i] = cu_shfl_idx_w(g.v[i], jw, G, threadIdx.x & 31u);
                mz_divexact<L>(&h, &m, &g);
                if (sp + 2 > CF_MAXFAC) do { /* finish(CF_OVERFLOW, 0) */ int stt = (CF_OVERFLOW); int k = (0);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0);
                else { st[sp++] = g; st[sp++] = h; mode = 1; }
            } else if ((cv += G) >= budget) {
                do { /* finish(CF_INCOMPLETE, nf + sp) */ int stt = (CF_INCOMPLETE); int k = (nf + sp);
        if (gj == 0) {
            if (iters) iters[t] += (ulong)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    } while (0);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_2_0(
    device const mz<2> * n [[buffer(0)]],
    constant mz<2> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[0 ? (CF_ECM_NBABY * 2 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<2, 0>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_2_1(
    device const mz<2> * n [[buffer(0)]],
    constant mz<2> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[1 ? (CF_ECM_NBABY * 2 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<2, 1>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_3_0(
    device const mz<3> * n [[buffer(0)]],
    constant mz<3> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[0 ? (CF_ECM_NBABY * 3 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<3, 0>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_3_1(
    device const mz<3> * n [[buffer(0)]],
    constant mz<3> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[1 ? (CF_ECM_NBABY * 3 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<3, 1>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_4_0(
    device const mz<4> * n [[buffer(0)]],
    constant mz<4> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[0 ? (CF_ECM_NBABY * 4 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<4, 0>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_cofac_ecm_4_1(
    device const mz<4> * n [[buffer(0)]],
    constant mz<4> &lim2 [[buffer(1)]],
    constant uint32_t &lpb [[buffer(2)]],
    constant uint32_t &c0 [[buffer(3)]],
    constant uint32_t &budget [[buffer(4)]],
    device const uint32_t * sel [[buffer(5)]],
    device const uint32_t * njp [[buffer(6)]],
    device uint32_t * next [[buffer(7)]],
    device uint8_t * status [[buffer(8)]],
    device uint64_t * fac [[buffer(9)]],
    device uint8_t * nfac [[buffer(10)]],
    device ulong * iters [[buffer(11), function_constant(mtl_bound_11)]],
    device const uint8_t * prac [[buffer(12)]],
    constant uint32_t &nprac [[buffer(13)]],
    device const uint8_t * s2mask [[buffer(14), function_constant(mtl_bound_14)]],
    constant uint32_t &s2vmin [[buffer(15)]],
    constant uint32_t &s2nv [[buffer(16)]],
    constant uint32_t &ibeg [[buffer(17)]],
    constant uint32_t &iend [[buffer(18)]],
    device uint8_t * part [[buffer(19), function_constant(mtl_bound_19)]],
    constant uint32_t &rlanes [[buffer(20)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_bx_arr[1 ? (CF_ECM_NBABY * 4 * COFAC_THREADS_MAX) : 1];
    device ulong * iters_opt = nullptr;
    if (mtl_bound_11) iters_opt = iters;
    device const uint8_t * s2mask_opt = nullptr;
    if (mtl_bound_14) s2mask_opt = s2mask;
    device uint8_t * part_opt = nullptr;
    if (mtl_bound_19) part_opt = part;
    k_cofac_ecm_body<4, 1>(n, lim2, lpb, c0, budget, sel, njp, next, status, fac, nfac, iters_opt, prac, nprac, s2mask_opt, s2vmin, s2nv, ibeg, iend, part_opt, rlanes, s_bx_arr, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


kernel void k_cof_selflags(
    constant uint32_t &n [[buffer(0)]],
    device const uint8_t * st [[buffer(1)]],
    device uint32_t * flag [[buffer(2)]],
    device const uint8_t * part_arg [[buffer(3), function_constant(mtl_bound_3)]],
    constant int &only_part [[buffer(4)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS
    device const uint8_t * part = nullptr;
    if (mtl_bound_3) part = part_arg;

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        flag[t] = (st[t] == CF_INCOMPLETE && (!only_part || part[t])) ? 1u : 0u;
    }
}


kernel void k_cof_selscatter(
    constant uint32_t &n [[buffer(0)]],
    device const uint32_t * flag [[buffer(1)]],
    device const uint32_t * off [[buffer(2)]],
    device uint32_t * sel [[buffer(3)]],
    device uint32_t * nsel [[buffer(4)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag[t]) sel[off[t]] = t;
        if (t == n - 1) *nsel = off[t] + flag[t];
    }
}


kernel void k_cof_part_flags3(
    constant uint32_t &n [[buffer(0)]],
    device const uint8_t * st [[buffer(1)]],
    device const mz<4> * c4 [[buffer(2)]],
    device uint32_t * flag3 [[buffer(3)]],
    device uint32_t * d_n4_arg [[buffer(4), function_constant(mtl_bound_4)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS
    device uint32_t * d_n4 = nullptr;
    if (mtl_bound_4) d_n4 = d_n4_arg;

    uint32_t loc4 = 0;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const int live = (st[t] == CF_INCOMPLETE);
        const int fit3 = live && (c4[t].v[3] == 0u);
        flag3[t] = fit3 ? 1u : 0u;
        if (live && !fit3) loc4++;
    }
    if (d_n4 && loc4) atomicAdd(d_n4, loc4);
}


kernel void k_cof_part_pack3(
    constant uint32_t &n [[buffer(0)]],
    device uint8_t * st [[buffer(1)]],
    device const mz<4> * c4 [[buffer(2)]],
    device const uint32_t * flag3 [[buffer(3)]],
    device const uint32_t * off3 [[buffer(4)]],
    device mz<3> * c3 [[buffer(5)]],
    device uint32_t * map3 [[buffer(6)]],
    device uint8_t * st3 [[buffer(7)]],
    device uint8_t * nsp3 [[buffer(8)]],
    device uint32_t * d_n3 [[buffer(9)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag3[t]) {
            const uint32_t p = off3[t];
            mz<3> v;
            v.v[0] = c4[t].v[0];
            v.v[1] = c4[t].v[1];
            v.v[2] = c4[t].v[2];
            c3[p] = v;
            map3[p] = t;
            st3[p] = CF_INCOMPLETE;
            nsp3[p] = 0u;
            st[t] = CF_MASKED_L3;
        }
        if (t == n - 1u) *d_n3 = off3[t] + flag3[t];
    }
}


kernel void k_cof_part_unpack3(
    constant uint32_t &n3 [[buffer(0)]],
    device const uint32_t * map3 [[buffer(1)]],
    device const uint8_t * st3 [[buffer(2)]],
    device const uint64_t * sp3 [[buffer(3)]],
    device const uint8_t * nsp3 [[buffer(4)]],
    device const uint8_t * part3_arg [[buffer(5), function_constant(mtl_bound_5)]],
    device const ulong * iters3_arg [[buffer(6), function_constant(mtl_bound_6)]],
    device uint8_t * st [[buffer(7)]],
    device uint64_t * sp [[buffer(8)]],
    device uint8_t * nsp [[buffer(9)]],
    device uint8_t * part_arg [[buffer(10), function_constant(mtl_bound_10)]],
    device ulong * iters_arg [[buffer(11), function_constant(mtl_bound_11)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS
    device const uint8_t * part3 = nullptr;
    if (mtl_bound_5) part3 = part3_arg;
    device const ulong * iters3 = nullptr;
    if (mtl_bound_6) iters3 = iters3_arg;
    device uint8_t * part = nullptr;
    if (mtl_bound_10) part = part_arg;
    device ulong * iters = nullptr;
    if (mtl_bound_11) iters = iters_arg;

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t pp = bench_grid_thread_x(); pp < n3; pp += stride) {
        const uint32_t p = (uint32_t)pp;
        const uint32_t t = map3[p];
        const uint8_t s = st3[p];
        st[t] = s;
        if (part && part3) part[t] = part3[p];
        if (iters && iters3) iters[t] = iters3[p];
        if (s == CF_OK) {
            const uint8_t k = nsp3[p];
            nsp[t] = k;
            for (uint32_t i = 0; i < k; i++)
                sp[(size_t)t * CF_MAXFAC + i] = sp3[(size_t)p * CF_MAXFAC + i];
        }
    }
}


template <int L0, int L1>
static inline void k_cof_enqueue_body(
    device const bn_t * cof0,
    device const uint8_t * bits0,
    device const bn_t * cof1,
    device const uint8_t * bits1,
    device const int64_t * a,
    device const int64_t * b,
    device const uint32_t * f0,
    device const uint32_t * fn0,
    device const uint32_t * f1,
    device const uint32_t * fn1,
    uint32_t n,
    constant uint32_t &base,
    constant uint32_t &lpb0,
    constant uint32_t &lpb1,
    cofq_dev_t Q,
    device const uint32_t * dn,
    uint _tid,
    uint _ntid,
    uint _bid,
    uint _lid,
    uint _bdim,
    uint _gdim)
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    /* dn: TD's device count (k_scatter_sel's spec), when this was queued
     * before the host read it; n is then the bound the caller checked
     * against the queue's room */
    if (dn) n = min(n, *dn);
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const uint32_t d = base + t;
        Q.d_a[d] = a[t]; Q.d_b[d] = b[t];
        Q.d_nsp0[d] = 0; Q.d_nsp1[d] = 0;
        {
            uint32_t c = fn0[t]; if (c > TD_FMAX) c = TD_FMAX;
            Q.d_fn0[d] = (uint8_t)c;
            for (uint32_t z = 0; z < c; z++)
                Q.d_f0[(size_t)d * TD_FMAX + z] = f0[(size_t)t * TD_FMAX + z];
            c = fn1[t]; if (c > TD_FMAX) c = TD_FMAX;
            Q.d_fn1[d] = (uint8_t)c;
            for (uint32_t z = 0; z < c; z++)
                Q.d_f1[(size_t)d * TD_FMAX + z] = f1[(size_t)t * TD_FMAX + z];
        }
        /* A side within lpb needs no splitting, but its residual is still a
         * prime of the relation whenever it is not 1. */
        {
            /* bn_fits_u64, not a hand-rolled two-limb pack: this branch is
             * taken when the residual is already within lpb, and at lpb > 32
             * that residual is a prime needing 64 bits. The helper also
             * REJECTS a value with limbs above the low two set, so a future
             * change to lpb or the bits accounting cannot silently reinstate
             * the truncation this whole path exists to remove. A 0 here is a
             * residual that did not fit, which cannot happen while
             * bits <= lpb <= 64 and is emitted as "no residual" if it ever
             * does -- visible as a failed reconstruction, not a wrong one. */
            uint64_t sm = 0;
            bn_t v = cof0[t];
            if ((uint32_t)bits0[t] > lpb0) {
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < L0; i++) Q.d_c0[(size_t)d * L0 + i] = v.v[i];
                #pragma unroll
                for (int i = L0; i < BN_LIMBS; i++) hi |= v.v[i];
                /* and the bits above what the width's arithmetic takes
                 * (mz_mul<4>: n < 2^127) */
                hi |= cf_top_over<L0>(v.v[L0 - 1]);
                Q.d_sm0[d] = 0;
                if (hi) { Q.d_st0[d] = CF_OVERFLOW; atomicAdd(Q.d_ovf, 1u); }
                else      Q.d_st0[d] = CF_INCOMPLETE;
            } else {
                Q.d_sm0[d] = (bits0[t] > 1 && bn_fits_u64(&v, &sm)) ? sm : 0ull;
                Q.d_st0[d] = CF_OK;
            }
            v = cof1[t];
            if ((uint32_t)bits1[t] > lpb1) {
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < L1; i++) Q.d_c1[(size_t)d * L1 + i] = v.v[i];
                #pragma unroll
                for (int i = L1; i < BN_LIMBS; i++) hi |= v.v[i];
                /* and the bits above what the width's arithmetic takes
                 * (mz_mul<4>: n < 2^127) */
                hi |= cf_top_over<L1>(v.v[L1 - 1]);
                Q.d_sm1[d] = 0;
                if (hi) { Q.d_st1[d] = CF_OVERFLOW; atomicAdd(Q.d_ovf, 1u); }
                else      Q.d_st1[d] = CF_INCOMPLETE;
            } else {
                Q.d_sm1[d] = (bits1[t] > 1 && bn_fits_u64(&v, &sm)) ? sm : 0ull;
                Q.d_st1[d] = CF_OK;
            }
        }
    }
}

kernel void k_cof_enqueue_2_2(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<2, 2>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_2_3(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<2, 3>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_2_4(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<2, 4>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_3_2(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<3, 2>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_3_3(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<3, 3>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_3_4(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<3, 4>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_4_2(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<4, 2>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_4_3(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<4, 3>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}

kernel void k_cof_enqueue_4_4(
    device const bn_t * cof0 [[buffer(0)]],
    device const uint8_t * bits0 [[buffer(1)]],
    device const bn_t * cof1 [[buffer(2)]],
    device const uint8_t * bits1 [[buffer(3)]],
    device const int64_t * a [[buffer(4)]],
    device const int64_t * b [[buffer(5)]],
    device const uint32_t * f0 [[buffer(6)]],
    device const uint32_t * fn0 [[buffer(7)]],
    device const uint32_t * f1 [[buffer(8)]],
    device const uint32_t * fn1 [[buffer(9)]],
    constant uint32_t &n [[buffer(10)]],
    constant uint32_t &base [[buffer(11)]],
    constant uint32_t &lpb0 [[buffer(12)]],
    constant uint32_t &lpb1 [[buffer(13)]],
    constant cofq_dev_t &Q [[buffer(14)]],
    device const uint32_t * dn [[buffer(15), function_constant(mtl_bound_15)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    device const uint32_t * dn_opt = nullptr;
    if (mtl_bound_15) dn_opt = dn;
    k_cof_enqueue_body<4, 4>(cof0, bits0, cof1, bits1, a, b, f0, fn0, f1, fn1, n, base, lpb0, lpb1, Q, dn_opt, _tid, _ntid, _bid, _lid, _bdim, _gdim);
}


kernel void k_cof_gate(
    constant uint32_t &n [[buffer(0)]],
    device uint8_t * st0 [[buffer(1)]],
    device uint8_t * st1 [[buffer(2)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (st0[t] != CF_OK && st1[t] == CF_INCOMPLETE) st1[t] = CF_DEAD;
    }
}


kernel void k_cof_status_hist(
    constant uint32_t &n [[buffer(0)]],
    device const uint8_t * st0 [[buffer(1)]],
    device const uint8_t * st1 [[buffer(2)]],
    device uint32_t * out [[buffer(3)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    /* Relies on blockDim.x >= 8 for both the zeroing and the flush below.
     * Guaranteed: --threads is refused outside [32, 1024] and must be a
     * multiple of 32. Stated because nothing else in this file needs a block
     * floor, so a future launch geometry could break it silently -- bins 4..7
     * are side 1, and they would read uninitialised shared memory and never
     * be flushed, i.e. the instrumentation would lie rather than fail. */
    threadgroup unsigned int bin[8];
    if (threadIdx.x < 8) bin[threadIdx.x] = 0u;
    __syncthreads();
    {
        const uint64_t stride = bench_grid_stride_x();
        for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
            const uint32_t t = (uint32_t)tt;
            uint32_t a = st0[t], b = st1[t];
            atomicAdd(&bin[(a < 4u ? a : 3u)], 1u);
            atomicAdd(&bin[4u + (b < 4u ? b : 3u)], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 8 && bin[threadIdx.x])
        atomicAdd64(&out[2u * threadIdx.x], (ulong)bin[threadIdx.x]);
}


kernel void k_cof_abandon_count(
    constant uint32_t &n [[buffer(0)]],
    device const uint8_t * st [[buffer(1)]],
    device const uint8_t * part [[buffer(2)]],
    device uint32_t * out [[buffer(3)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    unsigned int c = 0;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        c += (st[t] == CF_INCOMPLETE && !part[t]) ? 1u : 0u;
    }
    if (c) atomicAdd64(out, (ulong)c);
}


kernel void k_rel_flags(
    constant uint32_t &n [[buffer(0)]],
    device const uint8_t * st0 [[buffer(1)]],
    device const uint8_t * st1 [[buffer(2)]],
    device uint32_t * flag [[buffer(3)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        flag[t] = (st0[t] == CF_OK && st1[t] == CF_OK) ? 1u : 0u;
    }
}


kernel void k_rel_gather(
    constant uint32_t &n [[buffer(0)]],
    device const uint32_t * flag [[buffer(1)]],
    device const uint32_t * off [[buffer(2)]],
    constant uint32_t &cap [[buffer(3)]],
    device uint32_t * idx [[buffer(4)]],
    device uint32_t * nrel [[buffer(5)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag[t] && off[t] < cap) idx[off[t]] = t;
        if (t == n - 1) *nrel = off[t] + flag[t];
    }
}


kernel void k_rel_pack(
    constant uint32_t &nr [[buffer(0)]],
    device const uint32_t * idx [[buffer(1)]],
    constant cofq_dev_t &Q [[buffer(2)]],
    device int64_t * oa [[buffer(3)]],
    device int64_t * ob [[buffer(4)]],
    device uint32_t * of0 [[buffer(5)]],
    device uint8_t * ofn0 [[buffer(6)]],
    device uint32_t * of1 [[buffer(7)]],
    device uint8_t * ofn1 [[buffer(8)]],
    device uint64_t * osp0 [[buffer(9)]],
    device uint8_t * onsp0 [[buffer(10)]],
    device uint64_t * osp1 [[buffer(11)]],
    device uint8_t * onsp1 [[buffer(12)]],
    uint _tid [[thread_position_in_grid]],
    uint _ntid [[threads_per_grid]],
    uint _bid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint _bdim [[threads_per_threadgroup]],
    uint _gdim [[threadgroups_per_grid]])
{
    CUDA_KERNEL_IDS

    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < nr; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const uint32_t r = idx[t];
        oa[t] = Q.d_a[r]; ob[t] = Q.d_b[r];
        ofn0[t] = Q.d_fn0[r]; ofn1[t] = Q.d_fn1[r];
        for (uint32_t z = 0; z < Q.d_fn0[r]; z++)
            of0[(size_t)t * TD_FMAX + z] = Q.d_f0[(size_t)r * TD_FMAX + z];
        for (uint32_t z = 0; z < Q.d_fn1[r]; z++)
            of1[(size_t)t * TD_FMAX + z] = Q.d_f1[(size_t)r * TD_FMAX + z];
        /* the split primes, plus the residual of a side that needed no split */
        {
            uint32_t k = Q.d_nsp0[r];
            for (uint32_t z = 0; z < k; z++)
                osp0[(size_t)t * CF_MAXFAC + z] = Q.d_sp0[(size_t)r * CF_MAXFAC + z];
            if (!k && Q.d_sm0[r]) { osp0[(size_t)t * CF_MAXFAC] = Q.d_sm0[r]; k = 1; }
            onsp0[t] = (uint8_t)k;
            k = Q.d_nsp1[r];
            for (uint32_t z = 0; z < k; z++)
                osp1[(size_t)t * CF_MAXFAC + z] = Q.d_sp1[(size_t)r * CF_MAXFAC + z];
            if (!k && Q.d_sm1[r]) { osp1[(size_t)t * CF_MAXFAC] = Q.d_sm1[r]; k = 1; }
            onsp1[t] = (uint8_t)k;
        }
    }
}


