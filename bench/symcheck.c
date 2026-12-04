/* Phase 6: does the symmetry of an algebraic polynomial survive into the
 * q-lattice the siever actually walks?
 *
 * THE CLAIM THE WHOLE OPTIMISATION RESTS ON is that a symmetric f lets one
 * algebraic sieve serve a whole orbit of special-q.  It has two halves and
 * only the first is a theorem:
 *
 *   1. The ROOT SET is closed under the symmetry.  f even => f(-r) = f(r), so
 *      -rho is a root whenever rho is; f reciprocal => r^d f(1/r) is f read
 *      backwards, so 1/rho is a root.  Nothing to test.
 *
 *   2. The REDUCED BASES correspond, cell for cell, over the region the
 *      siever walks.  qlat_build is a Gauss reduction, which is canonical only
 *      up to signs and a swap, and the siever walks j >= 1 -- half a plane.
 *      A basis that comes back as the NEGATED mirror maps j >= 1 onto j <= -1
 *      and the correspondence is useless.  That is what this measures.
 *
 * Reads "q rho" pairs on stdin (oracle/sym/symroots.py produces them) and
 * reports, for each symmetry the polynomial has, how the basis of the image
 * (q,rho') relates to the mirror of the basis of (q,rho).
 *
 *   cc -O2 -I. -o symcheck symcheck.c poly.c -lm
 */
#include "bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

/* a == b as INTEGERS, on the verbatim decimal text poly_load stores.
 * parse_exact_integer copies the token as written, so "+16380", "16380" and
 * "0016380" are the same number and three different strings, and "-0" is
 * zero.  Never strcmp these. */
static int exact_decimal_equal(const char *a, const char *b)
{
    int sa = 1, sb = 1;
    if (*a == '+' || *a == '-') sa = (*a++ == '-') ? -1 : 1;
    if (*b == '+' || *b == '-') sb = (*b++ == '-') ? -1 : 1;
    while (*a == '0') a++;
    while (*b == '0') b++;
    if (!*a && !*b) return 1;          /* both zero, either sign */
    return sa == sb && !strcmp(a, b);
}

static int dec_is_zero(const char *s)
{
    if (*s == '+' || *s == '-') s++;
    while (*s == '0') s++;
    return *s == '\0';
}

/* Every odd-index coefficient is zero.  Then F(-a,b) = F(a,b) exactly. */
static int poly_is_even(const poly_t *P)
{
    for (int k = 1; k <= P->deg; k += 2)
        if (!dec_is_zero(P->cs[k])) return 0;
    return 1;
}

/* c_k == c_{d-k} for every k.  Then F(b,a) = F(a,b) exactly.  Applicable only
 * at skew 1, because (a,b) -> (b,a) maps the sieve region onto itself only
 * when the two axes are scaled alike.  The ANTI-reciprocal case c_k == -c_{d-k}
 * is deliberately not accepted: it forces f(1) = 0, so (x-1) | f and the
 * polynomial is reducible. */
static int poly_is_reciprocal(const poly_t *P)
{
    for (int k = 0; k <= P->deg; k++)
        if (!exact_decimal_equal(P->cs[k], P->cs[P->deg - k])) return 0;
    return 1;
}

static uint64_t minv(uint64_t a, uint64_t m)
{
    int64_t t = 0, nt = 1; uint64_t r = m, nr = a % m;
    while (nr) { uint64_t qq = r / nr, tmp;
        int64_t t2 = t - (int64_t)qq * nt; t = nt; nt = t2;
        tmp = r - qq * nr; r = nr; nr = tmp; }
    if (r > 1) return 0;
    return (uint64_t)(t < 0 ? t + (int64_t)m : t);
}

/* THE CELL MAP.  The siever walks i in [-I/2, I/2), j in [1, J) and takes
 * (a,b) = i*u + j*v.  A relation is a CLASS {(a,b), (-a,-b)}: the two differ
 * only by the sign convention b > 0, and F(-a,-b) = (-1)^deg F(a,b) has the
 * same prime factorisation.  So a basis that comes back NEGATED is not a
 * failure -- it names the same relations.
 *
 * Gauss reduction is canonical up to signs, so the image basis is one of
 * four: (+-M(u), +-M(v)).  Each gives
 *
 *      M(P(i,j))  =  eps * Q(sigma*i, j)        eps, sigma in {+1,-1}
 *
 * with the SAME j in every case, because negating v is absorbed by negating
 * the whole point.  Written out: v negated gives Q(i,j) = M(P(i,-j)) and
 * P(i,-j) = -P(-i,j), so the j-flip turns into a sign and an i-flip.
 *
 * THE j ROW INDEX IS THEREFORE NEVER PERMUTED, and i at worst reflects.  That
 * is what makes a shared survivor bitmap possible at all.  This verifies it on
 * actual cells rather than deducing it, and reports the (eps,sigma) mix. */
static void mirror(int64_t *a, int64_t *b, int recip)
{
    if (recip) { int64_t t = *a; *a = *b; *b = t; }   /* (a,b) -> (b,a)  */
    else       { *a = -*a; }                          /* (a,b) -> (-a,b) */
}

/* Find the (eps,sigma) that works at one probe cell, then verify it on a grid.
 * Returns 0 and sets eps/sig on success, -1 if NO (eps,sigma) describes the
 * pair -- which is the result that would kill the optimisation. */
static int cell_map(const qlat_t *L, const qlat_t *M_, int recip,
                    int logI, int J, int *eps, int *sig)
{
    const int64_t I2 = (int64_t)1 << (logI - 1);
    for (int e = 1; e >= -1; e -= 2)
        for (int s = 1; s >= -1; s -= 2) {
            int ok = 1;
            for (int t = 0; t < 64 && ok; t++) {
                /* a deterministic spread of cells, corners included */
                const int64_t i = (t < 4) ? (int64_t[]){-I2, -I2 + 1, 0, I2 - 1}[t]
                                          : ((int64_t)((t * 2654435761u) % (2 * I2)) - I2);
                const int64_t j = (t < 4) ? (int64_t[]){1, 1, J - 1, J - 1}[t]
                                          : (int64_t)(1 + (t * 40503u) % (J - 1));
                int64_t pa = i * L->a0 + j * L->b0, pb = i * L->a1 + j * L->b1;
                int64_t qa = s * i * M_->a0 + j * M_->b0;
                int64_t qb = s * i * M_->a1 + j * M_->b1;
                mirror(&pa, &pb, recip);
                if (pa != e * qa || pb != e * qb) ok = 0;
            }
            if (ok) { *eps = e; *sig = s; return 0; }
        }
    return -1;
}

int main(int argc, char **argv)
{
    poly_t P;
    char line[256];
    /* [symmetry][eps+1][sig+1] */
    long cnt[2][3][3];
    long bad[2] = {0,0}, npair = 0, nfix[2] = {0,0}, ndegen = 0;
    int ev, rc_, use[2];
    const int logI = argc > 2 ? atoi(argv[2]) : 13;
    const int J    = argc > 3 ? atoi(argv[3]) : 8192;
    /* CONTROL.  Pair each (q,rho) with (q,rho+1) instead of with its
     * symmetric image.  The lattice identity L(q,-rho) = mirror L(q,rho)
     * is pure algebra and holds for ANY rho, so what the main run actually
     * measures is that GAUSS REDUCTION COMMUTES WITH THE MIRROR -- not a
     * property of f.  Pairing with a lattice that is not the mirror is what
     * shows the test can tell the difference; it must fail on every pair. */
    const int control = argc > 4 && !strcmp(argv[4], "control");
    /* "pairs": one line per orbit pair, q rho rho' kind eps sigma, so a
     * measurement taken elsewhere can be joined to the cell map. */
    const int pairs = argc > 4 && !strcmp(argv[4], "pairs");
    /* "ij": read "q rho a b" and print the cell (i,j) that (a,b) came from,
     * so a relation that disagrees between a job and its mirror can be
     * located in the region the siever walked.  The whole point is the one
     * column i = -I/2, which has no partner under i -> -i. */
    const int ijmode = argc > 4 && !strcmp(argv[4], "ij");

    if (argc < 2) { fprintf(stderr, "usage: %s <job> [logI] [J] < qrho\n", argv[0]); return 2; }
    if (poly_load(argv[1], &P)) return 1;
    memset(cnt, 0, sizeof cnt);

    if (ijmode) {
        const int64_t I2 = (int64_t)1 << (logI - 1);
        long cand = 0, solved = 0, edge = 0, interior = 0;
        while (fgets(line, sizeof line, stdin)) {
            unsigned long long q, rho; long long a, b;
            qlat_t L; int64_t det;
            if (sscanf(line, "%llu %llu %lld %lld", &q, &rho, &a, &b) != 4) continue;
            qlat_build(&L, q, rho, P.skew);
            det = L.a0 * L.b1 - L.a1 * L.b0;
            if (!det) continue;
            cand++;
            /* Each line is one CANDIDATE root of this relation's q; a
             * symmetric f has several and only one can hold the cell.  And
             * (a,b) and (-a,-b) are the same relation -- the emitter
             * normalises b > 0 -- so both signs are tried. */
            for (int f = 1; f >= -1; f -= 2) {
                int64_t A = f * (int64_t)a, B = f * (int64_t)b;
                int64_t ni = A * L.b1 - B * L.b0, nj = B * L.a0 - A * L.a1;
                int64_t ia, ja;
                if (ni % det || nj % det) continue;
                ia = ni / det; ja = nj / det;
                if (ja < 1 || ja >= J || ia < -I2 || ia >= I2) continue;
                printf("%lld,%lld %llu %llu %lld %lld%s\n", a, b, q, rho,
                       (long long)ia, (long long)ja, ia == -I2 ? " EDGE" : "");
                solved++;
                if (ia == -I2) edge++; else interior++;
                break;
            }
        }
        fprintf(stderr, "  %ld candidates -> %ld cells: %ld on the edge column "
                        "i = -%lld, %ld interior\n",
                cand, solved, edge, (long long)I2, interior);
        return solved ? 0 : 1;
    }

    ev  = poly_is_even(&P);
    rc_ = poly_is_reciprocal(&P);
    if (pairs) { /* machine-readable only */ } else
    printf("%s   logI %d, J %d%s\n", argv[1], logI, J,
           control ? "   [CONTROL: paired with (q,rho+1), must fail]" : "");
    if (!pairs) printf("  degree %d, skew %.6f, even %s, reciprocal %s",
           P.deg, P.skew, ev ? "YES" : "no", rc_ ? "YES" : "no");
    if (!pairs && rc_ && P.skew != 1.0) printf("   [reciprocal but skew != 1: NOT applicable]");
    if (!pairs) printf("\n  orbit size: %d\n", (ev ? 2 : 1) * ((rc_ && P.skew == 1.0) ? 2 : 1));
    use[0] = ev;
    use[1] = rc_ && P.skew == 1.0;
    if (!use[0] && !use[1]) { if (!pairs) printf("  no symmetry to test\n"); return 0; }

    while (fgets(line, sizeof line, stdin)) {
        unsigned long long q, rho;
        qlat_t L, M_;
        if (sscanf(line, "%llu %llu", &q, &rho) != 2) continue;
        qlat_build(&L, q, rho, P.skew);
        npair++;
        if (qlat_degenerate(&L, P.skew, logI)) ndegen++;
        for (int s = 0; s < 2; s++) {
            uint64_t r2;
            int e, g;
            if (!use[s]) continue;
            r2 = s ? minv(rho, q) : (q - rho) % q;
            if (control) r2 = (rho + 1) % q;
            if (!r2 || r2 == rho) { nfix[s]++; continue; }
            qlat_build(&M_, q, r2, P.skew);
            if (cell_map(&L, &M_, s, logI, J, &e, &g)) {
                bad[s]++;
                if (pairs) printf("%llu %llu %llu %c 0 0\n",
                                  q, rho, (unsigned long long)r2, s ? 'r' : 'e');
            } else {
                cnt[s][e + 1][g + 1]++;
                if (pairs) printf("%llu %llu %llu %c %d %d\n",
                                  q, rho, (unsigned long long)r2,
                                  s ? 'r' : 'e', e, g);
            }
        }
    }
    if (pairs) return 0;
    printf("  %ld (q,rho) pairs   (%ld degenerate at this logI)\n", npair, ndegen);
    for (int s = 0; s < 2; s++) {
        long tot = bad[s];
        if (!use[s]) continue;
        for (int e = 0; e < 3; e++) for (int g = 0; g < 3; g++) tot += cnt[s][e][g];
        printf("  %s   %ld tested, %ld self-paired\n",
               s ? "rho -> 1/rho   [(a,b) -> (b,a)]"
                 : "rho -> -rho    [(a,b) -> (-a,b)]", tot, nfix[s]);
        for (int e = 2; e >= 0; e -= 2)
            for (int g = 2; g >= 0; g -= 2)
                if (cnt[s][e][g])
                    printf("      M(P(i,j)) = %sQ(%si, j)   %7ld  %5.1f%%\n",
                           e == 2 ? " " : "-", g == 2 ? " " : "-",
                           cnt[s][e][g], 100.0 * cnt[s][e][g] / (tot ? tot : 1));
        printf("      j row index permuted: never\n");
        printf("      NO (eps,sigma) describes the pair: %ld   <-- must be 0\n", bad[s]);
    }
    return 0;
}
