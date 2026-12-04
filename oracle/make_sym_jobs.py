#!/usr/bin/env python3
"""Build the symmetric-polynomial test cases Phase 6 needs.

NOTHING IN oracle/ IS SYMMETRIC.  All nine job files are GNFS degree 5 with
every coefficient non-zero, so the symmetric sieve path has no input to be
validated against.  This builds one job per symmetry class, from standard SNFS
families where the symmetry is a property of the family rather than of a search.

THREE FACTS CONSTRAIN THE CHOICE, each proved rather than assumed, and the
third is the one that decides how much the optimisation can ever be worth:

 1. BOTH SYMMETRIES FORCE EVEN DEGREE.  Even symmetry zeroes every odd-index
    coefficient, c_d among them when d is odd.  Reciprocal symmetry with d odd
    gives f(-1) = sum c_k (-1)^k = 0, because k and d-k always have opposite
    parity, so (x+1) | f and f is reducible.  Degree 5 -- every GNFS poly in
    oracle/ -- therefore CANNOT be symmetric.

 2. EVEN *AND* RECIPROCAL FORCES DEGREE DIVISIBLE BY 4.  The roots fall into
    orbits {r,-r,1/r,-1/r}; the only short orbits are {i,-i} and {1,-1}, whose
    polynomials x^2+1 and x^2-1 are factors.  So an irreducible one has 4 | d.

 3. THEREFORE THE ORBIT OF 4 IS UNAVAILABLE IN THE MIDDLE OF THE SNFS RANGE.
    Degree is chosen to balance the two norms, which ties it to the difficulty:
    degree 4 is used around SNFS 60-100, 5 and 6 through the 100-230 band, 8
    only above ~300.  4 | d leaves degree 4 and degree 8 -- the two ends.
    Everything between gets orbit 2 at best, whatever its polynomial looks like.

SIZING.  For g(x) = x - 2^m the two norms at a cell are roughly

      algebraic   |c_d| * S^d / q        rational   2^m * S
      S = sqrt(q * I * J)                (skew ~ 1 for all of these)

so balancing them fixes m = (d-1)*log2(S) - log2(q) once the sieve geometry is
chosen.  An unbalanced pair is not merely slower, it yields nothing: at the
first attempt here, degree 8 at SNFS-140 put 170 bits on the algebraic side
against 82 on the rational and would have produced no relations at all.
"""
import math

# ---------------------------------------------------------------- helpers
def trial_strip(n, bound=3000000):
    fs, d = [], 2
    while d < bound and d * d <= n:
        while n % d == 0: fs.append(d); n //= d
        d += 1 if d == 2 else 2
    return n, fs

def is_prp(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(s-1):
            x = x * x % n
            if x == n-1: break
        else: return False
    return True

def horner(c, x):
    acc = 0
    for k in range(len(c)-1, -1, -1): acc = acc * x + c[k]
    return acc

def is_even_poly(c):  return all(c[k] == 0 for k in range(1, len(c), 2))
def is_recip(c):      return all(c[k] == c[len(c)-1-k] for k in range(len(c)))

# ---------------------------------------------------------------- families
# value(m) must equal f(2^m) EXACTLY; the assert below checks it.
FAMILIES = [
 dict(tag="sym4e",  c=[1,0,0,0,2],        sym="even",
      value=lambda m: 2**(4*m+1) + 1,
      src="f = 2x^4+1 (reverse x^4+2 is Eisenstein at 2), n | 2^(4m+1)+1"),
 dict(tag="sym4r",  c=[1,1,1,1,1],        sym="reciprocal",
      value=lambda m: (2**(5*m) - 1)//(2**m - 1),
      src="f = Phi_5, n | (2^(5m)-1)/(2^m-1)"),
 dict(tag="sym4er", c=[1,0,-1,0,1],       sym="even+reciprocal",
      value=lambda m: 2**(4*m) - 2**(2*m) + 1,
      src="f = Phi_12, n | 2^(4m)-2^(2m)+1 (primitive part of 2^(6m)+1)"),
 dict(tag="sym6e",  c=[1,0,0,0,0,0,2],    sym="even",
      value=lambda m: 2**(6*m+1) + 1,
      src="f = 2x^6+1, n | 2^(6m+1)+1"),
 dict(tag="sym6r",  c=[1,1,1,1,1,1,1],    sym="reciprocal",
      value=lambda m: (2**(7*m) - 1)//(2**m - 1),
      src="f = Phi_7, n | (2^(7m)-1)/(2^m-1)"),
 dict(tag="sym8er", c=[1,0,0,0,-1,0,0,0,1], sym="even+reciprocal",
      value=lambda m: 2**(8*m) - 2**(4*m) + 1,
      src="f = Phi_24, n | 2^(8m)-2^(4m)+1 (primitive part of 2^(12m)+1)"),
]

# One sieve geometry per degree, with the factor-base and large-prime bounds
# that suit the balanced norm T it produces.  logI/J match c143's, which is the
# geometry the rest of this tree is tuned and gated at.
GEOM = {
 4: dict(logI=13, J=8192, q=2000000,  lim=4000000,   lpb=26, mfb=52),
 6: dict(logI=13, J=8192, q=20000000, lim=40000000,  lpb=29, mfb=58),
 8: dict(logI=13, J=8192, q=60000000, lim=120000000, lpb=32, mfb=96),
}

print("%-8s %-16s %3s %7s %6s %7s %7s" %
      ("tag", "symmetry", "deg", "m", "digits", "bits alg", "bits rat"))
out = []
for F in FAMILIES:
    c, d = F["c"], len(F["c"]) - 1
    G = GEOM[d]
    lgq = math.log2(G["q"])
    lgS = (lgq + G["logI"] + math.log2(G["J"])) / 2.0
    m = int(round((d - 1) * lgS - lgq))
    N = F["value"](m)

    assert horner(c, 2**m) == N, (F["tag"], "f(2^m) != N -- family is wrong")
    assert is_even_poly(c) == ("even" in F["sym"]), F["tag"]
    assert is_recip(c)     == ("reciprocal" in F["sym"]), F["tag"]
    if is_recip(c):  assert d % 2 == 0, "reciprocal of odd degree is reducible"
    if is_even_poly(c) and is_recip(c):
        assert d % 4 == 0, "even+reciprocal needs 4 | degree"

    n, small = trial_strip(N)
    assert horner(c, 2**m) % n == 0, (F["tag"], "no common root mod n")
    skew = 1.0 if is_recip(c) else (abs(c[0]) / abs(c[d])) ** (1.0 / d)
    bits_alg = math.log2(abs(c[d])) + d * lgS - lgq
    bits_rat = m + lgS
    orbit = (2 if is_even_poly(c) else 1) * (2 if is_recip(c) else 1)

    print("%-8s %-16s %3d %7d %6d %7.1f %7.1f%s" %
          (F["tag"], F["sym"], d, m, len(str(N)), bits_alg, bits_rat,
           "   <- orbit 4" if orbit == 4 else ""))

    L = ["# Phase 6 symmetric test case: %s" % F["tag"],
         "# symmetry: %s   ->   special-q orbit of %d" % (F["sym"], orbit),
         "# %s,  g = x - 2^%d" % (F["src"], m),
         "#",
         "# THE SYMMETRY IS EXACT IN THE INTEGER COEFFICIENTS, and that is the",
         "# only place it may be read from: poly_t.c[] is a double and a",
         "# reciprocal test on it can call two different integers equal.",
         "#",
         "# Balanced for logI %d, J %d, special-q near %d: ~%.0f bits on each"
             % (G["logI"], G["J"], G["q"], (bits_alg + bits_rat) / 2),
         "# side after dividing out q.  THE SPECIAL-Q MUST BE ON SIDE 1 for the",
         "# symmetry to be usable at all -- see PHASE6_REPORT.md.",
         "#",
         "# Generated by oracle/make_sym_jobs.py.  Do not hand-edit.",
         "n: %d" % n,
         "skew: %.6f" % skew]
    L += ["c%d: %d" % (k, c[k]) for k in range(d + 1)]
    L += ["Y0: %d" % (-(2**m)), "Y1: 1", ""]
    L += ["rlim: %d" % G["lim"], "alim: %d" % G["lim"],
          "lpbr: %d" % G["lpb"], "lpba: %d" % G["lpb"],
          "mfbr: %d" % G["mfb"], "mfba: %d" % G["mfb"],
          "rlambda: 2.5", "alambda: 2.5", ""]
    def emit(tag, y0, y1, extra):
        H = list(L)
        H[0] = "# Phase 6 symmetric test case: %s" % tag
        H = H[:3] + extra + H[3:]
        H += ["n: %d" % n, "skew: %.6f" % skew]
        H += ["c%d: %d" % (k, c[k]) for k in range(d + 1)]
        H += ["Y0: %d" % y0, "Y1: %d" % y1, ""]
        H += ["rlim: %d" % G["lim"], "alim: %d" % G["lim"],
              "lpbr: %d" % G["lpb"], "lpba: %d" % G["lpb"],
              "mfbr: %d" % G["mfb"], "mfba: %d" % G["mfb"],
              "rlambda: 2.5", "alambda: 2.5", ""]
        pp = "oracle/sym/%s.job" % tag
        open(pp, "w").write("\n".join(H))
        return pp

    # Cut the base file's own n:/skew:/c:/Y: block off L -- emit() rebuilds it.
    L = L[:L.index("n: %d" % n)]
    paths = [emit(F["tag"], -(2**m), 1, [])]

    # THE MIRROR JOBS.  The symmetry is an involution on (a,b), and applying it
    # to the LINEAR polynomial turns the job into another valid job for the same
    # n -- f is unchanged, because f is what is symmetric.  So the relation set
    # of the mirror job at the image special-q must be, EXACTLY, the mirror of
    # the base job's relation set at the original special-q.  That is an
    # end-to-end identity the existing siever can be asked for directly, with no
    # prototype and no new output: sieve both, map one, compare.
    MIR = ["# MIRROR of %s under (a,b) -> (-a,b): Y1 negated, so" % F["tag"],
           "# G'(a,b) = G(-a,b).  f is EVEN, hence unchanged.  Sieve this at",
           "# (q, -rho) and the base job at (q, rho): the two relation sets",
           "# must correspond exactly under a -> -a.",
           "#"]
    MIR_R = ["# MIRROR of %s under (a,b) -> (b,a): Y0 and Y1 swapped, so" % F["tag"],
             "# G'(b,a) = G(a,b).  f is RECIPROCAL, hence unchanged.  Sieve this",
             "# at (q, 1/rho) and the base job at (q, rho): the two relation sets",
             "# must correspond exactly under (a,b) -> (b,a), renormalised to b > 0.",
             "#"]
    if is_even_poly(c):
        paths.append(emit(F["tag"] + "-me", -(2**m), -1, MIR))
    if is_recip(c):
        paths.append(emit(F["tag"] + "-mr", 1, -(2**m), MIR_R))
    out.append((paths[0], G, n, small, paths[1:]))

print()
for path, G, n, small, mirrors in out:
    print("%-26s q near %-10d  n %d digits, stripped %s"
          % (path, G["q"], len(str(n)), small or "nothing"))
    for mp in mirrors: print("    mirror: %s" % mp)
