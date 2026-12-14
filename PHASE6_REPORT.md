# Phase 6, interim report: symmetric algebraic polynomials

Status 2026-12-04. **Items 1 and 3 are done. Item 3 confirms the mechanism
exactly and finds one bounded edge effect; item 1 has been RE-MEASURED on
three cards and its first answer was wrong -- the gain is ~24% at k=2 and ~36%
at k=4, not 7.4%/11.1%.** No product code has been changed. Measurements on a
T4 (sm_75), an A100 (sm_80) and an H200 (sm_90) on Turing, with every core
probed first (section 1, error 2), jobs `oracle/input.job` (c183, GNFS, logI
15, 288 q) and `oracle/c143.job` (logI 13, 900 q).

---

## 1. The gain, measured rather than assumed

The optimisation sieves the symmetric side **once per special-q orbit** and the
linear side **k times**, where k is the orbit size. Everything else -- trial
division, classify, cofactorisation, and the host's per-survivor work -- is per
special-q and does **not** shrink: an orbit of k genuinely produces k times the
relations. So

    saving  =  (k-1) * A  /  (k * W)

with `A` the algebraic side's sieve cost and `W` the whole wall clock per q.

**THE FIRST VERSION OF THIS SECTION PRICED IT AT 7.4% AND WAS WRONG TWICE
OVER.** Both errors were in the rig, not in the siever, and the second one
took two tries to find.

### Error 1: a per-q stage time is not a share of wall when two q overlap

`--q-pipeline` is on by default and puts two special-q in flight, so a q's
device stage times include the card being shared with the other q. The band
summary says so in its own words -- *only wall clock per q is additive*. On the
H200 the error hid, because there the sieve looked like a tenth of wall and the
overshoot stayed under 100%. On a T4 it went over and became visible:

    A 209.5 + R 137.6 = sieve 347.2 ms/q   against   wall 279.5 ms/q
    -> "the sieve is 124% of wall"

**Measuring on a slow card paid for itself in the instrument before it paid in
the result.** Every number below is taken with `--no-q-pipeline`, where the
stages really are additive, and the shipped-default wall is reported beside it.

### Error 2: Slurm pinned every job to one core, and on the H200 node that
### core is 7.9x slower than the other 63

The H200 band reported **81.4 ms/q of `host: unaccounted`** inside the
TD+classify bracket -- 76% of its wall -- which the T4 and A100 did not have at
all on identical work. The obvious reading, and the one this report carried for
one commit, was that the project's fastest card had a host-side performance
defect.

It did not. On Turing, Slurm narrows only the **affinity mask**: the cgroup
cpuset is the whole node (`0-63`), and the mask is a **single CPU, the
highest-numbered one**, whatever `--cpus-per-task` says. `taskset` walks off
it, and that is what exposed this:

| h200-4u-0-1, dependent add chain | cpu 0 | 1 | 8 | 16 | 32 | 48 | **63** |
|---|---|---|---|---|---|---|---|
| 300M iterations | 79.0 | 74.2 | 81.0 | 74.1 | 75.2 | 81.3 | **595.1 ms** |

**Exactly one bad core in 64, and it is the one Slurm hands out.** Probing all
cores on each node: the T4 spans 101.5-116.1 ms and the A100 144.5-174.1,
both uniform; the H200 spans **73.9 to 581.1**, with cpu 63 the sole outlier at
7.9x. So the H200 node has the **fastest** CPUs of the three and was being
measured on its only slow one. `scaling_cur_freq` reported 3.9 GHz for that
core throughout, so the frequency counter is no help.

Re-running the identical band with the cores probed and cpu 63 excluded:

| H200, c183, 288 q | on cpu 63 | on good cores |
|---|---|---|
| wall clock per q | 106.46 ms | **21.34 ms** |
| `host: unaccounted` | +81.382 | **-1.284** |
| first-q reconstruction gate | 217.9 ms | 26.2 ms |

**Five times faster, and the anomaly is gone rather than reduced.** The T4 and
A100 reruns moved by less than 0.4% -- they were never affected, because their
nodes have no bad core.

### The gain

`--no-q-pipeline`, where `A + R = sieve <= wall`, all three cards with cores
probed:

| | A (side 1) | R (side 0) | sieve | wall | sieve/wall | A/(A+R) | **k=2** | **k=4** |
|---|---|---|---|---|---|---|---|---|
| **c183, logI 15, 288 q** | | | | | | | | |
| T4 (sm_75) | 153.336 | 107.657 | 260.99 | 285.14 | 91.5% | 58.8% | **26.9%** | **40.3%** |
| A100 (sm_80) | 22.983 | 13.756 | 36.74 | 46.91 | 78.3% | 62.6% | **24.5%** | **36.8%** |
| H200 (sm_90) | 14.206 | 8.243 | 22.45 | 29.68 | 75.6% | 63.3% | **23.9%** | **35.9%** |
| **c143, logI 13, 900 q** | | | | | | | | |
| T4 | 8.373 | 5.294 | 13.67 | 16.70 | 81.9% | 61.3% | **25.1%** | **37.6%** |
| A100 | 3.964 | 2.464 | 6.43 | 8.50 | 75.6% | 61.7% | **23.3%** | **35.0%** |
| H200 | 2.480 | 1.548 | 4.03 | 5.44 | 74.1% | 61.6% | **22.8%** | **34.2%** |

**All six measurements agree: k=2 is worth 22.8-26.9% of wall and k=4 is worth
34.2-40.3%, across a 13x range of wall clock per q** (21.34 ms on the H200 to
279.43 on the T4, shipped defaults). The saving is essentially
hardware-independent, because `A/(A+R)` sits at 59-63% and `sieve/wall` at
74-92% on every card.

Priced instead against each card's **shipped-default** wall -- the wall a user
actually gets, where `--q-pipeline` hides some of the sieve behind other work
-- the same removed work is worth 27.4% / 32.6% / 33.3% at k=2 on c183. The
true figure is between the two models; both are far above 7.4%.

**The plan's `A ~ R` guess was right, and its implicit assumption that the
sieve dominates the q was right too.** The sieve is three quarters of wall or
more on every card measured. It was only ever the rig that said otherwise.

### The optimistic branch is still refuted

The plan allowed that "if the linear side is checked only at the symmetric
side's survivors it approaches `(k-1)/k`". **This tree already does that and it
does not approach anything of the sort.** `--fill-gate` and `--norm-gate` are
both on by default and side 0 is still 37-41% of the sieve on every card
measured. Pricing the gates by turning them off:

| c183, side 0 | transform | fill | apply | total |
|---|---|---|---|---|
| gates on | 0.884 | 7.135 | 4.350 | **12.369 ms/q** |
| `--no-fill-gate --no-norm-gate` | 1.520 | 8.143 | 6.643 | **16.306 ms/q** |

**Apply falls 34%; fill falls only 12%.** `--norm-gate` really does skip the
norm computation, but the fill gate suppresses the record *store* and not the
lattice *walk*, and the walk is what fill costs. Side 0 has 3,953,784 bucketed
factor-base entries against side 1's 7,601,776 -- about half -- and that ratio,
not the survivor count, is what sets its price. A gate on survivors cannot make
it cheap, so `A + kR` stays far from `A`.

---

## 2. Structural findings

**The special-q is already on the algebraic side by default.** `cfg.sq_side =
1` (`bench_main.cu:1968`), and `--sq-side 1 = algebraic` is documented at
`:167`. The idea needs the symmetric side to carry the q, and it already does;
no change is needed there, and c143's own band passes `--sq-side 1` explicitly.

**Side 0 is gated twice, and the banner says so**: `--fill-gate: side 0 stores
fill records only under side 1's survivors` and `--norm-gate: side 0's apply
computes the log norm only under side 1's survivors`. Both consume
`S1.survbits` — side 1's survivor bitmap **in (i,j) coordinates**, which is
exactly the object the symmetry idea wants to compute once and reuse across the
orbit. That is a genuine structural fit: if the mirrored basis really does
leave the (i,j) grid identical, the same `survbits` gates all k linear-side
variants with no new data structure.

**Per-side timings already exist** — `ts1[]`/`ts0[]`, reported under
`--verbose-q` at `pipeline.cuh:6165`. No instrumentation had to be added for
item 1.

---

## 3. The detection rule, from integer coefficients only

`poly_t` stores each algebraic coefficient twice: `c[k]` as a `double` and
`cs[k]` as the **exact decimal text**. The comment at `bench.h:257` says why —
c0 is 147 bits on c183 and a double carries 53.

**Detecting symmetry from `c[]` would be a bug, not a shortcut.** Two
coefficients that differ beyond the 53rd bit compare equal as doubles, so a
reciprocal test on `c[]` can report symmetry that the integers do not have —
and the consequence is a wrong relation set, not a failed check. The
constraint "detect symmetry from integer coefficients only" is load-bearing in
this tree specifically.

Two symmetries, both exact on the decimal text:

- **Even** — every odd-index coefficient is zero. Then
  `F(-a,b) = Σ c_k (-a)^k b^(d-k) = F(a,b)` exactly, for either parity of d.
  Roots pair as `{r, -r}`. No condition on the skew: the sieve region is
  symmetric in `a` whatever the skew is.
- **Reciprocal** — `c_k == c_{d-k}` for all k. Then `F(b,a) = F(a,b)`, and
  roots pair as `{r, 1/r}`. **Requires skew 1**, because the swap
  `(a,b) -> (b,a)` only maps the sieve region onto itself when the two axes are
  scaled alike. That is natural rather than restrictive — a reciprocal
  polynomial's roots come in pairs `r, 1/r`, so its optimal skew is 1 — but it
  is a separate applicability condition and not part of the detection.

Both together (e.g. `x^8 + 1`) give the orbit of 4.

**The anti-reciprocal case `c_k == -c_{d-k}` must be rejected, not handled.**
It forces `f(1) = -f(1)`, so `f(1) = 0`, so `(x-1) | f` and the polynomial is
reducible — it cannot be an NFS algebraic polynomial. Accepting it would mean
the detector only ever fires on an input the rest of the tree would refuse.

**A `strcmp` reciprocal test would be wrong.** `parse_exact_integer`
(`poly.c`) copies the token **verbatim**: it validates an optional sign
followed by digits and does no normalisation, so `"+16380"`, `"16380"` and
`"0016380"` are one integer and three strings, and `"-0"` is zero. The tree
already has the right shape to copy — `exact_decimal_is_zero` (`poly.c:239`)
skips an optional sign and then leading zeros — and the even test can use it
directly. The reciprocal test needs the comparison sibling, which does not yet
exist:

```c
/* a == b as INTEGERS, on the verbatim decimal text poly_load stores.
 * parse_exact_integer copies the token as written, so "+16380", "16380"
 * and "0016380" are the same number and three different strings, and
 * "-0" is zero. Never strcmp these. */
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
```

`BENCH_MAX_DEGREE` is already 8, and `bench.h:16` records that "octic SNFS
polynomials are valid and occur in the local job corpus" — so the k=4 case is
representable today.

**The switch**, matching gpusieve's `-nosym` and this tree's own conventions:
`--sym` / `--no-sym` with an auto default, exactly the `-1 = auto` pattern
`cfg.fill_gate` already uses (`bench_main.cu:1932`). The banner should name
which symmetry was detected and the orbit sizes, the way the gate lines do.

---

## 4. Obstacles, named

1. ~~**No symmetric polynomial exists in `oracle/`.**~~ **CLOSED by section
   6**, and the reason none existed turns out to be a theorem: degree 5 cannot
   be symmetric. Six jobs now exist in `oracle/sym/`, and no factor base has to
   be shipped with them -- pipeline mode generates it at startup.
2. **The fill gate's limit is now a measured fact, not a worry.** Side 0 cannot
   be made cheap by gating, so the design must assume `A + kR` with R at ~44%
   of the sieve.
3. ~~**Unverified and central**~~ **CLOSED by sections 7-9**, with one
   correction: the grid is identical except for the column `i = -I/2`, which
   has no partner because the sieved `i` range is `[-I/2, I/2)`. Measured, not
   argued: every `sigma = +1` orbit pair agrees exactly, every `sigma = -1`
   pair differs by about one column's worth of survivors.
4. **The special-q must be on the symmetric side.** New, and section 10 has
   it in full: with `q` on side 0 there is no orbit at all, because the linear
   polynomial has one root mod `q` and the image of that root is not a root.
   Measured to cost nothing on a balanced symmetric job -- but it is a hard
   applicability condition, not a preference.
5. **Orbit 4 is unreachable through the middle of the SNFS range**, section 6
   fact 3. The k=4 case (~37% of wall) needs degree 4 or 8, i.e. SNFS
   difficulty under ~100 or over ~300; the middle of the range gets k=2
   (~25%).
6. Still untouched: holding the symmetric side's survivor bitmap across k
   linear passes at large I; and the interaction with duplicate removal,
   checkpointing and output order.

---

## 5. Where this leaves the decision

The optimisation is worth **about 24% of wall at k=2 and 36% at k=4**, and all
six measurements -- three cards, two jobs, a 13x range of wall clock per q --
agree inside 4 points. It is against an implementation that touches the
special-q lattice, the sieve's two-sided structure, and the survivor mapping:
the areas the merge has just finished moving.

**The recommendation this section used to carry has been carried out, and it
reversed the recommendation.** It said to repeat the split on a slow card, and
that if the sieve's share of wall roughly doubled there the work was worth
scheduling. It went from an apparent 10% to a measured 74-92% on every card
including the H200 -- and the reason was never the hardware. It was two rig
errors: per-q stage times summed across an overlapping pipeline, and Slurm
pinning the job to the one slow core in 64 on the H200 node.

So the idea is **not** smaller than it looks. It was measured once, through a
rig that answered the question wrongly in two independent ways.

---

## 6. The test case, built

`oracle/make_sym_jobs.py` writes fourteen job files into `oracle/sym/`: six
symmetric SNFS jobs, one per symmetry class at two or three degrees, plus the
mirror jobs of section 8. **All fourteen load, `poly_check_n` included** --
checked by running the real `poly_load` on every one, not by reading them.

| job | f | symmetry | deg | skew | n | orbit |
|---|---|---|---|---|---|---|
| `sym4e`   | `2x^4 + 1` | even | 4 | 0.840896 | 59 digits | 2 |
| `sym4r`   | `Phi_5` | reciprocal | 4 | 1 | 48 digits | 2 |
| `sym4er`  | `Phi_12 = x^4 - x^2 + 1` | **both** | 4 | 1 | 45 digits | **4** |
| `sym6e`   | `2x^6 + 1` | even | 6 | 0.890899 | 178 digits | 2 |
| `sym6r`   | `Phi_7` | reciprocal | 6 | 1 | 181 digits | 2 |
| `sym8er`  | `Phi_24 = x^8 - x^4 + 1` | **both** | 8 | 1 | 364 digits | **4** |

Each is `g(x) = x - 2^m`, so each is a standard SNFS job for a factor of
`2^k +- 1` or a cyclotomic part of one: **the symmetry is a property of the
family, not the output of a polynomial search.** The degree-6 pair lands at
SNFS-183, alongside `oracle/input.job`'s c183.

### Three facts fix what is buildable, and the third sets the ceiling

1. **Both symmetries force even degree.** Even symmetry zeroes every odd-index
   coefficient, `c_d` among them when `d` is odd. Reciprocal symmetry with `d`
   odd gives `f(-1) = sum c_k (-1)^k = 0`, because `k` and `d-k` always have
   opposite parity -- so `(x+1) | f` and `f` is reducible. **Degree 5 cannot be
   symmetric at all**, which is why none of `oracle/`'s nine jobs is and why
   looking harder would not have found one.
2. **Even *and* reciprocal forces `4 | d`.** Roots fall into orbits
   `{r,-r,1/r,-1/r}`; the only short orbits are `{i,-i}` and `{1,-1}`, whose
   polynomials `x^2+1` and `x^2-1` would then be factors. Degree 6 even-and-
   reciprocal is always divisible by `x^2+1` -- substituting `y = x + 1/x`
   turns `x^6 + ax^4 + ax^2 + 1` into `y(y^2 + a - 3)`.
3. **So the orbit of 4 is unavailable through the middle of the SNFS range.**
   Degree is chosen to balance the two norms, which ties it to the difficulty:
   degree 4 around SNFS 60-100, 5 and 6 through 100-230, 8 only above ~300.
   `4 | d` leaves degree 4 and degree 8, the two ends. **Everything between
   gets orbit 2 at best**, so section 1's k=4 figure of ~37% is not available
   where most SNFS work happens. The k=2 figure of ~25% is.

A fourth fact falls out of the families: **a symmetric SNFS polynomial has
tiny coefficients by construction.** The symmetry comes from the exponent
being an exact multiple of the degree, and that is precisely the case where no
leftover power of the base attaches to the leading or trailing coefficient. So
a symmetric job's algebraic norm is `S^d` with no coefficient boost, and the
balance condition then pins `m`, hence the difficulty, for each degree.

### Sizing is not cosmetic, and the first attempt got it wrong

For `g(x) = x - 2^m` the two norms at a cell are about `|c_d| S^d / q` and
`2^m S`, with `S = sqrt(q I J)`, so balancing fixes
`m = (d-1) log2 S - log2 q` once the geometry is chosen. The first version of
this generator ignored that and sized every family to SNFS-140: **degree 8 then
carried 170 bits on the algebraic side against 82 on the rational**, a job that
would have yielded nothing at any bound, and a test case that could only have
proved the comparison script works. Each job now carries the geometry it was
balanced for in its own header.

**The degree-4 bounds then had to be measured, not derived.** Sized for
balance but given c143's `lim`/`lpb`/`lambda`, the 60-digit jobs have a
survivor rate of 2.7e-2 against c183's 4e-6 -- four orders of magnitude -- and
the band died with `314496 candidates exceeds the 131072-slot cofactor queue`.
That is the parameters, not the code: an allowance copied from a job ten times
the size. The working bounds come from a sweep.

---

## 7. The claim everything rests on, verified exactly

Section 4 listed as "unverified and central" that the mirrored reduced basis
leaves the (i,j) grid intact, so one survivor bitmap serves a whole orbit. It
splits into a theorem and a measurement.

**The theorem.** `L(q,rho)` is `{(a,b) : a = rho b mod q}`, so
`L(q,-rho)` is its image under `(a,b) -> (-a,b)` and `L(q,1/rho)` its image
under `(a,b) -> (b,a)` -- for ANY `rho`, with no reference to `f`. The
polynomial's only job is to make the image `rho'` **a root as well**, so that
the image lattice is a special-q the band would otherwise have sieved
separately. Checked numerically over 23,440 `(q,rho)` pairs: `sym6e`'s root
sets are closed under `rho -> -rho` at all 875 q and under `rho -> 1/rho` at
none; `sym6r`'s the other way round; `sym8er`'s under both.

**The measurement** is therefore about `qlat_build`, not about `f`: Gauss
reduction is canonical only up to signs and a swap, and the siever walks
`j >= 1`, half a plane. `bench/symcheck.c` builds both bases and checks on
actual cells that

    M(P(i,j)) = eps * Q(sigma*i, j)        eps, sigma in {+1,-1}

where `P`, `Q` are the two cell-to-`(a,b)` maps. A negated basis is not a
failure: `(a,b)` and `(-a,-b)` are the same relation, and `b > 0` is a
convention the emitter applies (`pipeline.cuh` negates both when `b < 0`).
Negating `v` is absorbed by negating the whole point, so **`j` is never
permuted and `i` at worst reflects**.

Over all six jobs, 23,440 `(q,rho)` pairs, **31,016 orbit-pair tests, every
one described by some `(eps,sigma)`, zero failures, `j` never permuted.** The
four sign classes all occur; the even map lands on `-Q(i,j)` about 68% of the
time and the reciprocal map spreads near-uniformly.

**Control:** pairing each `(q,rho)` with `(q,rho+1)` instead of its image
fails on **all 31,016** -- the same tests, every one failing. The measurement
and its control are the same size, which is what makes "zero failures" mean
something.

---

## 8. End to end: the siever as its own oracle

A prototype needs something to be right about. There is a way to ask the
shipping siever for the whole identity with no product change at all.

The symmetry is an involution on `(a,b)` that **fixes `f`** -- `f` is what is
symmetric. Applying it to the LINEAR polynomial gives another valid job for the
same `n`: negate `Y1` for the even map, swap `Y0` and `Y1` for the reciprocal
one. `poly_check_n` passes on all of them. Then

    relation (a,b) of the base job at (q,rho)
  = relation M(a,b) of the mirror job at (q,rho')

is a bijection, and **both factorisations cross unchanged** -- the algebraic
one because `F(M(a,b)) = F(a,b)` exactly, the rational one because
`G'(M(a,b)) = G(a,b)` by construction. So the comparison is the whole relation
line, not a count. `oracle/sym/symrels.py` does it as a set comparison.

**Result, 24 special-q each, H200:**

| | relations | only in mapped base | only in mirror |
|---|---|---|---|
| `sym6e` under `(a,b) -> (-a,b)` | 4158 | **0** | **0** |
| `sym6r` under `(a,b) -> (b,a)` | 3939 | **0** | **0** |
| `sym4er` under `(a,b) -> (-a,b)` | 1,349,909 | 28 | 22 |
| `sym4er` under `(a,b) -> (b,a)` | 1,349,909 | 64 | 47 |

Every relation, with both factorisations, in both directions -- and at degree
6 that is literally every one.

**The orbit-4 job is the interesting row, because it does not come back zero,
and the 161 exceptions are all the same thing.** `sym4er` is even AND
reciprocal, so both involutions apply to one job, and at 60 digits it yields
56,000 relations per special-q rather than 170. Each disagreement was located
in the q-lattice it came from -- the relation line does not carry its
special-q, but the special-q divides the norm on the sq side, so it is the one
factor also present in the band's q list:

| | relations | located | on `i = -I/2` | interior |
|---|---|---|---|---|
| `e` map, base-only | 28 | 28 | **28** | **0** |
| `e` map, mirror-only | 22 | 22 | **22** | **0** |
| `r` map, base-only | 64 | 64 | **64** | **0** |
| `r` map, mirror-only | 47 | 47 | **47** | **0** |
| **control:** agreeing relations | 400 | 400 | **0** | **400** |

**All 161 are on the single column `i = -4096`, and none of the 400 agreeing
relations is.** That is section 9's unpaired column, now observed in relations
rather than inferred from survivor counts. 0.012% of the band, and the control
is what makes the claim mean something: if agreeing relations also sat on that
column the location would prove nothing.

A by-product worth stating: each relation was offered all four roots of its q
and exactly one held the cell -- 112 candidates for 28 relations, 256 for 64 --
which is the orbit size 4 confirmed from the relation side.

---

## 9. The one discrepancy, and it is a single column

Relations match exactly; **survivors do not, quite.** Joining the per-q side-1
survivor counts on the image `(q,rho')` rather than on position -- the first
attempt compared by line number and the siever orders by `(q,rho)`, so an image
list is not sorted and the comparison was meaningless -- orbit partners differ
by tens of survivors in 1.4 million.

The cause is predictable from section 7 and was predicted before being
measured. The region is `i in [-I/2, I/2)`, which is **not symmetric**: under
`i -> -i` the column `i = -I/2` maps to `+I/2`, outside. So a `sigma = -1` pair
has one unmatched column each way, and a `sigma = +1` pair has none.

| | pairs | differ | `\|diff\|` |
|---|---|---|---|
| `sym6e`, `sigma = +1` | 9 | **0** | -- |
| `sym6e`, `sigma = -1` | 3 | **3** | 2, 18, 26 |
| `sym6r`, `sigma = +1` | 5 | **0** | -- |
| `sym6r`, `sigma = -1` | 7 | **7** | 16, 17, 20, 23, 28, 38, 40 |

**Every `sigma = +1` pair agrees exactly over ~1.4M survivors; every
`sigma = -1` pair differs.** At a 2.0% survivor rate one column of `J = 8191`
cells holds ~165 survivors, and two independently drawn columns differ by
`~sqrt(2*165) = 18` -- which is where the measured differences sit.

So the survivor sets are identical **cell for cell**, and the exception is one
column in 8192. It is cheap to handle: sieve `i in (-I/2, I/2)` and lose
`1/8192` of the area, or treat that column separately.

**What it costs in RELATIONS is now measured, and it is not zero.** At degree 6
it cost none -- 170 relations per q over 8192 columns means the column is
usually empty. At degree 4, where a q yields 56,000, section 8 finds 161
relations on it across two involutions, and **every single one is on that
column and nowhere else**. So the cost scales with relation density, it is
confined to exactly one column, and **an implementation that ignores it
silently drops relations on one column of every `sigma = -1` orbit partner.**
It is not a correctness obstacle; it is a thing that must be written down in
the implementation, not discovered later from a relation deficit.

---

## 10. The special-q side: a constraint, and here not a cost

**The optimisation requires the special-q on the symmetric side.** With `q` on
side 0 the lattice is `L(q, -Y0/Y1)`, the rational polynomial is linear and has
exactly one root mod `q`, and the image `-rho` is not it -- so there is no
orbit at all. This matters because `bench_main`'s own help says an SNFS job
with tiny algebraic coefficients puts the difficulty, and the `q`, on the
rational side, and section 6 shows symmetric SNFS polynomials always have tiny
coefficients.

Measured on `sym6e`, 24 q each, same geometry:

| | relations | wall/q | relations per ms |
|---|---|---|---|
| `--sq-side 1` (algebraic, symmetric) | 4158 | 34.11 ms | **5.08** |
| `--sq-side 0` (rational) | 2946 | 31.77 ms | 3.86 |

**The algebraic side is 32% more productive here, so the constraint costs
nothing on a balanced symmetric job** -- the imbalance the help text warns
about is a property of a badly-sized SNFS job, and section 6's balance
condition removes it by construction.

**Do not quote this as a measurement.** It is 24 special-q, and the cofactor
queue never flushes mid-band -- 7.5 ms of the 34 is the final flush. This
file's section 1 already insists that a queued stage not be priced from a short
band. The direction is clear; the number is not.

---

## 11. What was built, and how to re-run it

**Section 13 supersedes the first line of this section**: the shared-sieve
path is now built, and `bench.h`, `bench_main.cu`, `pipeline.cuh`,
`fbgen.c` and the new `bench/sym.c` are changed. Everything is still
uncommitted. What follows is the evidence rig that was built *before* the
product changed, and it still runs as written.

| file | what it is |
|---|---|
| `oracle/make_sym_jobs.py` | generates the fourteen job files, with the degree and balance asserts |
| `oracle/sym/*.job` | six symmetric jobs and their mirrors |
| `oracle/sym/symroots.py` | roots of `f` mod `q`, as `--qlist` lines |
| `oracle/sym/mkqlists.py` | matched base and image `--qlist` files for an orbit |
| `oracle/sym/symrels.py` | the relation-set identity of section 8, as a set comparison |
| `oracle/sym/locate.py` | a relation line -> its `(q,rho)` candidates, from its own factors |
| `bench/symcheck.c` | the cell-map test of section 7, and the `ij` cell locator of section 8 |

`symcheck` builds against the real `poly.c` and needs no GPU:

    cc -O2 -I. -o symcheck symcheck.c poly.c -lm
    ./symcheck ../oracle/sym/sym8er.job 13 8192 < pairs      # must report 0 failures
    ./symcheck ../oracle/sym/sym8er.job 13 8192 control < pairs   # must fail all
    locate.py q.list dis.rels | ./symcheck ../oracle/sym/sym4er.job 13 8192 ij

**Section 1's measurement is two commands per card**, and the pair is the
point -- the first gives the wall a user gets, the second gives a
decomposition whose parts add up:

    ./bench --pipeline --cofactor --poly ../oracle/input.job \
            --fb1 ../oracle/c183.fb1 --logI 15 --qrange 120000000: --nq 288 \
            --verbose-q --relations OUT                     # shipped defaults
    ./bench ... --no-q-pipeline --verbose-q --relations OUT  # A, R, sieve, wall

`A` and `R` are the means of the `side 1:` and `side 0:` lines; `wall clock
per q` and `sieve, both sides` come from the band summary. **Two checks, both
of which this report failed once:**

- **`sieve <= wall` before dividing them.** With `--q-pipeline` on it is not,
  because two q overlap; that is error 1.
- **Probe the cores and `taskset` onto good ones** before timing anything on
  Turing, and print what was excluded. Slurm's affinity mask is one core and
  on `h200-4u-0-1` it is the only slow one in 64; that is error 2. A
  300M-iteration dependent add chain per core is ~0.1 s, so a 64-core node
  costs six seconds to clear.

The band summary's own `host: unaccounted` line is what made error 2 visible
at all -- it was +81.4 ms/q on the bad core and is -1.3 on a good one.

**Seven traps hit while building this, each of which looked like a result:**

- **A comparison by line number.** The first survivor comparison paired the
  two runs by position in the band. The siever orders by `(q,rho)` and an
  image list is not sorted, so it was comparing unrelated special-q -- and it
  reported differences of 8 and of 1 that looked like a real defect. Joining on
  the image `(q,rho)` is what turned that into section 9's clean result.
- **A vacuous load check.** The gate asserted every job file loads by running
  `bench --poly F --verify-only`. `--verify-only` returns during argument
  parsing (`bench_main.cu:2201`), so the poly is never loaded and all fourteen
  "passed" without being read. The real load check is `symcheck`, which calls
  `poly_load` itself. This tree's own notes record the same trap from
  2026-09-27.
- **A stale checkpoint silently restored the old bounds.** The rerun script
  cleared `$P/out/$1.part*` between runs; the files are `$1.rels.part` and
  `$1.rels.part.ckpt`, so the glob matched nothing and every run resumed its
  predecessor. **A checkpoint does not carry only the position -- it carries
  the scale and the allowance**, so each run in a calibration sweep ran the
  FIRST run's allowance under its own `--lambda`, and three bands inherited a
  loose allowance from a job two days earlier and overflowed the cofactor queue
  at the first q. The tell was in the sweep's own output: two different
  settings reported byte-identical relation counts. The gate now asserts that
  no run printed `restored from the checkpoint`.
- **A join of zero pairs reported PASS.** With no relation files to read, the
  survivor join matched nothing and printed `0 identical, 0 differing, 0
  unpaired  (of 0)  PASS`. It now fails on an empty join -- the same shape as
  every other vacuous check in this tree's notes.
- **A `q -> rho` dict, where `q` does not determine `rho`.** The cell locator
  reported every disagreeing relation as "not in the lattice", which reads as
  a deep problem. `f` has up to `deg` roots mod `q` and **a symmetric `f` has
  them in pairs by construction** -- `q = 2000029` carries 621866 and 1378163,
  which sum to `q` -- so a dict keyed by `q` silently kept one. **The tell was
  the control**: it failed for the 400 relations that AGREE, where there is
  nothing to explain. Every root is offered as a candidate now, and exactly one
  holds the cell.
- **A control that passed on the exit code of an empty run.** That same locator
  asserted `exit != 0` for the control, which is what a run that located
  nothing returns -- so the control "passed" in the same breath as locating 0
  of 400. It now asserts the positive facts: the agreeing relations locate, and
  they are interior.
- **A guard that aborted the job it was guarding.** `bench --help` exits
  non-zero, so `bench --help >/dev/null || exit 1` killed a run on a binary
  that works. And a calibration sweep that loaded only the `cuda` module
  produced a full table of dashes, because every probe died with
  `GLIBCXX_3.4.30 not found` -- a string the error grep did not match. **A
  probe that cannot run looks exactly like a probe that found nothing.**

---

## 12. Where this leaves the decision

The mechanism is **confirmed, not merely plausible**: 31,016 orbit-pair cell
maps with no failure, survivor sets identical cell for cell except one column
in 8192, two complete relation-set identities with zero differences in either
direction at degree 6, and an orbit-4 job at degree 4 agreeing on 1,349,909
relations with **every one of its 161 exceptions located to the single column
`i = -I/2`** and none of a 400-relation control there. There is nothing left to
doubt about whether it would work, and the one place it needs care is named and
bounded.

What is left is whether it is worth building, and the numbers that decide that
are all now measured or bounded:

- **About 24% of wall at k=2 and 36% at k=4**, from six measurements -- a T4,
  an A100 and an H200, two jobs each -- agreeing inside 4 points across a 13x
  range of wall clock per q. The 7.4% this report carried until the slow-card
  measurement was two rig errors, not a property of any card.
- **k=4 only at SNFS difficulty under ~100 or over ~300.** The degree that
  makes an irreducible polynomial both even and reciprocal is a multiple of 4,
  and the middle of the range is degrees 5 and 6. The mid-range jobs get k=2,
  i.e. ~24%.
- **Applicability is narrow and structural**: SNFS only, and only where the
  exponent is an exact multiple of the degree, which is also what makes the
  coefficients tiny. No GNFS polynomial from a search will ever be symmetric.
- **The special-q must sit on the symmetric side**, which costs nothing on a
  balanced job but is a hard condition rather than a preference.
- **One column, `i = -I/2`, has no orbit partner**, costs relations in
  proportion to relation density, and must be handled explicitly.

**Not done, deliberately: the in-product prototype.** The shared-sieve path
belongs in `run_pipeline_impl`'s q loop -- keep `S1.survbits` across an orbit,
skip the side-1 sieve for the other members, apply the `sigma` reflection, and
handle the `i = -I/2` column. That is a behaviour change in `pipeline.cuh`,
which is shared with the HIP and Metal ports, and the plan for this phase says
to report back before any large change. Sections 7-9 are the strongest
validation available without making it, because they test the shipping siever
rather than a prototype of one.

**The recommendation has reversed.** It was "measure a slower card before
building, and if the sieve's share does not roughly double, record this as
measured-and-declined". It was measured on three cards and the share went from
an apparent 10% to 74-92% everywhere. A quarter of wall on every mid-range SNFS
job, and over a third on the orbit-4 ones, is worth the implementation -- with
the caveat that it only ever applies to SNFS polynomials whose exponent is an
exact multiple of their degree.

**A measuring-rig finding that is not about this project at all, and cost this
report a wrong commit:** on Turing, Slurm narrows only the affinity mask --
the cgroup cpuset is the whole node -- and hands every job the
highest-numbered core, whatever `--cpus-per-task` says. On `h200-4u-0-1` that
core, and only that core out of 64, is **7.9x slower than the rest**. It
tripled the apparent wall clock of a band, produced 81.4 ms/q of
`host: unaccounted` that read exactly like a defect in this siever on the
project's fastest card, and reported 3.9 GHz in `scaling_cur_freq` while doing
it. **Probe the cores and `taskset` before timing anything there.** The probe
costs six seconds on a 64-core node and says what it excluded.

---

## 13. The shared-sieve path, built

Sections 1-12 were an investigation that deliberately changed nothing. This
section is the implementation, and it reverses section 12's "not done,
deliberately". Everything below is uncommitted.

### The design changed, and the change removes two of section 12's problems

Section 12 proposed keeping `S1.survbits` across an orbit and applying "the
`sigma` reflection" to it. **That is not what was built, and the reflection is
gone.** A follower is instead given the leader's reduced basis MAPPED by the
symmetry -- `sym_map_qlat` composes the same linear maps on the basis that
section 7 verified on the cells -- so cell `(i,j)` of the follower carries the
same algebraic norm as cell `(i,j)` of the leader. The follower then reads the
leader's bitmap, cursors and walk state **verbatim**.

Two consequences, both good:

- **No reflection kernel.** There is nothing to reflect: the coordinates
  already agree.
- **Section 9's one lost column is gone.** The `i = -I/2` column had no orbit
  partner only because the reflection sent it off the grid. Nothing reflects,
  so nothing is lost, and the implementation has no special case for it.

The price is stated in the banner and in `--help`: a follower is sieved on a
basis that differs from the one `qlat_build` would have reduced for it, by
about one column of `i` window, so **a `--sym` band is not byte-identical to a
`--no-sym` band on a symmetric polynomial**. It is the same band of special-q
sampling a slightly different window. On a non-symmetric polynomial the two
are the same run, byte for byte, which is the hard requirement and is gated.

`M∘P` is as reduced as `qlat_build`'s own answer because both maps are
isometries of the skewed norm that Gauss reduction minimises under: negating
`a` outright, and swapping `a` and `b` only at skew 1 -- which is why
`poly_symmetry` refuses `SYM_RECIP` away from skew 1 rather than trusting it.
`sym_map_qlat` then **checks** that its output is a basis of the follower's
lattice (determinant `±q`, and the congruence `a0 ≡ rho·a1`, `b0 ≡ rho·b1`)
rather than assuming it; `symcheck.sh` runs that check over 41,176 bases and
its control -- the same bases against a perturbed image root -- is refused in
all 12,240 cases.

### What a follower skips, and the one thing that is subtle

A follower runs no side-1 transform, fill, apply or join. It also **prepares**
no side 1, and that is not an economy: its own transform would index the same
hits by a *permuted* factor-base entry, so the leader's walk cursors would no
longer match. Leaving side 1 unprepared is what keeps `S1.plat` and
`S1.rowrt` the leader's.

Three things are kept per leader:

| kept | why |
|---|---|
| the survivor bitmap, per slab | `--fill-gate` gates side 0 on it, and the intersection reads it |
| side 1's walk cursors, per slab | the resieve replays them and only a *fill* advances them |
| the per-slab survivor count | what the join would have read back |

The cursors are allocated **only above one slab**: at one slab nothing rotates
`S1.walk_cur` between the leader's fill and the follower's resieve, so `S1`
still holds the leader's. Both copies are queued inside the window that
produced them, on the sieve stream -- the bitmap behind the apply, the cursors
ahead of the fill that would advance them -- because `--q-pipeline` issues the
*next* q's slab 0 from inside this q's last slab, so "after the join" is
already too late.

Snapshot validity is tracked at **issue** time, not join time, for the same
reason: `--q-pipeline` prepares the next q during the leader's last slab,
before that slab's join, and the preparation has to make the same decision the
issue will.

### Two bugs found by measuring, not by reading

1. **The sharing engaged for 3 of 72 followers and the band still looked
   right.** `sym_slabs_issued` was zeroed at the leader's loop top -- which
   throws away the slab-0 issue `--q-pipeline` has *already* performed. At one
   slab per q, which is what every job here plans, that is the only issue
   there is, so the count never reached `nslab` and almost every follower fell
   back to a full sieve. **No wrong answer, no error, and the full cost** --
   the feature silently doing nothing. The first gate asserted `shared > 0`
   and passed it; the gate now asserts that *no* follower is missed.

2. **The `else` of `if (POLY.has_n)` was captured by the new `--sym` block**,
   so every polynomial *with* an `n:` line got the warning that it had none.
   Both directions are asserted now.

### The control went into the product, because a stop point could not produce one

The invariant the whole feature rests on is that **a follower which cannot
share changes nothing**: it falls back to a full sieve on the same mapped
basis, so the relations do not depend on whether the sharing happened. That
covers a resume landing mid-orbit, a leader passed over on norm width, and a
leader whose slab was abandoned to a bucket overflow.

**Three attempts to provoke that from outside the product all failed, and each
reported that it had tested nothing rather than passing:**

- **An orbit lives entirely inside one q** -- both maps fix `q` -- so a stop
  at a q boundary cannot cut one.
- **`--stop-file` is polled at `(qi & 63) == 0`**, and 64 is a multiple of
  every orbit size, so it never stops mid-q.
- **`--target-rels` does not stop a band at all.** It *completes* it: the
  `.part` is renamed to the final name and the checkpoint deleted, so there is
  nothing to resume from. Both arms said so and failed.

So `--sym-no-reuse` was added: it groups the orbits and maps every follower's
basis exactly as `--sym` does, and never reads a leader's sieve back. The
leader's branch is deliberately left alone -- its snapshot is taken and goes
unread -- so the control differs from `--sym` **in the follower path and in
nothing else**, and a difference between them can only come from that path.
It makes every follower in a band take the fallback, so a 96-selection band
exercises it 72 times instead of once, deterministically, forever.

The gate asserts in both directions: the real run must share everything and
miss nothing, and the control must share nothing and miss everything. A
control that shares is not a control.

### What it saves (NVIDIA H200, 132 SMs, the c143-sized symmetric jobs)

Measured with `--no-q-pipeline` so the stages are additive -- with the
q-pipeline on, two q overlap and a per-stage share of wall is meaningless,
which is section 1's error 1. 96 selections, `logI 13`, `J 8192`.

| job | orbit | side 1, `--no-sym` | side 1, `--sym` | ratio | floor |
|---|---|---|---|---|---|
| `sym4er` | 4 | 2.063 ms | **0.514** | **24.9%** | 25.0% |
| `sym4e` | 2 | 2.137 | **1.068** | **50.0%** | 50.0% |
| `sym4r` | 2 | 2.021 | **1.012** | **50.1%** | 50.0% |

**Side 1 lands on the `1/k` floor to within a tenth of a point in all three.**
The sharing removes *all* of a follower's algebraic sieve, not part of it.
Side 0 does not move (1.538 -> 1.547 ms), which is what must happen.

| job | orbit | sieve stage | wall per q |
|---|---|---|---|
| `sym4er` | 4 | 3.60 -> **2.06 ms (-42.8%)** | 5.46 -> 4.26 (-22.0%) |
| `sym4e` | 2 | 3.75 -> **2.69 (-28.3%)** | 5.71 -> 5.10 (-10.7%) |
| `sym4r` | 2 | 3.64 -> **2.63 (-27.7%)** | 5.68 -> 5.29 (-6.9%) |

The model is exact: **saving = `(1 - 1/k)` x side 1's share of the sieve.**
Side 1 is 57% of the sieve here, so orbit 4 predicts 42.8% and measured 42.8%;
orbit 2 predicts 28.5% and measured 28.3% and 27.7%.

**The wall column understates the result badly and should not be quoted.**
These jobs emit 2.07M relations from 96 selections, so their wall is the
cofactoriser, not the sieve -- that is section 1's whole point, measured from
the other side. On a production band the sieve's share is what section 1
measured at 74-92%, and the saving tracks that share, not this one. Where the
sieve *is* a large share the gap widens as expected: at `--slab-j 1024` (8
slabs per q) the same job goes 9.86 -> 6.44 ms/q, -34.7%.

### Verified

| | |
|---|---|
| non-symmetric output unchanged | c183 288 q and c143 900 q, **byte-identical** to the stored references under `--sym` (the default), `--no-sym` and `--sym-no-reuse`; no symmetry line printed; wall unmoved (21.32 vs 21.34 ms/q) |
| the sharing engages | 72 of 72, 48 of 48, 36 of 36 -- q-pipelined, serial, 4-slab and 8-slab, **0 not shared** in every shape |
| the relations are genuine | an independent verifier that reads only the relation line and the polynomial: **0 BAD** on every arm, `--sym` and `--no-sym` alike |
| the mapped bases are bases | `symcheck.sh`, 41,176 of them, with a control refused 12,240 times |
| the fallback is output-neutral | `--sym` vs `--sym-no-reuse`, **byte-identical in all seven shapes**, with every follower falling back in the control |

### The invariant, measured in all seven shapes

`--sym` against `--sym-no-reuse`: same band, same orbits, same mapped bases,
and the only difference is that one shares the leader's sieve and the other
re-sieves every follower from scratch. **`cmp`-identical in every shape**, with
the gate asserting in both directions -- the real run must share everything and
miss nothing, the control must share nothing and miss everything.

| shape | relations | shared vs fell back | `--sym` | control |
|---|---|---|---|---|
| `sym4er`, 1 slab | 2,070,448 | 72 vs 72 | 3.95 ms/q | 4.20 |
| `sym4e`, 1 slab | 2,243,922 | 48 vs 48 | 4.84 | 4.99 |
| `sym4r`, 1 slab | 2,441,583 | 48 vs 48 | 5.05 | 5.11 |
| `sym4er`, 4 slabs | 1,013,504 | 36 vs 36 | **4.78** | **7.37** |
| `sym4er`, 8 slabs | 1,013,504 | 36 vs 36 | **6.42** | **9.87** |
| `sym4er`, serial | 1,013,504 | 36 vs 36 | 3.96 | 5.55 |
| `sym4er`, serial + 4 slabs | 1,013,504 | 36 vs 36 | 6.95 | 9.74 |

The control's relations were put through the independent verifier too -- 0 BAD
of 103,523 checked -- because equal is not the same as right: two runs sharing
a mistake would also be equal.

**This pair is also the cleanest throughput measurement in this report, and it
should be preferred to the `--no-sym` comparison above.** The two arms emit
*identical* relations, so the cofactoriser does identical work and the entire
wall difference is the sieve. The `--no-sym` comparison cannot say that: its
relation set differs by the window shift, so a little of the difference is
cofactor work rather than sieve work.

**It also shows how much `--q-pipeline` hides at this job size.** One slab
with the q-pipeline on saves 6%; the same job serial saves 28.6%, and at four
or eight slabs -- where the sieve is a far larger share of wall -- 35%. The
saving is real in all of them; what varies is how much of it the overlap was
already hiding.

### Three more traps, in the gates rather than the product

This report's section 11 already lists seven. These are the ones the
implementation added, and the first two are the same shape as each other.

- **A gate parsed the wrong line and failed a perfect run.** The band report
  says `algebraic sieve (--sym)  72 shared, ...` and the setup banner says
  `--sym: ... one algebraic sieve per orbit ...`. A `grep -m1 "algebraic
  sieve"` reads the banner, every count comes back empty, and the gate printed
  `FAIL  shared but ? followers missed` about a run that had shared 72 of 72.
  The `?` was the only tell. Fixed with `-F` and the whole phrase.
- **Two band-summary greps missed their lines by two spaces.** `wall clock
  per q` is indented two and `sieve, both sides` four; `^  sieve` matches the
  first and not the second, so the decomposition read `(no decomposition in
  the log)` while the numbers sat in the file. `^ *` for both.
- **A pasted `--lambda 0.7` made a c143 arm emit ZERO relations**, and the
  comparison failed rather than passed -- which is the right way round, and
  the opposite of this report's section 11 trap where a run agreed because it
  had measured almost nothing. An empty band now fails by name instead of by
  `cmp`.

### Known, and recorded rather than fixed

- **`--sym` turns `--fill-ahead` and `--slab-fill-ahead` off and refuses
  `--fill-concurrent`.** Each issues a side-1 sieve for a *different* q than
  the slab loop is on, and a follower's side 1 must not be issued at all.
  `--q-pipeline` and `--td-ahead` are unaffected and stay on. The banner says
  so unconditionally, because `--slab-fill-ahead` is still unresolved at that
  point and a test of what the user asked for cannot see the default it is
  about to suppress.
- **`--instances` is safe**, unexamined though it was at first: each instance
  gets a contiguous q *range*, and an orbit lives inside one q, so instance
  splitting can never cut an orbit.
- **A resume landing mid-orbit does not fall back -- it re-elects.** The
  resumed q arrives with only its surviving roots and `sym_order_roots` makes
  the first of them a leader. Those selections are therefore sieved on a
  *different* mapped basis than an unresumed band would have used, so a
  `--sym` band's relation set depends on where it was stopped. Benign for a
  siever -- the relations are genuine either way and only the window edge
  moves -- but it is a reproducibility property `--no-sym` does not have, and
  it is not what the `--sym-no-reuse` gate tests. **The paragraph that stood
  here also called the wind "correct and self-consistent". It was not: see
  section 14.**
- **`pipeline.cuh` is shared with the HIP and Metal ports** and these changes
  will reach them at their next regeneration. Out of scope here by direction.

## 14. The resume contract: the grouping was in the wrong layer

A code review of section 13's work turned up one defect, at two call sites
and in truth at three, and it is the kind this file keeps recording: the
reasoning about it had already been written down, one step short of the
conclusion.

### What was wrong

`--sym` groups each q's roots into symmetry orbits and emits them
leader-first. That grouping lived in `run_pipeline`'s own `pull_q`, buffering
one q's roots inside the sieve loop. So the band's **emission** order was the
sieve loop's.

A checkpoint names the `(q, rho)` the band would have sieved next, and
`bench_main` resumes by creating a fresh generator at that q and winding it
forward with `sqgen_next` until it produces that pair. That wind walks the
**source's** order. The two orders differ inside every multi-root q.

Measured on `sym4er` at q = 2000029, from two `--verbose-q` logs of the same
band:

```
source order   rho = 621866,  705413,  1294616, 1378163
band emitted   rho = 621866,  1378163, 705413,  1294616
```

- Stop after 621866 and 1378163. The checkpoint names 705413, which is at
  **source position 1**, so the wind stops there at once and the band
  re-sieves 1378163: **duplicate relations**.
- Stop after 621866 alone. The checkpoint names 1378163, **source position
  3**, so the wind consumes 705413 and 1294616 on the way and neither is ever
  sieved: **two special-q of work silently lost**.

Exit 0 both ways, no warning, and nothing downstream re-checks -- `pull_q`
simply regrouped from wherever the generator had been left.

Over 400 selections of `sym4er` from q = 2000000 the grouping moves **249 of
400** positions, so the chance a given checkpoint happens to coincide is
small. `--sym` is on by default.

**Three sites, not one.** The generated-range wind in `bench_main.cu`, the
`--qlist` resume (which drops the already-sieved prefix by **list position**,
assuming the sieved set is a prefix of the list -- under the grouping it is
not), and `pipe_inst_run_one`'s per-instance wind in `pipeline.cuh`.

**Section 13 had already looked straight at this.** Its "Known, and recorded"
list says the generator "is wound to the checkpoint's exact `(q, rho)` before
the pipeline's own per-q buffering sees it" -- which is exactly the
observation -- and then concluded the result was "correct and
self-consistent". The re-election it describes is real; what it missed is
that the wind and the band disagree about *which* selections are behind the
resume point.

### The fix: group at the source

Not patch the three winds -- move the grouping below them, so there is only
one order in the system.

- **`sqgen_set_symmetry(G, have)`** puts the grouping inside the generator,
  where the whole root set of one q is already in hand (`zpoly_roots` fills
  `G->roots[]` before any of it is emitted). No lookahead, no one-q buffer,
  no `sym_pend` hand-off: the lambda in `pull_q` existed only because at that
  layer the roots arrive one at a time.
- **`sym_group_qlist(have, ql, nq)`** does the same in place for a `--qlist`,
  at load time, **before** the resume scan -- a position is only meaningful
  once the list is in the order the band will consume it.
- `pull_q` is a pass-through again, and all three winds are correct
  unchanged.

**It also removes a coupling nobody would want.** The grouping used to be
gated on `sym_on`, which is set only once the snapshot *allocates*. So
whether a band emitted its special-q in orbit order depended on whether a
GPU allocation had succeeded. Now the CLI decides the order, and `sym_on`
decides only whether a follower reads the leader's sieve or falls back to a
full one -- which `--sym-no-reuse` already proves emits the same bytes.

### Gated, with a control that is the defect itself

`symcheck`'s new `resume` mode needs no GPU and no band: it is a property of
the source alone. For **every** selection the generator produces, it winds a
fresh generator to that selection exactly as `bench_main` does -- starting at
that selection's own q, with the same `BENCH_NCOEFF` bound -- and requires
the rest of the stream to follow field for field.

It reports `moved`, how many positions the grouping actually reorders,
because a run that moves nothing tests nothing and would pass with the
grouping deleted outright.

```
sym4e     159 of 400 positions moved by the grouping, 0 resume points wrong
sym4r     188 of 400                                  0
sym4er    249 of 400                                  0
sym6e     168 of 400                                  0
sym6r     239 of 400                                  0
sym8er    315 of 400                                  0

CONTROL (ungrouped wind against a grouped stream)
sym4er    249 moved, 400 of 400 resume points wrong
```

The control is precisely the old arrangement.

End to end, `sym5.sbatch` runs a whole 192-selection `sym4er` band and then
the same band stopped with `--stop-file` and resumed, and requires the two
relation files to be identical.

**That arm has no second binary, and the reason is worth stating.** A
pre-fix build would have to put the grouping back above the source -- ~70
lines of a lambda that exists in no commit -- and anything reconstructed by
hand would be a *synthetic* defect, not the one that shipped. What a failing
control buys here is one thing: the knowledge that the stop landed where the
defect bites. That is measurable directly. `symcheck <job> <q> <rho>
resumeat` reads the pair the checkpoint actually wrote and counts, for that
exact point, how many selections a root-order wind would **lose** and how
many it would **duplicate**:

```
resume point q=2000029 rho=1378163: grouped position 1 of 4,
                                    root-order position 3 of 4
a root-order wind would lose 2 and duplicate 0

resume point q=2000029 rho=621866:  grouped position 0 of 4,
                                    root-order position 0 of 4
a root-order wind would lose 0 and duplicate 0
```

The second is an orbit leader, where the two orders agree and a matching
resume proves nothing. The arm fails on `0 and 0` rather than passing. The
defect itself is reproduced, and fails, in `symcheck`'s own `resume control`.

### One more thing made impossible rather than documented

`sqgen_set_symmetry` now **refuses** once the generator has emitted anything.
The grouping is applied to a q's root set when the q is found, so turning it
on with a q already in flight would emit the rest of that q out of an array
that was never filled -- and the point of moving it here is that one order
serves the band and every wind over it. A generator with two orders in its
own history is the defect, one layer down. It was found by trying to build
the control tree that way.

### Two things the move cost, and one that cost a whole run

**`sqgen` now depends on `sym.c`.** Four targets linked the generator without
it -- `fbgen`, `fbgen_gpu`, `sqgentest`, `normscan` -- and all four now link
`sym.o`. That is the *good* failure: omitting it is an undefined reference,
loud and immediate.

**The bad one was silent, and it cost a whole verification run.** An
interrupted build on the cluster left `fbgen_lib.o` behind. The next sync
changed `sqgen_set_symmetry` from returning `void` to returning `int`, and
`make` did not rebuild it -- the compute node's clock runs ahead of the login
node's, so the freshly synced sources were not *newer* than the stale object.
`symcheck` was rebuilt (it did not exist), so it called an `int`-returning
**declaration** against a `void`-returning **definition**, read whatever was
in the return register, concluded the call had failed, and exited 2 with
nothing on stderr.

Seven gate assertions then failed, every number printed as `?`, about code
that was correct. The tell was that the failures were all in the *new*
section while the old ones passed -- and that `strings` found the new format
strings in the binary, so it was not a stale *binary*. A C linker cannot
catch a changed signature across translation units; `make clean` before a
cluster build is the only answer here, and the gate script now does it and
says why.

**Related, and in the same run:** the `c143` arm failed because the band line
had been copied from an earlier script carrying the *symmetric* jobs'
`--lambda0 0.7 --lambda1 0.7`. c143's own are 1.905/1.94, and at 0.7 the band
emits nothing at all. The same paste had already broken one script in this
phase. Both arms failed loudly rather than quietly, which is the only reason
neither was mistaken for a product defect.

### The end-to-end arm was unwinnable on the job it was running

The gate's last arm stops a band mid-flight and resumes it, and asserts the
result is byte-identical to the unbroken band. Run 523116 reported it
PASSING that comparison and FAILING its own vacuity guard: the checkpoint it
landed on was at *grouped position 0 of 4, root-order position 0 of 4*, a
point where both orders agree and a resume therefore tests nothing.

The obvious reading is bad luck, and the obvious fix is to retry the stop.
Both are wrong. `--stop-file` is polled only where `(qi & 63) == 0`
(`pipeline.cuh`), so a band cannot be stopped just anywhere: the candidate
stop points are a fixed, sparse set of selection indices. Which of them can
distinguish the two orders is then a property of the **job's per-q root
counts**, not of when the file is touched. Counted directly off the two
streams, over 8192 selections from q = 2,000,000:

| job | stop points that discriminate |
|---|---|
| sym4er | **0 of 128** |
| sym4r | **0 of 128** |
| sym8er | **0 of 128** |
| sym4e | 28 of 128 |
| sym6e | 47 of 128 |
| sym6r | **67 of 128** |

Every q of `sym4er` carries four roots in one orbit, so every multiple of 64
is a q boundary and therefore always an orbit **leader** — the one place the
two orders agree by construction. The arm was running on `sym4er`. **No stop
delay could ever have worked there**, and a retry loop would have spun
through all eight attempts and still proved nothing.

The arm now runs on `sym6r`, where the root counts vary; within the band's
own 1024 selections, 9 of the 16 reachable stop points discriminate, and the
first two non-trivial ones both do.

Three smaller things came out of fixing it, each of which would have made the
arm quietly useless in a different way:

- **The retry's delay steps by one measured poll interval.** A poll point is
  64 selections, which on `sym4er` is 0.3 s of wall and on `sym6r` is ~13 s.
  A spread of one-second delays — the right spacing for the first job — puts
  every attempt of the second on the *same* poll point and retries nothing.
  The step is computed from the unbroken band's own reported ms/q.
- **`sym6r` is not sieved with `$SYMQ`.** Those `--lpb 26 --mfb 52
  --lambda 0.7` are the degree-4 SNFS-60 jobs' settings; `sym6r` is SNFS-183
  with 127-bit norms, where they would cut the yield to nothing — and `cmp`
  of two empty files passes. The arm asserts the unbroken band emitted
  relations before it believes anything about resuming it. This is the third
  time in this phase that one job's lambdas pasted onto another has broken a
  script.
- **The census is an instrument in the tree, not a number in a comment.**
  `symcheck <job> <qmin> <n> pollpoints` prints the table above, and the arm
  runs it against its own job and band length and **fails if the answer is
  zero**. A comment asserting the job choice is still good would not have
  survived the next change to the generator; this fails at the point of use.
  `resume_at_mode` and the new mode share one `resume_cost()` rather than
  carrying two copies of the position arithmetic.

**The guard is why any of this was visible.** The arm passed its comparison;
only the instrument beside it said the comparison was empty. An end-to-end
arm that asserts just the headline property — "the resumed band matches" —
would have been reported green in 523116, in 523115, and in every run since,
on a job where it could not have failed.

**Verified, run 523125 (H200), the arm non-vacuous at last.** The census
asserted 9 of 16 usable stop points before the band ran; the measured band
gave 3.94 ms/q, so the retry stepped the delay by 0.5 s. The first attempt
landed on q=2,008,063 — poll point 576, an orbit leader, exactly as the
census predicts — and the second landed at

```
resume point q=2009827 rho=340324: grouped position 2 of 6, root-order position 1 of 6
a root-order wind would lose 0 and duplicate 1
```

a point where the pre-fix code would have re-emitted a selection it had
already sieved. The band stopped there after 229,702 relations and the
resume carried it to **335,615, byte-identical to the unbroken band's
335,615**.

The whole gate is green with it: `symcheck-gate` 5 PASS / 0 FAIL including
the `--qlist`-vs-generator equivalence assertion, `sqgencheck`, all five
non-symmetric arms (13,438 and 139,417 relations, byte-identical to the
stored references in every switch position), and all five invariant shapes.

### A symmetric poly on `--sq-side 0` was charged for a feature it cannot use

The gate that takes the overlap options away read

```c
if (cfg.sym && cfg.sym_have && cfg.pipeline) {
```

and the sharing it protects is gated, in `pipeline.cuh`, on `sq_side == 1`.
The symmetry is the **algebraic** polynomial's; `fbgen.c:520` is
`deg = side ? P->deg : 1`, so a side-0 special-q comes from the degree-1
rational polynomial, one root per q, every orbit a singleton, and no follower
exists to protect. The gate nonetheless pinned `--fill-ahead` and
`--slab-fill-ahead` to 0 — a measured ~3.6% of a c135 band — and **refused
`--fill-concurrent` outright**, for a feature that could not engage.

It now tests `cfg.sq_side == 1` as well, which is parsed well above that
point so it reads the user's value rather than the default. The two
source-side grouping calls are deliberately **not** side-gated: grouping is
the identity when every q has one root, so a test there would buy nothing and
would be a second place to drift out of step with `pipeline.cuh`.

**Gated as arm 5, four assertions and the last one a control** (run 523134,
H200):

```
PASS  side 0 keeps --fill-ahead (1402813 relations)
PASS  side 0 --sym == --no-sym, byte for byte -- the guard moved scheduling, not output
PASS  --fill-concurrent accepted on side 0, same relations
PASS  side 1 still has it taken away -- the guard is a side test, not a removal
```

The control is the point: without it the arm would pass just as happily if
the guard had disabled the protection everywhere, which is the failure a
careless `sq_side` test would actually produce. The arm also refuses to run
if side 0 emits under 100 relations, since two near-empty files compare
equal — and it **asserts that its own side-0 command line was built**, because
`${SYMQ/--sq-side 1/--sq-side 0}` silently failing would leave it running
side 1 twice and reporting PASS on both halves.

**Run 523134 is ALL GREEN** — the CPU gates, all five non-symmetric arms, all
five invariant shapes, the resume contract reproducing 523125 selection for
selection (same stop points, 335,615 relations), and arm 5.
