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

Everything is uncommitted. Nothing in the product changed.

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
