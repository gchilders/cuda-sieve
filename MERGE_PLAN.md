# Reunifying `gchilders/cuda-sieve` and `kyleaskine/cuda-sieve`

Analysis and merge plan, 2026-11-30. Written against `origin/main` = `fb2f5c4`
and `kyle/main` = `fd8094f`.

**This plan deliberately ignores the HIP and Metal ports.** Several of its
recommendations change files the Metal port generates from, which is a separate
job for later; §7 says what that will cost.

**Progress.** Phase 2 item 0 (the row-0 correctness fix) is **done** —
`6b91545` on branch `row0-fix`, gated on an H200 against a pre-fix control;
§6 has the numbers. **Every item is now settled**: 1, 3, 4, 4a, 4b, 6, 8 and
9 are done and sit on `unify` (`6bef1a2`, `3de4d36`, `53eb14c`, `5d4bc22`,
`f1de127`, `c0b27b9`, `990c34b`, `676d475`, `1c6a9d4`, `7d80971`, `549c522`,
`00d8adb`, `cb9bd0d`, `8226fbc`, `38516f2`, `0355def`), and items 2, 5 and 7 are dropped — 2 and 5 as
measured, 7 as subsumed. **Item 8's VRAM chooser ships OFF**, behind
`--slab-vram`: it costs 37%
of wall on a V100 and 56% on an A10 with identical relations, against the gain
on the RTX 4090 it was built on. **Phase 4 (documentation) is done too**, and
writing it found a real hole in item 9 — `--resieve-scan`, which is on by
default, was being granted free VRAM without reserving the other instances'
share. Four of the plan's open
questions have since been settled by reading the two trees rather than
guessing; they are marked **[settled]** below. **Phase 6 is new and is
deliberately after the merge**: an investigation into exploiting symmetric
algebraic polynomials, from gpusieve's optimisation.

---

## 1. Where the two trees stand

| | | |
|---|---|---|
| merge base | `e31c65d` "Added watchdog to windows build" | 2026-10-15 |
| `origin/main` (Greg) | 26 commits, +3,952 / −711 over 26 files | to 2026-11-04 |
| `kyle/main` (Kyle) | 30 commits, ~+19,000 net over 43 `bench/` files | to 2026-11-29 |

The base is itself one of Kyle's commits: `0e8ebf9` merged his main into ours
on 2026-10-15, so everything before the base is shared and only the two fans
since then are in question.

**The two fans have different characters, and that is the most useful single
fact about this merge.**

- **Kyle's is almost entirely GPU performance on the shared hot path** — fill,
  apply, the small-prime sieve, trial division, the cofactoriser's arithmetic
  and ECM. 55 new numbered findings (115–170 in `bench/RESULTS.md`), each with
  measurements, gates and several with recorded refutations. Plus one
  correctness fix and a new per-card auto-tuning subsystem.
- **Ours is split.** Some hot-path work (the resieve, plattice, the fill gate,
  ECM stage 2), and a larger share of *production robustness* that Kyle has no
  equivalent of at all: `--instances`, resume/checkpoint hardening, polynomial
  input validation, per-instance watchdog slots, the NFS@Home BOINC recipe.

Kyle is 3.5 weeks and roughly five times the volume further along **on the code
both trees touch**. We are ahead, uncontested, on the code only we touch.

### Both of us numbered a finding 115 and a finding 116

They are different findings. Kyle's run is continuous to 170; ours stops at
116. §6 handles this.

---

## 2. Do not run `git merge`. Here is the proof

A trial `git merge kyle/main` onto `origin/main` leaves 60 conflict hunks:

```
   22  bench/cofac.cuh          5  bench/bench_kernels.cu
   19  bench/pipeline.cuh       5  bench/bench_main.cu
    3  bench/cofcheck.sh        2  bench/bench.h, bench/Makefile
    1  bench/watchdog.c, bench/RESULTS.md
```

That is survivable. **What is not survivable is what merged *without* a
conflict marker.** In the merged `bench_kernels.cu`:

```c
264:  const uint32_t sl = logp[k];                                  /* Kyle's  */
325:  *(uint32_t *)(out + at) = (xl & offmask) | (sl << sl_shift);  /* ours    */
```

Kyle redefined `sl` from a factor-base *slice id* to the prime's *log* (his
finding 130). We changed the shift from a constant 16 to a parameter so a wider
slice id would fit (our `ade3ba2`). Git took one line from each. The result
compiles, runs, and writes a log value into the field apply decodes as a slice
index — the exact "compiles and computes something else" failure this project's
own notes keep warning about. There are at least two more sites of the same
shape in `k_fill_rows` and `k_apply`.

So: **port, don't merge.**

---

## 3. Ideas both of us had, independently

These are the interesting ones — the same problem recognised twice and solved
twice.

### 3.1 Resieve side 0 from its own bucket records instead of re-walking

Both of us noticed that side 0's bucket records already hold every pair the
resieve walk recovers, and that they lack only the prime's identity.

| | ours (`ade3ba2`, `91270ef`) | Kyle's (findings 118–119, `--resieve-scan`) |
|---|---|---|
| how the prime is identified | an 18-bit **fine slice id** packed into the record at bit 14; the resieve scans the slice's ~120 entries | a **parallel index array**, laid out like the bucket array, holding the exact factor-base index |
| extra memory | none | 4 B per record |
| geometry limit | needs `log_region <= 14`, else falls back | none |
| failure mode | — | index or pair list overflows → walk that slab as before |
| measured | resieve 34.6 → 28.8 → **4.9 ms/q**, band −9% to −12% (4090, 2,1147+ / c187) | wall −4.0% I16, −3.2% C194, −2.8% c183, −6.6% C143 (5070) |

**Verdict: his structure, with our idea applied to it.** See §4.1 — the two
are one decision, and it is not a straight win either way.

The thing that decides it is in his own finding 128: on **`2,1147+`**, the
600M-limb NFS@Home Cunningham job this tree is actually running, his index
holds `cap/2` = 5,787 records per region and **was full in 28 of 40 slabs**,
which fall back to walking the factor base. `--resieve-scan-cap 11574` fixes
that (40/40 from records, resieve + scatter 29.0 → 18.6 ms/q, wall −2.7%) but
takes device memory 8.48 → 10.13 GB of 11.91 — and that job runs in a ≥ 9 GB
queue. His note: *"the index wants sizing from what regions actually hold, not
doubling. Not done here."*

Our fused record has no such cost, because the prime's identity is already in
the record. §4.1 proposes the hybrid.

### 3.2 ECM stage 2 at a larger D

Both of us moved off the base's D=30 baby-step/giant-step continuation and both
built the baby steps from one walk on a shared denominator.

| | ours (`0e98c00`, finding 115) | Kyle's (finding 168c) |
|---|---|---|
| D | 210, 24 baby residues | 60, 8 baby residues |
| baby table lives in | **local memory** (dynamically indexed) | **striped shared memory**, bank-conflict-free |
| cost | stack frame 496 → 1,104 B; kernel pinned at exactly 128 registers, the `__launch_bounds__` cliff | 24 KB at L=3, 32 KB at L=4; holds 2 blocks/SM on sm_80–120 |
| measured | ECM device −22%, wall −4.5% on 2,1147+ (4090) | part of a −17…−21% ECM queue / −1.4…−3.3% wall package (5070) |

**Our own D sweep put 210 ahead of 120 ahead of 60** (7.68 / 7.93 / 8.34 ms/q
rational). But that sweep was run with the table in local memory throughout.
Kyle's D=60 is in shared memory, which is precisely the cost our finding 115
names as D=210's price — and a 24-baby table will not fit his SMEM budget.

**Verdict: neither measurement answers the merged question, and this should be
settled by a run rather than an argument.** Recommend starting from Kyle's
D=60/SMEM, because (a) it removes the register-cliff cost our own finding
identifies, and (b) his affine-`a24` and PRAC work is built and gated against
it. **DECIDED 2026-12-03: Kyle's 60/SMEM, which is already what `unify`
carries -- see Phase 0 item 2. The re-sweep is not done, so the merged
question is still unanswered; what is settled is which side of it ships.** Then re-sweep D on the merged tree if anyone wants to — `CF_ECM_D` is a
compile-time constant on our side and would need to become one on his.

### 3.3 PRAC stage 1 — we parked it, Kyle landed it

We measured PRAC as 17–20% faster in stage 1 alone but worth only about −1% of
wall, and parked it in `bench/attic/prac_stage1.patch`. We also recorded that
it is **not curve-for-curve equivalent**: `cofcheck`'s "ECM stage 2 control,
disabled" case found 37 relations where 36 are pinned, because the chains form
different intermediate multiples.

Kyle landed it (host-built Lucas chains, an opcode interpreter with only 3 live
points, exact integer replay verification) and reports 497,913 relations
byte-identical across four jobs.

**Both are true, and the difference is informative.** Kyle's PRAC rides in a
package with affine `a24` (x_dbl 6 → 5 muls) and the SMEM stage 2, where it
pays; ours was measured alone. And he changed that same pinned gate case from
`--ecm-b1 1000` to `--ecm-b1 500` in `0a0ce96`, the commit the ECM work landed
in — consistent with our observation that the contrived case moves even when
production bands don't.

**Verdict: take Kyle's, and take the gate change with it** — but ask him
directly whether the B1 1000 → 500 edit was forced by PRAC. If it was, that is
a real (if tiny and contrived) behaviour change that should be written down
rather than inherited silently.

### 3.4 Gating side 0's work on side 1's survivors

Shared in the base as `--fill-gate`. Kyle carried it much further:
`--norm-gate` (side 0 computes the log norm only at side 1's survivors,
finding 141) and `--sparse-apply` (row-wide compaction with dense overflow
fallback, finding 164). **Take Kyle's; ours stops where the base left it.**

### 3.5 Keeping the card busy across the cofactoriser

**[done — `990c34b`, `676d475`, §6 item 6]**, and the "take all three" verdict
below held: the two mechanisms compose, and the local-disk half of the table is
now measured on the same machine as the network half.

Ours is `--cof-async`: the whole flush on a second host thread. Kyle's is finer
— a writer thread for relation *formatting* (finding 142, `fprintf` was costing
~2 µs/relation and 5% of c135's wall) plus leaving TD's tail owed to the next
slab (finding 135).

**[settled]** There is a third strand neither description above captured, and
it changes the recommendation. Both of us found that the real cost in the flush
path was **the checkpoint**, not the flush — and fixed it differently:

| | ours (`76f319f`) | Kyle's (finding 138) |
|---|---|---|
| fix | the flush thread writes its own checkpoint, so the q loop never pays it | `PIPE_CKPT_MS` floor: at most one in-loop checkpoint per 30 s |
| what it bounds | the **critical path** | the **frequency** |
| cost of one checkpoint, measured | ~0.6 s on CephFS | ~15–30 ms on his local SSD |
| gain | c187 67.5 → 52.1 ms/q, 2,1147+ 192.5 → 173.2 | c135 −0.7%, C143 −0.4%, C148 −1.3%, C183/I16 flat |

**The 20–40x spread in "one checkpoint" is the whole story, and it is the
filesystem, not the code.** Our own measurement makes that explicit: on local
disk the pre-fix build already ran at 50.7 and 171.9 ms/q, i.e. where Kyle
measured, there was almost nothing to win.

**Verdict: take all three, they compose.** Kyle's writer thread (142) and his
30 s floor (138), *and* our `76f319f`. A 30 s floor still leaves 0.6 s per 30 s
— 2% of wall — on a network or slow filesystem, which is exactly the
NFS@Home volunteer case this port is aimed at; rehoming removes it outright.
**Watch one interaction**: finding 138 records that the floor introduced a
resume bug (a crash before a band's first in-loop checkpoint sampled the torn
tail it was about to truncate), which he then fixed. Layering ours on top moves
who writes that checkpoint, so re-run his crash gate after.

**Re-run, and the first attempt at it was vacuous — see §6 item 6.** With a
real one: a band killed mid-flight resumes `cmp`-identical to an uninterrupted
band under both arms. And the 20–40x spread is confirmed from a third point:
one checkpoint is **13–17 ms on turing's NFS and 4 ms on its local xfs**, so on
anything but a genuinely slow filesystem `76f319f`'s half is insurance rather
than a speed-up, and the measured −2.9% is the flush overlap alone.

### 3.6 Watchdog

Genuinely complementary, and both should land. **[done — `c0b27b9`, §6 item 3]**

- Ours: per-instance slots (needed by `--instances`). ~~`--watchdog-kill`~~ —
  **that is at the merge base and shared**; this entry was wrong.
- Kyle's: `wd_phase_now()`, and **blocking all signals around
  `pthread_create`** so BOINC's SIGALRM-driven suspend/quit stays on the worker
  thread. That is a real BOINC correctness fix we do not have.

### 3.7 Spending memory for speed when the card has it

Both trees do this, and the shared machinery (`PIPE_VRAM_MARGIN`, the
`cudaMemGetInfo` admission check) is in the base. **Kyle does it in more
places than we do** — 7 query sites against our 6.

**His is reactive, per feature, after the geometry is fixed.** For each
optional memory-hungry path he computes exactly what it needs, checks it
against free memory plus the margin, and then — belt and braces — tries the
allocation and *falls back if it fails anyway*, because "another process took
the memory, or (WSL2) the driver's free figure was optimistic". The features
that scale this way: `--q-pipeline` and `--fill-concurrent` (both base),
`--fill-ahead`, `--slab-fill-ahead` (+1.02 GB), `--resieve-scan`.

He also has a policy rule we should adopt verbatim, because it is better
stated than ours: **an explicitly requested flag refuses; a default degrades.**
`--fill-concurrent` refuses rather than silently running serial, on the grounds
that "an operator who passed the flag and got a serial run would quote the
timings as concurrent". `--q-pipeline`, `--fill-ahead` and `--resieve-scan` are
defaults, so they turn off with a recorded reason instead.

**Ours is predictive, and sizes the geometry itself.** `pipe_vram_model`
mirrors every allocation `pipe_side_init` and `run_pipeline_impl` will make,
errs high, and runs *before* anything is allocated — because the two things it
decides cannot be allocate-and-retry:

- the **slab target** (largest of 4x, 2x the default that fits with headroom).
  On `2,1147+`, four 2^29 slabs → one 2^31 cut fill 120.8 → 79.9 ms/q and
  resieve 47.5 → 33.3 ms/q, byte-identical, for 5.5 → 9.4 GB.
- **how many `--instances` fit** — N footprints sharing one headroom.

So the two are complements, not rivals: his per-feature admission checks still
stand behind our model, which is what our own comment says they do.

**The divergence that matters is elsewhere, in his newer work.** `tuned.c` has
**zero** free-memory inputs — its key is
`card|cc|SMs|logI|J|region|nslab|side|alim|rlim`. And the per-card defaults
resolve from `tuned_card_defaults(prop.major, prop.minor, logI, ...)`;
`--slab-fill-ahead` is on by default only on sm_120 with 48 SMs, the RTX 5070
it was timed on.

That is right for a dedicated box, where the card is the whole story. **It is
wrong for BOINC**, where free VRAM is a property of the moment — the display,
the browser, another task — not of the card model. A volunteer on a 5070
driving two 4K monitors gets `--slab-fill-ahead` because of the `cc`/SM match,
and the admission check is then the only thing between that and a failed
workunit. The check *is* there, so this degrades rather than breaks — but the
decision is being made on the wrong variable.

→ Take his machinery and his refuse-vs-degrade rule. Keep `pipe_vram_model`;
it has no counterpart. **But see item 8 below, which measured this section's
conclusion and found it backwards for the slab target specifically**: on a
V100 and an A10 the free-VRAM up-size costs 37% and 56% of wall with identical
relations, because slab size is a card *performance* property and free VRAM is
only a feasibility bound on it. And when porting, **make the card-keyed defaults and
`tuned` entries advisory to a free-memory check rather than the other way
round** — a `tuned` entry that does not fit should decline exactly as a
mismatched `region` does, which is a change his format already has the shape
for.

**One small thing not to lose in the port.** When the bucket array does not
fit, his path returns a flat `-1` and the following `cudaMalloc` is a hard
`PIPE_CK`. Ours returns `PIPE_RC_NOVRAM` and handles a post-check allocation
failure explicitly — which is what lets `--instances` back N off and retry
rather than fail the task. Keep the distinct return code; `--instances` is
built on it.

---

## 4. Direct conflicts needing a decision

### 4.1 The bucket record format — the central conflict

**They are not doing different things.** Both serve the same two requirements,
and they factor them oppositely.

The requirements: (A) apply needs each record's **log p**; (B) the side-0
resieve wants each record's **prime identity**.

- **Kyle splits them.** The record carries log p (A). A separate, side-0-only
  index array carries the exact factor-base index (B).
- **We fuse them.** The record carries an 18-bit *fine slice id*; log p comes
  from it through a 256-entry coarse table (A, because a coarse group never
  spans a change of log p); the prime comes from scanning the slice's ~120
  entries (B).

| | Kyle's split | our fused |
|---|---|---|
| 32-bit record | `offset \| logp << 16` | `offset \| fine_slice << 14` |
| apply decodes | `r >> 16` | `lut[(r >> 14) & (nslice-1)]` from SMEM |
| apply's shared memory | the cells alone | cells + the LUT |
| record format's own speed | **neutral** (his measurement, ±1%) | — |
| prime identity | exact, no scan | ~120-entry scan, warp-parallel to ~4 steps |
| per-FB-entry array | 1 B (`logp`) | 2 B (fine slice) |
| per-record memory | + `cap/2` index, side 0 only (0.67 GB at I16) | none |
| geometry limit | none | `log_region <= 14` — which **is** the default |
| on `2,1147+` | index full, **28 of 40 slabs walk instead** | works, no extra memory |

**Two corrections to a first reading.** Finding 130 is *speed-neutral on its
own* — its payoff is indirect: freeing apply's shared memory is what made room
for finding 131 (`--tiny-table`, −2.6% to −4.5% of apply). And our
`log_region <= 14` limit is not binding: 14 is `bench_main.cu`'s default.

**So his is the better structure and ours is the better fit for the hardest
job.** His is simpler, deletes `fb_build_slices` and the LUT staging loop, and
unlocks finding 131. Ours costs nothing per record, which is exactly what
`2,1147+` has no room for.

→ **Recommended: take Kyle's record format, and carry our idea into his index
array.** Store a *fine slice id* per record instead of an exact 4-byte
factor-base index — 2 bytes halves the array (0.67 → 0.33 GB at I16; on
`2,1147+` a full-`cap` index costs +0.82 GB instead of the +1.65 GB that job
cannot spare), and the resieve recovers the prime with our warp-cooperative
scan, which is then not wasted work but the thing that makes the smaller index
affordable. This is a proposal to **measure**, not a conclusion: the slice gets
~4x coarser at 16 bits (~458 entries, ~15 warp steps instead of 4), so it has
to be timed against his exact index before being believed. It does address the
one thing he flagged as open.

Either way: drop our record format and keep `k_resieve_bucket`'s scan.

### 4.2 Bucket addressing

Kyle's fill writes through `bklay_base(lay, b, &capb)` — bucket regions sized
by row class (`--row-cap`, finding 132). Ours indexes a flat `b * cap + slot`.

This is not a conflict of ideas, but it means **our `--instances`, our second
bucket array (`888e3ab`) and our VRAM slab model all index buckets with
arithmetic that no longer exists.** Those are ports, not cherry-picks.

### 4.3 ECM configuration shape

Kyle made the ECM plan **per side**: `cfg->ecm_b1[s]`, `cfg->ecm_b1_set[s]`,
`cf_ecm_dev_t *E`, flags `--ecm-b1-0` / `--ecm-b1-1` (his finding 126). Ours is
a single shared config.

**Kyle's is strictly more general. Take it.** Our `--ecm-*` handling becomes a
special case of his.

### 4.4 ECM B1 policy — a yield decision, not a merge mechanic

```c
/* ours */                              /* Kyle's */
lpb >= 36 -> 500                        ladder[] = {100,140,200,280,400,560,800,1120}
lpb >= 34 -> 300                        k = lpb<=29 ? 0 : (lpb-28)/2; if (three_lp) k++
else         200                        clamp k to 7
```

Kyle's ladder is far more refined. It is also an **explicit trade of relations
for speed**: his `2e05b9d` says "should lose no more than say half a percent of
relations", and his finding 126 adds dropping a 3LP record that has found
nothing after round 2 for another 0.09–0.24% of relations, buying +0.7–4.9%
relations per second.

**This one is yours to decide, and it cannot be validated by byte-identity** —
accepting it means the merged tree deliberately produces a different relation
set. The right test is relations per second *at equal yield*, which is what
Kyle's `abcheck.sh` is built for. Our own finding 115 made the opposite call on
a related question (finer rounds: "the lower wall clock is a yield trade, not a
free win"), so the two trees currently embody different philosophies here.
Worth an explicit conversation with Kyle rather than a silent resolution.

**MEASURED, and it decides this section: adopt his policy, ladder included.**
The whole cross-tree relation difference on `c183` and `c143` is exactly these
three settings — see "The −2, bisected" below. On c183 our effort buys
+2 relations (+0.15%) for **+53% of the cofactor stage and +6.7% of wall**; on
c143 it buys +2 for nothing. His own claim, confirmed from the outside.

**Take the per-side ladder rather than the numbers.** One of the four relations
that move is his alone, and it exists because `cof_auto_b1` gives the 3LP side
B1 400 where our flat rule gives 200. His 8 curves and abort rule with a *flat*
B1 measures **1328** — worse than either tree. Our build has no per-side B1
flag at all; Kyle's `--ecm-b1-0/-1` are part of what is being adopted.

**But the win is a 3LP win, and on a 2LP job it is a wash tipping the other
way.** The two jobs put the cofactor stage in completely different places:

| | cofactor stage | wall | our effort costs | our effort buys |
|---|---|---|---|---|
| c183, 3LP algebraic | 2.85 → 4.37 ms/q | 23.64 → 25.23 ms/q | **+1.59 ms/q wall (+6.7%)** | +2 of 1,332 (+0.15%) |
| c143, 2LP × 2LP | 0.23 → 0.24 ms/q | 3.43 → 3.43 ms/q | **0.01 ms/q, unmeasurable in wall** | +2 of 46,970 (+0.004%) |

So on c143 his policy loses two relations and saves nothing anyone can act on.
**The decision rests entirely on the 3LP case** — which is the case the
`three_lp` bump in his ladder exists for, and the case where the stage is
expensive enough to be worth trading against. Read as a general claim ("his
effort is cheaper") it is wrong; read as "the ladder spends effort where it
pays and withholds it where it does not", it is exactly what the ladder is.

---

## 5. What only one side has

### Only Kyle's — take essentially all of it

- **A correctness fix we are missing (finding 156).** Row `j = 0` can list a
  composite as a large prime: a bucketed prime whose transformed root is
  projective hits only row 0, `k_transform` gives it an empty walk, trial
  division at (±1, 0) never sees it, and `mz_split`'s prime-by-size rule then
  writes the product of two such primes as one prime. **3 relations in 38.2M
  unique at c135, each written twice — CADO's `dup2` aborts on the first.**
  Fixed by dropping row 0 in `k_intersect_compact` (plus an `nrow0` counter)
  and refusing J above the bucket threshold for relation-producing runs.
  I verified our tree still has this bug. **Highest-priority item in this
  plan.**
- `tuned.c` / `tuned.h` / `tune.sh` / `tunecheck.sh` / `tunedgate.sh` — per-card
  saved tuning, keyed `card|cc|SMs|logI|J|region|nslab|side|alim|rlim|policy`,
  with a `TUNED_POLICY` version and a design invariant that **every tunable in
  the file is output-identical**, so a stale entry costs speed and never
  relations. Well built, strictly additive, no conflict. Plus built-in per-card
  defaults (finding 162, five cards across three architectures).
- Fill: `--fill-merge`, `--fill-skip57`, `--row-cap`, `--fill-blocks`,
  `--fill-ahead`, `--slab-fill-ahead`.
- Apply: `--sparse-apply` + `k_apply_ovf_dense`, `--norm-interp`, the
  compile-time polynomial degree (finding 144), threshold scan at two cells per
  lane (117).
- Small-prime sieve: `--tiny-fold`, `--tiny-table`, `--ss-block-cut`,
  `--ss-warp-cut`.
- Cofactoriser: `cofac_arith.cuh` split out cleanly; even/odd accumulator
  products (finding 153 — 95 → 46 SASS instructions at 3 limbs, 158 → 59 at 4;
  flush −29…−41%); `x_dbl`'s redundant product (154); PTX `mz_mul<3>/<4>` in
  `k_classify`/`mz_sprp2` (165, classify −44.8%).
- `k_td` Granlund–Montgomery decoupled scan (finding 170).
- `--q-prep auto`, `--td-ahead`.
- Tooling: `multest.cu`, `xftest.cu`, `abcheck.sh`, `qhcheck.sh`,
  `tools/{analyze,gaps,kernsum,relcmp}.py`.
- Repo cleanup: ~190 `oracle/` scratch files deleted.

### Only ours — these are what we bring

- **`--instances N|auto`** (`886777f`, `a6ad96b`, `80f5869`): several complete
  pipelines on one GPU, with a VRAM footprint model that refuses to start N
  that do not fit, plus `instcheck.sh`. Kyle has nothing comparable. **This is
  the single largest port** (see §4.2).
- **Resume/checkpoint hardening**: `a025c32` (kill −9 before the second
  checkpoint; async flushes checkpoint promptly), `76f319f`. **[settled]** —
  `76f319f` is item 6, done; `a025c32` is **already on his base in a stronger
  form**, and is item 7, dropped. See below.
- **Polynomial input validation**: `0b82c70` refuses a file whose two
  polynomials have no common root mod n; UTF-8 decode diagnostics; `fb2f5c4`
  passes over a degenerate q-lattice instead of failing the band. Kyle never
  touched `poly.c`, so these apply clean.
- plattice: `433d1ea`, one extended Euclid per entry in the q-lattice
  transform. **[settled] — two different algorithms for the same inverse,
  neither aware of the other, and this one needs a measurement.**

  | | ours (`433d1ea`) | Kyle's (finding 116, then 155 + `3a1f050`) |
  |---|---|---|
  | method | extended Euclid **by division** (`pl_inv_euclid`), replacing `pl_gcd32` + a binary extended gcd | **branch-free**, then exponentiation in **2-bit windows** with Montgomery reduction (`pl_redc`, high word by `__umulhi`) and `pl_sel3` |
  | shape | data-dependent trip count, branchy, few operations | fixed trip count, no divergence, more instructions (29 SASS per 2 bits) |
  | measured | transform+plattice 11.2 → 7.2–7.8 ms/q (4090, 2,1147+) | 7.43 → 3.13 ms/q at I16 (116), then −8.3…−10.5% (155) |

  The symbol sets confirm they are disjoint: ours has `pl_inv_euclid` and his
  has `pl_redc`/`pl_redc_term`, on a common `pl_gcd32`/`pl_invmod_any` base.
  **The numbers cannot be compared** — different cards, jobs and baselines, and
  his is two stacked changes.

  **[measured 2026-12-01 — and the A/B timing I proposed would have been a
  trap.]** The two are not alternatives at the same point. Kyle *kept*
  `pl_transform_gen` exactly as the base had it — `pl_gcd32` then
  `pl_invmod_any` — and put his work in a **separate fast path above it**:

  ```c
  PL_FN uint32_t pl_transform_fast(...)          /* what k_transform calls */
  {
      if (pl_transform_fast_try(...)) { ... }    /* Montgomery/Fermat, branch-free */
      return pl_transform_enc(...);              /* else fall through, unchanged */
  }
  ```

  Our `433d1ea` optimises `pl_transform_gen`. In his tree that is the
  **fallback**. `fbtest`'s own counter, run on c183's real factor base
  (`./fbtest --fb1 ../oracle/c183.fb1`), says how often it is reached:

  | side | entries | by the fast path | fallback |
  |---|---:|---:|---:|
  | 1 | 7,605,616 | 7,605,406 | **210 (0.0028%)** |
  | 0 | 3,957,374 | 3,957,293 | **81 (0.0020%)** |

  About **one entry in 36,000** — the special-q's own ideal, prime powers and
  even moduli. (The same gate's synthetic set falls through 5% of the time,
  but it is adversarial by construction — "small special-q x prime powers to
  2000" — which is the contrast that shows the real-factor-base figure is not
  the test being easy on itself.)

  **So: do not port `433d1ea`.** Not because our inverse is worse — on *our*
  tree, where `pl_transform_gen` is the hot path, it was worth 11.2 → 7.2-7.8
  ms/q, and that measurement stands. It is that his layering removes the
  function we optimised from the hot loop almost entirely. The design question
  was never "which inverse is faster" but "optimise the general path, or put a
  fast path above it" — and the second wins by construction.

  **Why the timing run would have misled.** It would have reported no
  difference, and the natural reading of that is "the two inverses are about
  equal". The real reason is that one of them barely executes. Same shape as
  this project's own 8h (a one-q band made a queued stage look like 59% of
  wall) and 8q (a primitive probe made one operation look like the
  bottleneck): a precise measurement of the wrong thing.

  Keep the finding in `RESULTS.md`. If anyone wants the fallback tidier,
  `pl_inv_euclid` can replace `pl_gcd32` + `pl_invmod_any` inside
  `pl_transform_gen` on its merits — worth approximately nothing, and
  `fbtest`'s "fast path == general path" case is the gate that would catch a
  mistake.
- Cofactoriser, and **[settled]** — the two go opposite ways, and my first
  reading pointed at the wrong commit (`e4a47f2` is *shared ancestry*, so it
  cannot be what subsumes anything):
  - **`2a3dfb0`, `CF_LMIN` 2 for an mfb ≤ 64 side: ours alone, port it.**
    The base is 3, we are 2, Kyle is still 3. A real narrowing he does not
    have. *Porting hazard:* anything enumerating cofactor widths has to gain
    an `L == 2` case — the Metal port's `cf_kname` silently ran 4-limb kernels
    over 2-limb data when this landed there, so check Kyle's template
    instantiation covers `CF_LMIN`, not a hardcoded 3.
  - **`8102ecb`, ECM not rho for a 2LP side at lpb ≥ 35: subsumed, drop it.**
    Kyle's finding 125 went further — `#define COF_METHOD_AUTO (-1) /* ECM on
    every side */` — on the measurement that "ECM beats rho at 2LP too, by
    1.2x at lpb 29 rising to 3.3x at 35, at the same relations". Ours is a
    conservative subset of his: we cut at 35 and called 34 unmeasured, he
    measured the whole ladder. Take his.
- `4505bb4` stage-2 watchdog warning keyed on B2 rather than giant-step count.
  This was *our* fix for D=210's 7× drift in that estimator; at Kyle's D=60 the
  drift is ~2×, so it matters less but the reasoning still holds.
- `bba2da8` signed ternary in the stage-2 residue table (MSVC/nvcc `#68-D`).
- `0a54b5a` RUNBOOK: the NFS@Home BOINC build recipe.
- `888e3ab` second bucket array in the serial arm when VRAM allows; VRAM-sized
  slabs.

---

## 6. The plan

### Phase 0 — decide three things first; they change what gets ported

1. ~~**The ECM yield trade** (§4.4)~~ — **DECIDED 2026-12-01: Kyle's policy,
   ladder and 3LP abandon rule included.** These three settings are the
   *entire* cross-tree relation difference on c183 and c143; the measured
   trade is +0.15% relations for +6.7% of wall in our favour on c183, and a
   wash on c143. See §4.4 and "The −2, bisected" below.

   **There is no code to write for this.** `unify` is cut from `kyle/main`, so
   his policy is already the baseline — and the control confirms our two
   cherry-picks left it untouched: `kstock` and `unify` both emit **1330 on
   the c183-i15 arm, `cmp`-identical**. What the decision does is *remove*
   work. Not ported, now or later:

   | ours, dropped | what replaces it |
   |---|---|
   | flat `cof_auto_b1(lpb)` — 200/300/500 | his 8-rung ladder with the `three_lp` bump |
   | `cof_auto_method` + `COF_ECM_2LP_MIN_LPB 35u` | `COF_METHOD_AUTO` = ECM on every side (his finding 125) |
   | `cfg.ecm_curves` defaulting to 12 | `COF_AUTO_CURVES 8u` |
   | no abandon rule | `COF_AUTO_ABORT 2` |
   | scalar `--ecm-b1` / `--ecm-b2` | his per-side `--ecm-b1-0/-1`, `--ecm-b2-0/-1`, `--cof-abort` (§4.3) |

   The per-side flags are the part that must survive intact: his 8 curves and
   abandon rule with a **flat** B1 measures 1328, worse than either tree.
2. ~~**Stage-2 D** (§3.2)~~ — **DECIDED 2026-12-03: Kyle's 60/SMEM.**

   **No code to write, and that was verified rather than assumed.** `unify`
   is cut from `kyle/main`, and none of the 14 replayed commits touched the
   stage-2 geometry: `cofac.cuh` carries `CF_ECM_D 60u` / `CF_ECM_NBABY 8u`,
   and `mz_ecm_stage2_pass`'s baby table is the striped bank-conflict-free
   `s_bx` in shared memory (24 KB at L=3, 32 KB at L=4, per 256-thread
   block). The local-memory `#else` is the host-compilation fallback only --
   the device path is behind `__CUDACC__` and is always SMEM.

   What the decision therefore does is **close §3.2's open question**, not
   change the tree: our D=210 sweep is not ported, and the register-cliff
   cost our own finding 115 names is not reintroduced. Re-sweeping D on the
   merged tree stays available to anyone who wants it, and would need
   `CF_ECM_D` to become a compile-time knob on this side; it is not one
   today.
3. ~~**Which repo is upstream from here.**~~ — **DECIDED 2026-12-03: `origin`
   (gchilders/cuda-sieve) is upstream, and Kyle picks the unified line up
   from there.**

   This is the decision the document exists to force. Two people landing
   hot-path work in two repos is what produced it, and every finding in
   Phase 5 and the review that followed -- the `--target-rels` lag that
   neither parent can exhibit, the five `--instances` concurrency findings --
   is a cost of the fork rather than of either tree.

   **Nothing has been pushed.** `unify` carries four commits on top of the
   merge and sits only on this machine.

### Phase 1 — direction: replay ours onto Kyle's, not the reverse

```bash
git checkout -b unify kyle/main
```

then port our 26 commits on top, individually, each gated. **Not `git merge`.**

Rationale: Kyle is 3.5 weeks and ~19k lines ahead on the shared hot path; the
changes being superseded are ours; our unique work is mostly additive and
replays cleanly. The reverse direction means re-deriving 55 of his findings
against a record format he has already removed.

### Phase 2 — land our work on his base, in this order

Each step is independently gated. Ordered easiest-and-most-valuable first, so
the hard one is not blocking the correctness fixes.

| # | what | from | expected difficulty |
|---|---|---|---|
| **0** | **row 0 can list a composite as a large prime** | kyle `44a0a43` | **DONE — `6b91545`** (see below) |
| ~~1~~ | ~~poly common-root refusal, degenerate q-lattice pass-over~~ | `0b82c70`, `fb2f5c4` | **DONE — `6bef1a2`, `3de4d36` on `unify`** (below) |
| ~~2~~ | ~~MSVC signed ternary~~ | `bba2da8` | **DROPPED — subsumed, and verified with a control**: the expression is gone with his stage-2 rewrite, and a full build emits no `#68-D` anywhere (below) |
| ~~3~~ | ~~watchdog per-instance slots~~ ~~+ `--watchdog-kill`~~ | `886777f`, `80f5869` | **DONE — `c0b27b9` on `unify`**: no conflict at all, and `--watchdog-kill` turned out to be at the merge base already (below) |
| ~~4~~ | ~~`CF_LMIN` 2 for mfb ≤ 64~~ | `2a3dfb0` | **DONE — `53eb14c` on `unify`**, once 4a unblocked it. Drop `8102ecb` regardless, subsumed (§5) |
| ~~4a~~ | ~~`mz<2>` PTX specializations in `cofac_arith.cuh`~~ | new, out of 4 | **DONE — `5d4bc22` on `unify`**: −3% to −32% of the cofactor stage, relations unmoved |
| ~~4b~~ | ~~`--fill-rows 4` at logI 16 above `FILL_ROWS_I16_MIN_SMS` SMs~~ | `2a3dfb0`, its other half | **DONE — `f1de127` on `unify`**: a third card (H200, 132 SMs) confirms the rule — fill −29%, wall −16%, relations unmoved |
| ~~5~~ | ~~plattice extended Euclid~~ | `433d1ea` | **DROPPED — measured**: his fast path leaves ours on a 0.002% fallback (§5) |
| ~~6~~ | ~~checkpoint-on-async-flush~~ **-- and `--cof-async` under it, which is not on his base at all** | `74fcba0`, `76f319f` | **DONE -- `990c34b`, `676d475` on `unify`**: not small; -2.9% on a C194 at logI 16, relations identical (below) |
| ~~7~~ | ~~resume / kill −9 robustness~~ | `a025c32` | **DROPPED — subsumed, and his half is strictly stronger**: he fixed the sampler itself, not just the one caller, and the async half landed with item 6 in `76f319f`'s earlier shape (below) |
| 8 | ~~second bucket array~~, VRAM slab model | `888e3ab` | **DONE** — the array half drops with `ade3ba2` (§4.1); the model is re-derived against `bklay_base` and gated, 8/0/0. **Measured harmful on both cards tested** (below) |

**Items 4 and 4a, done 2026-12-01 — and 4 had to be held for a day first,
because on its own it is a regression.** Both are on `unify` now, as two
commits so the bisection stays honest: `53eb14c` is the width change, which
is correct and slower, and `5d4bc22` is the arithmetic that makes it pay.

`53eb14c`, 51 lines over three files:
`CF_LMIN` 3 → 2, the 3 rung spelled out in `cf_limbs_for_mfb` (with `CF_LMIN`
2 and `CF_LMAX` 4, three is neither end of the range), `case 2` in the three
width dispatches — `cf_run_rounds_dyn`, `cof_enqueue` (four new `(L0,L1)`
pairs) and `cf_run_side_dyn` — and two `cofcheck` cases holding a derived
2-limb side 0 byte-identical to the same run forced to 3.

**Correct and yield-neutral.** `cofcheck.sh` 0 FAIL with both new cases PASS
and the `lpb 33 / mfb 99` line deriving 4/2; the relation file is
byte-identical to the 3-limb build on all four combinations measured — c183
(mfbr 60 → 2, mfba 92 → 3, so `CF_ENQ(2,3)`) and c143 (mfbr 57 / mfba 58,
both → 2, so `CF_ENQ(2,2)`), each under ECM and under rho.

**And slower on every one of them.** H200, three interleaved reps, spread
under 1%, at bands long enough to flush the cofactor queue — c183 `--nq 288`,
c143 `--nq 900`. A shorter band prices the end-of-band flush instead of the
stage, which is how the first run of this measurement got a smaller answer:

| cofactor device time/q | 3 limbs | 2 limbs | |
|---|---|---|---|
| c183 ECM (2/3) | 2.18 | 2.38 | **+9.2%** |
| c183 rho (2/3) | 15.85 | 16.22 | +2.3% |
| c143 ECM (2/2) | 0.16 | 0.20 | **+25%** |
| c143 rho (2/2) | 0.203 | 0.26 | **+28%** |

**It is not the card, and not his ECM rewrite.** Rho is slower too, and our
own tree already carries `CF_LMIN` 2 — so one binary on the *same* H200
compares the two widths directly, and there narrowing **pays**:

| our binary, same H200 | 3 limbs | 2 limbs | |
|---|---|---|---|
| c143 ECM | 0.827 | 0.593 | **−28%** |
| c143 rho | 0.767 | 0.633 | **−17%** |
| c183 ECM (2/3) | 9.13 | 7.86 | **−14%** |
| c183 rho (2/3) | 26.98 | 26.18 | −3% |

Same GPU, same jobs, opposite sign.

**The cause, located: `cofac_arith.cuh` has hand-written PTX for `<3>` and
`<4>` and nothing for `<2>`.** `mz_mul`, `mz_sub_mod`, `mz_add_mod`,
`mz_dbl_mod`, `mz_sub_fast` and `mz_half_mod` are each specialized twice; at
`L = 2` all six fall back to the generic C template. So **nine limb-products
in tuned asm beat four in plain C**. The 2-limb path is not slow because two
limbs are expensive — it is slow because it is the one unoptimised width in a
file where the others are not.

**Item 4a settles it, and the instruction count says so before any timer
does.** A chain of 9 dependent products against a chain of 1, sm_90:

| mz_mul | SASS instructions per product |
|---|---|
| `<2>`, generic C | **56** |
| `<2>`, `5d4bc22` | **28** |
| `<3>`, PTX | 46 |
| `<4>`, PTX | 56 |

**Two limbs in plain C cost more per product than three limbs in asm** — 56
against 46 — which is the entire regression, stated without reference to a
clock. The specialization halves it.

`mz_mul<2>` is `mz_mul<3>`'s even/odd accumulator with the two chains' roles
swapped: at three limbs the EVEN chain spans positions 0..3 and its carry
lands on the carry word `h` at the top while the odd chain's carry is walked
up through `e3`; at two limbs each accumulator holds a single product, the
ODD chain is the one that reaches the top, and the even chain's carry out of
position 1 is the one walked up. It keeps `h` for `mz_mul<3>`'s reason and
not `mz_mul<4>`'s — with `n < 2^64 = R` the pre-division sum is
`< (a + n) W < R W`, one word past position `L`. The other five are the
`<3>` blocks with a word removed.

**Measured the same way as the regression was — same H200, three interleaved
reps, spread under 1.5%, the same flush-length bands — with the middle column
item 4 alone.** Cofactor device time per q:

| | 3 limbs | 2 limbs, C | 2 limbs, asm | vs 3 limbs |
|---|---|---|---|---|
| c183 ECM (2/3) | 2.18 | 2.37 | **1.97** | **−9.5%** |
| c183 rho (2/3) | 15.89 | 16.17 | **15.39** | −3.1% |
| c143 ECM (2/2) | 0.160 | 0.203 | **0.110** | **−31.3%** |
| c143 rho (2/2) | 0.207 | 0.250 | **0.140** | **−32.3%** |

Wall is −0.8% / −1.4% / −1.5% / −2.0%. **c183 gains less because only its
side 0 narrows** (mfbr 60 → 2, mfba 92 stays at 3, so `CF_ENQ(2,3)`); c143
narrows both. All twelve relation files are byte-identical to the 3-limb
build, so this is cost and nothing else.

**The gate had to be widened before the asm could be trusted, and widening it
found a hole that predates this work.** `multest.cu` covered `mz_mul`,
`half_mod` and `sub_fast` at `L = 3` and `L = 4`; **`add_mod`, `sub_mod` and
`dbl_mod` had no in-tree gate at any width** — their evidence is
`work/gpuecm-probe/mul/arithcheck.cu`, which is not in this tree. It now runs
all six at all three widths against references written from each function's
own definition. 51 checks, 0 failed, 17 of them `L = 2`, over random,
near-max and structured moduli from 10 to 64 bits.

**Before any of that, the derivation was checked without a GPU**: a
word-exact Python emulation of the `mz_mul<2>` instruction sequence, asserting
at each step that the reduce really zeroes position 0 and that `h` and the
final top word stay within one bit — **366,575 products, 0 mismatches**, over
random, near-limit and structured-word moduli. It is a few minutes to write
and it is the difference between debugging a derivation and debugging a
cluster job.

**Three controls, because a gate that cannot fail is not a gate.**
- The same `multest` built against the **generic C** template (the `unify`
  tree, which has no `L = 2` asm): 0 failed. So the new references are
  checked against plain C *before* they are trusted to judge the asm.
- **Eight single-carry mutants, 8 of 8 caught**, each dropping exactly one
  carry or borrow in a different `L = 2` chain. The rarest — the final
  collapse's carry into position 2 — is caught by **one case out of 51**,
  which is precisely why `multest` draws structured and near-max moduli and
  not only random ones.
- `work/earlyclobber/aliascheck.py` is not in this tree either, and the
  header asks for it after any new block. Stand-in: the generated PTX (1,256
  inline-asm blocks) scanned for a register written by one instruction and
  read as an input by a later one in the same block — the hazard the
  rejected `"=&r"` would guard against. **Zero.**

**Two tools this needed are outside the tree** (`aliascheck.py`,
`arithcheck.cu`). The substitutes used here live with this plan rather than
in `bench/`; whether they should be committed is Kyle's call, since they
belong beside his.

**One number worth keeping separately**: his cofactor stage is far ahead of
ours whichever width it runs. c183 ECM is 2.18 ms/q on his base against 7.86
on ours at the *narrower* width — 3.6x. The width question is a refinement on
top of an ECM rewrite that has already won.

**Worth telling Kyle either way**, since it was a property of his file and
not of this merge: the width his build could not select was the width his
arithmetic had not been written for, so the cost stayed invisible until
someone selected it. The same sentence is the argument for the three new
`multest` arms — `add_mod`, `sub_mod` and `dbl_mod` were specialized in PTX
at two widths with their only evidence outside the repository.

**Items 2 and 3, done 2026-12-01.** Item 2 is **dropped**; item 3 is
`c0b27b9` on `unify`. Both turned out smaller than this table said, and in
both cases the reason is worth keeping, because it is the same reason: *the
plan's difficulty estimates were read off our side of the diff and not his.*

### Item 2: subsumed, and the scan needed a control before it meant anything

`bba2da8` made the stage-2 residue table's ternary signed, so
`cf_ecm_coprime(u) ? nb++ : -1` stopped converting `-1` to `0xFFFFFFFF` on the
way to an `(int8_t)` cast. nvcc warns `#68-D: integer conversion resulted in a
change of sign` on it, once per architecture.

**The expression no longer exists.** Kyle's stage-2 plan (`cf_ecm_stage2_plan`
at D = 60) carries no `int8_t` index table at all — it writes a per-giant-step
`uint8_t` mask and finds the residue with `cf_ecm_baby(k)`, so there is no
`kidx`, no `nb++`, and nothing to sign.

**That is an argument about one site, so it was checked across the tree
instead.** A full `make all` plus every gate binary, `GPU_ARCH=90` on an H200:
**zero `#68-D` of any kind** across 30 compilations — every source the Linux
build touches, `bench_main.cu` and `bench_kernels.cu` among them, so every
header with them, `cofac.cuh` included.

**AND A SCAN THAT FINDS NOTHING IS WORTH NOTHING UNTIL THE INSTRUMENT IS
SHOWN TO FIRE.** The warning was reported on Windows, and the obvious failure
here is that Linux nvcc simply does not emit it — in which case a clean build
log says only that the compiler was quiet. So the pre-`bba2da8` expression was
compiled on its own with the same flags: **2 hits, one per compilation pass**,
which is also where "once per architecture" comes from. The instrument works,
and the tree is clean.

**Not covered:** MSVC's own host-side sign warnings (C4245 and friends), which
gcc does not emit. `#68-D` is a cudafe/EDG diagnostic and platform-independent,
which is why it reproduces here; a Windows build was not available to check the
rest.

### Item 3: no conflict, half of it already shared, and the other half dormant

**`--watchdog-kill` is at the MERGE BASE.** `e31c65d` already has the flag, the
range check and the kill-tested-first ordering in `wd_loop` that makes a kill
threshold below the report one behave as asked rather than being silently
clamped. The table said "per-instance slots + `--watchdog-kill`"; only the
first half was ever ours.

**And there is no conflict hunk.** Kyle changed the same file from the same
base in a direction that does not touch ours: `wd_phase_now()`, so a wait can
label itself and put the caller's phase back (`cofq_writer_wait`), and a
`pthread_sigmask` around `pthread_create` so BOINC's SIGALRM-driven suspend and
quit stay on the worker thread. The landed file **diffs against our own
`watchdog.c` as exactly those two additions** plus a comment and an `#ifndef`
— which is the check that the composition is right, and it is cheaper than
reading both versions.

**What the slots are for, stated as the failure they prevent.** A single
counter cannot distinguish "making progress" from "*one of them* is making
progress". Under `--instances N` one pipeline's heartbeats mask another's
stall — and the failure is silent, because a watchdog that says nothing is
also what a healthy run looks like. Slot 0 is the thread that called
`wd_start`, 1..4 are the pipeline threads (`wd_bind(k + 1)`), a slot idle on
purpose says so with `wd_active(0)` rather than reading as stalled, and a
helper thread that calls code with heartbeats in it binds `-1`: no slot, so
its phases neither relabel a sieve slot nor — the half that bites — count as
progress for it.

**IT IS DORMANT ON HIS BASE, AND THAT IS WHY IT SHIPS WITH A GATE OF ITS
OWN.** `--instances` is a later item, so nothing binds a numbered slot yet;
`cofq_writer_main` binds `-1`, which is the helper rule applied to the tree's
one other thread and is defensive today. Our tree's other `wd_bind`/
`wd_active` call sites are all inside `--instances` and go with it.

`make wdcheck` — `wdtest.c`, CPU-only, no job data, ~12 s, four cases, **one
process each** because `W`, `WS` and `wd_multi` are statics with no reset and
`wd_multi` is sticky by design:

| case | asserts |
|---|---|
| `solo` | slot 0, no binds: reported, and with **no** instance word, so a single-pipeline run's report is what it always was |
| `mask` | slot 1 busy, slot 2 stalled: the stall **is** reported, named `instance 1`, through a slot whose counter never stops |
| `idle` | a slot that called `wd_active(0)` does not report at all |
| `helper` | a `wd_bind(-1)` thread spinning `wd_phase()` neither relabels the stalled slot's phase nor keeps its counter alive |

**The control is `make wdcheck DEFS=-DWD_SLOTS=1`**, which clamps every bind
onto slot 0 — precisely the single-counter watchdog this replaces. It fails
three assertions on `mask` and still passes `solo`: the right pair, since the
claim is about masking and the one-pipeline report must not move.

**THE FIRST VERSION OF THE GATE FAILED FOR THE WRONG REASON.** It used
`usleep()`, which `-std=c11` leaves undeclared on glibc (it compiled on
macOS), so the gate *and its control* both died at the compiler — and the
control's "FAIL" said nothing whatever about slots. A control that fails to
build is not a control that fails.

**Verified on an H200:** `make -k check` 293 PASS / 47 FAIL, the same 47 as
the item-4b build, the only textual difference being a pretend clock printed
inside one `tune.sh` gate's own label; `cofcheck.sh` 117 PASS / 0 FAIL; a 40-q
c194 I16 band `cmp`-identical to the item-4b binary's 4,479 relations; and
`--watchdog 1` on a real band giving four reports and a `progress resumed`
line, all in `setup.factor_base` — a 1 s threshold against a factor-base load,
which is the documented reason the kill is not armed until the band — then
silence, with **zero** slot labels.

**Item 4b, done 2026-12-01 — `f1de127` on `unify`.** The other half of
`2a3dfb0`, which the first pass of this plan had lost: not superseded, since
Kyle's default is still `logI <= 15 ? 4 : 0` and `tuned.c` carries no
`fill_rows`.

**The claim is that logI 16 is the wrong thing to key on.** The tail the row
tier removes is one thread's walk of `xmax/I` dependent steps — the same time
on any card — while the bulk of the fill finishes sooner the more SMs there
are. So logI sets the size of the tail and the device decides whether
removing it still pays. Measured off-side on a 48-SM RTX 5070 (c194, finding
107: neutral to +1–3% fill) and on-side on a 128-SM RTX 4090 (2,1147+, 420 q:
fill 75.9 → 64.0 ms/q, band 153.5 → 139.5, −9.1%, byte-identical).
`cfg.fill_rows` now parks at `FILL_ROWS_CARD` at logI 16 and settles at the
device query: 4 from `FILL_ROWS_I16_MIN_SMS` (64) SMs, 0 below, printed either
way.

**A third card agrees, and it is neither of the two the rule was drawn
between.** H200, 132 SMs, sm_90 — a different architecture from both. c194
I16/J32768, 60 q, three interleaved reps, spread under 0.1%:

| | fill ms/q | wall ms/q |
|---|---|---|
| `--fill-rows 4` | **39.94** | **80.04** |
| `--fill-rows 0` | 56.33 | 95.79 |
| | **−29.1%** | **−16.4%** |

6,717 relations in all six runs, `cmp`-identical in all three pairs. A larger
win than the 4090's, on hardware neither measured card shares — which is the
argument for keeping this an **SM count** rather than a
`tuned_card_defaults` row, where Kyle's other card-dependent defaults live.
The two cards the threshold sits between differ in architecture *and* in
width; keying it on compute capability would record the measurement as a fact
about sm_89 against sm_120, which it is not. 64 remains a guess between 48 and
128, and is `#ifndef`'d so a sweep can move it.

**The one-line default is not the port.** `FILL_ROWS_CARD` is negative and so
**truthy**, and in Kyle's tree six hundred lines separate the argument
defaults from the device query — with four readers of `cfg.fill_rows` in
between, three of which postdate the original commit:

| reader | treatment |
|---|---|
| `--resieve-rows`' default | logI 16 forces it 0 either way; the test is now `> 0` rather than truthy, so the sentinel does not depend on a second term to stay harmless |
| `--fill-merge`'s default | deferred — it is on wherever the tier is |
| the five row-tier refusals | deferred — every one answers "is the tier on?", which is exactly what is not yet known |
| `--slab-fill-ahead` | already in the device section; the resolution is placed above it |

The five refusals and `--fill-merge`'s default move into one
`fill_rows_dependents()`, called from the argument block for every logI whose
default settles there and from the device query for logI 16. One definition,
because two copies of five tests are two copies that drift.

Left as a bare truthy test the sentinel would have **refused `--logI 16
--fill-concurrent` outright**: `--fill-merge` would have defaulted on under a
tier not yet known to exist, and `--fill-merge` with `--fill-concurrent` is an
error. That is the specific thing the control below demonstrates does not
happen.

**Verified on the H200 against the parent commit built and run beside it, and
rerun on the source as committed:**

| | result |
|---|---|
| `fillcheck.sh`, both builds | **125 arms over five jobs, all byte-identical** — and the `c194-i16` `default` arm is now the new path, compared against a `--fill-rows 0` base |
| `cofcheck.sh` | 117 PASS / 0 FAIL |
| c194 I16, 40 q | 4,479 relations; this build's default, this build at `--fill-rows 0`, and the parent's default are all `cmp`-identical |
| `make -k check` | **293 PASS / 47 FAIL on both builds, and the same 47 checks** — `tune.sh` gates that fail on this host for their own reasons. The only textual difference between the two FAIL sets is a pretend clock printed inside one check's own label (1500 s against 1470), i.e. that gate being nondeterministic |
| sub-options, tier on | `--fill-merge`, `--fill-row-bands`, `--resieve-rows`, `--fill-concurrent` all run at logI 16; the first three with an explicit `--fill-rows 0` are refused |
| sub-options, tier off | a control build at `FILL_ROWS_I16_MIN_SMS 256`, which this card cannot meet: the three refused with the threshold named in the message, `--fill-merge-cut` refused through the deferred `--fill-merge` default, `--fill-concurrent` still runs. **7 of 7** |

**THE FIRST CONTROL TESTED NOTHING AND REPORTED AS A RUN.** `-D` of a bare
`#define` loses to the header, which said so — `FILL_ROWS_I16_MIN_SMS
redefined`, four times, in a build log nothing was reading — so the control
ran at 64, took the tier-**on** branch, and answered `run` to three questions
expecting `refuse`. It was caught only because those assertions were written
as "must refuse" rather than "must not crash". The `#ifndef` is the fix, and
it is what the tree's other measured-not-derived constants
(`NORM_CANCEL_TOL`, `CF_LMAX`, `TD_RECORD_THREADS`) already do.

**Item 0, done 2026-12-01.** Ported onto *our* tree rather than his, because
it is a correctness fix that should not wait on the rest of this plan. Branch
`row0-fix`, 7 files, +218/−19: the row-0 drop with its `nrow0` count, the
`J > bkthresh` refusal, `mz_split`'s precondition, three new `cofcheck.sh`
cases, and `oracle/c135.job` with its manifest entry. Verified on an H200
against a build of `origin/main` as the control:

| | fixed | pre-fix control |
|---|---|---|
| c135 q=1866083 | 365 relations, `--check-relations` ok | 367, `(43551,2)` twice, `0xef28ae1` = 13001·19289 as one prime, check FAIL |
| `cofcheck.sh` | 66 PASS / 0 FAIL | 63 PASS / **3 FAIL** — exactly the new cases |
| `fillcheck.sh` | 60 arms, five job shapes, byte-identical | — |
| `skipcheck.sh` (BN_LIMBS=4) | 21 PASS / 0 FAIL | 21 PASS / 0 FAIL |

Two notes for whoever lands this on the unified tree. Kyle's gate pins the
count with his per-side `--ecm-b1-0/-1`; ours uses the scalar flags and still
lands on **365**, the same number, so the pin transfers. And `skipcheck`
**skips itself** unless the build is `BN_LIMBS=4` — it exits 0 having tested
nothing, which matters because it owns the very invariant this fix edits.

**Item 1, done 2026-12-01 — and this is where Phase 1 actually began.** Branch
`unify` at `/Users/gchilders/code/cuda-sieve-unify`, cut from `kyle/main`,
both commits cherry-picked with `-x`.

- **`0b82c70` applied with no conflict at all**, despite touching `bench.h`,
  `bench_main.cu` and `fbtest.c` besides `poly.c`.
- **`fb2f5c4` conflicted only in `RESULTS.md`.** `pipeline.cuh` auto-merged,
  and correctly: our degenerate-q exemption composed with Kyle's row-0 one as
  `if (!hn && (nslab_skipped_q || !hrow0)) { ... const int degen = ...; }` —
  independently the same structure the row-0 port arrived at.
- **Gated on an H200:** build OK, `fbtest` 25/0, `cofcheck.sh` **115 PASS /
  0 FAIL**, `fillcheck.sh` **125 arms, 0 fail**, `skipcheck.sh` at
  `BN_LIMBS=4` 21/0.

**The numbering collision, resolved as Phase 4 says: our finding 116 is now
171**, and the file runs 1–171 unbroken. Our finding 115 appeared in the
conflict region as an orphan tail and was dropped, since `0e98c00` is held in
Phase 3. **A blind `sed` would have broken this**: four code comments say
"finding 116" and only three are ours — `plattice.cuh:454` cites *Kyle's* 116
(the branch-free inverse). Ours were renumbered by name, his left alone.

### The −2, bisected: it is ECM EFFORT, and nothing else

`fillcheck`'s base counts on `unify` sit two below our tree's on four of five
arms (c143-i13 46968 vs 46970, c143-i14 52822 vs 52824, c183-i15 and its slab
arm 1330 vs 1332; c194-i16 identical at 1125). The arms are comparable — the
`c183-i15` line is byte-identical in both trees' `fillcheck.sh`. And those are
really **two jobs, not four**: the two c143 arms share a q range (`2200000:`,
300 q) and so do the two c183 arms (`130000000:`, 30 q).

**`fillcheck` is blind to it by construction**: it checks that every arm of a
build matches that build's own base, so a uniform −2 passes 125/125. Only an
explicit cross-tree `cmp` asks the question.

**The answer: every relation that moves, on both jobs, moves because of the
three ECM EFFORT settings.** Driving Kyle's binary to ours reproduces our
relation file byte for byte — on c183 with `--cof-abort 0 --ecm-curves 12
--ecm-b1 200 --ecm-b2 6000`, on c143 with `--ecm-curves 12 --ecm-b1 200
--ecm-b2 6000` alone. Nothing else in 30 commits of divergence moves a
relation on either job. Measured on an H200 (jobs 519896 / 519913 / 519919).

**Two candidates are cleared by their own arms, and both were my first
guesses:**

- **`CF_LMIN` costs nothing.** Ours forced to his width (`--cof-limbs0 3`) is
  `cmp`-identical to ours at 2 limbs; and on c143 his binary — which *is*
  `CF_LMIN` 3 — reproduces our file exactly once its effort matches ours.
- **`8102ecb`'s method choice costs nothing.** Both jobs put our tree on rho
  (c183 side 0 is 2LP at lpb 31 < 35; c143 is 2LP on *both* sides at lpb 30),
  and forcing ECM instead — `--cof-ecm` on ours, `--cof-rho` on his — is
  `cmp`-identical in every direction tried. Four arms, one conclusion: on
  these jobs rho and ECM at a given effort find the same factors.

**It is also not row-0.** Our pre-fix build and the row-0-fixed build are
`cmp`-identical on c183, and `--verbose-q` reports **0** row-0 points dropped
over the band. The tempting story — j=0 admits only (±1, 0), one relation per
q up to sign, same q range in both arms of each job, hence a constant — was
unfalsifiable-sounding and simply wrong.

**And it is not a constant −2.** Sorted comparison on c183 is **3 relations
only ours, 1 only his**: net −2, exchange of 4. A difference of counts is not
a difference of sets, which is why the first reading of this was wrong in
kind, not just in degree.

#### c183 (3LP algebraic) — the knobs pull opposite ways

| arm, on **Kyle's** binary | relations | of our 3 | of his 1 | cofac ms/q | wall ms/q |
|---|---|---|---|---|---|
| `K0` his defaults | 1330 | 0/3 | 1/1 | 2.85 | 23.64 |
| `K1` `--cof-abort 0` | 1332 | 2/3 | 1/1 | 3.56 | 24.43 |
| `K2` `--ecm-curves 12` | 1332 | 2/3 | 1/1 | 3.60 | 24.38 |
| `K3` `--ecm-b1 200 --ecm-b2 6000` | **1328** | 1/3 | 0/1 | — | — |
| `K4` all three (= ours) | 1332 | 3/3 | 0/1 | 4.36 | 25.23 |

- **His lower effort costs 3.** Finding 126's abort-after-2 and 8-vs-12 curves
  each recover 2 of our 3 alone; the third needs both. Side 1's stuck count
  tracks it exactly: 17,542 left by the abort rule at `K0`, 10,944 at `K1`.
- **His higher algebraic B1 gains 1.** `cof_auto_b1` gives the 3LP algebraic
  side **400** where our flat rule gives 200, and that is what buys his 3LP
  relation (three primes near 2^30.5, product right at `mfba 92`). `K3` alone
  *drops* him to 1328, losing it. Note B1 200 is a **rise** for his rational
  side (140) and a **fall** for his algebraic side (400) at once — which is
  precisely why a single `--ecm-b1` is the wrong instrument and his per-side
  ladder is the right one. Our tree has no per-side B1 flag at all.

#### c143 (2LP x 2LP) — a different mechanism, same culprit

The abort rule cannot fire here (`cof_is_3lp` is false on both sides), so the
loss is B1 140 / 8 curves on its own. Our effort splits the 2 records his
leaves stuck (side 1 stuck 2 → 0) **for 0.01 ms/q on a 0.23 ms stage** — free.

#### What this says for §4.4

**The trade is real and it is Kyle's way round.** On c183 our effort buys
+2 relations (+0.15%) for **+53% of the cofactor stage and +6.7% of wall**;
on c143 it buys +2 for nothing. That is finding 125/126's own claim — more
relations per second, not more relations — confirmed from the outside on a
shared job, and it settles §4.4 in favour of adopting his effort policy.

**But adopt the per-side ladder, not just the numbers.** The one relation
that is his alone exists *because* `cof_auto_b1` separates the 3LP side's B1
from the 2LP side's. Taking his 8 curves and abort rule while keeping a flat
B1 would land on `K3` — 1328, worse than either tree.

**Caveat:** two jobs, one card, 30 q and 300 q. It establishes the mechanism
and the direction, not the magnitude at production band length.

| 9 | **`--instances N\|auto` + `instcheck.sh`** | `886777f`, `a6ad96b`, `80f5869` | **DONE** — and most of the work was the three things the commits assume and `unify` did not have (below). Gated 12/0 on a V100; carries **item 7's regression test**, which passes |

If time runs short, item 9 is also the most separable — it can stay on a branch
without blocking anything else.

### Item 6, done 2026-12-02 — and the table row understated it by one whole commit

**The row said "small". It is not, because `--cof-async` is not on Kyle's base
and this plan never scheduled it.** §3.5 names it as the thing `76f319f` sits
*on top of* and then the table lists only the thing on top. So item 6 is two
ports stacked: `74fcba0`'s async flush first, then `76f319f`'s checkpoint
rehoming. Two commits on `unify`, split so a later bisection can separate them:

- **`990c34b`** — every flush-path launch, event, copy and sync onto
  `g_cof_stream`, with `cof_sync()`/`cof_d2h()`. **Inert by construction**: the
  stream is 0 there, so each call site is textually what it was.
- **`676d475`** — `--cof-async` itself and the checkpoint on the flush thread.

**MEASURED, and the spread is the reason to believe it.** C194 at logI 16,
1000 q, H200, four runs per arm (two filesystems × two passes):

| | async | inline |
|---|---|---|
| wall/q | **77.03 / 77.04 / 77.05 / 77.08** | 79.33 / 79.36 / 79.37 / 79.38 |
| `wall: in-loop flushes` | 0.00 | 5.95 |
| device time/q | 7.78 | 6.04 |
| relations | 112,128, all eight files `cmp`-identical | |

**−2.9%, with a 0.05% spread inside each arm**, and the mechanism is printed
rather than inferred: 41 flushes of ~204 ms, one every 1,852 ms, and the q loop
**waited 0.0 ms** for any of them. The saving is 2.3 ms and not 5.95 because
device time rises 6.04 → 7.78 — the sieve now shares the card with a flush,
which is the trade the flag makes. Under `--no-q-pipeline` it is 90.71 against
92.69, −2.1%.

**`76f319f`'s own half is correct here and UNMEASURABLE here, and that is
exactly what §3.5's table predicts.** One checkpoint costs **13–17 ms on
turing's NFS and 4 ms on its local xfs**, against the ~600 ms on CephFS that
motivated the rehoming; under Kyle's 30 s floor that is under a microsecond per
q on either filesystem. So the −2.9% above is **entirely the flush overlap**,
and none of it is the checkpoint. It is kept because the floor bounds the
*frequency* while this bounds the *critical path*, and the volunteer case the
port is aimed at is a slow filesystem — which is §3.5's "take all three"
verdict, now with the local-disk half of it measured on the same machine.

**Four things the composition needed that our own tree never did.** Each is
his code meeting ours, not a defect in either:

1. **A hand-over barrier.** Ours synced stream 0 after *every* enqueue. His
   `--q-pipeline --td-ahead` replaces that with an event recorded *before* the
   speculative enqueue, so an earlier slab's `k_cof_enqueue` can still be in
   flight when the queue is handed over — and two streams have no ordering
   between them. One `cudaStreamSynchronize(0)` per flush, ~67 q apart.
2. **The flush's stream lives in the `cofasync_t`, not in `g_cof_stream`.**
   That is `thread_local` and the band thread's copy must stay 0, because the
   band still runs `cofq_flush` itself at every drain — a stop, the norm-width
   cap, the final partial batch — and those have to behave exactly as
   `--no-cof-async` does, on the stream the enqueues already wrote on.
3. **The thread is created with every signal blocked**, the way
   `cofq_writer_post` creates his writer thread and for his reason: a
   process-directed signal goes to any thread not blocking it, and BOINC's
   runtime suspends and quits from a SIGALRM handler that has to run on the
   band's thread.
4. **The periodic-checkpoint test is evaluated after the join**, because
   `ckpt_written` is written by the flush thread.

**Executed, not read** — the three paths this adds that nothing else runs:

| | |
|---|---|
| crash | killed mid-band with 48,537 relations in the `.part`; resume truncates to 45,792 / 409 q and finishes `cmp`-IDENTICAL to an uninterrupted band, **both arms**. Reconstruction gate 112,128 of 112,128 |
| clean stop | SIGINT under `--cof-async` drains the in-flight flush, then the queue, then checkpoints; resume `cmp`-IDENTICAL |
| degrade | `DEFS=-DPIPE_COF_ASYNC_NO_SPARE` forces the second buffer set to fail: the default degrades to the inline flush and still gets the golden 37, an explicit `--cof-async` refuses with exit 255, `--no-cof-async` is untouched |

That last one is **Kyle's policy from §3.7 — a default degrades, an explicit
flag refuses** — applied to a path no card within reach can provoke, since the
second buffer set is 0.15 GB (2.5% of a 6 GB card). Defaulted **on**.

**THE FIRST CRASH GATE PASSED AND PROVED NOTHING.** It ran c135 at 240 q, which
finishes in under half a second: the script waited for a checkpoint, slept,
killed a process that had already exited, and compared a fresh run against a
fresh run. The redone version asserts `kill -0` before killing and reports
`VACUOUS` otherwise. §3.5 asks for this gate *because* `76f319f` changes who
writes the in-loop checkpoint, so a vacuous version of it is worse than none.

**A measuring-rig note that cost an hour.** The `rsync --delete` that puts the
tree on turing deleted `oracle/c183.fb1` and `oracle/c194.roots1.m16` — 320 MB
of *generated* input that lives only on that machine. Every sieving case then
failed, `cofcheck.sh` went 117/0 → 33/38, and it read exactly like a broken
cofactoriser. The tell was one line above the summary:
`fb_load_cado: cannot open`.

**Gates after the change:** `cofcheck.sh` **117 PASS / 0 FAIL**,
`fillcheck.sh` **125 arms, all byte-identical**, `make -k check`'s FAIL set
**identical to `c0b27b9`'s**.

**Caveat:** one card, one composite, 1000 q, and the three paths above were
provoked rather than encountered. The −2.9% is an H200 at logI 16 on a C194;
a card where the flush is a larger fraction of the q would gain more, and one
where the sieve already saturates the SMs would gain less.

### Item 7, dropped 2026-12-02 — subsumed in both halves, and his half of it is strictly stronger than ours

`a025c32` is two fixes in one commit, 37 lines over two files. **Both are
already on `unify`**, and neither arrived by this port: one was on Kyle's base
before the merge, the other came in with item 6. So item 7 is **dropped —
subsumed**, the third such disposition after items 2 and 5.

What makes this one different from those two is the direction of the
comparison. Items 2 and 5 were dropped because his *different* approach
covers the same ground. Here he has **the same fix, found independently, plus
a second one we never made** — and ours applied on top would be a redundant
guard at the one caller his sampler already covers.

#### Half 1, the resume refusal — he fixed the caller AND the sampler; we fixed only the caller

The bug: a band killed after its first cofactor flush has written relations,
but before any checkpoint past the q0 seed. The seed records `rel_bytes = 0`,
resume truncates the whole `.part`, and nothing in it is kept — but
`check_relations_sample` read a `limit` of 0 as "the whole file" and sampled
the torn final line the kill had left. It reported a corrupt file and refused
a resume that was in fact perfectly sound. Standalone the band stayed
stopped; under BOINC the task was discarded and recomputed.

**Ours (`a025c32`, `bench_main.cu`)** wraps the call site:

```c
if (ck.rel_bytes) {
    uint32_t nchecked = 0;
    const int bad = check_relations_sample(part, &POLY, cfg.lpb0, cfg.lpb, ...
```

Silent when skipped, and `check_relations_sample` itself is untouched.

**His** — `bench_main.cu:3364` and `cofac.cuh:3549`, both in `3b22151`,
2026-10-30, so he found the same bug independently sixteen days after we did
and went one step further — does the same thing at the caller *and* says so:

```c
if (!ck.rel_bytes)
    printf("  resume: the checkpoint records no relations;"
           " none of %s is kept\n", part);
else
    bad = check_relations_sample(part, &POLY, cfg.lpb0, cfg.lpb, 8,
                                 ck.rel_bytes, &nchecked);
```

and then fixes the sampler, which is the part we missed:

```c
/* ... That holds at 0 too -- nothing is kept, so nothing is checked.
 * Reading 0 as "the whole file" refused every crash before a band's
 * first in-loop checkpoint (finding 138). */
end = (int64_t)limit < size ? (int64_t)limit : size;
```

**Traced through the sampler, since "the caller is redundant" is only true if
his sampler really closes the hole on its own.** At `limit == 0`, `end` is 0
and both passes come up empty:

- the head loop reads one line and hits `if (bench_tell(f) > end) break` —
  any non-empty line puts the offset past 0 — so `seen` stays 0;
- the tail window is guarded by `if (off < end && ...)`, and `off` is clamped
  to 0, so `0 < 0` is false and the whole block is skipped;
- `nbad` is therefore 0, the function returns 0, and the caller's
  `if (bad > 0)` refusal is never reached.

It reads nothing and refuses nothing. The caller guard adds only the printed
line.

His `RESULTS.md` records the intermediate state as a finding against his own
first attempt: *"The torn-tail fix patched the caller; `check_relations_sample`
still read `limit` 0 as the whole file | Fixed in the sampler: `limit` 0 checks
nothing"*. That is exactly the state `a025c32` is still in. He got there
first and then kept going.

Today there is **one caller** (`grep` over `*.cu *.cuh *.h *.c`: the
declaration, the definition, and `bench_main.cu:3368`), so the two fixes are
behaviourally equivalent *at present*. The sampler-side fix is the one that
stays correct when a second caller appears — and `--instances`' `instcheck.sh`,
still to port as item 9, is where the kill −9 case that found this bug lives.

**No port, no new commit.** Ours would add a second guard to the one caller
his sampler already protects.

#### Half 2, the prompt join — landed with item 6, in `76f319f`'s later and stronger shape

`a025c32`'s other half adds `std::atomic<int> *fin` to `cofasync_t`, has the
flush thread set it as its last act, and at the enqueue site joins a flush
that has already finished and writes its checkpoint there:

```c
if (A.busy && A.fin->load(std::memory_order_acquire)) {
    if (cofa_wait(&A, &Q)) { rc = -1; break; }
    if (A.ck_pending) {
        pipe_try_checkpoint(POLY, cfg, &ck, fr, fc, &A.ck_next, ...);
        A.ck_pending = 0;
    }
}
```

That is a strict improvement on waiting for the next queue-full — a whole
flush interval later — but it is still **the next slab**. `76f319f`, which is
item 6 and is now on `unify` as `676d475`, moves the checkpoint into the flush
thread itself, so it is written the moment the flush ends:

```c
A->rc = cofq_flush(&A->F, O, ...);
if (A->rc == 0 && A->ck_pending) {
    /* pipe_try_checkpoint waits for the relation writer itself, which
     * is what makes this sound: cofq_flush POSTS its batch and returns
     * without waiting ... */
    pipe_try_checkpoint(A->ck_P, cfg, A->ck, A->ck_O, fr, A->ck_fc, ...);
    A->ck_pending = 0;
}
A->ms_flush += host_ms() - A->t_start;
A->fin->store(1, std::memory_order_release);
```

The `fin` atomic and the prompt join at the enqueue site are both present on
`unify` (`pipeline.cuh:5691`) — they still reclaim the spare buffer set and
copy the flush's stats back promptly — but the checkpoint no longer waits for
them. **So `a025c32`'s half 2 is not merely present, it is superseded by the
commit the plan already scheduled as item 6.**

#### What is NOT established

The code reading above is conclusive about the *fixes*. What it does not show
is that the **composed** tree survives the window, and that is a question
about item 6 rather than item 7: with `--cof-async` the first in-loop
checkpoint is now written by the flush thread, and the window `a025c32` is
about is precisely "after the first flush's relations, before any checkpoint
past the seed".

The ordering argument is sound — `pipe_try_checkpoint` calls
`cofq_writer_wait(O)` before `pipe_checkpoint`'s fflush/fsync/tell, the
relation writer is the only appender, and flushes are strictly serialised, so
`rel_bytes` is the real file size at a quiescent moment — and item 6's own
crash gate did kill a band mid-flush and resume it `cmp`-identical. But that
kill landed *past* the first in-loop checkpoint, so it did not enter this
window.

**Owed: one gate — and it already exists, in the commit message's own
words.** **[run 2026-12-02 with item 9; it passes on `unify`.]** `a025c32` says the bug was "Found by instcheck's kill -9 case", and
that case is `bench/instcheck.sh:109-118` in our tree, waiting to come across
with item 9:

```sh
if start_mid_band "$TMP/o.k1" --qrange $Q --instances 2 --relations "$R"; then
    kill -KILL $pid; wait $pid 2>/dev/null || true
    st=0; run "$TMP/o.k2" --qrange $Q --instances 2 --relations "$R" || st=$?
    same_as_ref "resume after kill -9" "$TMP/o.k2" $st
else
    bad "kill -9 mid-band" "band never reached both .part files"; ...
fi
```

**It lands in the window by construction**, which is why it found the bug in
the first place: `start_mid_band` returns as soon as both `.part` files are
non-empty — that is the first cofactor flush, seconds in — and kills
immediately, while the first in-loop checkpoint is still `PIPE_CKPT_MS`
(30 s) away. It cannot pass vacuously either: it polls `kill -0 $pid` and
takes the `bad` branch if the band exited before writing relations.

So **the regression test for item 7 arrives with item 9**, which is the right
home for it — the gate travels with the port that owns it, rather than being
reinvented here. Nothing more to write.

**To run it sooner**, `ca9.sh` is in the scratchpad: the same window on a
single-instance C194 logI 16 band, for both `--cof-async` and
`--no-cof-async`, with the liveness assertion reporting **VACUOUS** rather
than passing, an explicit precondition check (`rel_bytes == 0` in the
sidecar, `.part` non-empty), and `--check-relations` over the whole `.part`
as the control for what a limit of 0 used to mean. It is blocked: the SSH
ControlMaster to turing has expired and reconnecting needs the user's own
authentication.

Either way this should be run before item 7 is called finished rather than
merely analysed — the same standard items 2 and 5 were held to.

### Item 8, done 2026-12-02 — ported and gated, and the measurement says DO NOT SHIP IT ON

**What carried and what did not.** `888e3ab` is two things. The **second
bucket array** does not carry: its point is to keep side 1's records resident
for `k_resieve_bucket`, which depends on `ade3ba2`'s fine-slice record format
(Phase 3, drop), and Kyle's resieve reads a side-0 record **index** instead,
not bucket records. The **VRAM slab model** does carry — he has no counterpart
— and that is what was ported, as three commits on `unify`:

- `1c6a9d4` `bench/vram_model.h`, host-only: `pipe_est_records`,
  `pipe_bucket_bytes`, `pipe_vram_model`, `pipe_slab_choose`. **The chooser
  takes free/total as parameters**, so the decision is testable without a GPU;
  `slabtest.cpp` gates it in `make slabcheck`, with three controls that each
  fail it. `slab.h` grew `_r` variants taking `perf_regions`.
- `7d80971` wires it into `run_pipeline` (`--slab-j` still wins, and a `tuned`
  entry suppresses it) and keeps `PIPE_RC_NOVRAM` distinct from `-1` so the
  band retries at the default plan instead of failing — §3.7's "small thing
  not to lose".
- `549c522` `PIPE_NOVRAM_FORCE`, compile-time fault injection, because that
  retry cannot be provoked on demand. `DEFS` already marks such a build as
  pricing and refuses `--relations`, so it cannot reach a shipping binary.

**The re-derivation against `bklay_base` that the plan note asked for.**
`pipe_bucket_bytes` does not estimate bytes any more; it builds the real
`bklay_make(cap, row_cap, sieve_skip, logI, log_region)` for the candidate
geometry, refuses it if `bklay_fits` says no, and sizes from
`bklay_slots_max`. The model also had to learn to count `--q-pipeline`,
`--resieve-scan` and both `--fill-ahead` forms, because those **degrade
silently rather than failing** (§3.7): a model that ignores them spends their
memory on a bigger slab, and the slab is never compared against what it cost.

**GATE: 8 PASS, 0 FAIL, 0 VACUOUS**, twice — first on a Tesla
V100-PCIE-16GB (sm_70), then re-run after the default flip on an **RTX 2080 Ti
(sm_75)**, nvcc 12.8.93, NRP. The chooser is silent without `--slab-vram`;
with it, it reported its decision and up-sized; the **default** reproduced the
pre-change binary's plan **and its relation file byte for byte**; the two
plans emitted **identical relations** (9,105 lines); the chooser left an
already unslabbed plan alone; and the forced-`PIPE_RC_NOVRAM` build retried at
the default plan and finished, exit 0, with a clean run's relation counts.

The two runs took **different rungs** — the V100's 15.8 GB reached unslabbed
(4x), the 2080 Ti's 11 GB only 2 x 16384 (2x) — so between them the gate has
exercised both, which `slabcheck`'s part 4b only asserts in the model.

**GEOMETRY IS WHY THE GATE IS c143 AT logI 16, AND THE FIRST VERSION WAS
VACUOUS.** The chooser raises `SLAB_PERF_REGIONS`, which raises `jmax`, which
is capped at `J` — so it can only act on a plan that is **already slabbed**.
c183 at logI 15 has area 2^29 against a 2^30 split trigger, so its plan is one
slab and there is nothing to up-size: that arm would have compared two
identical plans and reported PASS while testing nothing. The same trap one
level down: the test hook's `static` counter sat inside `run_pipeline_impl`,
which is `template <bool SLABBED>` — the up-sized attempt is unslabbed and the
retry is slabbed, so each got its own counter, the fault fired twice, and the
gate failed a correct product. The gate caught it; reading the hook had not.

#### The chooser is a MEMORY model being used to make a SPEED decision

It answers "does this fit", and is then trusted to have answered "is this
faster". On both cards available here it is **wrong by a wide margin**, with
identical relations and a run-to-run spread of 0.2%:

| card | L2 | c183, logI 16, default 4 x 8192 | the chooser's 1 x 32768 | cost |
|---|---|---|---|---|
| Tesla V100-PCIE-16GB (sm_70, 80 SM, 15.8 GB) | 6 MB | 347.6 / 348.2 ms/q | 475.3 / 475.0 | **+37%** |
| NVIDIA A10 (sm_86, 72 SM, 22.5 GB) | 6 MB | 248.2 / 249.3 ms/q | 388.5 / 388.9 | **+56%** |
| RTX 2080 Ti (sm_75, 68 SM, 11 GB) | 5.5 MB | 455.9 / 458.1 ms/q | 525.6 / 527.9 | **+15%** |
| RTX 4090 (`74fcba0`, `2,1147+`, I16) | 72 MB | fill 121, resieve 47 ms/q | fill 80, resieve 33 | **the gain it was built on** |

Three architectures, three generations, all with 5.5-6 MB of L2, all lose. The
card it was measured on has **twelve times** the L2. **The 2080 Ti loses least
because its 11 GB stops it at the 2x rung** — it up-sizes to 2 x 16384 where
the other two go all the way to one unslabbed plan, and 16384 is the next
point along the same sweep. The size of the loss tracks how far the chooser
gets, which is the curve showing up a third way.

**The slab sweeps, V100, relations identical at every point** (ms/q):

| job | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|
| c143 (alim 18M) logI 16 | 214.1 | **209.6** | 230.4 | 296.0 | 363.8 |
| c183 (alim 134.2M) logI 16 | — | **323.3** | 348.4 | 427.0 | 473.9 |
| c183 logI 15 | 100.3 | 91.4 | 90.4 | **89.8** | — |

Read the third row with the second: at logI 15 the *whole band* is 2^29, so
bigger is better all the way to unslabbed; at logI 16 the **slab area** passes
2^29 and it turns over. The optimum slab area on both of these cards is
~2^28-2^29 — which is exactly `SLAB_PERF_REGIONS << log_region` = 2^29.
**The default target is already at the optimum, and the chooser exists to walk
past it.**

**Two explanations tested and refuted, which is why this is stated as cache.**

- *Not the factor base.* `74fcba0`'s own message gives the mechanism — "every
  slab re-walks every bucketed entry, which dominates with a large factor
  base" — and that predicts a small-`alim` job losing and a large one winning.
  At **equal area** (both at logI 16) c183's 134.2M factor base degrades just
  as c143's 18M does. The mechanism is real; it is not what is binding here.
- *Not only the lost slab-level overlap.* Going unslabbed takes `--q-pipeline`
  from `12 slab(s), 3 q` issued ahead to `0 slab(s), 3 q`. But with
  `--no-q-pipeline` on **both** arms the penalty is **larger**, not smaller —
  8192 → 32768 costs +50% (363.2 → 544.2) against +36% with it. The penalty is
  intrinsic to the slab size; losing the overlap is on top of it.

**And the up-size changes which optional features run at all.** At 4 x 8192,
`--fill-ahead` reports `off, because this plan has several slabs per q`. At
1 x 32768 it switches **on** and takes **3.59 GB** for a second bucket array,
and steady-state device memory goes 3.44 → 12.45 GB. So the chooser does not
merely pick a geometry; it silently re-opens the §3.7 optional-grant question
on a different footing.

#### Decision, taken 2026-12-02: the chooser ships OFF

`00d8adb` inverts it. `--slab-fixed` is gone and
**`--slab-vram` is the opt-in**; nothing outside this unmerged series ever saw
either name, so there is one knob with one meaning rather than two with
opposite senses. This is a default, not a revert — the mechanism `74fcba0`
measured on the 4090 is real and the capability stays reachable, with `--help`
and `bench.h` both carrying the numbers and pointing at `bench/tune.sh` as the
way to find out whether a given card is a 4090 or a V100 about this.

**The feasibility half stays ON**, and that is the distinction the whole
finding turns on: the admission check, the `PIPE_RC_NOVRAM` retry and
`pipe_vram_model` itself are untouched and still run on every band. What is
off is only the *up-size* — the one place a memory model was answering a speed
question.

**The policy is now a predicate, `pipe_slab_vram_enabled()` in
`vram_model.h`, not a condition at the call site** — the call site is in
`pipeline.cuh` and needs a GPU to reach, so "off by default" would have been
untestable where it matters. `slabtest` asserts all four cases (default off,
`--slab-vram` on, `--slab-j` suppresses, a `tuned` entry suppresses), and
**sabotaging the predicate to return 1 fails `make slabcheck`** with
`the VRAM slab chooser is ON by default`. The GPU gate gained the same
assertion as its first, and its arms are inverted: the bare run is now the
control and `--slab-vram` the arm under test.

This is a **measured amendment to §3.7's conclusion**, in the opposite
direction to what that section argued. §3.7 says make the card-keyed `tuned`
defaults advisory to a free-memory check. For *this* parameter the right
order is the reverse: **slab size is a card PERFORMANCE property — which is
precisely what `tune.sh`/`tuned.c` is for — and free VRAM is only a
feasibility bound on it.** `tuned.c`'s key already carries
`card|cc|SMs|logI|J|region|nslab`, so a measured entry can say 8192 on an A10
and 32768 on a 4090, and the VRAM model's job becomes what it is actually good
at: refusing a plan that does not fit, and backing `--instances` off.

The rest of §3.7 is unaffected: the predictive model is still the only thing
that can size a geometry before anything is allocated, and `PIPE_RC_NOVRAM`
is still what `--instances` is built on.

**Caveats.** Three cards, all 5.5-6 MB L2, one job family, bands of 4-8
special-q (the relation comparisons used 8 q and 9,105 relations; the timings
are stable to 0.2% but are not full bands). **No card between 6 MB and 72 MB
of L2 was available** — A100, L40 and H100 requests all stayed `Pending` on
NRP — so the L2 reading is a hypothesis consistent with four cards, not a
fitted boundary. `turing`'s H200s would settle it and are the obvious next
measurement; if they behave like the 4090, the right long-term answer is a
`tuned` entry rather than a flag the operator has to know about.

### Item 9, done 2026-12-02 — the largest port, and most of it was not the port

`886777f`, `a6ad96b` and `80f5869` give `--instances N|auto`: N whole
pipelines on one GPU, the bounded band cut into N equal q ranges, each on its
own host thread with its own `NAME.inst<k>` .part and checkpoint, merged into
`NAME` in q order at the end — the file one pipeline would have written.
`NAME.instances` pins N and the band for a relaunch. Two commits on `unify`:

- `cb9bd0d` the types and the plumbing: `ckpt.h`'s instances manifest
  (`inst_split`, `inst_rel_path`, `inst_manifest_*`), `bench.h`'s
  `pipe_inst_one_t`/`pipe_inst_plan_t`, `runlog`'s per-thread tag and clock,
  **`--default-stream per-thread`** in the Makefile — without which every
  `<<<>>>` from every thread serialises on the legacy default stream and the
  whole feature is a slower way to run one band — and `instcheck.sh`.
- `8226fbc` the pipeline and the band split.

**THREE QUARTERS OF THE WORK WAS NOT IN THE THREE COMMITS.** They assume a
tree that `unify` is not, and the gaps are the interesting part.

**1. `resume_prepare` did not exist here, and `--instances` is built on it.**
`886777f` extracted the ~320 lines `bench_main` ran inline between taking the
lock and reading the band — `--restart`, the empty-`.part` heal, the
checkpoint and its fingerprint, the candidate file, the sampled
reconstruction, BOINC's automatic recovery — into a function on a `bench_cfg_t
*`, so it can run once per instance file. Kyle's tree still has it inline,
with a `goto resume_artifacts_ready` out of the middle of it.

Extracted here rather than taken from `main`, and the difference matters: a
normalised diff of the two blocks is **mechanical except for three
improvements Kyle has and we do not** — the fingerprint refusal now names the
cofactor method and `--cof-abort`/`--cof-rounds` among the things that change
it, the relation sample is skipped when the checkpoint records no relations
(his finding 138: it read the torn final line of a `kill -9` and refused a
sound resume of any crash before the first in-loop checkpoint), and
scale/allowance are restored through four separate `*_set` flags rather than
one. Taking `main`'s copy would have silently reverted all three. The
extraction keeps his, and folds the four flags into the one `*scale_restored`
out-parameter at the call site, where they are set together anyway.

**2. `bench_boinc_suspended()` did not exist here either.** A BOINC suspend
pauses only the thread that called `boinc_init`; under `--instances` that
thread is parked in a join and the sieving happens elsewhere, so each instance
polls and pauses itself at the special-q boundary. Ported into
`boinc_support.cpp` and `bench.h` with its `wd_active(0)` bracket, so a long
suspend reads as idle rather than as a stall.

**3. The slab chooser is OFF by default here (item 8), and `--instances auto`
reads it.** Upstream's rule is "two instances only when each still gets the
slab one would, AND two footprints fit": it calls the chooser at N=1 and N=2
and compares the rung. With the chooser off the plan is the default for any N,
so the rung test is vacuously true and only `fits` decides — which is the
right question there, and is why the auto rule still works rather than
degenerating. `pipe_slab_choose` gained an `ninst` parameter and a `fits`
output, and the headroom came out as `pipe_vram_headroom()`: **N instances
need N footprints and share ONE headroom**, because the margin is for the
display and the model's error, neither of which multiplies.

Gated host-side as part 4d of `slabtest`, with both halves controlled —
dropping the `* n` from the rung test makes two instances take the up-sized
plan in one instance's worth of memory, and dropping it from `fits` makes two
report that they fit where they do not. The fixture asserts it is not vacuous
(two default footprints must not fit the free figure it uses) before it
asserts anything else.

**4. The memory an instance holds back for its siblings went into three
admission checks, not one.** `pipe_inst_reserve()` is what stops the first
instance to reach an optional allocation taking what a sibling needs to start
at all: while any sibling's setup is outstanding, an optional claim must leave
its modelled footprint free. Upstream has two such claims (`--q-pipeline`'s
transform set and the optional second bucket array); the second does not exist
here, but `--fill-ahead` and `--slab-fill-ahead` do, and both are the same
shape — a claim that is turned **off, not refused**, when it does not fit. All
three carry the reserve now.

**5. Two smaller adaptations.** `pipe_inst_run_one`'s retry at the default
slab drops upstream's `c.dual_bucket = 0`, because here the second bucket
array belongs to `--fill-concurrent` and is mandatory there, exactly as
`run_pipeline`'s own retry already had it. And the print guard is declared and
taken **at the top of `run_pipeline_impl`, ahead of every `goto`** — put after
the declaration block, as it first was, a `goto done` from above it jumps past
initialised automatics.

**What did NOT need porting, and why.** `80f5869`'s watchdog half is already
here in a stronger form from item 4b (`c0b27b9`): `wd_bind(-1)` on the
`--cof-async` flush thread, `WD_SLOTS 5`, and the header already documents
`wd_bind(k + 1)` for instances. Its per-q sync abstraction is unnecessary —
this tree's q loop already uses `cudaStreamSynchronize(0)`, which is
per-thread-default-stream correct as written. Its other halves (the poly `N:`
line, the `--fill-rows` sentinels) are not item 9.

**Gated: `make instcheck` on a Tesla V100, 12 PASS / 1 SKIP, exit 0.**

```
PASS   one pipeline (reference)                 15804 relations
PASS   two instances                            15804 relations, identical
PASS   --instances auto (instances auto: 2)     15804 relations, identical
PASS   SIGTERM mid-band: drained, state kept    inst0/inst1 .part + .ckpt + .instances
PASS   resume after SIGTERM, --instances 1      15804 relations, identical
PASS   resume after kill -9                     15804 relations, identical
PASS   a different band is refused
PASS   --restart discards it and reruns         15804 relations, identical
PASS   an orphan instance file is refused
PASS   --target-rels runs one pipeline
SKIP   --device 1 (needs two GPUs)              1 visible
PASS   --instances 2 on a one-q band            36 relations, identical
PASS   default on a short band: one pipeline    instances auto: 1 (too short for two)
```

**`--instances auto` chose 2 on the V100 with the chooser off**, which is the
case point 3 is about: 15.46 GB free, two default footprints fit, and the band
was long enough. The short-band arm is the other side of the same rule.

**The kill -9 arm is item 7's owed regression test**, and it passes — that
item was closed on the strength of Kyle's code being stronger than ours, with
one gate outstanding, and this is it.

Also green on that card: `cofcheck.sh` **117 PASS / 0 FAIL**, plus
`ckptcheck`, `stopcheck`, `wdcheck`, `tunedcheck`, `tunecheck`, `sqgencheck`
(51/51), `walkcheck` (4/4) and `slabcheck` including the new part 4d.
`chunksimcheck` fails for want of `python3` in the container, which is
environmental and predates this change.

**Caveats.** One card, one job, a 6,000-wide band at 15,804 relations. The
`--device N` arm needs two GPUs and has never run. Nothing here has been
measured for SPEED on `unify` — upstream's 2,1147+ figure (two instances 73.5 s
against 80.5 for one, RTX 4090) is from our own tree before the merge, and the
fill and apply paths underneath it are now Kyle's.

### Phase 3 — drop, don't port

- `ade3ba2` fine slices — the *record format* is superseded (§4.1). ~~But keep
  the fine-slice **idea** for his index array, and **keep `91270ef`'s
  warp-cooperative scan**, which is what makes a slice-id index viable.~~
  **CLOSED 2026-12-03: that instruction was STALE and is withdrawn, not
  unfulfilled.** It was written expecting Kyle's resieve to carry a slice id
  that something would then have to scan, and a warp-cooperative scan is what
  makes scanning ~120 entries per record affordable. His index array turned
  out to hold the **exact** factor-base index, so there is nothing to scan
  and the scan has no object. `unify` therefore has no `k_resieve_bucket`,
  no `FINE_*`, and should not: `--resieve-scan` is present in `bench.h` and
  is the whole replacement. The audit flagged this because the plan said
  "keep" and the tree said otherwise; the tree was right. Keep
  the finding in `RESULTS.md` either way: 4.9 ms/q is the number
  `--resieve-scan` should be checked against on `2,1147+`.
- `8102ecb` ECM-not-rho for a 2LP side at lpb ≥ 35 — **[settled]** subsumed by
  his finding 125, which runs ECM on every side at every lpb (§5). Keep the
  finding in `RESULTS.md`: our 2,1147+ measurement (rational queue 31.6 → 11.5
  ms/q, 3,271 stuck records → 7, 33 relations gained) is independent
  corroboration of his ladder at the top end, on a job he does not have.
- `0e98c00` D=210 — hold pending the Phase 0 decision and a re-sweep.
- `4505bb4` B2-keyed watchdog warning — re-examine at D=60.

### Phase 4 — reconcile the documentation — **DONE 2026-12-02**

- **Renumber our findings 115 and 116 to 171 and 172.** Kyle has the longer
  continuous run and renumbering 56 of his is absurd. Add a line in
  `RESULTS.md` recording the renumber and the old numbers, so commit messages
  referring to "finding 115" stay traceable — otherwise `0e98c00`'s message
  points at Kyle's cado-gpu comparison.
- `STATUS.md`: take Kyle's structure (his is pruned and current to 2026-11-10;
  ours is the older unpruned format), then fold in rows for `--instances`,
  resume, poly validation and the BOINC recipe.
- Keep our `RUNBOOK.md` BOINC section; Kyle has no equivalent.
- **`--slab-vram` needs a `RUNBOOK.md` line** (item 8). It is the one flag in
  the tree whose default was set *against* the measurement that motivated it,
  so the risk is an operator turning it on because it sounds free. `--help`
  carries the numbers and points at `tune.sh`; RUNBOOK does not mention it at
  all yet. `README.md`, `STATUS.md` and RUNBOOK's existing `--slab-j` text are
  unaffected — that flag did not change.

### Phase 4, done 2026-12-02 — and reading the docs found a hole in item 9

All four bullets above are landed, as two commits on `unify` so the bisection
stays honest: **`38516f2`** the code fix below, **`0355def`** the documentation.
One bullet (the finding renumber) was already half done by item 1; the rest is
new, and writing it is what turned up the defect.

**What went where.**

- **`bench/RESULTS.md`** — the traceability note the first bullet asks for,
  in the file's own preamble. It records that **115** and **116** here are the
  cado-gpu comparison and its two kernel fixes; that the other tree's **116**
  (degenerate q-lattice) is **171**, with the three comments citing it —
  `poly.c`, `pipeline.cuh`, `skipcheck.sh` — renumbered; and that the other
  tree's **115** (ECM stage 2 at D=210) is **absent**, because `0e98c00` is
  held in Phase 3 and a number reserved for a finding that has not landed is
  worse than no number. It also records why this was done by hand: four
  comments in the tree cite a "finding 116" and only three were ours.
- **`RUNBOOK.md`** — our two sections, which Kyle's tree never had because he
  merged `greg/main` at `d5e9495` (2026-09-06) and both post-date it:
  `### Several pipelines on one GPU: --instances` and
  `## Building the NFS@Home BOINC binary`. Plus the `--slab-vram` paragraph
  item 8 owes, next to `--slab-j` in the size-limits section.
- **`bench/STATUS.md`** — Kyle's structure kept; four additions. `--instances`
  and polynomial input validation as paragraphs beside the resume paragraph
  they depend on; a pointer from the BOINC section to the build recipe, with
  the two reasons the Rocky 8 / CUDA 12.8 image is pinned (glibc 2.28 floor;
  last toolkit emitting sm_50-sm_70 for `GPU_ARCH=full`); and `--slab-vram`
  under "Slab planning", including why `vram_model.h` prices the four
  granted-at-start-up options as though each will be granted.
- **`README.md`** — the NFS@Home recipe pointer restored, and the cofactor
  width sentence corrected: it still said "3 limbs or 4" after item 4 landed
  `CF_LMIN` 2, and the `CF_LMAX=3` paragraph still described that build as
  carrying only 3-limb kernels. `case 2` is unguarded in all three width
  dispatches, so it carries both.

**THE DEFECT: `--resieve-scan` was admitted without reserving the other
instances' VRAM, and it is on by default.**

Four options in `run_pipeline_impl` are *granted against free memory at
start-up* rather than sized in advance, and switch themselves off rather than
failing: `--q-pipeline`, `--resieve-scan`, `--fill-ahead` and
`--slab-fill-ahead`. `vram_model.h` says so in its own header, and counts all
four in **every** instance's modelled footprint for exactly that reason. Item
9 added `pipe_inst_reserve()` to three of the four admission checks. The one
it missed is `--resieve-scan`, which is **finding 118 — Kyle's, and not in our
tree when `--instances` was written.** I ported the reserve to the three
checks our tree had and did not look for a fourth.

Instance setup is serialised, so instance 0 sees all of free VRAM. Without the
reserve it can grant itself a resieve-scan index — *the bucket array's size
again*, plus the pair list — out of instance 1's share. What instance 1 then
comes up short on is a **required** array, so the band fails where the design
intends the feature to switch itself off. `--fill-concurrent`'s second bucket
array had the same gap and is fixed with it; the model prices that one too.

**No gate could have caught it.** `instcheck` ran on a V100 with 15.46 GB
free, where every footprint fits twice over with room to spare; the reserve
only binds on a card that is tight. This is §7's risk written out — "any step
that resolves a conflict by taking both sides of a hunk needs the surrounding
convention checked, not just the hunk" — with the convention being *four*
checks rather than the three our tree carried.

**It is the second time in this merge that the shape of the port, rather than
its content, was the problem.** Item 9's own section records three things the
three upstream commits assumed and this tree did not have. This is the
mirror: a thing *this* tree had that those commits could not have known about.

**Three smaller things the sweep caught, none of which any gate reads.**

1. **`--cof-async` was documented nowhere outside `--help`** — not README,
   not RUNBOOK, not STATUS — although it is **on by default**, costs 0.15 GB
   of device memory on a C194 at logI 16, and silently falls back to the
   inline flush when that does not fit. An operator reading the RUNBOOK's
   "Stopping and resuming" would not have known a host thread was taking
   their checkpoints. Now in both RUNBOOK and STATUS.
2. **Two stale claims about `--fill-rows` at logI 16**, both from item 4b
   making that default the card's: STATUS's ahead-fill item still said flatly
   "**No row tier at I16**", and RUNBOOK still said "`--fill-rows 4` (at
   logI <= 15)". On a card with `FILL_ROWS_I16_MIN_SMS` (64) SMs or more
   both are false, and the second is the sort of thing an operator would use
   to decide whether a flag is worth passing. Both now carry the rule, the
   mechanism — the tier removes a one-thread walk whose cost is the same on
   any card, so the saving is a larger share of a shorter band — and the
   three measurements (neutral on a 48-SM 5070, −9.1% on a 128-SM 4090,
   fill −29% / wall −16% on a 132-SM H200).
3. **README's cofactor width sentence had not followed `CF_LMIN` 2**, and
   one of its numbers is now wrong rather than merely incomplete. It said
   "3 limbs or 4", and called `CF_LMAX=3` a build carrying only the 3-limb
   kernels whose "device code halves (8.99 MB to 4.02 MB)". `case 2` is
   unguarded in all three width dispatches (`cf_run_rounds_dyn`,
   `cof_enqueue`, `cf_run_side_dyn`) — only `case 4` sits behind
   `#if CF_LMAX >= 4` — so `CF_LMAX=3` keeps {2,3} out of {2,3,4} and drops
   one width of three, not one of two. **Measured rather than reasoned**,
   two `GPU_ARCH=61` builds of `unify`, `.nv_fatbin`: **8.97 MB → 7.74 MB,
   −13.7%.** The old figure is close enough to today's full build (8.99 vs
   8.97) that it was clearly the same measurement taken before `CF_LMIN`
   moved, which is what makes the stale half of it easy to believe.

**Gated on a TITAN Xp** (sm_61, nvcc 12.8.93, NRP; `c183.fb1` regenerated
in-pod to the manifest hash `b4534cb6`), because the VRAM fix is a real code
change and the documentation makes claims about what the gates cover:

```
make instcheck      12 PASS / 0 FAIL / 1 SKIP (--device 1, one GPU visible)
                    15,804 relations byte-identical across one pipeline,
                    two instances, auto (chose 2), SIGTERM resume,
                    kill -9 resume and --restart
make slabcheck      OK, including part 4d (N footprints, one headroom)
./cofcheck.sh       117 PASS / 0 FAIL, exit 0
```

The same three numbers item 9 got on a V100, so the fix moves nothing on a
card with room — which is exactly what it should do, and also why no gate
would have found the bug.

**And a rule for the timings that came over with the prose.** Every
`--instances` number in this tree's documentation was measured on the
pre-merge tree, where the kernels were slower — and a slower sieve leaves
*bigger* gaps for a second instance to fill, so those figures are an upper
bound here, not a prediction. They are labelled as such rather than dropped,
because the shape of the result (a second instance pays, a third does not, a
short band loses) is what an operator needs and that has not changed. The
2,1147+ row needed more than a label: the slab-size brake it describes
requires `--slab-vram`, which now ships off, so it documents a configuration
this build does not run by default.

### Phase 5 — validate

- **Every gate from both trees** on the merged tree: `cofcheck.sh`,
  `fillcheck.sh`, `skipcheck.sh`, `chunkcheck.sh`, `instcheck.sh` (ours),
  `abcheck.sh`, `qhcheck.sh`, `tunecheck.sh`, `tunedgate.sh` (his).
- A full band, relations byte-compared against **both** parents on the arms
  where the change set is meant to be output-identical.
- Where the §4.4 yield trade is accepted, byte-identity is gone by design and
  the acceptance test becomes relations-per-second at equal yield.

**DONE 2026-12-03, on an NVIDIA H200** (CC 9.0, 143,771 MiB, `GPU_ARCH=90`,
132 SMs) in `p_gpu_h200` on turing. The SM count is not incidental: 132 clears
`FILL_ROWS_I16_MIN_SMS` (64), so **the logI-16 row-tier default is live on this
card** — a coverage gap that a smaller part (an L4's 58 SMs) would have left
behind a branch nothing took.

**Two modules are load-bearing and one of them is not obvious.**
`cuda/12.9.1` **and** `py3/3.13.3-gcc-12.3.0`. The binaries are built under the
latter; without it every one of them dies at startup with
`GLIBCXX_3.4.30 not found` — including Kyle's, so a job that omits it tests
nothing while appearing to run. One whole job (522856) was lost that way, and
the ladder on top of it read the failures as "no launch reached the bound"
because that string is printed whenever the band fails at all.

**`bench` has no `--help`.** An unknown option prints usage and **returns 1 by
design** (`bench_main.cu:2527`). A startup canary must look for the usage TEXT
(`grep -q -- "--poly"`); checking the exit code aborts every job on a healthy
binary, which is how job 522858 died.

#### The bands: the merged tree reproduces BOTH parents, byte for byte

| arm | band | against | relations | sha256 (first 16) | verdict |
|---|---|---|---|---|---|
| A1 | c183, 288 q, logI 15 | `kyle/main`, both at own defaults | 13,438 / 13,438 | `51d61b7570266367` | **identical** |
| A2 | c143, 900 q, logI 13 | `kyle/main` | 139,417 / 139,417 | `12d2ea916964623e` | **identical** |
| B1 | c183, 288 q | `origin/main`, merged tree + our ECM pins | 13,450 / 13,450 | `e5f0a94b4330ac1e` | **identical** |
| B2 | c143, 900 q | `origin/main`, + our ECM pins | 139,420 / 139,420 | `c7c9f8223170bbca` | **identical** |

The pins are the whole of §4.4's trade: c183
`--cof-abort 0 --ecm-curves 12 --ecm-b1 200 --ecm-b2 6000`, c143 the same
without `--cof-abort`.

**Both controls pass, so arm B is not vacuous.** Pinning really does change the
merged tree's own output — 13,438 → 13,450 and 139,417 → 139,420 — which is
what makes "identical to `origin/main` once pinned" a result rather than a
coincidence of two runs that ignored the flags.

#### The gates

Thirteen gate scripts are the union of the two trees (`kyle` 12 ∪ `origin` 9),
and the merged tree has all thirteen — checked before any of them ran, because
a gate lost in a merge is invisible to every gate that survives.

| gate | result |
|---|---|
| `cofcheck` | **PASS** |
| `fillcheck` | **PASS** |
| `skipcheck` | **PASS** (needs a `BN_LIMBS=4` build) |
| `degradecheck` | **PASS** (needs a `PIPE_K=8` build) |
| `qhcheck` | **PASS** |
| `fbgpucheck` | **PASS** |
| `chunkcheck` | **PASS** at `--ecm-curves 384` — see below |
| `tunedgate` | **PASS**, 48 checks, busy guard stubbed |
| `instcheck` | **PASS, 14 of 14** on a two-card allocation (12 of 14 on one card) |
| `chunksimcheck` | both real arms **PASS** (50,038 and 50,035 checks); only the git-history control fails |
| `tunecheck` | **PASS, 142 of 142** on an idle node (102 of 149 on a loaded one — see below) |
| `abcheck` vs `kyle/main` | 35 of 36 arms identical; the 36th is the defect below |
| `mulcheck` `xfcheck` `fbgencheck` `sqgencheck` `walkcheck` `slabcheck` `ckpttest` `stoptest` `wdcheck` `tunedcheck` `fbtest` | **PASS** |

**`make check` stops at the first failing target, and that nearly cost nine
gates.** `tunecheck` is 5th of 14 (`Makefile:600`), so when it failed,
`mulcheck xfcheck cofcheck instcheck chunksimcheck fbgencheck sqgencheck
walkcheck slabcheck` and `fbtest` **never ran** — and Phase 5 names `cofcheck`
and `instcheck` explicitly. Reporting "make check failed at tunecheck" as one
result would have claimed coverage that did not exist. They were re-run
individually so that one failure cannot hide the next; that is how the
`instcheck` and `chunksimcheck` entries above were obtained at all.

**`instcheck`'s two `--device 1` arms need a second card, and they are the
two that matter most here.** On a `--gres=gpu:h200:1` allocation they fail
with `CUDA device 1 requested, but this process sees only 1 device` — an
allocation artifact, not a result. Re-run on two cards all 14 pass, and those
two arms are precisely what `dae6cca` fixed: CUDA's current device is per HOST
THREAD, so an `--instances` thread on a non-zero device is the exact shape of
that bug. `--device 1 --instances 2` is the arm that would have caught it.
Running them was not optional.

**`chunkcheck` needs the card's own curve count, and the shipped default is too
small here.** Its own header says to raise `--ecm-curves` on faster hardware;
measured on the H200, 48 and 192 curves never make a launch reach the 1000 ms
bound (the valve fires 0×), while 768 reaches 1641 ms. 384 is the value that
makes the gate test something. The alternative — lowering the bound with
`DEFS` — is exactly what the gate's own header warns makes it vacuous, and
this tree has already shipped that mistake once (CLAUDE.md, fifth review).

**`tunedgate` refuses (exit 2) if `nvidia-smi` lists any process on ANY card on
the node**, which on a shared cluster is routine. Stubbing only that query is
sound here because **every assertion in `tunedgate` is a byte comparison of
relations** — nothing in it is a timing measurement, so a neighbour's job
cannot change its answer.

#### `tunecheck` is the environment, and the control says so

102 of 149 with 47 `FAIL` lines looked like a merge defect until `kyle/main`
was run on the same node: **102 of 149, 47 FAIL lines, the same failure set.**
The only apparent difference between the two is a printed pretend-clock value
(1470 s against 1380 s) inside an assertion *both* trees fail.

The cause is visible in the logs: `one run takes about 0 s` and `load 23.00`.
`tunecheck` fakes a clock and a card, and on a node under load its fake bench
exits 1 sporadically, which cascades through assertions that count runs.

**Confirmed by running it on an idle, exclusive 48-core node: 142 of 142,
exit 0, zero FAIL lines — on the merged tree AND on `kyle/main`, 130 s each.**
So the gate is sound and the merged tree passes it; the 102 of 149 was the
shared GPU node and nothing else. (The check COUNT differs with load, 142
against 149, because some of its cases are themselves timing-gated — which is
the same sensitivity seen from the other side.)

**The first attempt at this measured nothing and said so cheerfully**, which
is worth recording because it is this project's most-repeated failure wearing
yet another costume. The trees are unpacked from tarballs that did not keep
the exec bit, so `./tunecheck.sh` returned 126 without running; the summary
then compared the two empty failure lists and printed `IDENTICAL failure
sets`. A green line out of a job where nothing executed. Invoked through
`bash` it runs, and the comparison now refuses to speak when both lists are
empty (`BOTH EMPTY -- either both clean, or neither ran`) rather than calling
that agreement.

#### The one real defect: `--target-rels` overshoots when both features are on

`abcheck`'s `c143.target` arm — 1 of its 36 — differs from `kyle/main`. The
file is a strict byte PREFIX of ours, so nothing is wrong, only **late**: we
sieve further past the target before noticing we have reached it. The matrix
isolates it exactly (c143, `--target-rels 100000`):

| build | defaults | `--no-cof-async` | `--no-q-pipeline` | both off |
|---|---|---|---|---|
| merged | **1627 q** / 252,115 rel | 1115 q / 172,906 | 1124 q / 174,312 | 1115 q / 172,906 |
| `origin/main` | 1154 q / 178,839 | 1115 q / 172,909 | 1146 q / 177,580 | 1115 q / 172,909 |
| `kyle/main` | 1115 q / 172,906 | — | — | — |

**It needs BOTH `--cof-async` and `--q-pipeline`, and only the merged tree
misbehaves.** `--no-cof-async` reproduces Kyle byte for byte at 172,906.
`origin/main` runs the same two features together and overshoots by 39 q; the
merged tree overshoots by **512**. So this is not our feature behaving as
documented — it is a regression in how the two interact, introduced by the
merge. Both flags default on, so a production run with `--target-rels` gets it.

**Nothing diverges — the files are nested.** Kyle's 172,906 lines are a byte
prefix of **every** merged-tree arm (252,115, 174,312 and 172,906 lines), so
the merged tree emits Kyle's relations, in Kyle's order, and then keeps going.
The four arms differ from one another in LENGTH ALONE. (`origin/main`'s files
are not prefixes of Kyle's, and should not be: that is §4.4's ladder, visible
here as 172,909 against 172,906 on the same q range.)

**What it is not.** `CQ_FLUSH` is `131072u` in all three trees. The async
early-join (`A.busy && A.fin->load(acquire)` → `cofa_wait`) is present and
identically placed in both `origin/main` and the merged tree, and absent from
Kyle's. The `--target-rels` stop test itself is byte-identical in all three.

**It is a REPORTING lag, not a yield loss, and the arithmetic says so
exactly.** Relations per q are identical across all three trees — 154.96,
154.97, 155.07 — so the merged tree is not working harder for the same output;
it is doing the same work and finding out late. The stop test reads `Q.nrel`,
which only advances when a flush is joined, and at the moment each build stops,
`Q.nrel` reads ~172,756 in all three. The gap between that and what is really
on disk is the whole defect:

| build | `Q.nrel` at stop | really found | lag |
|---|---|---|---|
| merged | 172,755 | 252,115 | **79,359 rel = 512 q** |
| `origin/main` | 172,758 | 178,839 | 6,083 rel = 39 q |
| `kyle/main` | 172,755 | 172,906 | 150 rel = **1 q** |

One batch is `CQ_FLUSH` 131,072 records, and the instrumented run below puts
that at **559 q** on this band — not the 661 q an earlier draft of this section
quoted, which came of dividing by a candidates-per-q figure derived from the
lag itself. So Kyle's count is current to within a single q, `origin/main`
trails by 6% of a batch, and the merged tree trails by **a whole one**. That is
the quantity a fix has to move, and it points at when the async batch is joined
rather than at the stop test, which is byte-identical in all three trees.

**Cofactor width and method are RULED OUT.** The matrix above varied them
along with the trees — merged runs ECM at 2 limbs, `origin/main` rho at 2,
Kyle ECM at 3 — and a flush's duration sets how long a batch stays in flight,
so they were a live suspect. Run on the merged tree alone, one variable per
arm:

| arm | width | method | stop | lag |
|---|---|---|---|---|
| defaults | 2 limbs | ECM | 1627 q | 79,360 rel = 512 q |
| `--cof-limbs0 3 --cof-limbs 3` | 3 limbs | ECM | 1627 q | 79,360 rel = 512 q |
| `--cof-rho` | 2 limbs | rho | 1627 q | 79,360 rel = 512 q |
| both | 3 limbs | rho | 1627 q | 79,360 rel = 512 q |

**Identical to the relation in all four.** Neither knob moves the lag at all.
(The two rho arms emit 252,118 against ECM's 252,115 and are not nested with
them — that is §4.4's three relations again, and it is the only thing in the
four that does move.)

**And the 512 is exact, not a rounded quotient.** The merged tree stops at
q 1627 and Kyle at q 1115; 1627 − 1115 = 512. At 154.96 rel/q the merged
tree's `Q.nrel` of 172,755 is the count at **q 1115** — precisely where Kyle
stops. So the merged tree's relation count is a faithful reading of the band
512 q ago, not a corrupted or partial one.

**Invisible to a fixed-`--nq` band, which is why all four band arms passed.**
Only `abcheck`'s `stop` case catches it. That is the argument for keeping
`abcheck` in the gate set even though it is the slowest thing here.

#### The mechanism: each parent holds one half of it

Instrumented on the merged tree (job 522867) — a line at every flush hand-over
and every join, plus a counter for which enqueue path each slab took. The
traced binary's relation file is byte-identical to the stock one's, so the
instrument is inert.

Neither parent can exhibit this, because neither has both halves:

| tree | `--cof-async` and its opportunistic join | `spec_enq` (`--q-pipeline`) |
|---|---|---|
| `origin/main` | yes | **absent, 0 hits** |
| `kyle/main` | **absent, 0 hits** | yes |
| merged | yes | yes |

In the merged tree the two meet in one `if`/`else if`, and the join sits in
the arm the speculative path skips:

```c
if (cfg->cofactor && nacc_s && spec_enq) {
    Q.n += nacc_s;                           /* --q-pipeline takes this ...  */
} else if (cfg->cofactor && nacc_s) {
    if (Q.n + nacc_s > Q.cap) { ...flush... }
    Q.n += nacc_s;
    if (A.busy && A.fin->load(acquire))      /* ... and reaches this only    */
        if (cofa_wait(&A, &Q)) ...;          /*     when the queue is full   */
}
```

`cofa_wait` is the only thing that copies the flush thread's `F.nrel` back
into `Q.nrel`, and `Q.nrel` is what the stop test reads.

**It is not that the join never runs. It runs 95 times, and never where it
helps.** `spec_enqueue` refuses only when `Q.n + bound > Q.cap`, so the host
arm is entered **only in the run-up to the next hand-over**. Over a 1,627-q
band, 1,532 slabs took the speculative path and 95 took the host path — and
those 95 sit against the two flush boundaries:

```
[lag] start  nflush=1 nq=555   handed=130952
[lag] join   site=2  nq=1066   Q.nrel=86424    <- 511 q after its own flush,
[lag] start  nflush=2 nq=1114  handed=130873      47 q before the next
[lag] join   site=2  nq=1626   Q.nrel=172755   <- 172755 >= 100000: stop
[lag] TOTALS spec=1532 host=95 oppjoin=95
```

**A join placed to recover a whole flush interval recovers the last 47 q of
it.** The same binary at `--no-q-pipeline` takes the host arm on every slab
(`spec=0 host=1122`) and joins **1 q** after the hand-over:

```
[lag] start  nflush=1 nq=555   handed=130952
[lag] join   site=2  nq=556    Q.nrel=86424
[lag] start  nflush=2 nq=1114  handed=130873
[lag] join   site=2  nq=1121   Q.nrel=172755
```

**That closes the arithmetic, and the 512 falls out of it.** Both arms hand
over flush 2 at the same q — 1114 — because the queue fills at the same rate
either way. Both stop at the join that follows, because 86,424 is under the
100,000 target and 172,755 is over it. Without `--q-pipeline` that join lands
7 q later, at 1121; with it, 512 q later, at 1626, which is 47 q short of
where flush 3 would have handed over. 559 − 47 − 7 = **505**, exactly the
1626 − 1121 the two arms differ by. All three trees stop with `Q.nrel` =
172,755 because it is the same flush in all three; the merged tree just takes
a whole interval to notice.

**The serialising join at the flush site never fires at all** — `site=1`
appears in no trace. It has nothing left to join: the clustered host-arm slabs
ahead of it always get there first. So the surviving update is not the
fallback the code reads as its backstop; it is the opportunistic one, firing
at the worst available moment.

**Second consequence, not in the symptom that was reported.** The same stale
`Q.nrel` feeds the BOINC progress fraction (`pipeline.cuh:6174`), so a
`--target-rels` workunit's bar sits one flush behind and advances in steps.
Different cause from 9z-m; the same thing a volunteer sees.

**A documentation casualty of the same merge, found while reading for this.**
`origin/main`'s comment on the stop test says the overshoot is "at most one
flush (~256 q here; **two under `--cof-async`, where `Q.nrel` also lags by the
flush still in flight**)". Kyle's copy lacks that clause, and **the merge took
his wording** — so the one sentence in the tree describing the interaction that
is now broken was deleted in the same change that broke it. And the clause was
right about the shape: `origin/main`'s own worst case is two flushes, which
its opportunistic join normally pulls back to one. In the merged tree two is
not the worst case — it is every flush, for the whole band.

#### The fix, measured

Hoist the join out of the `else if`, so both enqueue paths reach it:

```c
    }
    if (cfg->cofactor && A.busy && A.fin->load(std::memory_order_acquire))
        if (cofa_wait(&A, &Q)) { rc = -1; break; }
```

It cannot block — `cofa_wait` returns at once unless the thread has already
signalled `fin` — and it touches only `Q`'s scalar statistics, never the
device buffers a speculative enqueue has written at `Q.n`.

| arm | stop | `Q.nrel` | on disk | lag |
|---|---|---|---|---|
| stock, defaults | 1627 q | 172,755 | 252,115 | 79,360 rel = 512 q |
| **hoisted, defaults** | **1122 q** | 172,755 | 174,012 | **1,257 rel = 8 q** |
| hoisted, `--no-q-pipeline` | 1122 q | 172,755 | 174,012 | 1,257 rel = 8 q |

- the hoisted file is a **byte prefix** of the stock file: same relations, in
  the same order, fewer q;
- hoisted-defaults and hoisted-`--no-q-pipeline` are **byte-identical** —
  `--q-pipeline` no longer changes where the band stops, which is the property
  that was lost;
- the residual 8 q is the in-flight flush, which `--cof-async` owes by design.
  Kyle's inline build has 1 q because nothing is in flight; `origin/main` has
  39.

**THE STOP POINT IS TIMING-DEPENDENT, AND THE TABLE ABOVE SHOULD NOT BE READ
AS A CONSTANT.** The join fires when the flush thread has signalled `fin`,
which is wall-clock dependent, so the q it lands on moves between runs: job
522867 shows the first join at nq=559 in one arm and nq=557 in another from
the identical code, and the applied build stops at 1123 q where the
`lagpatch`-generated one stopped at 1122. The residual overshoot is the
in-flight flush and is 7-8 q; the file is a prefix either way. What is
deterministic is the property the fix restores -- defaults and
`--no-q-pipeline` agreeing byte for byte -- not the exact stop.

**APPLIED (`unify` 95950e7), and accepted over thirteen checks (job 522870).**
`pipeline.cuh` is
shared, so this reaches HIP; that is the decision taken, and nothing about the
change is platform-specific. The binary under test was verified to be built
from the accepted file before any of it was believed
(`sha256 84cf379bde45e2fd`, working tree and cluster alike).

- **The four Phase 5 band arms reproduce their stored reference files BYTE FOR
  BYTE** -- a1/a2/b1/b2, compared against the files kept from the Phase 5 run
  rather than re-derived, so a rebuild cannot launder a difference. Those four
  were byte-identical to *both* parents, which is what makes them the real
  regression test: a change that only moves where a `--target-rels` band stops
  must move nothing on a fixed-`--nq` band.
- **Six assertions on the defect itself, with a control.** The unhoisted build
  still overshoots to 1627 q (so the comparison is not vacuous); the fixed one
  stops at 1123; defaults and `--no-q-pipeline` are byte-identical; the fixed
  file is a byte prefix of the unhoisted one; and `kyle/main`'s file is a byte
  prefix of the fixed one, overshoot 8 q against 512.
- **`cofcheck`, `fillcheck` and `chunkcheck` green on the fixed tree.**
  `skipcheck` was left out deliberately: it needs a `BN_LIMBS=4` build and is
  about norm width, which this does not touch.

The patch and the instrumented reproduction stay in `merge-plan-tools/lagpatch.py`.

#### §4.4's yield trade, measured on one card

Better isolation than §6's bisection gave: same binary, same card, same band,
the three settings the only variable.

| band | cofactor stage | wall | relations |
|---|---|---|---|
| c183, 288 q | 2.21 → **2.90 ms/q** (+31% of the stage) | 106.70 → 107.07 ms/q | +12 (+0.089%) |
| c143, 900 q | 0.11 → 0.11 ms/q | 26.25 → 26.52 ms/q | +3 (+0.002%) |

Relations per second favour **Kyle's ladder** by 0.26% (c183) and 1.03%
(c143). **§4.4's direction holds and its magnitude does not travel**: our
extra effort cost +6.7% of wall on the card §4.4 was measured on and +0.35%
here, because the H200's cofactor stage is about 2% of wall. The wall deltas
are inside single-run noise on a shared node; the relation counts are exact.

So the trade is accepted as §4.4 states it, on a sharper measurement than
§4.4 had — **but it is one card, and a card where the stage being traded away
is nearly free.** On a part where cofactorisation is a real share of wall the
same +31% of the stage is a different decision.

#### Speed: the three trees, head to head (job 522911)

Asked for directly. One H200, three interleaved repeats so thermal and
tenant drift cancels, four arms per band, and **every arm's relation file
hashed and the matched pairs asserted byte-identical before any timing is
reported** — a speed comparison between trees emitting different relations is
not a comparison.

| band | arm | mean ms/q | spread | relations | rel/s |
|---|---|---|---|---|---|
| c183, 288 q | merged | **106.20** | 1.3% | 13,438 | 439.4 |
| | kyle/main | 109.74 | 2.4% | 13,438 | 425.2 |
| | merged + pins | **106.75** | 1.0% | 13,450 | 437.5 |
| | origin/main | 108.71 | 2.0% | 13,450 | 429.6 |
| c143, 900 q | merged | 26.50 | 0.7% | 139,417 | 5,845.6 |
| | kyle/main | 26.36 | 0.9% | 139,417 | 5,875.9 |
| | merged + pins | **26.34** | 0.8% | 139,420 | 5,880.5 |
| | origin/main | 37.85 | 1.2% | 139,420 | 4,092.8 |

**The merged tree is the fastest of the three on both bands, and on c143 it is
not close.** Against `origin/main` at identical relations it is **-30.4% ms/q
on c143** and -1.8% on c183; against `kyle/main` at identical relations,
**-3.2% on c183** and +0.5% on c143.

**The c143 win is Kyle's, in full, and the merge kept all of it.** `kyle/main`
is 26.36 against our 26.50 — the same number — while `origin/main` needs
37.85 for the identical 139,420 relations. Nothing we brought accounts for
any of that, and nothing we brought gave any of it back.

**The c183 win is ours, and it is the only place the merge beats BOTH
parents.** -3.2% against Kyle on byte-identical output, and the three repeats
do not overlap: ours 106.59 / 105.31 / 106.69 against his 111.09 / 108.44 /
109.69, so the gap is outside a spread that is itself 1.3-2.4%. The +0.5% on
c143 is inside it and should be read as no difference.

**What the defaults column says, which the matched pairs deliberately do
not.** At its own defaults each tree does different work, so relations per
second is the only fair reading: on c143 both merged and Kyle are ~+43% on
`origin/main`, and on c183 merged is +2.3% where Kyle is **-1.0%** — the one
place the merged tree beats both parents at their own settings, and it comes
from §4.4's extra ECM effort being nearly free on this card (the cofactor
stage is ~2% of wall here).

**Caveat, and it is not small: one H200, on a shared node.** Another tenant's
job (522558) had been running 19+ hours on `h200-4u-0-1` throughout. The
interleaving and the three repeats are what make the spreads meaningful;
every number above is "measured on one shared H200", not "measured on an
H200". The 0.5% and 1.8% figures are near that floor. The 30.4% is not.

#### The run-log gate's control passed on the cluster, and proved nothing

The third fix — `runlog_vwrite` emitting a record as one `fwrite` instead of
three stdio calls — ships with a control: `make runlogcheck
DEFS=-DRUNLOG_SPLIT_WRITE` restores the three-call form and must FAIL. On
macOS it fails hard. **In job 522919, on the H200 node, it PASSED** — 16,000
records, zero spliced. The gate reported `NOTE ... this arm proves nothing`
rather than counting it, which is the one thing that went right.

**My first explanation was the filesystem, and it was wrong.** The gate wrote
its scratch log into the source tree, which on the cluster is the shared
network filesystem, and the mechanism was plausible: each record ends in an
`fflush`, so a slow write holds the stream lock far longer than the gaps
between the three calls. **That comparison was never run** — the connection
dropped on exactly that command — and when it was, it refuted the idea:
local `/tmp` and the network filesystem both splice, at the same rate, on the
same host.

**It is core count.** The window the race needs is the gap *between* two stdio
calls, which is nanoseconds; it is entered by a thread genuinely executing at
the same instant on another core, not by timer preemption, which arrives
milliseconds apart. Measured:

| cores available to the process | 8 threads, 32,000 records |
|---|---|
| 20 (login node) | **6,592 spliced, 8,172 lost** |
| 8 (this laptop) | **7,265 spliced, 7,413 lost** |
| 1 (`taskset -c 3`) | **0 spliced, 0 lost** |

and on the compute node, 4 threads with one usable core: 0, 0, 1, 0 splices
over four runs. Nothing about the filesystem; everything about parallelism.

**So the control was changed to be unable to report success.** Built with
`-DRUNLOG_SPLIT_WRITE` it now exits non-zero whichever way it goes: **1** if
it reproduced the splice — the gate can discriminate here, which is what a
control is for — and **2** with an explicit message if it could not:

```
PASS   records 32000 ... spliced 0   lost 0   (8 threads on 1 core)
       the splice did not reproduce on this machine (1 core):
       runlogcheck CANNOT DISCRIMINATE here, and a passing
       `make runlogcheck` on it is not evidence.
```

Only the fixed build can exit 0. A machine that cannot run the race now says
so instead of handing back a green tick.

Three smaller changes with it: the thread count is 8 rather than 4; **a short
record count is now a FAIL rather than a printed note** (two spliced records
read back as one line, so the damage can appear purely as records that are no
longer there, and a run that lost a quarter of them while every surviving
line looked well-formed would have scored PASS); and the reported core count
is the **affinity mask**, not `_SC_NPROCESSORS_ONLN`, because the two differ
exactly when it matters — pinned to one core of twenty, the online count
points a reader at the wrong reason.

**All four outcomes verified on both platforms** (macOS 8 cores; Linux 20
cores and `taskset`-pinned to 1): fixed passes either way, control exits 1
where it reproduces and 2 where it cannot. Running it on Linux is also what
caught a build break — `sched_getaffinity` and `CPU_COUNT` are GNU extensions
that `-std=c11` hides, so the gate did not compile there until `_GNU_SOURCE`
was set.

**None of this touches `runlog.c`'s fix**, only the test and its make target,
so job 522919's GPU gates remain valid for the product; the one-second CPU
arm is what needs re-running.

**Closed.** The real `make runlogcheck` was then run both ways on Linux
directly (20 cores): fixed exit 0, control exit 1 having spliced 6,361 of
32,000. So the arm 522919 could not test is covered, and no re-run of the
batch job is needed.

#### Not covered

- One card model, two composites, two logI settings. logI 16 is still
  differentially untested, as it is in `origin/main`.
- The three concurrency fixes are applied and accepted (job 522919, ALL
  GREEN: wdcheck, cofcheck 3089s, **instcheck 724s**, chunkcheck, and all
  four band arms byte-identical to their stored references). Committed as
  `1606b01` and `f52e938` on `unify`, unpushed. The gated tree differs from
  the committed one only by `runlogtest.c` and the `runlogcheck` target --
  `runlog.c`'s fix is byte-identical in both.
- **All five review findings are now applied and accepted.** The two smaller
  ones went in as `c173c5f` (job 522938, ALL GREEN: build, ckptcheck,
  runlogcheck, **instcheck 722s**, c183/c143 band arms byte-identical).
  `g_warned_bucket_ovf`/`g_warned_td_trunc` are `std::atomic` with one
  `fetch_add` each, the budget still process-wide. **`ckpt.h`'s
  `PIPE_INSTANCES_MAX` bound is a no-op today and is recorded as one** --
  the constant is 4, so it is the same expression as the literal it
  replaces; its value is preventing drift, and the gate says so in a NOTE
  rather than under a PASS, because a gate on a tautology that "passes"
  says nothing.
- The `--target-rels` fix is applied and accepted (13 checks, job 522870), but
  only on this card and these two bands. It reaches HIP through `pipeline.cuh`
  and has not been run there.
- Whether the merged tree's advantage holds on another part. The c183 -3.2%
  is 3 points against a 1-2% spread on a shared node; it is consistent across
  three repeats but it is one card.
- Whether the hoisted join costs anything. It was measured for correctness
  (where the band stops, and what it emits), not for throughput — the two
  arms stop at different q, so their wall times are not comparable, and this
  was a shared node.
- `chunksimcheck`'s pre-fix control needs git history, which the unpacked
  trees on the cluster do not carry. Its two real arms pass there, and the
  control was verified separately on macOS (28 violations).

### Phase 6 — after the merge: symmetric algebraic polynomials (investigation)

**Requested 2026-12-02. An investigation first — report back before any large
change.** Deliberately after the merge: it touches the special-q lattice and
both sides' sieve, which is the area Phases 2-5 are still moving, and it would
be re-derived from scratch against the merged tree anyway.

**Where it comes from.** `gpusieve` (one-sided store sieving for the
factorization factory) has a symmetry optimisation —
github.com/gchilders/gpusieve, branch `boinc`, commit `6974596`, `absym.h`
plus `keep_root()` in `gpusieve.cu`. Even `f` (all odd coefficients zero) has
`F(-a,b) = F(a,b)`; reciprocal `f` (`c_k = ±c_{d-k}`, skew 1) has
`F(b,a) = ±F(a,b)`. So the special-q roots fall into orbits
`{r, -r, 1/r, -1/r}`, and gpusieve sieves only the least root of each orbit
and expands the pairs afterwards — half the work, a quarter for `x^8+1`.

**Why this tree cannot copy it.** gpusieve cares about one norm. cuda-sieve
sieves both sides, and the linear side `G(a,b) = a - m*b` has no symmetry:
`G(-a,b) = -a - m*b` and `G(b,a) = b - m*a`. A relation at `(a,b)` says
nothing about `(-a,b)` or `(b,a)`. Two symmetric polynomials would reduce to a
lower-degree pair, so there is nothing there either.

**The idea to test: put the special-q on the symmetric side and handle a whole
special-q orbit together.**

- *Even f.* The mirror `(a,b) -> (-a,b)` maps the lattice of root `r` onto
  that of root `-r`. With the mirrored reduced basis the `(i,j)` coordinates
  match exactly, so the symmetric side's sieve over `(i,j)` — bucket and
  large-prime hits included — is *identical* for `r` and `-r`. The other side
  is `x + m` on the same grid, sieved again with roots `-m mod p`.
- *Reciprocal f, skew 1.* The swap `(a,b) -> (b,a)` maps `r` to `1/r`; the
  linear side's second variant has roots `1/m mod p`.
- *Orbit of 4* (both symmetries, e.g. `x^8+1`): sieve the symmetric side once
  and the linear side four times.
- Each variant's survivors map back to their own `(a,b)`. No relation is found
  twice, but the canonical form and the `b > 0` normalisation need care.

**Expected gain**, `k` the orbit size, `A`/`R` the per-q sieve costs of the
two sides: a full sieve of both sides is `k(A+R)`, this is `A + kR` — about
25% at `k = 2` and 37.5% at `k = 4` **if** `A ≈ R`. If the linear side is
checked only at the symmetric side's survivors it approaches `(k-1)/k`.

**What the investigation must produce.**

1. **How this tree handles the two sides today, measured rather than assumed.**
   Which side carries the special-q and whether it can be the algebraic one;
   whether both sides are sieved over the full region or one is checked only
   at survivors; and where the time actually goes per special-q — lattice
   reduction, small-prime sieve, bucket fill and apply per side, survivor
   scan, cofactorisation. On a representative SNFS job. **The gain estimate
   must come from those numbers, not from `A ≈ R`.** This tree already has
   the instrument: `--td` decomposes the stage, and the band summary carries
   per-stage ms/q.
2. **The obstacles, named.** Holding the symmetric side's sieve result — a
   survivor bitmap or list — while `k` linear-side variants run, against GPU
   memory at large `I`; whether the mirrored basis really leaves the sieve
   region and the skew handling identical; and the interaction with
   special-q ranges, duplicate removal, checkpointing and output order.
3. **One or two real cases.** A degree-4 or degree-6 even or reciprocal SNFS
   poly with a linear poly, and `x^8+1` with a linear poly if feasible. A
   prototype or hack that shows the shared-sieve path agrees with the normal
   path — the same relation set over the same orbits, up to sieve-region edge
   effects — is enough. Report relations per second for both paths.
4. **A write-up**: feasible or not, expected speed-up by case, an
   implementation sketch, and the risks.

**Constraints, as given.** Nothing committed or pushed without an explicit OK.
The normal path's output is unchanged for non-symmetric polynomials. The
symmetric path is detectable and switchable off, like gpusieve's `-nosym`.
Symmetry is detected from integer coefficients only.

**One thing to settle early, because it decides the ceiling.** The gain is
`k(A+R) -> A + kR`, so it is bounded by how large `A` is relative to `R` —
and in this tree the per-q cost is not dominated by either sieve alone.
Phase 7's own decomposition on a 1080 Ti put fill at 212 ms/q and apply at
102 against a cofactor stage of 318: if cofactorisation does not shrink with
`k`, a 25% sieve saving is a much smaller wall saving. **Price it against the
whole q, not against the sieve.** That is the same error this project has
made twice before (a one-q band making a queued stage look like 59% of wall;
a primitive probe making one operation look like the bottleneck), and it is
worth stating up front rather than discovering again.

---

## 7. Risks

- **The silent merge is demonstrated, not hypothetical** (§2). Any step that
  resolves a conflict by taking "both sides" of a hunk needs the surrounding
  convention checked, not just the hunk.
- **Both sides' gates are output-identity gates.** They compare the tree
  against itself under different flags. They will not catch a merged tree that
  is self-consistently wrong — e.g. the record write and the apply read both
  taking the same wrong convention. The only checks anchored *outside* the tree
  are `cofcheck.sh`'s pinned relation counts and the comparison against
  las/CADO. Those are the ones that matter here.
- **Kyle's findings 163–170 are marked "gated on fat build, not yet installed"
  in `RESULTS.md`, yet several appear in commits** and `0a0ce96` enables
  sparse-apply by default on Ada and Ampere. Ask him which of those he
  considers production and which are experiments riding in the branch, before
  building on them.
- **The Metal port.** `metal-port` generates from `bench_kernels.cu`,
  `cofac.cuh`, `pipeline.cuh`, `td.cuh` and `bench_main.cu` — all five rewritten
  here. The record format change (§4.1), the per-side ECM config (§4.3) and the
  `bklay_base` addressing (§4.2) each invalidate generator anchors. That rebase
  will be the largest one that port has faced; its own notes say the
  2026-10-15 rebase of ~2,900 lines produced four silent failures. Budget for
  it separately and do not attempt it in the same pass as this.

---

## 7b. Where this stands, 2026-12-03

**Phase 0 is closed.** All three decisions are taken: Kyle's ECM B1 policy
(2026-12-01), Kyle's stage-2 60/SMEM, and `origin` as upstream with Kyle
picking the unified line up from there.

**Phases 1-5 are done and the review that followed is closed.** `unify`
carries four commits on top of the merge, **none pushed**:

| commit | what |
|---|---|
| `95950e7` | `--cof-async`: reach the opportunistic join from both enqueue paths |
| `1606b01` | `g_cof_peak`, `g_pipe_need_limbs` -> `thread_local` |
| `f52e938` | `runlog_vwrite` in one write, plus `make runlogcheck` |
| `c173c5f` | warn budgets atomic; manifest bound named |

All five review findings applied and gated; three cluster jobs green
(522870, 522919, 522938), `instcheck` among them.

**Measured:** the merged tree is the fastest of the three on both bands at
byte-identical relations -- **-30.4% ms/q against `origin/main` on c143**,
**-3.2% against `kyle/main` on c183**. One shared H200.

**Pushed 2026-12-03** to `origin/unify` at `c173c5f`, as a NEW branch:
`origin/main` is untouched and nothing was overwritten.

### The 26-commit audit, done 2026-12-03 — THREE items open, not none

`unify` is **50 commits ahead of `origin/main` and 26 behind**. The 26 was
audited one commit at a time. **Neither of the two obvious tools can do this
job**: SHA counting over-reports by 26, and `git cherry` marks 25 of 26 "not
present" purely because adapting a commit onto Kyle's base changes its
patch-id. What worked was mechanical and then manual — for each commit,
extract the identifiers it INTRODUCES (absent from its own parent: macros,
function names, CLI option strings), grep `unify` for those, then hand-check
every commit that came back partial, empty, or with no new names at all.

| classification | commits |
|---|---|
| **present in content** (replayed under a new SHA) | `0b82c70` `fb2f5c4` `886777f` `3289832` `0a561fb` `a6ad96b` `00e2c8a` `2a3dfb0` `6cdf791` `74fcba0` `76f319f` `a025c32` `80f5869` `dae6cca` `0a54b5a` |
| **deliberately dropped**, decision on the record | `bba2da8` (item 2, control-verified) `8102ecb` (subsumed by finding 125) `433d1ea` (item 5, measured: 0.002% fallback) `ade3ba2` `888e3ab` (record format superseded by `--resieve-scan`) `0e98c00` (Phase 0 item 2, today) `9479e2d` (PRAC: ours parked, Kyle's landed) |
| **OPEN** | `924e62b` (part) `4505bb4` `91270ef` |

Four that the mechanical pass could not settle, resolved by hand and all
four benign:

- **`80f5869`** introduced `FILL_ROWS_BY_DEVICE`/`FILL_ROWS_UNSET`; `unify`
  has the same rule under `f1de127`'s names `FILL_ROWS_CARD` /
  `FILL_ROWS_I16_MIN_SMS` / `fill_rows_dependents`. A rename, not a gap.
- **`dae6cca`** ("select the assigned GPU in every worker thread") has no new
  names at all. Its content is in `unify` twice over, arrived at
  independently: `cudaSetDevice` in the instance threads (`8226fbc`) and in
  the flush thread (`676d475`).
- **`bba2da8`**'s `kidx` does not exist in `unify` — Kyle's D=60 table is
  built differently, so the MSVC expression it fixes is simply gone.
- **`ade3ba2`/`888e3ab`**'s record format is absent *and should be*: Kyle's
  `--resieve-scan` (an exact index array) is present in `bench.h` and is the
  agreed replacement.

#### The three that are open

1. **`924e62b`'s `cf_ecm_s2_lo` is MISSING, and it is in no plan section.**
   Stage 2's first giant step is `v >= 1`, so it covers primes above `D/2`
   only; upstream folds `(B1, D/2]` into stage 1 instead and starts stage 2
   at `cf_ecm_s2_lo()`. `unify` still has the old `cf_ecm_stage2_plan`, which
   **returns 0 for `b1 < CF_ECM_D/2`** -- at D=60, B1 below 30.

   **CORRECTION, 2026-12-03: it is a loud refusal, not a silent loss.** The
   first write-up of this audit said B1 under 30 "loses stage 2 silently".
   It does not: the caller in `cf_ecm_dev_init` tests `!E->s2nv`, prints
   `cofac: empty ECM stage-2 plan for B1=%u B2=%u` and `goto fail`, so the
   configuration is refused with its own message rather than quietly running
   a weaker ECM. That claim was made from the plan function without reading
   its caller -- the same mistake as the filesystem explanation earlier the
   same day, and caught the same way, by going and looking.

   So the real shape is a **capability gap**: `origin/main` can run an
   `--ecm-b1` below D/2 and `unify` refuses it. Kyle's ladder starts at 100,
   so no derived default reaches it either way.
2. ~~**`4505bb4` is the Phase 3 action "re-examine at D=60".**~~ **CLOSED
   2026-12-03: ported.** `COF_S2NV_WATCHDOG_WARN 10000u` (giant steps)
   becomes `COF_S2_B2_WATCHDOG_WARN 600000u` (B2). **At D = 60 that is the
   same line** — 10,000 x 60 = 600,000 — so the warning fires on exactly the
   configurations it did before and nothing changes today. What changes is
   that moving D no longer silently moves the threshold, which is precisely
   what went wrong upstream when D went 30 → 210 and the warning began
   firing 7x later than it was calibrated to.
3. ~~**`91270ef`'s warp-cooperative scan: Phase 3 says KEEP it, and it is not
   there.**~~ **CLOSED 2026-12-03 as a stale instruction.** Kyle's index
   array holds the exact factor-base index, so there is no slice to scan and
   the warp-cooperative scan has no object. Phase 3's bullet is struck
   through with the reasoning; no code change. The tree was right and the
   plan was out of date.

**None of the three blocks the branch being reviewed.** All three block
`unify` becoming `main`.

**What has not happened:** `origin/main` is unchanged, so `unify` is a branch
for review rather than the upstream line; the 26-commit audit above; the D
re-sweep; Phase 6; and `MERGE_PLAN.md` and `merge-plan-tools/` are still
untracked in the `cuda-sieve` working tree.

### Reviewing the audit closures, 2026-12-03 — the port was correct and unreachable

`cf_ecm_s2_lo` (audit item `924e62b`) was ported onto Kyle's PRAC stage 1 and
reviewed before commit. **The arithmetic was right and the feature was dead
code.**

The fold itself holds up: with `top = min(B2, D/2)` stage 1 carries every prime
up to 30, stage 2 starts at `lo = max(B1, 30)`, and `q > 30` is what makes
`u` one of the eight baby residues — so every prime up to B2 is contributed
exactly once, and at `B1 >= 30` the generated plan is unchanged. `nv == 0` is
handled end to end, since the launch already dispatches `k_cofac<L,1,0>` on
`s2nv`.

**But nothing could call it.** `bench_main.cu` still carried the two guards the
old limitation needed, and the review found both:

| site | what it did |
|---|---|
| `bench_main.cu:723` | `if (b2 && (b1 < 30u \|\| ...))` — `--ecm-b1 20 --ecm-b2 2000` refused in the validator, one layer above `cf_ecm_dev_init` |
| `bench_main.cu:627` | derived `B2 = 0` below `B1 = 30` — `--ecm-b1 20` alone silently got no stage 2, with no diagnostic |

**The gate said so before the review did, and that is the useful part.** Job
522946 ran against the cofac.cuh change alone and failed both of its first two
arms with `exit 1` on BOTH the control and the fixed build — the signature of a
refusal that never reaches the code under test. A gate asserting a capability
is what distinguishes "ported" from "reachable"; a hash comparison cannot,
because the default path never goes near it.

Both guards are gone now. The derivation is uniform (`30*B1`, clamped only at
the B2 ceiling), and the validator's lower bound on B1 is removed — a B2 at or
below `D/2` folds entirely and reports 0 giant steps, which is stage-1-only ECM
by arithmetic rather than by a flag.

**Two of 522946's four failing arms were the GATE's fault, not the product's**,
and both are the kind that read as a result:

- `--relations /dev/null` makes `bench` open `/dev/null.lock` and die, so the
  B2-warning arm measured nothing on either side and both arms looked
  "silent" — a passing-looking symmetry produced by neither run happening.
- the control arm grepped for `empty ECM stage-2 plan`, a message the pre-fix
  build never reaches, because it refuses in the validator instead.

**Gate 522957 adds the two arms that were missing**, both of which the old
gate had no way to express: the derivation going `B2 = 0` → `B2 = 600`, and a
**fold-boundary arm** — `--ecm-b1 29` and `--ecm-b1 30` must give byte-identical
relations, since `lcm(1..29) == lcm(1..30)` and both put `lo` at `D/2`, so the
fold condition firing at 29 and not at 30 must change nothing. That is the arm
that would catch an off-by-one in `b1 < CF_ECM_D / 2u`. The fold being real is
pinned by the plan line itself: `B1 = 20` must report **10** prime powers
(`pi(30)`), not the 8 at or below B1.

**GATE 522957: ALL GREEN, zero FAIL.** The control and the fix sit one line
apart in its log, which is the whole finding:

```
pre   --ecm-b1 20 --ecm-b2 2000   exit 1  ... or B1 < B2 <= 10000000 with B1 >= 30
post  --ecm-b1 20 --ecm-b2 2000   exit 0  B1 = 20, 10 prime powers, B2 = 2000 (33 giant steps)
pre   --ecm-b1 20                 exit 0  B1 = 20,  8 prime powers, B2 =    0 (0 giant steps)
post  --ecm-b1 20                 exit 0  B1 = 20, 10 prime powers, B2 =  600 (10 giant steps)
```

8 prime powers is π(20); 10 is π(30). The fold is visible in the plan line
itself. The boundary arm gives `B1 29` and `B1 30` the same 58 PRAC ops, the
same 33 giant steps and byte-identical relations. Both reference bands are
unmoved at 13,438 and 139,417, and `cofcheck.sh` is **117 PASS / 0 FAIL**.

**`cofcheck.sh`'s `--ecm-b1 2 --ecm-curves 1` case held at 7 relations**, which
was the one pin this change could legitimately have moved: it used to get stage
1 alone because the derivation forced B2 to 0, and it now derives `B2 = 60` and
runs one giant step. It did not move, so there is nothing to re-derive — but
the premise behind it has changed, and the comment above it ("B1 = 2 with one
curve can split essentially nothing") is now true for a different reason than
it was written for.

**Two nits recorded, not fixed.** The watchdog's trigger moved to B2 while its
message still prints `s2nv` and compares it against a giant-step range, so
`--ecm-b1 600000 --ecm-b2 620000` prints *"334 giant steps/curve … is far above
the derived default (~50-560 steps)"* — a warning contradicting itself on a
launch 30x below the threshold it replaced. The quantity it is about is
`(B2 - B1)`, not B2; upstream's own fix for the D=30→210 move was to reweight
the giant-step count, not to re-key on B2. The stale `B1 >= D/2` claims in
`cofac.cuh` (lines 417 and 694) **were** corrected, because the second is the
only record of why a prime cannot fall silently out of the residue loop.

## 8. Shortest honest summary

Kyle's tree is ahead on nearly everything both trees touch, and the right move
is to build on his. Ours brings production robustness he has none of —
`--instances`, resume, input validation, BOINC — which ports cleanly except for
`--instances`. Three things need a decision rather than a merge: the ECM yield
trade, the stage-2 D, and who is upstream. One of his commits fixes a
correctness bug we are still shipping, which should land first regardless of
how the rest goes.

The one place ours has something his wants is the bucket record (§4.1): his
side-0 resieve index runs out on `2,1147+` and the obvious fix costs VRAM that
job hasn't got, which our fine-slice idea would halve. That is a contribution
to his design, not an argument against it.

---

## 9. Kyle's next nine, 2026-12-10

Written after section 8, which summarised the merge as it stood on 12-03.
Nothing below changes that summary's conclusions; it extends them to nine
commits Kyle pushed afterwards.

**The situation is not the one section 1 describes.** That was two trees 3.5
weeks and ~19k lines apart on an old base. This tree now *contains* Kyle's
`fd8094f` as an ancestor, and his nine commits sit directly on top of it, so
the shape is the ordinary one: upstream moved. We are 53 commits ahead of that
same base, his nine are new, and the merge base is exactly `fd8094f`.

**What has not changed is the section 2 hazard**, and it is now measured for
this specific pair rather than argued from the previous one.

### The nine

All performance on the shared hot path. None of it is a feature this tree has
to decide about; the decisions are about where it collides with ours.

| commit | what | his claim |
|---|---|---|
| `25cc8a4` | cofactorisation | 2-8% |
| `27f433a` | a test script only (`ab_r62.sh`) | -- |
| `cec862e` | co-residency, small resieve change | 3-6% |
| `7d95c4a` | rational-side fill | 8-10% r-side SNFS, ~3% a-side |
| `8bba396` | preparation | ~1% large jobs, 5-10% small |
| `c7f737b` | td and ecm | 3-5% |
| `8ba343b` `ce0be68` `88467db` | an Ampere flag, then tuning it | -- |

**His own `RESULTS.md` entries report the relations unmoved**, in byte-identity
tables covering 24/24, 36/36 and 8/8 rounds across `sm_86` and `sm_89` on three
jobs. Read the figures carefully: the `cofcheck.sh` 115/115 and `fillcheck.sh`
125/125 in that file belong to ONE of the ports documented there (the
`--norm interp` default promotion, dated 11-28), not to all nine. What the
record supports is the general claim -- he gates, and relation output is his
invariant too -- not a specific pass count for this range. **No gate in this
tree has been run against his nine.** This is his report, not our measurement,
and the distinction matters because the next section leans on it.

### The merge hazard, measured: 26 visible, 261 silent

`merge-plan-tools/hunkoverlap.py` takes both diffs against the common base, so
the hunks are in one coordinate system, and counts the two kinds of collision.
A conflict is the SAFE kind: git stops and a human looks. The dangerous kind is
two edits near enough to be about the same code and far enough apart that git
takes both without comment -- which is exactly how `sl` became a prime log on
one line and a slice id on the next.

```
python3 merge-plan-tools/hunkoverlap.py fd8094f main kyle/main 25

file                                   a     b  conflict  SILENT
bench/pipeline.cuh                   103   174        12     119
bench/cofac.cuh                       51    63         8     112
bench/bench_main.cu                   33    13         2      15
bench/slabtest.cpp                     4     3         3       6
bench/cofcheck.sh                      4     1         0       4
bench/STATUS.md                        8    18         0       3
bench/bench.h                         18     5         0       2
...
26 overlapping hunk pairs -- git CONFLICTS, a human looks
261 pairs within 25 lines but not overlapping -- git merges SILENTLY
```

**The silent kind outnumbers the visible kind 10 to 1**, and the two worst
files are the two this tree's own work is deepest in. Section 2's rule stands
unchanged, now with a number behind it for this pair: port, do not merge.

### Three places the nine land on `--sym`

`--sym` (section 6's Phase 6 investigation, landed 2026-12-04 as `4843a9a`)
gives a follower special-q the leader's reduced basis MAPPED, so the follower
reads the leader's bitmap, cursors, `plat` and `rowrt` verbatim and skips
side-1 *preparation*. Three of the nine touch what that rests on.

1. **`8bba396` adds `pl_transform_batch8` and `pl_qinv32`** -- a batched
   per-prime transform. That is precisely the work a follower skips. The two
   compose, and both still help, but **`--sym`'s measured saving was taken
   against the slower preparation**, so the ~24% at orbit size 2 is an
   overstatement until it is re-measured on his base. This is the honest risk
   to our own numbers, not to correctness.

2. **`cec862e` ("more work on co-residency") plus `--fill-s0-dyn`** -- a
   dedicated side-0 fill kernel on its own grid, whose own comment says it
   leaves 512 threads/SM, 24K registers and 100 KB SMEM free *for concurrent
   TD*. `bench_main.cu` refuses `--fill-concurrent` under `--sym` because it
   issues side 0 before side 1's bitmap exists and a follower has no side 1 of
   its own. **A new concurrency path is a new instance of that same question
   and needs an explicit decision.** Silence is the failure mode: the gate that
   takes the overlap options away is one `if`, and a new option that is not
   named in it is simply not covered.

3. **`--fill-u2`** upgrades side 0's records to interleaved `uint2 {rec, fbi}`.
   Side 0 only, and `--sym` shares side 1, so it should be untouched -- but a
   bucket-record format change is the exact class that produced the section 2
   corruption, so this wants checking rather than assuming.

### The finding numbers collide again

Section 1 records that both trees numbered a finding 115 and a 116. It has
happened again: his nine add findings 169-184, and this tree already has
Finding 169, 170 and 171. `RESULTS.md` is one of the 26 real conflicts.

### What does NOT need re-deriving

This tree compares every non-symmetric run against two frozen bands:
`a1.unify.rels` at 13,438 relations, sha256 `51d61b75…`, and `a2.unify.rels` at
139,417, sha256 `12d2ea91…`. They are the oracle for the hard requirement that
a non-symmetric polynomial is untouched, and their value is that they predate
the change under test, so regenerating them from a rebased build would be
circular.

If relation output really is invariant across his nine, which his own tables
assert and we have not checked, those two survive the replay unchanged and that
arm keeps working. **Verify rather than assume** -- but it is the expensive
thing to lose, so it is worth checking early rather than at the end.

### The plan, and the mechanic it got wrong

**The command below is kept because it is wrong, and the way it is wrong is
this document's own subject one level up: a history whose SHAPE was never
checked.**

```bash
git rebase --onto kyle/main fd8094f main     # DO NOT -- see below
```

`main` is not a line of 53 commits standing on `fd8094f`. It is a **merge**,
`6ecd776`, with two parents:

- `bcbce1d` -- our work *already* replayed onto Kyle's base: 22 curated
  commits, descending from `fd8094f`;
- `fb2f5c4` -- the old pre-merge line, which does **not** descend from
  `fd8094f`, and whose content was selectively ported into those 22.

So `fd8094f..main` is 52 commits, and half of them are the superseded
originals of work the other half already carries. The rebase swept them all
in and the first, `74fcba0`, conflicted in five files against changes that
were its own descendants.

The shape calls for the two ranges taken separately:

```bash
git checkout -b replay-20261210 kyle/main
git cherry-pick fd8094f..bcbce1d     # the 22 curated
git cherry-pick 6ecd776..main        # the 5 since the merge
```

**27 commits, not 53.** `git log --oneline fd8094f..main | wc -l` answers a
question nobody asked; `git rev-list --parents -1 main` is the one that
matters, and it costs nothing to run first. Note that the wrong number was
not a miscount -- it was the right count of the wrong set, which is why it
looked plausible.

Then:

1. the CPU gates: `make symcheck-gate`, `sqgencheck`, `cofcheck.sh`,
   `fillcheck.sh` -- his `cofcheck.sh` gained 81 lines in `c7f737b`, so the
   pinned counts are his now and ours have to be reconciled against them;
2. decide item 2 above before running anything with the new fill options on a
   symmetric poly;
3. the GPU arms (`sym5.sbatch`), which **cannot run until p6 is
   re-provisioned**: `symfix` was deleted on 12-06 and `oracle/c183.fb1` has to
   be restored from `~/row0/unify/oracle/` by hand, because it is `.gitignore`d
   and absent from every checkout.

### What this section is not

This is a reading of nine commit messages, their diffstats, the line ranges
they touch, the flags and `cfg` fields they add, and Kyle's own reported gate
results. **No commit of his has been read line by line here, and nothing has
been built or run** -- true as written, and superseded the same day by the
subsection below, which is what building and running it actually found.
The three `--sym` interactions above are identified from
the symbols and comments the diffs introduce, not from tracing his code; each
is a question to answer during the replay, not a defect claimed against his
work.


### What the replay found, 2026-12-10

Done: 29 commits on `replay-20261210`, built and gated on an H200 (CUDA
12.9.1, sm_90). `--sym` itself (`4843a9a`) is not among them yet.

**Fourteen of fifteen gates pass**, `cofcheck` at **120 PASS / 0 FAIL**.
The one failure, `tunecheck`, fails **identically on pristine `kyle/main`**
-- 103/51 on both trees, the failure sets differing only in one measured
duration -- so it is his new `--fill-gate-shift` card-default logic meeting
an H200's 50 MB L2, not ours.

**Four collisions, and the ratio is the lesson.** The section above measured
26 hunk pairs git would mark against 261 it would merge in silence. That 10:1
is what the replay then felt:

| what | how it was caught | cost |
|---|---|---|
| `cofq_init` gained `const int mixed[2]`; our `--cof-async` spare call kept the old arity | **nvcc**, immediately | minutes |
| his new `cf_run_rounds_mixed` ran ~14 operations on stream 0, including `cudaStreamSynchronize(0)`, and `cofq_flush` calls it | reading, before building | would have read relation counts the kernels had not written |
| his new `ckpt_fingerprint_matches` had one caller; our `resume_prepare` refactor extracted the block around it | reading, before building | would have refused resume to every volunteer holding a legacy `norm=interp` checkpoint |
| our `--cof-async` spare queue announced mixed width a second time | **`cofcheck.sh`**, which counts that line | gate failure that read as a correctness difference and was not |

The two middle rows are the 261. `k_cof_part_unpack3` appears three times in
`kyle/main`, zero times in our commit and zero times in the merge base --
there is nothing for git to mark, and nothing for a conflict to teach. Both
were found by reading his new functions and asking which of our changes had
an opinion about them; neither would have survived to a gate, because both
produce plausible numbers rather than errors.

The arity row is worth its own note in the other direction: it is the only
one the toolchain could catch, and it caught it in seconds. **Prefer
resolutions the compiler can check.** Passing `cfg->cof_mixed` to the spare
is not bookkeeping -- the spare must be initialised exactly as the primary
is, or the two halves of the double buffer disagree about whether side 0
runs mixed width, and which half a flush lands on decides how it factors.

**Three controls were invalid before one was decisive, and each failed in a
way that looked like a result.**

1. A `kyle/main` control scored 33 PASS / 36 FAIL and looked like evidence
   his tree was broken. `git archive` had already created `oracle/`, so
   `cp -a` nested it as `oracle/oracle/` and every run died on
   `cannot open ../oracle/c183.fb1`. **A dead binary scores a third of a
   working one, because every refusal assertion passes vacuously when the
   process exits non-zero.** Fixed: 118 PASS / 0 FAIL.
2. A revert probe removed only the mixed-width stream commit and reproduced
   the failure, which read as exoneration. It had left `cofq_flush` on
   `g_cof_stream` while the mixed path went back to stream 0 -- an
   inconsistent state that fails either way. **Reverting half of a pair
   tests neither half.**
3. The gate suite itself then ran against a tree still carrying that
   probe's revert, because `git checkout .` restores from the **index**, and
   the index still held it. The suite reported 14/15 about a tree missing
   the commit it was meant to validate. The re-run prints the threading
   count before it tests anything, so the artifact says what it covered.

**`--cof-chunk`-style count assertions deserve a word.** `cofcheck.sh`'s
mixed-width case prints `cmp mismatch` whichever of its four conditions
failed, and the one that failed was `got_mix = 1`. The relation files were
byte-identical throughout. A catch-all failure message on a compound
assertion sends you to the wrong half of the test; the fix was one line in
our code, found only by reading the gate rather than its output.
