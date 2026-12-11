# Tools used to verify MERGE_PLAN.md

Item 4a (`mz<2>` PTX), item 8 (the slab chooser), and Phase 5's
`--target-rels` lag.

Tracked here, as is `MERGE_PLAN.md`. Two of these stand in for tools that
live in Kyle's `work/` directory and are not in this repository; whether any
of them should be committed under `bench/` is his call.

| file | what it is | stands in for |
|---|---|---|
| `sim2.py` | word-exact Python emulation of the `mz_mul<2>` instruction sequence, checked against Python integers (366,575 products, 0 mismatches, including structured words) | nothing — written to check the derivation before spending a GPU |
| `l2mutants.py` | eight single-carry mutants of the `L = 2` chains; `multest` must FAIL on every one | `work/eomul/mutants.py` |
| `ptxalias.py` | scans generated PTX for a register written by one instruction of an inline-asm block and read as an input by a later one — the hazard the rejected `"=&r"` would guard against | `work/earlyclobber/aliascheck.py` |
| `sasscount.cu` | SASS instructions per `mz_mul<L>` product, a chain of 9 against a chain of 1 so the prologue cancels | the header's own quoted counts |
| `lagpatch.py` | patches `bench/pipeline.cuh` for the Phase 5 `--target-rels` lag: `trace` adds a line at every cofactor flush hand-over and every join plus a per-path slab counter, `fix` hoists the opportunistic `cofa_wait` out of the host-only enqueue branch, `fixtrace` both. Every `src.replace` is asserted | nothing — the defect is the merge's own |
| `slabchoosecheck.sh` | item 8's GPU gate for the free-VRAM slab chooser: 8 assertions, including `--slab-fixed` byte-identical to a pre-change control binary, and a forced `PIPE_RC_NOVRAM` retry. Reports **VACUOUS** rather than passing when the geometry leaves the chooser nothing to up-size | nothing — the host half is `make slabcheck` |
| `hunkoverlap.py` | counts, for two refs off one base, how many changed-line pairs OVERLAP (git conflicts, a human looks) against how many sit within N lines without overlapping (git merges them silently). The second kind is the section 2 hazard | nothing -- written to put a number on "do not merge" |

Run against a built tree on a CUDA host:

```
python3 l2mutants.py list
python3 l2mutants.py bench/cofac_arith.cuh 0 /tmp/m0.cuh
nvcc -std=c++17 -arch=sm_90 -O3 -ptx -o /tmp/t.ptx bench/multest.cu && python3 ptxalias.py /tmp/t.ptx
nvcc -std=c++17 -arch=sm_90 -O3 -cubin -Ibench -DL_WIDTH=2 -DNMUL=9 -o /tmp/s.cubin sasscount.cu
```

`lagpatch.py` works on a COPY of the tree and is not wired into any build:

```
cp -a unify lag-trace && python3 lagpatch.py lag-trace/bench/pipeline.cuh trace
( cd lag-trace/bench && make -j8 bench GPU_ARCH=90 )
```

`slabchoosecheck.sh` needs three binaries beside it in the build directory:
`bench` (HEAD), `bench.pre` (the commit before `7d80971`) and `bench.novram`
(`DEFS=-DPIPE_NOVRAM_FORCE`). It runs from `bench/` with `../oracle/` present
and takes no factor-base file — the FB is generated on the GPU at start-up,
which is how a field task runs.

**It is c143 at logI 16 on purpose.** The chooser raises `jmax`, which is
capped at `J`, so it can only act on a plan that is already slabbed; c183 at
logI 15 is a single slab and that arm would compare two identical plans and
pass while testing nothing.

```
NQ=8 ./slabchoosecheck.sh
```
