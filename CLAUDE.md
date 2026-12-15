# cuda-sieve — HIP port

Porting the CUDA NFS lattice sieve in `bench/` to HIP for AMD GPUs, targeting
distribution to BOINC volunteers on Windows and Linux.

## This machine
- AMD Radeon 780M iGPU, gfx1103, Windows 11.
- ROCm 10.0.0 at C:\rocm. hipcc uses MSVC as host compiler.
- Build from an x64 Native Tools Command Prompt for VS 2022.
- fp64 is very slow here and memory is a UMA carveout: this box is a
  CORRECTNESS vehicle only. Never draw performance conclusions from it.
  **Acknowledged, deliberate exception**: HIP_TUNING_PLAN.md item 6/7's
  slab-size work had no other AMD hardware to measure on, so it does draw a
  performance number from this box (SLAB_PERF_TARGET_LOG2=27 in slab.h) and
  ships it as the HIP build's static default. This is why item 7 (startup
  auto-calibration) exists at all -- so a discrete card measures and picks
  its OWN value at runtime instead of trusting this one -- and why
  HIP_TUNING_PLAN.md's own opening section caveats the number as
  "directionally suggestive for RDNA generally, not a substitute for a run
  on an actual RX 6800/7900/9070." The static default is still this box's
  number in every case calibration doesn't reach (below the trigger, or an
  explicit --slab-j) -- flagged here explicitly rather than silently, code
  review having found it in tension with the rule above.
  **Second acknowledged exception, 2026-12-13, at the user's request**: the
  post-101cbfc retune ships four defaults measured only here to every
  GFX_ARCH=all target -- `--sparse-apply` and `--norm interp` on,
  `--fill-s0-dyn` off at the default fill grid, `--instances 1` (that last
  one reverted to main's auto on 2026-12-14, when the build gained a
  per-thread default stream -- also timed only here). Same caveat
  as above: directionally suggestive, not a substitute for a discrete RDNA
  card. See "HIP default retune after the 101cbfc sync" for the numbers.

## Ground rules
- Do not modify the CUDA build without recording it here. The HIP port lives
  alongside it. This rule was written when the CUDA build was frozen outright;
  it is no longer frozen, so what follows is the authoritative list of what has
  been changed and how far each change was actually verified. **Keep this list
  current -- an unrecorded CUDA-side edit is the failure this rule exists to
  prevent, and a stale entry is nearly as bad.**

  | date | CUDA file(s) | change | verified how |
  |---|---|---|---|
  | 2026-09-05 | `pipeline.cuh` | soft-failure slab skip (bucket overflow / untrustworthy TD skip the slab instead of failing the band) | compiled and tested on an RTX 4090 on 2026-09-06, `make -C bench check` green, cofcheck.sh 51 PASS / 0 FAIL |
  | 2026-09-06 | `cofac.cuh` | ECM stage 2 on a shared denominator (`43ea104`) | RTX 4090: -4.46% algebraic queue, cofcheck.sh 51 PASS / 0 FAIL, relations byte-identical at logI 15 |
  | 2026-09-06 | `bench_kernels.cu`, `pipeline.cuh` | `ss_first` reduction work (`1b779b0`, `3a8049d`, `711cdaf`) | RTX 4090: -13.5% apply, cofcheck.sh 51 PASS / 0 FAIL, relations byte-identical at logI 15 |
  | 2026-09-11 | `cofac.cuh`, `pipeline.cuh`, `bench_main.cu`, `bench.h` | record-axis cofactor launch chunking (`--cof-chunk`, auto by default) + stage-2 watchdog warning, so a slow device cannot run one cofactor launch past its GPU watchdog | RTX 3090: cofcheck.sh 51 PASS / 0 FAIL, relations byte-identical across auto / one-launch / `--cof-chunk 16384`; occupancy cost curve measured (chunk at or above `blocks*threads` is free, below it costs up to +150%) |
  | 2026-12-13 | `td.cuh` (shared) | sync to main `101cbfc`: `TD_FULL_MASK`/`td_mask_t` for the 11 warp-intrinsic masks main added, and `TD_LAUNCH_BOUNDS(t,b)` for its four two-argument `__launch_bounds__`. On CUDA both expand to exactly the text they replace | preprocessor-level only: no NVIDIA compile on this box. HIP side: gfx1103 build and gates (see "Sync to main 101cbfc") |
  | 2026-12-13 | `cofac_arith.cuh` (shared, new in main) | line 15's device-code guard gains `\|\| defined(__HIPCC__)`; the PTX block's `__CUDACC__` (line ~297) left alone on purpose | CUDA preprocessor output unchanged (hipcc never defines `__CUDACC__`) |
  | 2026-12-13 | `bench.h`, `slab.h` (shared) | `\|\| defined(__HIPCC__)` on `bench_grid_product_u64`, the grid helpers and `norm_interp_shape_ok`; `SLAB_PERF_REGIONS` 8192 under `BENCH_HIP_BUILD` (CUDA branch keeps main's 32768 and comment) | CUDA preprocessor output unchanged |
  | pre-2026-12 (recorded 2026-12-13) | `boinc_support.cpp`, `bench.h` (shared) | `bench_boinc_log_gpu_assignment()` and its prototype: compiled into the CUDA build, never called there. The vendor check reads `BENCH_GPU_VENDOR` ("ATI" under `BENCH_HIP_BUILD`, else "NVIDIA"). Until 2026-12-13 its refusal message also changed the CUDA wording, to "a NVIDIA application ... not a NVIDIA one"; now restored to main's exact text via `BENCH_GPU_APP`/`BENCH_GPU_AN` | found by the 101cbfc sync's review; CUDA message text checked against `git show origin/main:bench/boinc_support.cpp`; no NVIDIA compile here |
  | 2026-08-31, `ea36810` (recorded 2026-12-14) | `bigint.cuh`, `plattice.cuh`, `prp.cuh` (shared) | `\|\| defined(__HIPCC__)` on `BN_FN`/`PL_FN`/`PRP_FN`; bigint.cuh's `BN_MULHI64` checks `__HIP_DEVICE_COMPILE__` before `_MSC_VER` (see "Header port") | CUDA preprocessor output unchanged (nvcc defines neither macro); HIP side by probe_headers.hip and every gate since |
  | 2026-08-31, `ea36810` (recorded 2026-12-14) | `platform.h` (shared) | `_udiv128` path gains `&& !defined(__clang__)` (hipcc's clang lacks the intrinsic); the portable fallback now aborts on `hi >= d` instead of returning a wrong quotient; `_WIN32`-only `bench_open_memstream`/`bench_close_memstream` shim | cl.exe never defines `__clang__`, so build_windows.bat still takes `_udiv128`; the abort is reachable only in the fallback; the shim is called only from fbgen.c's CLI worker. No NVIDIA compile here |
  | 2026-08-31, `ea36810` (recorded 2026-12-14) | `fbgen.c` (shared) | `#include "platform.h"`; `worker_main` uses the memstream shim under `_WIN32` | `worker_main` is inside `#ifndef FBGEN_LIBRARY`, and both CUDA builds compile fbgen.c with `-DFBGEN_LIBRARY`, so neither compiles the change; the Linux CLI keeps `open_memstream` |
  | 2026-09-01, `fed81eb` (recorded 2026-12-14) | `cofcheck.sh` (shared test script) | detects the build from `--help` ("select HIP device" / "select CUDA device", refusing if neither) and SKIPs `large B1 with derived B2` on HIP only | the CUDA arm runs that case as before; the new refusal fires only if `--help` prints neither line |

  The soft-failure entry was carried for a day as "UNTESTED ON NVIDIA -- not
  even compiled, only diffed line-for-line against the HIP version". That is no
  longer true: a k8s pod with a real RTX 4090 has since built and exercised it.
  **Coverage gap worth knowing**: every CUDA-side differential check above ran
  at logI 15, which is the default (`bench_main.cu`, `cfg.logI = 15`) and the
  only geometry cofcheck.sh exercises. `ss_first`'s magic==0 fallback carries
  roughly 0.2% of entries there; the heavy-fallback geometry (logI 16) was
  differentially tested on HIP but not on CUDA.
- Acceptance test: HIP build output must be byte-identical to the CUDA
  build's relations on the oracle jobs, with `make -C bench check` green.
  Since the 2026-12-13 retune the HIP default is `--norm interp`, which main
  documents as approximate (exact Horner fallback on steep spans). Compare
  against a CUDA card that also defaults to interp (sm_86/89/120), or pin
  `--norm horner` on BOTH builds; a Horner-default card (Turing, Hopper,
  A100) against the HIP default is not a valid identity test. c183 at
  logI 15 and 16 happened to be byte-identical either way.
- Warp width 32 is assumed throughout (`>> 5`, `& 31`, lane 31 broadcasts).
  Correct on RDNA under HIP; do not "fix" it.

## Known port work items
1. `fbgen_gpu.cu` uses cub::DeviceSelect::Flagged and
   cub::DeviceScan::ExclusiveSum -> hipCUB. CONFIRMED present in this ROCm
   install: C:\rocm\include\hipcub (rocprim backend), matching
   DeviceScan::ExclusiveSum / DeviceSelect::Flagged signatures. CMake config
   at C:\rocm\lib\cmake\{hipcub,rocprim} for find_package().
2. k_apply dynamic shared memory is gated on
   cudaDevAttrMaxSharedMemoryPerBlockOptin. AMD's per-workgroup ceiling is
   lower than NVIDIA's opt-in; verify the HIP attribute and expect
   log_region <= 14.
3. `__launch_bounds__` second argument means minBlocksPerMultiprocessor in
   CUDA but MIN_WARPS_PER_EXECUTION_UNIT in HIP. hipify does not translate
   it. Drop it for HIP and re-tune from scratch.
4. No static HIP runtime exists. The BOINC build links cudart statically;
   the AMD build must ship libamdhip64 with $ORIGIN rpath on Linux.
5. `cudaInitDevice` (bench_main.cu) has no HIP equivalent. Use hipSetDevice
   + hipSetDeviceFlags(hipDeviceScheduleBlockingSync).
6. HIP's __ballot returns unsigned long long; expect narrowing warnings.
7. __shfl_up_sync/__shfl_sync/__ballot_sync require a genuine 64-bit mask
   argument (static_assert(sizeof(MaskT) == 8) in amd_warp_sync_functions.h).
   CUDA's 0xffffffffu literal (32-bit) fails to compile under HIP -- every
   callsite in bench_kernels.cu and td.cuh using this idiom needs the mask
   literal widened to 0xffffffffffffffffull. Confirmed via probe.hip on
   ROCm 10.0.0 / gfx1103, ROCm clang 23.0.0git.

## Confirmed device limits (probe.hip, 2026-08-31, ROCm 10.0.0, gfx1103)
- warpSize = 32; gcnArchName = gfx1103.
- sharedMemPerBlock = smemPerMultiproc = optin smem limit = 65536 B (64 KB).
  No separate opt-in tier on this GPU (unlike NVIDIA's ~100 KB) -> log_region <= 14.
- hipMemGetInfo: 14.26 GB free of 14.41 GB total (UMA carveout).
- All warp intrinsics (shfl scan, ballot, popc, ffs, clz, umulhi, umul64hi)
  match CUDA's values bit-for-bit once mask literals are widened (item 7),
  including ascending lane order in the ballot mask -- td.cuh:647's
  assumption holds on RDNA under HIP.

## HIP macro reality (probe_macros.hip, 2026-08-31, hipcc on ROCm 10.0.0)
Confirmed empirically, both host and device compile passes:
- `__CUDACC__` is NEVER defined by hipcc, on either pass. Any code gated on
  `#if defined(__CUDACC__)` to add `__host__ __device__` (e.g. bigint.cuh's
  `BN_FN`, td.cuh's `TD_MOD_HD`) silently loses those qualifiers under HIP,
  making the function host-only and uncallable from device code. Fix:
  `#if defined(__CUDACC__) || defined(__HIPCC__)`.
- `__HIPCC__`, `__HIP__`, `__HIP_PLATFORM_AMD__` are all defined (both passes).
- `__HIP_DEVICE_COMPILE__` is defined only in the device pass (HIP's analogue
  of `__CUDA_ARCH__`, which HIP never defines). Fix for device/host intrinsic
  branches (e.g. bigint.cuh's `BN_MULHI64`, td.cuh's `td_mod_magic`):
  `#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)`.
- `_MSC_VER` IS defined in hipcc's device compile pass on Windows (not just
  host) -- confirms bigint.cuh:235's existing `#elif defined(_MSC_VER)`
  branch would otherwise be reached from device code and call a host-only
  function (`bench_mulhi_u64`); the device-pass check above must come first.

## CPU-only tool build notes (Phase 2, not a HIP issue)
- MSVC's cl.exe cannot build the standalone `fbgen`/`fbtest`/etc. CLI tools:
  fbgen.c's non-library CLI path `#include`s `<pthread.h>` (guarded by
  `#ifndef FBGEN_LIBRARY`, so bench.exe's in-process library-mode build,
  which build_windows.bat already proves works, never hits this).
- Strawberry Perl (installed for hipify-perl/ROCm scripts) bundles a full
  MinGW-w64 toolchain at C:\Strawberry\c\bin (gcc, g++, mingw32-make,
  winpthreads' pthread.h) -- not on PATH by default. Using it ONLY for
  standalone CPU-only tools (fbgen.exe, fbtest.exe), never for bench.exe
  itself (which stays on cl.exe+hipcc per build_windows_hip.bat, to avoid
  mixing CRT/ABI between MinGW and MSVC in one link) is safe and doesn't
  touch the CUDA build.
- `mingw32-make CC=gcc CXX=g++ fbgen fbtest` against the existing Linux
  Makefile gets further than expected -- poly.o/primes.o/fbgen.o all build,
  it only fails at final link with `undefined reference to open_memstream`
  (fbgen.c:867, inside the CLI worker path, `#ifndef FBGEN_LIBRARY`).
  `open_memstream` is a POSIX/glibc extension MinGW-w64's runtime doesn't
  provide. Needs a small Windows shim (e.g. a temp-file-backed or
  growable-buffer FILE* substitute, in the spirit of platform.c's existing
  `#ifdef _WIN32` shims) before the standalone fbgen.exe CLI can build on
  Windows. NOT yet fixed -- deferred, since it blocks only Phase 6's
  fixture-generation convenience (producing oracle/c183.fb1, fbase.m16),
  not the HIP device-code port itself.

## __CUDACC__ audit: two more hidden instances found compiling bench_kernels.hip
Phase 3's header probe only exercised bigint.cuh/td.cuh's arithmetic helpers,
not the kernel-definition sections further down in the same files -- it
missed that td.cuh has a SECOND `#if defined(__CUDACC__)` (was line 115,
guarding lines 118-919, effectively the entire rest of the file:
k_tdsmall_advance, TD_GROUP_W/TD_SCAN_BLK, k_group_counts, k_scan_pass1, and
more) that would have silently deleted almost all of td.cuh's device code
under HIP -- not a wrong-branch bug like the ones Phase 3 fixed, a
missing-code bug. Same bug, same fix (`|| defined(__HIPCC__)`), found by
actually trying to compile bench_kernels.hip rather than by more reading:
- td.cuh:118 (and its closing #endif at 919)
- cofac.cuh:881 (and its closing #endif at 2710) -- guards essentially the
  entire cofactorization kernel section
- bench.h:750 and :760 -- guards bench_grid_product_u64's __host__ __device__
  qualification and, entirely, bench_grid_thread_x/bench_grid_stride_x
  (called from nearly every kernel's grid-stride loop)
- slab.h:13 -- SLAB_HD macro, same __host__ __device__ pattern as BN_FN/PL_FN
Exhaustively grepped the whole bench/ directory afterward (not just the
files already touched) -- confirmed every __CUDACC__ occurrence anywhere in
the tree now also checks __HIPCC__. Lesson: `grep -rn __CUDACC__` across the
WHOLE directory should have been step one of Phase 3, not incremental
discovery through compile errors -- reading a file's outline is not a
substitute for actually compiling it end to end.

## Header port: DONE (bigint.cuh, td.cuh, plattice.cuh, prp.cuh)
Fixed in place (not forked -- low-churn, correctness-critical, nvcc's
untouched #else/non-matching branch reproduces prior CUDA behavior exactly):
- bigint.cuh: `BN_FN` macro now checks `__HIPCC__` too (was silently
  dropping __host__ __device__ under HIP, making every bn_* function
  host-only). `BN_MULHI64` now checks `__HIP_DEVICE_COMPILE__` before
  `_MSC_VER` (device pass was falling into the MSVC host branch).
- td.cuh: same two fixes, for `TD_MOD_HD` and `td_mod_magic`'s internal
  `__CUDA_ARCH__` branch.
- plattice.cuh, prp.cuh: same `__HIPCC__` fix for `PL_FN`/`PRP_FN` -- read in
  full, confirmed no other CUDA-specific content (pure arithmetic).
- platform.h: `bench_div_u128_u64`'s `_udiv128` MSVC intrinsic is not
  implemented by hipcc's clang even in MSVC-compatible host mode (confirmed:
  `__umulh`/`_umul128` in the other two functions in the same file ARE
  supported, only `_udiv128` is not) -- added `&& !defined(__clang__)` so
  HIP falls back to the existing portable bit-shift division, unaffected for
  real cl.exe (which never defines `__clang__`).
- Validated by `hip-probe/probe_headers.hip` against the real header files
  in place (via `-IC:\dev\cuda-sieve\bench`), calling BN_MULHI64 the same
  way the real code does (through a `BN_FN`-qualified helper, matching
  `bn_divmod_u32_pre` at bigint.cuh:270-275) -- all 6 checks pass bit-exact
  (BN_MULHI64, bn_add, td_mod_magic via the real td_magic_build, pl_invmod,
  m_sprp2 on both a prime and a composite).
- Note for later device TUs: calling a macro that resolves differently per
  compile pass (like BN_MULHI64) is only safe from a `__host__ __device__`
  (BN_FN-style) function. Calling it directly from a bare `__global__`
  kernel does NOT work under HIP -- clang's dual-pass model checks call
  validity against the callee's per-pass resolution even in passes that
  don't codegen the caller, which nvcc's split front end does not do. Not
  currently an issue (real usage is always through BN_FN helpers) but worth
  remembering if new device code calls these macros directly.

## bench_main_hip.cpp: compiles clean (Phase 4a)
Forked from bench_main.cu (hipify-perl first draft, hand-tuned) rather than
#ifdef'd in place, per the file-strategy split -- real logic differences,
not just renames. Three hand fixes beyond hipify-perl's mechanical
cuda*->hip* renames:
1. Device init: HIP has no cudaInitDevice() equivalent at all. Replaced the
   CUDART_VERSION-gated cudaInitDevice/legacy-fallback branch with a single
   unconditional select-then-set-flags-then-verify sequence (hipSetDevice,
   hipSetDeviceFlags(hipDeviceScheduleBlockingSync), hipGetDeviceFlags to
   confirm) -- this is what the CUDA build's own pre-12.0 fallback already
   did for device 0 only; generalized here to any device ordinal since HIP
   always selects first regardless of device number.
2. HIP_VISIBLE_DEVICES replaces CUDA_VISIBLE_DEVICES in the device-count
   mismatch error message.
3. Version-string print: HIP's driver/runtime version integer is NOT CUDA's
   major*1000+minor*10 encoding, and does not obviously match
   HIP_VERSION_MAJOR*10000000+MINOR*100000+PATCH from hip_version.h either
   (observed 70260201 from probe.hip vs. 71526333 computed from this
   install's 7.15.26333) -- printing raw integers instead of a fabricated
   decomposition.
Compiles clean standalone with hipcc (`-DCF_LMAX=4 -DBN_LIMBS=12
--offload-arch=gfx1103`, plus the usual --rocm-device-lib-path) -- only
CRT-deprecation warnings (fopen/sscanf/getenv), same as any MSVC build
without -D_CRT_SECURE_NO_WARNINGS (build_windows_hip.bat will pass it,
matching build_windows.bat).

## fbgen_gpu.hip: compiles clean, zero warnings (Phase 4b)
Forked from fbgen_gpu.cu. Unlike bench_main.cu, hipify-perl's mechanical
pass alone was sufficient -- no hand fixes needed. Confirms hipCUB really is
a drop-in match for this file's cub:: usage (DeviceSelect::Flagged,
DeviceScan::ExclusiveSum), and that __constant__ globals + HIP_SYMBOL() +
hipMemcpyToSymbol work exactly as hipify-perl auto-generates them. Compiled
standalone in -DFBGEN_GPU_LIBRARY mode (the mode bench.exe actually links)
with zero errors AND zero warnings.

## bench_kernels.hip: compiles clean (Phase 4c) -- all three device TUs done
Forked from bench_kernels.cu. Fixes beyond hipify-perl's mechanical pass:
1. The four sync-mask literals (3 in this file, matching CLAUDE.md's earlier
   probe.hip finding; a 4th at line 620 was missed on the first pass due to
   different capitalization, `0xFFFFFFFFu` vs `0xffffffffu` -- caught by
   grepping case-insensitively across ALL of bench/ afterward, not just this
   file).
2. `__launch_bounds__(512, 3)` dropped at all three kernel sites (k_fill_l1,
   k_fill_l2, k_apply) -- CUDA's tuned minBlocksPerMultiprocessor=3 has no
   meaning under HIP (2nd arg = MIN_WARPS_PER_EXECUTION_UNIT there), and this
   session is explicitly a correctness pass, not a performance one (ground
   rules: this box is a correctness vehicle only). Re-tuning from scratch
   for gfx1103 is future work, not done here.
3. #include "cofac.cuh"/"pipeline.cuh" -> #include "cofac_hip.cuh"/
   "pipeline_hip.cuh" -- see below, these needed forking, not in-place fixing.

**cofac.cuh and pipeline.cuh were RECLASSIFIED from "shared, in-place fix"
to "forked" mid-phase.** Initial plan (matching bigint.cuh/td.cuh/
plattice.cuh/prp.cuh) was to just fix their __CUDACC__ guards in place.
That was wrong: unlike the four pure-arithmetic headers, cofac.cuh and
pipeline.cuh are full of DIRECT cuda* API calls (cudaMalloc, cudaFree,
cudaEvent*, ...), not just __CUDACC__-gated __host__/__device__ macros --
confirmed by trying the in-place fix first and hitting "undeclared
identifier 'cudaFree'" deep in cofac.cuh once the guard fix let the compiler
reach that code. Reverted the in-place edit, forked instead:
- `cofac_hip.cuh`, `pipeline_hip.cuh` -- hipify-perl output, ZERO hand
  fixes needed for either, including cofac.cuh's two __CUDACC__ kernel-
  hiding guards (see the audit note above): hipify-perl rewrites
  __CUDACC__ -> __HIPCC__ outright (not `||`-adds it) when forking a file,
  which is correct for a HIP-only fork and is why fbgen_gpu.hip/
  bench_kernels.hip needed no manual __CUDACC__ audit of their own --
  hipify-perl already handles it whenever it's run on a file at all. The
  manual `|| defined(__HIPCC__)` fix is ONLY needed for files that stay
  shared between both builds unforked (bigint.cuh, td.cuh, plattice.cuh,
  prp.cuh, bench.h, slab.h).
- cofac.cuh and pipeline.cuh themselves are back to byte-identical original
  (confirmed via `git diff`, empty) -- fully untouched, as the ground rules
  require for files not actually forked.

**Phase 4 (all three mandatory device TUs) is done**: bench_main_hip.cpp,
fbgen_gpu.hip, bench_kernels.hip all compile individually with zero errors.
Next: build_windows_hip.bat and the first real link.

## Phase 5: FIRST LINK, AND A REAL PIPELINE RUN ON GFX1103 -- WORKING
`bench_hip.exe` links with zero errors via `build_windows_hip.bat` (new,
mirrors build_windows.bat's structure: same host C objects via cl.exe, same
CF_LMAX knob, hipcc in place of nvcc, --rocm-device-lib-path threaded
through, /MT + a note that there's no static HIP runtime to link against
the way --cudart static works for CUDA -- ship C:\rocm\bin's DLLs alongside
bench_hip.exe). Named bench_hip.exe, not bench.exe, deliberately, so it can
never collide with build_windows.bat's own output in the same directory.

`--verify-only` passes both cases (Franke-Kleinjung walk vs brute force,
forced/native slab walk) with EXIT=0 -- confirms plattice.cuh's arithmetic
end-to-end through the real binary, not just the Phase 3 header probe.

**Then a real --pipeline run against oracle/c183.poly, entirely on the
780M, with NO pre-existing factor base file** (`--rlim 67100000 --alim
134200000 --sq-side 1 --logI 14 --qrange 120000053:120000060`, no --fb1):
- fbgen_gpu's on-device factor-base generation ran for real: 7,605,586
  ideals through 134,200,000 in 8.9s wall -- exercises hipCUB
  (DeviceSelect::Flagged / DeviceScan::ExclusiveSum), the __constant__
  arrays, all of it.
- The sieve kernels (k_fill_l1/l2, k_apply -- bench_kernels.hip, no
  __launch_bounds__ tuning at all right now) ran and produced timing broken
  down by stage (fill/apply/transform+plattice), matching the CUDA build's
  own instrumentation output format exactly.
- **The built-in correctness self-check passed 100% on both sides**:
  "side 1: factors x cofactor == norm  7647 of 7647  PASS", "side 0: ...
  3263 of 3263  PASS" -- this is the codebase's own GPU-vs-recomputed-norm
  validation gate, not something added for this port, and it's the
  strongest correctness signal obtained so far on this machine.
- Cofactorization (cofac_hip.cuh's rho/ECM kernels) ran to completion:
  "rational queue 76.18 ms", "algebraic queue 108.61 ms", real relations
  emitted.
- End result over 8 special-q: **16 real relations written to a real
  output file**, correct-looking GGNFS-format (a,b) + full both-side
  factorizations, process exit 0.
- (First attempt used `--relations nul` as a throwaway path and hit "band
  FAILED... rename relations: File exists" -- an artifact of Windows
  treating `nul` as a real device name the checkpoint/resume rename() logic
  tripped over, not a computation bug. Re-ran with a real output filename
  and it completed clean. Left two stray files from that first attempt,
  `nul.part`/`nul.part.ckpt`, since "nul" as a base name becomes a literal
  filename once a suffix is appended -- removed them.)

This is real evidence the port is functionally correct on real gfx1103
hardware, not just "it compiles." Not yet done: the more rigorous Phase 6
checks (cofcheck.sh's pinned counts, wintest.bat's byte/hash comparison)
still need their missing input files (oracle/c183.fb1 via fbgen; wintest's
input.job/fbase.m16) -- this smoke test used its own on-the-fly GPU-generated
FB and arbitrary CLI params, not the pinned oracle inputs those gates check
against, so it's strong-but-informal evidence, not the formal gate.

**Environment note for future runs**: `bench_hip.exe` needs `C:\rocm\bin` on
PATH (for `amdhip64_7.dll` etc.) -- add it if a fresh shell reports the exe
can't start, e.g. `$env:Path += ";C:\rocm\bin"` in PowerShell.

## Phase 6: cofcheck.sh -- THE FORMAL GATE -- ALL CASES PASS
Unblocked the two missing-input problems, both via tools this port itself
produces (no external machine needed):
1. Standalone `fbgen.exe` (CPU, MinGW-built) SEGFAULTS deep inside
   zpoly_roots() (see gdb backtrace below) -- confirmed via gdb this is
   NOT the open_memstream fix (crash is in worker_main -> all_roots ->
   all_roots_affine -> zpoly_roots, pure polynomial-root math, unrelated).
   Pre-existing MinGW-vs-real-math portability bug, orthogonal to CUDA/HIP
   entirely -- NOT investigated further, since a working alternative exists:
2. Built standalone `fbgen_gpu_hip.exe` instead (same fbgen_gpu.hip already
   proven in Phase 4, just linked without -DFBGEN_GPU_LIBRARY, matching
   build_windows.bat's own optional standalone-target pattern). Used its
   `--out FILE` to generate oracle/c183.fb1 (7,605,616 entries, ~115 MB) on
   the actual GPU in 9.9s -- sidesteps the CPU bug AND exercises our own
   ported code instead of unrelated math.
3. `cofcheck.sh` needs `./bench` -- copied bench_hip.exe to a local bench.exe
   (bench.exe is .gitignored and no real CUDA bench.exe exists on this
   machine, so this is a zero-risk, ephemeral local copy, not a tracked
   change).

**Result: `sh cofcheck.sh` (no Make needed, confirmed) -- EVERY case passes,
`cofactor golden test passed`, exit 0.** ~52 pinned-count/behavior cases,
including: trial-division-only (7 rel), rho (37), ECM with/without stage 2
(37/36/37), 3-limb vs 4-limb cofactor width identical results, lpb 33 (59
rel, 24 factors > 2^32, all reconstruct), lpb33/mfb99 at 4 limbs (66 rel),
warp-vs-thread recording identical both unslabbed and at 4 slabs, multi-q
generated bands byte-identical to cached+streamed, and negative controls
(corruption detection, compositeness detection) both firing correctly. This
is the formal correctness gate CLAUDE.md's ground rules call for, and it
passed in full against exact counts originally derived from CUDA.

**fbgen.exe's zpoly_roots MinGW segfault**: real bug, NOT fixed, NOT
blocking (fbgen_gpu_hip.exe covers the same need). If someone wants a
working CPU-only standalone fbgen.exe later: `gdb -batch -ex run -ex bt
--args ./fbgen.exe --poly ../oracle/c183.poly --lim 100 --maxbits 1
--threads 1` reproduces it in under a second; crash is in zpoly_roots, not
in the -pthread/open_memstream Windows-portability code added this session.

## Three more Windows-portability bugs found rounding out the CPU-only gates
All found while trying to get `make check`'s remaining CPU-only targets
(ckpttest/stoptest/slabtest/sqgentest/normscan/dumpcmp/mkcofbatch,
fbgencheck.sh) running under MinGW for completeness, AFTER the actual HIP
port's formal gate (cofcheck.sh) was already fully passing. **All three are
pure host-C, MinGW/Windows-vs-POSIX issues -- zero relation to CUDA/HIP or
to the GPU port itself.** Recorded for whoever wants full Windows CI
coverage of the CPU-only tools later; not fixed except #1, since fixing #2/
#3 means auditing unrelated host-side test/tooling code, out of scope for
this port.

1. **FIXED**: `-march=native` on this CPU auto-vectorizes some code in
   fbgen.c's `zpoly_roots`/`mp_pow_rem` to AVX-512 (`vmovdqa64`, an ALIGNED
   512-bit store) targeting a stack slot the x86-64 ABI doesn't guarantee
   64-byte-aligned -- a GCC 13.2/MinGW codegen bug, not a logic bug.
   Segfaults deterministically (confirmed via gdb: crash PC is literally the
   `vmovdqa64` instruction, `#GP` on an unaligned "aligned" store). Affected
   the standalone fbgen.exe CLI AND sqgentest (both link fbgen.c's
   root-finding code). Fix: build with `HOST_TUNE=-mno-avx512f` instead of
   the Makefile's default `-march=native` when using this MinGW toolchain --
   confirmed sqgentest/fbgen/fbtest all work correctly once rebuilt this way.
   Not something to change in the Makefile itself (Linux gcc doesn't have
   this bug); just don't use bare `-march=native` when invoking
   `mingw32-make` on Windows.
2. **NOT FIXED**: fbtest.c's `verify_loader_validation`/
   `verify_cado_parser_strict`/`verify_poly_parser_strict` hardcode POSIX
   `/tmp/cuda-sieve-*-XXXXXX` paths for `mkstemp()`. No `/tmp` on native
   Windows -- these three cases fail closed (return 0, not a crash) rather
   than actually exercising the parser/loader logic they're meant to test.
   Fix would be using a proper Windows temp-dir API (platform.h already has
   the `_WIN32` pattern to extend), not attempted here.
3. **NOT FIXED**: fbgen.c's atomic `--out` staging (write to a mkstemp'd
   temp name, then `rename()` it onto the final name) fails 100% of the time
   on Windows with "File exists" -- confirmed NOT a stale-file collision
   (reproduces with a fresh mkstemp name every time). Root cause: this
   pattern relies on POSIX `rename()`'s silent-overwrite semantics; Windows'
   CRT `rename()` refuses when the destination already exists (which it
   always does here, since mkstemp() itself creates the destination as an
   empty placeholder before the temp-then-rename dance). Broke
   `fbgencheck.sh`. Same underlying issue as the earlier "nul.part" artifact
   from Phase 5's first (mistaken) smoke-test attempt -- `wintest.bat`
   already works around this class of problem by deleting its output before
   each run rather than fixing rename() itself; a real fix would need
   `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` on Windows.

None of these affected cofcheck.sh, which uses a pre-generated c183.fb1
(built via fbgen_gpu_hip.exe, sidestepping fbgen.exe's bug #1 above entirely
at the time) and bench_hip.exe's own relations-file writer, which doesn't
hit bug #3's exact staging pattern for a fresh output filename.

## Code review pass, pre-commit
An 8-angle review (correctness x3, reuse, simplification, efficiency,
altitude, conventions) plus a 1-vote verify pass on every candidate found
4 real, confirmed issues; everything else (device-init ordering, the
fbgen.c `#include` placement, the 7-way `__CUDACC__` guard "duplication",
the missing `/MT` in build_windows_hip.bat's HIPFLAGS) was investigated and
refuted with concrete evidence (one via an actual fresh `--blocking-sync`
hardware run; another via `dumpbin` showing zero dynamic CRT dependency in
the linked binary despite the missing flag). Fixed 3 of the 4 confirmed
issues; the 4th (build script duplication) got cross-reference comments
instead of a real fix, since a proper fix would require editing
build_windows.bat, which the ground rules prohibit:
1. `bench_div_u128_u64`'s portable fallback now aborts loudly on a
   precondition violation (hi>=d) instead of silently returning a
   truncated/wrong result -- restores parity with the real `_udiv128`
   path's hardware fault for the same violation.
2. `k_apply`'s dropped `__launch_bounds__` left three stale "hard ceiling"
   comments (bench.h, bench_kernels.hip, bench_main_hip.cpp's error text) --
   corrected all three, AND added a real runtime check
   (`athr > APPLY_THREADS_MAX`) at both actual launch sites
   (bench_kernels.hip, pipeline_hip.cuh) so a future caller bypassing the
   CLI's own --apply-threads validation is still caught.
3. `bench_close_memstream` now calls this same file's own `bench_tell`/
   `bench_seek` (64-bit-safe) instead of raw `ftell`/`fseek` (32-bit `long`
   on Win64) -- removes a latent overflow trap for large fbgen CLI runs.
4. `build_windows_hip.bat`'s CF_LMAX/git-stamp blocks got explicit
   cross-reference comments naming all three places (Makefile,
   build_windows.bat, here) that must move in lockstep -- the duplication
   itself stays, since removing it for real means editing build_windows.bat.
Re-ran cofcheck.sh after all fixes: all ~52 cases still pass, exit 0.

## BOINC integration: built, linked, verified working end-to-end
Confirmed earlier (see the "did this affect BOINC?" answer in session history)
that the HIP port itself never touched boinc_support.cpp or any BOINC-related
code -- this section is genuinely new work, done separately and later, at the
user's request to actually build and verify a BOINC-enabled binary.

**Getting BOINC's client libraries built** (separate checkout, C:\dev\boinc,
not part of this repo): the user's own established workflow --
`vcpkg_3rdparty_dependencies.vcxproj` then `libboinc.vcxproj` /
`libboincapi.vcxproj` via msbuild -- needed two environment-specific fixes,
both in the freshly-cloned BOINC checkout, NOT in cuda-sieve:
1. `boinc.props` hardcodes `PlatformToolset=v145`; this machine's VS2022
   Build Tools only has v143 installed. Retargeted to v143 (BOINC's C++ code
   has no v145-specific dependency; this is purely an environment mismatch,
   the standard "Retarget solution" fix MSBuild's own error message
   suggests).
2. `vcpkg_3rdparty_dependencies.vcxproj`'s `bootstrap-vcpkg.bat` and
   `vcpkg.exe` Exec commands use bare filenames, relying on cmd.exe's
   implicit current-directory lookup. This session's environment has
   `NoDefaultCurrentDirectoryInExePath=1` set (an intentional sandboxing
   control -- NOT disabled, per the standing rule against touching security
   settings), which breaks that lookup with a bare "not recognized" error.
   Fixed by prefixing both commands with `.\` (an explicit relative path
   sidesteps PATH-search entirely, security setting or not) rather than
   touching the environment variable.
3. The vcpkg install itself failed once on a transient network error
   (curl error 56) fetching `webview2` from NuGet -- unrelated to
   libboinc/libboincapi (that's a BOINC Manager GUI-only dependency).
   Rather than wait on a full retry, built `libboinc.vcxproj`/
   `libboincapi.vcxproj` directly once confirming their actual dependencies
   (openssl, curl, zlib -- all already installed from the first, mostly-
   successful run) were present. Both libraries built clean, 0 errors, in
   about a second each.

**New build script**: `bench/build_windows_hip_boinc.bat` -- same structure
as build_windows_hip.bat (same CF_LMAX/git-stamp duplication, same
cross-reference comments), plus `-DHAVE_BOINC`, BOINC's include paths
(`-I`/`/I` split correctly -- see below), and the two BOINC .lib files at
link time. Produces `bench_hip_boinc.exe`, kept separate from
`bench_hip.exe` (own object-file suffix, `_boinc`) so neither build clobbers
the other.

**One real build bug found and fixed**: the BOINC include paths went on
HIPFLAGS as well as CXXFLAGS in the first draft, using MSVC's `/I "path"`
syntax -- hipcc's underlying clang driver doesn't accept `/I`, only `-I`,
and errored immediately (`no such file or directory: '/I'`). Fixed by
removing BOINC_INC from HIPFLAGS entirely: bench_main_hip.cpp/
bench_kernels.hip/fbgen_gpu.hip never `#include` any BOINC header directly
(confirmed by grep) -- they only call the `bench_boinc_*` wrapper functions
declared in bench.h and implemented in boinc_support.cpp, which is compiled
by cl.exe (MSVC `/I` syntax, correctly) and is the only file that needs the
BOINC include paths at all.

**A real functional gap found and fixed, in boinc_support.cpp (previously
untouched, fixed only after asking the user first)**: `bench_boinc_gpu_device()`
hardcoded `strncmp(aid.gpu_type, "NVIDIA", 6) != 0` to reject any non-NVIDIA
client GPU assignment -- for a real BOINC deployment on AMD hardware, the
client reports `gpu_type == "ATI"` (BOINC's own standardized vendor string
for AMD, confirmed in BOINC's coproc.h -- kept from the pre-rebrand name),
so this check would have silently rejected every real AMD GPU assignment,
defeating the entire multi-GPU-host device-assignment mechanism. Fixed with
a new `BENCH_HIP_BUILD` macro (defined only by build_windows_hip.bat and
build_windows_hip_boinc.bat, harmless/unused when HAVE_BOINC is off) that
picks "ATI" instead of "NVIDIA" for the HIP build. (The CUDA build's
behaviour is NOT entirely unchanged, as this once claimed: see the
boinc_support.cpp row in the ground-rules table.)
Also fixed several cosmetic "CUDA device"/"CUDA's default" strings elsewhere
in bench_main_hip.cpp's help text and BOINC-visible log messages (leftover
from the mechanical hipify-perl pass, which only renames cuda*/hip* API
identifiers, not string literals) to say "HIP device"/"HIP's default" --
these are BOINC-log-visible and would otherwise confuse a real volunteer
running this on AMD hardware.

**Verified working end-to-end**: `bench_hip_boinc.exe --help` prints
"BOINC: API initialised (standalone mode)" and the HAVE_BOINC-specific help
text (confirming the BOINC API layer really initializes, not just compiles
in). A real --pipeline run (same job as the Phase 5 smoke test) produced
"BOINC: running on HIP device 0 of 1: AMD Radeon 780M Graphics" in its
BOINC-mode log output, completed with the same correctness self-check
passing 100% (7647/7647, 3263/3263) and 16 relations written, exit 0 --
BOINC's standalone-mode initialization doesn't interfere with the actual
sieve/cofactor computation at all.

**Not tested**: an actual BOINC client assigning a real AMD GPU via
init_data.xml (would need a live BOINC project/client setup, out of scope
for this machine) -- the fix is verified correct against BOINC's own
documented vendor-string convention (coproc.h) and against this build's
compile/link/run behavior, but the client-assignment code path itself
(`aid.gpu_type[0] && strncmp(...)`) only executes under a real client, which
this session cannot provide.

## Multi-arch RDNA fat binary: built, verified on this hardware
At the user's request: a BOINC deployment binary should run on any AMD card
a real volunteer pool has, not just this box's gfx1103. Added `GFX_ARCH=all`
to both build_windows_hip.bat and build_windows_hip_boinc.bat (mirroring
the CUDA build's own `GPU_ARCH=all` fat-binary knob), expanding to 14
`--offload-arch=` flags in one hipcc invocation:

    gfx1010/1012            RDNA1: RX 5700/5700XT/5600XT, RX 5500/5500XT
    gfx1030/1031/1032/1034  RDNA2: RX 6800-6900 series, 6700(XT), 6600
                             series, 6500XT/6400
    gfx1100/1101/1102/1103  RDNA3: RX 7900 series, 7800XT/7700XT, 7600
                             series, and the 780M/880M iGPU family (this box)
    gfx1150/1151            RDNA3.5: Strix Point/Strix Halo iGPUs
    gfx1200/1201            RDNA4: RX 9060 series, RX 9070(XT)

**Scope reasoning**: user asked for "all AMD cards with at least 4GB memory
... excluding pro-level 64-bit warp cards" -- the wavefront-width exclusion
maps directly onto RDNA (wavefront32) vs. CDNA (wavefront64, the MI100/
MI200/MI300 compute-only cards), which matches this codebase's own existing
ground rule ("Warp width 32 is assumed throughout... correct on RDNA under
HIP"). So "exclude 64-bit warp cards" isn't a new constraint here -- it's
the SAME constraint already documented, just phrased from the hardware side
instead of the code side. RDNA iGPUs (gfx1103/1150/1151) are included
because they reach "4GB" via a configurable UMA carveout, same as this
machine's own 780M (confirmed running at 14.41 GB total addressable in
Phase 5/6's own testing) -- excluding them would exclude the very box this
port was developed and validated on.

**THIS PARAGRAPH WAS WRONG AND IS CORRECTED BELOW** (kept, rather than
quietly deleted, because it was load-bearing: it is the stated reason the
arch list had to be exhaustive, and believing it cost a real field failure).
It read: CUDA's `compute_80,code=compute_80` PTX entry lets a
newer-than-listed GPU still load via JIT recompilation; HIP has no
equivalent, each `--offload-arch` embeds finished machine code for that exact
target, the runtime picks an exact match or fails, and any gfx ID not listed
"will not run this binary at all, however similar its ISA".

HIP *does* have a forward-compatible fallback: LLVM's family **generic
targets** (`gfx10-1-generic`, `gfx10-3-generic`, `gfx11-generic`,
`gfx12-generic` -- clang also accepts `gfx12-5-generic`, but this ROCm ships
no device library for it, so it is excluded; see below), all of which
this toolchain builds and
all of which report `.wavefront_size: 32`. See the "all supported
architectures" section below for the measurements.

**Verification**: sanity-checked all 14 `--offload-arch` strings against
this ROCm 10.0.0 install with a throwaway probe.hip compile (zero errors)
before committing to the full build. Full `GFX_ARCH=all` build of
bench_hip_boinc.exe: zero errors, ~25 MB binary (vs. ~3 MB single-arch) --
about 20-25 minutes wall clock for all 14 targets, one hipcc invocation per
translation unit compiling all 14 device code objects serially within that
invocation (no fat-binary-specific parallelism knob was used here, unlike
the CUDA Makefile's `-t 0`). Ran the actual fat binary on this
machine's real gfx1103 hardware: correctly selected the gfx1103 code
object at runtime ("AMD Radeon 780M Graphics"), same --pipeline job,
same 100% correctness pass (7647/7647, 3263/3263), 16 relations, exit 0 --
embedding 13 other architectures' code objects doesn't perturb the one
that actually runs on this box.

**Not verified**: the other 13 architectures' actual code objects, since
this machine only has the one gfx1103 card to run on. Each is real compiled
machine code (not skipped or stubbed), and the shared source they're
compiled from is the same source already validated end-to-end on gfx1103 --
but "compiles clean for gfx1030" and "runs correctly on a real RX 6800" are
different claims, and only the former is established here.

## Performance tuning: plan written, items 1-3 and 5 done, plus a real change (item 6)
See `bench/HIP_TUNING_PLAN.md` for the full plan and item 1's (`
__launch_bounds__` sweep) results. Short version: added a real diagnostic
tool (`bench_dump_kernel_attrs()`, env-var gated) since this ROCm/Windows
distribution ships no rocprof/omniperf -- it showed none of k_fill_l1/
k_fill_l2/k_apply are register-bound on gfx1103 (all have low register
counts), so re-adding `__launch_bounds__` had zero measured performance
effect (confirmed both via the occupancy calculator and by re-running the
544-q baseline). It DID have one real, independent benefit: the first
`__launch_bounds__` argument restored the compiler-enforced launch-size
ceiling for k_apply that the earlier code-review finding (this same
CLAUDE.md, "Stale 'hard ceiling' claim") flagged as lost -- both the
compile-time backstop and the runtime check from that fix now exist
together. cofcheck.sh's full suite still passes with these changes in
place. Also corrected a premise in the plan itself: `--fill-mode twolevel`
(what actually exercises k_fill_l1/l2) turns out to be a benchmark-harness-
only flag, refused under `--pipeline` and already known 2.7x slower than
the default -- it's dead code for production, not a live tuning decision.

Item 2 (log_region re-sweep) directly tested whether region 13's 3x better
occupancy (found in item 1) translates to real speed -- **it doesn't**.
Measured region 9 through 14 on the real pipeline: both fill and apply get
monotonically SLOWER as region shrinks, across the whole range, despite
occupancy going the opposite direction. Region 13 at full (544-q) sample:
2.24x slower fill, 1.34x slower apply than the region-14 default. More
regions means more per-region fixed overhead, and that scales faster than
the occupancy gain pays for. No code change -- the CUDA-tuned default
(`--region 14`) is already right on this hardware too, for a completely
different reason (CUDA never needed to know about this tradeoff, since its
higher shared-memory ceiling meant it never hit the occupancy cliff region
14 causes on AMD in the first place -- it just happens to land in the same
place both builds want). Recorded so a future session doesn't re-derive
the same occupancy number and re-try the same change.

Item 3 (cofactor register pressure) extended the diagnostic to all six
`k_cofac<L,method,stage2>` instantiations. Real finding: STATUS.md states
plainly that nothing spills at any width on NVIDIA's ptxas; on gfx1103,
**four of the six spill** (32-608 B/thread) -- HIP-clang's register
allocator genuinely differs from ptxas here, and "cofactor width doesn't
cost much" is not a claim that automatically carries over from the CUDA
build. But measured (not assumed): the 3->4-limb width penalty (1.42x-1.74x
across rho/ECM/ECM+stage2) lands in the same rough band as STATUS.md's own
NVIDIA number, not a multiple worse. Curiously, the MOST-spilling variant
(`<4,ECM,s2>`, 608 B/thread) has the BEST occupancy of any of the six (4
blocks/CU, vs 1 for the other five) and the SMALLEST width penalty (1.42x)
-- HIP-clang traded spill traffic for occupancy on this one instantiation,
and it paid off rather than costing extra. No code change; cofcheck.sh
still passes (no kernel code touched, only the diagnostic).

Item 5 (grid-width re-derivation) turned out narrower than planned: the
`multiProcessorCount * 6` constant only feeds the COFACTOR kernels' grid
width (traced to pipeline_hip.cuh:1275), not k_apply/fill (those use a
geometry-derived `nregion`, unrelated). Swept `--blocks` across two
cofactor cases with very different occupancy (item 3's 1-block/CU and
4-blocks/CU instantiations) -- no single value is optimal for both (12
best for one, 48 best for the other), but the current default (36) lands
within 1-3.3% of optimal for both. No change: the inherited NVIDIA constant
works on gfx1103 not because the occupancy reasoning transfers (it doesn't
-- 1 or 4 blocks/CU here, nothing like NVIDIA's 6), but because these
kernels' sensitivity to total grid size is fairly flat above ~36-48
regardless of per-block occupancy. cofcheck.sh still passes (no code
touched, only measured via the existing --blocks override).

**Item 6 (new, user-directed): j-slab performance target -- this one WAS
wrong.** Asked directly whether slab.h's `SLAB_PERF_TARGET_LOG2 = 29`
(2^29-position auto j-slab target) still holds on gfx1103 -- it doesn't.
Swept `--slab-j` at a large geometry (`--logI 16 --J 65536`, area 2^32) to
force auto-slabbing: 2^27 beats the old default (2^29) by **45.6%** at a
33-special-q sample (3889 vs 5664 ms/q) -- by far the largest effect found
in this whole tuning pass, and directionally exactly what the constant's
own comment predicts (it names L2 cache size as the reason NVIDIA cards
differ from each other; gfx1103's 2 MB L2 is smaller than any of them).
2^30 (what a big-L2 NVIDIA card prefers) is catastrophic here (3.3x worse
than 2^27). **Changed** `SLAB_PERF_TARGET_LOG2` to be `BENCH_HIP_BUILD`-
gated (27 for HIP, 29 unchanged for CUDA) -- a value swap behind an
existing marker in an already-shared file, not a fork. Also fixed
pipeline_hip.cuh's status line, which printed a hardcoded "2^29" that
would otherwise have silently gone wrong; it now prints the actual
constant. cofcheck.sh still passes. **Follow-up, done**: SLAB_PERF_TRIGGER_LOG2 needed to move too, by a
derivable amount (TRIGGER = TARGET+1 is not a CUDA coincidence --
slab_perf_jmax()'s math makes that ratio produce a clean 2-way split
exactly at the trigger boundary). Fixed to 28 for HIP, confirmed the gap
it was leaving (a 2^28-position sieve ran unsplit under the old inherited
trigger, 14% slower than the 2-way split the new trigger now produces
automatically).

**CRITICAL SAFETY FINDING, found while re-verifying this fix**: this
session had already caused TWO unclean system reboots today (confirmed via
Windows Event Viewer, Kernel-Power events at 9:06 PM and 11:17 PM) -- with
no softer "driver recovered" event (ID 4101) alongside either one. Unlike
a discrete NVIDIA card, this iGPU/driver combination appears to hang the
WHOLE SYSTEM, not just reset the GPU driver, when a single kernel launch
runs too long. This retroactively explains the wild run-to-run instability
already noted for the largest slab sizes tested (2^30: ~998 ms per single
fill-kernel launch, right at typical TDR thresholds; 2^31: ~3167 ms/launch,
well past it) -- those specific measurements were likely contaminated by
actual driver hangs, not clean compute time. This means the slab target
fix (27) is a STABILITY fix on this hardware, not just a 45.6% throughput
win -- CUDA's inherited 2^29 default was already close to the edge here.
Do not repeat the large-geometry sweep points (rows 16384/32768 at --logI
16) -- confirmed risky, not just suspected. A separate, unrelated,
NOT-fixed risk was also flagged: cofcheck.sh's `--ecm-b1 400000` case
drives a long single k_cofac launch (duration set by ECM parameters, not
slab geometry) that may be its own crash risk independent of anything in
this session's slab work. Full details in HIP_TUNING_PLAN.md.

**Item 7 (new, user-directed): startup slab-size auto-calibration -- DONE.**
Item 6 found gfx1103's optimum (2^27) is cache-size-driven, not a HIP-vs-CUDA
property -- meaning a discrete AMD card with a bigger L2 could want something
else in {2^27, 2^28, 2^29}. Rather than trust one static constant, added
calibration to `run_pipeline()` (pipeline_hip.cuh): when auto-slabbing would
apply and `--slab-j` wasn't forced, time all three candidates against the
real `qlist[0]` (never touching the streaming generator's state -- confirmed
by reading `run_pipeline_impl`'s loop and all three call sites that populate
`qlist`/`qgen`) and use whichever wins. Candidates are bounded to {2^27,
2^28, 2^29} ONLY -- 2^30 and above are excluded on purpose, per the safety
finding above. **A real bug found and fixed**: the first version left inline
`--cofactor` (ECM/rho) running during the 3 throwaway calibration passes,
since nulling the output paths alone doesn't disable it -- this tripled ECM's
cost for no benefit (its timing is flat regardless of slab size) and broke
5 cofcheck.sh cases that grep for cofactor-method diagnostic lines expecting
exactly one occurrence. Fixed by forcing `cofactor = 0` in the calibration
scratch config. Verified: cofcheck.sh passes 52/53, matching the
pre-calibration baseline with one exception -- the already-flagged
`--ecm-b1 400000` case (previous paragraph) failed the same
already-documented way (a caught `cofac_hip.cuh` device error, not a crash)
with calibration enabled, having passed on the baseline; possibly calibration's
extra GPU load beforehand makes that pre-existing, unrelated issue somewhat
more likely to surface, but per user decision this is accepted and documented
rather than chased further -- fixing it belongs to the separate ECM-kernel
issue, not to this item. Full design/verification detail in
HIP_TUNING_PLAN.md's Item 7.

## Windows build notes
- This ROCm build is AMD's "TheRock" Windows distribution
  (therock-dist-windows-gfx110X-all-10.0.0.tar.gz), not a standard ROCm
  layout. amd-smi is not shipped at all on Windows in this distro; use
  hipInfo.exe for device introspection instead.
- Device bitcode lives at C:\rocm\lib\llvm\amdgcn\bitcode, not
  <ROCM_PATH>\amdgcn\bitcode where clang looks by default. hipcc/clang
  invocations need --rocm-device-lib-path=C:\rocm\lib\llvm\amdgcn\bitcode
  explicitly (a CMake HIP build here will need the same flag threaded through).

## Real field failures, first BOINC deployment (app_version_id 173)

Two distinct failure classes came back from actual volunteer hosts, both
confirming risks this project had already flagged as real but unverified.

**Class 1 -- missing architectures in the fat binary (fixed).** A host
enumerated its device fine, then `fbgen_gpu.hip` failed with
`hipMemcpyToSymbol(...) failed: invalid kernel file` -- no compiled code
object matched that device's exact architecture. The device's reported name,
`"AMD Radeon(TM) Graphics"` (fully generic, no model number), was the
giveaway: this is exactly how several common Ryzen APU iGPUs report
themselves. Cross-checking the original 14-target `GFX_ARCH=all` list
against TheRock's own SUPPORTED_GPUS.md turned up real gaps never actually
verified against that table when the list was first written: **gfx1035**
(Radeon 680M/660M -- Rembrandt-generation Ryzen 6000 laptop iGPUs, very
common consumer hardware) and **gfx1036** (the iGPU built into Ryzen
9000-series desktop CPUs -- meaning a volunteer with no discrete GPU at all
could still be matched by BOINC's coprocessor detection and handed this
task). Also missing, same gap, not yet hit in the field: gfx1011 (RDNA1,
Radeon Pro 5600M/5600 XT), gfx1033 (RDNA2, Steam Deck), gfx1152/gfx1153
(RDNA3.5, newer Ryzen AI variants). **Fixed**: `GFX_ARCH=all` in both
build_windows_hip.bat and build_windows_hip_boinc.bat now lists all 20
architectures TheRock's table marks Build-Passing-or-better, not a
hand-picked subset. Lesson for next time: cross-check a "build for
everything" arch list against the upstream support table directly, don't
assemble it from memory/spot-checks.

**Class 2 -- driver too old/incompatible (documented, not fixable from the
app side).** A different host failed earlier, at `hipGetDeviceCount()`
itself: `"cannot enumerate HIP devices: no ROCm-capable device is detected"`,
even though BOINC's own (separate, OpenCL/ADL-based) GPU detection had
already assigned the task, meaning a real AMD adapter is present. This is
the driver-compatibility gap already flagged before deployment: AMD
publishes no minimum-driver-version guarantee for TheRock's ROCm/HIP stack
on Windows, so some slice of volunteers with older Adrenalin drivers were
always going to fail here, and there is no code-side fix for it. Added a
best-effort diagnostic instead (`bench_log_amd_driver_version()` in
bench_main_hip.cpp, called from both "no device" paths in device
enumeration): reads the installed AMD display driver's version/date
straight from the registry (`SYSTEM\CurrentControlSet\Control\Class\
{4d36e968-e325-11ce-bfc1-08002be10318}`), independent of HIP entirely, so
BOINC's stderr.txt at least records which driver version failed. Verified
by forcing `HIP_VISIBLE_DEVICES` to an invalid value on this machine and
confirming the exact field error reproduces, followed by the new diagnostic
line reporting this box's real driver version and date. The intent is to
accumulate enough real failing-host data points over time to eventually
learn where the actual compatibility floor sits, since AMD won't say.

## ECM stage 2 was silently dead on every gfx10 card: the MUBUF stack lowering

**The bug.** On RDNA1 (gfx1010/gfx1012) and RDNA2 (gfx103x), ECM stage 2
accomplished nothing measurable. rho and ECM stage 1 were completely
unaffected on the same hardware. Field symptom on a 3LP band: 64-70% of
cofactors "left unresolved by the splitting budget" against ~28% on RDNA3/4,
which is real yield loss -- those records are of UNKNOWN status and some of
them are relations.

**The cause.** The AMDGPU backend does not enable flat scratch by default on
gfx10, so a gfx10 target lowers every stack/spill access as a one-dword MUBUF
`buffer_load_dword`/`buffer_store_dword` where gfx11+ uses wide flat
`scratch_*_b128`. Measured on `mz_ecm_stage2_pass<3>`: 144 narrow MUBUF
accesses for gfx1030 against 48 wide flat ones for gfx1103, same data volume.
Stage 2 is the ONLY part of the cofactor path that makes a real device call
with a stack frame -- `mz_ecm_stage2_pass` and `x_mul_s2` are `CF_NOINLINE`
-- so it was the only code exposed. rho and ECM stage 1 are fully inlined and
spill nothing (`vgpr_spill_count=0` on every non-stage-2 kernel variant, both
architectures), which is exactly why they never showed it.

**The fix** is one build variable, `HIP_SCRATCH` in both HIP build scripts:
`-Xclang -target-feature -Xclang +enable-flat-scratch`. It makes gfx1030's
stage-2 codegen numerically identical to gfx1103's (scratch/spill 352/9 at
L=3, 624/57 at L=4, matching exactly). Every GFX_ARCH=all target is
gfx10/11/12 and gfx11/12 already default to flat scratch, so only gfx10
changes; the x86 host pass ignores the unknown feature. Clearing HIP_SCRATCH
reverts to stock lowering, which REINTRODUCES the bug on gfx10.

**Field-confirmed on all three generations, same job, before -> after:**

  round-1 ECM drop   RDNA1/2 10.2-10.65%  ->  45.0-45.3%
  side stuck rate    RDNA1/2 69.7%        ->  27.8%
  ECM-side split     2.43%                ->  3.23%

RDNA3/RDNA4 controls on that job sit at 44.9-45.2% / 27.85-27.86% / 3.19-3.20%
-- so the fixed cards land exactly on the healthy baseline, and the stuck rate
now matches to four significant figures across generations, i.e. it is a
property of the job rather than the hardware. Roughly a third more relations
recovered from the ECM side. Confirmed on RX 5700 XT (gfx1010), RX 6700 XT and
RX 6950 XT (gfx103x).

**How it was actually found**, since the obvious route did not work: (1)
isolating stage 1 from stage 2 using `--ecm-b2 0`, a flag already in the
binary, gave a healthy-hardware baseline of 10.66% that matched the affected
cards' FULL-ECM rate to within 0.01 points -- that said "stage 2 is doing
nothing" before any kernel was read; (2) diffing generated device assembly
between the working and broken targets (`hipcc --cuda-device-only -S
--offload-arch=...`) turned "somewhere in ECM" into one instruction-selection
difference with a build flag attached. Two plausible-sounding hypotheses died
on measurement first: divergent-control-flow EXEC-mask corruption (refuted --
rho has data-dependent trip counts too and is fine), and RDNA1/2 being more
register-starved (refuted by its own data -- gfx1103 spills MORE, 57 vs 40
VGPRs on `k_cofac<4,ECM,stage2>`, and works). Lesson: compare generated code
between a working and a broken target before theorising about the compiler.

## ECM stage 2 on a shared denominator (speed, independent of the above)

`mz_ecm_stage2_pass` holds its baby steps on one common denominator:
`bx[k] = X_k * prod_{j!=k} Z_j` against a single `bz = prod_j Z_j`, so
`(bx[k] : bz)` is the same projective point `(X_k : Z_k)` was. Every cross
product is the old one scaled by `prod_{j!=k} Z_j`.

**What that scaling does and does not guarantee** -- the original wording here
claimed it "cannot change `gcd(d, n)`" and that the factors found are "provably
identical", and that is only true when the scale factor is a UNIT mod n. It
usually is, which is why cofcheck.sh's pinned relation counts match and why a
148-q A/B produced identical relations either way -- but that is empirical, not
a proof. When `gcd(prod_{j!=k} Z_j, n) > 1` the scaled `gcd(d, n)` is a
superset of the unscaled one, so it can differ in both directions:

- it can surface a genuine factor EARLIER (harmless -- any `gcd` with n is a
  true divisor of n, so nothing invalid is ever returned), or
- it can grow to exactly n, which `mz_cmp(&g, n) != 0` then discards -- so a
  factor the per-point form would have returned at that k can be masked.

Both are vanishingly rare (they need a baby-step Z to share a factor with n,
which is the lucky-hit case stage 1 normally catches) and neither can produce a
WRONG factor, which is what makes the change safe to ship. But do not restate
this as an identity proof: the guarantee is "never returns a non-factor", not
"returns exactly the same factors".

The gain is in the inner loop: with one denominator for every baby step the
`X_G * Z` term is common to all k and hoists out, so a selected pair costs ONE
multiply instead of two -- ~540 fewer `mz_mul` per curve at B1=200/B2=6000,
against ~3*NBABY to build the rescale once per curve. Measured A/B on gfx1103
(oracle/c183, 148 q, only this function differing): algebraic queue
52.62/52.18 -> 50.19/49.75 ms (~4.6%), total cofactor device time ~3.4%, the
rational (rho) queue unchanged as the control, and 596 relations either way.

Chosen over per-point affine normalisation deliberately: affine needs a
modular inverse, there is no `mz_inv` in this file, and writing a binary
extended GCD in device code is new delicate arithmetic for no extra gain. The
shared denominator needs no inversion at all.

**This is NOT a register-pressure fix and was never the RDNA1/2 cause.** Every
stage-2 kernel is already pinned at `vgpr=128`, so trimming live values
relocates spill rather than freeing registers -- measured, scratch went 336 ->
384 on gfx1030 at L=3, i.e. slightly WORSE. It is kept purely on the speed
number above.

## GFX_ARCH=all now covers every wavefront32 target, plus generic fallbacks

Asked whether the arch list was complete. It was not. Queried the toolchain
instead of trusting the earlier list: `clang --print-supported-cpus -target
amdgcn-amd-amdhsa` reports these gfx10/11/12 targets, and the previous
20-entry list was missing **six specifics** -- gfx1013, gfx1170, gfx1171,
gfx1172, gfx1250, gfx1251 -- plus the **generics**. All report
`.wavefront_size: 32`, so none violates the warp-32 ground rule.
GFX_ARCH=all went 20 -> 30 entries (26 specific + 4 generic).

**`gfx12-5-generic` is deliberately NOT in the list, and must not be added
back without checking**: clang accepts it as a target, but this ROCm ships no
device library for it, so a real build dies with `clang: error: cannot find
ROCm device library for gfx12-5-generic`. `C:\rocm\lib\llvm\amdgcn\bitcode`
has `oclc_isa_version_{10-1,10-3,11,12}-generic.bc` and every specific in the
list above, but no 12-5. If a later ROCm ships it, it can be added.

**Methodology note worth keeping**: the first screen of these targets
compiled a trivial kernel with `--cuda-device-only -S`, and gfx12-5-generic
PASSED that. It only failed once the real kernels were built, because
compiling a small kernel to assembly does not pull in the device bitcode that
`ocml`/`ockl` math calls require. Checking a target accepts a flag is not the
same as checking it builds -- validate against the actual translation units.

CDNA remains excluded on purpose, unchanged: wavefront64, and the ground rule
at the top of this file assumes 32 throughout.

**The generic targets are a real forward-compatible fallback, which this file
previously denied** (see the corrected paragraph in the fat-binary section
above). Two measurements, neither assumed:

1. A binary built with ONLY `gfx11-generic` runs correctly on this box's
   gfx1103 -- full `--pipeline --cofactor` job, self-check 100% both sides,
   37 relations, exit 0. So a generic code object really does execute on a
   specific device in its family.
2. The runtime PREFERS an exact match when one exists, and listing order does
   not matter. Verified with a probe whose kernel reports which code object
   actually ran, keyed on the predefined macros (`__gfx1103__` vs
   `__gfx11_generic__` -- the generic target also defines
   `__amdgcn_target_id__ "gfx11-generic"`):

     specific listed first  -> executed gfx1103
     generic listed first   -> executed gfx1103
     generic only (control) -> executed gfx11-generic

   The control matters: it proves the probe discriminates, so the first two
   are not false positives.

Together those mean the generics cost nothing on any card that has a specific
code object -- they only catch cards that would otherwise refuse to run. This
is exactly the app_version 173 failure mode: it died on gfx1035/gfx1036 with
`hipMemcpyToSymbol ... invalid kernel file` purely because those IDs were
absent from the list, and `gfx10-3-generic` would have caught it.

**Not measured, and worth knowing before this is leaned on:**
- Binary size. Eleven more code objects on top of a 35 MB fat binary;
  volunteers download it.
- Generic-path performance. Generic code cannot assume family-specific
  features, so it may be slower than a specific object. It only ever affects
  cards that have NO specific object, which today cannot run at all, so
  "possibly slower" strictly beats "invalid kernel file" -- but it is not a
  reason to drop specific targets in favour of generics.
- Coverage boundaries. `gfx11-generic` covering `gfx1103` is proven; do NOT
  generalise that to "a generic covers every future member of its family".
  The existence of a separate `gfx12-5-generic` alongside `gfx12-generic`
  shows the families have sub-boundaries, so keep adding specifics as new
  hardware appears rather than relying on the generics to absorb it.

## BOINC tasks jumped to 99% seconds after starting: the calibration pass

> **Historical, since the 101cbfc sync (2026-12-13).** `calibrate_slab_rows()`,
> `g_runlog_quiet` and the forced_j path are gone; main's `slabcal.cuh`
> replaced them and brackets its own probes with
> `bench_boinc_progress_suspend` and `runlog_quiet(1)`. The CUDA build now
> has the fix too, so the closing paragraph below no longer applies.

**Symptom.** Volunteers saw a workunit go from 0% to 99% within seconds of
starting, then sit at 99% for hours while it did the real work. Cosmetic --
relations, validation and exit status were all correct -- but it made every
task's progress bar useless.

**Cause.** `calibrate_slab_rows()` (pipeline_hip.cuh) times up to three
throwaway single-q bands to pick a slab geometry. It runs them through the
*same* `run_pipeline_impl` that reports BOINC progress, passing `qgen = NULL`
and `nq = 1`. In `pipe_progress_fraction()` that combination falls past the
target-rels branch (no `--target-rels`), past both generated-band branches
(they require `streaming`, i.e. `qgen != NULL`) and lands on `nqdone / nq` --
which is `1/1 = 1.0` the instant the single calibration q retires. Clamped to
0.99 and reported.

The 99% then *stuck* because `bench_boinc_fraction_done()` enforces BOINC's
nondecreasing requirement: every genuine report from the real band afterwards
was silently raised back to the 0.99 high-water mark.

**Fix.** `bench_boinc_progress_suspend(int)` -- a flag checked in
`bench_boinc_fraction_done()` *before* the monotonic clamp, so suspended
reports are dropped without advancing the high-water mark. The calibration
call is bracketed with it, next to the existing `g_runlog_quiet` bracket that
suppresses that pass's warnings for the same reason.

**Measured, not reasoned.** Temporary instrumentation printing every reported
fraction, one build, run both ways against the deployed geometry
(`--logI 15`, `--qrange`, no `--slab-j`):

    before:  0.990000 susp=0 last=0.000000   <- first report of the task
             ... real band: 0.000513, 0.026181, ... all with last=0.990000
    after:   0.990000 susp=1 last=0.000000   <- dropped, mark not advanced
             ... real band: 0.000513, 0.026181, ... 0.968686, 0.99, 1.0

Relation counts identical both ways (7/7/7/931/5200), confirming this only
ever touched reporting.

**The trigger is the deployed command line, not an exotic case.** Calibration
runs whenever `--slab-j` is absent and the geometry is large enough to slab,
which `--logI 15` is. Any task using it hit this.

**pipeline.cuh (CUDA) has the identical bug and is deliberately NOT fixed** --
the ground rule at the top of this file keeps the CUDA build byte-identical.
`bench_boinc_progress_suspend()` is additive and harmless there; if the CUDA
build is ever revived for BOINC, bracket its `calibrate_slab_rows()` the same
way.

## Drift ledger: what the HIP fork has that the CUDA build does not

The CUDA build was frozen when this ledger began; it no longer is (ground
rule at the top of this file: changes are allowed, each recorded in its
table). A HIP-side fix or speedup that was never carried over is still a
divergence. This is the
list, kept here because otherwise it lives only in commit messages. It is what
someone with NVIDIA hardware would need in order to port them back.

**Why the forks are not simply merged.** The duplication is real -- the five
forked pairs are 87-95% identical, ~14,000 lines, and most of the difference
is mechanical cuda*/hip* renaming. Merging them behind #ifdef is still the
wrong trade, for a reason bigger than complexity: this file's own acceptance
test is "HIP build output must be byte-identical to the CUDA build". That is a
differential test between two independently-derived implementations, and it is
what every ss_first commit below was actually validated with. Share the
arithmetic and a bug in it produces identical wrong answers on both sides,
and the cross-check passes clean. The independence IS the test.

Three supporting reasons, none of them decisive alone: in-place
`|| defined(__HIPCC__)` guards were tried first and failed on the API-heavy
files (see bench_kernels.hip's header -- "undeclared identifier 'cudaFree'
deep in cofac.cuh"); some differences are semantic rather than spelling
(`__launch_bounds__`'s second argument means MIN_WARPS_PER_EXECUTION_UNIT on
HIP and minBlocksPerMultiprocessor on CUDA); and there is no NVIDIA GPU on
this box, so a merge is the highest-blast-radius change available and the
least verifiable here.

**Going-forward rule, which is where the real fix is.** The shared-header
pattern already works: bigint.cuh, td.cuh, plattice.cuh and prp.cuh are shared
by both builds with no friction, and ss_first's reciprocal reuses td.cuh's
td_magic_build/td_mod_magic across the boundary unchanged. So: if a change is
pure arithmetic with no platform API in it, put it in a shared header from the
start rather than forking it. pipe_progress_fraction is the counter-example --
host-side arithmetic, zero API, duplicated for no reason.

### Deliberate non-ports (the other direction)

This section's table lists what the CUDA build is MISSING. The inverse also
exists -- CUDA-side changes hip-port declines on purpose -- and those are
recorded where the measurement that justifies them lives, not here:

- `k_cofac`'s `__launch_bounds__(256, 2)` (main `2bc1c6e`). **Partly
  overtaken at the 101cbfc sync (2026-12-13):** main's `k_cofac_ecm` now stripes
  its stage-2 shared table by tid at `COFAC_THREADS_MAX`, so the clamps are
  load-bearing and hip-port takes them as main has them, and `k_cofac_ecm`
  carries `__launch_bounds__(256)` (ceiling only). Rho-only `k_cofac` still
  has no bound, as before. The original reasoning follows.
  hip-port took the bench.h macro, since bench.h is shared,
  but neither the annotation nor the clamps. The CUDA change fixes a register
  cliff; on gfx1103 five of the six `k_cofac` instantiations are pinned to
  1 block/CU by static shared memory, not registers, so a register-targeted
  bound cannot buy a second block -- and `maxThreads/blk` is 1024, so there is
  no ceiling for the clamps to protect. See `bench/HIP_TUNING_PLAN.md`,
  "Deliberate NON-port", for the measured table and what would change the call.

### The divergences

| # | CUDA file | What it is missing | HIP commit |
|---|---|---|---|
| 1 | `bench_main.cu` | out-of-range remap of a client-assigned GPU ordinal | `e769470` |

**Re-audited 2026-09-12** against main at `3e15fec`, after the mirror sync.
Both original entries were stale; the table above is what survived.

**Resolved: `pipeline.cuh`'s "BOINC progress pinned at 99%" (was #1,
`eb72ede`).** The core of it -- `if (rc == 0 && !stopped)
bench_boinc_fraction_done(0.99)`, so a band that took a signal partway does
not report 99% -- is now byte-identical in `pipeline.cuh` and
`pipeline_hip.cuh`. It reached main independently; nothing was ported for it
here. `pipeline_hip.cuh` does still carry a second progress guard the CUDA
build has not got (`bench_boinc_progress_suspend` around the slab-size
calibration pass, without which the throwaway pass's 1/1 sets a 99%
high-water mark for the whole workunit), but that is NOT a divergence to
port: the calibration pass is HIP-only (`cplan` appears 12 times in
`pipeline_hip.cuh` and 0 times in `pipeline.cuh`), so there is nothing on the
CUDA side for the guard to wrap. It becomes portable only if HIP_TUNING_PLAN
item 7's auto-calibration is ever ported.

**Narrowed: entry 1 above (was #2).** The original wording -- "GPU-ordinal
fallback + BOINC diagnostics" -- claims more than is still true.
`bench_main.cu` DOES have the client assignment winning over `--device`, the
ordinal bounds check, and the stderr diagnostics. What it does not have is
the treatment of an assignment this process cannot honour: `bench_main_hip.cpp`
distinguishes a client assignment from an operator `--device` (`device_from_boinc`)
and, when the ordinal exceeds the device count, runs on `ordinal % ndev` with a
stderr note rather than failing the task -- the case where a host runs more
than one task per GPU, or the client counts devices the runtime will not
enumerate. `device_from_boinc` and the remap appear 0 times in `bench_main.cu`.
A CUDA volunteer in that position loses the task outright.

**Resolved, 2026-09-06: `cofac.cuh`'s ECM stage 2 shared denominator.** This
was divergence #2 (`43ea104`, HIP-only) until a k8s pod with a real RTX 4090
(`nvidia/cuda:13.0.3-devel-ubuntu22.04`, CUDA 13.0.88) made it possible to
actually test the port on NVIDIA hardware instead of guessing. Applied via
`git apply` from `43ea1042`'s isolated cofac_hip.cuh diff (the same commit's
gfx10 flat-scratch fix is HIP-build-only and not part of this) to **both**
`main`'s `bench/cofac.cuh` and this branch's frozen copy, so the two stay in
sync rather than main drifting ahead of hip-port's own CUDA file. Confirmed
byte-identical between the two after patching (mod line endings). Measured on
that RTX 4090, n=5 interleaved runs, same job as the AMD measurement below:
algebraic (ECM) queue 11.402 -> 10.894 ms, **-4.46%**, arms non-overlapping;
rational (rho) queue flat (7.054 -> 7.052 ms) as the same-job control. Almost
exactly the AMD number (~4.6%) -- expected, since the change is architecture-
neutral algebra, not an AMD-specific trick. `make -C bench bench` exit 0,
cofcheck.sh 51 PASS / 0 FAIL, relations byte-identical with or without it
(86845 bytes, `cmp` clean). Documented for CUDA readers in `main`'s
README.md, next to the existing rho/ECM method-selection paragraph; the full
derivation stays here, in the section below, since that is where it was
discovered.

**Resolved, 2026-09-06: `bench_kernels.cu`'s `ss_first` reduction work.** This
was divergence #2 (`1b779b0`, `3a8049d`, `711cdaf`, HIP-only), and it was the
one the original note above was most cautious about: "the win is AMD-shaped
... on NVIDIA the same change is still a win in principle but the size is
unknown and unmeasured -- measure before porting, do not assume -16%." Measured
now, on the same RTX 4090 pod as the cofac.cuh port above. Extracted the
cumulative diff across all three commits against bench_kernels.hip/
pipeline_hip.cuh, retargeted every hip*->cuda* API call (including the one
non-mechanical rename in this diff, `hipHostFree` -> `cudaFreeHost`, which is
a word-order change, not a prefix swap) and both file paths, then applied to
**both** `main`'s and this branch's `bench_kernels.cu`/`pipeline.cuh`.
Verified the retargeting introduced no logic drift by reverse-substituting the
patched CUDA lines back to HIP names and diffing against the original three
commits' added lines -- byte-for-byte identical. `make -C bench bench` exit 0
on the first try, cofcheck.sh 51 PASS / 0 FAIL, relations byte-identical with
or without it (86845 bytes, `cmp` clean). Timing, n=5 interleaved,
`--stage apply --reps 100`, oracle/c183: apply 12.367 -> 10.700 ms, **-13.5%**,
arms non-overlapping. The caution was warranted -- do not assume the AMD
percentage carries over -- but this one really is a substantial win on NVIDIA
too, for a different reason than on AMD: RTX 4090 has hardware integer
division, so the gain here is fewer arithmetic instructions and fewer table
loads per small-prime hit, not the elimination of a slow software-emulated
divide the way it is on RDNA.

**1. RESOLVED by main's slabcal.cuh (101cbfc sync):** `pipeline.cuh` still pins BOINC progress at 99%. Verified: it has zero
occurrences of `bench_boinc_progress_suspend`. `calibrate_slab_rows()` runs a
throwaway single-q band through the same run_pipeline_impl that reports
progress; with qgen NULL and nq 1 the fraction is nqdone/nq == 1.0, clamped to
0.99, and BOINC's nondecreasing rule makes that the floor for the whole task.
This is a live bug, not a missing optimisation -- it only does not bite because
nothing currently ships a BOINC-linked CUDA build. Fix is the
suspend/resume bracket around the calibration call.

**2. `bench_main.cu` has no GPU-ordinal fallback and no BOINC GPU
diagnostics.** Verified: zero occurrences of `device_from_boinc` or
`bench_boinc_log_gpu_assignment`. Both builds link BOINC, so this one is a
genuine gap rather than dead weight: a client assigning an ordinal the process
cannot see fails the task outright instead of remapping modulo the visible
count.

Not in the table, because they are toolchain rather than source: the HIP build
scripts carry `+enable-flat-scratch` (the gfx10 stage-2 correctness fix) and
the 30-target GFX_ARCH=all list. Neither has a CUDA analogue.

## Soft failures: a degraded task beats a dead one

A field report showed BOINC tasks dying like this:

    side 0: bucket array OVERFLOWED by 1 records
    band FAILED after 3373 generated q; the .part is kept
    called boinc_finish(-1)

3373 special-q of work thrown away over a one-record shortfall, and a
volunteer left with an error they can neither see nor act on. Three per-slab
conditions are now SOFT -- warn, skip that slab, keep the band alive:

| condition | was | now |
|---|---|---|
| bucket array overflow | band FAILED | skip slab, continue |
| norm overflow | band FAILED | skip slab, continue |
| truncated factor list | band FAILED | skip slab, continue |
| every slab of a q skipped | "no survivors" -> FAILED | count a lost q, continue |

**Why this cannot emit a bad relation, structurally.** All three are tested
BEFORE intersect/TD/emit, so a skipped slab contributes nothing to the
relation file. Dropped bucket records can only LOWER a position's log sum, so
an overflow costs survivors it never invents. The cost is yield, never
correctness.

The fourth row is the trap worth remembering: "an entire q with no two-sided
survivors is suspicious and remains fatal" is a real invariant, and leaving it
alone would have converted every bucket overflow back into a dead task by the
back door. It is still fatal when the sieve actually RAN -- only
explained-zero is tolerated.

**Measured, not argued.** Overflow is hard to provoke by shrinking `cap`,
because `cap` is a global per-region capacity: scale it down and EVERY region
overflows at once, which is not the field failure. Real overflows come from
per-q distribution variance. So the mixed case was forced synthetically
(overflow every third slab):

    31 slabs skipped, exit 0, 956 relations against 1459 for the clean run,
    and every relation still verified: 11751/11751 and 5230/5230 PASS

The worst case (cap/8, every slab of every q lost) also exits 0 with correct
counters, where before it was a guaranteed boinc_finish(-1). With no overflow
at all, relation output is byte-identical to the previous build at logI
14/15/16 -- the change is a no-op on the normal path.

**Two things this deliberately trades away.**

1. A host that skips a slab returns fewer relations than one that does not. If
   the project validator compares results BETWEEN hosts rather than checking
   validity, these partial results may now fail validation instead of
   erroring. Same credit outcome, different failure mode.
2. Norm overflow and truncated factor lists usually mean a MISCONFIGURED job
   (mfb too generous, PIPE_K too small), not a transient. A job that trips
   them everywhere now yields almost nothing while exiting 0. The end-of-band
   counter names those two specifically and says mfb/PIPE_K needs attention --
   that line is what keeps the failure visible. Do not remove it.

Warnings are rate-limited (8 for overflow, 4 for each TD condition) with true
totals in the end-of-band summary: stderr is uploaded under BOINC, and
unbounded per-event logging has already produced hundreds of duplicate lines
once in this project's history.

Both builds carry this -- see the authorised exception in the ground rules.

## Kyle's main pull (d5e9495..1662629) ported into hip-port

Main moved forward with a large batch of work while hip-port sat still. Two
requests covered the whole pull: first the `enum bench_outcome`/`PIPE_RC_`
degradation-and-outcome system specifically, then everything else that
remained. Both are recorded here together since they are one porting effort
against the same pull.

**`enum bench_outcome` / `PIPE_RC_`** (`bench.h`, `boinc_support.cpp`,
`bench_main_hip.cpp`, `pipeline_hip.cuh`): the same soft-skip mechanism above,
carried one step further -- a degradation ceiling (`PIPE_LOST_MAX`/
`PIPE_SLAB_SKIP_MAX`) on top of the soft skips, a `BENCH_EXIT_UNSUPPORTED`/
`BENCH_EXIT_DEGRADED` exit-code split, and `bench_boinc_finish()` taking an
outcome instead of a bare status so BOINC is told STOPPED/UNSUPPORTED/DEGRADED
apart from a real success. `watchdog.c`/`.h`'s own exit code
(`BENCH_EXIT_STALLED`) was reserved at this point but not reachable yet, since
watchdog itself came later in the same pull -- see below.

Ported by diffing against main's real text throughout, not by paraphrasing --
worth recording because paraphrasing is exactly where this went wrong the
first time. A self-check against main's actual source (`git show main:...`)
found and fixed: an invented end-of-band comment paragraph that did not match
main's wording; a stale terminal message that still named `rtmp` after
`pipe_finalize_outputs` had already removed it (main had fixed this, the port
initially had not); two spots where `PIPE_K` references were dropped on the
mistaken belief that PIPE_K does not exist on this branch (it does -- see
below, just not yet configurable from the build script at the time); two
stale `pipeline.cuh`/`bench_main.cu` filename references left over from
copying main's comments verbatim; and one real logic bug, not a copy error --
the `--stop-file` existence check and the `--relations` misconfiguration
check were in the wrong order relative to main, which would defer forever
under a managed client instead of reporting the misconfiguration once.
Verified via full rebuild + cofcheck.sh (52/52) + a real `--pipeline` run.

**Everything else in the pull**, ported next:

- **`watchdog.c`/`.h`, new files, copied verbatim.** Confirmed portable
  before touching anything: pure host C, no CUDA/HIP API at all ("It never
  touches CUDA" -- watchdog.h's own header comment), and already handles
  Windows via `_WIN32`-gated native `HANDLE` threads instead of pthreads --
  Kyle built it cross-platform from the start, so no HIP-specific work was
  needed in the file itself. Wired into `bench_main_hip.cpp` (`--watchdog`/
  `--watchdog-kill`/`--watchdog-log`, `wd_start`/`wd_arm_kill`/`wd_stop`,
  phase labels at `setup`/`setup.resume`/`setup.factor_base`) and into
  `cofac_hip.cuh` (`wd_phase("resume.check_relations")` inside the
  multi-gigabyte `--check-relations` gate). Added `watchdog.c` to both
  `build_windows_hip.bat` and `build_windows_hip_boinc.bat`'s host-C compile
  loop and link line -- no `-lpthread` needed on Windows, unlike the Linux
  Makefile, since the Windows path never touches pthreads at all.
  **Verified on real hardware**: a real `--pipeline` run with `--watchdog 1`
  correctly reported `phase setup.factor_base` while loading the 115 MB
  `c183.fb1` (exactly the `wd_phase("setup.factor_base")` call this port
  added), to both stderr and `--watchdog-log`; `gpu util n/a` is the correct
  answer on this hardware, since NVML has nothing to bind to on an AMD card.
  `BENCH_EXIT_STALLED`'s bench.h comment ("NOT YET REACHABLE ON THIS BUILD")
  is now WRONG and needs updating once the exit path itself is exercised --
  flagged, not yet fixed, since wd_arm_kill's actual kill path (as opposed to
  the reporter, which is verified above) was not exercised this session.

- **`PIPE_K` became a real build knob here** (it already existed as a
  `#define` on hip-port from the earlier soft-failure work, just not
  build-script-configurable). Main's Makefile grew a validated
  `PIPE_K ?= 16` in `[2,32]`; both `.bat` scripts got an equivalent
  `PIPE_K`/`PIPE_K_DEF` block (numeric range check, not Makefile's
  `$(filter)`-based word-list -- there is no `$(shell)`-injection risk in a
  plain `if` comparison, so the lighter check CF_LMAX already used was
  enough) threaded into `CFLAGS`/`CXXFLAGS`/`HIPFLAGS` in both scripts.

- **`slab.h`'s auto-slab target became region-relative, not just an absolute
  position count** (finding 79 on main: `fill` is minimised at a fixed
  *bucket-region count*, so the old flat `2^29`-position target was wrong by
  a growing factor at any `--region` other than the default 14). This
  directly intersected this session's own earlier gfx1103 tuning
  (`SLAB_PERF_TARGET_LOG2`/`TRIGGER_LOG2`, `BENCH_HIP_BUILD`-gated to 27/28):
  those two macros are gone on main, replaced by one `SLAB_PERF_REGIONS`
  region count (`trigger = target * 2` is now derived, not hand-maintained).
  Re-expressed HIP's own measurement in the new unit rather than dropping it:
  `SLAB_PERF_REGIONS = 8192u` for `BENCH_HIP_BUILD` (main's default is
  `32768u`), which reproduces the already-measured 2^27-position optimum
  exactly at the default `--region 14` this box's whole tuning history was
  measured at. **Not independently re-verified**: whether 8192 *regions* is
  really gfx1103's invariant at OTHER `--region` values, as opposed to some
  other quantity that happens to equal 8192 regions at region 14, was not
  re-measured -- flagged in `slab.h`'s own comment rather than assumed
  solved, the same way main's own finding-79 fix was itself a real measured
  correction to an earlier assumption. `slab_perf_jmax`/`slab_make_plan`
  gained a `log_region` parameter; every hip-port call site (`pipeline_hip.cuh`
  -- both the real plan and the startup slab-size calibration this session
  added earlier -- and `bench_main_hip.cpp`'s `--region` validator, now
  `slab_region_ok()`) was updated to pass it through. Calibration's own
  candidate set ({2^27, 2^28, 2^29} absolute positions) was deliberately
  LEFT AS ABSOLUTE rather than re-expressed as regions: those exact values
  were measured and safety-bounded already, and re-deriving them from a
  region count would be new, unverified tuning behaviour dressed up as a
  mechanical port -- flagged in the code as a real gap (calibration does not
  yet adapt to a non-default `--region`), not silently "fixed" without
  measurement.

- **`bench_kernels.hip` gained the `--fill-streams` diagnostic** (item 1:
  is the fill kernel's performance knee per-kernel or per-device, tested by
  running N independent fill workspaces concurrently on N streams against
  the same N issued serially and against one kernel at N times the blocks).
  Retargeted from main's CUDA text via the same cuda*->hip* mapping already
  established for this file, then verified by reverse-substituting hip*
  names back to cuda* and diffing the result against main's actual source
  byte-for-byte -- identical, confirming no logic drift from the mechanical
  retargeting. Purely a `run_bench` (benchmark harness) diagnostic; the
  pipeline explicitly refuses the flag (`harness_only[]`) and the CUDA build
  is untouched.

- **`cofac.cuh`/`cofac_hip.cuh`**: doc-comment corrections to the ECM
  stage-2 shared-denominator writeup (a "blast radius when the scaling isn't
  a unit" paragraph, and a correction that the batched baby-step form does
  NOT reduce peak storage the way an earlier version of that comment
  claimed) plus the `wd_phase` call above.

- **`td.cuh`'s `ss_magic_build`** (shared, byte-identical between builds)
  gained a `logI` parameter in place of precomputed `kshift`/`ihalf`, a
  `[2,20]` `logI` guard, and a bound-before-build reordering (the 2^31-proof
  is now checked before the 64-bit reciprocal divide, not after, so a
  refused entry no longer pays for a divide whose answer gets thrown away).
  Its callers (`bench_kernels.hip`, `pipeline_hip.cuh`) were updated to the
  new signature and to pass a row divisor's actual `J/g`, not a flat `cfg->J`
  -- `hsg`/`S->hsg` (the row-divisor array) already existed on hip-port
  before this pull, so this was a call-site fix, not a new feature.

- **hip-port's own CUDA-mirror copies** (`pipeline.cuh`, `bench_kernels.cu`,
  `cofac.cuh`, `bench_main.cu`, `slabtest.cpp`, `normscan.c`, `testsieve.sh`)
  were confirmed byte-identical to old-main before this pull and were synced
  wholesale to new-main's content -- these are meant to mirror main exactly
  and had no HIP-specific divergence to preserve. `RESULTS.md`/`STATUS.md`
  (main's own CUDA-hardware experiment log, no HIP equivalent or relevance of
  their own) were synced too, purely so the "finding 79", "finding 85", etc.
  references now scattered through the ported comments resolve to something
  in this tree.

- **`skipcheck.sh`/`degradecheck.sh`**, main's new test scripts for the
  norm-width skip and degradation-ceiling paths respectively, were copied
  over (`./bench`-invoking shell scripts, no CUDA-specific content beyond one
  negative "no CUDA error" grep in skipcheck.sh that passes regardless of
  HIP's actual error-string wording, since it is checking for absence).
  **NOT YET RUN on hip-port**: both need one-time setup this session did not
  do -- `degradecheck.sh` needs a `PIPE_K=8` rebuild (now possible via the
  new build-script knob above) and `skipcheck.sh` needs a `BN_LIMBS=6`
  rebuild plus a standalone `normscan.exe`, which has no Windows build target
  yet (main's Makefile builds it from `normscan.c` + the same host objects
  `fbgen_gpu_hip.exe` already used; likely buildable the same way, not
  attempted). Flagged as follow-up, not claimed done.

**Verification for the whole pull**: full `build_windows_hip.bat` rebuild,
exit 0, at each major milestone; `cofcheck.sh` 52/52 on the final build; a
real `--pipeline` run against `oracle/c183` confirming both the ordinary path
(7 relations, matching prior runs) and `--watchdog`'s reporting path (above)
work end to end on real gfx1103 hardware.

## Sync to main 101cbfc: forks re-derived, not patched (2026-12-13)

Main's history was rewritten between syncs (MERGE_PLAN.md: e31c65d, then
Kyle's 39 commits, then a 32-commit replay of old main). The old sync point
`bba2da8` is not an ancestor of new main, so the usual forward patch of the
CUDA diff into the HIP forks rejected 42 of 350 hunks, carrying about 2,268
lines, and would have left hybrids. Tag `hip-port-sync-base` (= bba2da8)
marks the old base.

**Method: re-derive.** Each fork = hipify-perl(new main's CUDA file) + the
HIP-only residual, where the residual is diff(hipify-perl(old main's CUDA
file), hip-port's fork). That residual is the complete statement of what
the HIP side adds: about 80 hunks and 1,100 lines across the five forks.
Proof of method: hipify(old) + residual reproduces hip-port's forks exactly.
Applied with `patch --fuzz=2`; the rejects were resolved by hand, each one
either carried forward, adapted, or dropped because the code it touched is
gone. Do the next rewrite sync this way too.

**What died.** The fork's own slab calibration: `calibrate_slab_rows()`, the
forced_j path (section 6 of the old handoff), `g_runlog_quiet` and its
guards, `--slab-fixed` and `SLAB_PERF_MAX_SAFE_LOG2`. Main's `slabcal.cuh` replaces
all of it (see HIP_TUNING_PLAN.md item 7's note). slabcal.cuh is kept
byte-identical; pipeline_hip.cuh maps its four CUDA names to HIP with
`#define`s around the `#include`.

**What was kept or adapted, HIP side.**
- `SLAB_PERF_REGIONS` 8192 under `BENCH_HIP_BUILD` (slab.h). Calibration walks
  DOWN from it only.
- The BOINC `BOINC: slab plan:` stderr line, now labelled from slabcal's
  `calib_rows` ("calibrated", "--slab-j forced", "built-in default").
- `tuned_card_defaults` is called with compute capability 0.0 on HIP: its
  rows key on CUDA cc, and RDNA4 reports 12.0, which would have inherited
  Blackwell's sparse_apply / norm_interp / slab_fill_ahead unmeasured.
  Since the retune below, sparse_apply and norm_interp are set to 1 on HIP
  after that call, on HIP's own measurement; slab_fill_ahead stays off.
- Launch bounds: measured values kept (k_apply (512,2), k_fill_l1/l2 (512,1)).
  New sites get the thread ceiling only: k_cofac_ecm (256), whose stage-2
  table is now striped by tid at COFAC_THREADS_MAX; k_fill_s0_dyn,
  k_intersect_bitmap and the k_apply variants; and td.cuh's four via
  `TD_LAUNCH_BOUNDS`. Rho-only k_cofac stays unbounded as before.
  `cof_chunk_floor`'s and `cf_run_rounds`' COFAC_THREADS_MAX clamps are taken
  from main, because k_cofac_ecm's shared table needs them.
- Warp masks: 64-bit on HIP everywhere, via `TD_FULL_MASK`/`td_mask_t` in
  td.cuh and literal widening in the forks; the `__match_any_sync` leader
  idiom uses 64-bit peers (`__ffsll`, `__popcll`).
- Build scripts: `tuned.c` and `sym.c` added to both HIP .bat files. sym.c uses
  `__int128`, which cl.exe cannot compile, so it goes through ROCm's
  clang-cl with the same flags (`clang_rt.builtins` supplies `__modti3`).
- Stale text removed: two comments claimed "this HIP build drops
  `__launch_bounds__` from k_apply", untrue since item 1's (512,2).

**Offline codegen, gfx1030 / gfx1201 / gfx1103** (`-Rpass-analysis=
kernel-resource-usage` on bench_kernels.hip, BN_LIMBS 12, CF_LMAX 4): zero
VGPR spills in any kernel on any target, no dynamic stack; max LDS 65,536
B/block (k_cofac rho<4>, at the 64 KB limit as before); max scratch 580
B/lane. Kyle's new ECM stage 2 (k_cofac_ecm<L,s2>): 116-227 VGPRs, 256-480
B/lane scratch, which is local arrays rather than spills; SGPR spills 24-39, which go to VGPR
lanes; 16/24/32 KB LDS.

**Gates on gfx1103** (bench_hip.exe as bench.exe, C:\rocm\bin on PATH):
the binary before the review fixes (md5 9fcf9831...), all six GPU gates in one sequential run; cofcheck, calibcheck and instcheck re-run after the fixes, below.

| gate | result | read |
|---|---|---|
| `cofcheck.sh` | 114 PASS / 5 FAIL / 1 SKIP | SKIP is the known `large B1 with derived B2`. The five FAILs (`merge`, `merge merge-cut 32 threads 64`, `merge merge-cut 5 threads 256`, `merge skip57`, `sparse-apply output identity: unslabbed`) are new main arms that assume c183 is ONE slab, true at CUDA's 32768 regions, false at HIP's 8192 (four slabs, so `--fill-merge` turns itself off). Rerun by hand with `--slab-j 16384`: every merge arm reports one launch, byte-identical, 37 relations; sparse-apply's slab counts match the expected strings exactly, byte-identical. Not a defect. cofcheck.sh not patched. |
| `fillcheck.sh` | 100 ok, 1 FAIL | the FAIL is `c194-i16`: `oracle/c194.roots1.m16` is not in this checkout (known) |
| `instcheck.sh` | 11 PASS / 1 FAIL / 1 SKIP | FAIL is the known Win32 SIGTERM case; new SKIP is `--device 1` (one GPU) |
| `chunksimcheck.sh` | PASS, ~50,000 checks | control at 556dc15 fails as it must (28 violations) |
| `calibcheck.sh` (new) | 18 / 18 | calibration runs, says so once, probes silent, relations identical calib / nocal / pinned / other |
| `symcheck.sh` (new) | 5 PASS / 0 FAIL | host-only; built with Strawberry gcc into scratch (`BENCH_DIR=`), not the cl/clang-cl objects |
| `chunkcheck.sh ./bench_hip.exe ../oracle/c183.poly 200 384` | PASS | **use 384 curves, not 192.** The 4th argument is `--ecm-curves`, a dial for how long a cofactor launch runs; the gate needs a launch over the 1000 ms bound, or it FAILs rather than pass without testing anything. With Kyle's faster ECM, 192 no longer gets there. Measured on the final binary: 384 fired at **1652 ms** (9216 -> 4464 records/launch), controller then silent; 768 also passes (on the pre-review-fix binary, identical cofactor code) but fired at **2467 ms**, past Windows' default 2 s TDR (it did not reset here; not investigated), so do not use it. 384 leaves ~650 ms over the bound and ~350 ms under 2 s. Launch time is not linear in curves (192: under 1000 ms; 384: 1652; 768: 2467), so re-measure rather than scale if ECM changes again. |

**After the review fixes** (final binary md5 bfbfe598...): cofcheck 114 / 5 /
1 (the same five geometry FAILs), calibcheck 18 / 18, instcheck 11 / 1 / 1
(the same SIGTERM case), all identical to the run above; the BOINC variant
(`build_windows_hip_boinc.bat`, gfx1103) compiles and links, so the
`HAVE_BOINC`-only slab-plan line and the boinc_support.cpp change build.
chunkcheck at 384 curves WAS run on the final binary (row above). fillcheck
and chunksimcheck were not re-run after the fixes, which
touch no fill, controller or cofactor code.

**Adversarial review of the re-derivation** (4 reviewers by dimension, 1
skeptic per dimension told to refute: 13 findings, 9 confirmed, 4 refuted).
Confirmed and fixed:
- **A HIP fix lost in the re-derivation (important).** The old fork guarded
  the never-reset warning budgets `g_warned_bucket_ovf` (8) and
  `g_warned_td_trunc` (4) on `!g_runlog_quiet`. That guard died with
  g_runlog_quiet, and slabcal's `runlog_quiet(1)` only drops the print after
  the counter has advanced. So calibration probes on qlist[0] spent the real
  band's slots. Fixed in pipeline_hip.cuh with a `thread_local`
  `t_pipe_calib_pass`, set from `cfg->calib_pass` at the top of
  run_pipeline_impl. **Measured**, PIPE_K=2 build, c183, 3 q: control build
  (flag forced 0), calibrated = **0** truncation warnings; fixed build,
  calibrated = **4**, the same as `--no-slab-calib`; relations identical in
  all three. Main has the same flaw.
- Two fork headers claimed "no hand fixes needed", and two more copies of the
  "HIP drops k_apply's `__launch_bounds__`" text survived. All rewritten.
- `bench_dump_kernel_attrs` probed k_apply at the pre-finding-128 shared
  memory sizes (17408/33792). Now computed as k_apply_smem does (cells +
  tiny table: 16592/32976).
- Mirror gaps: `bench/tools/{analyze,gaps,relcmp}.py` (main moved them out of
  oracle/; the sync took the deletions, not the adds) and `bench/lpbsweep/`
  (19 files, missing since before this sync) are now mirrored.
  `degradecheck.sh`'s exec bit is restored (100755, as main has it).
- boinc_support.cpp drift that predates this sync: recorded in the
  ground-rules table, and the CUDA wording is restored to main's.
- **Resolved 2026-12-14** (see "Per-thread default stream" at the end):
  both HIP .bat files now pass `-fgpu-default-stream=per-thread`, and the HIP
  default is `--instances auto` again. The original item:
  **Open, not fixed: no per-thread default stream on HIP.** Main's Makefile
  passes `--default-stream per-thread` for `--instances`; the HIP .bat files
  pass no `-fgpu-default-stream=per-thread`. So instances share the legacy
  null stream, and kernel-level overlap between them is lost. Relations are
  unaffected. The comment claiming otherwise is corrected in
  pipeline_hip.cuh. Adding the flag changes stream semantics build-wide and
  needs instcheck plus a timed comparison on AMD first. The comparison
  without the flag has since been made, and lost: the HIP default is now
  `--instances 1` (see the retune section below).

Refuted: td.cuh's index copy lagging the working tree (an uncommitted state,
not a defect); `FILL_ROWS_I16_MIN_SMS` against the AMD CU count (twice;
deliberately keyed on parallel width, and the old fork already had it);
k_fill_s0_dyn's grid formula (correct for any grid size, and HIP is treated
as an untimed card by design).

**Upstream issues found, not fixed here (all three are main's):**
- poly.c dropped the msieve-style `N:` alias for `n:` in the replay; old main
  80f5869 accepted both.
- slabcal probes spend the soft-skip warning budgets (the lost HIP fix
  above; main has the same code).
- main's build_windows.bat does not compile sym.c (and could not with cl.exe,
  because of `__int128`), but fbgen.c calls `sym_order_roots`.

**Deploy note:** ckpt.h's fingerprinted job text gained per-side b1/b2 and an
`abort=` field in this pull, so a checkpoint
written by the ef101ca deploy will not resume under this build.

## HIP default retune after the 101cbfc sync (2026-12-13)

Asked whether the sync needed a retune and how it compared to the release.
Every number here is from this box's gfx1103 iGPU, at the user's request (the
machine rule: measure here when asked, do not generalise to discrete cards).
Job: c183, `--pipeline --cofactor`, deployed geometry (logI 15); interleaved
arms, 10-20 s pauses, relations byte-identical in every arm unless noted.

**Release (ef101ca) against the sync (e265391), before the retune**, 40 q,
5 rounds, every new run faster than every old one:

| | ef101ca | e265391 |
|---|---|---|
| wall per q, COMPLETE (median) | 483 ms | 370 ms (-23%) |
| whole process (median) | 26.8 s | 20.3 s (-24%) |
| relations | 1878 | 1876 (strict subset; main's cof-abort rule) |
| device memory, steady state | 2.74 GB | 2.27 GB |
| device memory, peak | 4.32 GB (old calibration's 2^29 probe) | ~2.3 GB |
| host working set, peak | 1855 MB | 386 MB (both ~385 MB with calibration off) |

The gain is mostly Kyle's cofactor work: device time 53 -> 23 ms/q, and the
old build's ~68 ms/q of in-loop cofactor flushes are gone.

**Knob sweep on e265391** (slab pinned at calibration's 2048 rows, 3 rounds):
slab 4096 +5.4%, 8192 +51%, 16384 +177% (calibration already picks 2048, so
no change); `--sparse-apply` -7.9%; `--norm interp` -2.7%; both -10.2%;
plus `--no-fill-s0-dyn` -11.3% total; release small-sieve cuts 64/1024 +1.6%
(keep main's 36/256); `--no-fill-skip57` +0.6% (keep); `--cof-abort 0` +2.2%
for 2 more relations (keep the abort rule). `--instances` on a bounded 300-q
band: auto picked 2, 128.5 s, against 121.4 s for `--instances 1`.

**Changed (bench_main_hip.cpp only, HIP fork; CUDA untouched):**
- `card_def.sparse_apply = 1`, `card_def.norm_interp = 1` after
  `tuned_card_defaults(0, 0, ...)`. Their shape checks still apply.
- `--fill-s0-dyn` off by default when k_fill_atomic runs HIP's default grid
  (FILL_BLOCKS_DEFAULT x FILL_THREADS_DEFAULT); any other grid, from a flag
  or a saved entry, keeps side 0 on k_fill_s0_dyn, the same untimed-grid rule
  main uses for sm_86. (First draft forced it off unconditionally; review
  caught that it moved side 0 onto untimed grids.)
- `cfg.instances = 1` instead of auto. `--instances auto` and `N` still work.
  **Superseded 2026-12-14**: auto again, with a per-thread default stream
  (last section).

**After the retune**, same binary, 3 rounds:

| | old HIP defaults | new defaults | change |
|---|---|---|---|
| logI 15, 40 q, wall per q | 361 ms | 322 ms | -10.8% |
| logI 16, 20 q, wall per q | 1162 ms | 981 ms | -15.6% |
| 300-q bounded band, whole process | 128.6 s (auto -> 2) | 110.8 s | -13.9% |

The s0-dyn check at logI 16, against the new defaults rather than the old:
new defaults + `--fill-s0-dyn` 1000 ms, new defaults 981 ms, so off still wins.

Against the release that is about 1.5x throughput per q at logI 15.

**Not measured:** any discrete RDNA card. sparse-apply and norm interp are
algorithm choices main turns on for sm_86/89/120 too, so they should carry;
s0-dyn's -1.1% and the instances result depend on occupancy and on the
missing per-thread default stream (added since, last section), and could
differ on a discrete card.

**Gate coverage this changes -- run `sh hipcheck.sh` after the usual gates.**
The HIP defaults now differ from main's, which opens three holes in main's
gate scripts. `bench/hipcheck.sh` (HIP-only, new) closes them without
modifying those scripts:
- no gate script passes `--fill-s0-dyn`, so on HIP nothing ran
  k_fill_s0_dyn. hipcheck re-runs fillcheck.sh unmodified with every
  `--pipeline` run forced to `--fill-s0-dyn` by a wrapper `bench` in a scratch
  directory beside bench/, after showing the flag reaches the kernel.
- instcheck's "default on a short band" case is vacuous on HIP (the default
  is 1, so auto never runs). hipcheck asks for `--instances auto` on a one-q
  band and requires "auto: 1 ... too short for two". (Not vacuous since
  2026-12-14, when the default became auto again. instcheck's case passes
  whatever the default is, so since then hipcheck also requires `--help` to
  show `[auto]` for `--instances`: that is what catches a legacy-stream
  build, or a ROCm that stops defining HIP_API_PER_THREAD_DEFAULT_STREAM.)
- sym.c is compiled with ROCm's clang-cl in the HIP build (`__int128`), not
  the compiler symcheck.sh's own build uses, and nothing ran `--sym` in
  bench_hip.exe. hipcheck runs sym4e and sym4r with and without `--sym` and
  `--check-relations` both.
cofcheck's comments about the norm default describe main's cards, not HIP
(not patched).

**Gates on the retuned binary** (gfx1103), all matching the pre-retune
baseline in the sync section above:

| gate | result |
|---|---|
| `cofcheck.sh` | 114 PASS / 5 FAIL / 1 SKIP: the same five one-slab FAILs and the same SKIP; run twice, before and after the review fixes |
| `calibcheck.sh` | 18 / 18 |
| `instcheck.sh` | 11 PASS / 1 FAIL / 1 SKIP: the Win32 SIGTERM case and `--device 1` |
| `fillcheck.sh` | 100 ok, 1 FAIL: `c194-i16`, whose `oracle/c194.roots1.m16` is not in this checkout |
| `chunksimcheck.sh` | PASS (its control fails as it must, 28 violations) |
| `chunkcheck.sh ./bench_hip.exe ../oracle/c183.poly 200 384` | PASS: valve fired at 1540 ms (9216 -> 4788 records/launch), then 1167 ms, then silent |
| `hipcheck.sh` (new) | all PASS: wrapper reaches k_fill_s0_dyn (48 x 128); fillcheck with `--fill-s0-dyn` forced 100 ok (c194 SKIP, missing input); `--instances auto` on one q says "too short for two"; `--sym` sym4e 2,233,398 / `--no-sym` 2,233,400 and sym4r 2,138,703 / 2,131,460 relations, every one verified by `--check-relations` |

The driver-version logger's rewrite (RegGetValueA) was exercised by forcing
`HIP_VISIBLE_DEVICES=7`: it printed this box's driver
(32.0.32029.2010, 11-18-2026) after "no ROCm-capable device".

## Per-thread default stream, and `--instances auto` again (2026-12-14)

Asked to test the open item above before closing out the retune. Main's CUDA
build passes `--default-stream per-thread` (Makefile `NVCC_STREAM`) so that
`--instances` pipelines, each on its own host thread, overlap on the device.
The HIP build had no equivalent, so every instance's stream-0 work shared the
legacy null stream, and two instances lost to one.

**Change.** `HIP_STREAM=-fgpu-default-stream=per-thread` in HIPFLAGS of both
`build_windows_hip.bat` and `build_windows_hip_boinc.bat`. clang lowers
`<<<>>>` to `hipLaunchKernel_spt` and the headers remap every stream-0 API
call to its `_spt` form. Checked in the objects: bench_kernels_hip.obj and
fbgen_gpu_hip_lib.obj import only `_spt` stream calls, and no legacy
stream-ordered call is left (bench_main_hip.obj makes none). For the legacy
stream, set `HIP_STREAM=-fgpu-default-stream=legacy`. An empty value does not
work, because cmd treats it as unset and the default comes back. The HIP
default is `--instances auto` again (`cfg.instances = 0`, main's text), but
only in the per-thread build: bench_main_hip.cpp keys it on clang's
`HIP_API_PER_THREAD_DEFAULT_STREAM`, so a legacy-stream build defaults to 1
and says so in `--help` (two measured slower there). Two fixes came with it:
- `fbgen_gpu.hip`: `hipMemcpyToSymbol(HIP_SYMBOL(x), ...)` does not compile
  under the flag. The `_spt` remap is an extern "C" function taking
  `const void *`, with none of the `const T &` template overloads (those are
  declared before the remap and are not renamed), so a scalar or struct
  `__constant__` fails. Now `HIP_SYM_ADDR(x)` = `((const void *)&(x))`,
  correct in both modes; in a legacy build the non-template wins the tie.
- `bench_kernels.hip`'s `--fill-streams` harness: `hipDeviceSynchronize()`
  after its setup copies and memset. The fence was implicit under the legacy
  stream and is not under a per-thread one. It is timing harness only
  (`--pipeline` refuses the flag), and main's copy has the same gap.

**Audit before the change**: 6 readers plus a HIP-semantics reader, each
batch checked by a skeptic. Every stream in the pipeline except
`st_side[0/1]` is created non-blocking, so those dependencies were already
written out. The two blocking side streams (`--fill-concurrent` only) have
theirs stated with events (`hipStreamWaitEvent(st, S->ev[4])`). The band to
cof-async handover uses `hipStreamSynchronize(0)`, which under the flag
drains the band thread's own stream, where `k_cof_enqueue` ran. The only
process-global device state is fbgen's `__constant__` tables, written once
on the main thread before any instance starts. The HIP-only residual adds no
stream code. One timing-only effect remains: the `--fill-concurrent` band
summary can over-count "sieve, both sides" on slab 0, because side 0's
transform now overlaps side 1's fill.

**Timing**, gfx1103, c183 300-q bounded band (`--qrange
120000053:120006000`), whole process, 3 interleaved rounds, 15 s pauses,
every arm 15,759 relations with the same md5:

| build | instances | wall, median (range) |
|---|---|---|
| legacy stream | 1 | 103.0 s (102.9-103.1) |
| legacy stream | 2 | 108.0 s (107.8-108.0), +4.8% |
| per-thread | 1 | 103.1 s (103.0-103.2), +0.1% |
| per-thread | 2 | **99.0 s** (98.7-99.1), **-4.0%** |
| per-thread | 3 | 147.4 s (147.0-148.7), +43% |

Three instances contend badly on this iGPU, and the slowest instance sets
the finish (about 1040 ms/q against 790-830 ms/q for the other two). auto
never picks more than two. main's RTX 4090 figure for two instances was
-8.7%; a discrete RDNA card is unmeasured. (The 300-q band now takes
~103 s where the retune section has 110.8 s; that figure was a different
day's run with slab calibration in it. Only interleaved arms are compared
here.)

**What auto does for BOINC.** A workunit's bounded `--qrange` holding at
least `PIPE_INST_AUTO_MIN_Q` special-q now runs two instances, each with
its own `NAME.inst<k>` .part and checkpoint, plus a `NAME.instances`
manifest, merged into `NAME` in q order. instcheck covers resume after
SIGTERM and after kill -9, a refused different band, `--restart`, and
orphan files. instcheck does not cover the BOINC-only branches, which are
shared with main's CUDA BOINC build (already running auto) and unchanged
here: the averaged progress fraction across instances, each instance pausing
itself while the client has the task suspended, and the discard of an orphan
`NAME.inst<k>` under a client. On Windows the SIGTERM drain case is the
known FAIL, so for a two-instance band here only the kill -9 resume is
verified end to end.

A pre-existing quirk found on the way, not caused by this change: abcheck's
`c143.target` stop case varies run to run on this box, stopping at 1122,
1124 and 1124 q with the same binary. The shorter relation file is an exact
byte prefix of the longer. The `--target-rels` stop lands on whichever flush
returns first, so it depends on timing here.

**Gates** (gfx1103, bench_hip.exe as bench.exe). The full set ran on the
first per-thread build (md5 baccd803...), built before the review fixes.
Those fixes change comments only, plus the `--instances` default under an
`#ifdef` that compiles the same way in this build. All results match the
retune baseline:

| gate | result |
|---|---|
| `abcheck.sh` against the 00e84e9 legacy-stream binary | 36 cases: 29 identical, 3 failed, 4 skipped. The failures are c194 cand and cof (`oracle/c194` input missing) and s1.region6 (exit 127). Base and new fail all three in the same way. c143.target was identical this run. |
| `instcheck.sh` | 11 PASS / 1 FAIL / 1 SKIP: Win32 SIGTERM, `--device 1`. Two instances and auto are now the default path. |
| `cofcheck.sh` | 114 PASS / 5 FAIL / 1 SKIP: the five one-slab geometry FAILs |
| `calibcheck.sh` | 18 / 18 |
| `chunksimcheck.sh` | PASS (control fails as it must) |
| `chunkcheck.sh ./bench_hip.exe ../oracle/c183.poly 200 384` | PASS: the valve fired at 1491 ms (9216 -> 4946 records/launch), then the controller was silent |
| `fillcheck.sh` | 100 ok, 1 FAIL (`c194-i16`, input missing) |
| `hipcheck.sh` | all PASS |

**Final binary** with the review fixes, md5 ff702841...:
- the same 8 `_spt` imports in bench_kernels_hip.obj and 7 in fbgen_gpu_hip_lib.obj, and no legacy stream-ordered import;
- `--help` shows `[auto]`;
- cofcheck 114 / 5 / 1 and instcheck 11 / 1 / 1, the same as above;
- `build_windows_hip_boinc.bat` (gfx1103) compiles and links.

The default against `--instances 1` on the 300-q band, 2 interleaved rounds:
- the default logged `instances auto: 2` and took 98.9 and 98.5 s;
- `--instances 1` took 103.3 and 103.2 s;
- that is -4.6%, with 15,759 relations and md5 FED91A93 in every run.

Not done: the GFX_ARCH=all fat build, signing and staging.
