@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem Native Windows HIP build of the sieve benchmark, for AMD GPUs. Mirrors
rem build_windows.bat's structure (same host C objects, same CF_LMAX/DEFS
rem knobs, same /MT static CRT rationale) but swaps nvcc for hipcc as the
rem device compiler, still using cl.exe as its host compiler via vcvars64.bat.
rem
rem Run from an ordinary (non-Administrator) PowerShell or cmd -- this script
rem calls vcvars64.bat itself, so it does NOT need to be run from an
rem "x64 Native Tools Command Prompt".
rem
rem Knobs:
rem   GFX_ARCH  gfx1103 (default, this box's Radeon 780M) | all (RDNA
rem             fat binary, see below) | any --offload-arch value
rem   CF_LMAX   4 (default, 128-bit cofactors) | 3 (96-bit)
rem   DEFS      extra -D's for pricing experiments (dash form: reaches hipcc too)
rem
rem   build_windows_hip.bat clean
rem
rem GFX_ARCH=all builds one fat binary covering RDNA1 through RDNA4 --
rem consumer/wavefront32 parts only (this codebase assumes warp width 32
rem throughout; CDNA's wavefront64 compute cards, e.g. MI100/MI200/MI300,
rem are excluded on purpose, matching CLAUDE.md's ground rule, not just
rem left out for convenience):
rem   gfx1010/1012        RDNA1: RX 5700/5700XT/5600XT, RX 5500/5500XT
rem   gfx1030/1031/1032/1034  RDNA2: RX 6800-6900 series, 6700(XT), 6600
rem                        series, 6500XT/6400
rem   gfx1100/1101/1102/1103  RDNA3: RX 7900 series, 7800XT/7700XT, 7600
rem                        series, and the 780M/880M iGPU family (this box)
rem   gfx1150-1153         RDNA3.5: Strix Point/Strix Halo iGPUs
rem   gfx1170/1171/1172    newer wavefront32 targets this toolchain accepts
rem   gfx1200/1201         RDNA4: RX 9060 series, RX 9070(XT)
rem   gfx1250/1251         newest wavefront32 targets this toolchain accepts
rem
rem The list is every gfx10/11/12 target `clang --print-supported-cpus
rem -target amdgcn-amd-amdhsa` accepts, each checked to report
rem .wavefront_size: 32 -- so nothing here violates the warp-32 ground rule,
rem and nothing wavefront32 that this toolchain can build is left out.
rem
rem FORWARD COMPATIBILITY: it exists, via the *-generic targets at the end of
rem the list. An earlier version of this comment said the opposite -- that HIP
rem "embeds real machine code per listed arch, and only an EXACT match runs",
rem so an unlisted GPU could not run the binary at all. That was WRONG, and it
rem cost a real field failure: app_version 173 died on gfx1035/gfx1036 with
rem "invalid kernel file" purely because those IDs were absent, which
rem gfx10-3-generic would have caught.
rem
rem Measured, not assumed: a binary built with ONLY gfx11-generic runs
rem correctly on this box's gfx1103. And the runtime prefers an exact match
rem when one exists -- verified with a probe whose kernel reports which code
rem object executed (__gfx1103__ vs __gfx11_generic__): with both listed it
rem picks gfx1103 REGARDLESS of listing order, and generic-only picks generic.
rem So the generics cost nothing on any card that has a specific object; they
rem only catch the ones that would otherwise refuse to run. See CLAUDE.md.
rem ---------------------------------------------------------------------------

if /I "%~1"=="clean" goto :do_clean
if not "%~1"=="" (
    echo error: unknown argument "%~1". Use no argument or clean.
    exit /b 1
)

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo error: vcvars64.bat failed. Is VS 2022 Build Tools with the
    echo        VCTools workload installed at the path in this script?
    exit /b 1
)

where cl >nul 2>nul || (
    echo error: cl.exe not found even after vcvars64.bat. Check the VS
    echo        Build Tools installation.
    exit /b 1
)

set "HIP_PATH=C:\rocm"
set "ROCM_PATH=C:\rocm"
set "PATH=%PATH%;C:\rocm\bin"
where hipcc >nul 2>nul || (
    echo error: hipcc.exe not found on C:\rocm\bin. Check the ROCm install.
    exit /b 1
)

rem ---- GFX_ARCH ------------------------------------------------------------
rem GFX_ARCH=all: every wavefront32 gfx10/11/12 target THIS TOOLCHAIN accepts
rem (`clang --print-supported-cpus -target amdgcn-amd-amdhsa`), plus the
rem family *-generic fallbacks -- not a hand-picked subset, and not a subset of
rem TheRock's SUPPORTED_GPUS.md either, which is what the two earlier versions
rem of this list were. Each entry was checked to report .wavefront_size: 32.
rem
rem Two rounds of this list being too short have already cost something --
rem a real field failure (BOINC app_version 173) traced to gfx1035 (Radeon
rem 680M/660M, Rembrandt-generation Ryzen 6000 laptop iGPUs) and gfx1036 (the
rem iGPU in Ryzen 9000-series desktop CPUs) being missing from the original
rem 14-target list: HIP enumerated the device fine but hipMemcpyToSymbol
rem failed with "invalid kernel file" -- no compiled code object existed for
rem that device's exact architecture. gfx1011/gfx1033/gfx1152/gfx1153 were
rem the same kind of gap, just not yet hit in the field; gfx1013/gfx1170-1172/
rem gfx1250-1251 were a third round of the same gap, found by asking the
rem toolchain instead of curating a list. The generics are the structural fix
rem for that recurring mistake -- an unlisted card in a covered family now
rem degrades to "runs, possibly slower" instead of "cannot run at all".
rem
rem One accepted target is deliberately EXCLUDED: gfx12-5-generic. clang
rem accepts it as a target name, but this ROCm ships no device library for
rem it, so a real build dies with "cannot find ROCm device library for
rem gfx12-5-generic". The bitcode dir (C:/rocm/lib/llvm/amdgcn/bitcode) has
rem oclc_isa_version_{10-1,10-3,11,12}-generic.bc and every specific listed
rem above, but no 12-5. Do not add it back without first confirming that
rem bitcode file exists. Note the trap it fell into here: it PASSED a screen
rem that compiled a trivial kernel with --cuda-device-only -S, because that
rem never links the device bitcode the real kernels actually need.
if not defined GFX_ARCH set "GFX_ARCH=gfx1103"
if /I "%GFX_ARCH%"=="all" (
    set "HIP_ARCH=--offload-arch=gfx1010 --offload-arch=gfx1011 --offload-arch=gfx1012 --offload-arch=gfx1013 --offload-arch=gfx1030 --offload-arch=gfx1031 --offload-arch=gfx1032 --offload-arch=gfx1033 --offload-arch=gfx1034 --offload-arch=gfx1035 --offload-arch=gfx1036 --offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 --offload-arch=gfx1103 --offload-arch=gfx1150 --offload-arch=gfx1151 --offload-arch=gfx1152 --offload-arch=gfx1153 --offload-arch=gfx1170 --offload-arch=gfx1171 --offload-arch=gfx1172 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx1250 --offload-arch=gfx1251 --offload-arch=gfx10-1-generic --offload-arch=gfx10-3-generic --offload-arch=gfx11-generic --offload-arch=gfx12-generic"
) else (
    set "HIP_ARCH=--offload-arch=%GFX_ARCH%"
)

rem TheRock's Windows ROCm distribution puts the device bitcode library at
rem <ROCM_PATH>\lib\llvm\amdgcn\bitcode, not <ROCM_PATH>\amdgcn\bitcode where
rem clang looks by default -- without this flag, hipcc fails immediately with
rem "cannot find ROCm device library" before ever reaching any of this
rem project's own source. See CLAUDE.md.
set "HIP_DEVLIB=--rocm-device-lib-path=C:\rocm\lib\llvm\amdgcn\bitcode"

rem ---- CF_LMAX ---------------------------------------------------------------
rem This validation is intentionally identical to build_windows.bat's own
rem CF_LMAX block (itself already a batch reimplementation of bench/Makefile's
rem shell version) -- there is no shared-include mechanism between the two
rem .bat scripts here, and build_windows.bat must not be touched by this port
rem (see CLAUDE.md). If CF_LMAX's valid value set ever changes, update it in
rem THREE places: bench/Makefile, bench/build_windows.bat, and here.
if not defined CF_LMAX set "CF_LMAX=4"
if "%CF_LMAX%"=="3" goto :cflmax_ok
if "%CF_LMAX%"=="4" goto :cflmax_ok
echo error: CF_LMAX must be 3 (96-bit cofactors) or 4 (128-bit) -- got "%CF_LMAX%".
exit /b 1
:cflmax_ok
set "CF_LMAX_DEF=-DCF_LMAX=%CF_LMAX%"

rem ---- BN_LIMBS ------------------------------------------------------------
rem Width of the exact-norm big integer, in 32-bit limbs. 12 = 384 bits
rem (default). ITS OWN VARIABLE, NOT A DEFS VALUE, for the same reason CF_LMAX
rem is: DEFS marks a pricing build and bench refuses to emit relations from
rem one, and this knob is needed by skipcheck.sh, which asserts --relations
rem behaviour at a deliberately narrow width. Even values only: cf_bn_divmod_u64
rem steps the limb array in 64-bit pairs. Mirrors bench/Makefile's BN_LIMBS
rem block; update both if this ever changes.
if not defined BN_LIMBS set "BN_LIMBS=12"
if "%BN_LIMBS%"=="4"  goto :bnlimbs_ok
if "%BN_LIMBS%"=="6"  goto :bnlimbs_ok
if "%BN_LIMBS%"=="8"  goto :bnlimbs_ok
if "%BN_LIMBS%"=="10" goto :bnlimbs_ok
if "%BN_LIMBS%"=="12" goto :bnlimbs_ok
if "%BN_LIMBS%"=="14" goto :bnlimbs_ok
if "%BN_LIMBS%"=="16" goto :bnlimbs_ok
echo error: BN_LIMBS must be an even limb count in 4..16 -- got "%BN_LIMBS%".
exit /b 1
:bnlimbs_ok
set "BN_LIMBS_DEF=-DBN_LIMBS=%BN_LIMBS%"

rem ---- PIPE_K ------------------------------------------------------------
rem Large primes kept per survivor in the trial-division list. See PIPE_K in
rem pipeline_hip.cuh for what overrunning it does (detected, slab skipped,
rem yield lost -- never a partial record).
rem
rem ITS OWN VARIABLE, NOT DEFS, for the same reason CF_LMAX is: DEFS marks a
rem pricing build and bench refuses to emit relations from one. This changes
rem a capacity, not the arithmetic -- every relation a smaller PIPE_K does
rem emit is bit-identical to the same relation from a larger one, so a
rem PIPE_K build is shippable and must not be branded otherwise.
rem
rem THE CEILING IS 32, NOT TD_FMAX's 64, and the gap is deliberate: k_td's
rem per-thread slot holds the special-q AND every small prime AND up to
rem PIPE_K large ones, and overrunning TD_FMAX is a FATAL band error, not
rem this knob's soft slab skip. No survivor under a 384-bit norm carries 32
rem large primes above bkthresh, so this bound is not reachable in practice;
rem it exists so raising PIPE_K cannot silently cross into the fatal regime.
rem
rem A numeric range check, not Makefile's $(filter)-based word-list -- there
rem is no $(shell)-style injection risk in a plain `if` comparison here, so
rem the simpler check CF_LMAX above already uses is enough.
if not defined PIPE_K set "PIPE_K=16"
set /a PIPE_K_NUM=%PIPE_K% 2>nul
if not "%PIPE_K_NUM%"=="%PIPE_K%" goto :pipek_bad
if %PIPE_K% LSS 2 goto :pipek_bad
if %PIPE_K% GTR 32 goto :pipek_bad
goto :pipek_ok
:pipek_bad
echo error: PIPE_K must be an integer in 2..32 -- got "%PIPE_K%".
exit /b 1
:pipek_ok
set "PIPE_K_DEF=-DPIPE_K=%PIPE_K%"

rem ---- build stamp -----------------------------------------------------------
rem Same duplication note as CF_LMAX above: this block mirrors
rem build_windows.bat's git-describe/dirty-flag stamping (also already a copy
rem of the Makefile's GIT_RAW/GIT_DIRT/GIT_DESC logic). Update all three in
rem lockstep if this ever changes.
set "GIT_RAW="
for /f "usebackq delims=" %%G in (`git -C . describe --always --abbrev^=8 2^>nul`) do if not defined GIT_RAW set "GIT_RAW=%%G"
if not defined GIT_RAW goto :stamp_unknown
set "GIT_DIRT="
for /f "usebackq delims=" %%G in (`git -C . status --porcelain 2^>nul`) do set "GIT_DIRT=1"
if defined GIT_DIRT set "GIT_RAW=%GIT_RAW%-dirty"
set "GIT_DESC=%GIT_RAW%"
goto :stamp_done
:stamp_unknown
set "GIT_DESC=unknown"
:stamp_done

rem ---- flags -------------------------------------------------------------
rem /MT for the same reason build_windows.bat uses it: a BOINC volunteer's
rem machine may not have the matching VC++ redistributable. NOTE this is
rem NOT the whole story for HIP the way --cudart static is for CUDA: there
rem is no static HIP runtime to link (CLAUDE.md item 4) -- libamdhip64.dll
rem and its dependencies (amd_comgr, hiprtc, etc., all under C:\rocm\bin)
rem MUST ship alongside bench.exe, or copy them next to it before running.
rem This mirrors the same problem already noted for the planned Linux HIP
rem build ($ORIGIN rpath); on Windows the fix is "ship the DLLs", not a
rem linker flag.
rem BENCH_HIP_BUILD: not used by any CUDA-side code -- boinc_support.cpp
rem reads it (only under HAVE_BOINC) to pick BOINC's "ATI" vendor string
rem instead of "NVIDIA" when checking a client GPU assignment. Defined here
rem unconditionally (harmless when HAVE_BOINC is off) so it doesn't need to
rem be threaded through as a separate knob.
set "CFLAGS=/nologo /O2 /W3 /MT -D_CRT_SECURE_NO_WARNINGS -DBENCH_HIP_BUILD %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"
set "CXXFLAGS=/nologo /O2 /W3 /MT /EHsc -D_CRT_SECURE_NO_WARNINGS -DBENCH_HIP_BUILD %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"
rem Flat scratch for the device stack. A CORRECTNESS FIX for gfx10, not a
rem tuning knob -- without it ECM stage 2 silently accomplishes nothing on
rem every RDNA1/RDNA2 card. Full rationale and the field before/after numbers
rem are in build_windows_hip_boinc.bat's note and CLAUDE.md. Kept identical
rem here so the two builds never generate different device code for the same
rem source.
if not defined HIP_SCRATCH set "HIP_SCRATCH=-Xclang -target-feature -Xclang +enable-flat-scratch"

rem Per-thread default stream, hipcc's equivalent of the CUDA Makefile's
rem NVCC_STREAM (--default-stream per-thread). --instances runs several
rem pipelines on host threads; under the legacy null stream every stream-0
rem launch from every thread serialises, and two instances measured 4.8%
rem SLOWER than one on gfx1103 (300-q c183). With this flag each thread's
rem stream-0 work is its own and two measured 4.0% FASTER; one instance is
rem unchanged (103.1 vs 103.0 s) and relations are byte-identical. Every
rem stream dependency in the pipeline is stated with an event or a sync, not
rem inherited from legacy semantics (audited 2026-12-14; CLAUDE.md). Must be
rem on EVERY hipcc TU of a binary, or the unflagged TU's stream-0 work lands
rem on the legacy stream. Kept identical in build_windows_hip.bat and
rem build_windows_hip_boinc.bat. For the legacy stream set
rem HIP_STREAM=-fgpu-default-stream=legacy (an empty value means "unset" to
rem cmd, which would put this default back); bench_main_hip.cpp then
rem defaults --instances to 1 instead of auto, keyed on clang's
rem HIP_API_PER_THREAD_DEFAULT_STREAM.
if not defined HIP_STREAM set "HIP_STREAM=-fgpu-default-stream=per-thread"
set "HIPFLAGS=-O2 -std=c++17 %HIP_ARCH% %HIP_DEVLIB% %HIP_SCRATCH% %HIP_STREAM% -D_CRT_SECURE_NO_WARNINGS -DBENCH_HIP_BUILD %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"

echo Building host C objects with cl.exe... (GFX_ARCH=%GFX_ARCH% CF_LMAX=%CF_LMAX% build=%GIT_DESC%)
for %%F in (fb_load.c verify_cpu.c poly.c primes.c rfb.c fb_cado.c platform.c watchdog.c tuned.c) do (
    cl %CFLAGS% /std:c11 /c %%F || exit /b 1
)

rem sym.c (main's --sym, 42d7a52) uses __int128, which cl.exe cannot compile;
rem ROCm's own clang-cl can, with the same flags. Kept byte-identical to main
rem rather than rewritten: main's build_windows.bat does not compile sym.c at
rem all, which is an upstream Windows gap, not a HIP one.
"%ROCM_PATH%\lib\llvm\bin\clang-cl.exe" %CFLAGS% /std:c11 /c sym.c || exit /b 1
cl %CFLAGS% /std:c11 -DBENCH_GIT_DESC=\"%GIT_DESC%\" -DBENCH_DEFS=\"%DEFS%\" /c runlog.c || exit /b 1
cl %CFLAGS% /std:c11 -DFBGEN_LIBRARY /c fbgen.c /Fofbgen_lib.obj || exit /b 1
rem Suffixed /Fo, not the bare boinc_support.obj build_windows.bat (CUDA)
rem also compiles from the same source in this same directory: the two
rem builds pass different flags (-DBENCH_HIP_BUILD selects "ATI" over
rem "NVIDIA" in the compiled object), so a bare shared filename means
rem whichever script compiles it last silently wins for BOTH exes the next
rem time either is linked without a fresh recompile -- a real hazard found
rem by code review, not yet exercised by any build order used so far.
cl %CXXFLAGS% /std:c++17 /c boinc_support.cpp /Foboinc_support_hip.obj || exit /b 1

echo Building HIP objects with hipcc (cl.exe as host compiler)...
hipcc %HIPFLAGS% -c bench_main_hip.cpp -o bench_main_hip.obj || exit /b 1
hipcc %HIPFLAGS% -c bench_kernels.hip -o bench_kernels_hip.obj || exit /b 1
hipcc %HIPFLAGS% -DFBGEN_GPU_LIBRARY -c fbgen_gpu.hip -o fbgen_gpu_hip_lib.obj || exit /b 1

echo Linking bench_hip.exe...
hipcc %HIP_ARCH% %HIP_DEVLIB% -o bench_hip.exe ^
    bench_main_hip.obj bench_kernels_hip.obj fbgen_gpu_hip_lib.obj fb_load.obj verify_cpu.obj poly.obj ^
    primes.obj rfb.obj fb_cado.obj platform.obj runlog.obj watchdog.obj fbgen_lib.obj tuned.obj sym.obj ^
    boinc_support_hip.obj || exit /b 1

echo Built %CD%\bench_hip.exe (GFX_ARCH=%GFX_ARCH% CF_LMAX=%CF_LMAX% build=%GIT_DESC%)
echo NOTE: bench_hip.exe needs C:\rocm\bin on PATH (libamdhip64.dll etc.) to
echo       run -- there is no static HIP runtime to link it against. Named
echo       bench_hip.exe (not bench.exe) deliberately, so this never
echo       collides with a bench.exe built by build_windows.bat (CUDA) in
echo       the same directory.
exit /b 0

:do_clean
rem Deliberately does NOT touch the shared host C objects (fb_load.obj,
rem platform.obj, etc.) or bench.exe -- those belong to build_windows.bat's
rem CUDA build too, and this script must not clobber that build's own clean
rem state. The names are shared but the flags are NOT: this script adds
rem -DBENCH_HIP_BUILD (slab.h, through bench.h) and build_windows_hip_boinc.bat
rem adds -DHAVE_BOINC. Each build script recompiles every host object before
rem it links, so that is safe; relinking by hand from objects another script
rem left behind is not.
del /q *_hip.obj *_hip_lib.obj bench_hip.exe 2>nul
echo Cleaned Windows HIP build products in %CD%
exit /b 0
