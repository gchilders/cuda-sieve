@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem Native Windows HIP+BOINC build of the sieve benchmark. Same as
rem build_windows_hip.bat, but adds -DHAVE_BOINC/-DBENCH_HIP_BUILD and links
rem BOINC's client-side static libraries.
rem
rem Build those libraries first (a separate BOINC checkout, not this repo):
rem   cd C:\dev\boinc
rem   git clone https://github.com/BOINC/boinc.git .          (if not done yet)
rem   msbuild win_build\vcpkg_3rdparty_dependencies.vcxproj -p:Configuration=Release -p:Platform=x64
rem   msbuild win_build\libboinc.vcxproj -p:Configuration=Release -p:Platform=x64
rem   msbuild win_build\libboincapi.vcxproj -p:Configuration=Release -p:Platform=x64
rem
rem Knobs:
rem   BOINC_ROOT  C:\dev\boinc (default) | path to a BOINC checkout with the
rem               two libs above already built at
rem               <BOINC_ROOT>\win_build\Build\x64\Release\
rem   GFX_ARCH/CF_LMAX/DEFS: same meaning as build_windows_hip.bat
rem
rem   build_windows_hip_boinc.bat clean
rem
rem Produces bench_hip_boinc.exe, separate from build_windows_hip.bat's
rem bench_hip.exe, so neither build clobbers the other's output or object
rem files (all object names here carry a "_boinc" suffix for the same
rem reason). See CLAUDE.md for how this was validated.
rem ---------------------------------------------------------------------------

if /I "%~1"=="clean" goto :do_clean
if not "%~1"=="" (
    echo error: unknown argument "%~1". Use no argument or clean.
    exit /b 1
)

if not defined BOINC_ROOT set "BOINC_ROOT=C:\dev\boinc"
set "BOINC_LIBDIR=%BOINC_ROOT%\win_build\Build\x64\Release"

if not exist "%BOINC_LIBDIR%\libboinc.lib" (
    echo error: %BOINC_LIBDIR%\libboinc.lib not found. Build BOINC's client
    echo        libraries first -- see the comment at the top of this script.
    exit /b 1
)
if not exist "%BOINC_LIBDIR%\libboincapi.lib" (
    echo error: %BOINC_LIBDIR%\libboincapi.lib not found. Build BOINC's client
    echo        libraries first -- see the comment at the top of this script.
    exit /b 1
)

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo error: vcvars64.bat failed. Is VS 2022 Build Tools with the
    echo        VCTools workload installed at the path in this script?
    exit /b 1
)

where cl >nul 2>nul || (
    echo error: cl.exe not found even after vcvars64.bat.
    exit /b 1
)

set "HIP_PATH=C:\rocm"
set "ROCM_PATH=C:\rocm"
set "PATH=%PATH%;C:\rocm\bin"
where hipcc >nul 2>nul || (
    echo error: hipcc.exe not found on C:\rocm\bin. Check the ROCm install.
    exit /b 1
)

rem GFX_ARCH=all builds the same RDNA1-4 fat binary as build_windows_hip.bat
rem (consumer/wavefront32 parts only -- see that script's header comment for
rem the full target list and rationale). This is the knob a real BOINC
rem deployment binary should use, since a volunteer pool spans many cards.
if not defined GFX_ARCH set "GFX_ARCH=gfx1103"
if /I "%GFX_ARCH%"=="all" (
    set "HIP_ARCH=--offload-arch=gfx1010 --offload-arch=gfx1011 --offload-arch=gfx1012 --offload-arch=gfx1013 --offload-arch=gfx1030 --offload-arch=gfx1031 --offload-arch=gfx1032 --offload-arch=gfx1033 --offload-arch=gfx1034 --offload-arch=gfx1035 --offload-arch=gfx1036 --offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 --offload-arch=gfx1103 --offload-arch=gfx1150 --offload-arch=gfx1151 --offload-arch=gfx1152 --offload-arch=gfx1153 --offload-arch=gfx1170 --offload-arch=gfx1171 --offload-arch=gfx1172 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx1250 --offload-arch=gfx1251 --offload-arch=gfx10-1-generic --offload-arch=gfx10-3-generic --offload-arch=gfx11-generic --offload-arch=gfx12-generic"
) else (
    set "HIP_ARCH=--offload-arch=%GFX_ARCH%"
)
set "HIP_DEVLIB=--rocm-device-lib-path=C:\rocm\lib\llvm\amdgcn\bitcode"

rem ---- CF_LMAX -----------------------------------------------------------
rem Duplicated from build_windows_hip.bat/build_windows.bat/bench/Makefile
rem (build_windows.bat must not be touched by this port -- see CLAUDE.md).
rem Update all four in lockstep if this ever changes.
if not defined CF_LMAX set "CF_LMAX=4"
if "%CF_LMAX%"=="3" goto :cflmax_ok
if "%CF_LMAX%"=="4" goto :cflmax_ok
echo error: CF_LMAX must be 3 (96-bit cofactors) or 4 (128-bit) -- got "%CF_LMAX%".
exit /b 1
:cflmax_ok
set "CF_LMAX_DEF=-DCF_LMAX=%CF_LMAX%"

rem ---- BN_LIMBS --------------------------------------------------------------
rem Same duplication note as CF_LMAX above -- see build_windows_hip.bat's own
rem BN_LIMBS block for the full rationale (bigint.cuh, skipcheck.sh). Update
rem it there too if this ever changes.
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

rem ---- PIPE_K --------------------------------------------------------------
rem Same duplication note as CF_LMAX above -- see build_windows_hip.bat's own
rem PIPE_K block for the full rationale (pipeline_hip.cuh, degradation
rem ceiling, TD_FMAX gap). Update it there too if this ever changes.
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

rem ---- build stamp ---------------------------------------------------------
rem Same duplication note as CF_LMAX above.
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

rem ---- BOINC and build flags ----------------------------------------------
rem BENCH_HIP_BUILD: read by boinc_support.cpp (only under HAVE_BOINC) to
rem pick BOINC's "ATI" vendor string instead of "NVIDIA" when checking a
rem client GPU assignment. See boinc_support.cpp and CLAUDE.md.
set "BOINC_INC=/I "%BOINC_ROOT%\api" /I "%BOINC_ROOT%\lib""
set "BOINC_DEF=-DHAVE_BOINC -DBENCH_HIP_BUILD"
set "BOINC_LIBS="%BOINC_LIBDIR%\libboincapi.lib" "%BOINC_LIBDIR%\libboinc.lib""

rem BOINC_INC only goes on CXXFLAGS: boinc_support.cpp is the only
rem translation unit that #includes any BOINC header (boinc_api.h) directly
rem -- bench_main_hip.cpp/bench_kernels.hip/fbgen_gpu.hip only call the
rem bench_boinc_* wrapper functions declared in bench.h. It's also MSVC-only
rem syntax (/I "path"), which hipcc's clang driver (used for HIPFLAGS) does
rem not accept -- clang wants -I, not /I -- so leaving it out of HIPFLAGS is
rem both unnecessary and would be a syntax error there.
set "CFLAGS=/nologo /O2 /W3 /MT -D_CRT_SECURE_NO_WARNINGS %BOINC_DEF% %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"
set "CXXFLAGS=/nologo /O2 /W3 /MT /EHsc -D_CRT_SECURE_NO_WARNINGS %BOINC_DEF% %BOINC_INC% %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"
rem ---- HIP_SCRATCH: flat scratch for the device stack ----------------------
rem THIS IS A CORRECTNESS FIX, not a tuning knob. The AMDGPU backend does not
rem enable flat scratch by default on gfx10, so a gfx10 target lowers every
rem stack/spill access as a one-dword MUBUF buffer_load_dword/
rem buffer_store_dword, while gfx11+ uses wide flat scratch_*_b128. Measured
rem on mz_ecm_stage2_pass<3>: 144 narrow MUBUF accesses for gfx1030 against 48
rem wide flat ones for gfx1103, same data volume.
rem
rem On that MUBUF path, ECM stage 2 silently accomplished NOTHING on every
rem gfx10 card -- RDNA1 (gfx1010/gfx1012) and RDNA2 (gfx103x) alike -- while
rem rho and ECM stage 1 were unaffected. Stage 2 is the only part of the
rem cofactor path that makes a real device call with a stack frame
rem (mz_ecm_stage2_pass/x_mul_s2 are CF_NOINLINE), so it was the only code
rem exposed to it; everything else is inlined and spills nothing.
rem
rem Field-confirmed on the same job, before -> after: round-1 ECM drop
rem 10.2-10.65% -> 45.0-45.3%, matching RDNA3/RDNA4 controls exactly; side
rem stuck rate 69.7% -> 27.8%, identical to the healthy cards to four
rem significant figures; and the ECM-side split rate 2.43% -> 3.23% against
rem controls at 3.19-3.20%, i.e. about a third more relations recovered.
rem
rem Every GFX_ARCH=all target is gfx10/11/12 and gfx11/12 already default to
rem flat scratch, so this only changes gfx10. The x86 host pass ignores the
rem unknown feature (verified: the object builds). Clear HIP_SCRATCH to fall
rem back to stock lowering -- which reintroduces the bug on gfx10. See
rem CLAUDE.md.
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
set "HIPFLAGS=-O2 -std=c++17 %HIP_ARCH% %HIP_DEVLIB% %HIP_SCRATCH% %HIP_STREAM% -D_CRT_SECURE_NO_WARNINGS %BOINC_DEF% %CF_LMAX_DEF% %BN_LIMBS_DEF% %PIPE_K_DEF% %DEFS%"

echo Building host C objects with cl.exe... (GFX_ARCH=%GFX_ARCH% CF_LMAX=%CF_LMAX% HAVE_BOINC=1 build=%GIT_DESC%)
for %%F in (fb_load.c verify_cpu.c poly.c primes.c rfb.c fb_cado.c platform.c watchdog.c tuned.c) do (
    cl %CFLAGS% /std:c11 /c %%F || exit /b 1
)

rem sym.c (main's --sym, 42d7a52) uses __int128, which cl.exe cannot compile;
rem ROCm's own clang-cl can, with the same flags. Kept byte-identical to main
rem rather than rewritten: main's build_windows.bat does not compile sym.c at
rem all, which is an upstream Windows gap, not a HIP one.
"%ROCM_PATH%\lib\llvm\bin\clang-cl.exe" %CFLAGS% /std:c11 /c sym.c || exit /b 1
cl %CFLAGS% /std:c11 -DBENCH_GIT_DESC=\"%GIT_DESC%\" -DBENCH_DEFS=\"%DEFS%\" /c runlog.c || exit /b 1
cl %CFLAGS% /std:c11 -DFBGEN_LIBRARY /c fbgen.c /Fofbgen_lib_boinc.obj || exit /b 1
cl %CXXFLAGS% /std:c++17 /c boinc_support.cpp /Foboinc_support_boinc.obj || exit /b 1

echo Building HIP objects with hipcc (cl.exe as host compiler)...
hipcc %HIPFLAGS% -c bench_main_hip.cpp -o bench_main_hip_boinc.obj || exit /b 1
hipcc %HIPFLAGS% -c bench_kernels.hip -o bench_kernels_hip_boinc.obj || exit /b 1
hipcc %HIPFLAGS% -DFBGEN_GPU_LIBRARY -c fbgen_gpu.hip -o fbgen_gpu_hip_lib_boinc.obj || exit /b 1

echo Linking bench_hip_boinc.exe...
hipcc %HIP_ARCH% %HIP_DEVLIB% -o bench_hip_boinc.exe ^
    bench_main_hip_boinc.obj bench_kernels_hip_boinc.obj fbgen_gpu_hip_lib_boinc.obj fb_load.obj verify_cpu.obj poly.obj ^
    primes.obj rfb.obj fb_cado.obj platform.obj runlog.obj watchdog.obj fbgen_lib_boinc.obj tuned.obj sym.obj ^
    boinc_support_boinc.obj %BOINC_LIBS% ^
    -lWs2_32 -lwininet -lpsapi -lPowrprof -lIphlpapi -lAdvapi32 -lUser32 -lCrypt32 -lShell32 -lVersion || exit /b 1

echo Built %CD%\bench_hip_boinc.exe (GFX_ARCH=%GFX_ARCH% CF_LMAX=%CF_LMAX% build=%GIT_DESC%)
echo NOTE: AMD provides no static HIP runtime (unlike --cudart static), so
echo       this exe is not fully self-contained the way bench.exe is. For
echo       distribution, copy these 6 files from C:\rocm\bin and
echo       C:\Windows\System32 into the SAME DIRECTORY as bench_hip_boinc.exe
echo       (same-directory placement is enough -- no PATH/installer needed,
echo       verified against a clean directory with PATH stripped to just the
echo       Windows system dirs):
echo         C:\rocm\bin\amdhip64_7.dll
echo         C:\rocm\bin\amd_comgr.dll
echo         C:\rocm\bin\rocm_kpack.dll
echo         C:\Windows\System32\msvcp140.dll
echo         C:\Windows\System32\vcruntime140.dll
echo         C:\Windows\System32\vcruntime140_1.dll
echo       Everything else bench_hip_boinc.exe or those three ROCm DLLs need
echo       is either a base Windows component (KERNEL32/USER32/ADVAPI32/...)
echo       or a virtual api-ms-win-crt-*.dll name satisfied by Windows
echo       10/11's own API Set redirection, not a real file to bundle.
echo       The DLL version suffix (amdhip64_7, not amdhip64) is TheRock's
echo       own HIP-major-version-numbered name; a differently-built,
echo       differently-versioned copy of the same filename may already be
echo       installed by the volunteer's AMD driver, but it is not
echo       guaranteed present or ABI-identical to what this was built and
echo       tested against -- ship the tested copies above, do not rely on
echo       whatever the driver happens to carry.
exit /b 0

:do_clean
rem Deliberately does NOT touch the shared host C objects (fb_load.obj,
rem platform.obj, etc.), bench.exe, or bench_hip.exe/its objects -- those
rem belong to build_windows.bat and build_windows_hip.bat.
del /q *_boinc.obj bench_hip_boinc.exe 2>nul
echo Cleaned Windows HIP+BOINC build products in %CD%
exit /b 0
