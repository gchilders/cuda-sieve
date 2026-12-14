# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Metal port build. Separate from the CUDA Makefile on purpose: the CUDA build
# stays authoritative and untouched (see ../CLAUDE.md's ground rules).
#
# Xcode's command line tools ship no `metal` compiler, so DEVELOPER_DIR must
# point at a real Xcode with the Metal Toolchain component installed:
#     xcodebuild -downloadComponent MetalToolchain
#
# Run the Phase 2 gate with:  make -f Makefile.metal metalcheck

DEVELOPER_DIR ?= /Applications/Xcode.app/Contents/Developer
export DEVELOPER_DIR

XCRUN     := xcrun -sdk macosx
METAL     := $(XCRUN) metal
METALLIB  := $(XCRUN) metallib
CXX       ?= clang++

# Slab size target, in bucket regions per slab. CUDA ships 32768; this box
# measures a bracketed interior minimum four times lower -- see
# METAL_PORT_PLAN.md section 8c. slab.h takes the default when unset, so the
# CUDA build and slabtest's pinned expectations are untouched.
SLAB_PERF_REGIONS ?= 8192u

# k_td stages small primes through a threadgroup tile of TD_TILE * 32 B. The
# CUDA default 512 is 16 KB -- half of Apple's whole 32,768 B budget. See
# METAL_PORT_PLAN.md 8q.
TD_TILE   ?= 512

BN_LIMBS  ?= 12
CF_LMAX   ?= 4

# -fno-fast-math is NOT optional. Metal defaults to fast math, which would
# relax the fp32 sequences the sieve's cell values depend on.
#
# -ffp-contract=off on the host side is equally load-bearing: the host must
# not fuse a*b+c into an fma the device build does not, or the two builds of a
# shared header stop agreeing and every bit-exactness gate here becomes a lie.
# TARGET FLOOR: Apple M1 (MTLGPUFamilyApple7) on macOS 13 Ventura.
#
# MSL 3.0 is not a preference, it is this toolchain's floor: Xcode 26.5's
# Metal compiler lists metal2.0-2.4 in its own -std help text but refuses
# every one of them ("invalid value 'metal2.3'"). MSL 3.0 in turn requires
# macOS 13 at runtime. Reaching macOS 11/12 would mean building the metallib
# with an older Xcode (14.x emits MSL 2.4) -- a toolchain problem, not a
# source problem, and nothing in this port uses a feature newer than MSL 2.x
# in the first place.
#
# Every Apple silicon Mac ever shipped runs macOS 13 or later, so this floor
# costs no HARDWARE coverage: M1 through M4 are all in range. It only excludes
# an M1 deliberately held back on Big Sur or Monterey.
#
# -fno-fast-math is NOT optional. Metal defaults to fast math, which would
# relax the fp32 sequences the sieve's cell values depend on.
#
# -Wno-c++17-extensions: MSL 3.0 is nominally C++14 and `if constexpr` warns
# as an extension. The construct works (clang has always accepted it), and
# Phase 4's byte-identical gate is the proof.
METAL_MIN_MACOS ?= 13.0

# The CPU-side objects are built by the DEFAULT Makefile, which we invoke for
# them rather than duplicating its rules. Its HOST_TUNE defaults to
# -march=native, which records the build machine's OS as the minimum and, on a
# machine where "native" resolves above apple-m1, its ISA too. Either one
# quietly breaks the back-to-M1 promise from inside objects this Makefile does
# not compile. Pin both. The default Makefile folds HOST_TUNE into a stamp that
# every object depends on, so switching between builds rebuilds them; we do not
# have to remember to.
CPUOBJ_TUNE := -mcpu=apple-m1 -mmacosx-version-min=$(METAL_MIN_MACOS)
# ---- optional BOINC application build ------------------------------------
#
# Mirrors the CUDA Makefile's switch, with the three macOS-specific
# corrections plan section 9a measured. Default 0, so the fraction-done path
# stays compiled out of every ordinary build and `boinccheck` remains the only
# thing in the tree that reaches it.
#
#   make -f Makefile.metal benchbin HAVE_BOINC=1 BOINC_DIR=$HOME/code/boinc-install
#
# BOINC_DIR is a `make install` prefix and fills in both flag sets. Point
# BOINC_CPPFLAGS/BOINC_LDFLAGS at the api/ and lib/ trees directly for a
# layout that is not a prefix.
#
# THE BOINC TREE MUST BE CONFIGURED FOR THIS TARGET, and neither mistake is a
# build failure -- see plan 9a, and `make -f Makefile.metal boinclinkcheck`,
# which asserts both against the binary this produces:
#   --disable-shared            or -lboinc_api takes an installed .dylib and
#                               bakes the BUILD MACHINE's absolute path into a
#                               binary meant for a volunteer's;
#   -mmacosx-version-min=13.0   in the BOINC CFLAGS/CXXFLAGS, or its objects
#                               are stamped with the build host's SDK and the
#                               METAL_MIN_MACOS floor below becomes a fiction.
# ---- embed the shader library in the executable ---------------------------
#
# ONE FILE. A BOINC project ships an executable; a second file that has to
# land beside it and match it is a class of failure (missing, stale,
# mismatched) that does not exist if the shaders are inside. ld puts the
# metallib in __DATA,__metallib and metal_rt reads it back with
# getsectiondata(), ahead of the bench.metallib-next-to-the-binary path but
# behind $CUDA_SIEVE_METALLIB, so every gate here still drives the library it
# just built.
#
# Costs ~1 MB on a 718 KB binary. EMBED_METALLIB=0 opts out; `metallibcheck`
# uses that as its control.
EMBED_METALLIB ?= 1
ifeq ($(EMBED_METALLIB),1)
METALLIB_EMBED = -sectcreate __DATA __metallib $(BUILD)/bench.metallib
else
METALLIB_EMBED =
endif

HAVE_BOINC     ?= 0
BOINC_DIR      ?=
ifneq ($(BOINC_DIR),)
BOINC_CPPFLAGS ?= -I $(BOINC_DIR)/include/boinc
BOINC_LDFLAGS  ?= -L $(BOINC_DIR)/lib
else
BOINC_CPPFLAGS ?=
BOINC_LDFLAGS  ?=
endif
BOINC_LIBS     ?= -lboinc_api -lboinc

# The CUDA Makefile defaults BOINC_HOST_STATIC to `-static-libstdc++
# -static-libgcc`, against glibc/libstdc++ skew across Linux distributions.
# Apple clang REJECTS `-static-libgcc` outright ("unsupported option") and
# ignores the other, and macOS ships libc++ and libSystem with the OS, so the
# flags are both impossible and unnecessary here. Forced empty in the
# delegation below rather than left to the default.
BOINC_HOST_STATIC :=

ifeq ($(HAVE_BOINC),1)
ifeq ($(strip $(BOINC_CPPFLAGS)),)
$(error HAVE_BOINC=1 needs BOINC_DIR=<prefix> (or BOINC_CPPFLAGS pointing at boinc_api.h))
endif
BOINC_DEFS := -DHAVE_BOINC
BOINC_LINK := $(BOINC_LDFLAGS) $(BOINC_LIBS)
else
BOINC_DEFS :=
BOINC_LINK :=
endif

# BN_LIMBS is used by BOTH sides -- bigint_msl.h declares bn_t with it and the
# host declares the same struct -- but only HOSTFLAGS was passing it, so the
# device silently kept bigint_msl.h's #ifndef default of 12 while the host took
# the Makefile's value. Identical today at 12; a desynced bn_t the moment
# anyone changed it, which is a wrong answer and not a compile error.
MSLFLAGS  := -std=metal3.0 -mmacos-version-min=$(METAL_MIN_MACOS) \
             -DSLAB_PERF_REGIONS=$(SLAB_PERF_REGIONS) \
             -DBN_LIMBS=$(BN_LIMBS) -DTD_TILE=$(TD_TILE) \
             -fno-fast-math -Wno-c++17-extensions -I metal

HOSTFLAGS_BASE := -std=c++17 -O2 -ffp-contract=off -I . -I metal \
             -mmacosx-version-min=$(METAL_MIN_MACOS) \
             -DBN_LIMBS=$(BN_LIMBS) -DCF_LMAX=$(CF_LMAX) -DTD_TILE=$(TD_TILE) \
             -DSLAB_PERF_REGIONS=$(SLAB_PERF_REGIONS)

# Split so `boinccheck` can keep its own boinc_api.h. Include search is
# left to right, so with BOINC_CPPFLAGS already in HOSTFLAGS a later
# `-I metal/boinc_stub` would LOSE to the real SDK and the stub gate would
# quietly stop testing the stub.
# BOINC names Apple GPUs "apple_gpu" in init_data.xml. Without these the
# shared boinc_support.cpp rejects the client's assignment as non-NVIDIA and
# then reports that no assignment arrived -- see the comment there, and the
# field log in plan 9z-g. Passed through BOINC_CPPFLAGS because that is what
# the default Makefile folds into the objects AND into its stamp, so changing
# them rebuilds boinc_support.o.
METAL_BOINC_GPU := -DBENCH_BOINC_METAL_GPU

# Escape hatch for the cbtimecheck control ONLY: it defeats the fbgen root
# finder's slicing so the gate has something over-bound to detect. Empty in
# every real build, and part of METAL_SIGNATURE so flipping it rebuilds.
METAL_EXTRA_DEFS ?=
HOSTFLAGS := $(HOSTFLAGS_BASE) $(BOINC_DEFS) $(BOINC_CPPFLAGS) $(METAL_BOINC_GPU) $(METAL_EXTRA_DEFS)

# One setting for every delegation to the default Makefile. It folds these
# into a stamp that all its objects depend on, so passing them inconsistently
# between targets here would make the gates rebuild each other's CPU objects
# on every alternation. HOST_TUNE is passed on the command line and therefore
# beats that Makefile's own `HOST_TUNE ?=` (which empties itself under
# HAVE_BOINC so a distributed binary carries no -march=native): -mcpu=apple-m1
# is this port's declared floor, not the build host's ISA, so it is the right
# value for a distributed binary too.
# DEFS carries METAL_EXTRA_DEFS so the PRICING-BUILD guard works here too. The
# default Makefile stamps runlog.o with -DBENCH_DEFS='"$(DEFS)"', and bench
# refuses --relations when that string is non-empty -- the mechanism that stops
# an experimental binary's output being mistaken for production. This Makefile
# forwarded no DEFS at all, so METAL_EXTRA_DEFS (added for cbtimecheck's
# control) built an UNMARKED experimental binary, which is precisely what that
# guard exists to prevent. The CUDA Makefile's own comment states the rule:
# anything that must stay shippable gets its own variable, never a DEFS value.
CPUOBJ_MAKEVARS := HOST_TUNE='$(CPUOBJ_TUNE)' HAVE_BOINC=$(HAVE_BOINC) \
                   BOINC_CPPFLAGS='$(BOINC_CPPFLAGS) $(METAL_BOINC_GPU)' \
                   DEFS='$(METAL_EXTRA_DEFS)' \
                   BOINC_HOST_STATIC=

BUILD := .metal-build

# Unlike the CUDA Makefile, nothing here tracked a flag change, so flipping
# HAVE_BOINC left a $(BUILD) full of objects compiled the other way -- and a
# bench_main.o built without the define simply never calls bench_boinc_init(),
# which is a silently wrong binary rather than a link error. The plan records
# the same trap costing a TD measurement (8q). Stamp the whole signature, not
# just HAVE_BOINC: every Metal-side object and the metallib depends on it, so
# changing ANY tunable above rebuilds what it affects.
#
# AFTER `BUILD`, because METALLIB_EMBED names a path under it and this
# assignment is immediate: computed above, the signature would carry
# "/bench.metallib" and read as nonsense in a stamp file people will inspect.
METAL_STAMP := .metalflags.stamp
METAL_SIGNATURE := $(HOSTFLAGS)|$(MSLFLAGS)|$(BOINC_LINK)|$(CPUOBJ_TUNE)|$(METALLIB_EMBED)
$(shell [ "$$(cat $(METAL_STAMP) 2>/dev/null)" = '$(METAL_SIGNATURE)' ] || printf '%s' '$(METAL_SIGNATURE)' > $(METAL_STAMP))

$(BUILD):
	@mkdir -p $(BUILD)

# ---- Phase 2 gate: soft-fp64 and portable log2 --------------------------

$(BUILD)/sf_test.metallib: metal/sf_test.metal metal/softfp64.h metal/portable_log2.h \
                           metal/msl_compat.h | $(BUILD)
	$(METAL) $(MSLFLAGS) -c $< -o $(BUILD)/sf_test.air
	$(METALLIB) $(BUILD)/sf_test.air -o $@

$(BUILD)/sf_test_host: metal/sf_test_host.cpp metal/softfp64.h metal/portable_log2.h \
                       metal/msl_compat.h | $(BUILD)
	$(CXX) $(HOSTFLAGS) $< -o $@

$(BUILD)/sf_test_device: metal/sf_test_device.mm metal/softfp64.h metal/portable_log2.h \
                         metal/msl_compat.h | $(BUILD)
	$(CXX) $(HOSTFLAGS) -fobjc-arc $< -framework Metal -framework Foundation -o $@

$(BUILD)/sf_sites_test: metal/sf_sites_test.cpp metal/sf_sites.h metal/softfp64.h \
                        prp.cuh bigint.cuh | $(BUILD)
	$(CXX) $(HOSTFLAGS) $< -o $@

# sf_sites.h has the port's only address-space-qualified pointer; prove it
# still compiles as MSL, not just as host C++.
$(BUILD)/sites_msl.air: metal/sf_sites.h metal/softfp64.h | $(BUILD)
	@printf '#include "sf_sites.h"\nusing namespace metal;\nkernel void k(device ulong *o [[buffer(0)]], device const uint *l [[buffer(1)]], uint t [[thread_position_in_grid]]) { uint v[12]; for (int i=0;i<12;i++) v[i]=l[t*12+i]; o[t]=sf_bn_to_double(v,12); }\n' > $(BUILD)/sites_msl.metal
	$(METAL) $(MSLFLAGS) -c $(BUILD)/sites_msl.metal -o $@

.PHONY: metalcheck
metalcheck: rtcheck scancheck argbufcheck classifycheck $(BUILD)/sf_test_host $(BUILD)/sf_test.metallib $(BUILD)/sf_test_device \
            $(BUILD)/sf_sites_test $(BUILD)/sites_msl.air
	@echo "== softfp64 vs hardware fp64 (host) =="
	@$(BUILD)/sf_test_host
	@echo "== device build vs host build (same headers) =="
	@cd $(BUILD) && ./sf_test_device
	@echo "== the two real call sites vs prp.cuh's own fp64 =="
	@$(BUILD)/sf_sites_test
	@echo "PHASE 2 GATE: ALL GREEN"

.PHONY: clean
clean:
	rm -rf $(BUILD)

# ---- every kernel builds a pipeline (metal/psocheck.mm says why) ---------
# No GPU work, seconds to run. A kernel nothing launches can still fail to
# build -- over the threadgroup ceiling, a constant mistake -- and would
# otherwise surface only when a production path first reaches it.
$(BUILD)/psocheck: metal/psocheck.mm | $(BUILD)
	$(CXX) -fobjc-arc -O2 -mmacosx-version-min=$(METAL_MIN_MACOS) metal/psocheck.mm \
	    -framework Metal -framework Foundation -o $@

.PHONY: psocheck
psocheck: $(BUILD)/psocheck $(BUILD)/bench.metallib
	@$(BUILD)/psocheck $(BUILD)/bench.metallib

# ---- every kernel the HOST can ask for exists in the metallib -------------
# metal/namecheck.py says why. Checks the generated host sources against the
# BUILT library's own name list. NAMECHECK_SRC is every host source compiled
# into a binary of this Makefile that names kernels; a hand-written gate whose
# names are computed at run time (phase5_test.cpp) is covered by running it.
# The control appends a name no library has and must FAIL, or the gate is
# reading nothing.
NAMECHECK_SRC := metal/bench_host.cpp metal/pipeline_host.inc metal/cofac_host.inc \
                 metal/bench_main_metal.cpp metal/fbgen_gpu_metal.cpp \
                 metal/metal_scan.cpp
.PHONY: namecheck
namecheck: $(BUILD)/psocheck $(BUILD)/bench.metallib
	@$(BUILD)/psocheck $(BUILD)/bench.metallib --list > $(BUILD)/lib.names
	@python3 metal/namecheck.py $(BUILD)/lib.names $(NAMECHECK_SRC)
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME=k_no_such_kernel \
	    CTL_TEXT='MTL_LAUNCH_NAMED("k_no_such_kernel", 1, 1, 0, 0);'
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME=k_no_such_helper_kernel \
	    CTL_TEXT='run_device_cases("k_no_such_helper_kernel", h, 1, 1, &bad);'
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME=k_apply_16_1_2_0_0_1 \
	    CTL_TEXT='k = mtlKernelName("k_apply", {(long)(16), (long)(1), (long)(2), (long)(0), (long)(0), (long)(1)});'
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME='pattern has drifted' \
	    CTL_TEXT='k = mtlKernelName( "k_fill_atomic" , {(long)(4)});'
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME=k_alg_roots_fixed_7_9_0 \
	    CTL_TEXT='#define LF(C, M) MTL_LAUNCH(k_alg_roots_fixed_##C##_##M##_0, 1, 1, 0, 0, x)\nLF(7, 9);'
	@$(MAKE) -f Makefile.metal --no-print-directory namecheck_ctl \
	    CTL_NAME='outside a mtlKernelName' \
	    CTL_TEXT='const char *b = "k_apply"; k = mtlKernelName(b, {(long)(16)});'
	@printf '%s\n' '// renamed from "k_gone_kernel"' > $(BUILD)/namecheck_pass.cpp
	@python3 metal/namecheck.py $(BUILD)/lib.names $(NAMECHECK_SRC) \
	    $(BUILD)/namecheck_pass.cpp > $(BUILD)/namecheck_pass.log 2>&1 \
	 || { echo "namecheck: a kernel name quoted in a // comment was read as a request:"; \
	      cat $(BUILD)/namecheck_pass.log; exit 1; }
	@echo "namecheck control: a name quoted in a comment is NOT a request, as it must not be"

# One control: a source the gate must REJECT, for the reason named. Any
# nonzero exit is not enough -- a crash would count -- so the log must carry
# CTL_NAME. The three controls cover the three ways a name is collected:
# a literal at a launch, a literal handed through a helper, and a templated
# instance the device side never built (k_apply with NORMMODE 2, NGATE 1).
# The fourth proves the closure-drift check fires; the fifth, that a kernel
# name built by token pasting (fbgen's LAUNCH_FIXED) is expanded and checked;
# the sixth, that a templated base handed over any other way fails. CTL_TEXT
# goes through printf %b, so \n makes a second line.
.PHONY: namecheck_ctl
namecheck_ctl:
	@printf '%b\n' '$(CTL_TEXT)' > $(BUILD)/namecheck_ctl.cpp
	@if python3 metal/namecheck.py $(BUILD)/lib.names $(NAMECHECK_SRC) \
	        $(BUILD)/namecheck_ctl.cpp > $(BUILD)/namecheck_ctl.log 2>&1; then \
	    echo "namecheck CONTROL PASSED ($(CTL_NAME)) -- the gate cannot see it"; exit 1; \
	 elif grep -q '$(CTL_NAME)' $(BUILD)/namecheck_ctl.log; then \
	    echo "namecheck control: $(CTL_NAME) FAILS as it must"; \
	 else echo "namecheck control: failed for the WRONG reason:"; \
	    cat $(BUILD)/namecheck_ctl.log; exit 1; fi

# ---- the --ecm-curves sigma bound (metal/gen_bench_main.py) ---------------
# 1001 must be refused (a round's sigmas would run into the next round's),
# and only when a side uses ECM: a rho-only run computes no sigma and must
# still run, at the parity q's 37 relations. The accepted edge, 1000, is NOT
# run here: at G = 1 that is ~1000 curves in one launch, a multi-second
# command buffer on this hardware.
CURVES_ARGS := --pipeline --cadofb ../oracle/c183.fb1 --poly ../oracle/c183.poly \
               --qrange 120000053:120000053 --allowance 101.6 --allowance0 68.1 \
               --cofactor --slab-j 2048
.PHONY: curvescheck
curvescheck: $(BUILD)/bench $(BUILD)/bench.metallib
	@CUDA_SIEVE_METALLIB=$(abspath $(BUILD))/bench.metallib $(BUILD)/bench $(CURVES_ARGS) \
	    --ecm-curves 1001 > $(BUILD)/curves_ecm.log 2>&1; rc=$$?; \
	 if [ $$rc -eq 0 ] || ! grep -q "ecm-curves 1001: must be <= 1000" $(BUILD)/curves_ecm.log; then \
	    echo "CURVES GATE: FAIL -- --ecm-curves 1001 was not refused (rc $$rc)"; exit 1; fi
	@CUDA_SIEVE_METALLIB=$(abspath $(BUILD))/bench.metallib $(BUILD)/bench $(CURVES_ARGS) \
	    --cof-rho --ecm-curves 1001 > $(BUILD)/curves_rho.log 2>&1 \
	 || { echo "CURVES GATE: FAIL -- a rho-only run was refused for an ECM bound"; \
	      grep -i "ecm-curves" $(BUILD)/curves_rho.log; exit 1; }
	@grep "total relations" $(BUILD)/curves_rho.log | tail -1 | grep -q "total relations *37$$" \
	 || { echo "CURVES GATE: FAIL -- rho run did not give 37 relations"; exit 1; }
	@echo "CURVES GATE: PASS (1001 refused under ECM; rho ignores it, 37 relations)"

# ---- Phase 3 gate: the metal_rt runtime shim ----------------------------

$(BUILD)/rt_test.metallib: metal/rt_test.metal | $(BUILD)
	$(METAL) $(MSLFLAGS) -c $< -o $(BUILD)/rt_test.air
	$(METALLIB) $(BUILD)/rt_test.air -o $@

$(BUILD)/rt_test: metal/rt_test.cpp metal/metal_rt.mm metal/metal_rt.h | $(BUILD)
	$(CXX) $(HOSTFLAGS) metal/rt_test.cpp metal/metal_rt.mm \
	    -framework Metal -framework Foundation -framework IOKit -o $@

.PHONY: rtcheck
rtcheck: $(BUILD)/rt_test $(BUILD)/rt_test.metallib
	@$(BUILD)/rt_test $(BUILD)/rt_test.metallib

# ---- Phase 4 gate: fbgen_gpu on Metal vs the CPU generator ---------------
#
# Stronger than the HIP port managed for this phase, and for a reason worth
# recording: fbgen.c builds and runs natively on macOS, so the reference is
# the INDEPENDENT CPU implementation rather than another GPU build. That is
# what fbgpucheck.sh was written to compare, so the gate is the tree's own
# script, unmodified except for a sha256sum/shasum portability fix.

METAL_OBJS   := $(BUILD)/metal_rt.o $(BUILD)/metal_scan.o
# sym.o: the unified tree's fbgen_lib.o calls sym_order_roots (sqgen_next).
FBGEN_CPUOBJ := fbgen_lib.o fb_load.o fb_cado.o poly.o primes.o platform.o sym.o

$(BUILD)/metal_rt.o: metal/metal_rt.mm metal/metal_rt.h $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) -c $< -o $@

$(BUILD)/metal_scan.o: metal/metal_scan.cpp metal/metal_scan.h $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) -c $< -o $@

$(BUILD)/fbgen_gpu: metal/fbgen_gpu_metal.cpp $(METAL_OBJS) $(BUILD)/bench.metallib $(METAL_STAMP)
	$(MAKE) $(CPUOBJ_MAKEVARS) $(FBGEN_CPUOBJ)
	$(CXX) $(HOSTFLAGS) metal/fbgen_gpu_metal.cpp $(METAL_OBJS) $(FBGEN_CPUOBJ) \
	    -framework Metal -framework Foundation -framework IOKit -lm -o $@

.PHONY: scancheck
scancheck: $(BUILD)/scan_test $(BUILD)/scan_test.metallib
	@$(BUILD)/scan_test $(BUILD)/scan_test.metallib

$(BUILD)/scan_test.metallib: metal/scan.metal | $(BUILD)
	$(METAL) $(MSLFLAGS) -c $< -o $(BUILD)/scan_only.air
	$(METALLIB) $(BUILD)/scan_only.air -o $@

$(BUILD)/scan_test: metal/scan_test.cpp metal/metal_scan.cpp metal/metal_rt.mm | $(BUILD)
	$(CXX) $(HOSTFLAGS) metal/scan_test.cpp metal/metal_scan.cpp metal/metal_rt.mm \
	    -framework Metal -framework Foundation -framework IOKit -o $@

# fbgpucheck.sh wants ./fbgen_gpu and ./fbgen next to it, as the CUDA build
# leaves them. Stage the Metal build under those names for the run only.
#
# The CPU REFERENCE is built here too, from the current fbgen.c. This target
# used to name a bare `fbgen` with no rule: in a checkout that had one lying
# around (the main one's dated from 2026-09-16) the gate compared against
# THAT, whatever fbgen.c now says; in a fresh one make's built-in rule ran
# `cc fbgen.c -o fbgen` with none of its objects and the gate could not even
# build (found preparing a release from a clean worktree, 2026-12-13). Built
# with CPUOBJ_MAKEVARS' objects, never `make -f Makefile fbgen`: that rebuilds
# the SHARED poly.o/primes.o with -march=native and no deployment target, and
# the next bench link here would pick them up as up to date. An existing
# ./fbgen is set aside and put back, not overwritten.
# The object list is LIFTED from the CUDA Makefile's own `fbgen:` rule, not
# retyped: unified main added sym.o to it, and a retyped list was stale the
# day it was written.
FBGEN_REF_OBJ := $(filter %.o,$(shell sed -n 's/^fbgen:\(.*\)/\1/p' Makefile))
ifeq ($(strip $(FBGEN_REF_OBJ)),)
$(error cannot read fbgen's objects from Makefile's `fbgen:` rule)
endif
$(BUILD)/fbgen_cpu: fbgen.c $(FBGEN_REF_OBJ:.o=.c) bench.h $(METAL_STAMP) | $(BUILD)
	$(MAKE) $(CPUOBJ_MAKEVARS) $(FBGEN_REF_OBJ)
	$(CC) -O2 -std=c11 $(CPUOBJ_TUNE) -o $@ fbgen.c $(FBGEN_REF_OBJ) -lm -pthread

.PHONY: fbcheck
fbcheck: $(BUILD)/fbgen_gpu $(BUILD)/fbgen_cpu
	@if [ -e ./fbgen ]; then mv ./fbgen ./fbgen.fbcheck-saved; fi
	@cp $(BUILD)/fbgen_gpu ./fbgen_gpu; cp $(BUILD)/fbgen_cpu ./fbgen
	@CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib sh fbgpucheck.sh; \
	  rc=$$?; rm -f ./fbgen_gpu ./fbgen; \
	  if [ -e ./fbgen.fbcheck-saved ]; then mv ./fbgen.fbcheck-saved ./fbgen; fi; \
	  exit $$rc

# ---- BOINC progress gate: the calibration pass must not pin the counter ---
# HAVE_BOINC defaults to 0, so the fraction-done path is compiled OUT of every
# ordinary build and no other test in the tree can reach it. This builds it
# with -DHAVE_BOINC against a stub client API and drives it directly. The
# CONTROL case runs first and must REPRODUCE the field bug -- a gate whose
# control cannot fail proves nothing.
BOINC_GATE_OBJ := $(BUILD)/boinc_progress_test

boinccheck: | $(BUILD)
	$(CXX) $(HOSTFLAGS_BASE) -DHAVE_BOINC -I metal/boinc_stub \
	    metal/boinc_progress_test.cpp metal/boinc_stub/boinc_stub.cpp \
	    boinc_support.cpp -o $(BOINC_GATE_OBJ)
	@echo "== control: WITHOUT the suspend, does the bug still exist? =="
	@$(BOINC_GATE_OBJ) control
	@echo
	@echo "== gate: WITH the suspend =="
	@$(BOINC_GATE_OBJ) suspended
	@echo
	@echo "BOINC PROGRESS GATE: PASS"

# ---- BOINC link gate: is the HAVE_BOINC binary distributable? ------------
# The companion to boinccheck above: that one drives the progress logic
# against a stub, this one inspects the real binary. Everything it checks
# BUILDS AND LINKS with exit 0 and is still wrong -- see plan 9a.
.PHONY: boinclinkcheck
boinclinkcheck:
ifneq ($(HAVE_BOINC),1)
	@echo "boinclinkcheck needs HAVE_BOINC=1, e.g."; \
	 echo "  make -f Makefile.metal boinclinkcheck HAVE_BOINC=1 BOINC_DIR=<prefix>"; \
	 exit 1
else
	@$(MAKE) -f Makefile.metal $(BUILD)/bench HAVE_BOINC=1 \
	    BOINC_DIR='$(BOINC_DIR)' BOINC_CPPFLAGS='$(BOINC_CPPFLAGS)' \
	    BOINC_LDFLAGS='$(BOINC_LDFLAGS)' >/dev/null
	@sh metal/boinclinkcheck.sh $(BUILD)/bench $(METAL_MIN_MACOS)
endif

# ---- metallib embedding gate: one file, and it runs on its own ----------
# Control FIRST and in its own build, because the positive case is only
# meaningful if a non-embedded binary demonstrably cannot run the same way.
# Both runs happen in a temporary directory with no bench.metallib and with
# $CUDA_SIEVE_METALLIB unset -- every other gate here exports it, so none of
# them would notice embedding being broken.
.PHONY: metallibcheck
metallibcheck: ../oracle/c183.fb1
	@echo "== control: the same binary built WITHOUT embedding =="
	@$(MAKE) -f Makefile.metal $(BUILD)/bench EMBED_METALLIB=0 >/dev/null
	@sh metal/metallibcheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/../oracle/c183.poly $(CURDIR)/../oracle/c183.fb1 control
	@echo
	@echo "== gate: WITH embedding =="
	@$(MAKE) -f Makefile.metal $(BUILD)/bench EMBED_METALLIB=1 >/dev/null
	@sh metal/metallibcheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/../oracle/c183.poly $(CURDIR)/../oracle/c183.fb1

# ---- fbgen recovery gate (9z-p) -----------------------------------------
# The watchdog that kills these buffers cannot be provoked on demand, so the
# recovery is driven by fault injection and checked against the property that
# matters: the retried factor base must be identical to the clean one.
.PHONY: fbretrycheck
fbretrycheck:
	@$(MAKE) -f Makefile.metal $(BUILD)/bench >/dev/null
	@sh metal/fbretrycheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/$(BUILD)/bench.metallib $(CURDIR)/../oracle/c183.poly

# ---- resume progress gate (9z-m) ----------------------------------------
# The bar restarted at 0 when a band resumed. There is no control BINARY: a
# build with the fix compiled out cannot emit --relations, because any
# non-empty DEFS marks a pricing build (see Makefile). The script discriminates
# instead -- it computes the pre-fix answer from the same run-log record and
# asserts the build does not produce it.
.PHONY: progresscheck
# ---- upstream's identity gate for the fill/resieve/pipeline options ------
#
# fillcheck.sh is upstream's, portable, and was never wired in here -- which
# is part of why a null `ispow` reached k_resieve_rows unnoticed (seventh
# review): --resieve-rows derives from --fill-rows, this build defaults that
# to 0, and nothing else launches the kernel.
#
# NOT given --slab-j, deliberately. Pinning the slab plan looks like the
# obvious hygiene and is wrong here: it SUPPRESSES k_resieve_rows on the c183
# job, so the arms that matter most would run nothing.
#
# Needs a card and several minutes; it is not in any aggregate target.
.PHONY: fillcheck
fillcheck: $(BUILD)/bench
	@BENCH=$(CURDIR)/$(BUILD)/bench \
	 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    sh fillcheck.sh

# ---- every user-facing string names Metal, not CUDA ----------------------
#
# 9z-g got this to zero by hand and nothing kept it there, so upstream
# dae6cca's three "cannot select CUDA device" messages walked straight in --
# through pipeline.cuh, which this port generates from, so nobody here wrote
# them. Needs no build and no GPU: it reads the generated sources.
#
# The gate joins adjacent string literals before matching. Every message long
# enough to be wrong is split across source lines, and `grep "cannot select
# CUDA device"` on the tree that had the bug returns ZERO.
.PHONY: msgcheck
msgcheck: | $(BUILD)
	@python3 metal/msgscan.py . $(BENCH_CPUOBJ)
	@if python3 metal/msgscan.py . $(BENCH_CPUOBJ) no_such_object.o \
	    > $(BUILD)/msgcheck_ctl.log 2>&1; then \
	  echo "msgcheck control: an unresolvable linked object PASSED"; exit 1; \
	elif grep -q 'no_such_object.o resolves to 0' $(BUILD)/msgcheck_ctl.log; then \
	  echo "msgcheck control: an unresolvable linked object FAILS, as it must"; \
	else cat $(BUILD)/msgcheck_ctl.log; exit 1; fi

# The sound check behind portlib's lambda inlining: compile each translation
# unit that carries inlined copies with -Wshadow and fail on any declaration
# that rebinds a name a pasted body uses (metal/shadowcheck.py says how). The
# inliner's own refusal is a heuristic; the compiler's view of scopes is not.
SHADOW_TUS := metal/td.metal metal/bench_kernels.metal metal/cofac.metal
SHADOW_SRCS := metal/td_body.metal.inc metal/bench_kernels_body.metal.inc \
               metal/cofac_body.metal.inc
shadowcheck: $(MSL_HEADERS) $(SHADOW_TUS) $(SHADOW_SRCS) | $(BUILD)
	@rm -f $(BUILD)/shadow.log
	@for tu in $(SHADOW_TUS); do \
	    $(METAL) $(MSLFLAGS) -Wshadow -Wuninitialized -fsyntax-only $$tu \
	        2>>$(BUILD)/shadow.log || { cat $(BUILD)/shadow.log; exit 1; }; \
	done
	@python3 metal/shadowcheck.py $(BUILD)/shadow.log $(SHADOW_SRCS)

progresscheck: ../oracle/c183.fb1
	@$(MAKE) -f Makefile.metal $(BUILD)/bench >/dev/null
	@sh metal/progresscheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/$(BUILD)/bench.metallib \
	    $(CURDIR)/../oracle/c183.poly $(CURDIR)/../oracle/c183.fb1

# ---- command-buffer duration gate (9z-k) --------------------------------
# The watchdog's unit is a COMMAND BUFFER, not a dispatch. Nothing in this tree
# measured that until a shipped "fix" (9z-j) turned out to have changed only
# the dispatch count. The control builds with the fbgen slicing defeated and
# must FAIL; without that, a gate that passes proves nothing.
#
# IT MUST NAME THE CURRENT KNOBS. When the root finder became adaptive (9z-o)
# this control kept passing -DFB_ROOTS_STRIDES_PER_LAUNCH, a macro that no
# longer existed, so it defeated nothing and quietly became a second copy of
# the gate. The gate caught that by refusing to pass -- which is the whole
# argument for a control that must FAIL over an assertion that must pass.
# DERIVED FROM THE HEADER, not retyped. This used to be a literal 400 that
# "tracked" MTL_INTERACTIVITY_BOUND_MS by hand -- so lowering the bound in
# metal_rt.h would have left the gate asserting the old, looser number and
# PASSING, vacuously. 9z-o consolidated the bound to one definition for exactly
# this reason and then left the gate's copy behind. The recipe refuses if the
# extraction yields nothing, rather than falling back to a guess.
COF_BOUND_MS ?= $(shell awk '/^\#define MTL_INTERACTIVITY_BOUND_MS/ {print $$3}' metal/metal_rt.h | tr -d f)
.PHONY: cbtimecheck
cbtimecheck:
	@test -n "$(COF_BOUND_MS)" || { echo "COF_BOUND_MS is empty: MTL_INTERACTIVITY_BOUND_MS could not be read from metal/metal_rt.h"; exit 1; }
	@echo "== control: fbgen root finder UNSLICED (must exceed the bound) =="
	@$(MAKE) -f Makefile.metal $(BUILD)/bench \
	    METAL_EXTRA_DEFS='-DFB_ROOTS_STRIDES_START=4000000u -DFB_ROOTS_STRIDES_MAX=4000000u' >/dev/null
	@sh metal/cbtimecheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/../oracle/c183.poly $(COF_BOUND_MS) control
	@echo
	@echo "== gate: as shipped =="
	@$(MAKE) -f Makefile.metal $(BUILD)/bench >/dev/null
	@sh metal/cbtimecheck.sh $(CURDIR)/$(BUILD)/bench \
	    $(CURDIR)/../oracle/c183.poly $(COF_BOUND_MS)

# ---- Metal API validation gate -----------------------------------------
# The property 9z-d bought: the sieve dispatches cleanly with MTL_DEBUG_LAYER
# on. Nothing else here runs under validation, so without this gate the
# property rots the first time someone adds a kernel with an optional buffer
# and binds nil for it -- which is exactly how the port got into that state.
#
# The failure is an ABORT, not a diff: Metal asserts and the run dies naming
# the kernel and the buffer index, e.g.
#   Compute Function(k_apply_16_1_1_0): missing Buffer binding at index 11
# so `exit 0 with the expected relation count` is the whole check.
.PHONY: validationcheck
validationcheck: $(BUILD)/bench ../oracle/c183.fb1
	@rm -f $(BUILD)/validation*.rel $(BUILD)/validation*.rel.*
	@echo "== the pipeline under MTL_DEBUG_LAYER=1 =="
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --pipeline --cadofb ../oracle/c183.fb1 \
	    --poly ../oracle/c183.poly --qrange 120000053:120000053 \
	    --allowance 101.6 --allowance0 68.1 --cofactor \
	    --relations $(BUILD)/validation.rel 2>&1 \
	  | tee $(BUILD)/validation.log | grep -E "total relations" | tail -1
	@grep "total relations" $(BUILD)/validation.log | tail -1 | grep -q "total relations *37$$" \
	  || { echo "METAL VALIDATION GATE: FAIL (default arm)"; \
	       grep -iE "assertion|missing Buffer" $(BUILD)/validation.log | head -3; exit 1; }
# The default arm must be on k_fill_atomic BY THIS BUILD'S DEFAULT (plan 6.5
# turned --fill-s0-dyn off) and on its uint2 form, k_fill_atomic_4_1_1_1 --
# the production side-0 kernel. uint2 is granted only when free memory allows
# (pipeline_host.inc, can_s0_u2), so under memory pressure this arm would
# quietly run 4_1_1_0 instead, which the row arm already covers; this assertion
# turns that into a visible failure rather than a gate that stopped covering
# the kernel production runs.
	@grep -q "fill-s0-dyn: off (this build's default); side-0 fill runs k_fill_atomic (.*interleaved uint2 records" $(BUILD)/validation.log \
	  || { echo "METAL VALIDATION GATE: FAIL (default arm did not run uint2 k_fill_atomic by this build's default)"; \
	       grep "fill-s0-dyn:" $(BUILD)/validation.log | head -2; exit 1; }
# The default arm does not launch every kernel. --resieve-rows derives from
# --fill-rows, which this build defaults to 0, so k_fill_rows and
# k_resieve_rows never ran here -- and k_resieve_rows was launched with a null
# `ispow` that no function constant covered, which Metal reported as
# `missing Buffer binding at index 2 for ispow[0]` the first time anything
# executed it. A nil-binding gate that skips the kernels most likely to have
# one is not a gate.
#
# Slab calibration is declined (--no-slab-calib) so that every dispatch in
# the log belongs to the real band: calibration's probes also run the row
# tier, and its "slab-calib:" line is buffered stdout that lands after the
# first real q's dispatches, so it cannot separate the two. Declining it
# changes nothing else here: the calibrator keeps the default plan, 2048
# rows/slab, on this job. (Before unification --slab-j 2048 suppressed
# k_resieve_rows; on the unified tree it does not -- 8 dispatches per q.)
#
# A relation count does not prove the row kernels RAN, so the arm runs with
# CUDA_SIEVE_METAL_CBTIME=1 and asserts both kernel names appear. CBTIME
# names a command buffer by its first and last kernel only, so a row kernel
# mid-buffer is invisible: that can only fail the gate, never pass it.
# Control (2026-12-14): the same command with CBTIME=1 and no --fill-rows
# has neither name and fails.
	@echo "== the row tier under MTL_DEBUG_LAYER=1 =="
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METAL_CBTIME=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --pipeline --cadofb ../oracle/c183.fb1 \
	    --poly ../oracle/c183.poly --qrange 120000053:120000500 --nq 2 \
	    --allowance 101.6 --allowance0 68.1 --cofactor \
	    --fill-rows 4 --resieve-rows --no-slab-calib --relations $(BUILD)/validation_rows.rel 2>&1 \
	  | tee $(BUILD)/validation_rows.log | grep -E "total relations" | tail -1
	@grep "total relations" $(BUILD)/validation_rows.log | tail -1 | grep -q "total relations *83$$" \
	  || { echo "METAL VALIDATION GATE: FAIL (row arm relations)"; exit 1; }
	@! grep -q "slab calibration:" $(BUILD)/validation_rows.log \
	  || { echo "METAL VALIDATION GATE: FAIL (row arm ran slab calibration; dispatches would be mixed)"; exit 1; }
	@for k in k_fill_rows_ k_resieve_rows_; do \
	  grep -q "$$k" $(BUILD)/validation_rows.log \
	    || { echo "METAL VALIDATION GATE: FAIL (row arm: no $$k dispatch)"; exit 1; }; \
	done
# k_fill_s0_dyn is OFF by default in this build (gen_bench_main.py, plan 6.5:
# k_fill_atomic's wider grid was 3.1% faster on a 10-core M3), so neither arm
# above reaches it -- and before the flip the default paths of fillcheck,
# cofcheck.sh and this gate were where all of its coverage came from. These
# two arms keep the opt-in kernel honest, Metal-side, in both forms the
# pipeline launches:
#   k_fill_s0_dyn_1_1  (uint2 records)       -- same job and q as the default arm
#   k_fill_s0_dyn_1_0  (separate index, with the row tier's plat+nrow offset;
#                       a non-zero nrow refuses uint2) -- same as the row arm
# Each is asserted to have RUN that kernel (its banner), passed the debug
# layer (the assertion loop below), and produced a relation file BYTE-
# IDENTICAL to its k_fill_atomic twin above -- the identity fillcheck used to
# certify for this kernel on every gated arm.
	@echo "== --fill-s0-dyn under MTL_DEBUG_LAYER=1 =="
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --pipeline --cadofb ../oracle/c183.fb1 \
	    --poly ../oracle/c183.poly --qrange 120000053:120000053 \
	    --allowance 101.6 --allowance0 68.1 --cofactor --fill-s0-dyn \
	    --relations $(BUILD)/validation_s0dyn.rel 2>&1 \
	  | tee $(BUILD)/validation_s0dyn.log | grep -E "total relations" | tail -1
	@grep -q "fill-s0-dyn: slabbed gated side-0 fill runs k_fill_s0_dyn (.*interleaved uint2 records" $(BUILD)/validation_s0dyn.log \
	  || { echo "METAL VALIDATION GATE: FAIL (--fill-s0-dyn arm never ran k_fill_s0_dyn_1_1)"; \
	       grep "fill-s0-dyn:" $(BUILD)/validation_s0dyn.log | head -2; exit 1; }
	@cmp -s $(BUILD)/validation.rel $(BUILD)/validation_s0dyn.rel \
	  || { echo "METAL VALIDATION GATE: FAIL (k_fill_s0_dyn_1_1 relations differ from k_fill_atomic's)"; exit 1; }
	@echo "== --fill-s0-dyn with the row tier under MTL_DEBUG_LAYER=1 =="
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --pipeline --cadofb ../oracle/c183.fb1 \
	    --poly ../oracle/c183.poly --qrange 120000053:120000500 --nq 2 \
	    --allowance 101.6 --allowance0 68.1 --cofactor \
	    --fill-rows 4 --resieve-rows --fill-s0-dyn --no-slab-calib \
	    --relations $(BUILD)/validation_rows_s0dyn.rel 2>&1 \
	  | tee $(BUILD)/validation_rows_s0dyn.log | grep -E "total relations" | tail -1
	@grep "fill-s0-dyn: slabbed gated side-0 fill runs k_fill_s0_dyn" $(BUILD)/validation_rows_s0dyn.log \
	  | grep -qv "interleaved uint2 records" \
	  || { echo "METAL VALIDATION GATE: FAIL (row --fill-s0-dyn arm never ran k_fill_s0_dyn_1_0)"; \
	       grep "fill-s0-dyn:" $(BUILD)/validation_rows_s0dyn.log | head -2; exit 1; }
	@cmp -s $(BUILD)/validation_rows.rel $(BUILD)/validation_rows_s0dyn.rel \
	  || { echo "METAL VALIDATION GATE: FAIL (k_fill_s0_dyn_1_0 relations differ from k_fill_atomic's)"; exit 1; }
# --no-smallsieve leaves the five small-sieve tables NULL in both the pipeline
# and the harness (members of memset-0 structs, allocated only with the small
# sieve), and the optional-buffer derivation cannot see a null that travels
# through a struct member. Before they were declared optional, metal_rt
# refused every apply launch ("argument(s) 13 14 15 16 17 passed null"), so a
# documented upstream option simply did not run. 8 relations, not 37: the
# survivor threshold is unchanged while the small primes' log mass is gone.
	@echo "== --no-smallsieve (pipeline and harness) under MTL_DEBUG_LAYER=1 =="
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --pipeline --cadofb ../oracle/c183.fb1 \
	    --poly ../oracle/c183.poly --qrange 120000053:120000053 \
	    --allowance 101.6 --allowance0 68.1 --cofactor --no-smallsieve 2>&1 \
	  | tee $(BUILD)/validation_nss.log | grep -E "total relations" | tail -1
	@grep "total relations" $(BUILD)/validation_nss.log | tail -1 | grep -q "total relations *8$$" \
	  || { echo "METAL VALIDATION GATE: FAIL (--no-smallsieve pipeline)"; \
	       grep -iE "passed null|assertion" $(BUILD)/validation_nss.log | head -3; exit 1; }
	@MTL_DEBUG_LAYER=1 CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib \
	    $(BUILD)/bench --cadofb ../oracle/c183.fb1 --poly ../oracle/c183.poly \
	    --qrange 120000053:120000053 --allowance 101.6 --no-smallsieve \
	    > $(BUILD)/validation_nssh.log 2>&1 \
	  || { echo "METAL VALIDATION GATE: FAIL (--no-smallsieve harness)"; \
	       grep -iE "passed null|assertion" $(BUILD)/validation_nssh.log | head -3; exit 1; }
	@grep -E "survivors:" $(BUILD)/validation_nssh.log
# Assert on the ASSERTION, not only on the relation count. The missing
# binding above produced the right relations anyway -- `if (ispow && ...)`
# with an unset pointer behaved like the nullptr the host meant -- so a gate
# that only counts relations passes the very bug it is named for.
	@for f in $(BUILD)/validation.log $(BUILD)/validation_rows.log \
	          $(BUILD)/validation_s0dyn.log $(BUILD)/validation_rows_s0dyn.log \
	          $(BUILD)/validation_nss.log $(BUILD)/validation_nssh.log; do \
	    if grep -qiE "failed assertion|missing Buffer" $$f; then \
	        echo "METAL VALIDATION GATE: FAIL -- validation complained in $$f"; \
	        grep -iE "failed assertion|missing Buffer" $$f | head -3; exit 1; \
	    fi; done
	@echo "METAL VALIDATION GATE: PASS (default + row tier + both --fill-s0-dyn forms, byte-identical, + --no-smallsieve, no assertions)"

# ---- Phase 5 gate: the sieve against the tree's own CPU ground truth -----

SIEVE_CPUOBJ := verify_cpu.o fbgen_lib.o fb_load.o fb_cado.o poly.o primes.o \
                platform.o rfb.o sym.o

MSL_HEADERS := metal/cuda_msl_compat.h metal/softfp64.h metal/portable_log2.h \
               metal/sf_sites.h metal/bigint_msl.h metal/prp_msl.h \
               metal/plattice_msl.h metal/slab_msl.h metal/td_msl.h \
               metal/cofac_arith_msl.h

$(BUILD)/bench.metallib: metal/bench_kernels.metal metal/bench_kernels_body.metal.inc \
                         metal/td.metal metal/td_body.metal.inc \
                         metal/fbgen_gpu.metal metal/fbgen_gpu_body.metal.inc \
                         metal/cofac.metal metal/cofac_body.metal.inc \
                         metal/scan.metal $(MSL_HEADERS) $(METAL_STAMP) | $(BUILD)
	$(METAL) $(MSLFLAGS) -c metal/bench_kernels.metal -o $(BUILD)/bench_kernels.air
	$(METAL) $(MSLFLAGS) -c metal/td.metal            -o $(BUILD)/td.air
	$(METAL) $(MSLFLAGS) -c metal/fbgen_gpu.metal     -o $(BUILD)/fbgen_gpu.air
	$(METAL) $(MSLFLAGS) -c metal/cofac.metal         -o $(BUILD)/cofac.air
	$(METAL) $(MSLFLAGS) -c metal/scan.metal          -o $(BUILD)/scan.air
	$(METALLIB) $(BUILD)/bench_kernels.air $(BUILD)/td.air $(BUILD)/fbgen_gpu.air \
	            $(BUILD)/cofac.air $(BUILD)/scan.air -o $@

$(BUILD)/phase5_test: metal/phase5_test.cpp metal/fbgen_gpu_metal.cpp \
                      metal/metal_rt.mm metal/metal_scan.cpp $(BUILD)/bench.metallib $(METAL_STAMP)
	$(MAKE) $(CPUOBJ_MAKEVARS) $(SIEVE_CPUOBJ)
	$(CXX) $(HOSTFLAGS) -DFBGEN_GPU_LIBRARY metal/phase5_test.cpp \
	    metal/fbgen_gpu_metal.cpp metal/metal_rt.mm metal/metal_scan.cpp \
	    $(SIEVE_CPUOBJ) -framework Metal -framework Foundation -framework IOKit \
	    -lm -o $@

# --bound 300 puts a real number of cells over the survivor threshold; a bound
# that leaves none would pass while exercising nothing.
.PHONY: sievecheck
sievecheck: $(BUILD)/phase5_test
	@CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib $(BUILD)/phase5_test \
	    --poly ../oracle/c183.poly --lim 1000000 --logI 13 --J 4096 \
	    --bound 300 --ncheck 512

# ---- Phase 6 groundwork: bindless struct-of-device-pointers -------------
$(BUILD)/argbuf.metallib: metal/argbuf.metal | $(BUILD)
	$(METAL) $(MSLFLAGS) -c $< -o $(BUILD)/argbuf.air
	$(METALLIB) $(BUILD)/argbuf.air -o $@

$(BUILD)/argbuf_test: metal/argbuf_test.cpp metal/metal_rt.mm | $(BUILD)
	$(CXX) $(HOSTFLAGS) metal/argbuf_test.cpp metal/metal_rt.mm \
	    -framework Metal -framework Foundation -framework IOKit -o $@

.PHONY: argbufcheck
argbufcheck: $(BUILD)/argbuf_test $(BUILD)/argbuf.metallib
	@cd $(BUILD) && ./argbuf_test argbuf.metallib

# ---- Phase 6a gate: the cofactoriser, via run_cofac ---------------------
#
# run_cofac() is the tree's own standalone cofactorisation entry point, and
# oracle/c183.q120000053.cofac_candidates.txt is the recorded CADO run's own
# candidate list for the parity special-q. 37 is the count cofcheck.sh pins
# and the count las itself finds at this q, so this reaches a real golden
# number long before ./bench --pipeline exists.

COFAC_CPUOBJ := verify_cpu.o fb_load.o fb_cado.o poly.o primes.o platform.o \
                rfb.o watchdog.o runlog.o

$(BUILD)/cofac_test: metal/cofac_test.cpp metal/cofac_metal.cpp metal/metal_rt.mm \
                     $(BUILD)/bench.metallib $(METAL_STAMP)
	$(MAKE) $(CPUOBJ_MAKEVARS) $(COFAC_CPUOBJ)
	$(CXX) $(HOSTFLAGS) metal/cofac_test.cpp metal/cofac_metal.cpp \
	    metal/metal_rt.mm $(COFAC_CPUOBJ) \
	    -framework Metal -framework Foundation -framework IOKit -lm -o $@

.PHONY: cofaccheck
cofaccheck: $(BUILD)/cofac_test
	@rc=0; \
	for L in 3 4; do \
	  for M in --rho --ecm; do \
	    printf '%-10s %-6s ' "limbs=$$L" "$$M"; \
	    CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib $(BUILD)/cofac_test \
	      $$M --limbs $$L --in ../oracle/c183.q120000053.cofac_candidates.txt \
	      --expect 37 2>/dev/null | grep -E 'GATE' || rc=1; \
	  done; \
	done; exit $$rc

# ---- the full binary ----------------------------------------------------
#
# Mirrors the CUDA Makefile's `bench` target: the same host C objects, with
# bench_main_metal.cpp and bench_host.cpp in place of the two .cu files and
# the metal_rt shim in place of the CUDA runtime.

# The CPU objects the CUDA Makefile links into bench (its C_SRCS, CPP_SRCS and
# the runlog/watchdog/fbgen_lib it adds by hand). The unified tree added
# tuned.c (per-card defaults and saved tuning) and sym.c (--sym orbits).
# msgcheck scans the SOURCE of each object named here, so a CPU object left
# off this list is also a file msgcheck never reads.
BENCH_CPUOBJ := fb_load.o verify_cpu.o poly.o primes.o rfb.o fb_cado.o \
                platform.o tuned.o sym.o boinc_support.o runlog.o watchdog.o \
                fbgen_lib.o

METAL_TU := $(BUILD)/bench_main.o $(BUILD)/bench_host.o $(BUILD)/metal_rt.o \
            $(BUILD)/metal_scan.o $(BUILD)/fbgen_gpu_lib.o

$(BUILD)/bench_main.o: metal/bench_main_metal.cpp $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) -DPIPE_K=16 -c $< -o $@

$(BUILD)/bench_host.o: metal/bench_host.cpp metal/pipeline_host.inc \
                       metal/cofac_host.inc metal/td_host.h $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) -DPIPE_K=16 -c $< -o $@

$(BUILD)/fbgen_gpu_lib.o: metal/fbgen_gpu_metal.cpp $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) -DFBGEN_GPU_LIBRARY -c $< -o $@

$(BUILD)/bench: $(METAL_TU) $(BUILD)/bench.metallib $(METAL_STAMP)
	$(MAKE) $(CPUOBJ_MAKEVARS) $(BENCH_CPUOBJ)
	$(CXX) $(HOSTFLAGS) $(METAL_TU) $(BENCH_CPUOBJ) $(BOINC_LINK) \
	    $(METALLIB_EMBED) \
	    -framework Metal -framework Foundation -framework IOKit \
	    -lm -ldl -lpthread -o $@

.PHONY: benchbin
benchbin: $(BUILD)/bench
	@echo "built $(BUILD)/bench"

# ---- cof_classify on the device, against prp.cuh's own fp64 --------------
#
# Phase 2 tested the softfp64 PRIMITIVES device-vs-host, and the assembled
# call sites host-vs-fp64 -- but not cof_classify as prp_msl.h assembles it,
# ON the device. This closes that gap: it is the only soft-fp64 consumer in
# the pipeline, so it is the first thing to rule out when a band's candidate
# count looks wrong.
$(BUILD)/classify_test.metallib: metal/classify_test.metal $(MSL_HEADERS) | $(BUILD)
	$(METAL) $(MSLFLAGS) -c $< -o $(BUILD)/classify_test.air
	$(METALLIB) $(BUILD)/classify_test.air -o $@

$(BUILD)/classify_test: metal/classify_test.cpp metal/metal_rt.mm $(METAL_STAMP) | $(BUILD)
	$(CXX) $(HOSTFLAGS) metal/classify_test.cpp metal/metal_rt.mm \
	    -framework Metal -framework Foundation -framework IOKit -o $@

.PHONY: classifycheck
classifycheck: $(BUILD)/classify_test $(BUILD)/classify_test.metallib
	@$(BUILD)/classify_test $(BUILD)/classify_test.metallib

# ---- Phase 6 gate: cofcheck.sh, the formal one -------------------------
#
# The tree's own golden test, unmodified except for two BSD/GNU portability
# fallbacks (sha256sum, head -c -1) that are recorded in the drift ledger.
# It drives ./bench --pipeline, so it needs the binary staged next to it and
# oracle/c183.fb1 present -- which our own fbgen_gpu generates in ~7 s.
../oracle/c183.fb1: $(BUILD)/fbgen_gpu
	CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib $(BUILD)/fbgen_gpu \
	    --poly ../oracle/c183.poly --lim 134200000 --maxbits 15 \
	    --scale 1.925 --out $@

.PHONY: cofcheckgate
cofcheckgate: $(BUILD)/bench ../oracle/c183.fb1
	@cp $(BUILD)/bench ./bench
	@CUDA_SIEVE_METALLIB=$(CURDIR)/$(BUILD)/bench.metallib sh cofcheck.sh; \
	  rc=$$?; rm -f ./bench; exit $$rc
