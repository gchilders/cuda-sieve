/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * A CUDA-runtime-shaped shim over Metal.
 *
 * WHY THIS SHAPE. pipeline.cuh is ~4,000 lines of host orchestration with no
 * kernels in it at all, and cofac.cuh and bench_kernels.cu carry a few
 * thousand more. Rewritten against Metal's object model by hand that is the
 * bulk of this port. Rewritten against an API with CUDA's names and CUDA's
 * semantics it is close to a rename pass -- which is precisely the leverage
 * hipify-perl gave the HIP port, and why three of that port's five files
 * needed zero hand fixes. Plan section 6 estimates this decision at roughly
 * 3x on total effort.
 *
 * So every function here deliberately mirrors a cuda* function's signature
 * and blocking behaviour, including the parts that are redundant on Apple
 * silicon. mtlMemcpy between two unified-memory pointers is a memcpy, but it
 * still synchronises first, because that is what cudaMemcpy on the default
 * stream promises and the ported code is written against that promise.
 *
 * This header is plain C++ and pulls in no Metal headers, so ported
 * orchestration compiles as ordinary C++ and only metal_rt.mm needs
 * Objective-C++.
 *
 * WHAT IS DELIBERATELY NOT HERE. Structs that contain device pointers cannot
 * be passed by value through mtl_launch -- a host pointer is meaningless to a
 * shader. The tree has exactly one such kernel, k_cof_enqueue taking cofq_t
 * by value (cofac.cuh:1410, ~27 pointers), and it needs a Metal argument
 * buffer. That is Phase 6 work; mtl_launch rejects it loudly rather than
 * binding garbage.
 */
#ifndef CUDA_SIEVE_METAL_RT_H
#define CUDA_SIEVE_METAL_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
#include <initializer_list>
#include <cstddef>
#include <cstring>
#endif

/* ---- CUDA's vector types, for HOST code ----------------------------------
 * nvcc supplies uint2/uint4 and make_uint2/make_uint4 to host code too, and
 * the unified tree's host builds tables in them (td_fill_small's uint4 fast
 * table, the fill's uint2 records) that the GPU then reads as MSL uint2 and
 * uint4. So the layout here is not a choice: 8- and 16-byte size AND
 * alignment, as MSL's vector types have, asserted rather than assumed --
 * a host array with 4-byte alignment would put element k at a different
 * offset from the one the shader reads. */
typedef struct __attribute__((aligned(8)))  { uint32_t x, y; }       uint2;
typedef struct __attribute__((aligned(16))) { uint32_t x, y, z, w; } uint4;
#ifdef __cplusplus
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8, "uint2 must match MSL");
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 must match MSL");
#endif
static inline uint2 make_uint2(uint32_t x, uint32_t y)
{ uint2 v; v.x = x; v.y = y; return v; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w)
{ uint4 v; v.x = x; v.y = y; v.z = z; v.w = w; return v; }

/* THE PORT'S INTERACTIVITY BOUND, IN ONE PLACE.
 *
 * macOS kills a command buffer that holds the GPU too long against the UI
 * (kIOGPUCommandBufferCallbackErrorImpactingInteractivity). Observed kills
 * were command buffers of roughly 800 ms on M1/M2 hardware; Apple documents
 * no threshold. 400 ms is half of the shortest duration anyone has actually
 * been killed at -- a policy, not a measurement.
 *
 * It lives HERE, in the shim, because the command buffer is the shim's own
 * concept and because two stages now bound themselves against it: the
 * cofactor chunker (COF_CHUNK_TARGET_MS) and the fbgen root finder. Two
 * constants that must agree is how this port has repeatedly hurt itself. */
#ifndef MTL_INTERACTIVITY_BOUND_MS
#define MTL_INTERACTIVITY_BOUND_MS 400.0f
#endif

typedef int mtlError_t;

enum {
    mtlSuccess = 0,
    mtlErrorInvalidValue,
    mtlErrorMemoryAllocation,
    mtlErrorInitialization,
    mtlErrorLaunchFailure,
    mtlErrorLaunchTimeout,      /* macOS killed the command buffer          */
    mtlErrorLaunchOutOfResources,
    mtlErrorNotReady,
    mtlErrorSymbolNotFound,
    mtlErrorKernelNotFound,
    mtlErrorNotMapped,          /* pointer is not inside any allocation     */
    mtlErrorUnsupported,
    /* No Metal device is visible TO THIS PROCESS. Distinct from
     * mtlErrorInitialization, which a metallib failure also returns, and from
     * mtlErrorUnsupported, which means a device was found and refused. The
     * distinction is not pedantic: this one is usually TRANSIENT (on macOS a
     * process outside a GUI login session gets no device, so a BOINC task that
     * starts while nobody is logged in sees this and a retry would succeed),
     * while the other two are permanent properties of the host or the binary.
     * A field log had all three collapsed into one message. */
    mtlErrorNoDevice
};

enum {
    mtlMemcpyHostToDevice = 0,
    mtlMemcpyDeviceToHost,
    mtlMemcpyDeviceToDevice,
    mtlMemcpyDefault
};

#define mtlHostAllocDefault 0u

typedef struct mtlStreamOpaque *mtlStream_t;   /* NULL == the default stream */
typedef struct mtlEventOpaque  *mtlEvent_t;

typedef struct {
    char   name[256];
    size_t totalGlobalMem;
    int    multiProcessorCount;   /* GPU core count, via IOKit              */
    int    maxGridSize[3];
    int    pciBusID, pciDeviceID, pciDomainID;   /* always 0; UMA has no bus */
    size_t sharedMemPerBlock;     /* maxThreadgroupMemoryLength: 32 KB on M3 */
    int    maxThreadsPerBlock;
    int    warpSize;              /* threadExecutionWidth: 32               */
    int    unifiedMemory;
    /* Metal publishes no cache size, so this is 0 rather than an invented
     * number. It is NO LONGER reporting-only: main's tuned_card_defaults gives
     * --fill-gate-shift 2 to a card with a large L2 at small logI, and 0 keeps
     * a Mac on the default (-1) -- the safe answer, since that threshold was
     * measured on NVIDIA caches. `int`, as in cudaDeviceProp: upstream
     * prints `l2CacheSize >> 20` with %d, which a size_t mismatches. */
    int    l2CacheSize;
    /* Compute capability 0.0, deliberately. main keys card-specific defaults
     * on NVIDIA generations (tuned_card_defaults: 8.6, 8.9, 12.0 turn on
     * sparse apply, norm interpolation, fill-ahead ...). 0.0 matches none, so
     * a Mac takes the GENERIC path -- every one of those defaults was measured
     * on an NVIDIA card, and inheriting one by accident of a number is how a
     * port silently runs code nobody tuned for it. */
    int    major, minor;
    int    maxBlocksPerMultiProcessor;   /* 0: Metal does not publish one */
} mtlDeviceProp;

#ifdef __cplusplus
extern "C" {
#endif

/* Extra to CUDA: load the compiled shader library. Call once before anything
 * else. A NULL path looks for "bench.metallib" next to the executable. */
mtlError_t  mtlInit(const char *metallib_path);
void        mtlShutdown(void);

mtlError_t  mtlSetDevice(int dev);
mtlError_t  mtlGetDevice(int *dev);
mtlError_t  mtlGetDeviceCount(int *n);
mtlError_t  mtlGetDeviceProperties(mtlDeviceProp *p, int dev);
mtlError_t  mtlMemGetInfo(size_t *freeB, size_t *totalB);

mtlError_t  mtlMalloc(void **p, size_t n);
mtlError_t  mtlFree(void *p);
mtlError_t  mtlHostAlloc(void **p, size_t n, unsigned flags);
mtlError_t  mtlFreeHost(void *p);

mtlError_t  mtlMemcpy(void *dst, const void *src, size_t n, int kind);
mtlError_t  mtlMemcpyAsync(void *dst, const void *src, size_t n, int kind,
                           mtlStream_t s);
mtlError_t  mtlMemset(void *p, int value, size_t n);
mtlError_t  mtlMemsetAsync(void *p, int value, size_t n, mtlStream_t s);

/* __constant__ globals. The MSL side declares an ordinary `constant T *`
 * buffer parameter; the host passes mtlGetSymbol(name) as that argument, so
 * it binds through the same path as any other allocation. */
mtlError_t  mtlMemcpyToSymbol(const char *name, const void *src, size_t n,
                              size_t offset);
void       *mtlGetSymbol(const char *name);

mtlError_t  mtlStreamCreate(mtlStream_t *s);
mtlError_t  mtlStreamDestroy(mtlStream_t s);
mtlError_t  mtlStreamSynchronize(mtlStream_t s);
/* Close and submit whatever is open WITHOUT waiting for it. No CUDA analogue:
 * CUDA has no command-buffer object, so nothing there needs bounding. Here the
 * stream batches every dispatch into one command buffer until something demands
 * ordering, and macOS's interactivity watchdog judges a COMMAND BUFFER -- so a
 * long run of dispatches must be broken into submissions, not just into
 * launches. See the fbgen root finder (plan 9z-k). */
mtlError_t  mtlStreamFlush(mtlStream_t s);
mtlError_t  mtlStreamWaitEvent(mtlStream_t s, mtlEvent_t e, unsigned flags);
mtlError_t  mtlDeviceSynchronize(void);

mtlError_t  mtlEventCreate(mtlEvent_t *e);
mtlError_t  mtlEventDestroy(mtlEvent_t e);
mtlError_t  mtlEventRecordOn(mtlEvent_t e, mtlStream_t s);
mtlError_t  mtlEventSynchronize(mtlEvent_t e);
mtlError_t  mtlEventQuery(mtlEvent_t e);
mtlError_t  mtlEventElapsedTime(float *ms, mtlEvent_t start, mtlEvent_t end);

mtlError_t  mtlGetLastError(void);
mtlError_t  mtlPeekAtLastError(void);
const char *mtlGetErrorString(mtlError_t e);

/* CUDA's cudaFuncSetAttribute(MaxDynamicSharedMemorySize). On Metal the
 * threadgroup allocation is per-dispatch, so this only validates the request
 * against the device ceiling -- which is the check that matters, since Apple's
 * 32 KB is well under CUDA's opt-in tier. */
mtlError_t  mtlFuncSetMaxThreadgroupMemory(const char *kernel, size_t bytes);

/* ---- bindless: passing a struct full of device pointers ----------------- *
 *
 * CUDA passes cofq_t (cofac.cuh:1410, ~27 device pointers) to k_cof_enqueue
 * BY VALUE. A host pointer means nothing to a shader, so on Metal the struct
 * must carry GPU addresses and the kernel must declare its members as
 * `device T*`. Two things are needed for that, and BOTH are required:
 *
 *   mtlDeviceAddress() turns a registered allocation pointer (interior
 *   pointers included) into the GPU address the shader will dereference.
 *
 *   mtlUseResource() makes that allocation resident for the current encoder.
 *   Metal only guarantees residency for resources it can see bound; one
 *   reached through a raw address is invisible to it, and skipping this is
 *   the classic way to get a page fault or silent garbage rather than a
 *   clean error. Call it for every pointer inside the struct, after
 *   mtl_launch_begin and before mtl_launch_end.
 */
uint64_t    mtlDeviceAddress(const void *p);
void        mtlUseResource(const void *p);

/* ---- launch plumbing (used by the template below, not called directly) --- */
/* `nilmask` bit i is set when kernel argument i is a null pointer. Metal
 * requires every DECLARED buffer argument to be bound -- binding nil is not
 * "no argument", it is an unset argument, and the validation layer rejects it
 * (plan 9z-c). So an optional buffer is declared under an MSL function
 * constant instead, and the mask picks the specialisation: the argument does
 * not exist when its constant is false, and Metal asks for no binding. */
mtlError_t  mtl_launch_begin(const char *kernel, mtlStream_t s, unsigned grid,
                            unsigned block, size_t smem, uint32_t nilmask);
void        mtl_bind_buffer(const void *ptr, int index);
void        mtl_bind_bytes(const void *data, size_t sz, int index);
mtlError_t  mtl_launch_end(void);

#ifdef __cplusplus
}   /* extern "C" */

/* Metal binds buffers at indices 0..30; a launch with more arguments than
 * that sends arguments MTL_TAIL_INDEX.. as one struct (see mtl_launch). */
enum { MTL_MAX_BUFFER_ARGS = 31, MTL_TAIL_INDEX = 30, MTL_TAIL_MAX_BYTES = 256 };

/* One kernel argument. Pointers become buffer bindings; everything else is
 * copied inline. The MSL side must declare parameter i as [[buffer(i)]], in
 * the same order as the CUDA kernel's parameter list -- that one convention
 * is what keeps the port of each launch site mechanical. */
/* A struct-of-device-pointers argument, i.e. what CUDA passes by value. The
 * buffer holds GPU addresses; every pointer reached through it must also be
 * made resident, which is what `refs` is for. Passing one of these through
 * mtl_launch does both, so a call site cannot bind the struct and forget the
 * residency -- the failure mode there is garbage, not an error. */
struct mtl_argbuf_t {
    const void *buf;
    const void *const *refs;
    int nrefs;
};

inline void mtl_bind_one(mtl_argbuf_t a, int i)
{
    mtl_bind_buffer(a.buf, i);
    for (int k = 0; k < a.nrefs; k++) mtlUseResource(a.refs[k]);
}

/* The same thing BY VALUE: N bytes of struct (GPU addresses, typically)
 * copied into the command at ENCODE time with setBytes, plus the R pointers
 * that must be made resident. Prefer this to mtl_argbuf_t whenever the struct
 * fits setBytes (4 KB): an mtl_argbuf_t's buffer is read by the GPU at
 * EXECUTION time, so one buffer rewritten for successive launches -- from two
 * host threads, as cofq_t's was under --cof-async -- hands a queued launch the
 * addresses meant for a later one. A value has no such lifetime. The kernel
 * side declares `constant T &x [[buffer(i)]]`, which setBytes feeds directly.
 * Both members travel inside the value, so nothing points at a caller's stack
 * frame once the argument expression has been evaluated. */
template <size_t N, int R>
struct mtl_argbytes_t {
    unsigned char bytes[N];
    const void *refs[R];
};

template <size_t N, int R>
inline void mtl_bind_one(mtl_argbytes_t<N, R> a, int i)
{
    static_assert(N <= 4096, "argument struct too large for setBytes");
    mtl_bind_bytes(a.bytes, N, i);
    for (int k = 0; k < R; k++)
        if (a.refs[k]) mtlUseResource(a.refs[k]);
}

/* A null kernel argument.
 *
 * THIS OVERLOAD IS LOAD-BEARING, and the bug it prevents is vicious. CUDA
 * code passes NULL for optional buffers (k_apply's `dump`, `dbg_cells`,
 * `probe_out`), and in C++ NULL is 0L -- an INTEGER, not a pointer. Without
 * this, the template below takes its non-pointer branch and binds eight bytes
 * of zeros as a small constant buffer, so the kernel's `if (dump)` sees a
 * perfectly good non-nil address and dereferences it. The result is a GPU
 * page fault with no clue as to which argument caused it.
 *
 * The generators rewrite a bare NULL argument to nullptr so that it lands
 * here; this overload is what makes that rewrite mean something. */
inline void mtl_bind_one(std::nullptr_t, int i) { mtl_bind_buffer(nullptr, i); }

/* Which arguments are null, for the specialisation mask above. */
inline bool mtl_arg_is_null(std::nullptr_t) { return true; }
template <class T>
inline bool mtl_arg_is_null(T a)
{
    if constexpr (std::is_pointer<T>::value) return a == nullptr;
    else { (void)a; return false; }
}

template <class T>
inline void mtl_bind_one(T a, int i)
{
    if constexpr (std::is_pointer<T>::value) {
        mtl_bind_buffer((const void *)a, i);
    } else {
        static_assert(std::is_trivially_copyable<T>::value,
                      "kernel arguments must be trivially copyable");
        static_assert(sizeof(T) <= 4096,
                      "kernel argument too large for setBytes; use a buffer");
        /* A bool binds ONE byte, and no kernel in this port takes a bool
         * parameter: a bool here is a comparison or a logical expression
         * reaching an int/uint parameter, whose other three bytes the kernel
         * then reads from whatever follows. CUDA converts at the call site;
         * Metal binds the argument's own width (the 9z-c class). The
         * generators also refuse the obvious textual cases
         * (portlib.pad_launch_defaults), but only the compiler knows the type.
         * Cast to the parameter's type at the launch. */
        static_assert(!std::is_same<typename std::remove_cv<T>::type, bool>::value,
                      "a bool kernel argument binds 1 byte; cast it to the"
                      " kernel parameter's type");
        /* The same class, wider: no kernel parameter in this port is narrower
         * than 4 bytes (checked over every kernel source, 2026-12-13), so a
         * char/short/uint8_t/uint16_t or a narrow enum argument can only be a
         * value that CUDA would have widened at the call site. The int ->
         * int64_t case (9z-c) needs the parameter's own type and is NOT
         * caught here; the launch sites cast explicitly. */
        static_assert(!((std::is_arithmetic<T>::value || std::is_enum<T>::value)
                        && sizeof(T) < 4),
                      "a kernel argument narrower than 4 bytes binds too few"
                      " bytes; cast it to the kernel parameter's type");
        mtl_bind_bytes(&a, sizeof(T), i);
    }
}

/* Templated kernels reach MSL through an explicit [[host_name]] instantiation.
 * The convention is base name, then each template argument, joined by '_',
 * with bools as 0/1: k_td<1,0,0,false> is "k_td_1_0_0_0". */
template <class... A>
inline mtlError_t mtl_launch(const char *kernel, mtlStream_t s, unsigned grid,
                             unsigned block, size_t smem, A... args)
{
    /* The mask has to be known BEFORE the pipeline is set, which is why it is
     * computed here and not discovered while binding: setComputePipelineState
     * happens inside mtl_launch_begin. Runtime value, not compile-time -- a
     * pointer variable that merely happens to be null counts too. */
    /* The mask is a uint32, so `1u << b` is undefined past 31 -- and the
     * failure would be SILENT: a null argument above index 31 would report as
     * bound, Metal would demand a binding for an argument declared under a
     * false constant, and the port would be back to 9z-c's bug with nothing
     * to show for it. The widest kernel here is k_apply at 29 bound
     * arguments; this makes the next one that grows past 32 a compile error
     * instead. */
    static_assert(sizeof...(A) <= 32,
                  "kernel has more arguments than the nil-mask has bits; widen "
                  "nilmask to uint64_t and the constant in the .metal sources");
    if constexpr (sizeof...(A) <= MTL_MAX_BUFFER_ARGS) {
        uint32_t nilmask = 0; int b = 0;
        (..., (nilmask |= (mtl_arg_is_null(args) ? 1u : 0u) << b, ++b));
        mtlError_t e = mtl_launch_begin(kernel, s, grid, block, smem, nilmask);
        if (e != mtlSuccess) return e;
        int i = 0;
        (void)i;
        /* Unary left fold over the comma operator: guaranteed left-to-right, so
         * argument k lands at buffer index k. */
        (..., mtl_bind_one(args, i++));
        return mtl_launch_end();
    } else {
        /* THE TAIL. Metal binds at most 31 buffers (indices 0..30) and has no
         * other slot for a scalar -- setBytes uses a buffer index too. k_apply
         * had exactly 31 parameters and the unified tree gave it a 32nd. So a
         * launch with MORE than 31 arguments sends arguments 30.. together as
         * ONE struct at buffer(30), laid out by C struct rules (each field at
         * its natural alignment, a pointer as an 8-byte GPU address, the total
         * padded to the largest alignment). The device wrapper declares the
         * same struct from the kernel's own parameter list (portlib.tail_struct),
         * so neither side is told the layout by hand.
         *
         * Pointer fields are resolved BEFORE mtl_launch_begin, because
         * mtlDeviceAddress takes g_lock and the bind window holds it; they are
         * made resident INSIDE the window with mtlUseResource, which skips the
         * lock -- the same discipline as mtl_argbuf_t. A pointer reached
         * through a struct that is not made resident reads garbage rather than
         * failing (CLAUDE.md, residency). */
        unsigned char tail[MTL_TAIL_MAX_BYTES];
        size_t off = 0, maxal = 1;
        const void *res[MTL_TAIL_MAX_BYTES / 8];
        int nres = 0, k = 0;
        auto pack = [&](auto a) {
            using T = decltype(a);
            if (k++ < MTL_TAIL_INDEX) return;
            constexpr bool ptr = std::is_pointer<T>::value || std::is_null_pointer<T>::value;
            constexpr size_t al = ptr ? 8 : alignof(T), sz = ptr ? 8 : sizeof(T);
            static_assert(ptr || std::is_trivially_copyable<T>::value,
                          "a tail argument must be a pointer or trivially copyable");
            static_assert(!std::is_same<typename std::remove_cv<T>::type, bool>::value,
                          "a bool kernel argument packs 1 byte; cast it to the"
                          " kernel parameter's type (see mtl_bind_one)");
            static_assert(!((std::is_arithmetic<T>::value || std::is_enum<T>::value)
                            && sizeof(T) < 4),
                          "a kernel argument narrower than 4 bytes packs too few"
                          " bytes (see mtl_bind_one)");
            off = (off + al - 1) & ~(al - 1);
            if (al > maxal) maxal = al;
            if (off + sz > sizeof tail) { off = sizeof tail + 1; return; }
            if constexpr (std::is_pointer<T>::value) {
                const uint64_t addr = a ? mtlDeviceAddress((const void *)a) : 0;
                memcpy(tail + off, &addr, 8);
                if (a) res[nres++] = (const void *)a;
            } else if constexpr (std::is_null_pointer<T>::value) {
                const uint64_t zero = 0; memcpy(tail + off, &zero, 8);
            } else {
                memcpy(tail + off, &a, sz);
            }
            off += sz;
        };
        (pack(args), ...);
        if (off > sizeof tail) return mtlErrorInvalidValue;
        off = (off + maxal - 1) & ~(maxal - 1);
        uint32_t nilmask = 0; int b = 0;
        (..., (b < MTL_TAIL_INDEX ? (nilmask |= (mtl_arg_is_null(args) ? 1u : 0u) << b) : 0u, ++b));
        mtlError_t e = mtl_launch_begin(kernel, s, grid, block, smem, nilmask);
        if (e != mtlSuccess) return e;
        int i = 0;
        (..., (i < MTL_TAIL_INDEX ? mtl_bind_one(args, i) : (void)0, ++i));
        mtl_bind_bytes(tail, off, MTL_TAIL_INDEX);
        for (int r = 0; r < nres; r++) mtlUseResource(res[r]);
        return mtl_launch_end();
    }
}

/* Same, but the kernel name is an expression rather than a token. Needed
 * where a launch sits inside a function templated on the very parameter that
 * selects the instantiation -- cf_run_rounds<L> launching k_cofac<L,M,S> --
 * so the name cannot be formed textually at all. */
#define MTL_LAUNCH_NAMED(kname, grid, block, smem, stream, ...) \
    mtl_launch((kname), (stream), (unsigned)(grid), (unsigned)(block), (size_t)(smem), __VA_ARGS__)

/* k_foo<<<g, b, smem, stream>>>(a, b, c)  ->  MTL_LAUNCH(k_foo, g, b, smem, stream, a, b, c) */
#define MTL_LAUNCH(kern, grid, block, smem, stream, ...) \
    mtl_launch(#kern, (stream), (unsigned)(grid), (unsigned)(block), (size_t)(smem), __VA_ARGS__)

/* CUDA ships a templated cudaMalloc overload so callers can write
 * cudaMalloc(&typed_ptr, n) without a cast, and the ported code relies on it.
 * Mirror it rather than editing every call site. */
template <class T>
inline mtlError_t mtlMalloc(T **p, size_t n) { return mtlMalloc((void **)p, n); }
template <class T>
inline mtlError_t mtlHostAlloc(T **p, size_t n, unsigned f)
{ return mtlHostAlloc((void **)p, n, f); }

/* CUDA's async calls default their stream argument to the legacy default
 * stream, and the ported code relies on that. extern "C" cannot carry default
 * arguments, so mirror them as C++ overloads. */
inline mtlError_t mtlMemsetAsync(void *p, int v, size_t n)
{ return mtlMemsetAsync(p, v, n, 0); }
inline mtlError_t mtlMemcpyAsync(void *dst, const void *src, size_t n, int kind)
{ return mtlMemcpyAsync(dst, src, n, kind, 0); }

/* cudaEventRecord(e) defaults to the legacy default stream. */
/* ---- CUDA's creation flags and stream priorities ------------------------
 *
 * Accepted and ignored, which is what they MEAN here rather than a shortcut.
 * Every mtlStream_t is its own MTLCommandQueue and is already non-blocking
 * with respect to every other one, so cudaStreamNonBlocking describes the
 * only behaviour available. Every mtlEvent_t is a timestamped command-buffer
 * bracket, so there is no timing to disable -- and nothing reads the
 * timestamp of an event created with DisableTiming anyway. Metal publishes no
 * command-queue priority at all, so the range is the single value 0: a caller
 * asking for the lowest priority gets the only one, which is honest, where
 * inventing two distinct numbers would promise an ordering that does not
 * exist.
 *
 * These are inline here rather than renamed away in portlib because the
 * shared orchestration passes the flags through variables in places, and a
 * textual rename cannot follow a variable. */
enum { mtlStreamDefault = 0x0u, mtlStreamNonBlocking = 0x1u };
enum { mtlEventDefault = 0x0u, mtlEventBlockingSync = 0x1u,
       mtlEventDisableTiming = 0x2u };

inline mtlError_t mtlStreamCreateWithFlags(mtlStream_t *s, unsigned flags)
{ (void)flags; return mtlStreamCreate(s); }
inline mtlError_t mtlStreamCreateWithPriority(mtlStream_t *s, unsigned flags,
                                              int priority)
{ (void)flags; (void)priority; return mtlStreamCreate(s); }
inline mtlError_t mtlEventCreateWithFlags(mtlEvent_t *e, unsigned flags)
{ (void)flags; return mtlEventCreate(e); }
inline mtlError_t mtlDeviceGetStreamPriorityRange(int *least, int *greatest)
{ if (least) *least = 0; if (greatest) *greatest = 0; return mtlSuccess; }

/* ---- a kernel as a VALUE -------------------------------------------------
 *
 * CUDA code selects kernels through function pointers -- `auto *k = flag ?
 * k_fill_merged<true> : k_fill_merged<false>; k<<<...>>>`, helpers that
 * RETURN one, cudaFuncSetAttribute(k, ...). Metal launches by name, so the
 * generators turn every kernel template-id used as a value into
 *     mtlKernelName("k_fill_merged", {(long)(true)})
 * built from the ACTUAL template argument values at run time, defaults filled
 * from the kernel's own declaration. That replaces a mangler that knew one
 * non-literal argument (SLABBED) and treated every other identifier as a
 * literal -- `k_apply<PIPE_CELLBITS, ...>` would have mangled to
 * "k_apply_PIPE_CELLBITS_...". A wrong name still fails closed: the launch
 * reports the missing kernel by name.
 *
 * Names are interned: the pointer is stable for the life of the process and
 * the pool is mutex-guarded, so a returned name may be kept, compared,
 * returned from a helper and used from any thread. */
const char *mtlKernelName(const char *base, std::initializer_list<long> args);

enum { mtlFuncAttributeMaxDynamicSharedMemorySize = 8 };
/* CUDA raises a kernel's dynamic shared-memory ceiling ahead of a launch.
 * Metal sets threadgroup memory per DISPATCH, so there is nothing to raise --
 * but there IS something to check: the request must fit Apple's hard 32 KB,
 * which has no opt-in tier. So this is NOT a no-op: it goes through
 * mtlFuncSetMaxThreadgroupMemory, which refuses an oversized request at setup
 * time rather than letting the first launch fail. An attribute this shim does
 * not know is a failure, not a silent success. */
inline mtlError_t mtlFuncSetAttribute(const char *kernel, int attr, int value)
{
    if (attr == mtlFuncAttributeMaxDynamicSharedMemorySize)
        return mtlFuncSetMaxThreadgroupMemory(kernel, value < 0 ? 0 : (size_t)value);
    return mtlErrorInvalidValue;
}

/* A MODEL, not a measurement -- Metal publishes no per-core occupancy. The
 * nearest honest input is the pipeline state's maxTotalThreadsPerThreadgroup,
 * which Metal lowers for a kernel under register pressure; blocks per core is
 * that budget over the block size, bounded by the 32 KB threadgroup budget when
 * the launch asks for shared memory, and never below 1 (a grid of zero blocks
 * would be a silent no-op launch). main sizes the ECM grid, the mixed-width
 * split and the apply path from this, so it is a TUNING input: the value is
 * written to the startup log, and should be measured before being believed. */
mtlError_t mtlOccupancyMaxActiveBlocksPerMultiprocessor(int *nblocks,
        const char *kernel, int block_threads, size_t dyn_smem);

enum { mtlDevAttrMultiProcessorCount = 16, mtlDevAttrMaxGridDimX = 5,
       mtlDevAttrMaxThreadsPerMultiProcessor = 39,
       mtlDevAttrMaxSharedMemoryPerBlockOptin = 97 };
/* The attributes main queries, answered from mtlGetDeviceProperties so there
 * is one source for each number. Threads per multiprocessor is not published
 * by Metal; reported as maxThreadsPerThreadgroup, the same model as above. */
mtlError_t mtlDeviceGetAttribute(int *value, int attr, int dev);
inline mtlError_t mtlEventRecord(mtlEvent_t e) { return mtlEventRecordOn(e, 0); }
inline mtlError_t mtlEventRecord(mtlEvent_t e, mtlStream_t s) { return mtlEventRecordOn(e, s); }

#endif  /* __cplusplus */

/* (mtl_apply_smem used to live here as the one host-side definition of
 * k_apply's threadgroup length. The unified tree has its own, k_apply_smem in
 * bench_kernels.cu, which every launch now uses through the generated host
 * files; a second definition here could only disagree with it.) */

#endif  /* CUDA_SIEVE_METAL_RT_H */
