/* psocheck: build a compute pipeline for EVERY kernel in a metallib.
 *
 * Why a gate: a kernel instance that no gate launches can fail to build a
 * pipeline (static threadgroup memory over the device ceiling, a function-
 * constant mistake, a register-starved instance) and nothing notices until a
 * production path reaches it -- k_fill_l1/l2 were 1 KB over the ceiling for
 * exactly that long (Phase 8). The cofactoriser's stage-2 baby table now sits
 * at EXACTLY 32,768 B for k_cofac_ecm<4,1>, so one more word anywhere would
 * be this failure. Every kernel is built twice, with every optional argument
 * bound (function constant 0 all ones) and with none bound (0): production
 * uses both, and they are different functions.
 *
 * Checks, per kernel and variant: the pipeline builds; SIMD width is 32 (the
 * port's warp assumption); static threadgroup memory fits the device; the
 * pipeline admits at least PSO_MIN_THREADS (256, this build's --threads
 * default and COFAC_THREADS_MAX) threads per threadgroup.
 *
 * Usage: psocheck LIB.metallib [--list] [--only SUBSTR]. Exit 1 on any
 * failure. A library
 * with no kernels at all is a failure too, so a wrong path cannot pass. */
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

#ifndef PSO_MIN_THREADS
#define PSO_MIN_THREADS 256u
#endif

static int build(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *nm, uint32_t mask,
                 const char *variant, int list)
{
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:nm];
    if (f && f.functionConstantsDictionary.count) {
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&mask type:MTLDataTypeUInt atIndex:0];
        f = [lib newFunctionWithName:nm constantValues:cv error:&err];
    } else if (mask == 0) {
        return 0;               /* no optional arguments: one variant only */
    }
    const char *n = nm.UTF8String;
    if (!f) {
        printf("FAIL %-28s %-5s cannot specialise: %s\n", n, variant,
               err ? err.localizedDescription.UTF8String : "?");
        return 1;
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) {
        printf("FAIL %-28s %-5s no pipeline: %s\n", n, variant,
               err ? err.localizedDescription.UTF8String : "?");
        return 1;
    }
    int bad = 0;
    if (p.threadExecutionWidth != 32) {
        printf("FAIL %-28s %-5s SIMD width %lu, not 32\n", n, variant,
               (unsigned long)p.threadExecutionWidth);
        bad = 1;
    }
    if (p.staticThreadgroupMemoryLength > dev.maxThreadgroupMemoryLength) {
        printf("FAIL %-28s %-5s static threadgroup memory %lu B > %lu B\n", n, variant,
               (unsigned long)p.staticThreadgroupMemoryLength,
               (unsigned long)dev.maxThreadgroupMemoryLength);
        bad = 1;
    }
    if (p.maxTotalThreadsPerThreadgroup < PSO_MIN_THREADS) {
        printf("FAIL %-28s %-5s admits %lu threads per threadgroup, below %u\n", n, variant,
               (unsigned long)p.maxTotalThreadsPerThreadgroup, PSO_MIN_THREADS);
        bad = 1;
    }
    if (list || bad)
        printf("%s %-28s %-5s maxThreads %4lu  staticTG %6lu\n", bad ? "    " : "ok  ", n,
               variant, (unsigned long)p.maxTotalThreadsPerThreadgroup,
               (unsigned long)p.staticThreadgroupMemoryLength);
    return bad;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: psocheck LIB.metallib [--list] [--only SUBSTR]\n"); return 2; }
        int list = 0;
        const char *only = NULL;          /* --only SUBSTR: kernels whose name contains it */
        for (int a = 2; a < argc; a++) {
            if (!strcmp(argv[a], "--list")) list = 1;
            else if (!strcmp(argv[a], "--only") && a + 1 < argc) only = argv[++a];
            else { fprintf(stderr, "psocheck: unknown argument %s\n", argv[a]); return 2; }
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "psocheck: no Metal device\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        if (!lib) {
            fprintf(stderr, "psocheck: %s: %s\n", argv[1], err.localizedDescription.UTF8String);
            return 1;
        }
        NSArray<NSString *> *names = [lib.functionNames sortedArrayUsingSelector:@selector(compare:)];
        int nk = 0, nv = 0, bad = 0;
        for (NSString *nm in names) {
            id<MTLFunction> probe = [lib newFunctionWithName:nm];
            if (!probe || probe.functionType != MTLFunctionTypeKernel) continue;
            if (only && !strstr(nm.UTF8String, only)) continue;
            nk++;
            const int opt = probe.functionConstantsDictionary.count != 0;
            bad += build(dev, lib, nm, 0xffffffffu, "all", list);
            nv++;
            if (opt) { bad += build(dev, lib, nm, 0u, "none", list); nv++; }
        }
        if (!nk) { printf("FAIL no kernels in %s\n", argv[1]); return 1; }
        printf("psocheck: %d kernels, %d pipeline variants on %s; %d failure(s)\n",
               nk, nv, dev.name.UTF8String, bad);
        printf("PSO GATE: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
}
