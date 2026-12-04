/* SASS instructions per mz_mul<L> product, the way cofac_arith.cuh's header
 * quotes them: a dependent chain of NMUL products, counted against a chain of
 * one, so the prologue and epilogue cancel.
 *
 *   nvcc -arch=sm_90 -O3 -cubin -DL_WIDTH=2 -DNMUL=9 -o a.cubin sasscount.cu
 *   cuobjdump -sass a.cubin | grep -c 0x0000
 */
#include <stdint.h>
#include "cofac_arith.cuh"

#ifndef L_WIDTH
#define L_WIDTH 2
#endif
#ifndef NMUL
#define NMUL 9
#endif

__global__ void k_chain(const mz<L_WIDTH> *in, mz<L_WIDTH> *out)
{
    mz<L_WIDTH> a = in[0], b = in[1], n = in[2], r;
    const uint32_t ni = mz_n0inv(n.v[0]);
    #pragma unroll
    for (int i = 0; i < NMUL; i++) { mz_mul<L_WIDTH>(&r, &a, &b, &n, ni); a = r; }
    out[0] = a;
}
