# Word-exact emulation of the mz_mul<2> instruction sequence, to check the
# derivation before the GPU does.  M = 2^32.
import random
M = 1 << 32
def lo(x): return x & 0xffffffff
def hi(x): return (x >> 32) & 0xffffffff

def mz_mul2(a, b, n, n0inv):
    a0, a1 = a[0], a[1]
    n0, n1 = n[0], n[1]
    # first block
    e0, e1 = lo(a0*b[0]), hi(a0*b[0])
    o0, o1 = lo(a1*b[0]), hi(a1*b[0])
    # first reduce
    m = lo(e0 * n0inv)
    t = o0 + lo(m*n1);            o0 = lo(t); c = t >> 32
    t = o1 + hi(m*n1) + c;        o1 = lo(t); c = t >> 32
    h = c
    t = e0 + lo(m*n0);            e0 = lo(t); c = t >> 32
    t = e1 + hi(m*n0) + c;        e1 = lo(t); c = t >> 32
    t = o1 + c;                   o1 = lo(t); c = t >> 32
    h = lo(h + c)
    assert e0 == 0
    for i in (1,):
        x = b[i]
        t = o0 + e1;              E0 = lo(t); c = t >> 32
        t = o1 + lo(a1*x) + c;    O0 = lo(t); c = t >> 32
        t = h  + hi(a1*x) + c;    O1 = lo(t); c = t >> 32
        H = c
        t = E0 + lo(a0*x);        E0 = lo(t); c = t >> 32
        t = 0  + hi(a0*x) + c;    E1 = lo(t); c = t >> 32
        t = O1 + c;               O1 = lo(t); c = t >> 32
        H = lo(H + c)
        m = lo(E0 * n0inv)
        t = O0 + lo(m*n1);        O0 = lo(t); c = t >> 32
        t = O1 + hi(m*n1) + c;    O1 = lo(t); c = t >> 32
        H = lo(H + c)
        t = E0 + lo(m*n0);        E0 = lo(t); c = t >> 32
        t = E1 + hi(m*n0) + c;    E1 = lo(t); c = t >> 32
        t = O1 + c;               O1 = lo(t); c = t >> 32
        H = lo(H + c)
        assert E0 == 0
        e1, o0, o1, h = E1, O0, O1, H
    t = o0 + e1;                  t0 = lo(t); c = t >> 32
    t = o1 + c;                   t1 = lo(t); c = t >> 32
    t = h + c;                    t2 = lo(t); c = t >> 32
    assert c == 0 and t2 <= 1, (t2, c)
    # conditional subtract
    v = t0 + t1*M + t2*M*M
    nn = n[0] + n[1]*M
    return (v - nn) if v >= nn else v

random.seed(7)
bad = 0; tried = 0
sizes = [10, 31, 32, 33, 50, 62, 63, 64]
for bits in sizes:
    for trial in range(40000):
        if trial % 4 == 0:            # near the top of the range
            n = (1 << bits) - 1 - 2*random.randrange(1 << min(10, bits-2))
        else:
            n = random.getrandbits(bits) | (1 << (bits-1))
        n |= 1
        if n < 3: continue
        inv = pow(-n, -1, M)
        nw = (n & 0xffffffff, (n >> 32) & 0xffffffff)
        cands = [0, 1, 2, n-1, n-2, random.randrange(n)]
        A = random.choice(cands); B = random.choice(cands)
        aw = (A & 0xffffffff, (A >> 32) & 0xffffffff)
        bw = (B & 0xffffffff, (B >> 32) & 0xffffffff)
        got = mz_mul2(aw, bw, nw, inv)
        want = (A * B * pow(M*M, -1, n)) % n
        tried += 1
        if got != want:
            bad += 1
            if bad < 4: print("MISMATCH n=%d a=%d b=%d got=%d want=%d" % (n, A, B, got, want))
print("%d products, %d mismatches" % (tried, bad))

# ---- structured words: where a carry chains through a whole accumulator ----
import itertools
W = [0xffffffff, 0xfffffffe, 1, 0, 0x7fffffff, 0x80000000]
ns = sorted({(b << 32 | a) | 1 for a, b in itertools.product(W, repeat=2)} - {1})
ops = [b << 32 | a for a, b in itertools.product(W, repeat=2)]
sbad = stried = 0
random.seed(11)
for n in ns:
    if n < 3: continue
    inv = pow(-n, -1, M)
    nw = (n & 0xffffffff, n >> 32)
    cand = [x % n for x in ops] + [0, 1, 2, n - 1, n - 2] + [random.randrange(n) for _ in range(4)]
    for A in cand:
        for B in cand:
            got = mz_mul2((A & 0xffffffff, A >> 32), (B & 0xffffffff, B >> 32), nw, inv)
            want = (A * B * pow(M * M, -1, n)) % n
            stried += 1
            if got != want:
                sbad += 1
                if sbad < 4: print("MISMATCH n=%x a=%x b=%x" % (n, A, B))
print("structured: %d products over %d moduli, %d mismatches" % (stried, len(ns), sbad))
print("TOTAL %d products, %d mismatches" % (tried + stried, bad + sbad))
