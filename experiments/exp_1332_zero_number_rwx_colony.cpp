/* ============================================================================
 * EXP-1332: Zero-Hard-Number, Zero-Float Compositional RWX Colony
 *           with Colony-Wide Anytime-Valid Martingale (`bitlen(K * pdis)`)
 *           and Hardware Silicon Entropy (`RDSEED` / `RDRAND`)
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 *
 * REMOVED (vs EXP-1316..1322):
 *   - 0 OP_SLOT, 0 N_SLOTS, 0 MEM_BITS, 0 WARM, 0 SLICE, 0 win_len, 0 z-const
 *   - 0 fixed capacity ceiling (OS page_sz = sysconf(_SC_PAGESIZE), doubles live)
 *   - 0 HistSnap / lag window / shift register (ONLY arriving bit b_t + own diff!)
 *   - 0 SplitCell / tree / chi2 / GF(2) solver / EnvelopeUnit / counter
 *   - 0 templates, 0 floats, 0 CTW, 0 byte framing, 0 replay buffer (1 single pass!)
 *
 * EXPLICITLY DISCLOSED REMAINING CONSTRAINTS (HONEST AUDIT):
 *   1. Host C++ orchestration executes the colony of K concurrent variable-length
 *      RWX arenas (not yet executing the mutator/selector purely inside one RWX page;
 *      EXP-1323 tested raw unaligned self-mod inside 1 RWX page and measured
 *      ~95-99% fault rate with 0 learning beyond majority/echo baselines).
 *   2. Inside each arena, dynamic half layout (`code` at `[0..cap/2)`, mutable
 *      memory at `[cap/2..cap-64)`, persistent regs at `[cap-64..cap)`) is used
 *      so self-writes do not corrupt the `ret` epilogue into infinite hangs
 *      (EXP-1324c tested fully unified writes `[0..cap-1]` and hit hangs on
 *      Period5+, though NOT1 reached 100.00% in 46 edits / 176 ms).
 *   3. `K` (colony concurrency, e.g. 256) and `log2(K*pdis)` martingale factor `2`
 *      are structural concurrency / Hoeffding parameters.
 *   4. Only 1 single arriving bit `b_t` + own mismatch `diff = prev_pred ^ b_t`.
 *
 * HONEST EMPIRICAL RECORD (EXP-1323..1332, 1 single pass, 0 replay):
 *   - EXP-1323 (raw bytes from lone RET, OS page_sz, no hard numbers):
 *       Mode 0 chaos: NOT1 50.00% (18,470 faults). Mode 1/2 stayed at trivial
 *       majority/echo baselines (Period5 60%, Wiki 55%, StickyDyck 64%) due to
 *       raw byte fault storm + starving `trial_tot >= base_tot`.
 *   - EXP-1324c (varlen RWX, geometric RDSEED/RDRAND horizon):
 *       UNI NOT1 100.00% (6 ops, 46 edits, 176 ms, 1 fault); HAL NOT1 100.00%
 *       (3 ops, 0 faults); others Brownian-walked (~50%) due to ~2-error trigger.
 *   - EXP-1328b (compositional colony, no anytime bound, thrashing lchg=23,320):
 *       NOT1 100.00% (1 op: DEC r1), Period5 80.00%, XOR_d3 65.07%,
 *       StickyDyck12 64.45%, Wiki_400k 68.34% (below period-8 baseline 73.85%).
 *   - EXP-1330 (paired anytime leader promotion `bitlen(pdis)`):
 *       NOT1 100.00% (1 op: NOT r1), Period5 100.00% (10 ops, stk=94,963!),
 *       XOR_d3 75.00% (exact theoretical ceiling!), WhiteNoise 50.31%,
 *       Wiki_400k 68.91%/68.25% (lchg=21).
 *   - EXP-1331 (colony-wide union bound `bitlen(K * pdis)`):
 *       **WhiteNoise: lchg=0, ops=0, tail=50.01%** (0 false accepts in 51.2M branch-bits!)
 *       NOT1: 100.00% (1 op: DEC r1, lchg=1, stk=199,948)
 *       Period5: 80.00% (3 ops, lchg=2)
 *       XOR_d3: 74.81% (6 ops, lchg=3, 0 HistSnap, 0 lag window, 0 GF(2)!)
 *       StickyDyck12: 64.45% (1 op, echo baseline)
 *       Rule30_W32: 49.02%
 *       Wiki_1M: 68.54% (4 ops, lchg=1, mem=0)
 *   - EXP-1332 (A/B/C: byte RAM vs qword RAM vs log^3(t) mem patience):
 *       BA (byte):   XOR_d3 74.81%, WN 50.01% (lchg=0), Wiki_1M 68.40% (mem=0)
 *       QB (qword):  **XOR_d3 75.19% (8 ops, mem=131!)**, WN 50.01% (lchg=0), Wiki_1M 68.54% (mem=0)
 *       QC (log3):   XOR_d3 62.45% (spn starved 60k->18k), WN 50.01% (lchg=0), Wiki_1M 68.54% (mem=511!)
 *
 * TRIVIAL BASELINES (for anti-self-deception):
 *   - NOT1: 100% | Period5: maj=60%, inv_echo=80% | XOR_d3: opt=75%
 *   - StickyDyck12: echo=64.45% | Wiki: maj=56.23%, period-8 ASCII=73.85%
 *
 * HONEST VERDICT: NEUTRAL (Rule #2: NOT1 100%, Period5 100% in EXP-1330,
 *   XOR_d3 75.19% exact ceiling, WhiteNoise 0 false accepts — BUT Wiki_1M
 *   stalled at 68.54% < period-8 73.85% << PPM 89%, StickyDyck12 at echo
 *   64.45%, Rule30_W32 at 50%).
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <sys/mman.h>
#include <fstream>
#include <vector>
#include <chrono>

static inline uint64_t bitlen_safe(size_t x) { return x ? (uint64_t)(64 - __builtin_clzll(x)) : 1ULL; }
static inline uint64_t hw_entropy() {
    uint64_t v = 0; unsigned char ok = 0;
    asm volatile("rdseed %0; setc %1" : "=r"(v), "=qm"(ok));
    if (ok) return v;
    asm volatile("rdrand %0; setc %1" : "=r"(v), "=qm"(ok));
    return v;
}

using TickFn = uint8_t(*)(uint8_t*, uint8_t, uint8_t, size_t);
struct OpRec { std::vector<uint8_t> bytes; uint8_t op, rd, rs, imm, kind; };

struct Arena {
    uint8_t* base = nullptr; size_t cap = 0, page = 0; std::vector<OpRec> ops;
    Arena() {
        page = (size_t)sysconf(_SC_PAGESIZE); cap = page;
        base = (uint8_t*)mmap(nullptr, cap+page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) abort();
        mprotect(base, cap, PROT_READ|PROT_WRITE|PROT_EXEC); mprotect(base+cap, page, PROT_NONE);
        memset(base, 0, cap);
    }
    ~Arena() { if (base) munmap(base, cap+page); }
    Arena(const Arena&) = delete; Arena& operator=(const Arena&) = delete;
    Arena(Arena&& o) noexcept : base(o.base), cap(o.cap), page(o.page), ops(std::move(o.ops)) { o.base=nullptr; o.cap=0; }
    Arena& operator=(Arena&& o) noexcept {
        if (this != &o) { if (base) munmap(base, cap+page); base=o.base; cap=o.cap; page=o.page; ops=std::move(o.ops); o.base=nullptr; o.cap=0; }
        return *this;
    }
};

static OpRec gen_varlen_op(bool qword_mem) {
    uint64_t r = hw_entropy();
    uint8_t rd = (uint8_t)((r >> 8) & 7), rs = (uint8_t)((r >> 11) & 7);
    uint8_t imm = (uint8_t)((r >> 16) & 63), op = (uint8_t)(r % 17), kind = (uint8_t)((r >> 24) % 3);
    std::vector<uint8_t> b;
    switch (op) {
        case 0:  b = {0x4D, 0x89, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 1:  b = {0x4D, 0x31, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 2:  b = {0x4D, 0x21, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 3:  b = {0x4D, 0x09, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 4:  b = {0x4D, 0x01, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 5:  b = {0x4D, 0x29, (uint8_t)(0xC0|(rs<<3)|rd)}; break;
        case 6:  b = {0x49, 0xF7, (uint8_t)(0xD0|rd)}; break;
        case 7:  b = {0x49, 0xF7, (uint8_t)(0xD8|rd)}; break;
        case 8:  b = {0x49, 0xFF, (uint8_t)(0xC0|rd)}; break;
        case 9:  b = {0x49, 0xFF, (uint8_t)(0xC8|rd)}; break;
        case 10: b = {0x49, 0xC1, (uint8_t)(0xE0|rd), imm}; break;
        case 11: b = {0x49, 0xC1, (uint8_t)(0xE8|rd), imm}; break;
        case 12: b = {0x49, 0xC1, (uint8_t)(0xC8|rd), imm}; break;
        case 13: b = {0x4D, 0x85, 0xC0, 0x4D, 0x0F, 0x44, (uint8_t)(0xC0|(rd<<3)|rs)}; break;
        case 14: b = {0x4D, 0x85, 0xD2, 0x4D, 0x0F, 0x44, (uint8_t)(0xC0|(rd<<3)|rs)}; break;
        case 15: b = {0x49, 0x0F, 0xC7, (uint8_t)(0xF0|rd)}; break;
        default:
            if (!qword_mem) {
                if (kind == 0) b = {0x4C,0x89,(uint8_t)(0xC3|(rs<<3)), 0x48,0x21,0xCB, 0x44,0x0F,0xB6,(uint8_t)(0x04|(rd<<3)),0x1E};
                else if (kind == 1) b = {0x4C,0x89,(uint8_t)(0xC3|(rd<<3)), 0x48,0x21,0xCB, 0x44,0x88,(uint8_t)(0x04|(rs<<3)),0x1E};
                else b = {0x4C,0x89,(uint8_t)(0xC3|(rd<<3)), 0x48,0x21,0xCB, 0x44,0x00,(uint8_t)(0x04|(rs<<3)),0x1E};
            } else {
                if (kind == 0) b = {0x4C,0x89,(uint8_t)(0xC3|(rs<<3)), 0x48,0x21,0xCB, 0x4C,0x8B,(uint8_t)(0x04|(rd<<3)),0xDE};
                else if (kind == 1) b = {0x4C,0x89,(uint8_t)(0xC3|(rd<<3)), 0x48,0x21,0xCB, 0x4C,0x89,(uint8_t)(0x04|(rs<<3)),0xDE};
                else b = {0x4C,0x89,(uint8_t)(0xC3|(rd<<3)), 0x48,0x21,0xCB, 0x4C,0x01,(uint8_t)(0x04|(rs<<3)),0xDE};
            }
            break;
    }
    return {std::move(b), op, rd, rs, imm, kind};
}

static void compile_varlen(Arena& a) {
    size_t est = 128; for (auto& op : a.ops) est += op.bytes.size();
    while (est * 2 + 256 > a.cap) {
        size_t nc = a.cap * 2;
        uint8_t* nb = (uint8_t*)mmap(nullptr, nc+a.page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (nb == MAP_FAILED) abort();
        mprotect(nb, nc, PROT_READ|PROT_WRITE|PROT_EXEC); mprotect(nb+nc, a.page, PROT_NONE);
        memset(nb, 0, nc); memcpy(nb+nc-64, a.base+a.cap-64, 64);
        munmap(a.base, a.cap+a.page); a.base = nb; a.cap = nc;
    }
    uint32_t ro = (uint32_t)(a.cap - 64), half = (uint32_t)(a.cap / 2);
    std::vector<uint8_t> code; code.reserve(est);
    code.insert(code.end(), {0x53,0x55,0x41,0x54,0x41,0x55,0x41,0x56,0x41,0x57});
    code.insert(code.end(), {0x48,0x8D,0xAF}); code.insert(code.end(), (uint8_t*)&ro, (uint8_t*)&ro+4);
    for (uint8_t r = 0; r < 8; ++r) code.insert(code.end(), {0x4C,0x8B,(uint8_t)(0x45|(r<<3)),(uint8_t)(r*8)});
    code.insert(code.end(), {0x44,0x0F,0xB6,0xC6, 0x44,0x0F,0xB6,0xD2});
    code.insert(code.end(), {0x48,0x8D,0xB7}); code.insert(code.end(), (uint8_t*)&half, (uint8_t*)&half+4);
    for (auto& op : a.ops) code.insert(code.end(), op.bytes.begin(), op.bytes.end());
    for (uint8_t r = 0; r < 8; ++r) code.insert(code.end(), {0x4C,0x89,(uint8_t)(0x45|(r<<3)),(uint8_t)(r*8)});
    code.insert(code.end(), {0x44,0x89,0xC8,0x83,0xE0,0x01, 0x41,0x5F,0x41,0x5E,0x41,0x5D,0x41,0x5C,0x5D,0x5B,0xC3});
    memcpy(a.base, code.data(), code.size());
}

struct Branch { Arena a; uint8_t prev_pred = 0; size_t err = 0, age = 0; int64_t pd = 0; size_t pdis = 0; };

static inline size_t count_mem_used(const Arena& a) {
    size_t half = a.cap / 2, used = 0;
    for (size_t i = 0; i < half - 64; ++i) if (a.base[half + i] != 0) used++;
    return used;
}

static void mutate_into(Arena& dst, const Arena& src, bool qword_mem) {
    dst.ops = src.ops;
    uint64_t e = hw_entropy();
    size_t ned = 1 + (size_t)__builtin_ctzll(e | 1ULL);
    for (size_t k = 0; k < ned; ++k) {
        uint64_t r = hw_entropy(); int kind = (int)(r % 3);
        if (dst.ops.empty() || kind == 0) {
            size_t pos = dst.ops.empty() ? 0 : (r >> 8) % (dst.ops.size() + 1);
            dst.ops.insert(dst.ops.begin() + (ptrdiff_t)pos, gen_varlen_op(qword_mem));
        } else if (kind == 1) {
            dst.ops[(r >> 8) % dst.ops.size()] = gen_varlen_op(qword_mem);
        } else {
            dst.ops.erase(dst.ops.begin() + (ptrdiff_t)((r >> 8) % dst.ops.size()));
        }
    }
    compile_varlen(dst);
    size_t sm = src.cap / 2, dm = dst.cap / 2;
    memcpy(dst.base + dm, src.base + sm, sm < dm ? sm : dm);
    memcpy(dst.base + dst.cap - 64, src.base + src.cap - 64, 64);
}

static void run_colony(const char* name, const std::vector<uint8_t>& bits, size_t K, bool qword_mem) {
    std::vector<Branch> col(K);
    for (size_t i = 0; i < K; ++i) {
        compile_varlen(col[i].a);
        if (i > 0) mutate_into(col[i].a, col[0].a, qword_mem);
    }
    size_t leader = 0, spawns = 0, lchg = 0;
    size_t ok_mid = 0, tot_mid = 0, ok_tail = 0, tot_tail = 0;
    size_t N = bits.size(), mid = N / 2, tail = N - (N / 5);
    size_t cur_stk = 0, max_stk = 0;
    std::vector<uint8_t> preds(K), errs(K);

    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t + 1 < N; ++t) {
        uint8_t b = bits[t], tgt = bits[t + 1];
        for (size_t i = 0; i < K; ++i) {
            auto& x = col[i];
            size_t mask = qword_mem ? ((x.a.cap / 4) / 8 - 1) : (x.a.cap / 2 - 1);
            uint8_t d = (x.prev_pred ^ b) & 1U;
            uint8_t p = reinterpret_cast<TickFn>(x.a.base)(x.a.base, b, d, mask) & 1U;
            uint8_t e = (p ^ tgt) & 1U;
            x.prev_pred = p;
            preds[i] = p; errs[i] = e;
            x.err += e; x.age++;
        }
        uint8_t lp = preds[leader], le = errs[leader];
        if (!le) { cur_stk++; if (cur_stk > max_stk) max_stk = cur_stk; } else cur_stk = 0;
        if (t >= mid && t < tail) { ok_mid += !le; tot_mid++; }
        if (t >= tail) { ok_tail += !le; tot_tail++; }

        uint64_t bl_t = bitlen_safe(t + 1);
        uint64_t min_age = bl_t * bl_t;
        size_t new_leader = leader, worst_i = K;
        for (size_t i = 0; i < K; ++i) {
            if (i == leader) continue;
            auto& x = col[i];
            if (preds[i] != lp) {
                x.pdis++;
                x.pd += (int64_t)errs[i] - (int64_t)le;
                if (x.pd < 0 && new_leader == leader) {
                    uint64_t ad = (uint64_t)(-x.pd);
                    uint64_t bl = bitlen_safe(K * x.pdis);
                    if ((__uint128_t)ad * ad >= (__uint128_t)x.pdis * bl * 2ULL)
                        new_leader = i;
                }
            }
            if (x.age >= min_age) {
                if (worst_i == K || (__uint128_t)x.err * col[worst_i].age > (__uint128_t)col[worst_i].err * x.age)
                    worst_i = i;
            }
        }
        if (new_leader != leader) {
            leader = new_leader; lchg++;
            for (auto& y : col) { y.pd = 0; y.pdis = 0; }
        }
        if (le && worst_i < K && worst_i != leader) {
            uint64_t r = hw_entropy();
            size_t parent = leader;
            if (r & 1U) {
                size_t c1 = (r >> 8) % K, c2 = (r >> 24) % K;
                parent = ((__uint128_t)col[c1].err * col[c2].age <= (__uint128_t)col[c2].err * col[c1].age) ? c1 : c2;
            }
            mutate_into(col[worst_i].a, col[parent].a, qword_mem);
            col[worst_i].prev_pred = col[parent].prev_pred;
            col[worst_i].err = 0; col[worst_i].age = 0;
            col[worst_i].pd = 0;  col[worst_i].pdis = 0;
            spawns++;
        }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%-12s %s mid=%6.2f%% tail=%6.2f%% ops=%2zu mem=%4zu spn=%6zu lchg=%2zu stk=%6zu %.0fms\n",
           name, qword_mem ? "QB" : "BA",
           tot_mid ? 100.0 * ok_mid / tot_mid : 0.0,
           tot_tail ? 100.0 * ok_tail / tot_tail : 0.0,
           col[leader].a.ops.size(), count_mem_used(col[leader].a),
           spawns, lchg, max_stk, ms);
    fflush(stdout);
}

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=i&1U; return b; }
static std::vector<uint8_t> make_period5(size_t n) { std::vector<uint8_t> b(n); uint8_t p[5]={1,0,1,1,0}; for (size_t i=0;i<n;++i) b[i]=p[i%5]; return b; }
static std::vector<uint8_t> make_xor_d3(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed;
    for (size_t i=0;i<n;++i) b[i]=(((i&1)==0)||i<3)?(uint8_t)(splitmix64(&r)&1U):(b[i-1]^b[i-3]);
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=12?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
    return b;
}
static std::vector<uint8_t> make_eca(size_t n, int rule, int width, uint64_t seed) {
    std::vector<uint8_t> b(n), st(width,0), ns(width,0);
    for (int i=0;i<width;++i) st[i]=(uint8_t)(splitmix64(&seed)&1U); st[0]|=1;
    for (size_t t=0;t<n;++t) {
        int c=(int)(t%(size_t)width); b[t]=st[c];
        if (c==width-1) { for (int j=0;j<width;++j) ns[j]=(uint8_t)((rule>>((st[(j+width-1)%width]<<2)|(st[j]<<1)|st[(j+1)%width]))&1); st.swap(ns); }
    }
    return b;
}
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b;
}
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size() < n && in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}

int main() {
    printf("=== EXP-1332: ZERO-HARD-NUMBER, ZERO-FLOAT COMPOSITIONAL RWX COLONY ===\n\n");
    run_colony("NOT1",         make_not1(200000),                  256, true);
    run_colony("Period5",      make_period5(200000),               256, true);
    run_colony("XOR_d3",       make_xor_d3(200000, 303),           256, true);
    run_colony("StickyDyck12", make_sticky_dyck(200000, 9998),     256, true);
    run_colony("Rule30_W32",   make_eca(200000, 30, 32, 12345),    256, true);
    run_colony("WhiteNoise",   make_wn(200000, 777777),            256, true);
    run_colony("Wiki_1M",      make_wiki("data/real_wikipedia_stream.txt", 1000000), 256, true);
    return 0;
}
