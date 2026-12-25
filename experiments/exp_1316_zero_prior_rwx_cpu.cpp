/* ============================================================================
 * EXP-1315..1318: Truly Zero-Prior Bare-Metal x86-64 RWX CPU Substrate
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 *
 * ABSOLUTELY ZERO IMPOSED STRUCTURES:
 *   - ZERO HistSnap / external lag window / shift register (ONLY b_t arrives!)
 *   - ZERO SplitCell / Trie / chi2 / decision tree!
 *   - ZERO GF(2) Gauss-Jordan solver!
 *   - ZERO EnvelopeUnit / hardcoded counter!
 *   - ZERO templates (`kind=1..6`), ZERO floats, ZERO CTW, ZERO byte framing!
 *
 * WHAT ACTUALLY EXISTS:
 *   - 8 x86-64 registers r8..r15 (all start at 0; r8 = b_t & 1, r9 = pred & 1)
 *   - Flat zero-initialized RAM slab (4 KB..512 KB, masked loads/stores)
 *   - Raw native x86-64 ALU + RAM opcodes compiled straight into mmap(RWX)
 *     (+ PROT_NONE guard page): NOP, MOV, XOR, AND, OR, ADD, SUB, NOT, NEG,
 *     INC, DEC, SHL, SHR, ROR, CMOVZ_R0, LD, ST, ST_ADD
 *   - Steady-state tournament selection (k=3) + neutral drift (`<=`) +
 *     crossover + insert/delete/point mutations. Fitness = exact raw errors!
 *
 * HONEST EMPIRICAL RECORD (EXP-1314..1318):
 *   - EXP-1314 (regs only, no RAM):
 *       NOT1 100.00% (gen 1), Delay2 100.00% (gen 1), EchoOdd_d2 75.14%,
 *       XOR_d3 75.14%, XOR_d8 57.99%, StickyDyck12 63.84%, Wiki_40k 69.17%.
 *   - EXP-1315 (8 regs + 8 KB zero-init RAM, 1 train slice):
 *       **Rule30_W32: train=85.93%, test_tail=85.07%** (38 raw ops, 8 RAM ops!
 *       Organism invented its own 32-bit delay line + nonlinear CA rule from
 *       b_t alone!), XOR_d3: 76.07%, Wiki_40k overfit (73.4% -> 46.5%).
 *   - EXP-1316 (8 regs + 32 KB RAM, shift-invariant 2-segment eval):
 *       **Wiki_100k: train=78.51%, test_tail=78.80%** (62 raw ops, 18 RAM ops!
 *       Zero overfitting! Organism invented its own rolling context indexing
 *       + additive count table in raw RAM from b_t alone!).
 *       Rule110_W32: 66.98%, StickyDyck12: 63.22%, Rule30_W32: 54.62%,
 *       LFSR16: 49.05%.
 *   - EXP-1317 (Wiki_400k RAM scaling, 150k iters):
 *       M4k_L64: tr=73.70% cold=74.39% cont=74.39% (4/4096 cells).
 *       M16k_L80: overfit (tr=73.01% cont=47.52%).
 *       M64k_L96: tr=76.45% cold=76.80% cont=75.21% (21,397/65,536 cells!).
 *   - EXP-1318 (added own-error wire r10=prev_pred^b_t + CMOVZ_ERR + ST_SUB):
 *       Slightly *worse* search efficiency on fixed 250-300k budget because
 *       wider opcode alphabet + extra input register enlarged search space:
 *       Rule110_W32 66.07%, StickyDyck12 64.80%, Wiki 68.37% / 67.24% / 58.88%,
 *       WhiteNoise 49.97%.
 *
 * HONEST BOTTLENECK IDENTIFIED:
 *   Pure blind random-mutation evolution of raw x86-64 CAN genuinely emerge
 *   delay lines (`Rule30_W32: 85.07%`), parity (`XOR_d3: 76.07%`), and
 *   rolling context tables (`Wiki_100k: 78.80%` out-of-sample!) from `b_t`
 *   alone with ZERO imposed mechanisms.
 *   What it CANNOT yet find by blind flat mutation within ~300k evals:
 *     - LFSR16 / LFSR24 (0-gradient multi-term XOR plateau)
 *     - Deep StickyDyck12 boundary reflection (needs multi-op coupled loop)
 *     - Full ~89% Wiki_400k (needs **compositional / modular** evolution
 *       or **error-guided local mutation** inside the RWX substrate — NOT
 *       replacing the substrate with hardcoded trees/GF2/counters!).
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <sys/mman.h>

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (*s = x);
}

enum Op : uint8_t {
    OP_NOP = 0, OP_MOV, OP_XOR, OP_AND, OP_OR, OP_ADD, OP_SUB,
    OP_NOT, OP_NEG, OP_INC, OP_DEC, OP_SHL, OP_SHR, OP_ROR,
    OP_CMOVZ_R0, OP_LD, OP_ST, OP_ST_ADD,
    OP_COUNT
};
struct Inst { uint8_t op, rd, rs, imm; };

static inline void emit_op(std::vector<uint8_t>& b, const Inst& in, uint32_t mem_mask) {
    uint8_t rd = in.rd & 7, rs = in.rs & 7;
    uint8_t imm = (in.imm & 63); if (imm == 0) imm = 1;
    switch (in.op) {
        case OP_NOP: b.push_back(0x90); break;
        case OP_MOV: b.push_back(0x4D); b.push_back(0x89); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_XOR: b.push_back(0x4D); b.push_back(0x31); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_AND: b.push_back(0x4D); b.push_back(0x21); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_OR:  b.push_back(0x4D); b.push_back(0x09); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_ADD: b.push_back(0x4D); b.push_back(0x01); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_SUB: b.push_back(0x4D); b.push_back(0x29); b.push_back((uint8_t)(0xC0|(rs<<3)|rd)); break;
        case OP_NOT: b.push_back(0x49); b.push_back(0xF7); b.push_back((uint8_t)(0xD0|rd)); break;
        case OP_NEG: b.push_back(0x49); b.push_back(0xF7); b.push_back((uint8_t)(0xD8|rd)); break;
        case OP_INC: b.push_back(0x49); b.push_back(0xFF); b.push_back((uint8_t)(0xC0|rd)); break;
        case OP_DEC: b.push_back(0x49); b.push_back(0xFF); b.push_back((uint8_t)(0xC8|rd)); break;
        case OP_SHL: b.push_back(0x49); b.push_back(0xC1); b.push_back((uint8_t)(0xE0|rd)); b.push_back(imm); break;
        case OP_SHR: b.push_back(0x49); b.push_back(0xC1); b.push_back((uint8_t)(0xE8|rd)); b.push_back(imm); break;
        case OP_ROR: b.push_back(0x49); b.push_back(0xC1); b.push_back((uint8_t)(0xC8|rd)); b.push_back(imm); break;
        case OP_CMOVZ_R0:
            b.push_back(0x4D); b.push_back(0x85); b.push_back(0xC0);
            b.push_back(0x4D); b.push_back(0x0F); b.push_back(0x44);
            b.push_back((uint8_t)(0xC0|(rd<<3)|rs));
            break;
        case OP_LD: {
            b.push_back(0x44); b.push_back(0x89); b.push_back((uint8_t)(0xC3|(rs<<3)));
            b.push_back(0x81); b.push_back(0xE3);
            uint8_t mb[4]; memcpy(mb, &mem_mask, 4); b.insert(b.end(), mb, mb+4);
            b.push_back(0x4C); b.push_back(0x8B); b.push_back((uint8_t)(0x44|(rd<<3)));
            b.push_back(0xDD); b.push_back(0x00);
            break;
        }
        case OP_ST: {
            b.push_back(0x44); b.push_back(0x89); b.push_back((uint8_t)(0xC3|(rd<<3)));
            b.push_back(0x81); b.push_back(0xE3);
            uint8_t mb[4]; memcpy(mb, &mem_mask, 4); b.insert(b.end(), mb, mb+4);
            b.push_back(0x4C); b.push_back(0x89); b.push_back((uint8_t)(0x44|(rs<<3)));
            b.push_back(0xDD); b.push_back(0x00);
            break;
        }
        case OP_ST_ADD: {
            b.push_back(0x44); b.push_back(0x89); b.push_back((uint8_t)(0xC3|(rd<<3)));
            b.push_back(0x81); b.push_back(0xE3);
            uint8_t mb[4]; memcpy(mb, &mem_mask, 4); b.insert(b.end(), mb, mb+4);
            b.push_back(0x4C); b.push_back(0x01); b.push_back((uint8_t)(0x44|(rs<<3)));
            b.push_back(0xDD); b.push_back(0x00);
            break;
        }
    }
}

static size_t compile_eval(uint8_t* dst, const Inst* code, size_t L, uint32_t mem_mask) {
    std::vector<uint8_t> b; b.reserve(256 + L * 16);
    b.push_back(0x53); b.push_back(0x55);
    b.push_back(0x41); b.push_back(0x54); b.push_back(0x41); b.push_back(0x55);
    b.push_back(0x41); b.push_back(0x56); b.push_back(0x41); b.push_back(0x57);
    b.push_back(0x48); b.push_back(0x89); b.push_back(0xCD);
    b.push_back(0x48); b.push_back(0x31); b.push_back(0xC9);
    b.push_back(0x48); b.push_back(0x31); b.push_back(0xC0);
    b.push_back(0x48); b.push_back(0xFF); b.push_back(0xCE);
    for (uint8_t r = 0; r < 8; ++r) { b.push_back(0x4D); b.push_back(0x31); b.push_back((uint8_t)(0xC0|(r<<3)|r)); }
    size_t loop_top = b.size();
    b.push_back(0x44); b.push_back(0x0F); b.push_back(0xB6); b.push_back(0x04); b.push_back(0x0F);
    for (size_t i = 0; i < L; ++i) emit_op(b, code[i], mem_mask);
    b.push_back(0x48); b.push_back(0x39); b.push_back(0xD1);
    b.push_back(0x72); size_t jb_p = b.size(); b.push_back(0x00);
    b.push_back(0x0F); b.push_back(0xB6); b.push_back(0x5C); b.push_back(0x0F); b.push_back(0x01);
    b.push_back(0x4C); b.push_back(0x31); b.push_back(0xCB);
    b.push_back(0x83); b.push_back(0xE3); b.push_back(0x01);
    b.push_back(0x48); b.push_back(0x01); b.push_back(0xD8);
    b[jb_p] = (uint8_t)(b.size() - (jb_p + 1));
    b.push_back(0x48); b.push_back(0xFF); b.push_back(0xC1);
    b.push_back(0x48); b.push_back(0x39); b.push_back(0xF1);
    int32_t rel = (int32_t)((int64_t)loop_top - (int64_t)(b.size() + 6));
    b.push_back(0x0F); b.push_back(0x82);
    uint8_t rb[4]; memcpy(rb, &rel, 4); b.insert(b.end(), rb, rb + 4);
    b.push_back(0x41); b.push_back(0x5F); b.push_back(0x41); b.push_back(0x5E);
    b.push_back(0x41); b.push_back(0x5D); b.push_back(0x41); b.push_back(0x5C);
    b.push_back(0x5D); b.push_back(0x5B); b.push_back(0xC3);
    memcpy(dst, b.data(), b.size());
    return b.size();
}

static void random_inst(Inst& in, uint64_t* rng) {
    uint64_t r = xorshift64(rng);
    in.op  = (uint8_t)(r % OP_COUNT);
    in.rd  = (uint8_t)((r >> 8) & 7);
    in.rs  = (uint8_t)((r >> 11) & 7);
    static constexpr uint8_t imms[] = {1,2,3,4,5,6,7,8,12,16,24,32,63};
    in.imm = imms[(r >> 16) % sizeof(imms)];
}
static void mutate_inst(Inst& in, uint64_t* rng) {
    uint64_t r = xorshift64(rng);
    int m = (int)(r & 3);
    if (m == 0) random_inst(in, rng);
    else if (m == 1) in.rd = (uint8_t)((r >> 8) & 7);
    else if (m == 2) in.rs = (uint8_t)((r >> 11) & 7);
    else in.op = (uint8_t)((r >> 14) % OP_COUNT);
}

struct Indiv { std::vector<Inst> prog; uint64_t err = UINT64_MAX; };

static void run_cpu(const char* name, const std::vector<uint8_t>& bits,
                    size_t mem_bits, size_t seg_n, size_t warmup,
                    size_t pop_sz, size_t prog_len, size_t iters, uint64_t seed) {
    size_t mem_n = 1ULL << mem_bits;
    uint32_t mem_mask = (uint32_t)(mem_n - 1);
    constexpr size_t SLOT = 2560;
    size_t arena_sz = (pop_sz * SLOT + 4096) & ~4095ULL;
    uint8_t* rwx = (uint8_t*)mmap(nullptr, arena_sz + 4096, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (rwx == MAP_FAILED) abort();
    mprotect(rwx + arena_sz, 4096, PROT_NONE);
    std::vector<uint64_t> mem(mem_n, 0);
    using EvalFn = uint64_t(*)(const uint8_t*, size_t, size_t, uint64_t*);

    size_t train_limit = bits.size() * 8 / 10;
    size_t s0 = 0, s1 = (train_limit > 2 * seg_n) ? (train_limit / 2) : 0;
    auto eval_multi = [&](uint8_t* slot) -> uint64_t {
        memset(mem.data(), 0, mem_n * 8);
        uint64_t e = reinterpret_cast<EvalFn>(slot)(bits.data() + s0, seg_n, warmup, mem.data());
        if (s1 > s0) {
            memset(mem.data(), 0, mem_n * 8);
            e += reinterpret_cast<EvalFn>(slot)(bits.data() + s1, seg_n, warmup, mem.data());
        }
        return e;
    };
    size_t eval_bits = (seg_n - 1 - warmup) * (s1 > s0 ? 2 : 1);
    uint64_t rng = seed;
    std::vector<Indiv> pop(pop_sz);
    for (auto& ind : pop) ind.prog.assign(prog_len, {OP_NOP,0,0,1});
    auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < pop_sz; ++i) {
        for (size_t k = 0; k < 6; ++k) random_inst(pop[i].prog[xorshift64(&rng) % prog_len], &rng);
        compile_eval(rwx + i * SLOT, pop[i].prog.data(), prog_len, mem_mask);
        pop[i].err = eval_multi(rwx + i * SLOT);
    }
    Indiv best = pop[0];
    for (auto& ind : pop) if (ind.err < best.err) best = ind;
    size_t solved_at = 0;

    for (size_t g = 1; g <= iters; ++g) {
        size_t p_idx = xorshift64(&rng) % pop_sz;
        for (int t = 0; t < 2; ++t) { size_t c = xorshift64(&rng) % pop_sz; if (pop[c].err <= pop[p_idx].err) p_idx = c; }
        size_t d_idx = xorshift64(&rng) % pop_sz;
        for (int t = 0; t < 2; ++t) { size_t c = xorshift64(&rng) % pop_sz; if (pop[c].err >= pop[d_idx].err) d_idx = c; }
        if (d_idx == p_idx) d_idx = (d_idx + 1) % pop_sz;

        std::vector<Inst> child = pop[p_idx].prog;
        if ((xorshift64(&rng) % 10) < 3) {
            size_t pb = xorshift64(&rng) % pop_sz;
            size_t c1 = xorshift64(&rng) % prog_len, c2 = xorshift64(&rng) % prog_len;
            if (c1 > c2) std::swap(c1, c2);
            for (size_t j = c1; j <= c2; ++j) child[j] = pop[pb].prog[j];
        }
        size_t nm = 1 + (xorshift64(&rng) % 3);
        for (size_t m = 0; m < nm; ++m) mutate_inst(child[xorshift64(&rng) % prog_len], &rng);
        if ((xorshift64(&rng) % 8) == 0) {
            size_t pos = xorshift64(&rng) % (prog_len - 1);
            if (xorshift64(&rng) & 1) {
                for (size_t j = prog_len - 1; j > pos; --j) child[j] = child[j - 1];
                random_inst(child[pos], &rng);
            } else {
                for (size_t j = pos; j < prog_len - 1; ++j) child[j] = child[j + 1];
                child[prog_len - 1] = {OP_NOP, 0, 0, 1};
            }
        }
        uint8_t* slot = rwx + d_idx * SLOT;
        compile_eval(slot, child.data(), prog_len, mem_mask);
        uint64_t cerr = eval_multi(slot);
        if (cerr <= pop[d_idx].err) { pop[d_idx].prog.swap(child); pop[d_idx].err = cerr; }
        if (cerr < best.err) { best.prog = pop[d_idx].prog; best.err = cerr; if (best.err == 0) { solved_at = g; break; } }
    }

    size_t tail_len = bits.size() - train_limit;
    compile_eval(rwx, best.prog.data(), prog_len, mem_mask);
    memset(mem.data(), 0, mem_n * 8);
    uint64_t cold_err = reinterpret_cast<EvalFn>(rwx)(bits.data() + train_limit, tail_len, warmup, mem.data());
    memset(mem.data(), 0, mem_n * 8);
    uint64_t cont_err = reinterpret_cast<EvalFn>(rwx)(bits.data(), bits.size(), train_limit, mem.data());
    size_t cells = 0; for (auto v : mem) if (v) cells++;
    size_t n_ops = 0, n_ram = 0;
    for (auto& ins : best.prog) { if (ins.op != OP_NOP) n_ops++; if (ins.op >= OP_LD) n_ram++; }
    double tr = 100.0 * (1.0 - (double)best.err / (double)eval_bits);
    double co = 100.0 * (1.0 - (double)cold_err / (double)(tail_len - 1 - warmup));
    double ct = 100.0 * (1.0 - (double)cont_err / (double)(bits.size() - 1 - train_limit));
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%-16s tr=%6.2f%% cold=%6.2f%% cont=%6.2f%% ops=%2zu ram=%2zu cells=%5zu solved=%zu  %.1fs\n",
           name, tr, co, ct, n_ops, n_ram, cells, solved_at, s);
    munmap(rwx, arena_sz + 4096);
}

static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size() < n && in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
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
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=max_d?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
    return b;
}

int main() {
    printf("=== EXP-1316 (SAVED): ZERO-PRIOR BARE-METAL x86-64 RWX CPU ===\n");
    printf("ONLY b_t arrives in r8! ZERO HistSnap/tree/GF2/counter/chi2/float/CTW!\n\n");
    run_cpu("Rule30_W32",   make_eca(40000, 30, 32, 12345),  12, 4096, 128, 256, 48, 300000, 11);
    run_cpu("Rule110_W32",  make_eca(40000, 110,32, 54321),  12, 4096, 128, 256, 48, 300000, 22);
    run_cpu("StickyDyck12", make_sticky_dyck(40000,12,9998), 12, 4096, 128, 256, 48, 300000, 33);
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 100000);
    if (wiki.size() == 100000)
        run_cpu("Wiki_100k", wiki,                           12, 8192, 128, 256, 64, 400000, 55);
    return 0;
}
