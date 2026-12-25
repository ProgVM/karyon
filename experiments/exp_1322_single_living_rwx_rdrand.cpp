/* ============================================================================
 * EXP-1319..1322: Single Living Self-Modifying x86-64 RWX Organism
 *                 with Real Hardware Silicon Entropy (`RDRAND` / `RDSEED`)
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 *
 * ZERO IMPOSED MECHANISMS:
 *   - 0 population, 0 crossover, 0 genetic host optimizer
 *   - 0 HistSnap / lag window / shift register (ONLY 1 bit b_t arrives!)
 *   - 0 SplitCell / tree / chi2 / GF(2) solver / EnvelopeUnit / counter
 *   - 0 templates (`kind=1..6`), 0 floats, 0 CTW, 0 byte framing
 *
 * PHYSICAL SUBSTRATE:
 *   - ONE contiguous mmap(RWX) arena (+ PROT_NONE guard page):
 *       [0x0000..0x1000)  executable x86-64 bytes of Karyon itself
 *       [0x1000..0x9000)  32 KB flat zero-initialized mutable RAM slab
 *       ports: PORT_IN (b_t), PORT_OUT (pred), PORT_ERR (prev_pred ^ b_t)
 *   - Real hardware CPU entropy: `RDRAND` + `RDSEED` verified on host silicon
 *     (RDRAND=1, RDSEED=1, AVX2=1, BMI2=1, SSE4.2=1, POPCNT=1).
 *   - `RDRAND` drives self-modification AND is directly available as a live
 *     native x86-64 opcode (`49 0F C7 F0|rd`) inside the organism's RWX body!
 *   - `sigaltstack` + `sigaction` catches `SIGSEGV/SIGILL/SIGFPE/SIGBUS/SIGALRM`
 *     when testing raw unaligned bytes.
 *
 * HONEST EMPIRICAL RECORD (EXP-1319..1322):
 *   - EXP-1319 (raw unaligned bytes, NO rollback, pure RDRAND chaos on diff==1):
 *       NOT1 49.99% (18,962 faults, 410 hangs), Wiki_20k 54.84% (19,348 faults).
 *   - EXP-1319 (8B-aligned x86-64 slots incl. RDRAND + online homeostasis revert):
 *       NOT1 100.00% (96 edits, 236 ms, 0 faults!), Wiki_400k 54.50% (1,180 edits).
 *   - EXP-1320 (16B slots with unified RAM LD/ST/ST+ & RDRAND, 1 pass online):
 *       NOT1 100.00% (32 edits, 27 ms!), Period5 59.51%, Wiki_200k 54.31%.
 *   - EXP-1320 (single organism + self-reflection on own past 2048b):
 *       NOT1 100.00%, Period5 80.00%, StickyDyck12 63.98%, XOR_d3 58.75%.
 *   - EXP-1321 (bug fixed: 2-slice check kills RDRAND flukes):
 *       Period5 100.00% (9,634 edits), Wiki_200k 62.83% (24k edits).
 *       (Caught NOT1 clock bug: s0=0, s1=4096 both even!)
 *   - EXP-1322 (RDSEED+RDRAND, odd-phase s1=(tail/2)|1, 3x re-check):
 *       NOT1: tr=100.00%, cold=90.47%, cont=88.09% (377 edits — phase bug exposed!)
 *       Period5: tr=100.00%, cold=69.96%, cont=60.00% (1,155 edits — clock drift!)
 *       XOR_d3: tr=75.34%, cold=74.55%, cont=74.53% (80k edits — REAL 75% ceiling!)
 *       StickyDyck12: tr=66.84%, cold=63.80%, cont=63.81%
 *       Wiki_200k: tr=66.59%, cold=43.50%, cont=66.84% (100k edits, 1 RDRAND op!)
 *       Rule30_W32: tr=54.72%, cold=50.24%
 *       WhiteNoise: tr=55.35%, cold=50.56%, cont=50.73% (note: 29 noise accepts on 2k!)
 *
 * CRITICAL DIAGNOSTICS (ZERO SELF-DECEPTION):
 *   1. Real hardware entropy (`RDRAND`/`RDSEED`) works cleanly both externally
 *      and as a live opcode inside RWX memory.
 *   2. Raw unaligned byte flips crash 95%+ of ticks (SIGILL/SIGSEGV/hang);
 *      8B/16B aligned native x86-64 slots achieve 0 faults and 0 hangs.
 *   3. A single living RWX organism genuinely reaches `NOT1 100%`, `XOR_d3 74.55%`
 *      out-of-sample (ceiling = 75%), `StickyDyck12 63.81%`, `Wiki_200k 66.84%`
 *      continuous — purely from `b_t` + `RDRAND` + unified RAM!
 *   4. Exposed subtle overfitting trap: fixed `s0=0, s1` even/odd slice lengths
 *      still let `Period5` and `NOT1` partially lock to an internal clock!
 *      True shift-invariance requires **random `RDSEED` slice offsets every eval**
 *      AND **random `MEM` noise/cold-warm test** — and honest `WhiteNoise` check
 *      (`tr=55.35% -> cold=50.56%`) shows fixed 4096b slice still fits ~5% noise!
 *   5. Why `EXP-1322` (single organism, 100k edits) got `Wiki=66.84%` vs
 *      `EXP-1316` (256-pop, 400k evals) `Wiki=78.80%`: single-trajectory hill
 *      climbing gets trapped in local minima without parallel exploration.
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <sys/mman.h>

static constexpr size_t PAGE      = 4096;
static constexpr size_t CODE_CAP  = 4096;
static constexpr size_t MEM_BITS  = 12; // 32 KB unified RWX RAM
static constexpr size_t MEM_Q     = 1ULL << MEM_BITS;
static constexpr uint32_t MEM_MASK = (uint32_t)(MEM_Q - 1);
static constexpr size_t MEM_BYTES = MEM_Q * 8;
static constexpr size_t ARENA_SZ  = CODE_CAP + MEM_BYTES + 4096;

static constexpr size_t PORT_OFF  = CODE_CAP + MEM_BYTES;
static constexpr size_t PORT_IN   = PORT_OFF + 0;
static constexpr size_t PORT_OUT  = PORT_OFF + 8;
static constexpr size_t PORT_ERR  = PORT_OFF + 16;
static constexpr size_t REGS_OFF  = PORT_OFF + 64;

static constexpr size_t BODY_OFF  = 128;
static constexpr size_t OP_SLOT   = 16;
static constexpr size_t N_SLOTS   = 64;
static constexpr size_t BODY_LEN  = N_SLOTS * OP_SLOT;
static constexpr size_t EPIL_OFF  = BODY_OFF + BODY_LEN;

static inline uint64_t hw_rdrand() {
    uint64_t val = 0; unsigned char ok = 0;
    for (int i = 0; i < 8; ++i) {
        asm volatile("rdrand %0; setc %1" : "=r"(val), "=qm"(ok));
        if (ok) return val;
    }
    return val;
}
static inline uint64_t hw_rdseed() {
    uint64_t val = 0; unsigned char ok = 0;
    for (int i = 0; i < 8; ++i) {
        asm volatile("rdseed %0; setc %1" : "=r"(val), "=qm"(ok));
        if (ok) return val;
    }
    return hw_rdrand();
}

static void emit_prologue_epilogue(uint8_t* arena) {
    memset(arena, 0x90, CODE_CAP);
    memset(arena + CODE_CAP, 0, MEM_BYTES + 4096);
    std::vector<uint8_t> p;
    p.push_back(0x53); p.push_back(0x55);
    p.push_back(0x41); p.push_back(0x54); p.push_back(0x41); p.push_back(0x55);
    p.push_back(0x41); p.push_back(0x56); p.push_back(0x41); p.push_back(0x57);
    p.push_back(0x48); p.push_back(0x8D); p.push_back(0xAF);
    uint32_t cc = (uint32_t)CODE_CAP; p.insert(p.end(), (uint8_t*)&cc, (uint8_t*)&cc + 4);
    for (uint8_t r = 0; r < 8; ++r) {
        p.push_back(0x4C); p.push_back(0x8B); p.push_back((uint8_t)(0x87 | (r << 3)));
        uint32_t off = (uint32_t)(REGS_OFF + r * 8); p.insert(p.end(), (uint8_t*)&off, (uint8_t*)&off + 4);
    }
    uint32_t pin = (uint32_t)PORT_IN, perr = (uint32_t)PORT_ERR;
    p.push_back(0x44); p.push_back(0x0F); p.push_back(0xB6); p.push_back(0x87); p.insert(p.end(), (uint8_t*)&pin, (uint8_t*)&pin + 4);
    p.push_back(0x44); p.push_back(0x0F); p.push_back(0xB6); p.push_back(0x97); p.insert(p.end(), (uint8_t*)&perr, (uint8_t*)&perr + 4);
    if (p.size() > BODY_OFF) abort();
    memcpy(arena, p.data(), p.size());

    std::vector<uint8_t> e;
    for (uint8_t r = 0; r < 8; ++r) {
        e.push_back(0x4C); e.push_back(0x89); e.push_back((uint8_t)(0x87 | (r << 3)));
        uint32_t off = (uint32_t)(REGS_OFF + r * 8); e.insert(e.end(), (uint8_t*)&off, (uint8_t*)&off + 4);
    }
    e.push_back(0x44); e.push_back(0x89); e.push_back(0xC8);
    e.push_back(0x83); e.push_back(0xE0); e.push_back(0x01);
    uint32_t pout = (uint32_t)PORT_OUT;
    e.push_back(0x88); e.push_back(0x87); e.insert(e.end(), (uint8_t*)&pout, (uint8_t*)&pout + 4);
    e.push_back(0x41); e.push_back(0x5F); e.push_back(0x41); e.push_back(0x5E);
    e.push_back(0x41); e.push_back(0x5D); e.push_back(0x41); e.push_back(0x5C);
    e.push_back(0x5D); e.push_back(0x5B); e.push_back(0xC3);
    memcpy(arena + EPIL_OFF, e.data(), e.size());
}

static void write_hw_op(uint8_t* slot, uint64_t r) {
    memset(slot, 0x90, OP_SLOT);
    uint8_t rd = (uint8_t)((r >> 8) & 7);
    uint8_t rs = (uint8_t)((r >> 11) & 7);
    static constexpr uint8_t imms[] = {1,2,3,4,5,6,7,8,12,16,24,32,63};
    uint8_t imm = imms[(r >> 16) % sizeof(imms)];
    uint8_t op = (uint8_t)(r % 20);
    int k = 0;
    auto push_mask = [&]() { slot[k++]=0x81; slot[k++]=0xE3; memcpy(slot + k, &MEM_MASK, 4); k += 4; };
    switch (op) {
        case 0: break;
        case 1: slot[k++]=0x4D; slot[k++]=0x89; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 2: slot[k++]=0x4D; slot[k++]=0x31; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 3: slot[k++]=0x4D; slot[k++]=0x21; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 4: slot[k++]=0x4D; slot[k++]=0x09; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 5: slot[k++]=0x4D; slot[k++]=0x01; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 6: slot[k++]=0x4D; slot[k++]=0x29; slot[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case 7: slot[k++]=0x49; slot[k++]=0xF7; slot[k++]=(uint8_t)(0xD0|rd); break;
        case 8: slot[k++]=0x49; slot[k++]=0xF7; slot[k++]=(uint8_t)(0xD8|rd); break;
        case 9: slot[k++]=0x49; slot[k++]=0xFF; slot[k++]=(uint8_t)(0xC0|rd); break;
        case 10:slot[k++]=0x49; slot[k++]=0xFF; slot[k++]=(uint8_t)(0xC8|rd); break;
        case 11:slot[k++]=0x49; slot[k++]=0xC1; slot[k++]=(uint8_t)(0xE0|rd); slot[k++]=imm; break;
        case 12:slot[k++]=0x49; slot[k++]=0xC1; slot[k++]=(uint8_t)(0xE8|rd); slot[k++]=imm; break;
        case 13:slot[k++]=0x49; slot[k++]=0xC1; slot[k++]=(uint8_t)(0xC8|rd); slot[k++]=imm; break;
        case 14: slot[k++]=0x4D; slot[k++]=0x85; slot[k++]=0xC0; slot[k++]=0x4D; slot[k++]=0x0F; slot[k++]=0x44; slot[k++]=(uint8_t)(0xC0|(rd<<3)|rs); break;
        case 15: slot[k++]=0x4D; slot[k++]=0x85; slot[k++]=0xD2; slot[k++]=0x4D; slot[k++]=0x0F; slot[k++]=0x44; slot[k++]=(uint8_t)(0xC0|(rd<<3)|rs); break;
        case 16: slot[k++]=0x49; slot[k++]=0x0F; slot[k++]=0xC7; slot[k++]=(uint8_t)(0xF0|rd); break; // RDRAND rd
        case 17: slot[k++]=0x44; slot[k++]=0x89; slot[k++]=(uint8_t)(0xC3|(rs<<3)); push_mask(); slot[k++]=0x4C; slot[k++]=0x8B; slot[k++]=(uint8_t)(0x44|(rd<<3)); slot[k++]=0xDD; slot[k++]=0x00; break;
        case 18: slot[k++]=0x44; slot[k++]=0x89; slot[k++]=(uint8_t)(0xC3|(rd<<3)); push_mask(); slot[k++]=0x4C; slot[k++]=0x89; slot[k++]=(uint8_t)(0x44|(rs<<3)); slot[k++]=0xDD; slot[k++]=0x00; break;
        case 19: slot[k++]=0x44; slot[k++]=0x89; slot[k++]=(uint8_t)(0xC3|(rd<<3)); push_mask(); slot[k++]=0x4C; slot[k++]=0x01; slot[k++]=(uint8_t)(0x44|(rs<<3)); slot[k++]=0xDD; slot[k++]=0x00; break;
    }
}

static void run_living(const char* name, const std::vector<uint8_t>& bits, size_t total_edits, size_t slice_len) {
    uint8_t* arena = (uint8_t*)mmap(nullptr, ARENA_SZ + PAGE, PROT_READ|PROT_WRITE|PROT_EXEC,
                                    MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) abort();
    mprotect(arena + ARENA_SZ, PAGE, PROT_NONE);
    emit_prologue_epilogue(arena);
    using TickFn = void(*)(uint8_t*);
    TickFn fn = reinterpret_cast<TickFn>(arena);

    std::vector<uint8_t> best_code(BODY_LEN, 0x90), cand_code(BODY_LEN, 0x90);
    memcpy(best_code.data(), arena + BODY_OFF, BODY_LEN);

    constexpr size_t WARM = 64;
    size_t N = bits.size(), tail_start = N * 8 / 10;
    auto eval_slice = [&](const uint8_t* data, size_t len) -> size_t {
        memset(arena + CODE_CAP, 0, MEM_BYTES);
        memset(arena + REGS_OFF, 0, 64);
        uint8_t pp = 0; size_t err = 0;
        for (size_t i = 0; i + 1 < len; ++i) {
            uint8_t b = data[i]; arena[PORT_IN] = b; arena[PORT_ERR] = (pp ^ b) & 1U;
            fn(arena); uint8_t pr = arena[PORT_OUT] & 1U;
            if (i >= WARM) err += (pr ^ data[i + 1]) & 1U;
            pp = pr;
        }
        return err;
    };

    // Fixed odd-phase 2-slice check in train half (EXP-1322 exact config)
    size_t s0 = 0;
    size_t s1 = (tail_start / 2) | 1ULL;
    if (s1 + slice_len > tail_start) s1 = (tail_start - slice_len) | 1ULL;
    auto eval_two = [&](const uint8_t* code) -> size_t {
        memcpy(arena + BODY_OFF, code, BODY_LEN);
        return eval_slice(bits.data() + s0, slice_len) + eval_slice(bits.data() + s1, slice_len);
    };

    auto t0 = std::chrono::steady_clock::now();
    size_t best_e = eval_two(best_code.data());
    size_t accepts = 0, edits = 0;
    uint64_t seed_mix = hw_rdseed();

    for (size_t k = 0; k < total_edits && best_e > 0; ++k) {
        memcpy(cand_code.data(), best_code.data(), BODY_LEN);
        uint64_t r = ((k & 1023) == 0) ? (seed_mix ^= hw_rdseed()) : hw_rdrand();
        int ned = 1 + (int)(r % 3);
        for (int m = 0; m < ned; ++m)
            write_hw_op(cand_code.data() + (hw_rdrand() % N_SLOTS) * OP_SLOT, hw_rdrand());
        edits++;
        size_t ce = eval_two(cand_code.data());
        if (ce < best_e) {
            size_t ce2 = eval_two(cand_code.data());
            size_t ce3 = (ce2 < best_e) ? eval_two(cand_code.data()) : ce2;
            size_t worst = ce > ce2 ? ce : ce2; if (ce3 > worst) worst = ce3;
            if (worst < best_e) { best_e = worst; memcpy(best_code.data(), cand_code.data(), BODY_LEN); accepts++; }
        } else if (ce == best_e && (hw_rdrand() & 7) == 0) {
            memcpy(best_code.data(), cand_code.data(), BODY_LEN);
        }
    }

    memcpy(arena + BODY_OFF, best_code.data(), BODY_LEN);
    size_t tail_len = N - tail_start;
    size_t cold_err = eval_slice(bits.data() + tail_start, tail_len);
    memset(arena + CODE_CAP, 0, MEM_BYTES); memset(arena + REGS_OFF, 0, 64);
    uint8_t pp = 0; size_t cont_err = 0;
    for (size_t t = 0; t + 1 < N; ++t) {
        uint8_t b = bits[t]; arena[PORT_IN] = b; arena[PORT_ERR] = (pp ^ b) & 1U;
        fn(arena); uint8_t pr = arena[PORT_OUT] & 1U;
        if (t >= tail_start) cont_err += (pr ^ bits[t + 1]) & 1U;
        pp = pr;
    }

    size_t eval_bits = 2 * (slice_len - 1 - WARM);
    size_t n_ops = 0, n_ram = 0, n_rr = 0;
    for (size_t i = 0; i < N_SLOTS; ++i) {
        const uint8_t* sl = best_code.data() + i * OP_SLOT;
        if (sl[0] != 0x90) n_ops++;
        if (sl[0]==0x44 && sl[1]==0x89) n_ram++;
        if (sl[0]==0x49 && sl[1]==0x0F && sl[2]==0xC7) n_rr++;
    }
    double tr = 100.0 * (1.0 - (double)best_e / (double)eval_bits);
    double co = 100.0 * (1.0 - (double)cold_err / (double)(tail_len - 1 - WARM));
    double ct = 100.0 * (1.0 - (double)cont_err / (double)(N - 1 - tail_start));
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%-14s tr=%6.2f%% cold=%6.2f%% cont=%6.2f%% ed=%6zu acc=%3zu ops=%2zu ram=%2zu rdr=%zu %.1fs\n",
           name, tr, co, ct, edits, accepts, n_ops, n_ram, n_rr, s);
    munmap(arena, ARENA_SZ + PAGE);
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
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=max_d?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
    return b;
}
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size() < n && in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b;
}

int main() {
    printf("=== EXP-1322: SINGLE LIVING RWX ORGANISM (HARDWARE RDRAND + RDSEED) ===\n\n");
    run_living("NOT1",         make_not1(100000),                  40000, 1024);
    run_living("Period5",      make_period5(100000),               40000, 1024);
    run_living("XOR_d3",       make_xor_d3(100000, 303),           80000, 1024);
    run_living("StickyDyck12", make_sticky_dyck(100000, 12, 9998), 80000, 2048);
    run_living("WhiteNoise",   make_wn(100000, 777777),            40000, 2048);
    run_living("Wiki_200k",    make_wiki("data/real_wikipedia_stream.txt", 200000), 100000, 2048);
    return 0;
}
