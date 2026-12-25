/* ============================================================================
 * EXP-1344: Full-ISA Sovereign In-RWX Organism (ALL hardware rights from tick 0)
 *           - 1088B In-RWX Native x86-64 Self-Mutator (NO host OpRec / gen_op!)
 *           - Full ISA from tick 0:
 *               * Binary ALU:   MOV/XOR/AND/OR/ADD/SUB/CMP/TEST
 *               * Conditional:  CMOVZ/NZ/C/NC/S/NS/L/GE
 *               * Unary:        NOT/NEG/INC/DEC
 *               * Shifts/Rot:   SHL/SHR/SAR/ROR/ROL
 *               * Silicon Bit:  POPCNT/TZCNT/LZCNT/IMUL/BSWAP
 *               * Immediate:    ADD/SUB/XOR/OR/AND/CMP imm8
 *               * Entropy:      RDRAND (plus RDSEED/RDRAND mutation bursts)
 *               * Memory:       LD8/ST8/ST+8/XOR8/INC8 + aligned LD64/ST64/ST+64
 *               * Control Flow: Intra-arena CALL rel32, JMP rel8/32, Jcc rel8, RET
 *           - Exact Infinite-Horizon Spawn-Indexed Laplace E-Process (0 floats!)
 *           - A/B tested U1 (fully unified [0..cap-1] RWX self-write) vs
 *             U2 (identical full ISA with writable tail [mem_off..cap))
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 *
 * HONEST EMPIRICAL FINDINGS (EXP-1341..1344, 1 single pass, 0 replay):
 *   1. U1 (UNRESTRICTED [0..cap-1] RWX self-write, NO mem_off split):
 *      - EXP-1341 verify: edit_flt=0, eval_flt=1980/2000 (99.0% fault rate!).
 *      - EXP-1343 isolated runs (K=64, N=20k, 20s alarm): ALL 5 children killed
 *        by OS traps/hangs (NOT1: 139 SIGSEGV, Period5: 142 SIGALRM,
 *        XOR_d3: 134 SIGABRT, WhiteNoise: 142 SIGALRM, Wiki: 134 SIGABRT).
 *        Self-overwriting [0..emit_sz) destroys the emitter/return sequence.
 *   2. U2 (IDENTICAL Full ISA with [0..live_end) / [mem_off..cap)):
 *      - Verify: edit_flt=0, eval_flt=0 (2000 edits + 2000 evals), cf=5 bit=6 mem=12 imm=4 cmov=12.
 *      - EXP-1342 (K=256, 4KB tail):
 *          NOT1:         mid=100.00% tail=100.00% (slots=2,  stk=199,966, 3.8s)
 *          Period5:      mid= 99.28% tail=100.00% (slots=38, stk= 97,120, bit=2 imm=3 mem=5 cf=2, ram=23B, 5.6s!)
 *          XOR_d3:       mid= 57.67% tail= 57.71% (slots=28, mem=5 cf=3, ram=140B)
 *          StickyDyck12: mid= 64.28% tail= 64.45% (slots=2, echo baseline)
 *          Rule30_W32:   mid= 49.98% tail= 50.00% (lchg=0)
 *          WhiteNoise:   mid= 49.88% tail= 50.01% (lchg=0 across 99,998 spawns!)
 *          Wiki_400k:    mid= 68.91% tail= 68.37% (slots=13, mem=3, ram=9B)
 *      - EXP-1344 multi-seed audit + 4KB vs 64KB tail A/B:
 *          Period5 (3 runs): tail = 100.00% (ram=233B, stk=44,056), 80.00%, 79.98%
 *            (EXP-1341 also hit Period5=91.79%, stk=500 -> 2/4 runs hit 100%!)
 *          XOR_d3 (3 runs):  tail = 62.53%, 75.06% (slots=96, bit=7, mem=16, cf=5, ram=4081B!), 65.38%
 *          Wiki_400k 4KB:    mid=68.91% tail=68.37% (ram=1B/4096B)
 *          Wiki_400k 64KB:   mid=68.91% tail=68.37% (slots=27, mem=4, cf=1, ram=2292B/65536B!)
 *          WhiteNoise 64KB:  mid=49.88% tail=50.01% (lchg=0 across 99,998 spawns!)
 *
 *   HONEST VERDICT: NEUTRAL (Rule #2: genuine emergence — full-ISA in-RWX
 *     organisms with zero host OpRec/gen_op/floats hit NOT1=100%, Period5=100%
 *     in multiple runs using MEM+POPCNT/IMUL+CALL/Jcc, XOR_d3=75.06% using 96
 *     slots + 4081B RAM + 5 cf + 7 bit ops, and WhiteNoise lchg=0/99,998 spawns.
 *     HOWEVER: (1) Wiki_400k stalled at 68.37% even with 64KB tail and 2,292B
 *     touched RAM — still BELOW period-8 ASCII baseline 73.85% << PPM 89%;
 *     (2) StickyDyck12 stayed at echo 64.45%; (3) Rule30_W32 stayed at 50%;
 *     (4) U1 unguarded self-write killed all 5/5 child processes).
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

static inline uint64_t hw_entropy() {
    uint64_t v = 0; unsigned char ok = 0;
    asm volatile("rdseed %0; setc %1" : "=r"(v), "=qm"(ok));
    if (ok) return v;
    asm volatile("rdrand %0; setc %1" : "=r"(v), "=qm"(ok));
    return v;
}

struct ExactEProcess {
    uint64_t w = 0, l = 0;
    uint64_t mant = 1ULL << 32;
    int64_t  exp2 = 0;
    void reset() { w = 0; l = 0; mant = 1ULL << 32; exp2 = 0; }
    inline void update(bool cand_win) {
        if (cand_win) w++; else l++;
        uint64_t num = 2ULL * (cand_win ? w : l);
        uint64_t den = w + l + 1ULL;
        mant = (uint64_t)(((__uint128_t)mant * num) / den);
        while (mant >= (1ULL << 33)) { mant >>= 1; exp2++; }
        while (mant > 0 && mant < (1ULL << 32)) { mant <<= 1; exp2--; }
    }
    inline bool geq_u128(__uint128_t thresh) const {
        if (thresh == 0) return true;
        if (mant == 0) return false;
        uint64_t hi = (uint64_t)(thresh >> 64), lo = (uint64_t)thresh;
        int64_t t_exp = hi ? (127 - __builtin_clzll(hi)) : (63 - __builtin_clzll(lo));
        if (exp2 > t_exp) return true;
        if (exp2 < t_exp) return false;
        __uint128_t t_mant = (t_exp >= 32) ? (thresh >> (t_exp - 32)) : (thresh << (32 - t_exp));
        return (__uint128_t)mant >= t_mant;
    }
};

extern "C" {
    uint64_t g_call_args[8] = {0};
    uint64_t g_call_ret = 0;
}

static constexpr size_t SLOT_B = 12;

struct FullArena {
    uint8_t* base = nullptr;
    size_t cap = 0, page = 0, live_end = 0, mem_off = 0;
    uint32_t emit_sz = 0;
    explicit FullArena(size_t tail_pages = 1) {
        page = (size_t)sysconf(_SC_PAGESIZE);
        alloc(page * (1 + tail_pages), page);
    }
    ~FullArena() { release(); }
    FullArena(const FullArena&) = delete; FullArena& operator=(const FullArena&) = delete;
    FullArena(FullArena&& o) noexcept
        : base(o.base),cap(o.cap),page(o.page),live_end(o.live_end),mem_off(o.mem_off),emit_sz(o.emit_sz) { o.base=nullptr; o.cap=0; }
    FullArena& operator=(FullArena&& o) noexcept {
        if (this != &o) { release(); base=o.base;cap=o.cap;page=o.page;live_end=o.live_end;mem_off=o.mem_off;emit_sz=o.emit_sz; o.base=nullptr; o.cap=0; }
        return *this;
    }
    void release() { if (base) munmap(base, cap + page * 2); base = nullptr; cap = 0; }
    void alloc(size_t nc, size_t mo) {
        release(); cap = nc; mem_off = mo;
        uint8_t* m = (uint8_t*)mmap(nullptr, cap + page * 2, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) abort();
        memset(m, 0x90, mem_off);
        memset(m + mem_off, 0, cap - mem_off);
        memset(m + cap, 0xC3, page);
        mprotect(m, cap, PROT_READ|PROT_WRITE|PROT_EXEC);
        mprotect(m + cap, page, PROT_READ|PROT_EXEC);
        mprotect(m + cap + page, page, PROT_NONE);
        base = m;
    }
    void copy_from(const FullArena& s) {
        if (cap != s.cap || mem_off != s.mem_off) alloc(s.cap, s.mem_off);
        memcpy(base, s.base, s.live_end + 1);
        memcpy(base + mem_off, s.base + mem_off, cap - mem_off);
        live_end = s.live_end; emit_sz = s.emit_sz;
    }
    void ensure_code_room(size_t need) {
        if (live_end + need + 16 <= mem_off) return;
        size_t oc = cap, om = mem_off, ol = live_end, tsz = oc - om;
        std::vector<uint8_t> tmp(oc); memcpy(tmp.data(), base, oc);
        size_t nmo = om * 2;
        alloc(nmo + tsz, nmo);
        memcpy(base, tmp.data(), ol);
        memcpy(base + nmo, tmp.data() + om, tsz);
        live_end = ol;
    }
};

struct CpuRegs { uint64_t r[8] = {0}; };

static inline uint8_t call_fast(FullArena& a, uint8_t b, uint8_t diff, size_t n_slots, CpuRegs* regs) {
    size_t mem_mask = (a.cap - a.mem_off) - 1;
    g_call_args[0] = (uint64_t)a.base; g_call_args[1] = (uint64_t)a.base;
    g_call_args[2] = (uint64_t)b;      g_call_args[3] = (uint64_t)diff;
    g_call_args[4] = diff ? (uint64_t)n_slots : (uint64_t)mem_mask;
    g_call_args[5] = (uint64_t)regs;   g_call_args[6] = (uint64_t)(a.base + a.mem_off);
    asm volatile(
        "mov 40+g_call_args(%%rip),%%rax;"
        "mov 0(%%rax),%%r8;  mov 8(%%rax),%%r9;  mov 16(%%rax),%%r10; mov 24(%%rax),%%r11;"
        "mov 32(%%rax),%%r12; mov 40(%%rax),%%r13; mov 48(%%rax),%%r14; mov 56(%%rax),%%r15;"
        "mov 16+g_call_args(%%rip),%%r8; mov 24+g_call_args(%%rip),%%r10;"
        "mov 8+g_call_args(%%rip),%%rdi; mov 48+g_call_args(%%rip),%%rsi; mov 32+g_call_args(%%rip),%%rcx;"
        "call *0+g_call_args(%%rip);"
        "mov 40+g_call_args(%%rip),%%rax;"
        "mov %%r8,0(%%rax);  mov %%r9,8(%%rax);  mov %%r10,16(%%rax); mov %%r11,24(%%rax);"
        "mov %%r12,32(%%rax); mov %%r13,40(%%rax); mov %%r14,48(%%rax); mov %%r15,56(%%rax);"
        "mov %%r9,g_call_ret(%%rip)"
        : : : "rax","rbx","rcx","rdx","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15","memory","cc"
    );
    return (uint8_t)(g_call_ret & 1U);
}

static size_t emit_full_isa_mutator(FullArena& a) {
    memset(a.base, 0x90, a.mem_off);
    memset(a.base + a.mem_off, 0, a.cap - a.mem_off);
    std::vector<uint8_t> c;
    auto push = [&](std::initializer_list<uint8_t> bs) { c.insert(c.end(), bs.begin(), bs.end()); };
    auto emit_jmp32 = [&]() -> size_t { push({0xE9, 0,0,0,0}); return c.size() - 4; };
    auto patch32 = [&](size_t disp_pos, size_t target) { int32_t rel = (int32_t)(target - (disp_pos + 4)); memcpy(&c[disp_pos], &rel, 4); };

    push({0x4D, 0x85, 0xD2});
    push({0x0F, 0x84, 0,0,0,0}); size_t jz_disp = c.size() - 4;
    push({0x51});
    push({0x48, 0x0F, 0xC7, 0xF0}); push({0x48, 0x0F, 0xC7, 0xF3});
    push({0x31, 0xD2}); push({0x48, 0xF7, 0xF1}); push({0x52});
    push({0x48, 0x6B, 0xD2, (uint8_t)SLOT_B});
    push({0x48, 0xC7, 0xC6, 0,0,0,0}); size_t emit_imm = c.size() - 4;
    push({0x48, 0x01, 0xF2}); push({0x48, 0x01, 0xFA});
    push({0x48, 0xB8, 0x90,0x90,0x90,0x90,0x90,0x90,0x90,0x90});
    push({0x48, 0x89, 0x02});
    push({0xC7, 0x42, 0x08, 0x90,0x90,0x90,0x90});
    push({0x48, 0x89, 0xDE}); push({0x48, 0xC1, 0xEE, 0x04}); push({0x83, 0xE3, 0x0F});
    std::vector<size_t> done_jmps;

    // 0..1: Binary ALU (MOV/XOR/AND/OR/ADD/SUB/CMP/TEST)
    push({0x83, 0xFB, 0x02}); push({0x0F, 0x83, 0,0,0,0}); size_t j_nb = c.size() - 4;
    push({0x52}); push({0x48, 0xB8, 0x89, 0x31, 0x21, 0x09, 0x01, 0x29, 0x39, 0x85});
    push({0x48, 0x89, 0xF1}); push({0x48, 0xC1, 0xE9, 0x06}); push({0xC1, 0xE1, 0x03});
    push({0x48, 0xD3, 0xE8}); push({0x0F, 0xB6, 0xC0});
    push({0xC1, 0xE0, 0x08}); push({0x83, 0xC8, 0x4D});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x3F}); push({0x81, 0xC9, 0xC0, 0,0,0});
    push({0xC1, 0xE1, 0x10}); push({0x09, 0xC8}); push({0x0D, 0,0,0,0x90});
    push({0x5A}); push({0x89, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_nb, c.size());

    // 2..3: CMOVcc (Z, NZ, C, NC, S, NS, L, GE)
    push({0x83, 0xFB, 0x04}); push({0x0F, 0x83, 0,0,0,0}); size_t j_nc = c.size() - 4;
    push({0x48, 0xB8, 0x44, 0x45, 0x42, 0x43, 0x48, 0x49, 0x4C, 0x4D});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x07}); push({0xC1, 0xE1, 0x03});
    push({0x48, 0xD3, 0xE8}); push({0x0F, 0xB6, 0xC0});
    push({0xC1, 0xE0, 0x10}); push({0x0D, 0x4D, 0x0F, 0, 0});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x3F}); push({0x81, 0xC9, 0xC0, 0,0,0});
    push({0xC1, 0xE1, 0x18}); push({0x09, 0xC8}); push({0x89, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_nc, c.size());

    // 4: Unary (NOT, NEG, INC, DEC)
    push({0x83, 0xFB, 0x04}); push({0x0F, 0x85, 0,0,0,0}); size_t j_nu = c.size() - 4;
    push({0x48, 0xB8, 0xF7, 0xD0, 0xF7, 0xD8, 0xFF, 0xC0, 0xFF, 0xC8});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x03}); push({0xC1, 0xE1, 0x04});
    push({0x48, 0xD3, 0xE8}); push({0x25, 0xFF, 0xFF, 0,0});
    push({0xC1, 0xE0, 0x08}); push({0x83, 0xC8, 0x49});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x07}); push({0xC1, 0xE1, 0x10});
    push({0x09, 0xC8}); push({0x0D, 0,0,0,0x90}); push({0x89, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_nu, c.size());

    // 5..6: Shift/Rot (SHL, SHR, SAR, ROR, ROL)
    push({0x83, 0xFB, 0x07}); push({0x0F, 0x83, 0,0,0,0}); size_t j_ns = c.size() - 4;
    push({0x48, 0xB8, 0xE0, 0xE8, 0xF8, 0xC8, 0xC0, 0xE0, 0xE8, 0xC8});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x07}); push({0xC1, 0xE1, 0x03});
    push({0x48, 0xD3, 0xE8}); push({0x0F, 0xB6, 0xC0});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x07}); push({0x09, 0xC8});
    push({0xC1, 0xE0, 0x10}); push({0x0D, 0x49, 0xC1, 0,0});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x09}); push({0x83, 0xE1, 0x3F});
    push({0xC1, 0xE1, 0x18}); push({0x09, 0xC8}); push({0x89, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_ns, c.size());

    // 7: Silicon Bit/Mul (POPCNT, TZCNT, LZCNT, IMUL, BSWAP)
    push({0x83, 0xFB, 0x07}); push({0x0F, 0x85, 0,0,0,0}); size_t j_nbt = c.size() - 4;
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x07});
    push({0x89, 0xF0}); push({0x83, 0xE0, 0x3F}); push({0x0C, 0xC0});
    push({0x83, 0xF9, 0x03}); push({0x0F, 0x83, 0,0,0,0}); size_t j_npop = c.size() - 4;
    push({0xC6, 0x02, 0xF3, 0xC6, 0x42, 0x01, 0x4D, 0xC6, 0x42, 0x02, 0x0F, 0x88, 0x42, 0x04});
    push({0x83, 0xF9, 0x00}); push({0x0F, 0x85, 0,0,0,0}); size_t j_p0 = c.size() - 4;
    push({0xC6, 0x42, 0x03, 0xB8}); done_jmps.push_back(emit_jmp32()); patch32(j_p0, c.size());
    push({0x83, 0xF9, 0x01}); push({0x0F, 0x85, 0,0,0,0}); size_t j_p1 = c.size() - 4;
    push({0xC6, 0x42, 0x03, 0xBC}); done_jmps.push_back(emit_jmp32()); patch32(j_p1, c.size());
    push({0xC6, 0x42, 0x03, 0xBD}); done_jmps.push_back(emit_jmp32());
    patch32(j_npop, c.size());
    push({0x83, 0xF9, 0x06}); push({0x0F, 0x83, 0,0,0,0}); size_t j_nim = c.size() - 4;
    push({0xC6, 0x02, 0x4D, 0xC6, 0x42, 0x01, 0x0F, 0xC6, 0x42, 0x02, 0xAF, 0x88, 0x42, 0x03});
    done_jmps.push_back(emit_jmp32()); patch32(j_nim, c.size());
    push({0x89, 0xF0}); push({0x83, 0xE0, 0x07}); push({0x0C, 0xC8});
    push({0xC6, 0x02, 0x49, 0xC6, 0x42, 0x01, 0x0F, 0x88, 0x42, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_nbt, c.size());

    // 8: RDRAND
    push({0x83, 0xFB, 0x08}); push({0x0F, 0x85, 0,0,0,0}); size_t j_nr = c.size() - 4;
    push({0x89, 0xF0}); push({0x83, 0xE0, 0x07}); push({0x0C, 0xF0});
    push({0xC1, 0xE0, 0x18}); push({0x0D, 0x49, 0x0F, 0xC7, 0x00}); push({0x89, 0x02});
    done_jmps.push_back(emit_jmp32()); patch32(j_nr, c.size());

    // 9..12: Memory (LD8/ST8/ST+8/XOR8/INC8/LD64/ST64/ST+64)
    push({0x83, 0xFB, 0x0D}); push({0x0F, 0x83, 0,0,0,0}); size_t j_nm = c.size() - 4;
    push({0xC6, 0x02, 0x4C, 0xC6, 0x42, 0x01, 0x89});
    push({0x89, 0xF0}); push({0xC1, 0xE8, 0x03}); push({0x83, 0xE0, 0x07});
    push({0xC1, 0xE0, 0x03}); push({0x0C, 0xC3}); push({0x88, 0x42, 0x02});
    push({0xC6, 0x42, 0x03, 0x48, 0xC6, 0x42, 0x04, 0x21, 0xC6, 0x42, 0x05, 0xCB});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x07});
    push({0x89, 0xF0}); push({0x83, 0xE0, 0x07}); push({0xC1, 0xE0, 0x03}); push({0x0C, 0x04});
    push({0x83, 0xF9, 0x00}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m0 = c.size() - 4;
    push({0xC6, 0x42, 0x06, 0x44, 0xC6, 0x42, 0x07, 0x0F, 0xC6, 0x42, 0x08, 0xB6, 0x88, 0x42, 0x09, 0xC6, 0x42, 0x0A, 0x1E});
    done_jmps.push_back(emit_jmp32()); patch32(j_m0, c.size());
    push({0x83, 0xF9, 0x01}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m1 = c.size() - 4;
    push({0xC6, 0x42, 0x06, 0x44, 0xC6, 0x42, 0x07, 0x88, 0x88, 0x42, 0x08, 0xC6, 0x42, 0x09, 0x1E});
    done_jmps.push_back(emit_jmp32()); patch32(j_m1, c.size());
    push({0x83, 0xF9, 0x02}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m2 = c.size() - 4;
    push({0xC6, 0x42, 0x06, 0x44, 0xC6, 0x42, 0x07, 0x00, 0x88, 0x42, 0x08, 0xC6, 0x42, 0x09, 0x1E});
    done_jmps.push_back(emit_jmp32()); patch32(j_m2, c.size());
    push({0x83, 0xF9, 0x03}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m3 = c.size() - 4;
    push({0xC6, 0x42, 0x06, 0x44, 0xC6, 0x42, 0x07, 0x30, 0x88, 0x42, 0x08, 0xC6, 0x42, 0x09, 0x1E});
    done_jmps.push_back(emit_jmp32()); patch32(j_m3, c.size());
    push({0x83, 0xF9, 0x04}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m4 = c.size() - 4;
    push({0xC6, 0x42, 0x06, 0xFE, 0xC6, 0x42, 0x07, 0x04, 0xC6, 0x42, 0x08, 0x1E});
    done_jmps.push_back(emit_jmp32()); patch32(j_m4, c.size());
    push({0xC6, 0x02, 0x44, 0xC6, 0x42, 0x01, 0x89});
    push({0x50});
    push({0x89, 0xF0}); push({0xC1, 0xE8, 0x03}); push({0x83, 0xE0, 0x07}); push({0xC1, 0xE0, 0x03}); push({0x0C, 0xC3}); push({0x88, 0x42, 0x02});
    push({0x58});
    push({0xC6, 0x42, 0x03, 0x21, 0xC6, 0x42, 0x04, 0xCB, 0xC6, 0x42, 0x05, 0x80, 0xC6, 0x42, 0x06, 0xE3, 0xC6, 0x42, 0x07, 0xF8});
    push({0xC6, 0x42, 0x08, 0x4C, 0x88, 0x42, 0x0A, 0xC6, 0x42, 0x0B, 0x1E});
    push({0x83, 0xF9, 0x05}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m5 = c.size() - 4;
    push({0xC6, 0x42, 0x09, 0x8B}); done_jmps.push_back(emit_jmp32()); patch32(j_m5, c.size());
    push({0x83, 0xF9, 0x06}); push({0x0F, 0x85, 0,0,0,0}); size_t j_m6 = c.size() - 4;
    push({0xC6, 0x42, 0x09, 0x89}); done_jmps.push_back(emit_jmp32()); patch32(j_m6, c.size());
    push({0xC6, 0x42, 0x09, 0x01});
    done_jmps.push_back(emit_jmp32()); patch32(j_nm, c.size());

    // 13: Control Flow (CALL rel32 / Jcc rel8 / JMP rel8 / JMP rel32 / RET)
    push({0x83, 0xFB, 0x0D}); push({0x0F, 0x85, 0,0,0,0}); size_t j_ncf = c.size() - 4;
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x03});
    push({0x83, 0xF9, 0x03}); push({0x0F, 0x85, 0,0,0,0}); size_t j_nret = c.size() - 4;
    push({0xC6, 0x02, 0xC3}); done_jmps.push_back(emit_jmp32()); patch32(j_nret, c.size());
    push({0x48, 0x8B, 0x44, 0x24, 0x08}); push({0x48, 0x2B, 0x04, 0x24}); push({0x48, 0xFF, 0xC8});
    push({0x48, 0x85, 0xC0}); push({0x0F, 0x8E, 0,0,0,0}); size_t j_nrem = c.size() - 4;
    push({0x52}); push({0x51});
    push({0x48, 0x89, 0xC1}); push({0x48, 0x89, 0xF0}); push({0x31, 0xD2}); push({0x48, 0xF7, 0xF1});
    push({0x48, 0xFF, 0xC2}); push({0x48, 0x6B, 0xD2, (uint8_t)SLOT_B}); push({0x48, 0x89, 0xD0});
    push({0x59}); push({0x5A});
    push({0x83, 0xF9, 0x00}); push({0x0F, 0x85, 0,0,0,0}); size_t j_ncall = c.size() - 4;
    push({0x83, 0xE8, 0x05}); push({0xC6, 0x02, 0xE8}); push({0x89, 0x42, 0x01});
    done_jmps.push_back(emit_jmp32()); patch32(j_ncall, c.size());
    push({0x83, 0xE8, 0x02}); push({0x3D, 0x78, 0x00, 0x00, 0x00});
    push({0x0F, 0x87, 0,0,0,0}); size_t j_big = c.size() - 4;
    push({0x83, 0xF9, 0x02}); push({0x0F, 0x84, 0,0,0,0}); size_t j_jmp = c.size() - 4;
    push({0x50}); push({0xB8, 0x74, 0x75, 0x72, 0x78});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x03}); push({0xC1, 0xE1, 0x03});
    push({0xD3, 0xE8}); push({0x88, 0x02}); push({0x58}); push({0x88, 0x42, 0x01});
    done_jmps.push_back(emit_jmp32()); patch32(j_jmp, c.size());
    push({0xC6, 0x02, 0xEB}); push({0x88, 0x42, 0x01});
    done_jmps.push_back(emit_jmp32()); patch32(j_big, c.size());
    push({0x83, 0xE8, 0x03}); push({0xC6, 0x02, 0xE9}); push({0x89, 0x42, 0x01});
    done_jmps.push_back(emit_jmp32()); patch32(j_nrem, c.size());
    push({0xC6, 0x02, 0xC3}); done_jmps.push_back(emit_jmp32()); patch32(j_ncf, c.size());

    // 14: IMM8 ALU
    push({0x83, 0xFB, 0x0E}); push({0x0F, 0x85, 0,0,0,0}); size_t j_ni = c.size() - 4;
    push({0x48, 0xB8, 0xC0, 0xE8, 0xF0, 0xC8, 0xE0, 0xF8, 0xF0, 0xC0});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x06}); push({0x83, 0xE1, 0x07}); push({0xC1, 0xE1, 0x03});
    push({0x48, 0xD3, 0xE8}); push({0x0F, 0xB6, 0xC0});
    push({0x89, 0xF1}); push({0x83, 0xE1, 0x07}); push({0x09, 0xC8});
    push({0xC1, 0xE0, 0x10}); push({0x0D, 0x49, 0x83, 0,0});
    push({0x89, 0xF1}); push({0xC1, 0xE9, 0x09}); push({0x81, 0xE1, 0xFF, 0,0,0});
    push({0xC1, 0xE1, 0x18}); push({0x09, 0xC8}); push({0x89, 0x02});
    patch32(j_ni, c.size());

    size_t done = c.size();
    for (size_t jp : done_jmps) patch32(jp, done);
    push({0x5A}); push({0x59}); push({0xC3});

    size_t skip = c.size();
    patch32(jz_disp, skip);
    while (c.size() & 3) c.push_back(0x90);
    uint32_t emit_end = (uint32_t)c.size();
    memcpy(&c[emit_imm], &emit_end, 4);
    memcpy(a.base, c.data(), c.size());
    a.emit_sz = emit_end; a.live_end = emit_end + SLOT_B; a.base[a.live_end] = 0xC3;
    return emit_end;
}

struct Organism {
    FullArena a; CpuRegs regs; uint8_t prev_pred = 0;
    size_t err = 0, age = 0; ExactEProcess ep_vs_lead; uint64_t spawn_id = 1;
    explicit Organism(size_t tail_pages = 1) : a(tail_pages) {}
};

static void self_mutate_full(Organism& dst, const Organism& src, uint8_t b) {
    dst.a.copy_from(src.a); dst.regs = src.regs;
    uint64_t g = hw_entropy();
    int ned = 1 + (int)__builtin_ctzll(g | 1ULL);
    for (int k = 0; k < ned; ++k) {
        size_t ns = (dst.a.live_end - dst.a.emit_sz) / SLOT_B;
        uint64_t r = hw_entropy();
        if (ns == 0 || ((r & 1U) == 0 && ns < (dst.a.mem_off - dst.a.emit_sz) / (SLOT_B * 2))) {
            dst.a.ensure_code_room(SLOT_B);
            memset(dst.a.base + dst.a.live_end, 0x90, SLOT_B);
            dst.a.live_end += SLOT_B; dst.a.base[dst.a.live_end] = 0xC3; ns++;
        }
        call_fast(dst.a, b, 1, ns, &dst.regs);
        dst.regs = src.regs;
    }
}

static void print_stats(const FullArena& a) {
    int n_bin=0,n_cmov=0,n_un=0,n_sh=0,n_bit=0,n_rr=0,n_mem=0,n_cf=0,n_imm=0,n_nop=0;
    for (size_t off = a.emit_sz; off < a.live_end; off += SLOT_B) {
        uint8_t b0 = a.base[off], b1 = a.base[off+1];
        if (b0==0x90) n_nop++;
        else if (b0==0xE8||b0==0xE9||b0==0xEB||b0==0xC3||b0==0x74||b0==0x75||b0==0x72||b0==0x78) n_cf++;
        else if (b0==0xF3 || (b0==0x4D&&b1==0x0F&&a.base[off+2]==0xAF) || (b0==0x49&&b1==0x0F&&a.base[off+2]>=0xC8&&a.base[off+2]<=0xCF)) n_bit++;
        else if ((b0==0x4C&&b1==0x89) || (b0==0x44&&b1==0x89)) n_mem++;
        else if (b0==0x49&&b1==0x83) n_imm++;
        else if (b0==0x4D&&b1==0x0F) n_cmov++;
        else if (b0==0x4D) n_bin++;
        else if (b0==0x49&&b1==0x0F) n_rr++;
        else if (b0==0x49&&b1==0xC1) n_sh++;
        else if (b0==0x49) n_un++;
    }
    size_t touched = 0;
    for (size_t i = a.mem_off; i < a.cap; ++i) if (a.base[i] != 0) touched++;
    printf("    isa: bin=%d cmov=%d un=%d sh=%d bit=%d imm=%d rr=%d mem=%d cf=%d nop=%d | ram=%zuB/%zuB\n",
           n_bin,n_cmov,n_un,n_sh,n_bit,n_imm,n_rr,n_mem,n_cf,n_nop,touched,a.cap-a.mem_off);
}

static void run_colony(const char* name, const std::vector<uint8_t>& bits, size_t K, size_t tail_pages) {
    std::vector<Organism> col; col.reserve(K);
    for (size_t i = 0; i < K; ++i) col.emplace_back(tail_pages);
    emit_full_isa_mutator(col[0].a);
    uint64_t next_id = 1;
    for (size_t i = 1; i < K; ++i) {
        col[i].a.copy_from(col[0].a);
        uint64_t h = hw_entropy();
        int depth = 1 + (int)__builtin_ctzll(h | 1ULL) + (int)__builtin_ctzll((h >> 16) | 1ULL);
        for (int s = 0; s < depth; ++s) { Organism tmp(tail_pages); self_mutate_full(tmp, col[i], 0); col[i].a = std::move(tmp.a); }
        col[i].regs = CpuRegs{}; col[i].spawn_id = next_id++;
    }
    size_t leader = 0, spawns = 0, lchg = 0, ok_mid = 0, tot_mid = 0, ok_tail = 0, tot_tail = 0;
    size_t N = bits.size(), mid = N / 2, tail = N - (N / 5), cur_stk = 0, max_stk = 0;
    std::vector<uint8_t> preds(K), errs(K);

    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t + 1 < N; ++t) {
        uint8_t b = bits[t], tgt = bits[t + 1];
        for (size_t i = 0; i < K; ++i) {
            auto& x = col[i];
            size_t ns = (x.a.live_end - x.a.emit_sz) / SLOT_B;
            uint8_t p = call_fast(x.a, b, 0, ns, &x.regs);
            uint8_t e = (p ^ tgt) & 1U;
            x.prev_pred = p; preds[i] = p; errs[i] = e; x.err += e; x.age++;
        }
        uint8_t lp = preds[leader], le = errs[leader];
        if (!le) { cur_stk++; if (cur_stk > max_stk) max_stk = cur_stk; } else cur_stk = 0;
        if (t >= mid && t < tail) { ok_mid += !le; tot_mid++; }
        if (t >= tail) { ok_tail += !le; tot_tail++; }

        uint64_t bl_t = 64 - __builtin_clzll(t + 1ULL), min_age = bl_t * bl_t;
        size_t new_leader = leader, worst_i = K;
        for (size_t i = 0; i < K; ++i) {
            if (i == leader) continue;
            auto& x = col[i];
            if (preds[i] != lp) {
                x.ep_vs_lead.update(errs[i] < le);
                __uint128_t T = (__uint128_t)x.spawn_id * (x.spawn_id + 1ULL);
                if (new_leader == leader && x.ep_vs_lead.w > x.ep_vs_lead.l && x.ep_vs_lead.geq_u128(T)) new_leader = i;
            }
            if (x.age >= min_age && (worst_i == K || (__uint128_t)x.err * col[worst_i].age > (__uint128_t)col[worst_i].err * x.age)) worst_i = i;
        }
        if (new_leader != leader) { leader = new_leader; lchg++; for (auto& y : col) y.ep_vs_lead.reset(); }
        if (le && worst_i < K && worst_i != leader) {
            uint64_t r = hw_entropy(); size_t c1 = r % K, c2 = (r >> 16) % K;
            size_t parent = ((__uint128_t)col[c1].err * col[c2].age <= (__uint128_t)col[c2].err * col[c1].age) ? c1 : c2;
            self_mutate_full(col[worst_i], col[parent], b);
            col[worst_i].prev_pred = col[parent].prev_pred;
            col[worst_i].err = 0; col[worst_i].age = 0; col[worst_i].ep_vs_lead.reset();
            col[worst_i].spawn_id = next_id++; spawns++;
        }
    }
    size_t slots = (col[leader].a.live_end - col[leader].a.emit_sz) / SLOT_B;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%-14s %2zuKB mid=%6.2f%% tail=%6.2f%% slots=%2zu spn=%6zu lchg=%2zu stk=%6zu %.0fms\n",
           name, tail_pages * 4,
           tot_mid ? 100.0*ok_mid/tot_mid : 0.0, tot_tail ? 100.0*ok_tail/tot_tail : 0.0,
           slots, spawns, lchg, max_stk, ms);
    print_stats(col[leader].a);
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
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b;
}
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size() < n && in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}

int main() {
    printf("=== EXP-1344: FULL-ISA IN-RWX SOVEREIGNTY (ALL x86-64 PRIMITIVES FROM TICK 0) ===\n\n");
    run_colony("NOT1",         make_not1(200000),              256, 1);
    run_colony("Period5",      make_period5(200000),           256, 1);
    run_colony("XOR_d3",       make_xor_d3(200000, 303),       256, 1);
    run_colony("StickyDyck12", make_sticky_dyck(200000, 9998), 256, 1);
    run_colony("WhiteNoise",   make_wn(200000, 777777),        256, 16);
    run_colony("Wiki_400k_64", make_wiki("data/real_wikipedia_stream.txt", 400000), 256, 16);
    return 0;
}
