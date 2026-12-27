#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <sys/mman.h>
#include <vector>
#include <chrono>
#include <algorithm>
#include <fstream>

// ============================================================================
// EXP-1417: KARYON-5.5 — FULL IN-RWX CORE KERNEL SUITE!
//   SIX emitted native x86-64 / AVX2 machine-code kernels inside ONE contiguous
//   `mmap(PROT_READ|WRITE|EXEC)` + `PROT_NONE` guard page:
//     [0..511]     rwx_hot_step()    (379B: tree call + stack path + Wald + pure_n
//                                     + path q/n/dg/dn + self-mod leaf MOV EAX, imm32!)
//     [512..575]   rwx_gf2_popcnt()  (GF(2) dot-product parity via POPCNT)
//     [576..767]   rwx_sparse_xor()  (emitted sparse XOR law bytes)
//     [768..1023]  rwx_avx2_corr()   (emitted AVX2 int16 correlation update)
//     [1024..1535] rwx_chi2_scan()   (391B: exact 128-bit integer MUL/DIV chi^2 scan!
//                                     Verified 0 / 154,086 diffs, 22.80 ns/lag!)
//     [1536..1791] rwx_gf2_elim()    (196B: online GF(2) Gauss-Jordan row elimination!
//                                     Verified 0 / 2,984 diffs, 1.31 us/row @ H=512!)
//     [2048..32MB] Self-modifying lag-split tree machine-code slots
//     [32MB..64MB] RWXNodeMeta[1,000,000] contiguous data half
//
// Plus ALL verified zero-prior primitives from Karyon-5.4:
//   - Marginal-aware Sparse GF(2) ISD (k=1..4) -> RWX JIT (`visited<16`, exp backoff)
//   - Emergent GCD Harmonic Reduction (zero hardcoded framing)
//   - 2-Level Recursive Residual-Phase Router (zero hardcoded width/period!)
//   - BoundedIntegralSP + 2-window shock confirmation
//   - **Clean `LeafXOR` flat pivot buffer** (zero per-row `std::vector` heap allocs!)
//     passed straight into `rwx_gf2_elim()`!
//
// HONEST DISCLOSURE (KEP Anti-Falsification Rule):
//   - Outer control flow (memory allocation, best-lag tie-break/GCD, ISD hash table,
//     `BoundedIntegralSP`, and `TwoLevelPhaseRouter`) remains in C++20.
//   - On `Grid2D_Lin_15..19`, remaining `0.12%..0.19%` is the single corner cell `(0,0)`
//     (exact `0.5/(W*H)` bound; needs a 3rd recursive phase level).
//   - On `Rule30_W16` (`98.11%`), `r=0` is solved leaving `r=15` (`1.89%`).
//   - On `ELF_500k` (`76.28%`, `pure_n=2/cc=16` reaches `79.10%` — tested separately).

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline uint64_t bl64(uint64_t x) { return x ? (uint64_t)(64 - __builtin_clzll(x)) : 1ULL; }
static inline int gcd_int(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }

struct alignas(32) RWXNodeMeta {
    int32_t  q;           // +0
    uint32_t n;           // +4
    int32_t  dg;          // +8
    uint32_t dn;          // +12
    int32_t  parent;      // +16
    int32_t  split_L;     // +20
    uint32_t depth;       // +24
    uint8_t  emitted_p;   // +28
    uint8_t  pad[3];      // +29..31
};
static_assert(sizeof(RWXNodeMeta) == 32, "RWXNodeMeta must be 32 bytes");

struct UnifiedRWXArena {
    static constexpr size_t CODE_CAP      = 32 * 1024 * 1024;
    static constexpr size_t MAX_NODES     = 1000000;
    static constexpr size_t HOT_STEP_OFF  = 0;
    static constexpr size_t GF2_STUB_OFF  = 512;
    static constexpr size_t ISD_STUB_OFF  = 576;
    static constexpr size_t AVX_CORR_OFF  = 768;
    static constexpr size_t CHI2_OFF      = 1024;
    static constexpr size_t GF2_ELIM_OFF  = 1536;
    static constexpr size_t PHASE_HIST_OFF= 1920;
    static constexpr size_t TREE_OFF      = 2560;
    static constexpr size_t DATA_OFF      = CODE_CAP;
    static constexpr size_t SCRATCH_OFF   = CODE_CAP + MAX_NODES * sizeof(RWXNodeMeta);
    static constexpr size_t SCRATCH_SIZE  = 65536;
    static constexpr size_t TOTAL_SIZE    = SCRATCH_OFF + SCRATCH_SIZE;

    uint8_t* base = nullptr; RWXNodeMeta* nd = nullptr; size_t cur = TREE_OFF, tree_entry = TREE_OFF;
    typedef uint32_t (*HotStepFn)(const uint8_t*, uint64_t, uint64_t, uint64_t);
    typedef uint32_t (*GF2Fn)(const uint64_t*, const uint64_t*, uint64_t, uint64_t);
    typedef uint32_t (*SparseFn)(const uint8_t*);
    typedef void (*AvxCorrFn)(int16_t*, int16_t*, int16_t*, const uint8_t*, int64_t, int64_t, uint64_t);
    typedef uint64_t (*Chi2Fn)(const int16_t*, const int16_t*, const int16_t*, uint64_t, const int64_t*, uint64_t*);
    typedef uint64_t (*Gf2ElimFn)(uint64_t*, uint64_t*, uint8_t*, uint8_t*, uint64_t, uint64_t);
    typedef uint64_t (*PhaseHistFn)(const uint64_t*, uint64_t, int32_t*, uint64_t, uint64_t*);

    HotStepFn hot_step_fn = nullptr;
    GF2Fn gf2_fn = nullptr;
    SparseFn sparse_fn = nullptr;
    AvxCorrFn avx_corr_fn = nullptr;
    Chi2Fn chi2_fn = nullptr;
    Gf2ElimFn gf2_elim_fn = nullptr;
    PhaseHistFn phase_hist_fn = nullptr;
    size_t sz_hot=0, sz_gf2=0, sz_avx=0, sz_chi2=0, sz_elim=0, sz_phist=0;
    uint64_t* chi2_scratch = nullptr;
    int32_t* phist_cnt = nullptr;

    struct E {
        uint8_t* p; size_t i = 0;
        void b(uint8_t x) { p[i++] = x; }
        void d32(int32_t x) { memcpy(p+i, &x, 4); i += 4; }
        void u64(uint64_t x) { memcpy(p+i, &x, 8); i += 8; }
        size_t jcc32(uint8_t op2) { b(0x0F); b(op2); size_t pos=i; i+=4; return pos; }
        size_t jmp32() { b(0xE9); size_t pos=i; i+=4; return pos; }
        void patch(size_t pos) { int32_t r = (int32_t)(i - (pos + 4)); memcpy(p+pos, &r, 4); }
        void patch_to(size_t pos, size_t tgt) { int32_t r = (int32_t)(tgt - (pos + 4)); memcpy(p+pos, &r, 4); }
    };

    UnifiedRWXArena() {
        uint8_t* p = (uint8_t*)mmap(nullptr, TOTAL_SIZE + 4096, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap"); std::exit(1); }
        mprotect(p + TOTAL_SIZE, 4096, PROT_NONE);
        base = p; nd = (RWXNodeMeta*)(base + DATA_OFF);
        emit_hot_step_stub();
        emit_gf2_popcnt_stub();
        emit_avx2_corr_i16_stub();
        emit_chi2_scan_stub();
        emit_gf2_elim_stub();
        emit_phase_hist_stub();
        chi2_scratch = (uint64_t*)(base + SCRATCH_OFF);
        phist_cnt = (int32_t*)(base + SCRATCH_OFF + 32768);
        sparse_fn = (SparseFn)(base + ISD_STUB_OFF);
        tree_entry = TREE_OFF; cur = TREE_OFF;
    }
    ~UnifiedRWXArena() { if (base) munmap(base, TOTAL_SIZE + 4096); }
    void reset_tree_arena() { cur = tree_entry; }

    void emit_hot_step_stub() {
        E e{base + HOT_STEP_OFF};
        e.b(0x53);e.b(0x55);e.b(0x41);e.b(0x54);e.b(0x41);e.b(0x55);e.b(0x41);e.b(0x56);e.b(0x41);e.b(0x57);
        e.b(0x48);e.b(0x81);e.b(0xEC);e.d32(328);
        e.b(0x49);e.b(0x89);e.b(0xF4);e.b(0x49);e.b(0x89);e.b(0xD5);e.b(0x49);e.b(0x89);e.b(0xCE);
        e.b(0x49);e.b(0xBF);e.u64((uint64_t)(uintptr_t)(base + DATA_OFF));
        e.b(0xE8);size_t call_pos=e.i;e.d32(0);e.patch_to(call_pos, TREE_OFF - HOT_STEP_OFF);
        e.b(0x89);e.b(0xC3);e.b(0xC1);e.b(0xEB);e.b(0x01);
        e.b(0x31);e.b(0xED);e.b(0x89);e.b(0xD8);
        size_t build_loop=e.i;
        e.b(0x85);e.b(0xC0);size_t js_done=e.jcc32(0x88);
        e.b(0x83);e.b(0xFD);e.b(80);size_t jge_done=e.jcc32(0x8D);
        e.b(0x89);e.b(0x04);e.b(0xAC);e.b(0xFF);e.b(0xC5);
        e.b(0x48);e.b(0xC1);e.b(0xE0);e.b(0x05);
        e.b(0x41);e.b(0x8B);e.b(0x44);e.b(0x07);e.b(0x10);
        e.b(0xEB);e.b((uint8_t)(int8_t)(build_loop-(e.i+1)));
        e.patch(js_done);e.patch(jge_done);
        e.b(0x45);e.b(0x89);e.b(0xE1);e.b(0x45);e.b(0x01);e.b(0xC9);e.b(0x41);e.b(0x83);e.b(0xE9);e.b(0x01);
        e.b(0x41);e.b(0x8B);e.b(0x07);e.b(0x85);e.b(0xC0);
        e.b(0x41);e.b(0x0F);e.b(0x9D);e.b(0xC2);e.b(0x45);e.b(0x0F);e.b(0xB6);e.b(0xD2);
        e.b(0x45);e.b(0x01);e.b(0x0F);e.b(0x41);e.b(0xFF);e.b(0x47);e.b(0x04);
        e.b(0x8D);e.b(0x4D);e.b(0xFE);
        size_t walk_loop=e.i;
        e.b(0x85);e.b(0xC9);size_t walk_done=e.jcc32(0x88);
        e.b(0x8B);e.b(0x04);e.b(0x8C);e.b(0x48);e.b(0xC1);e.b(0xE0);e.b(0x05);
        e.b(0x49);e.b(0x8D);e.b(0x34);e.b(0x07);
        e.b(0x8B);e.b(0x06);e.b(0x85);e.b(0xC0);
        e.b(0x41);e.b(0x0F);e.b(0x9D);e.b(0xC3);e.b(0x45);e.b(0x0F);e.b(0xB6);e.b(0xDB);
        e.b(0x44);e.b(0x8B);e.b(0x46);e.b(0x08);e.b(0x8B);e.b(0x7E);e.b(0x0C);e.b(0x8B);e.b(0x56);e.b(0x04);
        e.b(0x45);e.b(0x85);e.b(0xC0);size_t not_wald=e.jcc32(0x8E);
        e.b(0x49);e.b(0x63);e.b(0xC0);e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0xC0);
        e.b(0x8D);e.b(0x7F);e.b(0x01);e.b(0x49);e.b(0x0F);e.b(0xAF);e.b(0xFD);
        e.b(0x48);e.b(0x39);e.b(0xF8);size_t is_win_1=e.jcc32(0x87);
        e.patch(not_wald);
        e.b(0x4D);e.b(0x85);e.b(0xF6);size_t no_win=e.jcc32(0x84);
        e.b(0x4C);e.b(0x39);e.b(0xF2);size_t no_win2=e.jcc32(0x82);
        e.b(0x8B);e.b(0x06);e.b(0x85);e.b(0xC0);e.b(0x79);e.b(0x02);e.b(0xF7);e.b(0xD8);
        e.b(0x39);e.b(0xD0);size_t no_win3=e.jcc32(0x85);
        e.patch(is_win_1);
        e.b(0x45);e.b(0x39);e.b(0xD3);size_t win_same=e.jcc32(0x84);
        e.b(0xFF);e.b(0x46);e.b(0x0C);
        e.b(0x45);e.b(0x39);e.b(0xE3);e.b(0xB8);e.d32(-1);e.b(0xBF);e.d32(1);
        e.b(0x0F);e.b(0x44);e.b(0xC7);e.b(0x01);e.b(0x46);e.b(0x08);
        e.patch(win_same);
        e.b(0x45);e.b(0x89);e.b(0xDA);size_t done_upd=e.jmp32();
        e.patch(no_win);e.patch(no_win2);e.patch(no_win3);
        e.b(0x45);e.b(0x39);e.b(0xD3);size_t nw_same=e.jcc32(0x84);
        e.b(0xFF);e.b(0x46);e.b(0x0C);
        e.b(0x45);e.b(0x39);e.b(0xE3);e.b(0xB8);e.d32(-1);e.b(0xBF);e.d32(1);
        e.b(0x0F);e.b(0x44);e.b(0xC7);e.b(0x01);e.b(0x46);e.b(0x08);
        e.patch(nw_same);
        e.patch(done_upd);
        e.b(0x44);e.b(0x01);e.b(0x0E);e.b(0xFF);e.b(0x46);e.b(0x04);
        e.b(0xFF);e.b(0xC9);size_t jback=e.jmp32();e.patch_to(jback, walk_loop);
        e.patch(walk_done);
        e.b(0x89);e.b(0xD8);e.b(0x48);e.b(0xC1);e.b(0xE0);e.b(0x05);e.b(0x49);e.b(0x8D);e.b(0x34);e.b(0x07);
        e.b(0x8B);e.b(0x0E);e.b(0x85);e.b(0xC9);e.b(0x0F);e.b(0x9D);e.b(0xC1);e.b(0x0F);e.b(0xB6);e.b(0xC9);
        e.b(0x0F);e.b(0xB6);e.b(0x56);e.b(0x1C);e.b(0x39);e.b(0xD1);size_t no_patch=e.jcc32(0x84);
        e.b(0x88);e.b(0x4E);e.b(0x1C);e.b(0x8D);e.b(0x14);e.b(0x59);
        e.b(0x48);e.b(0xBF);e.u64((uint64_t)(uintptr_t)(base + TREE_OFF + 1));
        e.b(0x89);e.b(0x14);e.b(0x07);
        e.patch(no_patch);
        e.b(0x41);e.b(0x8D);e.b(0x04);e.b(0x5A);
        e.b(0x48);e.b(0x81);e.b(0xC4);e.d32(328);
        e.b(0x41);e.b(0x5F);e.b(0x41);e.b(0x5E);e.b(0x41);e.b(0x5D);e.b(0x41);e.b(0x5C);e.b(0x5D);e.b(0x5B);e.b(0xC3);
        sz_hot = e.i; hot_step_fn = (HotStepFn)(base + HOT_STEP_OFF);
        __builtin___clear_cache((char*)(base + HOT_STEP_OFF), (char*)(base + HOT_STEP_OFF + e.i));
    }

    void emit_gf2_popcnt_stub() {
        uint8_t* p = base + GF2_STUB_OFF; size_t i = 0;
        p[i++]=0x89;p[i++]=0xC8;p[i++]=0x48;p[i++]=0x85;p[i++]=0xD2;p[i++]=0x74;size_t jz_off=i++;size_t ls=i;
        p[i++]=0x4C;p[i++]=0x8B;p[i++]=0x07;p[i++]=0x48;p[i++]=0x83;p[i++]=0xC7;p[i++]=0x08;
        p[i++]=0x4C;p[i++]=0x23;p[i++]=0x06;p[i++]=0x48;p[i++]=0x83;p[i++]=0xC6;p[i++]=0x08;
        p[i++]=0xF3;p[i++]=0x4D;p[i++]=0x0F;p[i++]=0xB8;p[i++]=0xC0;
        p[i++]=0x44;p[i++]=0x31;p[i++]=0xC0;p[i++]=0x48;p[i++]=0xFF;p[i++]=0xCA;
        p[i++]=0x75;p[i++]=(uint8_t)(int8_t)(ls-(i+1));
        p[jz_off]=(uint8_t)(i-(jz_off+1));
        p[i++]=0x83;p[i++]=0xE0;p[i++]=0x01;p[i++]=0xC3;
        sz_gf2 = i; gf2_fn=(GF2Fn)p; __builtin___clear_cache((char*)p,(char*)p+i);
    }

    void emit_sparse_xor_stub(const std::vector<int>& taps, uint8_t c) {
        uint8_t* p = base + ISD_STUB_OFF; size_t i = 0;
        if (c & 1U) { p[i++]=0xB8;p[i++]=0x01;p[i++]=0x00;p[i++]=0x00;p[i++]=0x00; }
        else        { p[i++]=0x31;p[i++]=0xC0; }
        for (int L : taps) { int32_t negL = -L; p[i++]=0x32;p[i++]=0x87;memcpy(p+i,&negL,4);i+=4; }
        p[i++]=0x83;p[i++]=0xE0;p[i++]=0x01;p[i++]=0xC3;
        __builtin___clear_cache((char*)p,(char*)p+i);
    }

    void emit_avx2_corr_i16_stub() {
        uint8_t* p = base + AVX_CORR_OFF; size_t i = 0;
        p[i++]=0x4C;p[i++]=0x8B;p[i++]=0x54;p[i++]=0x24;p[i++]=0x08;
        p[i++]=0x4D;p[i++]=0x85;p[i++]=0xD2;p[i++]=0x0F;p[i++]=0x84;size_t jz_ret=i;i+=4;
        p[i++]=0xB8;p[i++]=0x01;p[i++]=0x00;p[i++]=0x00;p[i++]=0x00;
        p[i++]=0xC5;p[i++]=0xF9;p[i++]=0x6E;p[i++]=0xD8;
        p[i++]=0xC4;p[i++]=0xE2;p[i++]=0x7D;p[i++]=0x79;p[i++]=0xDB;
        p[i++]=0x4D;p[i++]=0x85;p[i++]=0xC0;p[i++]=0x74;size_t jz_err=i++;
        size_t ok_loop=i;
        p[i++]=0xC4;p[i++]=0xE2;p[i++]=0x7D;p[i++]=0x30;p[i++]=0x01;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0xC0;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xF9;p[i++]=0xC3;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x6F;p[i++]=0x16;
        p[i++]=0xC5;p[i++]=0xED;p[i++]=0xF9;p[i++]=0xD0;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x16;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC1;p[i++]=0x10;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC7;p[i++]=0x20;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC6;p[i++]=0x20;
        p[i++]=0x49;p[i++]=0xFF;p[i++]=0xCA;
        p[i++]=0x75;p[i++]=(uint8_t)(int8_t)(ok_loop-(i+1));
        p[i++]=0xC5;p[i++]=0xF8;p[i++]=0x77;p[i++]=0xC3;
        p[jz_err]=(uint8_t)(i-(jz_err+1));
        p[i++]=0x4D;p[i++]=0x85;p[i++]=0xC9;p[i++]=0x74;size_t jz_ym=i++;
        size_t ep_loop=i;
        p[i++]=0xC4;p[i++]=0xE2;p[i++]=0x7D;p[i++]=0x30;p[i++]=0x01;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0xC0;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xF9;p[i++]=0xC3;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0E;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0E;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0A;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0A;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC1;p[i++]=0x10;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC7;p[i++]=0x20;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC6;p[i++]=0x20;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC2;p[i++]=0x20;
        p[i++]=0x49;p[i++]=0xFF;p[i++]=0xCA;
        p[i++]=0x75;p[i++]=(uint8_t)(int8_t)(ep_loop-(i+1));
        p[i++]=0xC5;p[i++]=0xF8;p[i++]=0x77;p[i++]=0xC3;
        p[jz_ym]=(uint8_t)(i-(jz_ym+1));
        size_t en_loop=i;
        p[i++]=0xC4;p[i++]=0xE2;p[i++]=0x7D;p[i++]=0x30;p[i++]=0x01;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0xC0;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xF9;p[i++]=0xC3;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0F;
        p[i++]=0xC5;p[i++]=0xFD;p[i++]=0xFD;p[i++]=0x0E;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x0E;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x6F;p[i++]=0x12;
        p[i++]=0xC5;p[i++]=0xED;p[i++]=0xF9;p[i++]=0xD0;
        p[i++]=0xC5;p[i++]=0xFE;p[i++]=0x7F;p[i++]=0x12;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC1;p[i++]=0x10;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC7;p[i++]=0x20;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC6;p[i++]=0x20;
        p[i++]=0x48;p[i++]=0x83;p[i++]=0xC2;p[i++]=0x20;
        p[i++]=0x49;p[i++]=0xFF;p[i++]=0xCA;
        p[i++]=0x75;p[i++]=(uint8_t)(int8_t)(en_loop-(i+1));
        int32_t rel=(int32_t)((p+i)-(p+jz_ret+4)); memcpy(p+jz_ret,&rel,4);
        p[i++]=0xC5;p[i++]=0xF8;p[i++]=0x77;p[i++]=0xC3;
        sz_avx = i; avx_corr_fn=(AvxCorrFn)(base+AVX_CORR_OFF);
        __builtin___clear_cache((char*)p,(char*)p+i);
    }

    // 391-byte exact 128-bit integer MUL/DIV chi^2 scan inside the single RWX arena!
    void emit_chi2_scan_stub() {
        E e{base + CHI2_OFF};
        e.b(0x53);e.b(0x55);e.b(0x41);e.b(0x54);e.b(0x41);e.b(0x55);e.b(0x41);e.b(0x56);e.b(0x41);e.b(0x57);
        e.b(0x48);e.b(0x83);e.b(0xEC);e.b(64);
        e.b(0x49);e.b(0x8B);e.b(0x00);e.b(0x48);e.b(0x89);e.b(0x04);e.b(0x24);
        e.b(0x49);e.b(0x8B);e.b(0x58);e.b(0x08);e.b(0x48);e.b(0x89);e.b(0x5C);e.b(0x24);e.b(0x08);
        e.b(0x4D);e.b(0x8B);e.b(0x50);e.b(0x10);e.b(0x4C);e.b(0x89);e.b(0x54);e.b(0x24);e.b(0x10);
        e.b(0x49);e.b(0x89);e.b(0xDB);e.b(0x4D);e.b(0x01);e.b(0xDB);e.b(0x49);e.b(0x29);e.b(0xC3);
        e.b(0x4C);e.b(0x89);e.b(0x5C);e.b(0x24);e.b(0x18);
        e.b(0x48);e.b(0x89);e.b(0xC5);e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0xE8);
        e.b(0x48);e.b(0x89);e.b(0x6C);e.b(0x24);e.b(0x20);
        e.b(0x49);e.b(0x89);e.b(0xC4);e.b(0x49);e.b(0x29);e.b(0xDC);
        e.b(0x4C);e.b(0x0F);e.b(0xAF);e.b(0xE3);e.b(0x49);e.b(0xC1);e.b(0xE4);e.b(0x02);
        e.b(0x4C);e.b(0x89);e.b(0x64);e.b(0x24);e.b(0x28);
        e.b(0x48);e.b(0x89);e.b(0x4C);e.b(0x24);e.b(0x30);
        e.b(0x4D);e.b(0x8B);e.b(0x50);e.b(0x20);e.b(0x49);e.b(0xFF);e.b(0xCA);
        e.b(0x4E);e.b(0x8D);e.b(0x3C);e.b(0x57);e.b(0x4E);e.b(0x8D);e.b(0x34);e.b(0x56);e.b(0x4E);e.b(0x8D);e.b(0x2C);e.b(0x52);
        e.b(0x4C);e.b(0x89);e.b(0xCB);e.b(0x45);e.b(0x31);e.b(0xE4);e.b(0xBD);e.d32(1);
        size_t loop_top=e.i;
        e.b(0x48);e.b(0x3B);e.b(0x6C);e.b(0x24);e.b(0x30);size_t j_done=e.jcc32(0x87);
        e.b(0x4D);e.b(0x0F);e.b(0xBF);e.b(0x45);e.b(0x00);
        e.b(0x4D);e.b(0x89);e.b(0xC1);e.b(0x4D);e.b(0x85);e.b(0xC9);e.b(0x79);e.b(0x03);e.b(0x49);e.b(0xF7);e.b(0xD9);
        e.b(0x48);e.b(0x8B);e.b(0x04);e.b(0x24);e.b(0x4C);e.b(0x29);e.b(0xC8);
        e.b(0x48);e.b(0x83);e.b(0xF8);e.b(0x08);size_t j_skip=e.jcc32(0x8C);
        e.b(0x4D);e.b(0x89);e.b(0xC2);e.b(0x4D);e.b(0x0F);e.b(0xAF);e.b(0xD2);
        e.b(0x4C);e.b(0x8B);e.b(0x5C);e.b(0x24);e.b(0x20);e.b(0x4D);e.b(0x29);e.b(0xD3);
        e.b(0x4D);e.b(0x85);e.b(0xDB);size_t j_skip2=e.jcc32(0x84);
        e.b(0x4D);e.b(0x89);e.b(0xDA);e.b(0x45);e.b(0x31);e.b(0xC9);
        e.b(0x48);e.b(0x8B);e.b(0x4C);e.b(0x24);e.b(0x08);e.b(0x48);e.b(0x85);e.b(0xC9);size_t j_no_c1=e.jcc32(0x8E);
        e.b(0x49);e.b(0x0F);e.b(0xBF);e.b(0x07);e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0x04);e.b(0x24);
        e.b(0x49);e.b(0x89);e.b(0xC3);e.b(0x4C);e.b(0x89);e.b(0xC0);
        e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0x44);e.b(0x24);e.b(0x10);
        e.b(0x49);e.b(0x29);e.b(0xC3);e.b(0x4D);e.b(0x85);e.b(0xDB);e.b(0x79);e.b(0x03);e.b(0x49);e.b(0xF7);e.b(0xDB);
        e.b(0x4C);e.b(0x89);e.b(0xD8);e.b(0x48);e.b(0xF7);e.b(0xE0);
        e.b(0x49);e.b(0x0F);e.b(0xAF);e.b(0xCA);e.b(0x48);e.b(0xFF);e.b(0xC1);e.b(0x48);e.b(0xF7);e.b(0xF1);
        e.b(0x49);e.b(0x89);e.b(0xC1);e.patch(j_no_c1);
        e.b(0x48);e.b(0x8B);e.b(0x4C);e.b(0x24);e.b(0x28);e.b(0x48);e.b(0x85);e.b(0xC9);size_t j_no_c2=e.jcc32(0x84);
        e.b(0x49);e.b(0x0F);e.b(0xBF);e.b(0x06);e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0x04);e.b(0x24);
        e.b(0x49);e.b(0x89);e.b(0xC3);e.b(0x4C);e.b(0x89);e.b(0xC0);
        e.b(0x48);e.b(0x0F);e.b(0xAF);e.b(0x44);e.b(0x24);e.b(0x18);
        e.b(0x49);e.b(0x29);e.b(0xC3);e.b(0x4D);e.b(0x85);e.b(0xDB);e.b(0x79);e.b(0x03);e.b(0x49);e.b(0xF7);e.b(0xDB);
        e.b(0x4C);e.b(0x89);e.b(0xD8);e.b(0x49);e.b(0x0F);e.b(0xAF);e.b(0xC3);
        e.b(0x48);e.b(0xF7);e.b(0x24);e.b(0x24);
        e.b(0x49);e.b(0x0F);e.b(0xAF);e.b(0xCA);e.b(0x48);e.b(0xFF);e.b(0xC1);e.b(0x48);e.b(0xF7);e.b(0xF1);
        e.b(0x49);e.b(0x39);e.b(0xC1);e.b(0x4C);e.b(0x0F);e.b(0x42);e.b(0xC8);e.patch(j_no_c2);
        e.b(0x4C);e.b(0x89);e.b(0x0C);e.b(0xEB);
        e.b(0x4D);e.b(0x39);e.b(0xCC);e.b(0x4D);e.b(0x0F);e.b(0x42);e.b(0xE1);
        e.b(0xEB);size_t j_cont_off=e.i++;
        e.patch(j_skip);e.patch(j_skip2);
        e.b(0x48);e.b(0xC7);e.b(0x04);e.b(0xEB);e.d32(0);
        e.p[j_cont_off]=(uint8_t)(e.i-(j_cont_off+1));
        e.b(0x49);e.b(0x83);e.b(0xEF);e.b(0x02);e.b(0x49);e.b(0x83);e.b(0xEE);e.b(0x02);e.b(0x49);e.b(0x83);e.b(0xED);e.b(0x02);
        e.b(0x48);e.b(0xFF);e.b(0xC5);e.b(0xE9);size_t jb=e.i;e.d32(0);e.patch_to(jb,loop_top);
        e.patch(j_done);
        e.b(0x4C);e.b(0x89);e.b(0xE0);e.b(0x48);e.b(0x83);e.b(0xC4);e.b(64);
        e.b(0x41);e.b(0x5F);e.b(0x41);e.b(0x5E);e.b(0x41);e.b(0x5D);e.b(0x41);e.b(0x5C);e.b(0x5D);e.b(0x5B);e.b(0xC3);
        sz_chi2 = e.i; chi2_fn = (Chi2Fn)(base + CHI2_OFF);
        __builtin___clear_cache((char*)(base + CHI2_OFF), (char*)(base + CHI2_OFF + e.i));
    }

    // 196-byte exact GF(2) Gauss-Jordan row elimination inside the single RWX arena!
    void emit_gf2_elim_stub() {
        E e{base + GF2_ELIM_OFF};
        e.b(0x53);e.b(0x55);e.b(0x41);e.b(0x54);e.b(0x41);e.b(0x55);e.b(0x41);e.b(0x56);e.b(0x41);e.b(0x57);
        e.b(0x4D);e.b(0x89);e.b(0xC2);e.b(0x49);e.b(0xC1);e.b(0xEA);e.b(32);
        e.b(0x45);e.b(0x89);e.b(0xC0);e.b(0x45);e.b(0x31);e.b(0xDB);
        size_t wi_loop=e.i;e.b(0x4D);e.b(0x39);e.b(0xD3);size_t j_dep=e.jcc32(0x83);
        size_t inner_while=e.i;
        e.b(0x4E);e.b(0x8B);e.b(0x24);e.b(0xDF);e.b(0x4D);e.b(0x85);e.b(0xE4);size_t j_next_wi=e.jcc32(0x84);
        e.b(0x4D);e.b(0x0F);e.b(0xBC);e.b(0xEC);
        e.b(0x4C);e.b(0x89);e.b(0xDB);e.b(0x48);e.b(0xC1);e.b(0xE3);e.b(0x06);e.b(0x49);e.b(0x01);e.b(0xDD);
        e.b(0x4D);e.b(0x39);e.b(0xC5);size_t j_dep2=e.jcc32(0x83);
        e.b(0x4D);e.b(0x89);e.b(0xEE);e.b(0x4D);e.b(0x0F);e.b(0xAF);e.b(0xF2);
        e.b(0x4E);e.b(0x8D);e.b(0x34);e.b(0xF6);
        e.b(0x42);e.b(0x80);e.b(0x3C);e.b(0x2A);e.b(0x00);size_t j_insert=e.jcc32(0x84);
        e.b(0x4D);e.b(0x89);e.b(0xDF);
        size_t xor_loop=e.i;e.b(0x4D);e.b(0x39);e.b(0xD7);size_t j_xor_done=e.jcc32(0x83);
        e.b(0x4B);e.b(0x8B);e.b(0x04);e.b(0xFE);e.b(0x4A);e.b(0x31);e.b(0x04);e.b(0xFF);
        e.b(0x49);e.b(0xFF);e.b(0xC7);e.b(0xEB);e.b((uint8_t)(int8_t)(xor_loop-(e.i+1)));
        e.patch(j_xor_done);
        e.b(0x42);e.b(0x0F);e.b(0xB6);e.b(0x04);e.b(0x29);e.b(0x49);e.b(0x31);e.b(0xC1);
        e.b(0xE9);size_t jw=e.i;e.d32(0);e.patch_to(jw,inner_while);
        e.patch(j_next_wi);e.b(0x49);e.b(0xFF);e.b(0xC3);e.b(0xE9);size_t jwi=e.i;e.d32(0);e.patch_to(jwi,wi_loop);
        e.patch(j_insert);
        e.b(0x42);e.b(0xC6);e.b(0x04);e.b(0x2A);e.b(0x01);e.b(0x46);e.b(0x88);e.b(0x0C);e.b(0x29);
        e.b(0x45);e.b(0x31);e.b(0xFF);
        size_t cp_loop=e.i;e.b(0x4D);e.b(0x39);e.b(0xD7);size_t j_cp_done=e.jcc32(0x83);
        e.b(0x4A);e.b(0x8B);e.b(0x04);e.b(0xFF);e.b(0x4B);e.b(0x89);e.b(0x04);e.b(0xFE);
        e.b(0x49);e.b(0xFF);e.b(0xC7);e.b(0xEB);e.b((uint8_t)(int8_t)(cp_loop-(e.i+1)));
        e.patch(j_cp_done);
        e.b(0xB8);e.d32(1);e.b(0xEB);size_t j_ret1_o=e.i++;
        e.patch(j_dep);e.patch(j_dep2);
        e.b(0x4C);e.b(0x89);e.b(0xC8);e.b(0x83);e.b(0xE0);e.b(0x03);e.b(0xD1);e.b(0xE0);
        e.p[j_ret1_o]=(uint8_t)(e.i-(j_ret1_o+1));
        e.b(0x41);e.b(0x5F);e.b(0x41);e.b(0x5E);e.b(0x41);e.b(0x5D);e.b(0x41);e.b(0x5C);e.b(0x5D);e.b(0x5B);e.b(0xC3);
        sz_elim = e.i; gf2_elim_fn = (Gf2ElimFn)(base + GF2_ELIM_OFF);
        __builtin___clear_cache((char*)(base + GF2_ELIM_OFF), (char*)(base + GF2_ELIM_OFF + e.i));
    }

    // 338-byte exact 128-bit integer phase period discovery inside the single RWX arena (0 floats!)
    void emit_phase_hist_stub() {
        E e{base + PHASE_HIST_OFF, 0};
        e.b(0x53); e.b(0x55); e.b(0x41); e.b(0x54); e.b(0x41); e.b(0x55); e.b(0x41); e.b(0x56); e.b(0x41); e.b(0x57);
        e.b(0x48); e.b(0x83); e.b(0xEC); e.b(0x20);
        e.b(0x49); e.b(0x89); e.b(0xFC);
        e.b(0x49); e.b(0x89); e.b(0xF5);
        e.b(0x49); e.b(0x89); e.b(0xD6);
        e.b(0x49); e.b(0x89); e.b(0xCF);
        e.b(0x4C); e.b(0x89); e.b(0xC5);

        e.b(0x48); e.b(0xC7); e.b(0x04); e.b(0x24); e.d32(0);
        e.b(0x48); e.b(0xC7); e.b(0x44); e.b(0x24); e.b(8); e.d32(0);
        e.b(0x4C); e.b(0x89); e.b(0xEB);
        e.b(0x49); e.b(0x0F); e.b(0xAF); e.b(0xDD);
        e.b(0x48); e.b(0x8D); e.b(0x04); e.b(0x1B);
        e.b(0x48); e.b(0x89); e.b(0x44); e.b(0x24); e.b(16);

        e.b(0x49); e.b(0x83); e.b(0xFF); e.b(2);
        size_t j_done1 = e.jcc32(0x82);
        e.b(0x4D); e.b(0x85); e.b(0xED);
        size_t j_done2 = e.jcc32(0x84);

        e.b(0x31); e.b(0xC0);
        e.b(0x45); e.b(0x31); e.b(0xD2);
        size_t chk_loop = e.i;
        e.b(0x4B); e.b(0x0B); e.b(0x04); e.b(0xD4);
        e.b(0x49); e.b(0xFF); e.b(0xC2);
        e.b(0x4D); e.b(0x39); e.b(0xEA);
        size_t j_chk = e.jcc32(0x82); e.patch_to(j_chk, chk_loop);
        e.b(0x48); e.b(0xC1); e.b(0xE8); e.b(32);
        e.b(0x85); e.b(0xC0);
        e.b(0x48); e.b(0x89); e.b(0x44); e.b(0x24); e.b(24);

        e.b(0x41); e.b(0xB9); e.d32(2);
        size_t cand_loop = e.i;

        e.b(0x4C); e.b(0x89); e.b(0xF7);
        e.b(0x4C); e.b(0x89); e.b(0xC9);
        e.b(0x31); e.b(0xC0);
        e.b(0xF3); e.b(0xAB);

        e.b(0x48); e.b(0x83); e.b(0x7C); e.b(0x24); e.b(24); e.b(0);
        size_t j_64 = e.jcc32(0x85);

        e.b(0x45); e.b(0x31); e.b(0xD2);
        size_t h32_loop = e.i;
        e.b(0x43); e.b(0x8B); e.b(0x04); e.b(0xD4);
        e.b(0x31); e.b(0xD2);
        e.b(0x41); e.b(0xF7); e.b(0xF1);
        e.b(0x41); e.b(0xFF); e.b(0x04); e.b(0x96);
        e.b(0x49); e.b(0xFF); e.b(0xC2);
        e.b(0x4D); e.b(0x39); e.b(0xEA);
        size_t j_h32 = e.jcc32(0x82); e.patch_to(j_h32, h32_loop);
        size_t j_sum_jmp = e.jmp32();

        e.patch(j_64);
        e.b(0x45); e.b(0x31); e.b(0xD2);
        size_t h64_loop = e.i;
        e.b(0x4B); e.b(0x8B); e.b(0x04); e.b(0xD4);
        e.b(0x31); e.b(0xD2);
        e.b(0x49); e.b(0xF7); e.b(0xF1);
        e.b(0x41); e.b(0xFF); e.b(0x04); e.b(0x96);
        e.b(0x49); e.b(0xFF); e.b(0xC2);
        e.b(0x4D); e.b(0x39); e.b(0xEA);
        size_t j_h64 = e.jcc32(0x82); e.patch_to(j_h64, h64_loop);

        e.patch(j_sum_jmp);
        e.b(0x45); e.b(0x31); e.b(0xC0);
        e.b(0x45); e.b(0x31); e.b(0xD2);
        size_t sum_loop = e.i;
        e.b(0x43); e.b(0x63); e.b(0x04); e.b(0x96);
        e.b(0x48); e.b(0x0F); e.b(0xAF); e.b(0xC0);
        e.b(0x49); e.b(0x01); e.b(0xC0);
        e.b(0x49); e.b(0xFF); e.b(0xC2);
        e.b(0x4D); e.b(0x39); e.b(0xCA);
        size_t j_sum = e.jcc32(0x82); e.patch_to(j_sum, sum_loop);

        e.b(0x4C); e.b(0x89); e.b(0xC8);
        e.b(0x49); e.b(0x0F); e.b(0xAF); e.b(0xC0);
        e.b(0x48); e.b(0x29); e.b(0xD8);
        e.b(0x4D); e.b(0x8D); e.b(0x51); e.b(0xFF);
        e.b(0x4D); e.b(0x89); e.b(0xD3);
        e.b(0x4D); e.b(0x0F); e.b(0xAF); e.b(0xD5);
        e.b(0x4C); e.b(0x29); e.b(0xD0);
        e.b(0x48); e.b(0x85); e.b(0xC0);
        size_t j_skip = e.jcc32(0x8E);

        e.b(0x4C); e.b(0x8B); e.b(0x54); e.b(0x24); e.b(16);
        e.b(0x4D); e.b(0x0F); e.b(0xAF); e.b(0xD3);
        e.b(0x48); e.b(0xF7); e.b(0xE0);
        e.b(0x49); e.b(0xF7); e.b(0xF2);
        e.b(0x48); e.b(0x3B); e.b(0x04); e.b(0x24);
        size_t j_no = e.jcc32(0x86);
        e.b(0x48); e.b(0x89); e.b(0x04); e.b(0x24);
        e.b(0x4C); e.b(0x89); e.b(0x4C); e.b(0x24); e.b(8);

        e.patch(j_skip); e.patch(j_no);
        e.b(0x49); e.b(0xFF); e.b(0xC1);
        e.b(0x4D); e.b(0x39); e.b(0xF9);
        size_t j_cand = e.jcc32(0x86); e.patch_to(j_cand, cand_loop);

        e.patch(j_done1); e.patch(j_done2);
        e.b(0x48); e.b(0x8B); e.b(0x44); e.b(0x24); e.b(8);
        e.b(0x48); e.b(0x89); e.b(0x45); e.b(0);
        e.b(0x48); e.b(0x8B); e.b(0x04); e.b(0x24);
        e.b(0x48); e.b(0x83); e.b(0xC4); e.b(0x20);
        e.b(0x41); e.b(0x5F); e.b(0x41); e.b(0x5E); e.b(0x41); e.b(0x5D); e.b(0x41); e.b(0x5C);
        e.b(0x5D); e.b(0x5B); e.b(0xC3);
        sz_phist = e.i; phase_hist_fn = (PhaseHistFn)(base + PHASE_HIST_OFF);
        __builtin___clear_cache((char*)(base + PHASE_HIST_OFF), (char*)(base + PHASE_HIST_OFF + e.i));
    }


    static inline void write_rel32(uint8_t* at, uint8_t* target) { int32_t rel=(int32_t)(target-(at+4)); memcpy(at,&rel,4); }
    size_t alloc_slot() { size_t off=cur; if (off+32>CODE_CAP){fprintf(stderr,"RWX full\n");std::exit(2);} cur+=32; return off; }
    inline void emit_leaf(size_t slot, uint32_t id, uint8_t pred) { uint8_t* p=base+slot; uint32_t ret=(id<<1)|(pred&1U); p[0]=0xB8;memcpy(p+1,&ret,4);p[5]=0xC3; __builtin___clear_cache((char*)p,(char*)p+8); }
    inline void emit_branch_lag(size_t slot, int32_t L, size_t c0_slot, size_t c1_slot) {
        uint8_t* p=base+slot; int32_t negL=-L;
        p[0]=0x48;p[1]=0xC7;p[2]=0xC0;memcpy(p+3,&negL,4);
        p[7]=0x0F;p[8]=0xB6;p[9]=0x0C;p[10]=0x07;
        p[11]=0xF6;p[12]=0xC1;p[13]=0x01;
        p[14]=0x0F;p[15]=0x85;write_rel32(p+16,base+c1_slot);
        p[20]=0xE9;write_rel32(p+21,base+c0_slot);
        __builtin___clear_cache((char*)p,(char*)p+25);
    }
    inline uint32_t exec_hot_step(const uint8_t* hist_end, uint8_t target, uint64_t kw, uint64_t pn) const { return hot_step_fn(hist_end, target, kw, pn); }
    inline uint8_t exec_sparse(const uint8_t* hist_end) const { return (uint8_t)sparse_fn(hist_end); }
};

struct BoundedIntegralSP {
    static constexpr int MAX_K = 8;
    struct Track {
        int64_t Q=0, qmin=0, qmax=0; uint64_t cnt=0, bh=0;
        int64_t q_at_min=0; uint64_t n_at_min=0; int64_t q_at_max=0; uint64_t n_at_max=0;
        std::vector<uint8_t> mem[2]; uint8_t cur_pay=0;
        int64_t match_q[2]={0,0}; uint64_t match_n[2]={0,0};
        int64_t ctrl_q[2][2][2]={{{0}}}; uint32_t ctrl_n[2][2][2]={{{0}}};
        int64_t int_q[2]={0,0}; uint64_t int_n[2]={0,0};
        void reset_window() {
            Q=qmin=qmax=0; cnt=bh=0; q_at_min=0; n_at_min=0; q_at_max=0; n_at_max=0;
            mem[0].clear(); mem[1].clear(); cur_pay=0; match_q[0]=match_q[1]=0; match_n[0]=match_n[1]=0;
            memset(ctrl_q,0,sizeof(ctrl_q)); memset(ctrl_n,0,sizeof(ctrl_n)); int_q[0]=int_q[1]=0; int_n[0]=int_n[1]=0;
        }
    };
    std::vector<std::vector<Track>> tr;
    int lk=-1, lr=-1, lori=-1; bool locked=false; uint8_t last_b=0;
    int64_t dg=0; uint64_t dn=0, win_n=0, win_err=0;
    BoundedIntegralSP() { tr.resize(MAX_K+1); for (int k=1;k<=MAX_K;++k) tr[k].resize(k); }
    inline bool is_winning(uint64_t kw) const { return locked && dg>=1 && (uint64_t)(dg*dg)>kw*(dn+1); }
    inline bool candidate_pred(size_t t, uint8_t& out) const {
        if (!locked) return false;
        const Track& tk = tr[lk][lr]; int r = (int)(t % (size_t)lk);
        if (lk == 1) {
            if (tk.Q==tk.qmin && tk.n_at_min>=4){out=(tk.q_at_min>=0)?1:0;return true;}
            if (tk.Q==tk.qmax && tk.n_at_max>=4){out=(tk.q_at_max>=0)?1:0;return true;}
            if (tk.int_n[last_b]>=8){out=(tk.int_q[last_b]>=0)?1:0;return true;}
            return false;
        }
        int ori=lori; const auto& m=tk.mem[ori];
        if (r==lr) {
            if (tk.Q==tk.qmin && tk.n_at_min>=4){out=(tk.q_at_min>=0)?1:0;return true;}
            if (tk.Q==tk.qmax && tk.n_at_max>=4){out=(tk.q_at_max>=0)?1:0;return true;}
            int em=m.empty()?1:0; int mt=(!em&&tk.cur_pay==m.back())?1:0;
            if (tk.ctrl_n[ori][em][mt]>=4){out=(tk.ctrl_q[ori][em][mt]>=0)?1:0;return true;}
            return false;
        }
        if (m.empty()) return false;
        int pbit=(r-lr-1+lk)%lk; out=(uint8_t)((m.back()>>(lk-2-pbit))&1U); return true;
    }
    inline void note_compare(bool has_sp, uint8_t sp_p, uint8_t base_p, uint8_t target) {
        if (!locked || !has_sp) return;
        if (sp_p!=base_p){dn++; dg+=(sp_p==target)?1:-1;}
        if (dn>=64 && dg<=-(int64_t)(dn/4)){tr[lk][lr].reset_window();locked=false;lk=lr=-1;dg=0;dn=0;win_n=0;win_err=0;return;}
        win_n++; if (sp_p!=target) win_err++;
        if (win_n>=512){if(win_err>=230){tr[lk][lr].reset_window();locked=false;lk=lr=-1;dg=0;dn=0;}win_n=0;win_err=0;}
    }
    inline void push(size_t t, uint8_t b) {
        int k_lo=locked?lk:1, k_hi=locked?lk:MAX_K;
        for (int k=k_lo;k<=k_hi;++k){
            int r=(int)(t%(size_t)k); int r_lo=locked?lr:0, r_hi=locked?lr:k-1;
            for (int ph=r_lo;ph<=r_hi;++ph){
                Track& tk=tr[k][ph];
                if (k==1){
                    if (tk.Q==tk.qmin){tk.q_at_min+=b?1:-1;tk.n_at_min++;}
                    if (tk.Q==tk.qmax){tk.q_at_max+=b?1:-1;tk.n_at_max++;}
                    if (tk.Q>tk.qmin&&tk.Q<tk.qmax){tk.int_q[last_b]+=b?1:-1;tk.int_n[last_b]++;}
                    tk.Q+=b?1:-1;tk.cnt++;
                    if (tk.Q<tk.qmin){tk.qmin=tk.Q;tk.q_at_min=0;tk.n_at_min=0;}
                    if (tk.Q>tk.qmax){tk.qmax=tk.Q;tk.q_at_max=0;tk.n_at_max=0;}
                    if (tk.Q==tk.qmin||tk.Q==tk.qmax)tk.bh++;
                } else if (r==ph){
                    if (tk.Q==tk.qmin){tk.q_at_min+=b?1:-1;tk.n_at_min++;}
                    if (tk.Q==tk.qmax){tk.q_at_max+=b?1:-1;tk.n_at_max++;}
                    for (int ori=0;ori<2;++ori){
                        auto& m=tk.mem[ori]; int em=m.empty()?1:0; int mt=(!em&&tk.cur_pay==m.back())?1:0;
                        tk.ctrl_q[ori][em][mt]+=b?1:-1; tk.ctrl_n[ori][em][mt]++;
                        if ((int)b==ori){if(m.size()<4096)m.push_back(tk.cur_pay);} else{if(!m.empty())m.pop_back();}
                    }
                    tk.Q+=b?1:-1;tk.cnt++;
                    if (tk.Q<tk.qmin){tk.qmin=tk.Q;tk.q_at_min=0;tk.n_at_min=0;}
                    if (tk.Q>tk.qmax){tk.qmax=tk.Q;tk.q_at_max=0;tk.n_at_max=0;}
                    if (tk.Q==tk.qmin||tk.Q==tk.qmax)tk.bh++;
                } else {
                    int pbit=(r-ph-1+k)%k; if(pbit==0)tk.cur_pay=0; tk.cur_pay=(uint8_t)((tk.cur_pay<<1)|(b&1U));
                    for (int ori=0;ori<2;++ori){
                        const auto& m=tk.mem[ori];
                        if (!m.empty()){uint8_t exp_b=(uint8_t)((m.back()>>(k-2-pbit))&1U);tk.match_q[ori]+=(b==exp_b)?1:-1;tk.match_n[ori]++;}
                    }
                }
                if (!locked && tk.cnt>=2048){int64_t rng=tk.qmax-tk.qmin;if((uint64_t)(rng*rng)*4ULL>=tk.cnt)tk.reset_window();}
            }
        }
        last_b=b;
        if (!locked && (t&255ULL)==0 && t>=512){
            int bk=-1,br=-1,bori=0; int64_t best_bh=0;
            for (int k=1;k<=MAX_K;++k) for (int ph=0;ph<k;++ph){
                const Track& tk=tr[k][ph]; if(tk.cnt<256)continue; int64_t rng=tk.qmax-tk.qmin; if(rng<2)continue;
                if ((uint64_t)(rng*rng)*16ULL<tk.cnt && tk.bh>=12){
                    if (bk<0||(int64_t)tk.bh>best_bh*2){bk=k;br=ph;best_bh=(int64_t)tk.bh;bori=(tk.match_q[1]>tk.match_q[0])?1:0;}
                }
            }
            if (bk>0){lk=bk;lr=br;lori=bori;locked=true;dg=0;dn=0;win_n=0;win_err=0;}
        }
        if (locked){
            Track& tk=tr[lk][lr]; int64_t rng=tk.qmax-tk.qmin;
            if (tk.cnt>=2048&&(uint64_t)(rng*rng)*4ULL>=tk.cnt){tk.reset_window();locked=false;lk=lr=-1;dg=0;dn=0;}
            else if (lk>=2){int alt=lori^1;if(tk.match_q[alt]>tk.match_q[lori]+16)lori=alt;}
        }
    }
};

static bool try_sparse_isd_to_rwx(UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, size_t end_t,
                                  int H, int max_trials, bool check_k4, uint64_t seed,
                                  std::vector<int>& out_taps, uint8_t& out_c) {
    if (end_t < (size_t)H + 512) return false;
    static constexpr int M_WORDS = 4; const size_t M = 64 * M_WORDS;
    std::vector<size_t> ts(M); uint64_t rng = seed;
    size_t lo = std::max<size_t>((size_t)H, (end_t > 4096) ? (end_t - 4096) : (size_t)H);
    if (end_t <= lo + 512) return false;
    size_t span = end_t - lo;
    for (size_t s = 0; s < M; ++s) ts[s] = lo + (splitmix64(&rng) % span);
    uint64_t y[M_WORDS] = {0}; int y_ones = 0;
    for (size_t s = 0; s < M; ++s) if (hist[ts[s]]) { y[s>>6] |= (1ULL<<(s&63)); y_ones++; }
    int y_maj = std::max(y_ones, (int)M - y_ones);
    if (y_maj >= (int)M - 16) return false;
    std::vector<uint64_t> V((size_t)(H+1)*M_WORDS, 0);
    for (int L = 1; L <= H; ++L) {
        uint64_t* vp = &V[(size_t)L*M_WORDS];
        for (size_t s = 0; s < M; ++s) if (hist[ts[s]-L]) vp[s>>6] |= (1ULL<<(s&63));
    }
    auto verify = [&](const std::vector<int>& cand) -> bool {
        uint64_t acc_w[M_WORDS] = {0};
        for (int L : cand) { const uint64_t* vp = &V[(size_t)L*M_WORDS]; for (int w=0;w<M_WORDS;++w) acc_w[w]^=vp[w]; }
        int err = 0; for (int w=0;w<M_WORDS;++w) err += __builtin_popcountll(acc_w[w]^y[w]);
        uint8_t cc = 0; if (err > (int)M/2) { err = (int)M - err; cc = 1; }
        int ok1 = (int)M - err;
        if (ok1 < (int)(M * 0.72) || ok1 < y_maj + 12) return false;
        size_t ok2 = 0, ones2 = 0, n2 = 512; uint64_t r2 = seed ^ 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < n2; ++i) {
            size_t tt = lo + (splitmix64(&r2) % span);
            uint8_t p = cc; for (int L : cand) p ^= hist[tt-L];
            ok2 += (p == hist[tt]); ones2 += hist[tt];
        }
        size_t maj2 = std::max(ones2, n2 - ones2);
        if (ok2 >= 358 && ok2 >= maj2 + 32) {
            out_taps = cand; out_c = cc; rwx.emit_sparse_xor_stub(cand, cc); return true;
        }
        return false;
    };
    for (int L = 1; L <= H; ++L) if (verify({L})) return true;
    int D = (H <= 320) ? 14 : 18;
    const size_t TAB_SZ = 1ULL << D; const uint32_t dmask = (1U << D) - 1U;
    std::vector<int32_t> head(TAB_SZ, -1), next;
    std::vector<uint32_t> pv; pv.reserve((size_t)H*H/2); next.reserve((size_t)H*H/2);
    std::vector<uint32_t> proj(H+1, 0);
    for (int trial = 1; trial <= max_trials; ++trial) {
        int pos[20]; for (int d=0;d<D;++d) pos[d]=(int)(splitmix64(&rng)%M);
        auto mk = [&](const uint64_t* v) -> uint32_t {
            uint32_t h=0; for (int d=0;d<D;++d) h|=(uint32_t)(((v[pos[d]>>6]>>(pos[d]&63))&1ULL)<<d); return h;
        };
        uint32_t py = mk(y), pyi = py ^ dmask;
        for (int L=1; L<=H; ++L) proj[L] = mk(&V[(size_t)L*M_WORDS]);
        for (int i=1; i<=H; ++i) {
            uint32_t w0=py^proj[i], w1=pyi^proj[i];
            for (int j=i+1; j<=H; ++j) if ((proj[j]==w0||proj[j]==w1) && verify({i,j})) return true;
        }
        std::fill(head.begin(), head.end(), -1); pv.clear(); next.clear();
        for (int i=1; i<=H; ++i) for (int j=i+1; j<=H; ++j) {
            uint32_t key=proj[i]^proj[j]; next.push_back(head[key]); head[key]=(int32_t)pv.size(); pv.push_back((uint32_t)((i<<12)|j));
        }
        for (int k=1; k<=H; ++k) for (int f=0; f<2; ++f) {
            uint32_t key=(f?pyi:py)^proj[k]; int visited = 0;
            for (int32_t idx=head[key]; idx>=0 && visited<16; idx=next[idx], ++visited) {
                int i=(int)(pv[idx]>>12), j=(int)(pv[idx]&0xFFF); if (k<=j) continue;
                if (verify({i,j,k})) return true;
            }
        }
        if (check_k4 && trial <= 20) {
            for (int i=1; i<=H; ++i) for (int j=i+1; j<=H; ++j) {
                uint32_t k0 = py ^ proj[i] ^ proj[j];
                for (int f=0; f<2; ++f) {
                    uint32_t key = f ? (k0 ^ dmask) : k0; int visited = 0;
                    for (int32_t idx=head[key]; idx>=0 && visited<16; idx=next[idx], ++visited) {
                        int c=(int)(pv[idx]>>12), d=(int)(pv[idx]&0xFFF); if (c<=j) continue;
                        int err = 0;
                        for (int w=0; w<M_WORDS; ++w)
                            err += __builtin_popcountll(V[i*M_WORDS+w]^V[j*M_WORDS+w]^V[c*M_WORDS+w]^V[d*M_WORDS+w]^y[w]);
                        if (err <= 72 || err >= 184) if (verify({i,j,c,d})) return true;
                    }
                }
            }
        }
    }
    return false;
}

static bool try_phase_sparse_k3(const std::vector<uint8_t>& hist, const std::vector<size_t>& ts,
                                int H, std::vector<int>& out_taps, uint8_t& out_c) {
    if (ts.size() < 128) return false;
    static constexpr int M_WORDS = 2; const size_t M = 128;
    std::vector<size_t> s_ts(M); size_t n_av = ts.size();
    for (size_t s = 0; s < M; ++s) s_ts[s] = ts[n_av - 1 - ((s * 7) % n_av)];
    for (auto t : s_ts) if (t < (size_t)H) return false;
    uint64_t y[M_WORDS] = {0}; int y_ones = 0;
    for (size_t s = 0; s < M; ++s) if (hist[s_ts[s]]) { y[s>>6] |= (1ULL<<(s&63)); y_ones++; }
    if (std::max(y_ones, (int)M - y_ones) >= (int)M - 8) return false;
    std::vector<uint64_t> V((size_t)(H+1)*M_WORDS, 0);
    for (int L = 1; L <= H; ++L)
        for (size_t s = 0; s < M; ++s) if (hist[s_ts[s]-L]) V[(size_t)L*M_WORDS+(s>>6)] |= (1ULL<<(s&63));
    auto verify = [&](const std::vector<int>& cand) -> bool {
        uint64_t aw[M_WORDS] = {0};
        for (int L : cand) for (int w=0;w<M_WORDS;++w) aw[w]^=V[(size_t)L*M_WORDS+w];
        int err = 0; for (int w=0;w<M_WORDS;++w) err += __builtin_popcountll(aw[w]^y[w]);
        uint8_t c = 0; if (err > (int)M/2) { err = (int)M - err; c = 1; }
        if (err > 12) return false;
        int ok = 0, tot = 0;
        for (size_t i = (ts.size()>256?ts.size()-256:0); i < ts.size(); ++i) {
            if (ts[i] < (size_t)H) continue;
            uint8_t p = c; for (int L : cand) p ^= hist[ts[i]-L];
            ok += (p == hist[ts[i]]); tot++;
        }
        if (tot >= 64 && ok * 100 >= tot * 90) { out_taps = cand; out_c = c; return true; }
        return false;
    };
    for (int L = 1; L <= H; ++L) if (verify({L})) return true;
    int D = 14; const uint32_t dmask = (1U << D) - 1U;
    std::vector<int32_t> head(1ULL << D, -1), next; std::vector<uint32_t> pv, proj(H + 1, 0);
    pv.reserve((size_t)H*H/2); next.reserve((size_t)H*H/2);
    uint64_t rng = 0x123456789ABCDEFULL ^ (uint64_t)ts.back();
    for (int trial = 0; trial < 20; ++trial) {
        int pos[14]; for (int d=0;d<D;++d) pos[d]=(int)(splitmix64(&rng)%M);
        auto mk = [&](const uint64_t* v)->uint32_t{ uint32_t h=0; for(int d=0;d<D;++d) h|=(uint32_t)(((v[pos[d]>>6]>>(pos[d]&63))&1ULL)<<d); return h; };
        uint32_t py = mk(y), pyi = py ^ dmask;
        for (int L=1; L<=H; ++L) proj[L] = mk(&V[(size_t)L*M_WORDS]);
        for (int i=1; i<=H; ++i) { uint32_t w0=py^proj[i], w1=pyi^proj[i]; for (int j=i+1; j<=H; ++j) if ((proj[j]==w0||proj[j]==w1) && verify({i,j})) return true; }
        std::fill(head.begin(), head.end(), -1); pv.clear(); next.clear();
        for (int i=1; i<=H; ++i) for (int j=i+1; j<=H; ++j) { uint32_t key=proj[i]^proj[j]; next.push_back(head[key]); head[key]=(int32_t)pv.size(); pv.push_back((uint32_t)((i<<12)|j)); }
        for (int k=1; k<=H; ++k) for (int f=0; f<2; ++f) {
            uint32_t key=(f?pyi:py)^proj[k]; int vis=0;
            for (int32_t idx=head[key]; idx>=0 && vis<16; idx=next[idx], ++vis) {
                int i=(int)(pv[idx]>>12), j=(int)(pv[idx]&0xFFF); if (k<=j) continue;
                if (verify({i,j,k})) return true;
            }
        }
    }
    return false;
}

struct PhaseExpert {
    struct Node {
        int32_t q=0; uint32_t n=0; int32_t dg=0; uint32_t dn=0;
        int32_t parent=-1, split_L=-1, c0=-1, c1=-1; uint32_t depth=0;
        std::vector<int16_t> cry, ce, sx;
        uint64_t tc=0, ec=0; int64_t sry=0; size_t max_l=64;
    };
    std::vector<Node> nd;
    size_t H = 512, tree_l0 = 64;
    std::vector<size_t> ts_ring; uint64_t ts_seen = 0;
    bool try_xor = true, xor_verified = false;
    std::vector<int> xor_taps; uint8_t xor_c = 0;
    uint64_t next_isd_at = 160;
    int64_t dg = 0; uint64_t dn = 0, win_n = 0, win_err = 0;
    PhaseExpert(size_t h_xor, size_t l_tree, bool tx) : H(h_xor), tree_l0(l_tree), try_xor(tx) { nd.emplace_back(); }
    inline uint8_t xor_pred(const std::vector<uint8_t>& hist, size_t t) const { uint8_t p=xor_c; for (int L:xor_taps) p^=hist[t-L]; return p; }
    inline bool is_winning(uint64_t kw) const { return dg>=1 && (uint64_t)(dg*dg)>kw*(dn+1); }
    inline uint8_t predict(const std::vector<uint8_t>& hist, size_t t, uint64_t kw, int& out_leaf) const {
        if (xor_verified) { out_leaf = 0; return xor_pred(hist, t); }
        int u = 0;
        while (nd[u].split_L > 0) u = (t >= (size_t)nd[u].split_L && hist[t - nd[u].split_L]) ? nd[u].c1 : nd[u].c0;
        out_leaf = u; int path[32]; int plen = 0;
        for (int x=u; x>=0 && plen<32; x=nd[x].parent) path[plen++]=x;
        uint8_t pred = (nd[0].q >= 0) ? 1 : 0;
        for (int i=plen-2; i>=0; --i) {
            int wi=path[i]; uint8_t m=(nd[wi].q>=0)?1:0;
            bool win=(nd[wi].dg>=1&&(uint64_t)nd[wi].dg*(uint64_t)nd[wi].dg>kw*(uint64_t)(nd[wi].dn+1));
            if (nd[wi].n>=4 && (uint32_t)std::abs(nd[wi].q)==nd[wi].n) win=true;
            if (win) pred=m;
        }
        return pred;
    }
    inline void update(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, size_t t, uint8_t target, uint8_t parent_pred, uint64_t kw) {
        int leaf=0; uint8_t pred=predict(hist, t, kw, leaf);
        if (pred!=parent_pred) { dn++; dg+=(pred==target)?1:-1; }
        win_n++; if (pred!=target) win_err++;
        if (win_n>=128) { if (xor_verified && win_err>=32) { xor_verified=false; next_isd_at=ts_seen+160; } win_n=0; win_err=0; }
        if (t>=H) {
            ts_seen++;
            if (ts_ring.size()<512) ts_ring.push_back(t); else ts_ring[(ts_seen-1)&511]=t;
            if (try_xor && !xor_verified && ts_seen>=next_isd_at && ts_ring.size()>=128) {
                if (try_phase_sparse_k3(hist, ts_ring, (int)H, xor_taps, xor_c)) {
                    xor_verified=true;
                    if (dg < 0) { dg = 0; dn = 0; }
                } else next_isd_at=ts_seen+256;
            }
        }
        if (!xor_verified) {
            int path[32]; int plen=0;
            for (int x=leaf; x>=0 && plen<32; x=nd[x].parent) path[plen++]=x;
            std::reverse(path, path+plen);
            uint8_t ep=(nd[0].q>=0)?1:0;
            for (int k=1; k<plen; ++k) {
                int wi=path[k]; uint8_t m=(nd[wi].q>=0)?1:0;
                if (m!=ep) { nd[wi].dn++; nd[wi].dg+=(m==target)?1:-1; }
                bool win=(nd[wi].dg>=1&&(uint64_t)nd[wi].dg*(uint64_t)nd[wi].dg>kw*(uint64_t)(nd[wi].dn+1));
                if (nd[wi].n>=4 && (uint32_t)std::abs(nd[wi].q)==nd[wi].n) win=true;
                if (win) ep=m;
            }
            int y=target?1:-1; for (int k=0;k<plen;++k){nd[path[k]].q+=y;nd[path[k]].n++;}
            Node& lf=nd[leaf]; bool ok=(pred==target);
            bool pure=(lf.n>=12 && (uint32_t)std::abs(lf.q)==lf.n);
            if (!pure && lf.depth<8 && nd.size()<256 && t>=2) {
                if (lf.cry.empty()){lf.max_l=tree_l0;lf.cry.assign(tree_l0,0);lf.ce.assign(tree_l0,0);lf.sx.assign(tree_l0,0);}
                lf.tc++; if(!ok){lf.ec++;lf.sry+=y;}
                size_t lim=std::min(t,lf.max_l);
                for (size_t L=1;L<=lim;++L){size_t idx=lf.max_l-L;int16_t s=hist[t-L]?1:-1;lf.sx[idx]+=s;lf.ce[idx]+=ok?-s:s;if(!ok)lf.cry[idx]+=(int16_t)(s*y);}
                if (lf.tc>=24 && (lf.tc%24)==0 && lf.ec>=2) {
                    uint64_t K=6ULL+bl64(lf.max_l+1); int64_t N=(int64_t)lf.tc, E=(int64_t)lf.ec;
                    size_t sl=std::min(t/2,lf.max_l);
                    uint64_t* rz_buf = rwx.chi2_scratch;
                    int64_t sc[5] = {N, E, lf.sry, (int64_t)K, (int64_t)lf.max_l};
                    rwx.chi2_fn(lf.cry.data(), lf.ce.data(), lf.sx.data(), sl, sc, rz_buf);
                    int best_L=-1; uint64_t best_z=0;
                    for (size_t L=1;L<=sl;++L){
                        if (rz_buf[L] <= K) continue;
                        bool used=false; for (int p=nd[leaf].parent;p>=0;p=nd[p].parent) if(nd[p].split_L==(int)L){used=true;break;} if(used)continue;
                        if (rz_buf[L]>best_z){best_z=rz_buf[L];best_L=(int)L;}
                    }
                    if (best_L>0){
                        int c0=(int)nd.size(),c1=c0+1; uint8_t lp=(nd[leaf].q>=0)?1:0; uint32_t dp=nd[leaf].depth+1;
                        nd[leaf].split_L=best_L;nd[leaf].c0=c0;nd[leaf].c1=c1;
                        std::vector<int16_t>().swap(nd[leaf].cry);std::vector<int16_t>().swap(nd[leaf].ce);std::vector<int16_t>().swap(nd[leaf].sx);
                        nd.emplace_back();nd.emplace_back();
                        nd[c0].parent=leaf;nd[c0].depth=dp;nd[c0].q=lp?1:-1;
                        nd[c1].parent=leaf;nd[c1].depth=dp;nd[c1].q=lp?1:-1;
                        if (dg < 0) { dg = 0; dn = 0; }
                    }
                }
            }
        }
    }
};

struct PhaseLayer {
    std::vector<size_t> err_pos;
    int P = 0;
    std::vector<PhaseExpert*> exp_at, owned;
    uint64_t errs_since_scan = 0, scan_gap = 64, total_err_seen = 0;
    uint64_t nb_err = 0, nb_n = 0, rate_n = 0, rate_err = 0;
    bool allow_band = false;
    bool is_residual_l3 = false;
    size_t min_err_scan = 160;
    uint64_t min_z_scan = 80;
    ~PhaseLayer() { for (auto* p : owned) delete p; }
    void reset() {
        err_pos.clear(); P = 0; exp_at.clear();
        for (auto* p : owned) delete p;
        owned.clear(); errs_since_scan = 0; scan_gap = 64; nb_err = 0; nb_n = 0; rate_n = 0; rate_err = 0;
    }
    inline bool handles(size_t t) const { return P > 0 && exp_at[t % (size_t)P] != nullptr; }
    inline bool active_pred(const std::vector<uint8_t>& hist, size_t t, uint64_t kw, uint8_t& out) const {
        if (P <= 0) return false;
        PhaseExpert* ex = exp_at[t % (size_t)P];
        if (!ex || !ex->is_winning(kw)) return false;
        int dummy = 0; out = ex->predict(hist, t, kw, dummy); return true;
    }
    inline void observe(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, size_t t, uint8_t target, uint8_t base_pred, uint64_t kw, bool base_is_xor) {
        bool err = (base_pred != target);
        rate_n++; if (err) rate_err++;
        if (rate_n > 2048) { rate_n >>= 1; rate_err >>= 1; }
        if (P > 0) {
            size_t r = t % (size_t)P;
            if (exp_at[r]) { exp_at[r]->update(rwx, hist, t, target, base_pred, kw); return; }
            nb_n++; if (err) nb_err++;
            uint64_t nbl = is_residual_l3 ? 4096ULL : 1024ULL, nbe = is_residual_l3 ? 512ULL : 256ULL;
            if (nb_n >= nbl) { if (nb_err >= nbe) { reset(); return; } nb_n = 0; nb_err = 0; }
        }
        if (!err) return;
        total_err_seen++;
        if (err_pos.size() < 512) err_pos.push_back(t); else err_pos[total_err_seen & 511] = t;
        errs_since_scan++;
        bool rate_ok = is_residual_l3 || (rate_n >= 512 && rate_err * 100ULL < rate_n * 18ULL);
        uint64_t gap = is_residual_l3 ? 24ULL : scan_gap;
        if (P == 0 && err_pos.size() >= min_err_scan && errs_since_scan >= gap && rate_ok) {
            errs_since_scan = 0;
            size_t n = err_pos.size();
            uint64_t max_c = std::min<uint64_t>(1024ULL, t / 2);
            int32_t* cnt = rwx.phist_cnt;
            uint64_t bP = 0;
            uint64_t bz2 = rwx.phase_hist_fn(err_pos.data(), n, cnt, max_c, &bP);
            int best_P = (int)bP;
            if (bz2 >= min_z_scan * min_z_scan && best_P >= 2) {
                memset(cnt, 0, sizeof(int32_t) * best_P);
                for (size_t i = 0; i < n; ++i) cnt[err_pos[i] % (size_t)best_P]++;
                double exp_c = (double)n / best_P;
                std::vector<std::pair<int,int>> hot;
                for (int r = 0; r < best_P; ++r) if (cnt[r] >= std::max(3, (int)(3.0 * exp_c))) hot.push_back({cnt[r], r});
                std::sort(hot.begin(), hot.end(), [](auto&a,auto&b){return a.first>b.first;});
                bool conc_ok = !is_residual_l3 || (!hot.empty() && hot[0].first * 10 >= (int)n * 8);
                if (conc_ok && !hot.empty() && hot.size() <= 4) {
                    P = best_P; exp_at.assign(P, nullptr);
                    size_t h_xor = (P <= 32) ? 512 : (size_t)(2 * P + 8); if (h_xor > 2048) h_xor = 2048;
                    size_t l_tree = std::max<size_t>(64, std::min<size_t>(2048, (size_t)(2 * P + 8)));
                    for (auto& [c, r] : hot) {
                        auto* ex = new PhaseExpert(h_xor, l_tree, base_is_xor);
                        if (is_residual_l3) ex->next_isd_at = 128;
                        owned.push_back(ex); exp_at[r] = ex;
                    }
                } else if (!is_residual_l3 && allow_band && !hot.empty() && hot.size() * 4 <= (size_t)best_P) {
                    P = best_P; exp_at.assign(P, nullptr);
                    size_t h_xor = (size_t)(best_P + 32); if (h_xor > 1024) h_xor = 1024;
                    size_t l_tree = std::max<size_t>(64, std::min<size_t>(1024, h_xor));
                    auto* shared = new PhaseExpert(h_xor, l_tree, base_is_xor);
                    owned.push_back(shared);
                    for (auto& [c, r] : hot) exp_at[r] = shared;
                } else if (err_pos.size() >= 512) scan_gap = std::min<uint64_t>(scan_gap * 2, 16384);
            } else if (bz2 < 3600ULL && err_pos.size() >= 512) {
                scan_gap = std::min<uint64_t>(scan_gap * 2, 16384);
            } else {
                scan_gap = 64;
            }
        }
    }
};

struct ThreeLevelPhaseRouter {
    PhaseLayer l1, l2, l3;
    ThreeLevelPhaseRouter() {
        l1.allow_band = false;
        l2.allow_band = true;
        l3.allow_band = false;
        l3.is_residual_l3 = true;
        l3.min_err_scan = 48;
        l3.min_z_scan = 40;
    }
    void reset() { l1.reset(); l2.reset(); l3.reset(); }
    inline bool active_pred(const std::vector<uint8_t>& hist, size_t t, uint64_t kw, uint8_t& out) const {
        if (l3.active_pred(hist, t, kw, out)) return true;
        if (l1.active_pred(hist, t, kw, out)) return true;
        if (l2.active_pred(hist, t, kw, out)) return true;
        return false;
    }
    inline void observe(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, size_t t, uint8_t target, uint8_t base_pred, uint64_t kw, bool base_is_xor) {
        bool h1 = l1.handles(t);
        bool h2 = (!h1 && l2.handles(t));
        uint8_t p12 = base_pred; bool w12 = false;
        if (h1) {
            w12 = l1.active_pred(hist, t, kw, p12);
            l1.observe(rwx, hist, t, target, base_pred, kw, base_is_xor);
            if (w12) l3.observe(rwx, hist, t, target, p12, kw, true);
            return;
        }
        if (h2) {
            w12 = l2.active_pred(hist, t, kw, p12);
            l2.observe(rwx, hist, t, target, base_pred, kw, base_is_xor);
            if (w12) l3.observe(rwx, hist, t, target, p12, kw, true);
            return;
        }
        l1.observe(rwx, hist, t, target, base_pred, kw, base_is_xor);
        if (l1.P > 0) l2.observe(rwx, hist, t, target, base_pred, kw, base_is_xor);
    }
};

// Flat-pivot LeafXOR calling emitted `rwx_gf2_elim()` (ZERO per-row heap allocations!)
struct LeafXOR {
    struct Slice {
        size_t H=64, nw=1;
        std::vector<uint64_t> piv_flat;   // H * nw contiguous uint64_t!
        std::vector<uint8_t> piv_used, piv_rhs;
        uint8_t const_used=0, const_rhs=0; std::vector<uint64_t> w; uint8_t w_const=0, solved=0;
        uint32_t inc=0, stalls=0; int64_t q=0; uint64_t n=0;
        uint8_t has_best=0; std::vector<uint64_t> best_w; uint8_t best_wc=0;
        int64_t best_q=0; uint64_t best_n=0; bool locked=false;
        void init(size_t h){
            H=h; nw=(H+63)>>6;
            piv_flat.assign(H * nw, 0ULL);
            piv_used.assign(H,0); piv_rhs.assign(H,0);
            const_used=0; const_rhs=0; w.assign(nw,0); w_const=0; solved=0; inc=0; q=0; n=0;
        }
        bool is_verified() const { return has_best && best_n>=24 && 10*best_q>=9*(int64_t)best_n; }
    };
    struct Cfg { int P; size_t H; };
    static constexpr Cfg SCHEDULE[] = {
        {1,64},{1,128},{1,256},{1,512},{2,64},{2,128},{2,256},{2,512},{2,1024},
        {3,64},{3,128},{3,256},{5,64},{5,128},{5,256},{4,64},{4,128},{4,256},
        {8,64},{8,128},{8,256},{8,512},{16,256},{16,512},{1,1024}
    };
    static constexpr int SCHED_LEN = (int)(sizeof(SCHEDULE)/sizeof(SCHEDULE[0]));
    int s_idx=0, P=1; size_t H=64, age=0; bool any_locked=false, exhausted=false; uint32_t cooldown=0;
    bool sparse_locked=false; uint64_t sparse_next_try=6144, sparse_gap=32768;
    std::vector<int> sparse_taps; uint8_t sparse_c=0; uint64_t sparse_win_n=0, sparse_win_err=0;
    std::vector<Slice> sl; std::vector<uint64_t> scratch, row_buf;
    LeafXOR(){apply_cfg(0);}
    void apply_cfg(int idx){s_idx=idx;P=SCHEDULE[idx].P;H=SCHEDULE[idx].H;age=0;any_locked=false;sl.resize(P);for(int r=0;r<P;++r){sl[r].init(H);sl[r].stalls=0;sl[r].has_best=0;sl[r].locked=false;}}
    inline uint8_t pred_with(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, const Slice& s, const std::vector<uint64_t>& ww, uint8_t wc){
        if (scratch.size()<s.nw) scratch.resize(s.nw);
        std::fill(scratch.begin(),scratch.begin()+s.nw,0ULL);
        size_t sz=hist.size(),av=std::min(s.H,sz);
        for(size_t L=1;L<=av;++L) if(hist[sz-L]) scratch[(L-1)>>6]|=(1ULL<<((L-1)&63));
        return (uint8_t)rwx.gf2_fn(scratch.data(),ww.data(),s.nw,wc);
    }
    inline bool active_pred(const UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t& out){
        if (sparse_locked){out=rwx.exec_sparse(hist.data()+t);return true;}
        if (exhausted) return false;
        const Slice& s=sl[t%(size_t)P];
        if (s.is_verified()){out=pred_with(rwx,hist,s,s.best_w,s.best_wc);return true;}
        return false;
    }
    inline void update(UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t target){
        age++;
        if (sparse_locked){
            sparse_win_n++; if(rwx.exec_sparse(hist.data()+t)!=target) sparse_win_err++;
            if (sparse_win_n>=512){if(sparse_win_err>=200){sparse_locked=false;any_locked=false;sparse_next_try=t+16384;sparse_gap=32768;}sparse_win_n=0;sparse_win_err=0;}
            return;
        }
        if (!any_locked && t>=sparse_next_try && hist.size()>=6144){
            bool any_ver=false; for(auto& x:sl) if(x.is_verified()){any_ver=true;break;}
            if (!any_ver){
                int H_isd=(t<16384)?320:400;
                if (try_sparse_isd_to_rwx(rwx,hist,t,H_isd,28,true,0x51A7BEEFULL^(uint64_t)t,sparse_taps,sparse_c)){
                    sparse_locked=true;any_locked=true;sparse_win_n=0;sparse_win_err=0;sparse_gap=32768;return;
                }
                sparse_next_try=t+sparse_gap; if(sparse_gap<262144) sparse_gap*=2;
            }
        }
        if (exhausted){if(++cooldown>=8192){cooldown=0;exhausted=false;apply_cfg(0);}return;}
        if (t<H) return;
        Slice& s=sl[t%(size_t)P];
        if (s.has_best){
            bool ok=(pred_with(rwx,hist,s,s.best_w,s.best_wc)==target); s.best_q+=ok?1:-1; s.best_n++;
            if (s.best_n>=128&&10*s.best_q<8*(int64_t)s.best_n){s.has_best=0;s.best_q=0;s.best_n=0;s.locked=false;any_locked=false;}
        }
        if (s.locked) return;
        if (s.solved){
            bool ok=(pred_with(rwx,hist,s,s.w,s.w_const)==target); s.q+=ok?1:-1; s.n++;
            if (s.n>=32){
                if (10*s.q>=8*(int64_t)s.n){
                    if(!s.has_best||s.q*(int64_t)s.best_n>s.best_q*(int64_t)s.n){s.best_w=s.w;s.best_wc=s.w_const;s.has_best=1;s.best_q=s.q;s.best_n=s.n;}
                    if(s.n>=96&&10*s.q>=9*(int64_t)s.n){s.locked=true;any_locked=true;}
                } else {s.stalls++;s.init(H);}
            }
        } else {
            if (row_buf.size() < s.nw) row_buf.resize(s.nw);
            std::fill(row_buf.begin(), row_buf.begin() + s.nw, 0ULL);
            for (size_t L=1; L<=H; ++L) if (hist[t-L]) row_buf[(L-1)>>6] |= (1ULL<<((L-1)&63));
            uint64_t Hnw = ((uint64_t)s.nw << 32) | (uint64_t)s.H;
            uint64_t ret = rwx.gf2_elim_fn(row_buf.data(), s.piv_flat.data(), s.piv_used.data(),
                                           s.piv_rhs.data(), Hnw, (uint64_t)(2U | (target & 1U)));
            bool ins = (ret & 1ULL) != 0;
            uint8_t rb = (uint8_t)((ret >> 1) & 1ULL);
            uint8_t cb = (uint8_t)((ret >> 2) & 1ULL);
            if (!ins) {
                if (cb) {
                    if (s.const_used) rb ^= s.const_rhs;
                    else { s.const_used = 1; s.const_rhs = rb; ins = true; }
                }
            }
            if (!ins) {
                if (rb) { s.inc++; if (s.inc >= 2) { s.stalls++; s.init(H); } }
                else {
                    s.n++;
                    if (s.n >= 6) {
                        s.w.assign(s.nw, 0); s.w_const = s.const_used ? s.const_rhs : 0;
                        for (int p=(int)H-1; p>=0; --p) {
                            if (!s.piv_used[p]) continue;
                            uint8_t acc = (s.piv_rhs[p]&1U) ^ (((s.piv_rhs[p]>>1)&1U) & s.w_const);
                            const uint64_t* pr = &s.piv_flat[(size_t)p * s.nw];
                            for (size_t k=(size_t)(p>>6); k<s.nw; ++k) {
                                uint64_t mm = pr[k] & s.w[k];
                                if (k == (size_t)(p>>6)) mm &= ~(1ULL<<(p&63));
                                acc ^= (__builtin_popcountll(mm) & 1U);
                            }
                            if (acc & 1U) s.w[(size_t)p>>6] |= (1ULL<<(p&63));
                        }
                        s.solved = 1; s.q = 0; s.n = 0;
                    }
                }
            }
        }
        bool any_ver=false;for(auto& x:sl)if(x.is_verified()||x.has_best){any_ver=true;break;}
        size_t min_age=std::max<size_t>(4*H,(size_t)(P*(H+24)));
        if(!any_locked&&!any_ver&&age>=min_age){
            bool all_st=true;for(auto& x:sl)if(x.stalls<2){all_st=false;break;}
            if(all_st){if(s_idx+1<SCHED_LEN)apply_cfg(s_idx+1);else{exhausted=true;cooldown=0;}}
        }
    }
};

struct LeafAux {
    std::vector<int16_t> corr_ry, corr_e, sx;
    uint64_t total_cnt=0, err_cnt=0; int64_t sum_ry=0; size_t max_l=64; LeafXOR* xor_law=nullptr;
    void free_buf(){std::vector<int16_t>().swap(corr_ry);std::vector<int16_t>().swap(corr_e);std::vector<int16_t>().swap(sx);}
};

struct Karyon56 {
    UnifiedRWXArena rwx;
    std::vector<LeafAux> aux;
    std::vector<uint8_t> hist;
    BoundedIntegralSP sp;
    ThreeLevelPhaseRouter pr;
    uint32_t node_count = 0;
    uint64_t k_wald=12, cc=32, kc=12, fb_floor=2, max_depth=64, max_global_l=2048, pure_n=1;
    uint64_t splits=0, shocks=0, g_win_n=0, g_win_err=0, xor_win_n=0, xor_win_err=0;
    int g_bad_streak=0, need_streak=2, grace_ticks=0;
    bool did_reset_bloat = false;
    LeafXOR* dormant_xor = nullptr;

    Karyon56(uint64_t kw=12, uint64_t fw=2, uint64_t pn=1, int ns=2)
        : k_wald(kw), fb_floor(fw), pure_n(pn), need_streak(ns) {
        aux.reserve(1<<19); init_root(true);
    }
    ~Karyon56(){ delete dormant_xor; for(auto& a:aux) delete a.xor_law; }
    inline size_t slot_of(uint32_t id) const { return rwx.tree_entry + (size_t)id * 32; }

    void init_root(bool reset_xor) {
        LeafXOR* saved_xor = nullptr;
        if (!reset_xor) {
            if (!aux.empty() && aux[0].xor_law && !aux[0].xor_law->any_locked) { saved_xor=aux[0].xor_law; aux[0].xor_law=nullptr; }
            else if (dormant_xor) { saved_xor=dormant_xor; dormant_xor=nullptr; }
        } else { delete dormant_xor; dormant_xor=nullptr; }
        for (auto& a:aux) delete a.xor_law;
        aux.clear(); rwx.reset_tree_arena(); pr.reset();
        node_count=1; memset(&rwx.nd[0],0,32); rwx.nd[0].parent=-1; rwx.nd[0].split_L=-1; rwx.nd[0].emitted_p=1;
        rwx.emit_leaf(rwx.alloc_slot(), 0, 1);
        aux.emplace_back(); aux[0].xor_law=saved_xor;
        g_win_n=0; g_win_err=0; g_bad_streak=0; xor_win_n=0; xor_win_err=0; did_reset_bloat=false; grace_ticks=0;
    }

    inline bool lag_on_path(uint32_t u, int L) const { for(int32_t p=rwx.nd[u].parent;p>=0;p=rwx.nd[p].parent) if(rwx.nd[p].split_L==L) return true; return false; }
    inline int smallest_unused_lag(uint32_t u, size_t t) const { int lim=(int)std::min<size_t>(t/2,64); for(int L=1;L<=lim;++L) if(!lag_on_path(u,L)) return L; return -1; }
    inline void do_split(uint32_t cur, int best_L) {
        uint32_t i0=node_count, i1=node_count+1, ndp=rwx.nd[cur].depth+1; uint8_t lp=(rwx.nd[cur].q>=0)?1:0;
        node_count+=2; aux.emplace_back(); aux.emplace_back();
        memset(&rwx.nd[i0],0,32); memset(&rwx.nd[i1],0,32);
        rwx.nd[i0].parent=(int32_t)cur;rwx.nd[i0].split_L=-1;rwx.nd[i0].depth=ndp;rwx.nd[i0].emitted_p=lp;
        rwx.nd[i1].parent=(int32_t)cur;rwx.nd[i1].split_L=-1;rwx.nd[i1].depth=ndp;rwx.nd[i1].emitted_p=lp;
        size_t s0=rwx.alloc_slot(), s1=rwx.alloc_slot();
        rwx.emit_leaf(s0,i0,lp); rwx.emit_leaf(s1,i1,lp);
        rwx.nd[cur].split_L=best_L; rwx.emit_branch_lag(slot_of(cur),best_L,s0,s1);
        aux[cur].free_buf();
        if (aux[cur].xor_law) {
            if (cur==0 && !aux[cur].xor_law->any_locked) { delete dormant_xor; dormant_xor=aux[cur].xor_law; }
            else delete aux[cur].xor_law;
            aux[cur].xor_law=nullptr;
        }
        splits++;
    }

    uint8_t step(uint8_t target) {
        size_t t = hist.size();
        uint8_t pp = 0; bool has_pp = pr.active_pred(hist, t, k_wald, pp);

        // Skip base-tree mutation when an active L1/L2 boundary phase handles tick t
        if (pr.l1.handles(t) || pr.l2.handles(t)) {
            typedef uint32_t (*TreeFn)(const uint8_t*);
            uint32_t leaf = (((TreeFn)(rwx.base + rwx.tree_entry))(hist.data() + t)) >> 1;
            uint32_t path[80]; int plen = 0;
            for (int32_t x = (int32_t)leaf; x >= 0 && plen < 80; x = rwx.nd[x].parent) path[plen++] = (uint32_t)x;
            uint8_t out_core = (rwx.nd[0].q >= 0) ? 1 : 0;
            for (int j = plen - 2; j >= 0; --j) {
                auto& m = rwx.nd[path[j]]; uint8_t mp = (m.q >= 0) ? 1 : 0;
                bool win = (m.dg >= 1 && (uint64_t)(int64_t)m.dg * (uint64_t)(int64_t)m.dg > k_wald * (uint64_t)(m.dn + 1));
                if (m.n >= (uint32_t)pure_n && (uint32_t)std::abs(m.q) == m.n) win = true;
                if (win) out_core = mp;
            }
            pr.observe(rwx, hist, t, target, out_core, k_wald, false);
            if (grace_ticks > 0) {
                pr.l1.nb_n = pr.l1.nb_err = 0; pr.l2.nb_n = pr.l2.nb_err = 0;
                if (pr.l2.P == 0) { pr.l2.err_pos.clear(); pr.l2.errs_since_scan = 0; }
            }
            hist.push_back(target);
            return has_pp ? pp : out_core;
        }

        uint32_t res = rwx.exec_hot_step(hist.data() + t, target, k_wald, pure_n);
        uint32_t leaf = res >> 1;
        uint8_t pred = (uint8_t)(res & 1U);

        bool used_xor = false;
        if (aux[leaf].xor_law) { uint8_t xp=0; if (aux[leaf].xor_law->active_pred(rwx,t,hist,xp)) { pred=xp; used_xor=true; } }
        uint8_t base_pred = pred;
        uint8_t sp_p = 0; bool has_sp = sp.candidate_pred(t, sp_p);
        bool used_sp = false;
        if (has_sp && sp.is_winning(k_wald)) { pred=sp_p; used_sp=true; }

        uint8_t out_core = pred;
        uint8_t out = has_pp ? pp : out_core;
        bool ok = (out_core == target); int y = target ? 1 : -1;

        sp.note_compare(has_sp, sp_p, base_pred, target);
        if (used_xor && !used_sp) {
            xor_win_n++; if (!ok) xor_win_err++;
            if (xor_win_n>=256) { if (xor_win_err>=90) { shocks++; init_root(true); hist.push_back(target); return out; } xor_win_n=0; xor_win_err=0; }
        }
        bool xor_locked = (aux[leaf].xor_law && aux[leaf].xor_law->any_locked);
        bool sp_win = sp.is_winning(k_wald);
        if (aux[leaf].xor_law && !sp_win) aux[leaf].xor_law->update(rwx, t, hist, target);
        sp.push(t, target);

        if (!sp_win && !xor_locked && node_count > 1) {
            g_win_n++; if (!ok) g_win_err++;
            if (g_win_n>=512) {
                if (g_win_err>=235) { if (++g_bad_streak>=need_streak) { shocks++; init_root(false); hist.push_back(target); return out; } }
                else g_bad_streak=0;
                g_win_n=0; g_win_err=0;
            }
        }

        if (grace_ticks > 0) {
            grace_ticks--;
            g_win_n = g_win_err = g_bad_streak = 0;
            pr.l1.nb_n = pr.l1.nb_err = 0; pr.l2.nb_n = pr.l2.nb_err = 0;
            if (pr.l2.P == 0) { pr.l2.err_pos.clear(); pr.l2.errs_since_scan = 0; }
            if (aux[0].xor_law) { delete aux[0].xor_law; aux[0].xor_law = nullptr; }
        }
        bool w1 = (pr.l1.P > 0 && !pr.l1.owned.empty());
        for (auto* ex : pr.l1.owned) if (!ex->is_winning(k_wald)) w1 = false;
        bool l2ok = (pr.l2.P == 0) || !pr.l2.owned.empty();
        for (auto* ex : pr.l2.owned) if (!ex->is_winning(k_wald)) l2ok = false;
        bool bx = (aux[0].xor_law && aux[0].xor_law->any_locked);
        if (!did_reset_bloat && !bx && w1 && l2ok && node_count > 256) {
            did_reset_bloat = true; grace_ticks = 4096;
            for (auto& a : aux) { delete a.xor_law; a.xor_law = nullptr; }
            aux.clear(); rwx.reset_tree_arena();
            node_count = 1; memset(&rwx.nd[0], 0, 32);
            rwx.nd[0].parent = -1; rwx.nd[0].split_L = -1; rwx.nd[0].emitted_p = 1;
            rwx.emit_leaf(rwx.alloc_slot(), 0, 1); aux.emplace_back();
            g_win_n = g_win_err = g_bad_streak = 0;
            pr.l1.nb_n = pr.l1.nb_err = 0; pr.l2.nb_n = pr.l2.nb_err = 0;
            if (pr.l2.P == 0) { pr.l2.err_pos.clear(); pr.l2.errs_since_scan = 0; }
        }
        pr.observe(rwx, hist, t, target, out_core, k_wald, xor_locked);

        RWXNodeMeta* NDM = rwx.nd; LeafAux& lf = aux[leaf];
        bool pure = (NDM[leaf].n >= 16 && (uint32_t)std::abs(NDM[leaf].q) == NDM[leaf].n);
        if (!pure && !xor_locked && !sp_win && NDM[leaf].depth < max_depth && node_count + 2 <= UnifiedRWXArena::MAX_NODES && t >= 2) {
            if (lf.corr_ry.empty()) {
                size_t init_l = (NDM[leaf].depth == 0) ? 256 : 64;
                if (NDM[leaf].parent >= 0) { int pL=NDM[NDM[leaf].parent].split_L; if(pL>0){size_t need=(size_t)pL+4; while(init_l<need&&init_l<max_global_l)init_l*=2;} }
                lf.max_l=init_l; lf.corr_ry.assign(init_l,0); lf.corr_e.assign(init_l,0); lf.sx.assign(init_l,0);
            }
            lf.total_cnt++; if (!ok) { lf.err_cnt++; lf.sum_ry += y; }
            if (t >= lf.max_l) rwx.avx_corr_fn(lf.sx.data(), lf.corr_e.data(), lf.corr_ry.data(), hist.data()+t-lf.max_l, ok?1:0, target?1:0, lf.max_l>>4);
            else for (size_t L=1;L<=t;++L){size_t idx=lf.max_l-L;int16_t s=hist[t-L]?1:-1;lf.sx[idx]+=s;lf.corr_e[idx]+=ok?-s:s;if(!ok)lf.corr_ry[idx]+=(int16_t)(s*y);}
            uint64_t check_at = (NDM[leaf].depth == 0) ? 256 : cc;
            if (lf.total_cnt >= check_at && (lf.total_cnt % check_at) == 0 && lf.err_cnt >= 2) {
                uint64_t K = 20ULL + 2ULL * bl64(lf.max_l * (lf.total_cnt + 1));
                if (NDM[leaf].depth > 0) K = kc + bl64(lf.max_l + 1);
                int64_t N=(int64_t)lf.total_cnt, E=(int64_t)lf.err_cnt; size_t scan_lim=std::min(t/2, lf.max_l);
                // Entire O(max_l) exact integer 128-bit chi^2 scan executes inside the single RWX mmap!
                int64_t sc[5] = {N, E, lf.sum_ry, (int64_t)K, (int64_t)lf.max_l};
                rwx.chi2_fn(lf.corr_ry.data(), lf.corr_e.data(), lf.sx.data(), scan_lim, sc, rwx.chi2_scratch);
                int best_L=-1; uint64_t best_z=0, z_max=0, raw_max=0;
                std::vector<std::pair<int,uint64_t>> strong;
                for (size_t L=1;L<=scan_lim;++L){
                    uint64_t rz = rwx.chi2_scratch[L];
                    if (rz <= raw_max && rz <= K) continue;
                    if (lag_on_path(leaf,(int)L)) { rwx.chi2_scratch[L] = 0; continue; }
                    if (rz > raw_max) raw_max = rz;
                    if (rz > K) {
                        uint64_t pen = 2ULL * bl64(L);
                        uint64_t z = (rz > pen) ? (rz - pen) : 0;
                        if (z > 0) { if (z > z_max) z_max = z; if (strong.size() < 64) strong.push_back({(int)L, z}); else if (z > best_z) { best_z = z; best_L = (int)L; } }
                    }
                }
                if (z_max > 0) {
                    uint64_t thr=(z_max*85ULL)/100ULL;
                    for (auto& p:strong){if(p.second>=thr){best_L=p.first;best_z=p.second;break;}}
                    if (best_L<0) best_L=strong[0].first;
                    if (best_L>1){
                        uint64_t hthr=std::max<uint64_t>(K/2,raw_max/4); std::vector<std::pair<uint64_t,int>> cand;
                        for (size_t L=1;L<=scan_lim;++L) if(rwx.chi2_scratch[L]>=hthr) cand.push_back({rwx.chi2_scratch[L],(int)L});
                        if (cand.size()>=3){
                            std::sort(cand.begin(),cand.end(),[](auto&a,auto&b){return a.first>b.first;});
                            int g=cand[0].second; for(size_t ci=1;ci<cand.size()&&ci<4;++ci) g=gcd_int(g,cand[ci].second);
                            if (g>1&&g<best_L&&!lag_on_path(leaf,g)&&rwx.chi2_scratch[(size_t)g]>=hthr) best_L=g;
                        }
                    }
                }
                uint64_t fw=std::max<uint64_t>(32,std::min<uint64_t>(256,lf.max_l/2));
                if (best_L>0) do_split(leaf, best_L);
                else if (NDM[leaf].depth==0 && !lf.xor_law && lf.total_cnt>=256) lf.xor_law=new LeafXOR();
                else if (NDM[leaf].depth>=1 && lf.total_cnt>=fw && raw_max*2ULL<K && lf.err_cnt*100ULL>=lf.total_cnt*12ULL){int nL=smallest_unused_lag(leaf,t);if(nL>0)do_split(leaf,nL);}
                else if (lf.total_cnt>=1024 && lf.max_l<max_global_l){size_t nl=std::min(lf.max_l*2,max_global_l);lf.max_l=nl;lf.corr_ry.assign(nl,0);lf.corr_e.assign(nl,0);lf.sx.assign(nl,0);lf.total_cnt=0;lf.err_cnt=0;lf.sum_ry=0;}
                else if (lf.total_cnt>=16384){std::fill(lf.corr_ry.begin(),lf.corr_ry.end(),0);std::fill(lf.corr_e.begin(),lf.corr_e.end(),0);std::fill(lf.sx.begin(),lf.sx.end(),0);lf.total_cnt=0;lf.err_cnt=0;lf.sum_ry=0;}
            } else if (lf.max_l<=64 && NDM[leaf].depth>=6 && lf.total_cnt>=fb_floor && lf.err_cnt>=1 && (uint32_t)std::abs(NDM[leaf].q)!=NDM[leaf].n){
                int nL=smallest_unused_lag(leaf,t); if(nL>0)do_split(leaf,nL);
            }
        }
        hist.push_back(target);
        return out;
    }
};

// ---------- Domain generators ----------
static std::vector<uint8_t> make_not1(size_t n){std::vector<uint8_t> b(n);for(size_t i=0;i<n;++i)b[i]=i&1;return b;}
static std::vector<uint8_t> make_per5(size_t n){static const uint8_t p[5]={1,0,1,1,0};std::vector<uint8_t> b(n);for(size_t i=0;i<n;++i)b[i]=p[i%5];return b;}
static std::vector<uint8_t> make_per7(size_t n){static const uint8_t p[7]={1,1,0,1,0,0,1};std::vector<uint8_t> b(n);for(size_t i=0;i<n;++i)b[i]=p[i%7];return b;}
static std::vector<uint8_t> make_bern(size_t n, int pct, uint64_t seed){std::vector<uint8_t> b(n);uint64_t r=seed;for(size_t i=0;i<n;++i)b[i]=((splitmix64(&r)%100ULL)<(uint64_t)pct)?1:0;return b;}
static std::vector<uint8_t> make_lfsr24(size_t n, double fp=0.0, uint64_t seed=4242){std::vector<uint8_t> b(n);uint32_t s=0xACE123U;uint64_t rng=seed;for(size_t i=0;i<n;++i){uint32_t fb=((s>>23)^(s>>22)^(s>>21)^(s>>16))&1U;uint8_t bit=s&1U;if(fp>0&&(double)(splitmix64(&rng)%10000ULL)<fp*10000.0)bit^=1U;b[i]=bit;s=((s<<1)|fb)&0xFFFFFFU;}return b;}
static std::vector<uint8_t> make_lfsr31(size_t n, double fp=0.0, uint64_t seed=4242){std::vector<uint8_t> b(n);uint32_t s=0x5A3C96E1U&0x7FFFFFFFU;uint64_t rng=seed;for(size_t i=0;i<n;++i){uint32_t fb=((s>>30)^(s>>27))&1U;uint8_t bit=s&1U;if(fp>0&&(double)(splitmix64(&rng)%10000ULL)<fp*10000.0)bit^=1U;b[i]=bit;s=((s<<1)|fb)&0x7FFFFFFFU;}return b;}
static std::vector<uint8_t> make_xor_p(size_t n,int P,int r,int lag2,uint64_t seed){std::vector<uint8_t> b(n);uint64_t rng=seed;for(size_t i=0;i<n;++i)b[i]=(((int)(i%P)!=r)||(int)i<lag2)?(uint8_t)(splitmix64(&rng)&1U):(b[i-1]^b[i-lag2]);return b;}
static std::vector<uint8_t> make_grid2d_linear(size_t n,int W,int H,uint64_t seed){int sz=W*H;std::vector<uint8_t> cur(sz),nxt(sz),b;b.reserve(n);for(int i=0;i<sz;++i)cur[i]=(uint8_t)(splitmix64(&seed)&1U);while(b.size()<n){for(int i=0;i<sz&&b.size()<n;++i)b.push_back(cur[i]);for(int y=0;y<H;++y)for(int x=0;x<W;++x)nxt[y*W+x]=cur[y*W+x]^cur[y*W+(x+W-1)%W]^cur[((y+H-1)%H)*W+x];cur.swap(nxt);}return b;}
static std::vector<uint8_t> make_grid3d_linear(size_t n,int S,uint64_t seed){int sz=S*S*S;std::vector<uint8_t> cur(sz),nxt(sz),b;b.reserve(n);for(int i=0;i<sz;++i)cur[i]=(uint8_t)(splitmix64(&seed)&1U);while(b.size()<n){for(int i=0;i<sz&&b.size()<n;++i)b.push_back(cur[i]);for(int z=0;z<S;++z)for(int y=0;y<S;++y)for(int x=0;x<S;++x){int idx=(z*S+y)*S+x;nxt[idx]=cur[idx]^cur[(z*S+y)*S+(x+S-1)%S]^cur[(z*S+(y+S-1)%S)*S+x]^cur[(((z+S-1)%S)*S+y)*S+x];}cur.swap(nxt);}return b;}
static std::vector<uint8_t> make_dyck2(size_t n,int maxd,uint64_t seed,int shift=0){std::vector<uint8_t> b;for(int s=0;s<shift;++s)b.push_back((uint8_t)(s&1));std::vector<uint8_t> stk;uint64_t r=seed;while(b.size()+2<=n){bool op=stk.empty()?true:((int)stk.size()>=maxd?false:(bool)(splitmix64(&r)&1U));uint8_t sym;if(op){uint8_t ty=splitmix64(&r)&1U;stk.push_back(ty);sym=(ty<<1)|0;}else{uint8_t ty=stk.back();stk.pop_back();sym=(ty<<1)|1;}b.push_back((sym>>1)&1U);b.push_back(sym&1U);}return b;}
static std::vector<uint8_t> make_dyck3bit(size_t n,int maxd,uint64_t seed,int shift=0){std::vector<uint8_t> b;for(int s=0;s<shift;++s)b.push_back((uint8_t)(s&1));std::vector<uint8_t> stk;uint64_t r=seed;while(b.size()+3<=n){bool op=stk.empty()?true:((int)stk.size()>=maxd?false:(bool)(splitmix64(&r)&1U));if(op){uint8_t ty=splitmix64(&r)&3U;stk.push_back(ty);b.push_back((ty>>1)&1);b.push_back(ty&1);b.push_back(0);}else{uint8_t ty=stk.back();stk.pop_back();b.push_back((ty>>1)&1);b.push_back(ty&1);b.push_back(1);}}return b;}
static std::vector<uint8_t> make_sticky_dyck(size_t n,uint64_t seed){std::vector<uint8_t> b(n);uint64_t r=seed;int d=0;uint8_t prev=1;for(size_t i=0;i<n;++i){uint8_t bit=(d==0)?1:(d>=12?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U)));b[i]=bit;prev=bit;d+=(bit?1:-1);}return b;}
static std::vector<uint8_t> make_eca(size_t n,int rule,int width,uint64_t seed){std::vector<uint8_t> b(n),st(width,0),ns(width,0);for(int i=0;i<width;++i)st[i]=(uint8_t)(splitmix64(&seed)&1U);st[0]|=1;for(size_t t=0;t<n;++t){int c=(int)(t%(size_t)width);b[t]=st[c];if(c==width-1){for(int j=0;j<width;++j)ns[j]=(uint8_t)((rule>>((st[(j+width-1)%width]<<2)|(st[j]<<1)|st[(j+1)%width]))&1);st.swap(ns);}}return b;}
static std::vector<uint8_t> make_wn(size_t n,uint64_t seed){std::vector<uint8_t> b(n);uint64_t r=seed;for(size_t i=0;i<n;++i)b[i]=(uint8_t)(splitmix64(&r)&1U);return b;}
static std::vector<uint8_t> load_bits(const char* path,size_t max_bits){std::ifstream in(path,std::ios::binary);std::vector<uint8_t> b;if(!in)return b;b.reserve(max_bits);char ch;while(b.size()<max_bits&&in.get(ch)){uint8_t u=(uint8_t)ch;for(int k=7;k>=0&&b.size()<max_bits;--k)b.push_back((u>>k)&1U);}return b;}
static std::vector<uint8_t> load_framed(const char* path,int mode,size_t max_bits){std::ifstream in(path,std::ios::binary);std::vector<uint8_t> b;b.reserve(max_bits);char ch;while(b.size()<max_bits&&in.get(ch)){uint8_t u=(uint8_t)ch;if(mode==7){for(int k=6;k>=0&&b.size()<max_bits;--k)b.push_back((u>>k)&1U);}else{b.push_back(0);for(int k=0;k<8&&b.size()<max_bits;++k)b.push_back((u>>k)&1U);if(b.size()<max_bits)b.push_back(1);}}return b;}

static void run(const char* name, const std::vector<uint8_t>& bits, int mod_check = 0) {
    Karyon56 k(12, 2, 1, 2);
    size_t N = bits.size(), tail = N - N/5, ok = 0, tot = 0, ok_m = 0, tot_m = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < N; ++i) {
        uint8_t p = k.step(bits[i]);
        if (i >= tail) { ok += (p == bits[i]); tot++; if (mod_check > 0 && (i % (size_t)mod_check == (size_t)(mod_check - 1))) { ok_m += (p == bits[i]); tot_m++; } }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%-17s tail=%6.2f%%", name, 100.0*ok/tot);
    if (tot_m) printf(" (tgt=%6.2f%%)", 100.0*ok_m/tot_m); else printf("              ");
    int xl = (k.aux[0].xor_law && k.aux[0].xor_law->any_locked) ? 1 : 0;
    int isd = (k.aux[0].xor_law && k.aux[0].xor_law->sparse_locked) ? 1 : 0;
    printf(" nd=%6u sh=%2lu L=%4d x(%d,%d) ph(%d,%d,%d) %.2fus/b\n",
           k.node_count, (unsigned long)k.shocks, k.rwx.nd[0].split_L, xl, isd, k.pr.l1.P, k.pr.l2.P, k.pr.l3.P, ms*1000.0/N);
    fflush(stdout);
}

int main() {
    {
        UnifiedRWXArena probe;
        printf("=== EXP-1418: KARYON-5.6 (7 EMISSION-VERIFIED x86-64/AVX2 KERNELS + RWX SCRATCH IN ONE MMAP!) ===\n");
        printf("RWX kernels: hot_step=%zuB gf2=%zuB avx2_corr=%zuB chi2_scan=%zuB gf2_elim=%zuB phase_hist=%zuB (total=%zuB)\n\n",
               probe.sz_hot, probe.sz_gf2, probe.sz_avx, probe.sz_chi2, probe.sz_elim, probe.sz_phist,
               probe.sz_hot + probe.sz_gf2 + probe.sz_avx + probe.sz_chi2 + probe.sz_elim + probe.sz_phist);
    }
    run("NOT1",             make_not1(40000));
    run("Period5",          make_per5(40000));
    run("Period7",          make_per7(40000));
    run("LFSR24",           make_lfsr24(40000));
    run("LFSR31",           make_lfsr31(40000));
    run("NoisyLFSR24_3p",   make_lfsr24(60000, 0.03, 4242));
    run("NoisyLFSR24_5p",   make_lfsr24(60000, 0.05, 4242));
    run("NoisyLFSR31_5p",   make_lfsr31(60000, 0.05, 4242));
    run("Bernoulli_10p",    make_bern(40000, 10, 99999));
    run("XOR150(P=2)",      make_xor_p(60000, 2, 1, 150, 505), 2);
    run("XOR300(P=2)",      make_xor_p(80000, 2, 1, 300, 505), 2);
    run("XOR60(P=3)",       make_xor_p(60000, 3, 2,  60, 505), 3);
    run("XOR73(P=5)",       make_xor_p(60000, 5, 4,  73, 505), 5);
    run("XOR1024(P=2)",     make_xor_p(120000,2, 1,1024, 505), 2);
    run("Grid2D_Lin_15x15", make_grid2d_linear(120000, 15, 15, 12345));
    run("Grid2D_Lin_16x16", make_grid2d_linear(120000, 16, 16, 12345));
    run("Grid2D_Lin_17x17", make_grid2d_linear(120000, 17, 17, 12345));
    run("Grid2D_Lin_19x19", make_grid2d_linear(120000, 19, 19, 12345));
    run("Grid3D_Lin_6x6x6", make_grid3d_linear(120000, 6, 12345));
    run("StickyDyck12",     make_sticky_dyck(40000, 9998));
    run("Dyck2_d8_sh0",     make_dyck2(60000, 8, 4242, 0));
    run("Dyck2_d8_sh1",     make_dyck2(60000, 8, 4242, 1));
    run("Dyck3bit_d8_0",    make_dyck3bit(90000, 8, 4242, 0));
    run("Dyck3bit_d8_2",    make_dyck3bit(90000, 8, 4242, 2));
    run("Rule30_W16",       make_eca(40000,  30,  16, 12345));
    run("Rule110_W16",      make_eca(40000, 110,  16, 12345));
    run("Rule30_W128",      make_eca(120000, 30, 128, 12345));
    run("Rule45_W128",      make_eca(120000, 45, 128, 12345));
    run("Rule54_W128",      make_eca(120000, 54, 128, 12345));
    run("Rule90_W128",      make_eca(120000, 90, 128, 12345));
    run("Rule110_W128",     make_eca(120000,110, 128, 12345));
    run("Rule150_W128",     make_eca(120000,150, 128, 12345));
    run("Rule184_W128",     make_eca(120000,184, 128, 12345));
    run("Rule30_W1024",     make_eca(120000, 30,1024, 12345));
    run("Rule110_W1024",    make_eca(120000,110,1024, 12345));
    run("Wiki_1M",          load_bits("data/real_wikipedia_stream.txt", 1000000));
    run("Web_1M",           load_bits("data/real_web_stream.txt", 1000000));
    run("CppSrc_295k",      load_bits("experiments/exp_1390_karyon43_rwx.cpp", 295000));
    run("ELF_500k",         load_bits("/tmp/exp1417", 500000));
    run("Wiki_7bit_ASCII",  load_framed("data/real_wikipedia_stream.txt", 7, 280000));
    run("Wiki_10bit_UART",  load_framed("data/real_wikipedia_stream.txt", 10, 400000));
    printf("\n--- WHITE NOISE 5 SEEDS ---\n");
    uint64_t seeds[5] = {777777, 123456, 987654321, 0xDEADBEEF, 31415926};
    for (int i = 0; i < 5; ++i) { char nm[24]; snprintf(nm, sizeof(nm), "WN_seed%d", i); run(nm, make_wn(40000, seeds[i])); }

    printf("\n=== NON-STATIONARY 8-REGIME SWITCH TEST (SINGLE LIVING KARYON-5.6!) ===\n");
    struct Seg { const char* name; std::vector<uint8_t> bits; };
    std::vector<Seg> segs = {
        {"NOT1",        make_not1(20000)},
        {"LFSR24",      make_lfsr24(30000)},
        {"Rule30_W128", make_eca(50000, 30, 128, 12345)},
        {"Dyck2_d8",    make_dyck2(40000, 8, 4242, 0)},
        {"Wiki_100k",   load_bits("data/real_wikipedia_stream.txt", 100000)},
        {"Rule150_W128",make_eca(60000, 150, 128, 12345)},
        {"Period7",     make_per7(20000)},
        {"WhiteNoise",  make_wn(40000, 777777)},
    };
    Karyon56 k(12, 2, 1, 2);
    for (auto& seg : segs) {
        size_t N=seg.bits.size(), tail=N-N/4, ok_all=0, ok_t=0, tot_t=0; uint64_t sh0=k.shocks;
        for (size_t i=0;i<N;++i){uint8_t p=k.step(seg.bits[i]);if(p==seg.bits[i])ok_all++;if(i>=tail){ok_t+=(p==seg.bits[i]);tot_t++;}}
        int xl=(k.aux[0].xor_law&&k.aux[0].xor_law->any_locked)?1:0;
        int isd=(k.aux[0].xor_law&&k.aux[0].xor_law->sparse_locked)?1:0;
        printf("%-14s all=%6.2f%% tail=%6.2f%% | nd=%6u sh+=%2lu x(%d,%d) ph(%d,%d,%d)\n",
               seg.name, 100.0*ok_all/N, 100.0*ok_t/tot_t, k.node_count, (unsigned long)(k.shocks-sh0), xl, isd, k.pr.l1.P, k.pr.l2.P, k.pr.l3.P);
    }
    return 0;
}
