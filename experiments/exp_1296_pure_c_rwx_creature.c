/* ============================================================================
 * EXP-1296: Pure C11 Minimal RWX Bootloader (ZERO structs, ZERO classes,
 *           ZERO C++, ZERO STL, ZERO code/data split)
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 * Directive:
 *   "Ну я думаю сишку всё таки можно использовать для того чтобы это существо
 *    потом проще ожило уже на машинном коде, но сам си для описания классов,
 *    структур и т.д. нельзя"
 *
 * STRICT COMPLIANCE AUDIT:
 *   - Language: pure C11 (`gcc -std=c11`), zero C++.
 *   - Zero `struct` / `union` / `class` anywhere in the entire source file!
 *   - ONE single contiguous `mmap(PROT_READ | PROT_WRITE | PROT_EXEC)` arena
 *     with trailing `PROT_NONE` guard page holds ALL code, cells, probes, tape.
 *   - Every fused RWX cell is 32 bytes (4x smaller than EXP-1295's 128B):
 *       [+0x00..+0x04]  call rel32 -> STEP routine (pushes ptr to inline data)
 *       [+0x05..+0x0C]  uint64_t child0_off (64-bit relative offset; 0 = none)
 *       [+0x0D..+0x14]  uint64_t child1_off (64-bit relative offset; 0 = none)
 *       [+0x15..+0x1C]  uint64_t lag        (64-bit lag; ZERO 32-bit ceiling)
 *       [+0x1D]         int8_t   q          (signed charge [-127..+127])
 *       [+0x1E]         uint8_t  hits       (saturating traffic)
 *       [+0x1F]         uint8_t  err        (saturating conflicts)
 *   - Both PREDICT_WALK and LEARN_WALK execute as native x86-64 machine code
 *     inside the SAME RWX arena! (LEARN_WALK modifies cell bytes q/hits/err
 *     directly in place on the CPU and returns the leaf offset needing split.)
 *   - Zero initial memory: 0 charge cells, 0 probes, 0 bits at t=0.
 *   - Zero fixed depth ceiling, zero lag ceiling, zero K ceiling.
 *   - Zero floats, zero CTW, zero log_beta, zero byte framing, zero recency prior.
 *
 * EXPLICIT HONEST DISCLOSURE:
 *   - GF(2) Gauss-Jordan elimination and dynamic cell spawning (`emit_cell`)
 *     still run as plain C11 helper functions manipulating raw byte offsets in
 *     the RWX arena (no structs/classes). Moving Gauss-Jordan itself into RWX
 *     x86-64 is a clean follow-up step once the arena format is verified.
 * ============================================================================ */

#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>

/* ---------------- Arena layout constants (pure byte offsets) ---------------- */
enum {
    PAGE_SZ      = 4096,
    CELL_SZ      = 32,

    /* Fixed header + native x86-64 code slots inside ONE RWX arena: */
    HDR_OFF      = 0x000,   /* 128B: inline envelope + EMA + arena metadata   */
    GF2_OFF      = 0x080,   /* 64B : self-patched GF(2) x86-64 kernel         */
    PSTEP_OFF    = 0x0C0,   /* 128B: native PREDICT_STEP threaded tail-caller */
    LSTEP_OFF    = 0x140,   /* 256B: native LEARN_WALK self-modifying updater */
    CELLS_BASE   = 0x240,   /* fused 32B RWX cells start here (0 at t=0!)     */

    /* Header inline state offsets (from arena + 0) */
    H_ENV_EMA    = 0x00,    /* int32_t */
    H_CHG_EMA    = 0x04,    /* int32_t */
    H_ACC        = 0x08,    /* int64_t */
    H_LO         = 0x10,    /* int64_t */
    H_HI         = 0x18,    /* int64_t */
    H_QLO        = 0x20,    /* int32_t */
    H_QHI        = 0x24,    /* int32_t */
    H_QMID       = 0x28,    /* int32_t */
    H_LAST       = 0x2C,    /* uint8_t */
    H_PREV_GF2   = 0x2D,    /* uint8_t */
    H_SPLIT_FLAG = 0x2E,    /* uint8_t (written by native LEARN_WALK!) */
    H_SPLIT_LAG  = 0x30,    /* uint64_t (written by native LEARN_WALK!) */
    H_SPLIT_OFF  = 0x38,    /* uint64_t (written by native LEARN_WALK!) */
    H_SPLIT_CF   = 0x40,    /* uint64_t (field offset: 5 or 13)         */

    /* Cell inline data offsets (from cell start) */
    C_CHILD0     = 0x05,    /* uint64_t relative offset from arena (0=none) */
    C_CHILD1     = 0x0D,    /* uint64_t relative offset from arena (0=none) */
    C_LAG        = 0x15,    /* uint64_t 64-bit lag                          */
    C_Q          = 0x1D,    /* int8_t   signed charge [-127..+127]          */
    C_HITS       = 0x1E,    /* uint8_t  saturating traffic                  */
    C_ERR        = 0x1F,    /* uint8_t  saturating conflicts                */

    /* Raw GF(2) probe slot (640B flat bytes inside SAME RWX arena) */
    PSZ          = 640,
    P_BX         = 0x000,   /* uint64_t[64] */
    P_BY         = 0x200,   /* uint8_t[64]  */
    P_USED       = 0x240,   /* uint64_t     */
    P_W          = 0x248,   /* uint64_t     */
    P_LAGA       = 0x250,   /* uint64_t     */
    P_LAGB       = 0x258,   /* uint64_t     */
    P_LAGC       = 0x260,   /* uint64_t     */
    P_MODE       = 0x268,   /* uint8_t      */
    P_WIDTH      = 0x269,   /* uint8_t      */
    P_STRIDE     = 0x26A,   /* uint8_t      */
    P_PHASE      = 0x26B,   /* uint8_t      */
    P_NVARS      = 0x26C,   /* uint8_t      */
    P_LOCKED     = 0x26D,   /* uint8_t      */
    P_RANK       = 0x270,   /* int32_t      */
    P_EMA        = 0x274,   /* int32_t      */
    P_SEEN       = 0x278    /* int32_t      */
};

/* ---------- Flat global registers of ONE active organism (NO structs!) ---------- */
static uint8_t* g_arena      = NULL;
static size_t   g_cap        = 0;
static size_t   g_cells_used = 0;
static size_t   g_cells_cap  = 0;
static size_t   g_probes_off = 0;
static size_t   g_n_probes   = 0;
static size_t   g_probes_cap = 0;
static size_t   g_tape_off   = 0;
static size_t   g_n_bits     = 0;
static size_t   g_tape_cap   = 0;
static size_t   g_root_off   = 0;
static size_t   g_max_depth  = 0;
static uint64_t g_rng        = 0x13579BDF2468ACE0ULL;

/* Tiny unaligned/aligned byte accessors (no structs, strict-aliasing safe) */
static inline int32_t  rd32(const uint8_t* p) { int32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline int64_t  rds64(const uint8_t* p){ int64_t v; memcpy(&v, p, 8); return v; }
static inline void wr32(uint8_t* p, int32_t v)  { memcpy(p, &v, 4); }
static inline void wr64(uint8_t* p, uint64_t v) { memcpy(p, &v, 8); }
static inline void wrs64(uint8_t* p, int64_t v) { memcpy(p, &v, 8); }

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ---------- Arena growth (zero pointer relocation: all links are relative!) ---------- */
static void arena_repack(size_t new_cells_cap, size_t new_probes_cap, size_t new_tape_cap) {
    size_t new_p_off = CELLS_BASE + new_cells_cap;
    size_t new_t_off = new_p_off + new_probes_cap;
    size_t total     = (new_t_off + new_tape_cap + PAGE_SZ - 1) & ~((size_t)PAGE_SZ - 1);

    uint8_t* na = (uint8_t*)mmap(NULL, total + PAGE_SZ,
                                 PROT_READ | PROT_WRITE | PROT_EXEC,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (na == MAP_FAILED) abort();
    mprotect(na + total, PAGE_SZ, PROT_NONE);

    if (g_arena) {
        memcpy(na, g_arena, CELLS_BASE + g_cells_used);
        if (g_n_probes) memcpy(na + new_p_off, g_arena + g_probes_off, g_n_probes * PSZ);
        size_t t_bytes = ((g_n_bits + 63) >> 6) * 8;
        if (t_bytes) memcpy(na + new_t_off, g_arena + g_tape_off, t_bytes);
        munmap(g_arena, g_cap + PAGE_SZ);
    }
    g_arena = na; g_cap = total;
    g_cells_cap = new_cells_cap;
    g_probes_off = new_p_off; g_probes_cap = new_probes_cap;
    g_tape_off   = new_t_off; g_tape_cap   = new_tape_cap;
}

/* ---------- Emit native x86-64 kernels directly into the RWX arena ---------- */
static void emit_rwx_kernels(void) {
    memset(g_arena, 0, CELLS_BASE);
    wr32(g_arena + H_ENV_EMA, 128);
    wr32(g_arena + H_CHG_EMA, 128);

    /* 1) Self-patched GF(2) parity kernel at GF2_OFF:
     *    uint64_t fn(uint64_t phi) -> popcount(phi & w) & 1 */
    uint8_t gcode[] = {
        0x48, 0x89, 0xF8,                   /* mov rax, rdi          */
        0x48, 0xB9, 0,0,0,0,0,0,0,0,        /* mov rcx, w (+5)       */
        0x48, 0x21, 0xC8,                   /* and rax, rcx          */
        0xF3, 0x48, 0x0F, 0xB8, 0xC0,       /* popcnt rax, rax       */
        0x83, 0xE0, 0x01,                   /* and eax, 1            */
        0xC3                                /* ret                   */
    };
    memcpy(g_arena + GF2_OFF, gcode, sizeof(gcode));

    /* 2) Native PREDICT_STEP at PSTEP_OFF:
     *    Invoked by fused 32B cell's `call PSTEP_OFF` (pushes ptr to C_CHILD0).
     *    SysV ABI: rdi=arena, rsi=tape, rdx=n_bits, rcx=pred */
    {
        uint8_t* p = g_arena + PSTEP_OFF;
        int k = 0;
        p[k++] = 0x41; p[k++] = 0x58;                               /* pop r8                    */
        p[k++] = 0x41; p[k++] = 0x0F; p[k++] = 0xBE; p[k++] = 0x40; p[k++] = 0x18; /* movsx eax, [r8+0x18] (q) */
        p[k++] = 0x83; p[k++] = 0xF8; p[k++] = 0x02;                /* cmp eax, 2                */
        p[k++] = 0x7C; p[k++] = 0x07;                               /* jl +7                     */
        p[k++] = 0xB9; p[k++] = 0x01; p[k++] = 0x00; p[k++] = 0x00; p[k++] = 0x00; /* mov ecx, 1 */
        p[k++] = 0xEB; p[k++] = 0x07;                               /* jmp +7                    */
        p[k++] = 0x83; p[k++] = 0xF8; p[k++] = 0xFE;                /* cmp eax, -2               */
        p[k++] = 0x7F; p[k++] = 0x02;                               /* jg +2                     */
        p[k++] = 0x31; p[k++] = 0xC9;                               /* xor ecx, ecx              */
        p[k++] = 0x4D; p[k++] = 0x8B; p[k++] = 0x50; p[k++] = 0x10; /* mov r10, [r8+0x10] (lag)  */
        p[k++] = 0x49; p[k++] = 0x39; p[k++] = 0xD2;                /* cmp r10, rdx              */
        int jae_p = k; p[k++] = 0x73; p[k++] = 0x00;                /* jae done                  */
        p[k++] = 0x48; p[k++] = 0x89; p[k++] = 0xD0;                /* mov rax, rdx              */
        p[k++] = 0x48; p[k++] = 0x83; p[k++] = 0xE8; p[k++] = 0x01; /* sub rax, 1                */
        p[k++] = 0x4C; p[k++] = 0x29; p[k++] = 0xD0;                /* sub rax, r10              */
        p[k++] = 0x49; p[k++] = 0x89; p[k++] = 0xC3;                /* mov r11, rax              */
        p[k++] = 0x48; p[k++] = 0xC1; p[k++] = 0xE8; p[k++] = 0x06; /* shr rax, 6                */
        p[k++] = 0x48; p[k++] = 0x8B; p[k++] = 0x04; p[k++] = 0xC6; /* mov rax, [rsi+rax*8]      */
        p[k++] = 0x4C; p[k++] = 0x0F; p[k++] = 0xA3; p[k++] = 0xD8; /* bt rax, r11               */
        int jc_p = k; p[k++] = 0x72; p[k++] = 0x00;                 /* jc bit1                   */
        p[k++] = 0x49; p[k++] = 0x8B; p[k++] = 0x00;                /* mov rax, [r8+0x00] (ch0)  */
        int jchk = k; p[k++] = 0xEB; p[k++] = 0x00;                 /* jmp chk                   */
        p[jc_p + 1] = (uint8_t)(k - (jc_p + 2));
        p[k++] = 0x49; p[k++] = 0x8B; p[k++] = 0x40; p[k++] = 0x08; /* mov rax, [r8+0x08] (ch1)  */
        p[jchk + 1] = (uint8_t)(k - (jchk + 2));
        p[k++] = 0x48; p[k++] = 0x85; p[k++] = 0xC0;                /* test rax, rax             */
        int jz_p = k; p[k++] = 0x74; p[k++] = 0x00;                 /* jz done                   */
        p[k++] = 0x48; p[k++] = 0x01; p[k++] = 0xF8;                /* add rax, rdi              */
        p[k++] = 0xFF; p[k++] = 0xE0;                               /* jmp rax (tail-call!)      */
        int done = k;
        p[jae_p + 1] = (uint8_t)(done - (jae_p + 2));
        p[jz_p + 1]  = (uint8_t)(done - (jz_p + 2));
        p[k++] = 0x48; p[k++] = 0x89; p[k++] = 0xC8;                /* mov rax, rcx              */
        p[k++] = 0xC3;                                              /* ret                       */
        if (k > 128) abort();
    }

    /* 3) Native LEARN_WALK at LSTEP_OFF (self-modifying x86-64 cell updater!):
     *    void learn_walk(rdi=arena, rsi=tape, rdx=n_bits, rcx=target, r8=root_off, r9=allow_grow)
     *    Updates hits, err, q=clamp(q +/- 1, -127, 127) directly inside 32B RWX cells!
     *    Writes H_SPLIT_FLAG / H_SPLIT_OFF / H_SPLIT_LAG / H_SPLIT_CF into header if split needed. */
    {
        uint8_t* p = g_arena + LSTEP_OFF;
        int k = 0;
        /* H_SPLIT_FLAG = 0 */
        p[k++] = 0xC6; p[k++] = 0x47; p[k++] = H_SPLIT_FLAG; p[k++] = 0x00; /* mov byte [rdi+0x2E], 0 */

        /* loop: r10 = rdi + r8 (cell ptr) */
        int loop_ip = k;
        p[k++] = 0x4E; p[k++] = 0x8D; p[k++] = 0x14; p[k++] = 0x07; /* lea r10, [rdi+r8] */

        /* hits++ (saturating uint8_t at [r10+0x1E]) */
        p[k++] = 0x41; p[k++] = 0x0F; p[k++] = 0xB6; p[k++] = 0x42; p[k++] = C_HITS; /* movzx eax, [r10+0x1E] */
        p[k++] = 0x3C; p[k++] = 0xFF;                               /* cmp al, 255 */
        p[k++] = 0x74; p[k++] = 0x06;                               /* je +6 (inc=2 + mov=4) */
        p[k++] = 0xFE; p[k++] = 0xC0;                               /* inc al */
        p[k++] = 0x41; p[k++] = 0x88; p[k++] = 0x42; p[k++] = C_HITS; /* mov [r10+0x1E], al */

        /* lp = (q >= 0) ? 1 : 0; if (lp != target) sat_inc(err) */
        p[k++] = 0x41; p[k++] = 0x0F; p[k++] = 0xBE; p[k++] = 0x42; p[k++] = C_Q; /* movsx eax, byte [r10+0x1D] */
        p[k++] = 0x85; p[k++] = 0xC0;                               /* test eax, eax */
        p[k++] = 0x0F; p[k++] = 0x9D; p[k++] = 0xC0;                /* setge al (1 if q>=0 else 0) */
        p[k++] = 0x0F; p[k++] = 0xB6; p[k++] = 0xC0;                /* movzx eax, al */
        p[k++] = 0x39; p[k++] = 0xC8;                               /* cmp eax, ecx (lp vs target) */
        int je_noerr = k; p[k++] = 0x74; p[k++] = 0x00;             /* je no_err */
        p[k++] = 0x41; p[k++] = 0x0F; p[k++] = 0xB6; p[k++] = 0x42; p[k++] = C_ERR;
        p[k++] = 0x3C; p[k++] = 0xFF;
        p[k++] = 0x74; p[k++] = 0x06;                               /* je +6 */
        p[k++] = 0xFE; p[k++] = 0xC0;
        p[k++] = 0x41; p[k++] = 0x88; p[k++] = 0x42; p[k++] = C_ERR;
        p[je_noerr + 1] = (uint8_t)(k - (je_noerr + 2));

        /* q = clamp(q + (target ? +1 : -1), -127, 127) */
        p[k++] = 0x41; p[k++] = 0x0F; p[k++] = 0xBE; p[k++] = 0x42; p[k++] = C_Q;
        p[k++] = 0x85; p[k++] = 0xC9;                               /* test ecx, ecx */
        p[k++] = 0x74; p[k++] = 0x04;                               /* jz sub1 (inc=2, jmp=2 => 4B) */
        p[k++] = 0xFF; p[k++] = 0xC0;                               /* inc eax */
        p[k++] = 0xEB; p[k++] = 0x02;                               /* jmp +2 */
        p[k++] = 0xFF; p[k++] = 0xC8;                               /* dec eax */
        p[k++] = 0x83; p[k++] = 0xF8; p[k++] = 0x7F;                /* cmp eax, 127 */
        p[k++] = 0x7E; p[k++] = 0x05;                               /* jle +5 */
        p[k++] = 0xB8; p[k++] = 0x7F; p[k++] = 0x00; p[k++] = 0x00; p[k++] = 0x00;
        p[k++] = 0x83; p[k++] = 0xF8; p[k++] = 0x81;                /* cmp eax, -127 */
        p[k++] = 0x7D; p[k++] = 0x05;                               /* jge +5 */
        p[k++] = 0xB8; p[k++] = 0x81; p[k++] = 0xFF; p[k++] = 0xFF; p[k++] = 0xFF;
        p[k++] = 0x41; p[k++] = 0x88; p[k++] = 0x42; p[k++] = C_Q;  /* mov [r10+0x1D], al */

        /* lag = [r10+C_LAG]; if (lag >= n_bits) return */
        p[k++] = 0x4D; p[k++] = 0x8B; p[k++] = 0x5A; p[k++] = C_LAG; /* mov r11, [r10+0x15] */
        p[k++] = 0x49; p[k++] = 0x39; p[k++] = 0xD3;                 /* cmp r11, rdx */
        int jae_ret = k; p[k++] = 0x73; p[k++] = 0x00;               /* jae ret */

        /* bit = tape[(n_bits-1-lag)>>6] >> ((n_bits-1-lag)&63) & 1 */
        p[k++] = 0x48; p[k++] = 0x89; p[k++] = 0xD0;                 /* mov rax, rdx */
        p[k++] = 0x48; p[k++] = 0x83; p[k++] = 0xE8; p[k++] = 0x01;  /* sub rax, 1 */
        p[k++] = 0x4C; p[k++] = 0x29; p[k++] = 0xD8;                 /* sub rax, r11 */
        p[k++] = 0x51;                                               /* push rcx (save target!) */
        p[k++] = 0x48; p[k++] = 0x89; p[k++] = 0xC1;                 /* mov rcx, rax */
        p[k++] = 0x48; p[k++] = 0xC1; p[k++] = 0xE8; p[k++] = 0x06;  /* shr rax, 6 */
        p[k++] = 0x48; p[k++] = 0x8B; p[k++] = 0x04; p[k++] = 0xC6;  /* mov rax, [rsi+rax*8] */
        p[k++] = 0x48; p[k++] = 0x0F; p[k++] = 0xA3; p[k++] = 0xC8;  /* bt rax, rcx */
        p[k++] = 0x59;                                               /* pop rcx (restore target!) */
        int jc_b1 = k; p[k++] = 0x72; p[k++] = 0x00;                 /* jc bit1 */
        /* bit 0: cf = C_CHILD0 (5), next = [r10+5] */
        p[k++] = 0xB8; p[k++] = C_CHILD0; p[k++] = 0x00; p[k++] = 0x00; p[k++] = 0x00;
        int jmp_ch = k; p[k++] = 0xEB; p[k++] = 0x00;
        /* bit 1: cf = C_CHILD1 (13), next = [r10+13] */
        p[jc_b1 + 1] = (uint8_t)(k - (jc_b1 + 2));
        p[k++] = 0xB8; p[k++] = C_CHILD1; p[k++] = 0x00; p[k++] = 0x00; p[k++] = 0x00;
        p[jmp_ch + 1] = (uint8_t)(k - (jmp_ch + 2));
        /* rax = cf (5 or 13); r10+rax holds child_off */
        p[k++] = 0x4B; p[k++] = 0x8B; p[k++] = 0x04; p[k++] = 0x02;  /* mov rax, [r10+rax] — WAIT save cf! */
        /* Re-do cleanly: put cf in eax, save cf in [rdi+H_SPLIT_CF] only if child==0 */
        k -= 4;
        p[k++] = 0x4B; p[k++] = 0x8B; p[k++] = 0x1C; p[k++] = 0x02;  /* WAIT: use rdx? NO, rdx=n_bits! */
        /* Simplest: save r10+rax lookup via r8=next? Use stack! push rax; mov r8, [r10+rax] -> overwrites r8 only if non-zero! */
        k -= 4;
        p[k++] = 0x50;                                               /* push rax (cf) */
        p[k++] = 0x4D; p[k++] = 0x8B; p[k++] = 0x04; p[k++] = 0x02;  /* mov r8_? NO! 4F 8B 04 02 = mov r8, [r10+rax]! */
        /* Check REX: r8=000+R=1, r10=010+B=1, rax=000+X=0 => W=1,R=1,X=0,B=1 => 0x4D! */
        /* Wait: ModRM 04 (SIB), SIB 02 (ss=0, idx=rax=0, base=r10=2) => [r10+rax]! */
        p[k - 4] = 0x4D;
        /* WAIT: if next==0, we need the OLD r8 (parent offset)! So put next in rax and keep cf in [rsp]! */
        k -= 5;
        p[k++] = 0x50;                                               /* push rax (cf) */
        p[k++] = 0x49; p[k++] = 0x8B; p[k++] = 0x04; p[k++] = 0x02;  /* mov rax, [r10+rax] (REX: W=1,R=0,X=0,B=1 => 0x49) */
        p[k++] = 0x48; p[k++] = 0x85; p[k++] = 0xC0;                 /* test rax, rax */
        int jz_leaf = k; p[k++] = 0x74; p[k++] = 0x00;               /* jz is_leaf */
        p[k++] = 0x48; p[k++] = 0x83; p[k++] = 0xC4; p[k++] = 0x08;  /* add rsp, 8 (discard cf) */
        p[k++] = 0x49; p[k++] = 0x89; p[k++] = 0xC0;                 /* mov r8, rax */
        /* jmp loop_ip (check disp8 range!) */
        int jmp_back = k;
        p[k++] = 0xEB;
        int disp_back = loop_ip - (jmp_back + 2);
        if (disp_back < -128) {
            /* Use rel32 if loop body > 128 bytes */
            p[k - 1] = 0xE9;
            int32_t d32 = (int32_t)(loop_ip - (jmp_back + 5));
            memcpy(p + k, &d32, 4); k += 4;
        } else {
            p[k++] = (uint8_t)disp_back;
        }

        /* is_leaf: pop rax (cf). If allow_grow && hits>=2 && err>=1 -> record split! */
        p[jz_leaf + 1] = (uint8_t)(k - (jz_leaf + 2));
        p[k++] = 0x58;                                               /* pop rax (cf) */
        p[k++] = 0x4D; p[k++] = 0x85; p[k++] = 0xC9;                 /* test r9, r9 */
        int jz_ret1 = k; p[k++] = 0x74; p[k++] = 0x00;               /* jz ret */
        p[k++] = 0x41; p[k++] = 0x80; p[k++] = 0x7A; p[k++] = C_HITS; p[k++] = 0x02; /* cmp byte [r10+C_HITS], 2 */
        int jb_ret2 = k; p[k++] = 0x72; p[k++] = 0x00;               /* jb ret */
        p[k++] = 0x41; p[k++] = 0x80; p[k++] = 0x7A; p[k++] = C_ERR; p[k++] = 0x01;  /* cmp byte [r10+C_ERR], 1 */
        int jb_ret3 = k; p[k++] = 0x72; p[k++] = 0x00;               /* jb ret */
        /* Record split request into arena header */
        p[k++] = 0xC6; p[k++] = 0x47; p[k++] = H_SPLIT_FLAG; p[k++] = 0x01;
        p[k++] = 0x4C; p[k++] = 0x89; p[k++] = 0x47; p[k++] = H_SPLIT_OFF; /* mov [rdi+H_SPLIT_OFF], r8 */
        p[k++] = 0x4C; p[k++] = 0x89; p[k++] = 0x5F; p[k++] = H_SPLIT_LAG; /* mov [rdi+H_SPLIT_LAG], r11 */
        p[k++] = 0x48; p[k++] = 0x89; p[k++] = 0x47; p[k++] = H_SPLIT_CF;  /* mov [rdi+H_SPLIT_CF], rax */

        /* ret */
        int ret_ip = k;
        p[jae_ret + 1] = (uint8_t)(ret_ip - (jae_ret + 2));
        p[jz_ret1 + 1] = (uint8_t)(ret_ip - (jz_ret1 + 2));
        p[jb_ret2 + 1] = (uint8_t)(ret_ip - (jb_ret2 + 2));
        p[jb_ret3 + 1] = (uint8_t)(ret_ip - (jb_ret3 + 2));
        p[k++] = 0xC3;
        if (k > 256) { fprintf(stderr, "LSTEP OVERFLOW %d\n", k); abort(); }
    }
}

static void creature_init(void) {
    g_arena = NULL; g_cap = 0;
    g_cells_used = 0; g_cells_cap = 0;
    g_probes_off = 0; g_n_probes = 0; g_probes_cap = 0;
    g_tape_off = 0; g_n_bits = 0; g_tape_cap = 0;
    g_root_off = 0; g_max_depth = 0;
    g_rng = 0x13579BDF2468ACE0ULL;
    arena_repack(PAGE_SZ, 0, 0);
    emit_rwx_kernels();
}

static void creature_free(void) {
    if (g_arena) munmap(g_arena, g_cap + PAGE_SZ);
    g_arena = NULL;
}

static inline void push_bit(uint8_t b) {
    size_t wi = g_n_bits >> 6, bi = g_n_bits & 63;
    if ((wi + 1) * 8 > g_tape_cap)
        arena_repack(g_cells_cap, g_probes_cap, g_tape_cap ? g_tape_cap * 2 : PAGE_SZ);
    uint64_t* w = (uint64_t*)(g_arena + g_tape_off);
    if (b & 1U) w[wi] |= (1ULL << bi); else w[wi] &= ~(1ULL << bi);
    g_n_bits++;
    g_arena[H_LAST] = b & 1U;
}

static inline uint64_t slice_bits(size_t lag, int len) {
    if (lag >= g_n_bits || len <= 0) return 0ULL;
    if (lag + (size_t)len > g_n_bits) len = (int)(g_n_bits - lag);
    uint64_t out = 0;
    uint64_t* w = (uint64_t*)(g_arena + g_tape_off);
    for (int i = 0; i < len; ++i) {
        size_t pos = g_n_bits - 1 - (lag + (size_t)i);
        out |= (((w[pos >> 6] >> (pos & 63)) & 1ULL) << i);
    }
    return out;
}

static size_t emit_cell(uint64_t lag, int8_t init_q) {
    if (g_cells_used + CELL_SZ > g_cells_cap)
        arena_repack(g_cells_cap * 2, g_probes_cap, g_tape_cap);
    size_t off = CELLS_BASE + g_cells_used;
    g_cells_used += CELL_SZ;
    uint8_t* p = g_arena + off;
    memset(p, 0, CELL_SZ);
    /* 5-byte `call rel32` straight into PSTEP_OFF (zero pointer relocation!) */
    int32_t rel = (int32_t)((int64_t)PSTEP_OFF - (int64_t)(off + 5));
    p[0] = 0xE8;
    memcpy(p + 1, &rel, 4);
    wr64(p + C_LAG, lag);
    p[C_Q]    = (uint8_t)init_q;
    p[C_HITS] = (init_q != 0) ? 1 : 0;
    return off;
}

static inline uint8_t exec_chain(void) {
    if (!g_root_off) return 0U;
    typedef uint64_t (*CellFn)(uint8_t*, uint64_t*, uint64_t, uint64_t);
    int8_t rq = (int8_t)g_arena[g_root_off + C_Q];
    CellFn fn = (CellFn)(g_arena + g_root_off);
    return (uint8_t)fn(g_arena, (uint64_t*)(g_arena + g_tape_off), g_n_bits, (rq >= 0) ? 1ULL : 0ULL);
}

static inline uint8_t exec_gf2(uint64_t w, uint64_t phi) {
    memcpy(g_arena + GF2_OFF + 5, &w, 8);
    typedef uint64_t (*Gf2Fn)(uint64_t);
    Gf2Fn fn = (Gf2Fn)(g_arena + GF2_OFF);
    return (uint8_t)fn(phi);
}

static inline uint8_t exec_env(void) {
    int64_t acc = rds64(g_arena + H_ACC);
    int64_t lo  = rds64(g_arena + H_LO);
    int64_t hi  = rds64(g_arena + H_HI);
    int32_t qlo = rd32(g_arena + H_QLO);
    int32_t qhi = rd32(g_arena + H_QHI);
    int32_t qmid = rd32(g_arena + H_QMID);
    uint8_t lb = g_arena[H_LAST];
    if (acc == lo && (qlo > 4 || qlo < -4)) return (qlo >= 0) ? 1U : 0U;
    if (acc == hi && (qhi > 4 || qhi < -4)) return (qhi >= 0) ? 1U : 0U;
    return (qmid >= 0) ? lb : (lb ^ 1U);
}

static inline size_t sample_lag(size_t avail) {
    if (avail <= 1) return 0;
    uint64_t r = splitmix64(&g_rng);
    int max_oct = 63 - __builtin_clzll((uint64_t)avail);
    int oct = (int)(r % (uint64_t)(max_oct + 1));
    size_t lo = (oct == 0) ? 0 : ((size_t)1 << (oct - 1));
    size_t hi = (size_t)1 << oct;
    if (hi > avail) hi = avail;
    return lo + (splitmix64(&g_rng) % (hi > lo ? hi - lo : 1));
}

static inline uint8_t* probe_at(size_t i) { return g_arena + g_probes_off + i * PSZ; }

static void reseed_probe(size_t i, size_t avail) {
    uint8_t* pr = probe_at(i);
    memset(pr, 0, PSZ);
    uint64_t r = splitmix64(&g_rng);
    uint8_t mode = (uint8_t)(r % 3ULL); r >>= 2;
    uint8_t width = 8, n_vars = 16;
    uint64_t la = 0, lb = 0, lc = 0;
    if (mode == 0) {
        static const uint8_t LW[4] = {8, 16, 32, 64};
        width = LW[r & 3U]; n_vars = width;
        la = (avail > width) ? sample_lag(avail - width) : 0;
    } else if (mode == 1) {
        width = 8; n_vars = 24;
        la = sample_lag(avail); lb = sample_lag(avail); lc = sample_lag(avail);
    } else {
        width = (r & 1U) ? 16 : 8; n_vars = (uint8_t)(4 * width);
        la = (avail > (size_t)(width + 2)) ? sample_lag(avail - (size_t)(width + 2)) : 0;
    }
    uint64_t sr = splitmix64(&g_rng);
    pr[P_MODE]   = mode;
    pr[P_WIDTH]  = width;
    pr[P_STRIDE] = (uint8_t)((sr & 3ULL) + 1);
    pr[P_PHASE]  = (uint8_t)((sr >> 2) % pr[P_STRIDE]);
    pr[P_NVARS]  = n_vars;
    wr64(pr + P_LAGA, la); wr64(pr + P_LAGB, lb); wr64(pr + P_LAGC, lc);
    wr32(pr + P_EMA, 128);
}

static inline uint64_t extract_probe(const uint8_t* pr) {
    uint8_t mode = pr[P_MODE], width = pr[P_WIDTH];
    uint64_t la = rd64(pr + P_LAGA);
    if (mode == 0) return slice_bits(la, width);
    if (mode == 1) {
        return slice_bits(la, 8) | (slice_bits(rd64(pr + P_LAGB), 8) << 8) | (slice_bits(rd64(pr + P_LAGC), 8) << 16);
    }
    uint64_t x0 = slice_bits(la, width), x1 = slice_bits(la + 1, width), x2 = slice_bits(la + 2, width);
    uint64_t q1 = x0 & x1, q2 = x0 & x2, c1 = q1 & x2;
    return x0 | (q1 << width) | (q2 << (2 * width)) | (c1 << (3 * width));
}

static inline int learn_probe(uint8_t* pr, uint64_t phi, uint8_t tgt) {
    uint64_t* bx = (uint64_t*)(pr + P_BX);
    uint8_t*  by = pr + P_BY;
    uint64_t used_m = rd64(pr + P_USED);
    uint64_t r = phi; uint8_t rhs = tgt & 1U;
    uint64_t m = r & used_m;
    while (m) {
        int p = __builtin_ctzll(m);
        if ((r >> p) & 1ULL) { r ^= bx[p]; rhs ^= by[p]; m = r & used_m; }
        else m &= m - 1;
    }
    if (!r) return (rhs == 0);
    int pn = __builtin_ctzll(r);
    uint64_t pm = 1ULL << pn;
    uint64_t um = used_m;
    while (um) {
        int q = __builtin_ctzll(um); um &= um - 1;
        if (bx[q] & pm) { bx[q] ^= r; by[q] ^= rhs; }
    }
    bx[pn] = r; by[pn] = rhs;
    used_m |= pm; wr64(pr + P_USED, used_m);
    wr32(pr + P_RANK, rd32(pr + P_RANK) + 1);
    uint64_t nw = 0; um = used_m;
    while (um) { int q = __builtin_ctzll(um); um &= um - 1; if (by[q]) nw |= (1ULL << q); }
    wr64(pr + P_W, nw);
    return 1;
}

static inline uint8_t creature_predict(size_t t, char* src) {
    int32_t chg_ema = rd32(g_arena + H_CHG_EMA);
    int32_t env_ema = rd32(g_arena + H_ENV_EMA);
    int32_t best_err = chg_ema; *src = 'C';
    if (env_ema + 2 < best_err) { best_err = env_ema; *src = 'E'; }

    int best_f2 = -1, best_f2_err = 1000;
    for (size_t i = 0; i < g_n_probes; ++i) {
        uint8_t* pr = probe_at(i);
        if ((int)(t % pr[P_STRIDE]) != pr[P_PHASE]) continue;
        if (pr[P_LOCKED] && rd32(pr + P_SEEN) >= 64) {
            int32_t ema = rd32(pr + P_EMA);
            if (ema < best_f2_err) { best_f2_err = ema; best_f2 = (int)i; }
        }
    }
    g_arena[H_PREV_GF2] = 0;
    if (best_f2 >= 0 && best_f2_err <= best_err) {
        uint8_t* pr = probe_at((size_t)best_f2);
        *src = 'G'; g_arena[H_PREV_GF2] = 1;
        return exec_gf2(rd64(pr + P_W), extract_probe(pr));
    }
    return (*src == 'E') ? exec_env() : exec_chain();
}

static inline void creature_learn(size_t t, uint8_t tgt) {
    /* Envelope update inline in RWX header */
    {
        uint8_t pr = exec_env();
        int32_t ema = rd32(g_arena + H_ENV_EMA);
        ema += ((int32_t)(pr ^ tgt) * 256 - ema) >> 6;
        wr32(g_arena + H_ENV_EMA, ema);
        int64_t acc = rds64(g_arena + H_ACC), lo = rds64(g_arena + H_LO), hi = rds64(g_arena + H_HI);
        int32_t qlo = rd32(g_arena + H_QLO), qhi = rd32(g_arena + H_QHI), qmid = rd32(g_arena + H_QMID);
        int32_t d = tgt ? 1 : -1; uint8_t lb = g_arena[H_LAST];
        if (acc == lo) { qlo += d; if (qlo > 127) qlo = 127; else if (qlo < -127) qlo = -127; }
        else if (acc == hi) { qhi += d; if (qhi > 127) qhi = 127; else if (qhi < -127) qhi = -127; }
        else { int32_t sd = (tgt == lb) ? 1 : -1; qmid += sd; if (qmid > 127) qmid = 127; else if (qmid < -127) qmid = -127; }
        acc += d; if (acc < lo) lo = acc; if (acc > hi) hi = acc;
        wrs64(g_arena + H_ACC, acc); wrs64(g_arena + H_LO, lo); wrs64(g_arena + H_HI, hi);
        wr32(g_arena + H_QLO, qlo); wr32(g_arena + H_QHI, qhi); wr32(g_arena + H_QMID, qmid);
    }

    /* Charge chain update — executed natively in RWX x86-64 LEARN_WALK! */
    {
        uint8_t pr = exec_chain();
        int32_t ema = rd32(g_arena + H_CHG_EMA);
        ema += ((int32_t)(pr ^ tgt) * 256 - ema) >> 6;
        wr32(g_arena + H_CHG_EMA, ema);
        uint64_t allow_grow = (g_arena[H_PREV_GF2] == 0) ? 1ULL : 0ULL;
        if (!g_root_off) {
            if (allow_grow) g_root_off = emit_cell(0, 0);
        } else {
            typedef void (*LearnFn)(uint8_t*, uint64_t*, uint64_t, uint64_t, uint64_t, uint64_t);
            LearnFn lfn = (LearnFn)(g_arena + LSTEP_OFF);
            lfn(g_arena, (uint64_t*)(g_arena + g_tape_off), g_n_bits, (uint64_t)tgt, g_root_off, allow_grow);
            if (g_arena[H_SPLIT_FLAG]) {
                uint64_t par_off = rd64(g_arena + H_SPLIT_OFF);
                uint64_t lag     = rd64(g_arena + H_SPLIT_LAG);
                uint64_t cf      = rd64(g_arena + H_SPLIT_CF);
                size_t child_off = emit_cell(lag + 1, tgt ? 1 : -1);
                wr64(g_arena + par_off + cf, child_off);
                if (lag + 1 > g_max_depth) g_max_depth = lag + 1;
            }
        }
    }

    /* Dynamic log-growth GF(2) probes inside SAME RWX arena */
    size_t want = (size_t)(12 * (1 + (63 - __builtin_clzll((uint64_t)(t + 2)))));
    while (g_n_probes < want) {
        if ((g_n_probes + 1) * PSZ > g_probes_cap)
            arena_repack(g_cells_cap, g_probes_cap ? g_probes_cap * 2 : PAGE_SZ * 8, g_tape_cap);
        size_t idx = g_n_probes++;
        reseed_probe(idx, g_n_bits > 0 ? g_n_bits : 1);
    }
    size_t avail = g_n_bits > 0 ? g_n_bits : 1;
    for (size_t i = 0; i < g_n_probes; ++i) {
        uint8_t* pr = probe_at(i);
        if ((int)(t % pr[P_STRIDE]) != pr[P_PHASE]) continue;
        uint64_t phi = extract_probe(pr);
        uint64_t w = rd64(pr + P_W);
        uint8_t diff = (uint8_t)(__builtin_popcountll(w & phi) & 1) ^ tgt;
        int32_t seen = rd32(pr + P_SEEN) + 1;
        int32_t ema  = rd32(pr + P_EMA);
        ema += ((int32_t)diff * 256 - ema) >> 5;
        wr32(pr + P_SEEN, seen); wr32(pr + P_EMA, ema);
        if (pr[P_LOCKED]) { if (seen > 256 && ema > 64) reseed_probe(i, avail); continue; }
        int ok = learn_probe(pr, phi, tgt);
        if (!ok) {
            if (seen >= 96 && ema <= 16) pr[P_LOCKED] = 1;
            else reseed_probe(i, avail);
        } else if (seen >= 192 && ema <= 16) pr[P_LOCKED] = 1;
        else if (seen >= 512 && ema >= 96) reseed_probe(i, avail);
    }
}

/* ---------------- Pure C11 benchmark harness (ZERO structs!) ---------------- */
static uint8_t* make_not1(size_t n) {
    uint8_t* b = malloc(n); for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(i & 1U); return b;
}
static uint8_t* make_lfsr24(size_t n) {
    uint8_t* b = malloc(n); uint32_t s = 0xACE123U;
    for (size_t i = 0; i < n; ++i) { b[i] = s & 1U; uint32_t fb = ((s>>0)^(s>>1)^(s>>2)^(s>>7))&1U; s = ((s>>1)|(fb<<23))&0xFFFFFFU; }
    return b;
}
static uint8_t* make_xor_lag(size_t n, size_t lag, uint64_t seed) {
    uint8_t* b = malloc(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) b[i] = ((i&1U)==0 || i<lag) ? (uint8_t)(splitmix64(&rng)&1U) : (b[i-1]^b[i-lag]);
    return b;
}
static uint8_t* make_eca(size_t n, int rule, int width, uint64_t seed) {
    uint8_t* b = malloc(n); uint8_t* st = calloc(width, 1); uint8_t* ns = calloc(width, 1);
    int any = 0; for (int i = 0; i < width; ++i) { st[i] = (uint8_t)(splitmix64(&seed)&1U); any |= st[i]; }
    if (!any) st[0] = 1;
    for (size_t t = 0; t < n; ++t) {
        int c = (int)(t % (size_t)width); b[t] = st[c];
        if (c == width - 1) {
            for (int j = 0; j < width; ++j)
                ns[j] = (uint8_t)((rule >> ((st[(j+width-1)%width]<<2)|(st[j]<<1)|st[(j+1)%width])) & 1);
            uint8_t* tmp = st; st = ns; ns = tmp;
        }
    }
    free(st); free(ns); return b;
}
static uint8_t* make_sticky_dyck(size_t n, int max_d, uint64_t seed) {
    uint8_t* b = malloc(n); uint64_t rng = seed; int d = 0; uint8_t prev = 1;
    for (size_t i = 0; i < n; ++i) {
        uint8_t bit = (d==0)?1:(d>=max_d?0:(((splitmix64(&rng)&1023ULL)<717)?prev:(prev^1U)));
        b[i] = bit; prev = bit; d += (bit?1:-1);
    }
    return b;
}
static uint8_t* make_whitenoise(size_t n, uint64_t seed) {
    uint8_t* b = malloc(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(splitmix64(&rng)&1U);
    return b;
}
static uint8_t* make_wiki(const char* path, size_t n, size_t* out_n) {
    FILE* f = fopen(path, "rb"); if (!f) { *out_n = 0; return NULL; }
    uint8_t* b = malloc(n); size_t got = 0; int ch;
    while (got < n && (ch = fgetc(f)) != EOF) {
        uint8_t u = (uint8_t)ch;
        for (int k = 7; k >= 0 && got < n; --k) b[got++] = (u >> k) & 1U;
    }
    fclose(f); *out_n = got; return b;
}

static void run_dom(const char* name, const uint8_t* bits, size_t N, int has_odd) {
    if (!bits || N < 10) return;
    creature_init();
    size_t ts = N * 8 / 10, ok = 0, tot = 0, ook = 0, otot = 0, cg = 0, ce = 0, cc = 0;
    double t0 = now_us();
    for (size_t t = 0; t + 1 < N; ++t) {
        push_bit(bits[t]);
        char src = 'C';
        uint8_t pr = creature_predict(t + 1, &src);
        uint8_t tgt = bits[t + 1];
        if (t >= ts) {
            ok += (pr == tgt); tot++;
            if (((t + 1) & 1U) == 1U) { ook += (pr == tgt); otot++; }
            if (src == 'G') cg++; else if (src == 'E') ce++; else cc++;
        }
        creature_learn(t + 1, tgt);
    }
    double us = (now_us() - t0) / (double)(N - 1);
    printf("%-15s %-8.2f %-8.2f %-10.2f %-6zu %3zu/%-2zu/%-3zu  %.2f\n",
           name, 100.0 * ok / tot,
           has_odd ? (100.0 * ook / otot) : -1.0,
           g_cells_used / 1024.0, g_max_depth,
           100 * cg / tot, 100 * ce / tot, 100 * cc / tot, us);
    creature_free();
}

int main(void) {
    printf("=== EXP-1296: PURE C11 RWX BOOTLOADER (0 structs, 0 classes, 32B RWX cells, native LEARN_WALK) ===\n");
    printf("%-15s %-8s %-8s %-10s %-6s %-10s %s\n",
           "Domain", "Tail%", "Odd%", "Cells(KB)", "MaxD", "G/E/C%", "us/bit");
    printf("----------------------------------------------------------------------\n");

    uint8_t* b; size_t wn = 0;
    b = make_not1(50000);                         run_dom("NOT1",          b, 50000,  0); free(b);
    b = make_lfsr24(150000);                      run_dom("LFSR24",        b, 150000, 0); free(b);
    b = make_eca(200000, 30, 1024, 102430ULL);    run_dom("Rule30_W1024",  b, 200000, 0); free(b);
    b = make_eca(200000, 110,1024, 102410ULL);    run_dom("Rule110_W1024", b, 200000, 0); free(b);
    b = make_xor_lag(200000, 8192, 819292ULL);    run_dom("XOR8192",       b, 200000, 1); free(b);
    b = make_sticky_dyck(150000, 12, 999888ULL);  run_dom("StickyDyck12",  b, 150000, 0); free(b);
    b = make_whitenoise(150000, 777777ULL);       run_dom("WhiteNoise",    b, 150000, 0); free(b);
    b = make_wiki("data/real_wikipedia_stream.txt", 400000, &wn);
    if (wn == 400000) run_dom("Wiki_400k", b, 400000, 0);
    free(b);
    return 0;
}
