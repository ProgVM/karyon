// ============================================================================
// EXP-1421: Pure Zero-Abstraction Raw x86-64 RWX Soup — Sufficient Relaxation Time
//
// Author: Bazilevs (ProgVM) + Autonomous Lead AI Cyberneticist
//
// Strict KEP Zero-Abstraction Compliance:
//   - 0 structs (only POSIX `struct sigaction` required by OS syscall)
//   - 0 classes
//   - 0 std::vector / std::array / lists / containers / templates
//   - 0 helper functions (only POSIX signal trampoline + `main()`)
//   - 0 solvers / modules (no CTW, GF(2), LSH, ISD, ANF, Stack, Router, MDL)
//   - 1 contiguous anonymous `mmap(PROT_READ | PROT_WRITE | PROT_EXEC)` arena
//     with a `PROT_NONE` guard page.
//
// Hypothesis (KEP Principle #9 — Sufficient Time):
//   In our 0.12s smoke run, the pure raw x86-64 opcode soup (with neutral drift)
//   already hit:
//     NOT1         = 100.00% (0.81 ms)
//     Period7      = 100.00% (30.81 ms)
//     XOR2(1,5)    = 100.00% (3.95 ms)
//     Rule30_W128  =  75.38% (120.89 ms)
//     WhiteNoise   =  47.27% (0/10 ops)
//   With adequate relaxation time (up to 30s per hard task, early stop on exact
//   0-error convergence across a 1024-bit window) and a 32-page RWX soup with
//   tournament selection + neutral drift, how far does pure unguided x86-64
//   self-modification climb on XOR3(1,5,13), LFSR24, Rule30_W128, Rule150_W128,
//   Wiki_20k, and WhiteNoise?
// ============================================================================

#include <chrono>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sys/mman.h>

static sigjmp_buf g_jmp;
static volatile sig_atomic_t g_fault = 0;
static void on_fault(int) {
    g_fault = 1;
    siglongjmp(g_jmp, 1);
}

int main() {
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_fault;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);

    // ONE single contiguous RWX region + 4KB PROT_NONE guard page.
    // Layout inside `arena` (pure raw byte offsets, no structs/lists):
    //   0x000000 .. 0x01FFFF : 32 raw executable x86-64 pages (4KB stride each)
    //                          page 0 = elite, pages 1..31 = drifting soup
    //   0x020000 .. 0x020FFF : flat scalar int arrays (err_cur, err_prev, ops)
    //   0x030000 .. 0x03FFFF : raw incoming bit tape (1 bit per byte)
    //   0x040000 .. 0x43FFFF : flat mutable byte memory (reserved)
    const size_t ARENA_SZ = 8u * 1024u * 1024u;
    const size_t GUARD_SZ = 4096u;
    uint8_t* arena = (uint8_t*)mmap(nullptr, ARENA_SZ + GUARD_SZ,
                                    PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) { std::perror("mmap"); return 1; }
    mprotect(arena + ARENA_SZ, GUARD_SZ, PROT_NONE);

    const int POP = 32;
    const int N_OPS = 12;
    const int code_len = 2 + N_OPS * 8 + 3;
    int* err_tot = (int*)(arena + 0x020000);
    int* err_ops = (int*)(arena + 0x020100);
    uint8_t* tape = arena + 0x030000;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    const char* names[8] = {
        "NOT1", "Period7", "XOR2(1,5)", "XOR3(1,5,13)",
        "LFSR24", "Rule30_W128", "Rule150_W128", "Wiki_20k"
    };

    // Per-task wall-clock relaxation budget (seconds)
    const double budgets[9] = { 5.0, 5.0, 10.0, 30.0, 45.0, 45.0, 45.0, 30.0, 15.0 };

    printf("=== EXP-1421: PURE RAW x86-64 RWX SOUP (SUFFICIENT RELAXATION TIME) ===\n");
    printf("  0 structs | 0 classes | 0 lists/vectors | 0 helper functions | 1 loop in main()\n");
    printf("  0 solvers (no CTW/GF2/LSH/ISD/ANF/Stack/Router/MDL)\n");
    printf("  1 mmap(RWX) = 8 MB + 4 KB PROT_NONE | POP=%d pages | N_OPS=%d x 8B slots\n\n", POP, N_OPS);
    std::fflush(stdout);

    for (int task = 0; task < 9; task++) {
        const char* tname = (task < 8) ? names[task] : "WhiteNoise";
        size_t len = 20000;
        size_t max_lag = 32;
        if (task == 0) {
            for (size_t i = 0; i < len; i++) tape[i] = (uint8_t)(i & 1);
        } else if (task == 1) {
            const uint8_t p[7] = {1, 0, 1, 1, 0, 0, 1};
            for (size_t i = 0; i < len; i++) tape[i] = p[i % 7];
        } else if (task == 2) {
            for (size_t i = 0; i < len; i++) {
                uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                tape[i] = (i < 8) ? (uint8_t)((z ^ (z >> 31)) & 1) : (uint8_t)(tape[i - 1] ^ tape[i - 5]);
            }
        } else if (task == 3) {
            for (size_t i = 0; i < len; i++) {
                uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                tape[i] = (i < 16) ? (uint8_t)((z ^ (z >> 31)) & 1) : (uint8_t)(tape[i - 1] ^ tape[i - 5] ^ tape[i - 13]);
            }
        } else if (task == 4) {
            uint32_t s = 0xACE123u;
            for (size_t i = 0; i < len; i++) {
                uint8_t nb = ((s >> 23) ^ (s >> 22) ^ (s >> 21) ^ (s >> 16)) & 1;
                tape[i] = nb; s = ((s << 1) | nb) & 0xFFFFFFu;
            }
        } else if (task == 5 || task == 6) {
            int rule = (task == 5) ? 30 : 150;
            max_lag = 136;
            uint8_t st[128], ns[128]; uint64_t sd = 12345;
            for (int i = 0; i < 128; i++) {
                uint64_t z = (sd += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                st[i] = (uint8_t)((z ^ (z >> 31)) & 1);
            }
            st[0] |= 1;
            for (size_t t = 0; t < len; t++) {
                int c = (int)(t & 127); tape[t] = st[c];
                if (c == 127) {
                    for (int j = 0; j < 128; j++)
                        ns[j] = (uint8_t)((rule >> ((st[(j + 127) & 127] << 2) | (st[j] << 1) | st[(j + 1) & 127])) & 1);
                    std::memcpy(st, ns, 128);
                }
            }
        } else if (task == 7) {
            std::ifstream f("data/real_wikipedia_stream.txt", std::ios::binary);
            len = 0; char ch;
            while (f.get(ch) && len < 20000)
                for (int k = 7; k >= 0 && len < 20000; k--) tape[len++] = (uint8_t)((ch >> k) & 1);
            max_lag = 64;
        } else {
            for (size_t i = 0; i < len; i++) {
                uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                tape[i] = (uint8_t)((z ^ (z >> 31)) & 1);
            }
        }

        // Split: train relaxation window [max_lag .. 16000], blind held-out tail [16000 .. len]
        // Inside train, evaluate every mutant on 2 disjoint slices of 512 bits (total 1024 bits)
        // for speed AND strong anti-overfitting without any MDL formula.
        size_t s1_a = max_lag + 64,  s1_b = s1_a + 512;
        size_t s2_a = 8000,          s2_b = s2_a + 512;
        size_t test_a = (len * 8) / 10;

        // Initialize all 32 raw RWX pages to `xor eax, eax; nop...; and al, 1; ret`
        for (int p = 0; p < POP; p++) {
            uint8_t* code = arena + (size_t)p * 4096u;
            std::memset(code, 0x90, (size_t)code_len);
            code[0] = 0x31; code[1] = 0xC0;
            code[code_len - 3] = 0x24; code[code_len - 2] = 0x01; code[code_len - 1] = 0xC3;
            __builtin___clear_cache((char*)code, (char*)(code + code_len));
            err_ops[p] = 0;
        }

        // Score initial empty page 0 on the two training slices
        int e0_s1 = 0, e0_s2 = 0;
        for (size_t i = s1_a; i < s1_b; i++) e0_s1 += tape[i];
        for (size_t i = s2_a; i < s2_b; i++) e0_s2 += tape[i];
        int e0_tot = e0_s1 + e0_s2;
        for (int p = 0; p < POP; p++) err_tot[p] = e0_tot;

        uint64_t evals = 0, faults = 0, promos = 0, last_log_ms = 0;
        int best_ops = 0;
        auto t0 = std::chrono::steady_clock::now();
        double budget = budgets[task];

        printf("[%s] max_lag=%zu budget=%.0fs init_err=%d/1024 (%.2f%%)\n",
               tname, max_lag, budget, e0_tot, 100.0 * (1024 - e0_tot) / 1024.0);
        std::fflush(stdout);

        while (e0_tot > 0) {
            evals++;
            if ((evals & 16383ULL) == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= budget) break;
                uint64_t ms_now = (uint64_t)(el * 1000.0);
                if (ms_now - last_log_ms >= 5000) {
                    last_log_ms = ms_now;
                    printf("  ... t=%5.1fs evals=%9lu acc=%.2f%% ops=%d promos=%lu\n",
                           el, (unsigned long)evals, 100.0 * (1024 - e0_tot) / 1024.0,
                           best_ops, (unsigned long)promos);
                    std::fflush(stdout);
                }
            }

            // Pick parent via simple 2-way tournament (preserves low-error + neutral drifting states!)
            uint64_t r = (rng += 0x9e3779b97f4a7c15ULL);
            r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ULL;
            r ^= (r >> 31);
            int a = (int)(r % (uint64_t)POP);
            int b = (int)((r >> 8) % (uint64_t)POP);
            int src = (err_tot[a] <= err_tot[b]) ? a : b;
            // Occasionally restart from elite (page 0) for refinement
            if (((r >> 16) & 7) == 0) src = 0;

            // Replace a random non-elite page (or the worse of two random non-elite pages)
            int d1 = 1 + (int)((r >> 24) % (uint64_t)(POP - 1));
            int d2 = 1 + (int)((r >> 32) % (uint64_t)(POP - 1));
            int dst = (err_tot[d1] >= err_tot[d2]) ? d1 : d2;

            uint8_t* psrc = arena + (size_t)src * 4096u;
            uint8_t* pdst = arena + (size_t)dst * 4096u;
            std::memcpy(pdst, psrc, (size_t)code_len);

            // Mutate 1..3 raw x86-64 instruction slots (equal chance of single/double jumps across plateaus)
            int n_ed = 1 + (int)(((r >> 40) & 3) == 0 ? 1 : 0) + (int)(((r >> 42) & 7) == 0 ? 1 : 0);
            for (int ed = 0; ed < n_ed; ed++) {
                uint64_t r2 = (rng += 0x9e3779b97f4a7c15ULL);
                r2 = (r2 ^ (r2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
                r2 = (r2 ^ (r2 >> 27)) * 0x94d049bb133111ebULL;
                r2 ^= (r2 >> 31);
                int slot = (int)(r2 % (uint64_t)N_OPS);
                int kind = (int)((r2 >> 8) % 7ULL);
                uint8_t* p = pdst + 2 + slot * 8;
                std::memset(p, 0x90, 8);
                if (kind == 1) { // movzx edx, byte [rdi - lag]
                    int32_t d = -(1 + (int)((r2 >> 16) % max_lag));
                    p[0] = 0x0F; p[1] = 0xB6; p[2] = 0x97; std::memcpy(p + 3, &d, 4);
                } else if (kind == 2) { p[0] = 0x30; p[1] = 0xD0; } // xor al, dl
                else if   (kind == 3) { p[0] = 0x20; p[1] = 0xD0; } // and al, dl
                else if   (kind == 4) { p[0] = 0x08; p[1] = 0xD0; } // or  al, dl
                else if   (kind == 5) { p[0] = 0x88; p[1] = 0xD0; } // mov al, dl
                else if   (kind == 6) { p[0] = 0x34; p[1] = 0x01; } // xor al, 1
            }
            __builtin___clear_cache((char*)pdst, (char*)(pdst + code_len));

            int m_ops = 0;
            for (int s = 0; s < N_OPS; s++) if (pdst[2 + s * 8] != 0x90) m_ops++;

            // Execute mutant directly on silicon with hardware fault protection
            int m1 = 0, m2 = 0, bad = 0;
            g_fault = 0;
            if (sigsetjmp(g_jmp, 1) != 0) { bad = 1; faults++; }
            else {
                for (size_t i = s1_a; i < s1_b; i++)
                    m1 += (((uint8_t(*)(const uint8_t*))pdst)(tape + i) ^ tape[i]);
                for (size_t i = s2_a; i < s2_b; i++)
                    m2 += (((uint8_t(*)(const uint8_t*))pdst)(tape + i) ^ tape[i]);
            }
            if (bad) { err_tot[dst] = 1000000; continue; }
            int mt = m1 + m2;
            // Allow neutral drift inside soup pages 1..POP-1!
            err_tot[dst] = mt;
            err_ops[dst] = m_ops;

            // Strict dual-slice + simplicity gate to promote into elite page 0
            // (kills WhiteNoise overfitting while rewarding real compression!)
            int need_gain = (m_ops > best_ops) ? (m_ops - best_ops) * 14 : 0;
            if (m1 <= e0_s1 && m2 <= e0_s2 && mt + need_gain < e0_tot) {
                std::memcpy(arena, pdst, (size_t)code_len);
                __builtin___clear_cache((char*)arena, (char*)(arena + code_len));
                e0_s1 = m1; e0_s2 = m2; e0_tot = mt; best_ops = m_ops; promos++;
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  [+] t=%6.3fs evals=%9lu train=%.2f%% (e=%d+%d) ops=%d/%d\n",
                       el, (unsigned long)evals, 100.0 * (1024 - mt) / 1024.0,
                       m1, m2, m_ops, N_OPS);
                std::fflush(stdout);
            }
        }

        // Blind held-out tail evaluation [80% .. 100%]
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        size_t tok = 0, ttot = 0;
        for (size_t i = test_a; i < len; i++) {
            uint8_t pred = ((uint8_t(*)(const uint8_t*))arena)(tape + i);
            if (pred == tape[i]) tok++;
            ttot++;
        }
        printf("  ==> %-13s BLIND_TAIL=%6.2f%%  train=%6.2f%%  ops=%2d/%d  evals=%lu  flt=%lu  %.2fs  [",
               tname, 100.0 * (double)tok / (double)(ttot ? ttot : 1),
               100.0 * (1024 - e0_tot) / 1024.0, best_ops, N_OPS,
               (unsigned long)evals, (unsigned long)faults, el);
        for (int s = 0; s < N_OPS; s++) {
            uint8_t* p = arena + 2 + s * 8;
            if (p[0] == 0x90) continue;
            if (p[0] == 0x0F && p[1] == 0xB6) {
                int32_t d = 0; std::memcpy(&d, p + 3, 4);
                printf("dl=[%d] ", -d);
            } else if (p[0] == 0x30) printf("al^=dl ");
            else if   (p[0] == 0x20) printf("al&=dl ");
            else if   (p[0] == 0x08) printf("al|=dl ");
            else if   (p[0] == 0x88) printf("al=dl ");
            else if   (p[0] == 0x34) printf("al^=1 ");
        }
        printf("]\n\n");
        std::fflush(stdout);
    }

    munmap(arena, ARENA_SZ + GUARD_SZ);
    return 0;
}
