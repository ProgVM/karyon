// ============================================================================
// EXP-1422: Pure Zero-Abstraction Raw x86-64 RWX Soup (Clean Register Prologue)
//
// Author: Bazilevs (ProgVM) + Autonomous Lead AI Cyberneticist
//
// Fix from EXP-1421 audit:
//   - Prologue now clears BOTH registers: `31 C0 31 D2` (`xor eax,eax; xor edx,edx`)
//     eliminating stale `dl` register leakage across calls.
//   - Added equal-error intron-pruning (`m_ops < best_ops` accepted at equal error).
//   - Replaced short-period `XOR2(1,5)` (period=7!) with true maximal-period
//     `LFSR15` (`x^15 + x^14 + 1`, period=32767, 2 exact taps).
//
// Zero-Abstraction Compliance:
//   0 structs (except POSIX `sigaction`), 0 classes, 0 lists/vectors/templates,
//   0 helper functions (only signal trampoline + `main()`), 0 solvers/modules,
//   1 contiguous anonymous `mmap(PROT_READ | PROT_WRITE | PROT_EXEC)` + 4KB guard.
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

    const size_t ARENA_SZ = 8u * 1024u * 1024u, GUARD_SZ = 4096u;
    uint8_t* arena = (uint8_t*)mmap(nullptr, ARENA_SZ + GUARD_SZ,
                                    PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) { std::perror("mmap"); return 1; }
    mprotect(arena + ARENA_SZ, GUARD_SZ, PROT_NONE);

    const int POP = 32;
    const int N_OPS = 12;
    const int PRO = 4; // 31 C0 (xor eax,eax) + 31 D2 (xor edx,edx)
    const int code_len = PRO + N_OPS * 8 + 3;
    int* err_tot = (int*)(arena + 0x020000);
    int* err_ops = (int*)(arena + 0x020100);
    uint8_t* tape = arena + 0x030000;

    uint64_t rng = 0x517CC1B727220A95ULL;
    const char* names[7] = {
        "NOT1", "Period7", "LFSR15(14,15)", "Rule30_W128",
        "Rule150_W128", "Wiki_20k", "WhiteNoise"
    };
    const double budgets[7] = { 3.0, 3.0, 15.0, 15.0, 20.0, 15.0, 10.0 };

    printf("=== EXP-1422: PURE RAW x86-64 RWX (xor eax,eax; xor edx,edx; NO dl LEAK) ===\n");
    printf("  0 structs | 0 classes | 0 lists | 0 helper functions | 1 loop in main()\n\n");
    std::fflush(stdout);

    for (int task = 0; task < 7; task++) {
        size_t len = 20000, max_lag = 32;
        if (task == 0) {
            for (size_t i = 0; i < len; i++) tape[i] = (uint8_t)(i & 1);
        } else if (task == 1) {
            const uint8_t p[7] = {1, 0, 1, 1, 0, 0, 1};
            for (size_t i = 0; i < len; i++) tape[i] = p[i % 7];
        } else if (task == 2) {
            uint32_t s = 0x5AC3u;
            for (size_t i = 0; i < len; i++) {
                uint8_t nb = ((s >> 14) ^ (s >> 13)) & 1;
                tape[i] = nb; s = ((s << 1) | nb) & 0x7FFFu;
            }
            max_lag = 20;
        } else if (task == 3 || task == 4) {
            int rule = (task == 3) ? 30 : 150;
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
        } else if (task == 5) {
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

        size_t s1_a = max_lag + 64, s1_b = s1_a + 512;
        size_t s2_a = 8000,         s2_b = s2_a + 512;
        size_t test_a = (len * 8) / 10;

        for (int p = 0; p < POP; p++) {
            uint8_t* code = arena + (size_t)p * 4096u;
            std::memset(code, 0x90, (size_t)code_len);
            code[0] = 0x31; code[1] = 0xC0;
            code[2] = 0x31; code[3] = 0xD2;
            code[code_len - 3] = 0x24; code[code_len - 2] = 0x01; code[code_len - 1] = 0xC3;
            __builtin___clear_cache((char*)code, (char*)(code + code_len));
            err_ops[p] = 0;
        }

        int e0_s1 = 0, e0_s2 = 0;
        for (size_t i = s1_a; i < s1_b; i++) e0_s1 += tape[i];
        for (size_t i = s2_a; i < s2_b; i++) e0_s2 += tape[i];
        int e0_tot = e0_s1 + e0_s2, best_ops = 0;
        for (int p = 0; p < POP; p++) err_tot[p] = e0_tot;

        uint64_t evals = 0, faults = 0;
        auto t0 = std::chrono::steady_clock::now();

        while (e0_tot > 0 || best_ops > 6) {
            evals++;
            if ((evals & 16383ULL) == 0) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= budgets[task]) break;
            }
            if (e0_tot == 0 && evals > 200000) break;

            uint64_t r = (rng += 0x9e3779b97f4a7c15ULL);
            r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ULL; r ^= (r >> 31);
            int a = (int)(r % (uint64_t)POP), b = (int)((r >> 8) % (uint64_t)POP);
            int src = (err_tot[a] < err_tot[b] || (err_tot[a] == err_tot[b] && err_ops[a] <= err_ops[b])) ? a : b;
            if (((r >> 16) & 7) == 0) src = 0;
            int d1 = 1 + (int)((r >> 24) % (uint64_t)(POP - 1));
            int d2 = 1 + (int)((r >> 32) % (uint64_t)(POP - 1));
            int dst = (err_tot[d1] >= err_tot[d2]) ? d1 : d2;

            uint8_t* pdst = arena + (size_t)dst * 4096u;
            std::memcpy(pdst, arena + (size_t)src * 4096u, (size_t)code_len);

            int n_ed = 1 + (((r >> 40) & 3) == 0 ? 1 : 0);
            for (int ed = 0; ed < n_ed; ed++) {
                uint64_t r2 = (rng += 0x9e3779b97f4a7c15ULL);
                r2 = (r2 ^ (r2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
                r2 = (r2 ^ (r2 >> 27)) * 0x94d049bb133111ebULL; r2 ^= (r2 >> 31);
                int slot = (int)(r2 % (uint64_t)N_OPS);
                int kind = (int)((r2 >> 8) % 8ULL);
                uint8_t* p = pdst + PRO + slot * 8;
                std::memset(p, 0x90, 8);
                if (kind == 1 || kind == 7) {
                    int32_t d = -(1 + (int)((r2 >> 16) % max_lag));
                    p[0] = 0x0F; p[1] = 0xB6; p[2] = 0x97; std::memcpy(p + 3, &d, 4);
                } else if (kind == 2) { p[0] = 0x30; p[1] = 0xD0; }
                else if   (kind == 3) { p[0] = 0x20; p[1] = 0xD0; }
                else if   (kind == 4) { p[0] = 0x08; p[1] = 0xD0; }
                else if   (kind == 5) { p[0] = 0x88; p[1] = 0xD0; }
                else if   (kind == 6) { p[0] = 0x34; p[1] = 0x01; }
            }
            __builtin___clear_cache((char*)pdst, (char*)(pdst + code_len));

            int m_ops = 0;
            for (int s = 0; s < N_OPS; s++) if (pdst[PRO + s * 8] != 0x90) m_ops++;

            int m1 = 0, m2 = 0, bad = 0;
            g_fault = 0;
            if (sigsetjmp(g_jmp, 1) != 0) { bad = 1; faults++; }
            else {
                for (size_t i = s1_a; i < s1_b; i++) m1 += (((uint8_t(*)(const uint8_t*))pdst)(tape + i) ^ tape[i]);
                for (size_t i = s2_a; i < s2_b; i++) m2 += (((uint8_t(*)(const uint8_t*))pdst)(tape + i) ^ tape[i]);
            }
            if (bad) { err_tot[dst] = 1000000; continue; }
            int mt = m1 + m2;
            err_tot[dst] = mt;
            err_ops[dst] = m_ops;

            int need_gain = (m_ops > best_ops) ? (m_ops - best_ops) * 20 : 0;
            bool better_err = (m1 <= e0_s1 && m2 <= e0_s2 && mt + need_gain < e0_tot);
            bool simpler_eq = (m1 == e0_s1 && m2 == e0_s2 && mt == e0_tot && m_ops < best_ops);
            if (better_err || simpler_eq) {
                std::memcpy(arena, pdst, (size_t)code_len);
                __builtin___clear_cache((char*)arena, (char*)(arena + code_len));
                e0_s1 = m1; e0_s2 = m2; e0_tot = mt; best_ops = m_ops;
            }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        size_t tok = 0, ttot = 0;
        for (size_t i = test_a; i < len; i++) {
            if (((uint8_t(*)(const uint8_t*))arena)(tape + i) == tape[i]) tok++;
            ttot++;
        }
        printf("  %-16s BLIND_TAIL=%6.2f%%  train=%6.2f%%  ops=%2d/%d  evals=%8lu  flt=%lu  %5.2fs  [",
               names[task], 100.0 * (double)tok / (double)(ttot ? ttot : 1),
               100.0 * (1024 - e0_tot) / 1024.0, best_ops, N_OPS, (unsigned long)evals, (unsigned long)faults, el);
        for (int s = 0; s < N_OPS; s++) {
            uint8_t* p = arena + PRO + s * 8;
            if (p[0] == 0x90) continue;
            if (p[0] == 0x0F && p[1] == 0xB6) { int32_t d = 0; std::memcpy(&d, p + 3, 4); printf("dl=[%d] ", -d); }
            else if (p[0] == 0x30) printf("al^=dl ");
            else if (p[0] == 0x20) printf("al&=dl ");
            else if (p[0] == 0x08) printf("al|=dl ");
            else if (p[0] == 0x88) printf("al=dl ");
            else if (p[0] == 0x34) printf("al^=1 ");
        }
        printf("]\n");
        std::fflush(stdout);
    }

    munmap(arena, ARENA_SZ + GUARD_SZ);
    return 0;
}
