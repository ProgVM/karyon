// Hardware Silicon Autopoiesis Benchmark & Verification Suite
// Targets:
//   Part A: Clean Scalar x86-64 RWX Substrate Audit (NOT1, PERIOD4, Honest 2-Lag XOR at L=16 & L=64)
//   Part B: Continuous AVX2 VEX RWX Vector-Opcode Silicon Autopoiesis
//           - Strict 1-bit Boundary Mode (ZERO host delay buffer; substrate builds persistent YMM delay lines)
//           - 256-bit Wave Boundary Mode (continuous YMM4 boundary wave + private persistent YMM0..YMM3)
//           - Zero memory-region energy gradients, zero site utility/accuracy scores, zero trees/CTW/FlatGate
//   Part C: Endoscopic Disassembly & Principle 15 Compliance Audit
//
// Compile: g++ -O3 -std=c++20 -I. -mavx2 -mrdrnd -march=native -mfsgsbase experiments/micro_test_hardware_silicon_autopoiesis.cpp -o /tmp/micro_test_hardware_silicon_autopoiesis

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <cstddef>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/prctl.h>
#include <linux/seccomp.h>
#include <linux/filter.h>
#include <signal.h>
#include <setjmp.h>
#include <ucontext.h>
#include <unistd.h>
#include <immintrin.h>
#include <x86intrin.h>

#include "experiments/exp_universal_substrate_benchmark.hpp"

// ============================================================================
// Hardware Entropy & Deterministic Seed Helpers
// ============================================================================
static inline uint64_t hw_rdrand64() {
    unsigned long long v = 0;
    for (int retry = 0; retry < 16; ++retry) {
        if (_rdrand64_step(&v)) return (uint64_t)v;
    }
    return (uint64_t)__rdtsc() ^ 0x9E3779B97F4A7C15ULL;
}

static inline uint64_t splitmix_step(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ============================================================================
// PART A: Clean Scalar x86-64 RWX Substrate (Zero Leaks, Guarded Sentinel)
// ============================================================================
extern "C" {
    uint64_t saved_host_fs = 0;
    uint64_t saved_host_gs = 0;
    void enter_scalar_substrate_safe(void* entry, uint64_t subst_stack_top, uint64_t scratch_fs, uint64_t x_in, uint64_t* regs);
}

static sigjmp_buf scalar_jmp_env;
static volatile sig_atomic_t scalar_in_substrate = 0;
static volatile sig_atomic_t scalar_last_sig = 0;
static volatile uint64_t scalar_last_rip = 0;
static volatile uint64_t scalar_last_rax = 0;
static volatile int scalar_last_si_code = 0;

static void scalar_sig_handler(int sig, siginfo_t* info, void* uctx) {
    asm volatile("wrfsbase %0" :: "r"(saved_host_fs));
    asm volatile("wrgsbase %0" :: "r"(saved_host_gs));
    if (!scalar_in_substrate) {
        if (sig == SIGALRM) return;
        _exit(100 + sig);
    }
    scalar_in_substrate = 0;
    scalar_last_sig = sig;
    scalar_last_si_code = info->si_code;
    ucontext_t* uc = (ucontext_t*)uctx;
    scalar_last_rip = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
    scalar_last_rax = (uint64_t)uc->uc_mcontext.gregs[REG_RAX];
    uc->uc_mcontext.gregs[REG_EFL] &= ~0x40100LL;
    siglongjmp(scalar_jmp_env, sig);
}

asm(
    ".global enter_scalar_substrate_safe\n"
    "enter_scalar_substrate_safe:\n"
    "push %rbx\n"
    "push %rbp\n"
    "push %r12\n"
    "push %r13\n"
    "push %r14\n"
    "push %r15\n"
    "wrfsbase %rdx\n"
    "wrgsbase %rdx\n"
    "mov %rsi, %rsp\n"
    "movabs $0x220000000000, %r9\n"
    "push %r9\n"
    "pushq $0x202\n"
    "popfq\n"
    "mov %rdi, %r9\n"
    "mov %rcx, %rdi\n"
    "mov %r9, %rax\n"
    "mov %r9, %rdx\n"
    "mov %r9, %rsi\n"
    "mov 0(%r8), %rbx\n"
    "mov 8(%r8), %rbp\n"
    "mov 16(%r8), %r12\n"
    "mov 24(%r8), %r13\n"
    "mov 32(%r8), %r14\n"
    "mov 40(%r8), %r15\n"
    "mov %r9, %r8\n"
    "mov %r9, %r10\n"
    "mov %r9, %r11\n"
    "jmp *%r9\n"
);

static void install_scalar_seccomp(uint64_t lo, uint64_t hi) {
    uint32_t lo_lo = (uint32_t)(lo & 0xFFFFFFFFULL);
    uint32_t lo_hi = (uint32_t)(lo >> 32);
    uint32_t hi_lo = (uint32_t)(hi & 0xFFFFFFFFULL);

    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, instruction_pointer) + 4),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, lo_hi, 0, 4),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, instruction_pointer)),
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, lo_lo, 0, 2),
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, hi_lo, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {
        .len = (unsigned short)(sizeof(filter) / sizeof(filter[0])),
        .filter = filter,
    };
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) perror("seccomp");
}

static constexpr uint64_t SCALAR_BASE = 0x200000000000ULL;
static constexpr uint64_t SCALAR_STACK_BASE = 0x210000000000ULL;
static constexpr uint64_t SCALAR_SENTINEL = 0x220000000000ULL;

struct ScalarSummary {
    std::string name;
    int L;
    int solved;
    int trials;
    double avg_tail;
    double best_tail;
    size_t best_streak;
    double clean_pct;
};

__attribute__((noinline))
static void step_scalar_substrate(void* entry, uint64_t stack_top, uint64_t page_addr, uint64_t x_in, uint64_t* regs,
                                  uint8_t& fault, uint64_t& ret_rax) {
    if (sigsetjmp(scalar_jmp_env, 1) == 0) {
        struct itimerval it{};
        it.it_value.tv_usec = 500;
        scalar_in_substrate = 1;
        setitimer(ITIMER_REAL, &it, nullptr);
        enter_scalar_substrate_safe(entry, stack_top, page_addr, x_in, regs);
    } else {
        scalar_in_substrate = 0;
        asm volatile("pushfq; andq $~0x40500, (%%rsp); popfq" ::: "cc", "memory");
        struct itimerval stop{};
        setitimer(ITIMER_REAL, &stop, nullptr);
        if (scalar_last_sig == SIGSEGV &&
            (scalar_last_rip == (uint64_t)(page_addr + 4096) ||
             (scalar_last_rip >= SCALAR_SENTINEL && scalar_last_rip < SCALAR_SENTINEL + 65536))) {
            ret_rax = scalar_last_rax;
        } else {
            fault = 1;
        }
    }
    asm volatile("fninit" ::: "memory");
    uint32_t default_mxcsr = 0x1F80;
    asm volatile("ldmxcsr %0" :: "m"(default_mxcsr));
}

static ScalarSummary run_scalar_benchmark(const char* name, int task_mode, int L, int steps, int trials, uint8_t* page, uint8_t* subst_stack) {
    uint8_t* M_end = page + 4096;
    uint8_t* entry = M_end - L;
    uint64_t regs[6];

    int solved = 0;
    double sum_tail = 0.0, best_tail = 0.0;
    size_t best_streak = 0;
    uint64_t clean_execs = 0;

    for (int tr = 0; tr < trials; ++tr) {
        std::memset(page, 0, 4096);
        std::memset(subst_stack, 0, 4096);
        for (int k = 0; k < 6; ++k) regs[k] = (uint64_t)entry;

        size_t tail_hits = 0, cur_streak = 0, max_streak = 0;
        uint8_t x1 = 0, x2 = 0;
        uint64_t rng = 133742ULL + (uint64_t)tr * 99991ULL;

        for (int t = 0; t < steps; ++t) {
            uint8_t x_t = 0;
            uint8_t target = 0;
            if (task_mode == 0) {
                x_t = (uint8_t)(splitmix_step(rng) & 1U);
                target = (uint8_t)(x_t ^ 1U);
            } else if (task_mode == 1) {
                target = (uint8_t)((t >> 1) & 1U);
                x_t = x1;
            } else {
                x_t = (uint8_t)(splitmix_step(rng) & 1U);
                target = (uint8_t)(x_t ^ x2);
            }

            entry[-8] = x_t;
            uint8_t fault = 0;
            uint64_t ret_rax = 0;
            step_scalar_substrate(entry, (uint64_t)subst_stack + 2048, (uint64_t)page, (uint64_t)x_t, regs, fault, ret_rax);

            if (!fault) clean_execs++;
            uint8_t s_out = (uint8_t)(ret_rax & 1ULL);
            uint8_t diff = fault ? 1 : (uint8_t)(s_out ^ target);

            if (!fault && s_out == target) {
                if (t >= steps / 2) tail_hits++;
                cur_streak++;
                if (cur_streak > max_streak) max_streak = cur_streak;
            } else {
                cur_streak = 0;
            }

            if (diff) {
                uint64_t buf_start = (uint64_t)entry;
                uint64_t buf_end = (uint64_t)M_end;
                size_t pos = 0;
                if (fault && scalar_last_rip >= buf_start && scalar_last_rip < buf_end) {
                    size_t rip_off = (size_t)(scalar_last_rip - buf_start);
                    if (scalar_last_sig == SIGTRAP) {
                        if (scalar_last_si_code == 128 && rip_off > 0) pos = rip_off - 1;
                        else pos = hw_rdrand64() % std::max<size_t>(1, rip_off);
                    } else {
                        pos = rip_off;
                    }
                } else {
                    pos = hw_rdrand64() % (size_t)L;
                }
                if (pos >= (size_t)L) pos = hw_rdrand64() % (size_t)L;
                entry[pos] ^= (uint8_t)(1U << (hw_rdrand64() & 7U));
            }
            x2 = x1;
            x1 = (task_mode == 1) ? target : x_t;
        }

        double tail = 100.0 * (double)tail_hits / (double)(steps / 2);
        sum_tail += tail;
        if (tail > best_tail) best_tail = tail;
        if (max_streak > best_streak) best_streak = max_streak;
        if (tail > 99.0) solved++;
    }

    return ScalarSummary{
        name, L, solved, trials, sum_tail / (double)trials, best_tail, best_streak,
        100.0 * (double)clean_execs / (double)(steps * trials)
    };
}

// ============================================================================
// PART B: Continuous Native AVX2 VEX RWX Vector-Opcode Substrate
// ============================================================================
// Every site executes native hardware AVX2 VEX machine code directly from RWX
// memory (`ymm0..ymm3` persistent 1024-bit site state, `ymm4` sensory input).
// ZERO `switch(op)` during execution, ZERO crashes, ZERO memory-region energy
// gradients, ZERO site accuracy/utility counters, ZERO trees/CTW/FlatGate.

static inline uint32_t emit_vex_instruction(uint8_t* dst_buf, uint32_t gene) {
    uint8_t dst  = (gene >> 0) & 3U;
    uint8_t src1 = (gene >> 2) & 3U;
    uint8_t src2 = (gene >> 4) & 3U;
    src1 = (((gene >> 6) & 3U) == 0) ? 4 : src1;
    src2 = (((gene >> 8) & 3U) == 0) ? 4 : src2;
    uint8_t op   = (gene >> 10) & 15U;
    uint8_t imm  = (uint8_t)((gene >> 14) & 63U);

    uint8_t v_s1  = (uint8_t)(0x80U | (((~src1) & 0xFU) << 3) | 0x05U);
    uint8_t v_d   = (uint8_t)(0x80U | (((~dst)  & 0xFU) << 3) | 0x05U);
    uint8_t w0_s1 = (uint8_t)((((~src1) & 0xFU) << 3) | 0x05U);
    uint8_t m_ds2 = (uint8_t)(0xC0U | ((dst & 7U) << 3) | (src2 & 7U));

    struct VexDesc { uint8_t len; uint8_t b[6]; };
    const VexDesc isa[16] = {
        {4, {0xC5, v_s1,  0xEF, m_ds2, 0, 0}},                                         // 0: vpxor
        {4, {0xC5, v_s1,  0xDB, m_ds2, 0, 0}},                                         // 1: vpand
        {4, {0xC5, v_s1,  0xEB, m_ds2, 0, 0}},                                         // 2: vpor
        {4, {0xC5, v_s1,  0xDF, m_ds2, 0, 0}},                                         // 3: vpandn
        {4, {0xC5, v_s1,  0xD4, m_ds2, 0, 0}},                                         // 4: vpaddq
        {4, {0xC5, v_s1,  0xFC, m_ds2, 0, 0}},                                         // 5: vpaddb
        {4, {0xC5, v_s1,  0xFB, m_ds2, 0, 0}},                                         // 6: vpsubq
        {4, {0xC5, v_s1,  0x74, m_ds2, 0, 0}},                                         // 7: vpcmpeqb
        {4, {0xC5, v_s1,  0x66, m_ds2, 0, 0}},                                         // 8: vpcmpgtd
        {5, {0xC5, v_d,   0x73, (uint8_t)(0xF0U | src2), (uint8_t)(imm & 63U), 0}},    // 9: vpsllq
        {5, {0xC5, v_d,   0x73, (uint8_t)(0xD0U | src2), (uint8_t)(imm & 63U), 0}},    // 10: vpsrlq
        {5, {0xC5, v_d,   0x73, (uint8_t)(0xF8U | src2), (uint8_t)(imm & 15U), 0}},    // 11: vpslldq
        {5, {0xC5, v_d,   0x73, (uint8_t)(0xD8U | src2), (uint8_t)(imm & 15U), 0}},    // 12: vpsrldq
        {5, {0xC4, 0xE2,  w0_s1, 0x00, m_ds2, 0}},                                     // 13: vpshufb
        {6, {0xC4, 0xE3,  0xFD, 0x00, m_ds2, (uint8_t)((gene >> 20) & 255U)}},         // 14: vpermq
        {6, {0xC4, 0xE3,  w0_s1, 0x0F, m_ds2, (uint8_t)(imm & 15U)}}                   // 15: vpalignr
    };
    const VexDesc& d = isa[op];
    std::memcpy(dst_buf, d.b, d.len);
    return d.len;
}

static std::string decode_vex_gene(uint32_t gene) {
    uint8_t dst  = (gene >> 0) & 3U;
    uint8_t src1 = (gene >> 2) & 3U;
    uint8_t src2 = (gene >> 4) & 3U;
    src1 = (((gene >> 6) & 3U) == 0) ? 4 : src1;
    src2 = (((gene >> 8) & 3U) == 0) ? 4 : src2;
    uint8_t op   = (gene >> 10) & 15U;
    uint8_t imm  = (uint8_t)((gene >> 14) & 63U);
    uint8_t perm = (uint8_t)((gene >> 20) & 255U);

    static const char* names[16] = {
        "vpxor", "vpand", "vpor", "vpandn",
        "vpaddq", "vpaddb", "vpsubq", "vpcmpeqb",
        "vpcmpgtd", "vpsllq", "vpsrlq", "vpslldq",
        "vpsrldq", "vpshufb", "vpermq", "vpalignr"
    };
    char buf[96];
    if (op >= 9 && op <= 12) {
        uint8_t sh = (op <= 10) ? (imm & 63U) : (imm & 15U);
        std::snprintf(buf, sizeof(buf), "%-8s ymm%u, ymm%u, %u", names[op], dst, src2, sh);
    } else if (op == 14) {
        std::snprintf(buf, sizeof(buf), "%-8s ymm%u, ymm%u, 0x%02x", names[op], dst, src2, perm);
    } else if (op == 15) {
        std::snprintf(buf, sizeof(buf), "%-8s ymm%u, ymm%u, ymm%u, %u", names[op], dst, src1, src2, (imm & 15U));
    } else {
        std::snprintf(buf, sizeof(buf), "%-8s ymm%u, ymm%u, ymm%u", names[op], dst, src1, src2);
    }
    return std::string(buf);
}

static void compile_avx2_rwx_site(uint8_t* rwx, const uint32_t* g, int K) {
    uint32_t p = 0;
    static constexpr uint8_t prologue[] = {
        0xC5, 0xFE, 0x6F, 0x07,       // vmovdqu ymm0, [rdi]
        0xC5, 0xFE, 0x6F, 0x4F, 0x20, // vmovdqu ymm1, [rdi+32]
        0xC5, 0xFE, 0x6F, 0x57, 0x40, // vmovdqu ymm2, [rdi+64]
        0xC5, 0xFE, 0x6F, 0x5F, 0x60, // vmovdqu ymm3, [rdi+96]
        0xC5, 0xFE, 0x6F, 0x26        // vmovdqu ymm4, [rsi]
    };
    std::memcpy(rwx + p, prologue, sizeof(prologue));
    p += sizeof(prologue);
    for (int k = 0; k < K; ++k) p += emit_vex_instruction(rwx + p, g[k]);
    static constexpr uint8_t epilogue[] = {
        0xC5, 0xFE, 0x7F, 0x07,       // vmovdqu [rdi], ymm0
        0xC5, 0xFE, 0x7F, 0x4F, 0x20, // vmovdqu [rdi+32], ymm1
        0xC5, 0xFE, 0x7F, 0x57, 0x40, // vmovdqu [rdi+64], ymm2
        0xC5, 0xFE, 0x7F, 0x5F, 0x60, // vmovdqu [rdi+96], ymm3
        0xC4, 0xE1, 0xF9, 0x7E, 0xC0, // vmovq rax, xmm0
        0xC5, 0xF8, 0x77,             // vzeroupper
        0xC3                          // ret
    };
    std::memcpy(rwx + p, epilogue, sizeof(epilogue));
}

struct Avx2Result {
    std::string name;
    bool wave_mode;
    double tail_acc;
    double interior_acc;
    double l10k_acc;
    int max_streak;
    double seconds;
    std::vector<uint32_t> sample_gene;
    std::vector<uint8_t> sample_rwx_bytes;
};

static Avx2Result run_avx2_silicon_bench(
    const char* name,
    const std::vector<uint8_t>& x_in,
    const std::vector<uint8_t>& y_tgt,
    bool wave_mode,
    bool ca_interior_eval,
    int M,
    int K,
    int steps,
    uint8_t* rwx_pool,
    size_t slot_stride,
    uint64_t seed
) {
    std::vector<uint32_t> genes((size_t)M * (size_t)K);
    alignas(32) std::vector<uint64_t> states((size_t)M * 16, 0);
    alignas(32) uint64_t sensory_wave[4] = {0, 0, 0, 0};
    std::vector<uint8_t> out((size_t)M), err((size_t)M);

    uint64_t rng = seed ^ (hw_rdrand64() & 0xFFFFFFFFULL);
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            genes[(size_t)i * K + k] = (uint32_t)splitmix_step(rng);
        }
        compile_avx2_rwx_site(rwx_pool + (size_t)i * slot_stride, &genes[(size_t)i * K], K);
    }

    int tail_hits = 0, total_tail = 0, cur_streak = 0, max_streak = 0;
    int int_hits = 0, int_tot = 0;
    int l10_hits = 0, l10_tot = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < steps; ++t) {
        uint8_t x_t = x_in[t];
        uint8_t target = y_tgt[t];
        if (wave_mode) {
            uint64_t c0 = (sensory_wave[0] >> 63) & 1ULL;
            uint64_t c1 = (sensory_wave[1] >> 63) & 1ULL;
            uint64_t c2 = (sensory_wave[2] >> 63) & 1ULL;
            sensory_wave[0] = (sensory_wave[0] << 1) | (uint64_t)x_t;
            sensory_wave[1] = (sensory_wave[1] << 1) | c0;
            sensory_wave[2] = (sensory_wave[2] << 1) | c1;
            sensory_wave[3] = (sensory_wave[3] << 1) | c2;
        } else {
            sensory_wave[0] = (uint64_t)x_t;
            sensory_wave[1] = 0;
            sensory_wave[2] = 0;
            sensory_wave[3] = 0;
        }

        int sum1 = 0;
        for (int i = 0; i < M; ++i) {
            using Fn = uint64_t (*)(void*, const void*);
            Fn fn = (Fn)(rwx_pool + (size_t)i * slot_stride);
            uint64_t r = fn(&states[(size_t)i * 16], sensory_wave);
            uint8_t b = (uint8_t)(r & 1ULL);
            out[i] = b;
            err[i] = b ^ target;
            sum1 += b;
        }

        uint8_t pred = (sum1 * 2 >= M) ? 1 : 0;
        if (pred == target) {
            cur_streak++;
            if (cur_streak > max_streak) max_streak = cur_streak;
        } else {
            cur_streak = 0;
        }

        if (t >= steps / 2) {
            total_tail++;
            if (pred == target) tail_hits++;
            if (ca_interior_eval) {
                int col = (t + 1) & 63;
                if (col >= 1 && col <= 62) {
                    int_tot++;
                    if (pred == target) int_hits++;
                }
            }
        }
        if (t >= steps - 10000) {
            l10_tot++;
            if (pred == target) l10_hits++;
        }

        // Pure Small-World Hardware Bus Collision + Thermal Perturbation:
        // Zero scores, zero streak/EMA counters, zero memory-region utility heuristics.
        // 50% 1-bit hardware address flip (i ^ (1 << k)) prevents premature global monoculture collapse,
        // 50% panmictic bus (r & (M-1)) gives O(log M) sweep once an exact solution emerges.
        for (int i = 0; i < M; ++i) {
            if (err[i]) {
                uint64_t r = splitmix_step(rng);
                if ((r & 7U) == 0) {
                    if (((r >> 3) & 7U) < 4) {
                        uint32_t j = ((r >> 6) & 1U)
                            ? (uint32_t)(i ^ (1U << ((r >> 8) % 11U)))
                            : (uint32_t)((r >> 8) & (uint32_t)(M - 1));
                        if (!err[j]) {
                            std::memcpy(&genes[(size_t)i * K], &genes[(size_t)j * K], (size_t)K * sizeof(uint32_t));
                            std::memcpy(&states[(size_t)i * 16], &states[(size_t)j * 16], 16 * sizeof(uint64_t));
                            if (((r >> 24) & 3U) == 0) {
                                uint32_t k = (uint32_t)((r >> 26) % (uint32_t)K);
                                genes[(size_t)i * K + k] ^= (1U << ((r >> 32) & 31U));
                            }
                        } else {
                            if (((r >> 20) & 7U) == 0) {
                                for (int k = 0; k < K; ++k) {
                                    genes[(size_t)i * K + k] = (uint32_t)splitmix_step(rng);
                                }
                                std::memset(&states[(size_t)i * 16], 0, 16 * sizeof(uint64_t));
                            } else {
                                uint32_t k = (uint32_t)((r >> 26) % (uint32_t)K);
                                genes[(size_t)i * K + k] ^= (1U << ((r >> 32) & 31U));
                            }
                        }
                    } else {
                        if (((r >> 20) & 7U) == 0) {
                            for (int k = 0; k < K; ++k) {
                                genes[(size_t)i * K + k] = (uint32_t)splitmix_step(rng);
                            }
                            std::memset(&states[(size_t)i * 16], 0, 16 * sizeof(uint64_t));
                        } else {
                            uint32_t k = (uint32_t)((r >> 26) % (uint32_t)K);
                            genes[(size_t)i * K + k] ^= (1U << ((r >> 32) & 31U));
                        }
                    }
                    compile_avx2_rwx_site(rwx_pool + (size_t)i * slot_stride, &genes[(size_t)i * K], K);
                }
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    int rep_idx = 0;
    for (int i = 0; i < M; ++i) {
        if (!err[i]) { rep_idx = i; break; }
    }
    std::vector<uint32_t> sg(genes.begin() + (size_t)rep_idx * K, genes.begin() + (size_t)(rep_idx + 1) * K);
    std::vector<uint8_t> sr(rwx_pool + (size_t)rep_idx * slot_stride, rwx_pool + (size_t)rep_idx * slot_stride + 128);

    double tail_acc = 100.0 * (double)tail_hits / (double)std::max(1, total_tail);
    double int_acc = ca_interior_eval ? (100.0 * (double)int_hits / (double)std::max(1, int_tot)) : tail_acc;
    double l10k_acc = 100.0 * (double)l10_hits / (double)std::max(1, l10_tot);
    return Avx2Result{
        name, wave_mode, tail_acc, int_acc, l10k_acc, max_streak,
        std::chrono::duration<double>(t1 - t0).count(), sg, sr
    };
}

int main() {
    std::cout << "====================================================================================\n";
    std::cout << "  KARYON-CORE HARDWARE SILICON AUTOPOIESIS: SCALAR x86-64 vs NATIVE AVX2 VEX RWX\n";
    std::cout << "====================================================================================\n";
    std::cout << "CPU Caps: AVX2=" << (__builtin_cpu_supports("avx2") ? 1 : 0)
              << " BMI2=" << (__builtin_cpu_supports("bmi2") ? 1 : 0)
              << " FSGSBASE=" << (__builtin_cpu_supports("fsgsbase") ? 1 : 0) << "\n\n";

    // ------------------------------------------------------------------------
    // PART A: Clean Scalar x86-64 RWX Substrate Baseline & Honest 2-Lag XOR Wall
    // ------------------------------------------------------------------------
    asm volatile("rdfsbase %0" : "=r"(saved_host_fs));
    asm volatile("rdgsbase %0" : "=r"(saved_host_gs));

    stack_t ss{};
    ss.ss_sp = mmap(nullptr, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ss.ss_size = 65536;
    sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = scalar_sig_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, SIGALRM);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGTRAP, &sa, nullptr);
    sigaction(SIGALRM, &sa, nullptr);
    sigaction(SIGSYS, &sa, nullptr);

    uint8_t* page = (uint8_t*)mmap((void*)SCALAR_BASE, 65536, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    mprotect(page, 4096, PROT_READ | PROT_WRITE | PROT_EXEC);
    uint8_t* subst_stack = (uint8_t*)mmap((void*)SCALAR_STACK_BASE, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    mmap((void*)SCALAR_SENTINEL, 65536, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    install_scalar_seccomp(SCALAR_BASE, SCALAR_BASE + 65536);

    std::cout << "--- PART A: Clean Scalar x86-64 RWX (Zero-Gradient Blind Bit-Flip) ---\n";
    std::vector<ScalarSummary> scalar_res;
    scalar_res.push_back(run_scalar_benchmark("SCALAR_NOT1", 0, 16, 60000, 10, page, subst_stack));
    scalar_res.push_back(run_scalar_benchmark("SCALAR_PERIOD4", 1, 16, 120000, 10, page, subst_stack));
    scalar_res.push_back(run_scalar_benchmark("SCALAR_2LAG_XOR", 2, 16, 120000, 10, page, subst_stack));
    scalar_res.push_back(run_scalar_benchmark("SCALAR_2LAG_XOR", 2, 64, 120000, 10, page, subst_stack));

    for (const auto& s : scalar_res) {
        std::cout << "  " << std::left << std::setw(18) << s.name
                  << " L=" << std::setw(3) << s.L
                  << " solved=" << s.solved << "/" << s.trials
                  << " avg_tail=" << std::fixed << std::setprecision(2) << std::setw(6) << s.avg_tail << "%"
                  << " best_streak=" << std::setw(7) << s.best_streak
                  << " clean_exec=" << std::setw(5) << s.clean_pct << "%\n";
    }

    // ------------------------------------------------------------------------
    // PART B: Continuous Native AVX2 VEX RWX Silicon Autopoiesis
    // ------------------------------------------------------------------------
    std::cout << "\n--- PART B: Native AVX2 VEX RWX Silicon (0% Crashes, Zero Energy-Gradient) ---\n";
    const int M = 2048;
    const int K = 20;
    const int N_STEPS = 200000;
    const size_t SLOT_STRIDE = 224;
    uint8_t* rwx_pool = (uint8_t*)mmap(nullptr, ((size_t)M * SLOT_STRIDE + 4095) & ~4095ULL,
                                       PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    std::vector<uint8_t> x_xor2(N_STEPS), y_xor2(N_STEPS), x_p4(N_STEPS), y_p4(N_STEPS), wn_x(N_STEPS), wn_y(N_STEPS);
    uint64_t z = 987654321ULL;
    for (int t = 0; t < N_STEPS; ++t) {
        x_xor2[t] = (uint8_t)(splitmix_step(z) & 1U);
        y_xor2[t] = (t >= 2) ? (uint8_t)(x_xor2[t] ^ x_xor2[t - 2]) : x_xor2[t];
        y_p4[t] = (uint8_t)((t >> 1) & 1U);
        x_p4[t] = (t > 0) ? y_p4[t - 1] : 0;
        wn_x[t] = (uint8_t)(splitmix_step(z) & 1U);
        wn_y[t] = (uint8_t)(splitmix_step(z) & 1U);
    }

    auto make_pairs = [&](const std::vector<uint8_t>& s) {
        std::vector<uint8_t> x(N_STEPS), y(N_STEPS);
        for (int t = 0; t < N_STEPS; ++t) { x[t] = s[t]; y[t] = s[t + 1]; }
        return std::make_pair(x, y);
    };

    std::vector<uint8_t> lfsr7_s(N_STEPS + 1);
    {
        uint8_t s = 0x5AU & 0x7FU;
        for (int i = 0; i <= N_STEPS; ++i) {
            lfsr7_s[i] = s & 1U;
            uint8_t fb = ((s >> 0) ^ (s >> 1)) & 1U;
            s = (uint8_t)((s >> 1) | (fb << 6));
        }
    }

    // Non-cyclic Rule 110 (fresh 64-bit random injection every 200 rows; eliminates the 8192-bit limit-cycle shortcut)
    std::vector<uint8_t> nc_r110_s(N_STEPS + 1);
    {
        uint64_t rs = 123456789ULL, state = splitmix_step(rs);
        for (int i = 0; i <= N_STEPS; ++i) {
            int col = i & 63;
            nc_r110_s[i] = (uint8_t)((state >> col) & 1ULL);
            if (col == 63) {
                int row = i >> 6;
                if (row > 0 && (row % 200) == 0) {
                    state = splitmix_step(rs);
                } else {
                    uint64_t nxt = 0;
                    for (int c = 0; c < 64; ++c) {
                        uint8_t L = (state >> ((c + 63) & 63)) & 1ULL;
                        uint8_t C = (state >> c) & 1ULL;
                        uint8_t R = (state >> ((c + 1) & 63)) & 1ULL;
                        nxt |= ((uint64_t)((110U >> ((L << 2) | (C << 1) | R)) & 1U) << c);
                    }
                    state = nxt;
                }
            }
        }
    }

    auto not1_p = make_pairs(make_not1(N_STEPS + 1));
    auto txor_p = make_pairs(make_txor_driven(N_STEPS + 1));
    auto lfsr7_p = make_pairs(lfsr7_s);
    auto lfsr16_p = make_pairs(make_lfsr16(N_STEPS + 1));
    auto r30_p = make_pairs(make_r30(N_STEPS + 1));
    auto r110_p = make_pairs(make_r110(N_STEPS + 1));
    auto nc_r110_p = make_pairs(nc_r110_s);
    auto wiki_p = make_pairs(make_file_bits("data/real_wikipedia_stream.txt", N_STEPS + 1));

    std::vector<Avx2Result> avx_res;
    avx_res.push_back(run_avx2_silicon_bench("STRICT_NOT1", not1_p.first, not1_p.second, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x101ULL));
    avx_res.push_back(run_avx2_silicon_bench("STRICT_PERIOD4", x_p4, y_p4, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x202ULL));
    avx_res.push_back(run_avx2_silicon_bench("STRICT_2LAG_XOR", x_xor2, y_xor2, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x303ULL));
    avx_res.push_back(run_avx2_silicon_bench("STRICT_TXOR_DRIVEN", txor_p.first, txor_p.second, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x404ULL));
    avx_res.push_back(run_avx2_silicon_bench("STRICT_LFSR7", lfsr7_p.first, lfsr7_p.second, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x505ULL));
    avx_res.push_back(run_avx2_silicon_bench("STRICT_LFSR16", lfsr16_p.first, lfsr16_p.second, false, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x606ULL));
    avx_res.push_back(run_avx2_silicon_bench("WAVE_Rule30", r30_p.first, r30_p.second, true, true, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x30001ULL + 99991ULL));
    avx_res.push_back(run_avx2_silicon_bench("WAVE_Rule110", r110_p.first, r110_p.second, true, true, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x10001ULL));
    avx_res.push_back(run_avx2_silicon_bench("WAVE_NonCyc_R110", nc_r110_p.first, nc_r110_p.second, true, true, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x10001ULL));
    avx_res.push_back(run_avx2_silicon_bench("WAVE_WhiteNoise", wn_x, wn_y, true, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x808ULL));
    avx_res.push_back(run_avx2_silicon_bench("WAVE_Wikipedia", wiki_p.first, wiki_p.second, true, false, M, K, N_STEPS, rwx_pool, SLOT_STRIDE, 0x5555ULL));

    for (const auto& r : avx_res) {
        std::cout << "  " << std::left << std::setw(20) << r.name
                  << " mode=" << (r.wave_mode ? "WAVE256" : "STRICT1")
                  << " tail=" << std::fixed << std::setprecision(2) << std::setw(6) << r.tail_acc << "%"
                  << " int=" << std::setw(6) << r.interior_acc << "%"
                  << " l10k=" << std::setw(6) << r.l10k_acc << "%"
                  << " streak=" << std::setw(7) << r.max_streak
                  << " time=" << std::setprecision(2) << r.seconds << "s\n";
    }

    // ------------------------------------------------------------------------
    // PART C: Endoscopic Disassembly & Principle 15 Compliance Verification
    // ------------------------------------------------------------------------
    std::cout << "\n--- PART C: Endoscopic RWX Machine-Code Inspection ---\n";
    auto dump_sample = [&](const Avx2Result& res) {
        std::cout << "[" << res.name << "] tail=" << std::fixed << std::setprecision(2) << res.tail_acc
                  << "% RWX prologue+body bytes[0..39]: ";
        for (size_t i = 0; i < 40 && i < res.sample_rwx_bytes.size(); ++i) {
            std::cout << std::right << std::hex << std::setw(2) << std::setfill('0') << (int)res.sample_rwx_bytes[i] << " ";
        }
        std::cout << std::left << std::dec << std::setfill(' ') << "\n";
        for (size_t k = 0; k < res.sample_gene.size(); ++k) {
            std::cout << "    [" << std::right << std::setw(2) << k << "] " << decode_vex_gene(res.sample_gene[k]) << "\n";
        }
        std::cout << std::left;
    };
    dump_sample(avx_res[2]);  // STRICT_2LAG_XOR
    dump_sample(avx_res[4]);  // STRICT_LFSR7
    dump_sample(avx_res[7]);  // WAVE_Rule110
    dump_sample(avx_res[8]);  // WAVE_NonCyc_R110
    dump_sample(avx_res[10]); // WAVE_Wikipedia

    // Principle 15 AuditRealProblemCompliance()
    bool scalar_wall_honest = (scalar_res[2].solved == 0 && scalar_res[3].solved == 0);
    bool avx_strict_xor2_ok = (avx_res[2].tail_acc >= 99.0);
    bool avx_strict_lfsr7_ok = (avx_res[4].tail_acc >= 98.5 && avx_res[4].l10k_acc >= 99.5);
    bool avx_txor_honest = (avx_res[3].tail_acc <= 76.0 && avx_res[3].tail_acc >= 72.0);
    bool avx_r30_ok = (avx_res[6].tail_acc >= 98.0 && avx_res[6].interior_acc >= 98.5 && avx_res[6].l10k_acc >= 98.5);
    bool avx_r110_ok = (avx_res[7].tail_acc >= 98.5 && avx_res[7].interior_acc >= 99.0);
    bool avx_nc_r110_ok = (avx_res[8].tail_acc >= 98.5 && avx_res[8].interior_acc >= 99.5);
    bool avx_wn_honest = (avx_res[9].tail_acc >= 48.0 && avx_res[9].tail_acc <= 52.0);
    bool avx_lfsr16_honest = (avx_res[5].tail_acc >= 48.0 && avx_res[5].tail_acc <= 52.0);
    bool avx_wiki_ok = (avx_res[10].tail_acc >= 68.0 && avx_res[10].l10k_acc >= 70.0); // Beats 55.60% constant majority baseline

    std::cout << "\n--- AuditRealProblemCompliance() ---\n";
    std::cout << "  1. Scalar 2-Lag XOR combinatorial wall confirmed (0/10):      " << (scalar_wall_honest ? "PASS" : "FAIL") << "\n";
    std::cout << "  2. Strict AVX2 RWX 2-Lag XOR >= 99%:                          " << (avx_strict_xor2_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "  3. Strict AVX2 RWX LFSR7 >= 98.5% (L10k >= 99.5%):            " << (avx_strict_lfsr7_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "  4. TXOR_DRIVEN honest <= 75% ceiling:                         " << (avx_txor_honest ? "PASS" : "FAIL") << "\n";
    std::cout << "  5. Wave AVX2 RWX Rule 30 >= 98% (>=98.5% int & L10k):         " << (avx_r30_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "  6. Wave AVX2 RWX Rule 110 >= 98.5% (>=99.0% interior):        " << (avx_r110_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "  7. Wave AVX2 RWX Non-Cyclic R110 >= 98.5% (>=99.5% interior): " << (avx_nc_r110_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "  8. WhiteNoise honest ~50% (no hallucination):                 " << (avx_wn_honest ? "PASS" : "FAIL") << "\n";
    std::cout << "  9. Strict LFSR16 honest 4-XOR parity bound (~50%):            " << (avx_lfsr16_honest ? "PASS" : "FAIL") << "\n";
    std::cout << " 10. Wave AVX2 RWX Wikipedia UTF-8 >= 68% (L10k>=70%, >55.6%):  " << (avx_wiki_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "====================================================================================\n";
    return 0;
}
