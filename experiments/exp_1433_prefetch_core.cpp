#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <x86intrin.h>

// Clean from-scratch deabstracted bit-topology prototype with batched prefetch.
// No classes, no code/data structs, no internal time counter t, no mode branches.
// Working state and links are flat 64-byte-aligned bit/index arrays.

static constexpr size_t OPS_WORDS  = 4194304;    // 268,435,456 bit-states per mode
static constexpr size_t L3_WORDS   = 1048576;    // 8 MiB state + 8 MiB links = 16 MiB (L3)
static constexpr size_t DRAM_WORDS = 16777216;   // 128 MiB state + 128 MiB links = 256 MiB (DRAM)

alignas(64) static uint64_t g_l3_state[L3_WORDS];
alignas(64) static uint64_t g_l3_init[L3_WORDS];
alignas(64) static uint64_t g_l3_links[L3_WORDS];

alignas(64) static uint64_t g_dram_state[DRAM_WORDS];
alignas(64) static uint64_t g_dram_init[DRAM_WORDS];
alignas(64) static uint64_t g_dram_links[DRAM_WORDS];

// External topology initializer & snapshot helpers (outside measured sections)
static void init_topology(uint64_t* init_s, uint64_t* links, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        init_s[i] = s | 1ULL;
        links[i]  = (i * 1597ULL + 1237ULL) & (n - 1);
    }
}

static uint64_t snapshot_roundtrip(const char* path, uint64_t* buf, size_t n_words) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return 0;
    size_t w = std::fwrite(buf, sizeof(uint64_t), n_words, f);
    std::fclose(f);
    if (w != n_words) return 0;

    std::memset(buf, 0, n_words * sizeof(uint64_t));
    f = std::fopen(path, "rb");
    if (!f) return 0;
    size_t r = std::fread(buf, sizeof(uint64_t), n_words, f);
    std::fclose(f);
    std::remove(path);
    return (uint64_t)r;
}

// Single-lane dependent bit-topology baseline (no batching, no prefetch)
__attribute__((noinline))
static uint64_t core_dep_1lane(uint64_t* __restrict__ st,
                               const uint64_t* __restrict__ ln,
                               size_t n_words) {
    (void)n_words;
    uint64_t rem = OPS_WORDS;
    uint64_t acc = 0;
    uint64_t i0 = 0;
    while (rem--) {
        uint64_t i1 = ln[i0];
        uint64_t i2 = ln[i1];
        uint64_t a = st[i0];
        uint64_t b = st[i1];
        uint64_t c = st[i2];
        // Bit-exact cross-word neighborhood rule (shifts across 64-bit word boundary)
        uint64_t l = (b << 1) | (a >> 63);
        uint64_t r = (b >> 1) | (c << 63);
        uint64_t v = l ^ (b | r);
        st[i1] = v;
        acc ^= v;
        i0 = i1;
    }
    return acc;
}

// Batched flat bit-topology core with compile-time lane width D and prefetch hint HINT:
// HINT = 0 -> no prefetch (pipeline control)
// HINT = 1 -> __builtin_prefetch(..., 0, 3)  (T0)
// HINT = 2 -> _mm_prefetch(..., _MM_HINT_T1) (T1)
template <size_t D, int HINT>
__attribute__((noinline))
static uint64_t core_batched_pf(uint64_t* __restrict__ st,
                                const uint64_t* __restrict__ ln,
                                size_t n_words) {
    uint64_t i0[D];
    uint64_t i1[D];
    uint64_t i2[D];
    const size_t stride = n_words / D;
    for (size_t k = 0; k < D; k++) {
        uint64_t s = (k * stride) & (n_words - 1);
        i0[k] = s;
        i1[k] = ln[s];
        i2[k] = ln[i1[k]];
    }

    uint64_t rounds = OPS_WORDS / D;
    uint64_t acc = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; k++) {
            uint64_t p0 = i0[k];
            uint64_t p1 = i1[k];
            uint64_t p2 = i2[k];

            uint64_t a = st[p0];
            uint64_t b = st[p1];
            uint64_t c = st[p2];

            uint64_t l = (b << 1) | (a >> 63);
            uint64_t r = (b >> 1) | (c << 63);
            uint64_t v = l ^ (b | r);
            st[p1] = v;
            acc ^= v;

            uint64_t p3 = ln[p2];
            if constexpr (HINT == 1) {
                __builtin_prefetch(&ln[p3], 0, 3);
                __builtin_prefetch(&st[p3], 0, 3);
            } else if constexpr (HINT == 2) {
                _mm_prefetch(reinterpret_cast<const char*>(&ln[p3]), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char*>(&st[p3]), _MM_HINT_T1);
            }
            i0[k] = p1;
            i1[k] = p2;
            i2[k] = p3;
        }
    }
    return acc;
}

template <typename Fn, typename ResetFn>
static void measure(const char* label, Fn fn, ResetFn reset_fn, uint64_t dep_cyc) {
    unsigned int aux = 0;
    reset_fn();
    volatile uint64_t warm = fn();
    (void)warm;

    reset_fn();
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = __rdtscp(&aux);
    uint64_t chk = fn();
    uint64_t c1 = __rdtscp(&aux);
    auto t1 = std::chrono::steady_clock::now();

    uint64_t cyc = c1 - c0;
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    double bits = (double)OPS_WORDS * 64.0;
    double gbps = bits / ns;
    double speedup = dep_cyc ? ((double)dep_cyc / (double)cyc) : 1.0;

    std::printf("%-22s | cyc=%11llu | ms=%7.3f | cyc/w=%7.3f | Gbit/s=%6.2f | sp=%5.2fx | chk=0x%016llx\n",
                label,
                (unsigned long long)cyc,
                ns / 1e6,
                (double)cyc / (double)OPS_WORDS,
                gbps,
                speedup,
                (unsigned long long)chk);
}

static uint64_t run_dep(const char* label, uint64_t* st, const uint64_t* ln, size_t n, const uint64_t* init_s) {
    unsigned int aux = 0;
    auto rst = [&]() { std::memcpy(st, init_s, n * sizeof(uint64_t)); };
    rst();
    volatile uint64_t warm = core_dep_1lane(st, ln, n);
    (void)warm;

    rst();
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = __rdtscp(&aux);
    uint64_t chk = core_dep_1lane(st, ln, n);
    uint64_t c1 = __rdtscp(&aux);
    auto t1 = std::chrono::steady_clock::now();

    uint64_t cyc = c1 - c0;
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    double gbps = ((double)OPS_WORDS * 64.0) / ns;
    std::printf("%-22s | cyc=%11llu | ms=%7.3f | cyc/w=%7.3f | Gbit/s=%6.2f | sp=%5.2fx | chk=0x%016llx\n",
                label,
                (unsigned long long)cyc,
                ns / 1e6,
                (double)cyc / (double)OPS_WORDS,
                gbps,
                1.00,
                (unsigned long long)chk);
    return cyc;
}

static void run_suite(const char* tag, uint64_t* st, const uint64_t* ln, size_t n, const uint64_t* init_s) {
    std::printf("=== %s (state=%zu MiB, links=%zu MiB, total=%zu MiB) ===\n",
                tag, (n * 8) / (1024 * 1024), (n * 8) / (1024 * 1024), (n * 16) / (1024 * 1024));
    auto rst = [&]() { std::memcpy(st, init_s, n * sizeof(uint64_t)); };
    uint64_t dep_cyc = run_dep("dep_1lane", st, ln, n, init_s);

    measure("pipe_nopf_d8",  [&]() { return core_batched_pf<8,  0>(st, ln, n); }, rst, dep_cyc);
    measure("pipe_nopf_d16", [&]() { return core_batched_pf<16, 0>(st, ln, n); }, rst, dep_cyc);
    measure("pipe_nopf_d32", [&]() { return core_batched_pf<32, 0>(st, ln, n); }, rst, dep_cyc);

    measure("pf_t0_d8",      [&]() { return core_batched_pf<8,  1>(st, ln, n); }, rst, dep_cyc);
    measure("pf_t0_d16",     [&]() { return core_batched_pf<16, 1>(st, ln, n); }, rst, dep_cyc);
    measure("pf_t0_d32",     [&]() { return core_batched_pf<32, 1>(st, ln, n); }, rst, dep_cyc);

    measure("pf_t1_d8",      [&]() { return core_batched_pf<8,  2>(st, ln, n); }, rst, dep_cyc);
    measure("pf_t1_d16",     [&]() { return core_batched_pf<16, 2>(st, ln, n); }, rst, dep_cyc);
    measure("pf_t1_d32",     [&]() { return core_batched_pf<32, 2>(st, ln, n); }, rst, dep_cyc);
}

int main() {
    init_topology(g_l3_init, g_l3_links, L3_WORDS, 0x517cc1b727220a95ULL);
    init_topology(g_dram_init, g_dram_links, DRAM_WORDS, 0x2545f4914f6cdd1dULL);

    std::printf("OPS_WORDS=%zu | total_bits=%llu\n",
                OPS_WORDS, (unsigned long long)(OPS_WORDS * 64ULL));

    run_suite("L3_8MiB", g_l3_state, g_l3_links, L3_WORDS, g_l3_init);
    run_suite("DRAM_128MiB", g_dram_state, g_dram_links, DRAM_WORDS, g_dram_init);

    uint64_t r = snapshot_roundtrip("/tmp/exp_1433_snap.bin", g_l3_state, L3_WORDS);
    std::printf("snapshot_roundtrip_words=%llu\n", (unsigned long long)r);
    return (r == L3_WORDS) ? 0 : 1;
}
