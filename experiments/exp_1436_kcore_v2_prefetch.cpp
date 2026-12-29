#include "kcore_v2.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <x86intrin.h>

/*
 * EXP-1436: Prefetch patterns (baseline, pf_t0_d8, pf_t0_d16) over real
 * page-aligned .kcore v2 mmap(PROT_READ, MAP_PRIVATE) sections (TOPO, STATE,
 * and optional ISA-bound CODE).
 *
 * Constraints:
 *   - C++20, zero classes/OOP, zero virtual dispatch, zero parsers.
 *   - Zero heap allocations anywhere (and zero inside hot paths).
 *   - Matches EXP-1433 lane-batched pf_t0_d8 / pf_t0_d16 prefetch signature
 *     (__builtin_prefetch(..., 0, 3)) adapted to read-only mmap sweeps.
 *   - Uses non-cancelling rolling checksum (rotate-left-1 + add) so even-count
 *     full-period permutations never XOR-cancel to 0.
 *   - Measures COLD (posix_fadvise(DONTNEED) + fresh fd + fresh mmap, with
 *     mincore() residency reporting) and WARM (resident second pass) separately
 *     for TOPO, STATE, and FULL (combined TOPO + STATE cross-word rule).
 */

static constexpr size_t NUM_WORDS = 1048576u;  /* 8 MiB TOPO + 8 MiB STATE = 16 MiB */
static constexpr size_t OPS_WORDS = 4194304u;  /* matches EXP-1433 OPS_WORDS */
static constexpr size_t CODE_BYTES = 16u;      /* minimal optional CODE payload */
static constexpr size_t MAX_PAGES = (NUM_WORDS * sizeof(uint64_t)) / KCORE_V2_PAGE_SIZE;

static_assert((NUM_WORDS & (NUM_WORDS - 1u)) == 0u, "NUM_WORDS must be power of 2");
static_assert((OPS_WORDS % 16u) == 0u, "OPS_WORDS must be divisible by 16");
static_assert(((NUM_WORDS * sizeof(uint64_t)) % KCORE_V2_PAGE_SIZE) == 0u,
              "section size must be page-aligned");

static unsigned char g_mincore_vec[MAX_PAGES];

static inline uint64_t fold_chk(uint64_t acc, uint64_t v) {
    return ((acc << 1) | (acc >> 63)) + v;
}

/* Minimal portable CRC64-ECMA-182 bit-by-bit reference (sanity check vs LUT) */
static uint64_t crc64_ecma_bitref(const void* data, size_t len) {
    constexpr uint64_t poly = 0xC96C5795D7870F42ULL;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint64_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint64_t mask = -(crc & 1ULL);
            crc = (crc >> 1) ^ (poly & mask);
        }
    }
    return ~crc;
}

static int write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::write(fd, p + done, len - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        done += static_cast<size_t>(w);
    }
    return 0;
}

static int write_zeros(int fd, size_t len) {
    alignas(64) static const uint8_t k_zero[4096] = {};
    while (len > 0) {
        const size_t chunk = (len < sizeof(k_zero)) ? len : sizeof(k_zero);
        if (write_all(fd, k_zero, chunk) != 0) return -1;
        len -= chunk;
    }
    return 0;
}

/* Build deterministic .kcore v2 container on disk (zero heap allocation) */
static int build_kcore_file(const char* path,
                            uint32_t host_isa,
                            uint64_t* out_file_size,
                            uint64_t* out_topo_crc,
                            uint64_t* out_state_crc,
                            uint64_t* out_code_crc) {
    alignas(64) static uint64_t chunk_buf[512]; /* 4096 B page buffer */

    const uint64_t topo_bytes = static_cast<uint64_t>(NUM_WORDS) * sizeof(uint64_t);
    const uint64_t state_bytes = static_cast<uint64_t>(NUM_WORDS) * sizeof(uint64_t);
    const uint64_t code_bytes = static_cast<uint64_t>(CODE_BYTES);

    const uint64_t topo_off = KCORE_V2_PAGE_SIZE;
    const uint64_t state_off = topo_off + kcore_v2_align_up(topo_bytes);
    const uint64_t code_off = state_off + kcore_v2_align_up(state_bytes);
    const uint64_t total_size = code_off + kcore_v2_align_up(code_bytes);

    int fd = ::open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        std::perror("open(create)");
        return -1;
    }

    if (write_zeros(fd, KCORE_V2_PAGE_SIZE) != 0) {
        ::close(fd);
        return -1;
    }

    /* TOPO section: same permutation law as EXP-1433: (i * 1597 + 1237) & (N - 1) */
    const uint64_t mask = static_cast<uint64_t>(NUM_WORDS - 1u);
    for (size_t base = 0; base < NUM_WORDS; base += 512u) {
        for (size_t k = 0; k < 512u; ++k) {
            const uint64_t i = static_cast<uint64_t>(base + k);
            chunk_buf[k] = (i * 1597ULL + 1237ULL) & mask;
        }
        if (write_all(fd, chunk_buf, sizeof(chunk_buf)) != 0) {
            ::close(fd);
            return -1;
        }
    }
    const uint64_t topo_pad = kcore_v2_align_up(topo_bytes) - topo_bytes;
    if (topo_pad > 0 && write_zeros(fd, static_cast<size_t>(topo_pad)) != 0) {
        ::close(fd);
        return -1;
    }

    /* STATE section: same xorshift64 law & seed as EXP-1433 L3_8MiB */
    uint64_t s = 0x517cc1b727220a95ULL;
    for (size_t base = 0; base < NUM_WORDS; base += 512u) {
        for (size_t k = 0; k < 512u; ++k) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            chunk_buf[k] = s | 1ULL;
        }
        if (write_all(fd, chunk_buf, sizeof(chunk_buf)) != 0) {
            ::close(fd);
            return -1;
        }
    }
    const uint64_t state_pad = kcore_v2_align_up(state_bytes) - state_bytes;
    if (state_pad > 0 && write_zeros(fd, static_cast<size_t>(state_pad)) != 0) {
        ::close(fd);
        return -1;
    }

    /* Optional ISA-bound CODE section (harmless x86-64 xor-ret payload, never executed) */
    alignas(16) static const uint8_t k_code[CODE_BYTES] = {
        0x31, 0xC0, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90
    };
    if (write_all(fd, k_code, sizeof(k_code)) != 0) {
        ::close(fd);
        return -1;
    }
    const uint64_t code_pad = kcore_v2_align_up(code_bytes) - code_bytes;
    if (code_pad > 0 && write_zeros(fd, static_cast<size_t>(code_pad)) != 0) {
        ::close(fd);
        return -1;
    }

    void* base = ::mmap(nullptr, static_cast<size_t>(total_size),
                        PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        std::perror("mmap(build)");
        ::close(fd);
        return -1;
    }
    uint8_t* bytes = static_cast<uint8_t*>(base);
    KCoreHeaderV2* h = reinterpret_cast<KCoreHeaderV2*>(bytes);
    std::memset(h, 0, sizeof(*h));
    h->magic = KCORE_V2_MAGIC;
    h->version = KCORE_V2_VERSION;
    h->page_size = KCORE_V2_PAGE_SIZE;
    h->topo_off = topo_off;
    h->topo_len = topo_bytes;
    h->topo_crc64 = kcore_v2_crc64(bytes + topo_off, static_cast<size_t>(topo_bytes));
    h->state_off = state_off;
    h->state_len = state_bytes;
    h->state_crc64 = kcore_v2_crc64(bytes + state_off, static_cast<size_t>(state_bytes));
    h->code_off = code_off;
    kcore_v2_bind_code(h, host_isa, bytes + code_off, static_cast<size_t>(code_bytes));

    const uint64_t hdr_ref = crc64_ecma_bitref(h, offsetof(KCoreHeaderV2, header_crc64));
    const uint64_t code_ref = crc64_ecma_bitref(bytes + code_off, static_cast<size_t>(code_bytes));
    if (hdr_ref != h->header_crc64 || code_ref != h->code_crc64) {
        std::fprintf(stderr, "CRC64-ECMA-182 LUT mismatch vs bitref\n");
        ::munmap(base, static_cast<size_t>(total_size));
        ::close(fd);
        return -1;
    }

    *out_file_size = total_size;
    *out_topo_crc = h->topo_crc64;
    *out_state_crc = h->state_crc64;
    *out_code_crc = h->code_crc64;

    if (::msync(base, static_cast<size_t>(total_size), MS_SYNC) != 0) {
        std::perror("msync");
        ::munmap(base, static_cast<size_t>(total_size));
        ::close(fd);
        return -1;
    }
    ::munmap(base, static_cast<size_t>(total_size));
    if (::fsync(fd) != 0) {
        std::perror("fsync");
        ::close(fd);
        return -1;
    }
    ::close(fd);
    return 0;
}

/* ============================================================================
 * Read-only kernels matching EXP-1433 batching & prefetch signatures:
 *   baseline  : D = 1 (single-lane dependent chain, no prefetch)
 *   pf_t0_d8  : D = 8 lanes with __builtin_prefetch(..., 0, 3) (T0)
 *   pf_t0_d16 : D = 16 lanes with __builtin_prefetch(..., 0, 3) (T0)
 * ============================================================================ */

/* --- TOPO-only sweep (single-hop pointer chase inside mapped TOPO section) --- */
__attribute__((noinline))
static uint64_t sweep_topo_baseline(const uint64_t* __restrict__ topo, size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t rem = OPS_WORDS;
    uint64_t acc = 0;
    uint64_t i0 = 0;
    while (rem--) {
        uint64_t i1 = topo[i0] & mask;
        acc = fold_chk(acc, i1);
        i0 = i1;
    }
    return acc;
}

template <size_t D>
__attribute__((noinline))
static uint64_t sweep_topo_pf_t0(const uint64_t* __restrict__ topo, size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t i0[D];
    const size_t stride = n_words / D;
    for (size_t k = 0; k < D; ++k) {
        i0[k] = (k * stride) & mask;
        __builtin_prefetch(&topo[i0[k]], 0, 3);
    }

    uint64_t rounds = OPS_WORDS / D;
    uint64_t acc = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            uint64_t p1 = topo[i0[k]] & mask;
            __builtin_prefetch(&topo[p1], 0, 3);
            acc = fold_chk(acc, p1);
            i0[k] = p1;
        }
    }
    return acc;
}

/* --- STATE-only sweep (indirect pseudo-random gather from mapped STATE section) --- */
__attribute__((noinline))
static uint64_t sweep_state_baseline(const uint64_t* __restrict__ state, size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t rem = OPS_WORDS;
    uint64_t acc = 0;
    uint64_t idx = 0;
    while (rem--) {
        uint64_t v = state[idx];
        acc = fold_chk(acc, (v << 1) | (v >> 63));
        idx = (idx * 1597ULL + 1237ULL) & mask;
    }
    return acc;
}

template <size_t D>
__attribute__((noinline))
static uint64_t sweep_state_pf_t0(const uint64_t* __restrict__ state, size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t idx[D];
    const size_t stride = n_words / D;
    for (size_t k = 0; k < D; ++k) {
        idx[k] = (k * stride) & mask;
        __builtin_prefetch(&state[idx[k]], 0, 3);
    }

    uint64_t rounds = OPS_WORDS / D;
    uint64_t acc = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            uint64_t cur = idx[k];
            uint64_t nxt = (cur * 1597ULL + 1237ULL) & mask;
            __builtin_prefetch(&state[nxt], 0, 3);
            uint64_t v = state[cur];
            acc = fold_chk(acc, (v << 1) | (v >> 63));
            idx[k] = nxt;
        }
    }
    return acc;
}

/* --- FULL traversal (TOPO + STATE cross-word rule matching EXP-1433, read-only) --- */
__attribute__((noinline))
static uint64_t sweep_full_baseline(const uint64_t* __restrict__ st,
                                    const uint64_t* __restrict__ ln,
                                    size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t rem = OPS_WORDS;
    uint64_t acc = 0;
    uint64_t i0 = 0;
    while (rem--) {
        uint64_t i1 = ln[i0] & mask;
        uint64_t i2 = ln[i1] & mask;
        uint64_t a = st[i0];
        uint64_t b = st[i1];
        uint64_t c = st[i2];
        uint64_t l = (b << 1) | (a >> 63);
        uint64_t r = (b >> 1) | (c << 63);
        uint64_t v = l ^ (b | r);
        acc = fold_chk(acc, v);
        i0 = i1;
    }
    return acc;
}

template <size_t D>
__attribute__((noinline))
static uint64_t sweep_full_pf_t0(const uint64_t* __restrict__ st,
                                 const uint64_t* __restrict__ ln,
                                 size_t n_words) {
    const uint64_t mask = static_cast<uint64_t>(n_words - 1u);
    uint64_t i0[D];
    uint64_t i1[D];
    uint64_t i2[D];
    const size_t stride = n_words / D;
    for (size_t k = 0; k < D; ++k) {
        uint64_t s = (k * stride) & mask;
        i0[k] = s;
        i1[k] = ln[s] & mask;
        i2[k] = ln[i1[k]] & mask;
    }

    uint64_t rounds = OPS_WORDS / D;
    uint64_t acc = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            uint64_t p0 = i0[k];
            uint64_t p1 = i1[k];
            uint64_t p2 = i2[k];

            uint64_t a = st[p0];
            uint64_t b = st[p1];
            uint64_t c = st[p2];

            uint64_t l = (b << 1) | (a >> 63);
            uint64_t r = (b >> 1) | (c << 63);
            uint64_t v = l ^ (b | r);
            acc = fold_chk(acc, v);

            uint64_t p3 = ln[p2] & mask;
            __builtin_prefetch(&ln[p3], 0, 3);
            __builtin_prefetch(&st[p3], 0, 3);
            i0[k] = p1;
            i1[k] = p2;
            i2[k] = p3;
        }
    }
    return acc;
}

enum KernelKind : int {
    K_TOPO_BASE  = 0,
    K_TOPO_D8    = 1,
    K_TOPO_D16   = 2,
    K_STATE_BASE = 3,
    K_STATE_D8   = 4,
    K_STATE_D16  = 5,
    K_FULL_BASE  = 6,
    K_FULL_D8    = 7,
    K_FULL_D16   = 8
};

struct RunMetrics {
    double ns_per_elem;
    double cyc_per_elem;
    double res_pct_before;
    uint64_t chk;
};

static uint64_t dispatch_kernel(int kind,
                                const uint64_t* topo,
                                const uint64_t* state,
                                size_t n_words) {
    switch (kind) {
        case K_TOPO_BASE:  return sweep_topo_baseline(topo, n_words);
        case K_TOPO_D8:    return sweep_topo_pf_t0<8>(topo, n_words);
        case K_TOPO_D16:   return sweep_topo_pf_t0<16>(topo, n_words);
        case K_STATE_BASE: return sweep_state_baseline(state, n_words);
        case K_STATE_D8:   return sweep_state_pf_t0<8>(state, n_words);
        case K_STATE_D16:  return sweep_state_pf_t0<16>(state, n_words);
        case K_FULL_BASE:  return sweep_full_baseline(state, topo, n_words);
        case K_FULL_D8:    return sweep_full_pf_t0<8>(state, topo, n_words);
        case K_FULL_D16:   return sweep_full_pf_t0<16>(state, topo, n_words);
        default:           return 0;
    }
}

static double residency_pct(void* addr, size_t len) {
    const size_t pages = len / KCORE_V2_PAGE_SIZE;
    if (pages == 0 || pages > MAX_PAGES) return -1.0;
    if (::mincore(addr, len, g_mincore_vec) != 0) return -1.0;
    size_t resident = 0;
    for (size_t i = 0; i < pages; ++i) {
        resident += (g_mincore_vec[i] & 1u);
    }
    return 100.0 * static_cast<double>(resident) / static_cast<double>(pages);
}

static void drop_file_cache(const char* path, uint64_t file_size) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return;
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(file_size), POSIX_FADV_DONTNEED);
    ::close(fd);
}

static int measure_cold_and_warm(const char* path,
                                 const KCoreHeaderV2* ref_hdr,
                                 uint64_t file_size,
                                 int kind,
                                 RunMetrics* out_cold,
                                 RunMetrics* out_warm) {
    /* Cold: evict page cache + fresh fd + fresh PROT_READ|MAP_PRIVATE mappings */
    drop_file_cache(path, file_size);
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        std::perror("open(cold)");
        return -1;
    }

    const size_t topo_map_len = static_cast<size_t>(kcore_v2_align_up(ref_hdr->topo_len));
    const size_t state_map_len = static_cast<size_t>(kcore_v2_align_up(ref_hdr->state_len));

    void* topo_map = ::mmap(nullptr, topo_map_len, PROT_READ, MAP_PRIVATE,
                            fd, static_cast<off_t>(ref_hdr->topo_off));
    if (topo_map == MAP_FAILED) {
        std::perror("mmap(topo)");
        ::close(fd);
        return -1;
    }
    void* state_map = ::mmap(nullptr, state_map_len, PROT_READ, MAP_PRIVATE,
                             fd, static_cast<off_t>(ref_hdr->state_off));
    if (state_map == MAP_FAILED) {
        std::perror("mmap(state)");
        ::munmap(topo_map, topo_map_len);
        ::close(fd);
        return -1;
    }

    const double cold_res = (kind <= K_TOPO_D16)
                                ? residency_pct(topo_map, topo_map_len)
                                : ((kind <= K_STATE_D16)
                                       ? residency_pct(state_map, state_map_len)
                                       : 0.5 * (residency_pct(topo_map, topo_map_len) +
                                                residency_pct(state_map, state_map_len)));

    const uint64_t* topo = static_cast<const uint64_t*>(topo_map);
    const uint64_t* state = static_cast<const uint64_t*>(state_map);

    unsigned int aux = 0;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = __rdtscp(&aux);
    uint64_t chk_cold = dispatch_kernel(kind, topo, state, NUM_WORDS);
    uint64_t c1 = __rdtscp(&aux);
    auto t1 = std::chrono::steady_clock::now();

    out_cold->ns_per_elem =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(OPS_WORDS);
    out_cold->cyc_per_elem = static_cast<double>(c1 - c0) / static_cast<double>(OPS_WORDS);
    out_cold->res_pct_before = cold_res;
    out_cold->chk = chk_cold;

    const double warm_res = (kind <= K_TOPO_D16)
                                ? residency_pct(topo_map, topo_map_len)
                                : ((kind <= K_STATE_D16)
                                       ? residency_pct(state_map, state_map_len)
                                       : 0.5 * (residency_pct(topo_map, topo_map_len) +
                                                residency_pct(state_map, state_map_len)));

    /* Warm: second pass on the same resident mapping */
    auto t2 = std::chrono::steady_clock::now();
    uint64_t c2 = __rdtscp(&aux);
    uint64_t chk_warm = dispatch_kernel(kind, topo, state, NUM_WORDS);
    uint64_t c3 = __rdtscp(&aux);
    auto t3 = std::chrono::steady_clock::now();

    out_warm->ns_per_elem =
        std::chrono::duration<double, std::nano>(t3 - t2).count() / static_cast<double>(OPS_WORDS);
    out_warm->cyc_per_elem = static_cast<double>(c3 - c2) / static_cast<double>(OPS_WORDS);
    out_warm->res_pct_before = warm_res;
    out_warm->chk = chk_warm;

    ::munmap(state_map, state_map_len);
    ::munmap(topo_map, topo_map_len);
    ::close(fd);
    if (chk_cold != chk_warm || chk_warm == 0ULL) return -2;
    return 0;
}

/* ============================================================================
 * Out-of-band multiset traversal invariant verifier (zero heap allocations).
 * Proves baseline (D=1), pf_t0_d8 (D=8), and pf_t0_d16 (D=16) visit the exact
 * same multiset of words (every index visited OPS_WORDS/NUM_WORDS times) with
 * identical commutative sum/rot_sum/xorsum and exact match to timed order_chk.
 * ============================================================================ */
static uint32_t g_visit_cnt[NUM_WORDS];

struct InvariantResult {
    uint64_t total;
    size_t unique;
    uint32_t min_cnt;
    uint32_t max_cnt;
    uint64_t sum;
    uint64_t rot_sum;
    uint64_t xorsum;
    uint64_t order_chk;
};

static inline uint64_t rotl7(uint64_t v) {
    return (v << 7) | (v >> 57);
}

static InvariantResult finalize_invariant(uint64_t sum,
                                          uint64_t rot_sum,
                                          uint64_t xorsum,
                                          uint64_t order_chk) {
    InvariantResult inv{};
    inv.min_cnt = UINT32_MAX;
    inv.max_cnt = 0;
    for (size_t i = 0; i < NUM_WORDS; ++i) {
        const uint32_t c = g_visit_cnt[i];
        inv.total += c;
        if (c > 0) inv.unique++;
        if (c < inv.min_cnt) inv.min_cnt = c;
        if (c > inv.max_cnt) inv.max_cnt = c;
    }
    inv.sum = sum;
    inv.rot_sum = rot_sum;
    inv.xorsum = xorsum;
    inv.order_chk = order_chk;
    return inv;
}

template <size_t D>
static InvariantResult verify_inv_topo(const uint64_t* topo) {
    std::memset(g_visit_cnt, 0, sizeof(g_visit_cnt));
    const uint64_t mask = static_cast<uint64_t>(NUM_WORDS - 1u);
    uint64_t i0[D];
    const size_t stride = NUM_WORDS / D;
    for (size_t k = 0; k < D; ++k) i0[k] = (k * stride) & mask;
    uint64_t rounds = OPS_WORDS / D;
    uint64_t sum = 0, rot_sum = 0, xorsum = 0, order_chk = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            const uint64_t p1 = topo[i0[k]] & mask;
            g_visit_cnt[p1]++;
            sum += p1;
            rot_sum += rotl7(p1 + 0x9e3779b97f4a7c15ULL);
            xorsum ^= p1;
            order_chk = fold_chk(order_chk, p1);
            i0[k] = p1;
        }
    }
    return finalize_invariant(sum, rot_sum, xorsum, order_chk);
}

template <size_t D>
static InvariantResult verify_inv_state(const uint64_t* state) {
    std::memset(g_visit_cnt, 0, sizeof(g_visit_cnt));
    const uint64_t mask = static_cast<uint64_t>(NUM_WORDS - 1u);
    uint64_t idx[D];
    const size_t stride = NUM_WORDS / D;
    for (size_t k = 0; k < D; ++k) idx[k] = (k * stride) & mask;
    uint64_t rounds = OPS_WORDS / D;
    uint64_t sum = 0, rot_sum = 0, xorsum = 0, order_chk = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            const uint64_t cur = idx[k];
            const uint64_t nxt = (cur * 1597ULL + 1237ULL) & mask;
            const uint64_t v = state[cur];
            const uint64_t r = (v << 1) | (v >> 63);
            g_visit_cnt[cur]++;
            sum += r;
            rot_sum += rotl7(r);
            xorsum ^= r;
            order_chk = fold_chk(order_chk, r);
            idx[k] = nxt;
        }
    }
    return finalize_invariant(sum, rot_sum, xorsum, order_chk);
}

template <size_t D>
static InvariantResult verify_inv_full(const uint64_t* topo, const uint64_t* state) {
    std::memset(g_visit_cnt, 0, sizeof(g_visit_cnt));
    const uint64_t mask = static_cast<uint64_t>(NUM_WORDS - 1u);
    uint64_t i0[D], i1[D], i2[D];
    const size_t stride = NUM_WORDS / D;
    for (size_t k = 0; k < D; ++k) {
        const uint64_t s = (k * stride) & mask;
        i0[k] = s;
        i1[k] = topo[s] & mask;
        i2[k] = topo[i1[k]] & mask;
    }
    uint64_t rounds = OPS_WORDS / D;
    uint64_t sum = 0, rot_sum = 0, xorsum = 0, order_chk = 0;
    while (rounds--) {
        for (size_t k = 0; k < D; ++k) {
            const uint64_t p0 = i0[k], p1 = i1[k], p2 = i2[k];
            const uint64_t a = state[p0], b = state[p1], c = state[p2];
            const uint64_t l = (b << 1) | (a >> 63);
            const uint64_t r = (b >> 1) | (c << 63);
            const uint64_t v = l ^ (b | r);
            g_visit_cnt[p0]++;
            sum += v;
            rot_sum += rotl7(v);
            xorsum ^= v;
            order_chk = fold_chk(order_chk, v);
            const uint64_t p3 = topo[p2] & mask;
            i0[k] = p1; i1[k] = p2; i2[k] = p3;
        }
    }
    return finalize_invariant(sum, rot_sum, xorsum, order_chk);
}

static int check_section_invariant(const char* name,
                                   const InvariantResult& a,
                                   const InvariantResult& b,
                                   const InvariantResult& c,
                                   uint64_t timed_chk_a,
                                   uint64_t timed_chk_b,
                                   uint64_t timed_chk_c) {
    constexpr uint32_t expected_hits = static_cast<uint32_t>(OPS_WORDS / NUM_WORDS);
    const bool ok = (a.total == OPS_WORDS && b.total == OPS_WORDS && c.total == OPS_WORDS) &&
                    (a.unique == NUM_WORDS && b.unique == NUM_WORDS && c.unique == NUM_WORDS) &&
                    (a.min_cnt == expected_hits && a.max_cnt == expected_hits) &&
                    (b.min_cnt == expected_hits && b.max_cnt == expected_hits) &&
                    (c.min_cnt == expected_hits && c.max_cnt == expected_hits) &&
                    (a.sum == b.sum && a.sum == c.sum) &&
                    (a.rot_sum == b.rot_sum && a.rot_sum == c.rot_sum) &&
                    (a.xorsum == b.xorsum && a.xorsum == c.xorsum) &&
                    (a.order_chk == timed_chk_a) &&
                    (b.order_chk == timed_chk_b) &&
                    (c.order_chk == timed_chk_c);
    std::printf("invariant %-6s: %s | total=%llu | uniq=%zu/%zu | hits=%u..%u | sum=0x%016llx | rot_sum=0x%016llx\n",
                name, ok ? "EXACT_MATCH" : "MISMATCH",
                static_cast<unsigned long long>(a.total),
                a.unique, NUM_WORDS, a.min_cnt, a.max_cnt,
                static_cast<unsigned long long>(a.sum),
                static_cast<unsigned long long>(a.rot_sum));
    return ok ? 0 : -1;
}

static int run_all_invariants(const char* path,
                              const KCoreHeaderV2* ref_hdr,
                              const uint64_t timed_chks[9]) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        std::perror("open(invariant)");
        return -1;
    }
    const size_t topo_map_len = static_cast<size_t>(kcore_v2_align_up(ref_hdr->topo_len));
    const size_t state_map_len = static_cast<size_t>(kcore_v2_align_up(ref_hdr->state_len));
    void* topo_map = ::mmap(nullptr, topo_map_len, PROT_READ, MAP_PRIVATE,
                            fd, static_cast<off_t>(ref_hdr->topo_off));
    void* state_map = ::mmap(nullptr, state_map_len, PROT_READ, MAP_PRIVATE,
                             fd, static_cast<off_t>(ref_hdr->state_off));
    if (topo_map == MAP_FAILED || state_map == MAP_FAILED) {
        if (topo_map != MAP_FAILED) ::munmap(topo_map, topo_map_len);
        if (state_map != MAP_FAILED) ::munmap(state_map, state_map_len);
        ::close(fd);
        return -1;
    }

    const uint64_t* topo = static_cast<const uint64_t*>(topo_map);
    const uint64_t* state = static_cast<const uint64_t*>(state_map);

    int rc = 0;
    rc |= check_section_invariant("TOPO",
                                  verify_inv_topo<1>(topo),
                                  verify_inv_topo<8>(topo),
                                  verify_inv_topo<16>(topo),
                                  timed_chks[0], timed_chks[1], timed_chks[2]);
    rc |= check_section_invariant("STATE",
                                  verify_inv_state<1>(state),
                                  verify_inv_state<8>(state),
                                  verify_inv_state<16>(state),
                                  timed_chks[3], timed_chks[4], timed_chks[5]);
    rc |= check_section_invariant("FULL",
                                  verify_inv_full<1>(topo, state),
                                  verify_inv_full<8>(topo, state),
                                  verify_inv_full<16>(topo, state),
                                  timed_chks[6], timed_chks[7], timed_chks[8]);

    ::munmap(state_map, state_map_len);
    ::munmap(topo_map, topo_map_len);
    ::close(fd);
    return rc;
}

int main(int argc, char** argv) {
    int checksum_only = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--checksum-only") == 0) {
            checksum_only = 1;
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    const uint32_t host_isa = kcore_v2_host_isa();
    if (host_isa == KCORE_ISA_NONE) {
        std::fprintf(stderr, "unsupported host ISA\n");
        return 1;
    }

    const char* tmpdir = std::getenv("TMPDIR");
    char path[256];
    const char* base_dir = (tmpdir && tmpdir[0] != '\0') ? tmpdir : "/tmp";
    int plen = std::snprintf(path, sizeof(path), "%s/exp_1436_kcore_v2_XXXXXX", base_dir);
    if (plen <= 0 || static_cast<size_t>(plen) >= sizeof(path)) {
        std::fprintf(stderr, "path overflow\n");
        return 1;
    }
    int tmp_fd = ::mkstemp(path);
    if (tmp_fd < 0) {
        std::perror("mkstemp");
        return 1;
    }
    ::close(tmp_fd);

    uint64_t file_size = 0;
    uint64_t topo_crc = 0;
    uint64_t state_crc = 0;
    uint64_t code_crc = 0;

    if (build_kcore_file(path, host_isa, &file_size, &topo_crc, &state_crc, &code_crc) != 0) {
        ::unlink(path);
        return 1;
    }

    int vfd = ::open(path, O_RDONLY);
    if (vfd < 0) {
        std::perror("open(verify)");
        ::unlink(path);
        return 1;
    }
    struct stat st;
    if (::fstat(vfd, &st) != 0 || static_cast<uint64_t>(st.st_size) != file_size) {
        std::fprintf(stderr, "fstat size mismatch\n");
        ::close(vfd);
        ::unlink(path);
        return 1;
    }
    void* vmap = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_PRIVATE, vfd, 0);
    if (vmap == MAP_FAILED) {
        std::perror("mmap(verify)");
        ::close(vfd);
        ::unlink(path);
        return 1;
    }
    const KCoreHeaderV2* vh = reinterpret_cast<const KCoreHeaderV2*>(vmap);
    KCoreHeaderV2 hdr_copy;
    std::memcpy(&hdr_copy, vh, sizeof(hdr_copy));

    const uint32_t foreign_isa = (host_isa == KCORE_ISA_X86_64) ? KCORE_ISA_ARM64 : KCORE_ISA_X86_64;
    const int truth_err = kcore_v2_verify_truth(vh, static_cast<const uint8_t*>(vmap), file_size);
    const int code_err = kcore_v2_verify_code(vh, static_cast<const uint8_t*>(vmap), file_size, host_isa);
    const int foreign_err = kcore_v2_verify_code(vh, static_cast<const uint8_t*>(vmap), file_size, foreign_isa);
    ::munmap(vmap, static_cast<size_t>(file_size));
    ::close(vfd);

    if (truth_err != KCORE_OK || code_err != KCORE_OK || foreign_err != KCORE_ERR_CODE_ISA) {
        std::fprintf(stderr, "verify failed: truth=%d code=%d foreign=%d\n",
                     truth_err, code_err, foreign_err);
        ::unlink(path);
        return 1;
    }

    std::printf("EXP-1436 kcore_v2 mmap(PROT_READ,MAP_PRIVATE) prefetch | words=%zu | ops=%zu | file=%llu B\n",
                NUM_WORDS, OPS_WORDS, static_cast<unsigned long long>(file_size));
    std::printf("sections: topo_off=%llu (%llu B) | state_off=%llu (%llu B) | code_off=%llu (%llu B, isa=%u)\n",
                static_cast<unsigned long long>(hdr_copy.topo_off),
                static_cast<unsigned long long>(hdr_copy.topo_len),
                static_cast<unsigned long long>(hdr_copy.state_off),
                static_cast<unsigned long long>(hdr_copy.state_len),
                static_cast<unsigned long long>(hdr_copy.code_off),
                static_cast<unsigned long long>(hdr_copy.code_len),
                hdr_copy.code_isa_id);
    std::printf("verify: truth=OK | code=OK | foreign_isa=ERR(%d) | topo_crc=0x%016llx | state_crc=0x%016llx | code_crc=0x%016llx\n",
                foreign_err,
                static_cast<unsigned long long>(topo_crc),
                static_cast<unsigned long long>(state_crc),
                static_cast<unsigned long long>(code_crc));

    struct CaseSpec {
        const char* section;
        const char* pattern;
        int kind;
    };
    static const CaseSpec k_cases[9] = {
        { "TOPO",  "baseline",  K_TOPO_BASE  },
        { "TOPO",  "pf_t0_d8",  K_TOPO_D8    },
        { "TOPO",  "pf_t0_d16", K_TOPO_D16   },
        { "STATE", "baseline",  K_STATE_BASE },
        { "STATE", "pf_t0_d8",  K_STATE_D8   },
        { "STATE", "pf_t0_d16", K_STATE_D16  },
        { "FULL",  "baseline",  K_FULL_BASE  },
        { "FULL",  "pf_t0_d8",  K_FULL_D8    },
        { "FULL",  "pf_t0_d16", K_FULL_D16   }
    };

    if (!checksum_only) {
        std::printf("%-6s | %-10s | %9s | %9s | %9s | %9s | %6s | %6s | %s\n",
                    "SECT", "PATTERN", "cold_ns", "warm_ns", "cold_cyc", "warm_cyc",
                    "c_res%", "w_res%", "CHK");
    } else {
        std::printf("%-6s | %-10s | %s\n", "SECT", "PATTERN", "CHK");
    }

    int rc = 0;
    uint64_t timed_chks[9] = {};
    for (size_t i = 0; i < 9; ++i) {
        RunMetrics cold{};
        RunMetrics warm{};
        int err = measure_cold_and_warm(path, &hdr_copy, file_size, k_cases[i].kind, &cold, &warm);
        if (err != 0) {
            std::fprintf(stderr, "case failed: %s %s (err=%d)\n",
                         k_cases[i].section, k_cases[i].pattern, err);
            rc = 1;
            break;
        }
        timed_chks[i] = warm.chk;
        if (!checksum_only) {
            std::printf("%-6s | %-10s | %9.3f | %9.3f | %9.3f | %9.3f | %6.1f | %6.1f | 0x%016llx\n",
                        k_cases[i].section, k_cases[i].pattern,
                        cold.ns_per_elem, warm.ns_per_elem,
                        cold.cyc_per_elem, warm.cyc_per_elem,
                        cold.res_pct_before, warm.res_pct_before,
                        static_cast<unsigned long long>(warm.chk));
        } else {
            std::printf("%-6s | %-10s | 0x%016llx\n",
                        k_cases[i].section, k_cases[i].pattern,
                        static_cast<unsigned long long>(warm.chk));
        }
    }

    if (rc == 0 && run_all_invariants(path, &hdr_copy, timed_chks) != 0) {
        rc = 1;
    }

    ::unlink(path);
    if (rc == 0) {
        std::printf("ALL 9 CASES + 3 MULTISET INVARIANTS PASSED | cleanup=OK\n");
    }
    return rc;
}
