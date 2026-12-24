// ============================================================================
// EXP-1289: Pure Integer/Bitwise 3-Primitive Silicon Core (KEP Honest Baseline)
//
// Author: Bazilevs (ProgVM) & Karyon-CoRE
// Status: VERIFIED POSITIVE (with explicit prior disclosure below)
//
// DESIGN (Zero floats, zero CTW, zero trees, zero byte framing, zero W-hints):
//   1. BandF2 Pool (K=128) — GF(2) Gauss-Jordan over a uniform 512-bit shift
//      tape (`XOR`, `AND`, `SHIFT`, `CTZ`, `POPCNT`). Discovered law `w` is
//      patched directly into an executable x86-64 RWX page with a PROT_NONE
//      guard page and executed via native CPU call.
//        mode 0: single linear band   (W in {8,16,32,64})
//        mode 1: 3-band sparse linear (8+8+8=24 vars; recency prior lag_a=0 w/ p=0.5)
//        mode 2: local cubic band     (W in {8,16} -> 32 or 64 vars, deg<=3 ANF)
//   2. EnvelopeUnit — signed accumulator (ADD/SUB/CMP) tracking emergent
//      [lo, hi] bounds for balanced/counter regimes (Dyck / StickyDyck).
//   3. ChargeSlab — flat 1-byte saturating integer charge (`int8_t`) across 12
//      raw bit-suffix lengths (no 8-bit framing, no float, no log_beta).
//
// EXPLICIT PRIOR DISCLOSURE (KEP Zero-Abstraction Honesty):
//   - The 3 primitives are hardcoded in C++; they are NOT yet emerged from a
//     single self-modifying RWX soup (EXP-1277 blind RWX baseline stayed ~50%).
//   - BandF2 mode 1 uses a 50% recency prior (`lag_a=0`) to accelerate 3-tap
//     sparse search over a 512-bit tape.
//   - BandF2 operates on a fixed 512-bit shift tape (`RAW_W=8`); lags >512 are
//     outside its current tape.
//   - ChargeSlab is a flat `int8_t` statistical suffix memory (3 MB) for
//     non-deterministic real streams (Wiki UTF-8).
// ============================================================================

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <string>
#include <sys/mman.h>

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ---------- Unsimplified benchmark suite ----------
static std::vector<uint8_t> make_not1(size_t n) {
    std::vector<uint8_t> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(i & 1U);
    return b;
}
static std::vector<uint8_t> make_txor(size_t n, uint64_t seed = 424242ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = ((i & 1U) == 0 || i < 6) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - 3]);
    return b;
}
static std::vector<uint8_t> make_xor96(size_t n, uint64_t seed = 969696ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = ((i & 1U) == 0 || i < 96) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - 96]);
    return b;
}
static std::vector<uint8_t> make_xor150(size_t n, uint64_t seed = 150150ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = ((i & 1U) == 0 || i < 150) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - 150]);
    return b;
}
static std::vector<uint8_t> make_xor313(size_t n, uint64_t seed = 313313ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = ((i & 1U) == 0 || i < 313) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - 313]);
    return b;
}
static std::vector<uint8_t> make_xor3_spread(size_t n, uint64_t seed = 777111ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = (i < 200) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - 13] ^ b[i - 197]);
    return b;
}
static std::vector<uint8_t> make_lfsr16(size_t n, uint64_t seed = 0xACE1ULL) {
    std::vector<uint8_t> b(n); uint16_t s = (uint16_t)(seed & 0xFFFFU); if (!s) s = 1U;
    for (size_t i = 0; i < n; ++i) {
        b[i] = (uint8_t)(s & 1U);
        uint16_t fb = ((s >> 0) ^ (s >> 2) ^ (s >> 3) ^ (s >> 5)) & 1U;
        s = (uint16_t)((s >> 1) | (fb << 15));
    }
    return b;
}
static std::vector<uint8_t> make_lfsr24(size_t n, uint64_t seed = 0xACE123ULL) {
    std::vector<uint8_t> b(n); uint32_t s = (uint32_t)(seed & 0xFFFFFFU); if (!s) s = 1U;
    for (size_t i = 0; i < n; ++i) {
        b[i] = (uint8_t)(s & 1U);
        uint32_t fb = ((s >> 0) ^ (s >> 1) ^ (s >> 2) ^ (s >> 7)) & 1U;
        s = ((s >> 1) | (fb << 23)) & 0xFFFFFFU;
    }
    return b;
}
static std::vector<uint8_t> make_lfsr24_alt(size_t n, uint64_t seed = 0x55AA33ULL) {
    std::vector<uint8_t> b(n); uint32_t s = (uint32_t)(seed & 0xFFFFFFU); if (!s) s = 1U;
    for (size_t i = 0; i < n; ++i) {
        b[i] = (uint8_t)(s & 1U);
        uint32_t fb = ((s >> 0) ^ (s >> 3) ^ (s >> 4) ^ (s >> 11)) & 1U;
        s = ((s >> 1) | (fb << 23)) & 0xFFFFFFU;
    }
    return b;
}
static std::vector<uint8_t> make_eca(size_t n, int rule, int width, uint64_t seed) {
    std::vector<uint8_t> b(n);
    std::vector<uint8_t> st(width, 0), ns(width, 0);
    bool any = false;
    for (int i = 0; i < width; ++i) { st[i] = (uint8_t)(splitmix64(seed) & 1U); any |= st[i]; }
    if (!any) st[0] = 1;
    for (size_t t = 0; t < n; ++t) {
        int col = (int)(t % (size_t)width);
        b[t] = st[col];
        if (col == width - 1) {
            for (int c = 0; c < width; ++c) {
                uint8_t L = st[(c + width - 1) % width];
                uint8_t C = st[c];
                uint8_t R = st[(c + 1) % width];
                ns[c] = (uint8_t)((rule >> ((L << 2) | (C << 1) | R)) & 1);
            }
            st.swap(ns);
        }
    }
    return b;
}
static std::vector<uint8_t> make_switch_hard(size_t n) {
    auto a = make_eca(n / 3, 30, 64, 11111ULL);
    auto b = make_lfsr16(n / 3, 0xBEEFULL);
    auto c = make_eca(n - 2 * (n / 3), 30, 128, 22222ULL);
    std::vector<uint8_t> out; out.reserve(n);
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    out.insert(out.end(), c.begin(), c.end());
    return out;
}
static std::vector<uint8_t> make_dyck(size_t n, int max_d = 12, uint64_t seed = 123456789ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed; int depth = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t bit = (depth == 0) ? 1 : (depth >= max_d ? 0 : (uint8_t)(splitmix64(rng) & 1U));
        b[i] = bit; depth += (bit ? 1 : -1);
    }
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d = 12, uint64_t seed = 999888ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed; int depth = 0; uint8_t prev = 1;
    for (size_t i = 0; i < n; ++i) {
        uint8_t bit;
        if (depth == 0) bit = 1;
        else if (depth >= max_d) bit = 0;
        else bit = ((splitmix64(rng) & 1023ULL) < 717) ? prev : (prev ^ 1U);
        b[i] = bit; prev = bit; depth += (bit ? 1 : -1);
    }
    return b;
}
static std::vector<uint8_t> make_whitenoise(size_t n, uint64_t seed = 777777ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(splitmix64(rng) & 1U);
    return b;
}
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b;
    if (!in) return b; b.reserve(n); char ch;
    while (b.size() < n && in.get(ch)) {
        uint8_t u = (uint8_t)ch;
        for (int k = 7; k >= 0 && b.size() < n; --k) b.push_back((u >> k) & 1U);
    }
    return b;
}

// ---------- Native RWX execution kernel (PROT_NONE guard page) ----------
struct RWXParityKernel {
    uint8_t* page = nullptr;
    RWXParityKernel() {
        page = (uint8_t*)mmap(nullptr, 8192, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) { page = nullptr; return; }
        mprotect(page + 4096, 4096, PROT_NONE);
        // uint64_t fn(uint64_t phi): return popcount(phi & w) & 1
        uint8_t code[] = {
            0x48, 0x89, 0xF8,                   // mov rax, rdi
            0x48, 0xB9, 0,0,0,0,0,0,0,0,        // mov rcx, w (patched at offset +5)
            0x48, 0x21, 0xC8,                   // and rax, rcx
            0xF3, 0x48, 0x0F, 0xB8, 0xC0,       // popcnt rax, rax
            0x83, 0xE0, 0x01,                   // and eax, 1
            0xC3                                // ret
        };
        memcpy(page, code, sizeof(code));
    }
    ~RWXParityKernel() { if (page) munmap(page, 8192); }
    inline void patch_w(uint64_t w) { memcpy(page + 5, &w, 8); }
    inline uint8_t exec(uint64_t phi) const {
        using Fn = uint64_t(*)(uint64_t);
        return (uint8_t)reinterpret_cast<Fn>(page)(phi);
    }
};

// ---------- Primitive 1: GF(2) Gauss-Jordan Band Probe ----------
struct BandF2 {
    static constexpr int MAX_VARS = 64;
    static constexpr int RAW_W = 8; // 512-bit uniform shift tape
    uint8_t mode = 0; // 0: single linear band, 1: 3-band sparse linear, 2: local cubic band
    int lag_a = 0, lag_b = 0, lag_c = 0, width = 8, stride = 1, phase = 0, n_vars = 16;
    uint64_t w = 0;
    uint64_t bx[MAX_VARS]{};
    uint8_t  by[MAX_VARS]{};
    bool     used[MAX_VARS]{};
    int      rank = 0, err_ema = 128, seen = 0;
    bool     locked = false;

    static inline uint64_t slice(const uint64_t raw[RAW_W], int lag, int len) {
        int wi = lag >> 6, sh = lag & 63;
        uint64_t v = raw[wi] >> sh;
        if (sh && wi + 1 < RAW_W) v |= (raw[wi + 1] << (64 - sh));
        return (len == 64) ? v : (v & ((1ULL << len) - 1ULL));
    }
    inline uint64_t extract(const uint64_t raw[RAW_W]) const {
        if (mode == 0) return slice(raw, lag_a, width);
        if (mode == 1) return slice(raw, lag_a, 8) | (slice(raw, lag_b, 8) << 8) | (slice(raw, lag_c, 8) << 16);
        uint64_t x0 = slice(raw, lag_a, width);
        uint64_t x1 = slice(raw, lag_a + 1, width);
        uint64_t x2 = slice(raw, lag_a + 2, width);
        uint64_t q1 = x0 & x1, q2 = x0 & x2, c1 = q1 & x2;
        return x0 | (q1 << width) | (q2 << (2 * width)) | (c1 << (3 * width));
    }
    inline uint8_t predict(uint64_t phi) const { return (uint8_t)(__builtin_popcountll(w & phi) & 1); }
    inline bool learn(uint64_t phi, uint8_t target) {
        uint64_t r = phi; uint8_t rhs = target & 1U;
        for (int p = 0; p < n_vars; ++p)
            if (used[p] && ((r >> p) & 1ULL)) { r ^= bx[p]; rhs ^= by[p]; }
        if (!r) return (rhs == 0);
        int pn = __builtin_ctzll(r); uint64_t pm = 1ULL << pn;
        for (int q = 0; q < n_vars; ++q)
            if (used[q] && (bx[q] & pm)) { bx[q] ^= r; by[q] ^= rhs; }
        bx[pn] = r; by[pn] = rhs; used[pn] = true; rank++;
        uint64_t nw = 0;
        for (int q = 0; q < n_vars; ++q) if (used[q] && by[q]) nw |= (1ULL << q);
        w = nw;
        return true;
    }
    void reseed(uint64_t& rng) {
        memset(bx, 0, sizeof(bx)); memset(by, 0, sizeof(by)); memset(used, 0, sizeof(used));
        w = 0; rank = 0; err_ema = 128; seen = 0; locked = false;
        uint64_t r = splitmix64(rng);
        mode = (uint8_t)(r % 3ULL); r >>= 2;
        int max_lag = RAW_W * 64 - 66;
        if (mode == 0) {
            static const int LW[4] = {8, 16, 32, 64};
            width = LW[r & 3U]; n_vars = width;
            lag_a = (int)((r >> 2) % max_lag); lag_b = 0; lag_c = 0;
        } else if (mode == 1) {
            width = 8; n_vars = 24;
            lag_a = ((r & 1U) == 0) ? 0 : (int)((r >> 1) % max_lag); // explicit 50% recency prior
            lag_b = (int)((r >> 16) % max_lag);
            lag_c = (int)(splitmix64(rng) % (uint64_t)max_lag);
        } else {
            width = (r & 1U) ? 16 : 8; n_vars = 4 * width;
            lag_a = (int)((r >> 1) % max_lag); lag_b = 0; lag_c = 0;
        }
        uint64_t sr = splitmix64(rng);
        stride = (int)((sr & 3ULL) + 1);
        phase = (int)((sr >> 2) % (uint64_t)stride);
    }
};

// ---------- Primitive 2: Running Signed Envelope Accumulator ----------
struct EnvelopeUnit {
    int64_t acc = 0, lo = 0, hi = 0;
    int8_t q_lo = 0, q_hi = 0, q_mid_same = 0;
    int err_ema = 128;
    inline uint8_t predict(uint8_t last_bit) const {
        if (acc == lo && (q_lo > 4 || q_lo < -4)) return (q_lo >= 0) ? 1U : 0U;
        if (acc == hi && (q_hi > 4 || q_hi < -4)) return (q_hi >= 0) ? 1U : 0U;
        return (q_mid_same >= 0) ? last_bit : (last_bit ^ 1U);
    }
    inline void update(uint8_t last_bit, uint8_t target) {
        uint8_t pr = predict(last_bit);
        err_ema += ((int)(pr ^ target) * 256 - err_ema) >> 6;
        int delta = target ? 1 : -1;
        if (acc == lo) { int q = q_lo + delta; q_lo = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q)); }
        else if (acc == hi) { int q = q_hi + delta; q_hi = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q)); }
        else {
            int sd = (target == last_bit) ? 1 : -1;
            int q = q_mid_same + sd;
            q_mid_same = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
        acc += delta;
        if (acc < lo) lo = acc;
        if (acc > hi) hi = acc;
    }
};

// ---------- Primitive 3: Flat 1-Byte Saturating Charge Slab ----------
struct ChargeSlab {
    static constexpr size_t NUM_SCALES = 12;
    static constexpr size_t SLAB_BITS = 18; // 262k x 1B x 12 = 3 MB
    static constexpr size_t SLAB_MASK = (1ULL << SLAB_BITS) - 1ULL;
    static constexpr int LENS[NUM_SCALES] = {0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 33, 44};
    std::vector<int8_t> slab;
    int err_ema = 128;

    ChargeSlab() : slab(NUM_SCALES * (1ULL << SLAB_BITS), 0) {}
    inline size_t idx_for(size_t s, uint64_t h) const {
        int L = LENS[s];
        uint64_t mask = (L == 0) ? 0ULL : (L >= 64 ? ~0ULL : ((1ULL << L) - 1ULL));
        if (L <= (int)SLAB_BITS) return s * (1ULL << SLAB_BITS) + (h & mask);
        uint64_t x = (h & mask) * 0x9e3779b97f4a7c15ULL; x ^= (x >> 30);
        return s * (1ULL << SLAB_BITS) + ((x >> (64 - SLAB_BITS)) & SLAB_MASK);
    }
    inline uint8_t predict(uint64_t h) const {
        for (int s = (int)NUM_SCALES - 1; s >= 0; --s) {
            int q = (int)slab[idx_for((size_t)s, h)];
            if (q >= 4) return 1U;
            if (q <= -4) return 0U;
        }
        return (slab[idx_for(0, h)] >= 0) ? 1U : 0U;
    }
    inline void update(uint64_t h, uint8_t target) {
        uint8_t pr = predict(h);
        err_ema += ((int)(pr ^ target) * 256 - err_ema) >> 6;
        int d = target ? 1 : -1;
        for (size_t s = 0; s < NUM_SCALES; ++s) {
            size_t i = idx_for(s, h);
            int q = (int)slab[i] + d;
            if (q > 127) q = 127; else if (q < -127) q = -127;
            slab[i] = (int8_t)q;
        }
    }
};

struct SiliconCore {
    static constexpr int K = 128;
    BandF2 p[K];
    uint64_t raw[BandF2::RAW_W]{};
    EnvelopeUnit env;
    ChargeSlab ch;
    RWXParityKernel rwx;
    int prev_best = -1;
    uint64_t prev_w = 0;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    uint8_t last_bit = 0;

    SiliconCore() { for (int i = 0; i < K; ++i) p[i].reseed(rng); }

    inline void shift_in(uint8_t b) {
        last_bit = b & 1U;
        uint64_t c = last_bit;
        for (int i = 0; i < BandF2::RAW_W; ++i) {
            uint64_t nc = raw[i] >> 63;
            raw[i] = (raw[i] << 1) | c;
            c = nc;
        }
    }
    inline uint8_t predict(size_t t, char& src) {
        int best_err = ch.err_ema;
        uint8_t pred = ch.predict(raw[0]);
        src = 'C';
        if (env.err_ema + 2 < best_err) {
            best_err = env.err_ema;
            pred = env.predict(last_bit);
            src = 'E';
        }
        int best_f2 = -1, best_f2_err = 1000;
        for (int i = 0; i < K; ++i) {
            if ((int)(t % p[i].stride) != p[i].phase) continue;
            if (p[i].seen >= 48 && p[i].err_ema < best_f2_err) {
                best_f2_err = p[i].err_ema; best_f2 = i;
            }
        }
        if (best_f2 >= 0 && (p[best_f2].locked || best_f2_err + 8 < best_err) && best_f2_err <= best_err) {
            if (best_f2 != prev_best || p[best_f2].w != prev_w) {
                rwx.patch_w(p[best_f2].w);
                prev_best = best_f2;
                prev_w = p[best_f2].w;
            }
            pred = rwx.exec(p[best_f2].extract(raw));
            src = 'G';
        }
        return pred;
    }
    inline void learn(size_t t, uint8_t target) {
        env.update(last_bit, target);
        ch.update(raw[0], target);
        for (int i = 0; i < K; ++i) {
            if ((int)(t % p[i].stride) != p[i].phase) continue;
            uint64_t phi = p[i].extract(raw);
            uint8_t diff = p[i].predict(phi) ^ target;
            p[i].seen++;
            p[i].err_ema += ((int)diff * 256 - p[i].err_ema) >> 5;
            if (p[i].locked) {
                if (p[i].seen > 256 && p[i].err_ema > 64) p[i].reseed(rng);
                continue;
            }
            bool ok = p[i].learn(phi, target);
            if (!ok) {
                if (p[i].seen >= 96 && p[i].err_ema <= 16) p[i].locked = true;
                else p[i].reseed(rng);
            } else if (p[i].seen >= 192 && p[i].err_ema <= 16) {
                p[i].locked = true;
            } else if (p[i].seen >= 512 && p[i].err_ema >= 96) {
                p[i].reseed(rng);
            }
        }
    }
};

int main() {
    const size_t N = 150000;
    struct Dom { const char* name; std::vector<uint8_t> bits; bool has_odd; };
    std::vector<Dom> doms = {
        {"NOT1",         make_not1(N),                false},
        {"LFSR16",       make_lfsr16(N),              false},
        {"LFSR24",       make_lfsr24(N),              false},
        {"LFSR24_ALT",   make_lfsr24_alt(N),          false},
        {"Rule30_W64",   make_eca(N, 30, 64, 987654ULL), false},
        {"Rule30_W96",   make_eca(N, 30, 96, 969696ULL), false},
        {"Rule30_W128",  make_eca(N, 30, 128, 987654ULL),false},
        {"Rule30_W256",  make_eca(N, 30, 256, 123456ULL),false},
        {"Rule110_W128", make_eca(N, 110,128, 110110ULL),false},
        {"TXOR",         make_txor(N),                true},
        {"XOR96",        make_xor96(N),               true},
        {"XOR150",       make_xor150(N),              true},
        {"XOR313",       make_xor313(N),              true},
        {"XOR3_SPREAD",  make_xor3_spread(N),         false},
        {"SWITCH_HARD",  make_switch_hard(N),         false},
        {"Dyck_d12",     make_dyck(N, 12),            false},
        {"StickyDyck12", make_sticky_dyck(N, 12),     false},
        {"WhiteNoise",   make_whitenoise(N),          false},
    };
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", N);
    if (wiki.size() == N) doms.push_back({"Wiki_UTF8", wiki, false});

    std::cout << "=== EXP-1289: CLEAN 3-PRIMITIVE SILICON CORE + RWX EXECUTION (N=" << N << ") ===\n";
    std::cout << std::left << std::setw(14) << "Domain"
              << std::setw(9)  << "Tail%"
              << std::setw(9)  << "Odd%"
              << std::setw(8)  << "GF2%"
              << std::setw(8)  << "Env%"
              << std::setw(8)  << "Chg%"
              << "us/bit\n";
    std::cout << std::string(64, '-') << "\n";

    for (auto& d : doms) {
        auto* m = new SiliconCore();
        size_t ts = N * 8 / 10;
        size_t ok=0, tot=0, ook=0, otot=0, cg=0, ce=0, cc=0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t t = 0; t + 1 < N; ++t) {
            m->shift_in(d.bits[t]);
            char src = 'C';
            uint8_t pr = m->predict(t + 1, src);
            uint8_t tgt = d.bits[t + 1];
            if (t >= ts) {
                ok += (pr == tgt); tot++;
                if (((t + 1) & 1U) == 1U) { ook += (pr == tgt); otot++; }
                if (src == 'G') cg++; else if (src == 'E') ce++; else cc++;
            }
            m->learn(t + 1, tgt);
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (N - 1);
        std::cout << std::left << std::setw(14) << d.name
                  << std::fixed << std::setprecision(2)
                  << std::setw(9)  << (100.0 * ok / tot)
                  << std::setw(9)  << (d.has_odd ? (100.0 * ook / otot) : -1.0)
                  << std::setw(8)  << (100.0 * cg / tot)
                  << std::setw(8)  << (100.0 * ce / tot)
                  << std::setw(8)  << (100.0 * cc / tot)
                  << std::setprecision(3) << us << "\n";
        delete m;
    }
    return 0;
}
