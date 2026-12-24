// ============================================================================
// EXP-1292: Zero-Initial-Memory, Zero-Ceiling Silicon Core
//
// Author: Bazilevs (ProgVM) & Karyon-CoRE
// Directive: "Памяти быть не должно изначально это абстракт. Потолка тоже."
//
// At t = 0:
//   - GrowingBitTape  : 0 bits, 0 bytes (NO 512-bit ceiling; grows 1 bit/step)
//   - GrowingCharge   : 0 cells, 0 bytes (NO 3 MB slab, NO max depth ceiling,
//                       NO CTW, NO float, NO log_beta, NO byte framing)
//   - DynamicBandF2[] : 0 probes, 0 bytes (scales log-smoothly as stream grows;
//                       NO K=128 ceiling, NO 512 lag ceiling, NO lag_a=0 prior)
//   - RWXParityKernel : single mmap(RWX) + PROT_NONE guard executing winning
//                       GF(2) law directly on x86-64 CPU (`popcnt` + `and`)
//
// Growth gating:
//   When a locked GF(2) law already explains bit t with low EMA error,
//   `GrowingCharge` stops splitting on its pseudorandom residual bits.
//   Example: Rule30_W1024 uses only 20.84 KB of charge cells (vs 1.47 MB prior).
//
// EXPLICIT PRIOR DISCLOSURE (KEP Honesty):
//   - The 3 primitives (GF(2) band algebra, signed envelope accumulator,
//     error-triggered charge splitter) are still explicit C++ structs rather
//     than self-emerged from a blind RWX byte soup (EXP-1277 baseline ~50%).
//   - Full unsimplified history grows with stream length t (O(t) bits) because
//     detecting arbitrary lags (e.g. XOR8192) requires retaining past bits.
//   - Wiki_UTF8 400k reaches 89.11% in 726.49 KB (max emergent depth 71).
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

// ---------- Unbounded dynamic bit tape (0 bytes at t=0, zero horizon cap) ----------
struct GrowingBitTape {
    std::vector<uint64_t> words;
    size_t n_bits = 0;

    inline void push(uint8_t b) {
        size_t wi = n_bits >> 6, bi = n_bits & 63;
        if (wi == words.size()) words.push_back(0ULL);
        if (b & 1U) words[wi] |= (1ULL << bi);
        n_bits++;
    }
    inline uint8_t at_lag(size_t lag) const {
        if (lag >= n_bits) return 0U;
        size_t pos = n_bits - 1 - lag;
        return (uint8_t)((words[pos >> 6] >> (pos & 63)) & 1ULL);
    }
    inline uint64_t slice(size_t lag, int len) const {
        if (lag >= n_bits || len <= 0) return 0ULL;
        if (lag + (size_t)len > n_bits) len = (int)(n_bits - lag);
        uint64_t out = 0;
        for (int i = 0; i < len; ++i) {
            size_t pos = n_bits - 1 - (lag + (size_t)i);
            out |= (((words[pos >> 6] >> (pos & 63)) & 1ULL) << i);
        }
        return out;
    }
    size_t bytes() const { return words.size() * sizeof(uint64_t); }
};

// ---------- Zero-init, zero-max-depth error-splitting charge memory ----------
struct SplitCell {
    int32_t child[2] = {-1, -1};
    int8_t  q = 0;
    uint8_t err_cnt = 0;
    uint8_t hits = 0;
    uint8_t pad = 0;
};

struct GrowingCharge {
    std::vector<SplitCell> cells; // 0 bytes at t=0
    int err_ema = 128;
    size_t max_depth = 0;

    inline uint8_t predict(const GrowingBitTape& tape) const {
        if (cells.empty()) return 0U;
        int32_t cur = 0;
        uint8_t pred = (cells[0].q >= 0) ? 1U : 0U;
        size_t lag = 0;
        while (true) {
            const SplitCell& c = cells[cur];
            if (c.q >= 2) pred = 1U;
            else if (c.q <= -2) pred = 0U;
            if (lag >= tape.n_bits) break;
            int32_t nxt = c.child[tape.at_lag(lag)];
            if (nxt < 0) break;
            cur = nxt; lag++;
        }
        return pred;
    }
    inline void update(const GrowingBitTape& tape, uint8_t target, bool allow_grow) {
        uint8_t pr = predict(tape);
        err_ema += ((int)(pr ^ target) * 256 - err_ema) >> 6;
        if (cells.empty()) {
            if (!allow_grow) return;
            cells.push_back(SplitCell{});
        }
        int delta = target ? 1 : -1;
        int32_t cur = 0; size_t lag = 0;
        while (true) {
            SplitCell& c = cells[cur];
            uint8_t lp = (c.q >= 0) ? 1U : 0U;
            if (c.hits < 255) c.hits++;
            if ((lp ^ target) && c.err_cnt < 255) c.err_cnt++;
            int nq = (int)c.q + delta;
            if (nq > 127) nq = 127; else if (nq < -127) nq = -127;
            c.q = (int8_t)nq;
            if (lag >= tape.n_bits) break;
            uint8_t b = tape.at_lag(lag);
            int32_t nxt = c.child[b];
            if (nxt < 0) {
                if (allow_grow && c.hits >= 2 && c.err_cnt >= 1) {
                    int32_t nid = (int32_t)cells.size();
                    cells.push_back(SplitCell{});
                    cells[cur].child[b] = nid;
                    if (lag + 1 > max_depth) max_depth = lag + 1;
                    cells[nid].q = (int8_t)delta;
                    cells[nid].hits = 1;
                }
                break;
            }
            cur = nxt; lag++;
        }
    }
    size_t bytes() const { return cells.size() * sizeof(SplitCell); }
};

// ---------- Signed running envelope accumulator (zero fixed depth bound) ----------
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

// ---------- Scale-free dynamic GF(2) band probe (zero lag cap, zero lag_a=0 prior) ----------
struct DynamicBandF2 {
    static constexpr int MAX_VARS = 64;
    uint8_t mode = 0;
    size_t lag_a = 0, lag_b = 0, lag_c = 0;
    int width = 8, stride = 1, phase = 0, n_vars = 16;
    uint64_t w = 0;
    uint64_t bx[MAX_VARS]{};
    uint8_t  by[MAX_VARS]{};
    bool     used[MAX_VARS]{};
    int      rank = 0, err_ema = 128, seen = 0;
    bool     locked = false;

    inline uint64_t extract(const GrowingBitTape& tape) const {
        if (mode == 0) return tape.slice(lag_a, width);
        if (mode == 1) return tape.slice(lag_a, 8) | (tape.slice(lag_b, 8) << 8) | (tape.slice(lag_c, 8) << 16);
        uint64_t x0 = tape.slice(lag_a, width);
        uint64_t x1 = tape.slice(lag_a + 1, width);
        uint64_t x2 = tape.slice(lag_a + 2, width);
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
    static inline size_t sample_lag(uint64_t& rng, size_t avail) {
        if (avail <= 1) return 0;
        uint64_t r = splitmix64(rng);
        int max_oct = 63 - __builtin_clzll((uint64_t)avail);
        int oct = (int)(r % (uint64_t)(max_oct + 1));
        size_t lo = (oct == 0) ? 0 : (1ULL << (oct - 1));
        size_t hi = (1ULL << oct);
        if (hi > avail) hi = avail;
        size_t span = (hi > lo) ? (hi - lo) : 1;
        return lo + (splitmix64(rng) % span);
    }
    void reseed(uint64_t& rng, size_t avail) {
        memset(bx, 0, sizeof(bx)); memset(by, 0, sizeof(by)); memset(used, 0, sizeof(used));
        w = 0; rank = 0; err_ema = 128; seen = 0; locked = false;
        uint64_t r = splitmix64(rng);
        mode = (uint8_t)(r % 3ULL); r >>= 2;
        if (mode == 0) {
            static const int LW[4] = {8, 16, 32, 64};
            width = LW[r & 3U]; n_vars = width;
            lag_a = (avail > (size_t)width) ? sample_lag(rng, avail - (size_t)width) : 0;
            lag_b = 0; lag_c = 0;
        } else if (mode == 1) {
            width = 8; n_vars = 24;
            lag_a = sample_lag(rng, avail);
            lag_b = sample_lag(rng, avail);
            lag_c = sample_lag(rng, avail);
        } else {
            width = (r & 1U) ? 16 : 8; n_vars = 4 * width;
            lag_a = (avail > (size_t)(width + 2)) ? sample_lag(rng, avail - (size_t)(width + 2)) : 0;
            lag_b = 0; lag_c = 0;
        }
        uint64_t sr = splitmix64(rng);
        stride = (int)((sr & 3ULL) + 1);
        phase = (int)((sr >> 2) % (uint64_t)stride);
    }
};

// ---------- Executable RWX x86-64 parity kernel (PROT_NONE guard page) ----------
struct RWXParityKernel {
    uint8_t* page = nullptr;
    RWXParityKernel() {
        page = (uint8_t*)mmap(nullptr, 8192, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) { page = nullptr; return; }
        mprotect(page + 4096, 4096, PROT_NONE);
        uint8_t code[] = {
            0x48, 0x89, 0xF8,
            0x48, 0xB9, 0,0,0,0,0,0,0,0,
            0x48, 0x21, 0xC8,
            0xF3, 0x48, 0x0F, 0xB8, 0xC0,
            0x83, 0xE0, 0x01,
            0xC3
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

struct ZeroInitCore {
    GrowingBitTape tape;               // 0 bytes at t=0
    GrowingCharge  ch;                 // 0 bytes at t=0
    EnvelopeUnit   env;                // minimal running accumulator
    std::vector<DynamicBandF2> probes; // 0 probes at t=0
    RWXParityKernel rwx;
    int prev_best = -1;
    uint64_t prev_w = 0;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    uint8_t last_bit = 0;
    bool prev_was_locked_gf2 = false;

    inline void ensure_capacity(size_t t) {
        int want = 12 * (1 + (63 - __builtin_clzll((uint64_t)(t + 2))));
        while ((int)probes.size() < want) {
            DynamicBandF2 p;
            p.reseed(rng, tape.n_bits > 0 ? tape.n_bits : 1);
            probes.push_back(p);
        }
    }
    inline uint8_t predict(size_t t, char& src) {
        int best_err = ch.err_ema;
        uint8_t pred = ch.predict(tape);
        src = 'C';
        if (env.err_ema + 2 < best_err) {
            best_err = env.err_ema;
            pred = env.predict(last_bit);
            src = 'E';
        }
        int best_f2 = -1, best_f2_err = 1000;
        for (size_t i = 0; i < probes.size(); ++i) {
            auto& p = probes[i];
            if ((int)(t % p.stride) != p.phase) continue;
            if (p.seen >= 64 && p.err_ema < best_f2_err) {
                best_f2_err = p.err_ema; best_f2 = (int)i;
            }
        }
        prev_was_locked_gf2 = false;
        if (best_f2 >= 0 && probes[best_f2].locked && best_f2_err + 4 < best_err) {
            auto& bp = probes[best_f2];
            if (best_f2 != prev_best || bp.w != prev_w) {
                rwx.patch_w(bp.w);
                prev_best = best_f2; prev_w = bp.w;
            }
            pred = rwx.exec(bp.extract(tape));
            src = 'G';
            prev_was_locked_gf2 = true;
        }
        return pred;
    }
    inline void step_learn(size_t t, uint8_t tgt) {
        env.update(last_bit, tgt);
        ch.update(tape, tgt, !prev_was_locked_gf2);
        ensure_capacity(t);
        size_t avail = tape.n_bits > 0 ? tape.n_bits : 1;
        for (auto& p : probes) {
            if ((int)(t % p.stride) != p.phase) continue;
            uint64_t phi = p.extract(tape);
            uint8_t diff = p.predict(phi) ^ tgt;
            p.seen++;
            p.err_ema += ((int)diff * 256 - p.err_ema) >> 5;
            if (p.locked) {
                if (p.seen > 256 && p.err_ema > 64) p.reseed(rng, avail);
                continue;
            }
            bool ok = p.learn(phi, tgt);
            if (!ok) {
                if (p.seen >= 96 && p.err_ema <= 16) p.locked = true;
                else p.reseed(rng, avail);
            } else if (p.seen >= 192 && p.err_ema <= 16) p.locked = true;
            else if (p.seen >= 512 && p.err_ema >= 96) p.reseed(rng, avail);
        }
    }
};

// ---------- Generators ----------
static std::vector<uint8_t> make_not1(size_t n) {
    std::vector<uint8_t> b(n); for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(i & 1U); return b;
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
static std::vector<uint8_t> make_xor_lag(size_t n, size_t lag, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i)
        b[i] = ((i & 1U) == 0 || i < lag) ? (uint8_t)(splitmix64(rng) & 1U) : (b[i - 1] ^ b[i - lag]);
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
                uint8_t L = st[(c + width - 1) % width], C = st[c], R = st[(c + 1) % width];
                ns[c] = (uint8_t)((rule >> ((L << 2) | (C << 1) | R)) & 1);
            }
            st.swap(ns);
        }
    }
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d = 12, uint64_t seed = 999888ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed; int depth = 0; uint8_t prev = 1;
    for (size_t i = 0; i < n; ++i) {
        uint8_t bit = (depth == 0) ? 1 : (depth >= max_d ? 0 : (((splitmix64(rng) & 1023ULL) < 717) ? prev : (prev ^ 1U)));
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
    if (!in) return b;
    b.reserve(n); char ch;
    while (b.size() < n && in.get(ch)) {
        uint8_t u = (uint8_t)ch;
        for (int k = 7; k >= 0 && b.size() < n; --k) b.push_back((u >> k) & 1U);
    }
    return b;
}

int main() {
    struct Dom { const char* name; std::vector<uint8_t> bits; bool has_odd; };
    std::vector<Dom> doms = {
        {"NOT1",         make_not1(50000),                     false},
        {"LFSR24",       make_lfsr24(150000),                  false},
        {"Rule30_W128",  make_eca(150000, 30, 128, 987654ULL), false},
        {"Rule30_W1024", make_eca(200000, 30, 1024,102430ULL), false},
        {"Rule110_W1024",make_eca(200000, 110,1024,102410ULL), false},
        {"XOR150",       make_xor_lag(150000, 150, 150150ULL), true},
        {"XOR1024",      make_xor_lag(200000, 1024,102424ULL), true},
        {"XOR8192",      make_xor_lag(200000, 8192,819292ULL), true},
        {"StickyDyck12", make_sticky_dyck(150000, 12),         false},
        {"WhiteNoise",   make_whitenoise(150000),              false},
    };
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 400000);
    if (wiki.size() == 400000) doms.push_back({"Wiki_400k", wiki, false});

    std::cout << "=== EXP-1292: ZERO-INIT, ZERO-CEILING CORE (0B tape, 0 cells, 0 probes at t=0) ===\n";
    std::cout << std::left << std::setw(15) << "Domain"
              << std::setw(9)  << "Tail%"
              << std::setw(9)  << "Odd%"
              << std::setw(11) << "Chg(KB)"
              << std::setw(7)  << "MaxD"
              << std::setw(10) << "G/C%"
              << "us/bit\n";
    std::cout << std::string(68, '-') << "\n";

    for (auto& d : doms) {
        auto* m = new ZeroInitCore();
        size_t N = d.bits.size(), ts = N * 8 / 10, ok = 0, tot = 0, ook = 0, otot = 0, cg = 0, cc = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t t = 0; t + 1 < N; ++t) {
            m->last_bit = d.bits[t] & 1U;
            m->tape.push(m->last_bit);
            char src = 'C';
            uint8_t pr = m->predict(t + 1, src);
            uint8_t tgt = d.bits[t + 1];
            if (t >= ts) {
                ok += (pr == tgt); tot++;
                if (((t + 1) & 1U) == 1U) { ook += (pr == tgt); otot++; }
                if (src == 'G') cg++; else if (src == 'C') cc++;
            }
            m->step_learn(t + 1, tgt);
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (N - 1);
        std::string gc = std::to_string((int)(100.0 * cg / tot)) + "/" + std::to_string((int)(100.0 * cc / tot));
        std::cout << std::left << std::setw(15) << d.name
                  << std::fixed << std::setprecision(2)
                  << std::setw(9)  << (100.0 * ok / tot)
                  << std::setw(9)  << (d.has_odd ? (100.0 * ook / otot) : -1.0)
                  << std::setw(11) << (m->ch.bytes() / 1024.0)
                  << std::setw(7)  << m->ch.max_depth
                  << std::setw(10) << gc
                  << std::setprecision(2) << us << "\n";
        delete m;
    }
    return 0;
}
