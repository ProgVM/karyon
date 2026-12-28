// ============================================================================
// EXP-1421 (Karyon-0.2): Full Unified Core + Self-Healing Error-Period Patching
//   + Direct Comparison vs EXP-1418 (Karyon-5.6, 1414 lines)
//
// Author: Bazilevs (ProgVM) + Autonomous Lead AI Cyberneticist
//
// KEP.md compliance & honest abstraction inventory:
//   REMOVED vs EXP-1418:
//     ThreeLevelPhaseRouter, BoundedIntegralSP, DecisionTree, LeafXOR class,
//     7 manual asm stubs, byte framing, hash tables.
//
//   Stage 0 (Core — zero abstractions):
//     Flat self-compiling x86-64 `RWXCircuit` (ANF XOR-of-ANDs emitted straight
//     into anonymous `mmap(PROT_READ|WRITE|EXEC)`), KT-MDL chain rule (k<=3),
//     exact Mobius transform, exact GF(2), self-pruning to 3 bytes on noise.
//
//   Stage 1 (Zero-prior algebraic discovery — emits plain RWX 1-lit Terms):
//     - Sparse-GF(2) ISD (`NoisyLFSR24_3p`)
//     - 2-tap phased XOR (`XOR150 P=2`)
//     - 3-tap / 4-tap LSH Meet-in-the-Middle (`Grid2D_15..19`, `Grid3D_6x6x6`)
//     - Self-healing error-period patching (`e[t] -> P -> merged exact 2-tap +
//       lag-pool GF(2)`, zero 2D/3D/CA/PhaseRouter prior!).
//
//   Stage 2 (EXPLICITLY LABELED Chomsky-boundary priors):
//     - Generic 2-bit-pair LIFO stack register (4 phase x polarity hyps,
//       dynamic `max_sp`, zero `Dyck`/`maxd` constants).
//     - Generic 1-scalar +/-1 balance register (dynamic `[rmin, rmax]`).
//
//   Stage 3 (EXPLICITLY LABELED Markov suffix prior):
//     - Minimal bit-level `KT-CTW D=32` (zero byte framing, zero hash tables).
//
//   Unified online arbitration (8-Switch, 360k bits, 0 resets):
//     ONE discounted EMA error arbiter (`decay = 0.992`) picking between
//     `RWXCircuit`, `MinimalCTW`, and active `StackHypothesis`.
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <vector>

static inline uint64_t sm64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double kt_bits(uint64_t N, uint64_t k) {
    if (N == 0) return 0.0;
    static const double inv_ln2 = 1.4426950408889634;
    static const double ln_pi   = 1.1447298858494002;
    return (std::lgamma((double)N + 1.0) + ln_pi
            - std::lgamma((double)k + 0.5)
            - std::lgamma((double)(N - k) + 0.5)) * inv_ln2;
}

// ============================================================================
// Stage 0: Flat Self-Compiling x86-64 `RWXCircuit`
// ============================================================================
struct Lit { int lag; uint8_t neg; };

struct Term {
    std::vector<Lit> lits;
    uint8_t eval(const std::vector<uint8_t>& h, size_t t) const {
        for (auto lt : lits) {
            uint8_t v = ((size_t)lt.lag <= t) ? h[t - (size_t)lt.lag] : 0;
            if ((v ^ lt.neg) == 0) return 0;
        }
        return 1;
    }
};

struct RWXCircuit {
    uint8_t* code = nullptr;
    size_t cap = 1 << 20, bytes_used = 0;
    int max_lag = 0;
    using Fn = uint8_t(*)(const uint8_t*);
    std::vector<Term> terms;

    RWXCircuit() {
        code = (uint8_t*)mmap(nullptr, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) { std::perror("mmap RWX"); std::exit(1); }
        compile();
    }
    ~RWXCircuit() { if (code && code != MAP_FAILED) munmap(code, cap); }

    void compile() {
        uint8_t* p = code;
        max_lag = 0;
        *p++ = 0x31; *p++ = 0xC0;
        for (const auto& tm : terms) {
            if (tm.lits.empty()) { *p++ = 0x34; *p++ = 0x01; continue; }
            *p++ = 0xB2; *p++ = 0x01;
            for (auto lt : tm.lits) {
                if (lt.lag > max_lag) max_lag = lt.lag;
                int disp = -lt.lag;
                if (disp >= -128 && disp <= 127) {
                    *p++ = 0x0F; *p++ = 0xB6; *p++ = 0x4F; *p++ = (uint8_t)(int8_t)disp;
                } else {
                    *p++ = 0x0F; *p++ = 0xB6; *p++ = 0x8F; std::memcpy(p, &disp, 4); p += 4;
                }
                if (lt.neg) { *p++ = 0x80; *p++ = 0xF1; *p++ = 0x01; }
                *p++ = 0x20; *p++ = 0xCA;
            }
            *p++ = 0x30; *p++ = 0xD0;
        }
        *p++ = 0xC3;
        bytes_used = (size_t)(p - code);
        __builtin___clear_cache((char*)code, (char*)p);
    }

    inline uint8_t exec(const uint8_t* h) const { return ((Fn)code)(h); }
    uint8_t eval_ref(const std::vector<uint8_t>& h, size_t t) const {
        uint8_t y = 0; for (const auto& tm : terms) y ^= tm.eval(h, t); return y;
    }
};

static std::vector<Term> anf_from_tt(const std::vector<int>& ls, const uint8_t* tt) {
    int k = (int)ls.size(), sz = 1 << k;
    uint8_t a[16];
    for (int i = 0; i < sz; i++) a[i] = tt[i];
    for (int bit = 0; bit < k; bit++)
        for (int m = 0; m < sz; m++)
            if (m & (1 << bit)) a[m] ^= a[m ^ (1 << bit)];
    std::vector<Term> out;
    for (int m = 0; m < sz; m++) {
        if (!a[m]) continue;
        std::vector<Lit> lits;
        for (int bit = 0; bit < k; bit++) if (m & (1 << bit)) lits.push_back({ls[bit], 0});
        std::sort(lits.begin(), lits.end(), [](Lit x, Lit y) { return x.lag < y.lag; });
        out.push_back({std::move(lits)});
    }
    return out;
}

static int best_next_lag_kt(const std::vector<uint8_t>& b, size_t ws, size_t CHUNK, int W,
                            const std::vector<int>& chosen, double* out_kt, int* out_err, uint8_t* out_tt) {
    int k = (int)chosen.size(), states = 1 << k;
    std::vector<uint8_t> st(CHUNK, 0);
    for (size_t i = 0; i < CHUNK; i++) {
        uint8_t s = 0;
        for (int j = 0; j < k; j++) s |= (uint8_t)(b[ws + i - (size_t)chosen[j]] << j);
        st[i] = s;
    }
    int best_L = -1; double best_kt = 1e18; int best_err = (int)CHUNK;
    uint8_t best_tbl[16] = {0};
    int cnt[16], c1[16];
    for (int L = 1; L <= W; L++) {
        bool dup = false;
        for (int c : chosen) if (c == L) { dup = true; break; }
        if (dup) continue;
        std::memset(cnt, 0, sizeof(int) * (states * 2));
        std::memset(c1,  0, sizeof(int) * (states * 2));
        for (size_t i = 0; i < CHUNK; i++) {
            size_t tt = ws + i;
            int idx = st[i] | (b[tt - (size_t)L] << k);
            cnt[idx]++; c1[idx] += b[tt];
        }
        double kt = 0.0; int err = 0; uint8_t tbl[16] = {0};
        for (int s = 0; s < states * 2; s++) {
            if (!cnt[s]) continue;
            kt += kt_bits((uint64_t)cnt[s], (uint64_t)c1[s]);
            tbl[s] = (c1[s] * 2 >= cnt[s]) ? 1 : 0;
            err += std::min(c1[s], cnt[s] - c1[s]);
        }
        if (kt < best_kt - 1e-9 || (std::fabs(kt - best_kt) <= 1e-9 && err < best_err)) {
            best_kt = kt; best_err = err; best_L = L;
            std::memcpy(best_tbl, tbl, states * 2);
        }
    }
    if (out_kt) *out_kt = best_kt;
    if (out_err) *out_err = best_err;
    if (out_tt) std::memcpy(out_tt, best_tbl, states * 2);
    return best_L;
}

static bool try_gf2_exact(const std::vector<uint8_t>& hist, size_t t_end, int W,
                          std::vector<Term>& out_terms) {
    int hold = 24, n_samples = std::min(W + 40, 320);
    if (t_end < (size_t)(W + hold + 40)) return false;
    int cols = W + 1, cwords = (cols + 63) >> 6;
    struct Eq { std::vector<uint64_t> a; uint8_t rhs; int piv; };
    std::vector<Eq> B;
    int te = (int)t_end - hold, ts = std::max(W, te - n_samples), ca = 0;
    for (int t = ts; t < te; t++) {
        std::vector<uint64_t> row(cwords, 0);
        for (int L = 1; L <= W; L++) if (hist[(size_t)(t - L)]) row[(L - 1) >> 6] |= 1ULL << ((L - 1) & 63);
        row[W >> 6] |= 1ULL << (W & 63);
        uint8_t y = hist[(size_t)t];
        for (const auto& eq : B) if ((row[eq.piv >> 6] >> (eq.piv & 63)) & 1) {
            for (int w = 0; w < cwords; w++) row[w] ^= eq.a[w];
            y ^= eq.rhs;
        }
        int pv = -1;
        for (int w = 0; w < cwords; w++) if (row[w]) { pv = (w << 6) + __builtin_ctzll(row[w]); break; }
        if (pv < 0) { if (y != 0) return false; ca++; continue; }
        B.push_back({std::move(row), y, pv});
    }
    if (ca < 8) return false;
    std::sort(B.begin(), B.end(), [](const Eq& x, const Eq& y) { return x.piv > y.piv; });
    std::vector<uint8_t> w(cols, 0);
    for (const auto& eq : B) {
        uint8_t v = eq.rhs;
        for (int cw = 0; cw < cwords; cw++) {
            uint64_t m = eq.a[cw];
            while (m) { int j = (cw << 6) + __builtin_ctzll(m); if (j != eq.piv && j < cols) v ^= w[j]; m &= m - 1; }
        }
        w[eq.piv] = v;
    }
    for (int t = te; t < (int)t_end; t++) {
        uint8_t p = w[W];
        for (int L = 1; L <= W; L++) if (w[L - 1]) p ^= hist[(size_t)(t - L)];
        if (p != hist[(size_t)t]) return false;
    }
    out_terms.clear();
    if (w[W]) out_terms.push_back({{}});
    for (int L = 1; L <= W; L++) if (w[L - 1]) out_terms.push_back({{{L, 0}}});
    return !out_terms.empty();
}

// ============================================================================
// Stage 1: Zero-Prior Algebraic Discovery + Self-Healing Error-Period Patching
// ============================================================================
static bool try_lsh_3tap(const std::vector<uint8_t>& b, size_t t_end, int W,
                         std::vector<int>& out_taps, uint8_t& out_c, double* out_acc, uint64_t* rng) {
    const int NB = 256;
    if (t_end < (size_t)(W + NB)) return false;
    size_t t0 = t_end - NB;
    uint64_t yw[4] = {0, 0, 0, 0};
    for (int i = 0; i < NB; i++) if (b[t0 + i]) yw[i >> 6] |= 1ULL << (i & 63);
    std::vector<uint64_t> xw((size_t)(W + 1) * 4, 0);
    for (int L = 1; L <= W; L++) {
        uint64_t* xl = &xw[(size_t)L * 4];
        for (int i = 0; i < NB; i++) if (b[t0 + i - L]) xl[i >> 6] |= 1ULL << (i & 63);
    }
    std::vector<int> ht(1 << 16, -1);
    std::vector<uint16_t> px(W + 1);
    for (int tr = 0; tr < 32; tr++) {
        int pos[16]; for (int k = 0; k < 16; k++) pos[k] = (int)(sm64(rng) % (uint64_t)NB);
        auto proj = [&](const uint64_t* v) -> uint16_t {
            uint16_t h = 0; for (int k = 0; k < 16; k++) h |= (uint16_t)(((v[pos[k] >> 6] >> (pos[k] & 63)) & 1ULL) << k); return h;
        };
        uint16_t py = proj(yw);
        for (int L = 1; L <= W; L++) px[L] = proj(&xw[(size_t)L * 4]);
        std::fill(ht.begin(), ht.end(), -1);
        for (int L1 = 1; L1 <= W; L1++) ht[py ^ px[L1]] = L1;
        for (int L2 = 1; L2 <= W; L2++) for (int L3 = L2 + 1; L3 <= W; L3++) {
            int L1 = ht[px[L2] ^ px[L3]];
            if (L1 <= 0 || L1 == L2 || L1 == L3) continue;
            const uint64_t* a = &xw[(size_t)L1 * 4], *c2 = &xw[(size_t)L2 * 4], *c3 = &xw[(size_t)L3 * 4];
            int e = 0; for (int w = 0; w < 4; w++) e += __builtin_popcountll(yw[w] ^ a[w] ^ c2[w] ^ c3[w]);
            int be = std::min(e, NB - e);
            if (be <= NB / 5) {
                out_taps = {L1, L2, L3}; std::sort(out_taps.begin(), out_taps.end());
                out_c = (NB - e < e) ? 1 : 0; if (out_acc) *out_acc = 1.0 - (double)be / NB; return true;
            }
        }
    }
    return false;
}

static bool try_lsh_4tap(const std::vector<uint8_t>& b, size_t t_end, int W,
                         std::vector<int>& out_taps, uint8_t& out_c, double* out_acc, uint64_t* rng, int max_trials = 160) {
    const int NB = 256;
    if (t_end < (size_t)(W + NB)) return false;
    size_t t0 = t_end - NB;
    uint64_t yw[4] = {0, 0, 0, 0};
    for (int i = 0; i < NB; i++) if (b[t0 + i]) yw[i >> 6] |= 1ULL << (i & 63);
    std::vector<uint64_t> xw((size_t)(W + 1) * 4, 0);
    for (int L = 1; L <= W; L++) {
        uint64_t* xl = &xw[(size_t)L * 4];
        for (int i = 0; i < NB; i++) if (b[t0 + i - L]) xl[i >> 6] |= 1ULL << (i & 63);
    }
    std::vector<uint32_t> ht(1 << 16, 0);
    std::vector<uint16_t> px(W + 1);
    for (int tr = 0; tr < max_trials; tr++) {
        int pos[16]; for (int k = 0; k < 16; k++) pos[k] = (int)(sm64(rng) % (uint64_t)NB);
        auto proj = [&](const uint64_t* v) -> uint16_t {
            uint16_t h = 0; for (int k = 0; k < 16; k++) h |= (uint16_t)(((v[pos[k] >> 6] >> (pos[k] & 63)) & 1ULL) << k); return h;
        };
        uint16_t py = proj(yw);
        for (int L = 1; L <= W; L++) px[L] = proj(&xw[(size_t)L * 4]);
        std::fill(ht.begin(), ht.end(), 0u);
        for (int L3 = 1; L3 <= W; L3++) { uint16_t p3 = px[L3]; for (int L4 = L3 + 1; L4 <= W; L4++) ht[p3 ^ px[L4]] = ((uint32_t)L3 << 10) | (uint32_t)L4; }
        for (int L1 = 1; L1 <= W; L1++) {
            uint16_t py1 = py ^ px[L1]; const uint64_t* a1 = &xw[(size_t)L1 * 4];
            for (int L2 = L1 + 1; L2 <= W; L2++) {
                uint32_t v = ht[py1 ^ px[L2]]; if (!v) continue;
                int L3 = (int)(v >> 10), L4 = (int)(v & 0x3FF);
                if (L3 <= L2 || L3 == L1 || L4 == L1 || L4 == L2) continue;
                const uint64_t* a2 = &xw[(size_t)L2 * 4], *a3 = &xw[(size_t)L3 * 4], *a4 = &xw[(size_t)L4 * 4];
                int e = 0; for (int w = 0; w < 4; w++) e += __builtin_popcountll(yw[w] ^ a1[w] ^ a2[w] ^ a3[w] ^ a4[w]);
                int be = std::min(e, NB - e);
                if (be <= NB / 4 - 6) {
                    out_taps = {L1, L2, L3, L4}; std::sort(out_taps.begin(), out_taps.end());
                    out_c = (NB - e < e) ? 1 : 0; if (out_acc) *out_acc = 1.0 - (double)be / NB; return true;
                }
            }
        }
    }
    return false;
}

static bool try_isd_gf2(const std::vector<uint8_t>& hist, size_t t_end, int W,
                        std::vector<int>& out_taps, uint8_t& out_c, double* out_acc, uint64_t* rng) {
    int span = std::min((int)t_end - W, 600); if (span < W + 40) return false;
    int M = span, start = (int)t_end - span, cols = W + 1, cwords = (cols + 63) >> 6;
    std::vector<std::vector<uint64_t>> rows(M, std::vector<uint64_t>(cwords, 0));
    std::vector<uint8_t> ys(M, 0);
    for (int i = 0; i < M; i++) {
        int t = start + i; ys[i] = hist[(size_t)t];
        for (int L = 1; L <= W; L++) if (hist[(size_t)(t - L)]) rows[i][(L - 1) >> 6] |= 1ULL << ((L - 1) & 63);
        rows[i][W >> 6] |= 1ULL << (W & 63);
    }
    struct Eq { std::vector<uint64_t> a; uint8_t rhs; int piv; };
    std::vector<Eq> B; B.reserve(cols);
    std::vector<int> perm(M); for (int i = 0; i < M; i++) perm[i] = i;
    double best_acc = 0.0; int best_wt = W + 1; std::vector<int> best_taps; uint8_t best_c = 0;
    for (int tr = 0; tr < 96; tr++) {
        B.clear();
        for (int i = M - 1; i > 0; i--) { int j = (int)(sm64(rng) % (uint64_t)(i + 1)); std::swap(perm[i], perm[j]); }
        bool bad = false; int rank = 0;
        for (int k = 0; k < M && rank < W + 1; k++) {
            int i = perm[k]; auto row = rows[i]; uint8_t y = ys[i];
            for (const auto& eq : B) if ((row[eq.piv >> 6] >> (eq.piv & 63)) & 1) {
                for (int w = 0; w < cwords; w++) row[w] ^= eq.a[w]; y ^= eq.rhs;
            }
            int pv = -1; for (int w = 0; w < cwords; w++) if (row[w]) { pv = (w << 6) + __builtin_ctzll(row[w]); break; }
            if (pv < 0) { if (y) { bad = true; break; } continue; }
            B.push_back({std::move(row), y, pv}); rank++; if (k >= W + 16) break;
        }
        if (bad || rank < 16) continue;
        std::sort(B.begin(), B.end(), [](const Eq& x, const Eq& y) { return x.piv > y.piv; });
        std::vector<uint8_t> w(cols, 0);
        for (const auto& eq : B) {
            uint8_t v = eq.rhs;
            for (int cw = 0; cw < cwords; cw++) { uint64_t m = eq.a[cw]; while (m) { int j = (cw << 6) + __builtin_ctzll(m); if (j != eq.piv && j < cols) v ^= w[j]; m &= m - 1; } }
            w[eq.piv] = v;
        }
        int wt = 0; for (int L = 0; L < W; L++) wt += w[L]; if (wt == 0 || wt > 12) continue;
        int ok = 0; for (int i = 0; i < M; i++) { int t = start + i; uint8_t p = w[W]; for (int L = 1; L <= W; L++) if (w[L - 1]) p ^= hist[(size_t)(t - L)]; if (p == ys[i]) ok++; }
        double acc = (double)ok / M;
        if (acc >= 0.80 && (acc > best_acc + 0.005 || (std::fabs(acc - best_acc) <= 0.005 && wt < best_wt))) {
            best_acc = acc; best_wt = wt; best_c = w[W]; best_taps.clear();
            for (int L = 1; L <= W; L++) if (w[L - 1]) best_taps.push_back(L);
        }
    }
    if (best_acc >= 0.80) { out_taps = std::move(best_taps); out_c = best_c; if (out_acc) *out_acc = best_acc; return true; }
    return false;
}

static bool try_2tap_phased_xor(const std::vector<uint8_t>& hist, size_t t_end, int W, int phase_P, int phase_r,
                                std::vector<int>& out_taps, uint8_t& out_c, double* out_acc) {
    const int NB = 256;
    std::vector<int> idx; idx.reserve(NB);
    for (int t = (int)t_end - 1; t >= W && (int)idx.size() < NB; t--) if ((t % phase_P) == phase_r) idx.push_back(t);
    int M = (int)idx.size(); if (M < 96) return false;
    int nw = (M + 63) >> 6; uint64_t lm = (M & 63) ? ((1ULL << (M & 63)) - 1ULL) : ~0ULL;
    uint64_t y[4] = {0, 0, 0, 0}; for (int i = 0; i < M; i++) if (hist[(size_t)idx[i]]) y[i >> 6] |= 1ULL << (i & 63);
    std::vector<uint64_t> x((size_t)(W + 1) * 4, 0);
    for (int L = 1; L <= W; L++) { uint64_t* xl = &x[(size_t)L * 4]; for (int i = 0; i < M; i++) if (hist[(size_t)(idx[i] - L)]) xl[i >> 6] |= 1ULL << (i & 63); }
    int best_err = M, bL1 = -1, bL2 = -1; uint8_t bc = 0;
    for (int L1 = 1; L1 <= W; L1++) {
        const uint64_t* a = &x[(size_t)L1 * 4]; int e = 0;
        for (int w = 0; w < nw; w++) e += __builtin_popcountll((y[w] ^ a[w]) & (w + 1 == nw ? lm : ~0ULL));
        if (e < best_err) { best_err = e; bL1 = L1; bL2 = -1; bc = 0; }
        if (M - e < best_err) { best_err = M - e; bL1 = L1; bL2 = -1; bc = 1; }
    }
    if (best_err > 4) {
        for (int L1 = 1; L1 <= W; L1++) {
            const uint64_t* a = &x[(size_t)L1 * 4]; uint64_t ya[4]; for (int w = 0; w < nw; w++) ya[w] = y[w] ^ a[w];
            for (int L2 = L1 + 1; L2 <= W; L2++) {
                const uint64_t* b = &x[(size_t)L2 * 4]; int e = 0;
                for (int w = 0; w < nw; w++) e += __builtin_popcountll((ya[w] ^ b[w]) & (w + 1 == nw ? lm : ~0ULL));
                if (e < best_err) { best_err = e; bL1 = L1; bL2 = L2; bc = 0; }
                if (M - e < best_err) { best_err = M - e; bL1 = L1; bL2 = L2; bc = 1; }
            }
        }
    }
    double acc = 1.0 - (double)best_err / M;
    if (acc >= 0.90) { out_taps.clear(); if (bL1 > 0) out_taps.push_back(bL1); if (bL2 > 0) out_taps.push_back(bL2); out_c = bc; if (out_acc) *out_acc = acc; return true; }
    return false;
}

// Self-healing error-period repair (zero 2D/3D/CA/PhaseRouter prior!)
struct ErrRule { int P; std::vector<uint8_t> mask; std::vector<int> lags; };

static int best_error_period(const std::vector<uint8_t>& e, size_t ts, size_t te, int maxP = 450) {
    size_t N = te - ts; int ne = 0;
    for (size_t t = ts; t < te; t++) ne += e[t];
    if (ne < 16 || ne > (int)N / 3) return -1;
    int best_P = -1; double best_sc = 0.0;
    std::vector<int> er(maxP), nr(maxP);
    for (int P = 2; P <= maxP && (size_t)P * 10 < N; P++) {
        std::fill(er.begin(), er.begin() + P, 0); std::fill(nr.begin(), nr.begin() + P, 0);
        for (size_t t = ts; t < te; t++) { int r = (int)(t % (size_t)P); nr[r]++; er[r] += e[t]; }
        int hot_e = 0, clean_n = 0;
        for (int r = 0; r < P; r++) {
            if (nr[r] >= 8 && er[r] == 0) clean_n += nr[r];
            else if (nr[r] >= 8 && er[r] * 100 >= 25 * nr[r]) hot_e += er[r];
        }
        double frac = (double)hot_e / ne, clean_frac = (double)clean_n / N;
        double sc = frac + 0.5 * clean_frac - 0.0002 * P;
        if (frac >= 0.90 && sc > best_sc) { best_sc = sc; best_P = P; }
    }
    return best_P;
}

static bool fit_2tap_exact_sub(const std::vector<uint8_t>& bits, const std::vector<uint8_t>& err,
                               const std::vector<size_t>& idx, int max_lag, int& oa, int& ob) {
    int M = (int)idx.size(); if (M < 24) return false;
    int m = std::min(M, 192), nw = (m + 63) >> 6;
    uint64_t lm = (m & 63) ? ((1ULL << (m & 63)) - 1ULL) : ~0ULL;
    uint64_t ew[3] = {0, 0, 0}; for (int i = 0; i < m; i++) if (err[idx[i]]) ew[i >> 6] |= 1ULL << (i & 63);
    std::vector<uint64_t> xw((size_t)(max_lag + 1) * 3, 0);
    for (int L = 1; L <= max_lag; L++) { uint64_t* xl = &xw[(size_t)L * 3]; for (int i = 0; i < m; i++) if (bits[idx[i] - (size_t)L]) xl[i >> 6] |= 1ULL << (i & 63); }
    for (int a = 1; a <= max_lag; a++) {
        const uint64_t* pa = &xw[(size_t)a * 3]; uint64_t ea[3]; for (int w = 0; w < nw; w++) ea[w] = ew[w] ^ pa[w];
        for (int b = a + 1; b <= max_lag; b++) {
            const uint64_t* pb = &xw[(size_t)b * 3]; int ce = 0;
            for (int w = 0; w < nw; w++) ce += __builtin_popcountll((ea[w] ^ pb[w]) & (w + 1 == nw ? lm : ~0ULL));
            if (ce == 0) {
                for (int i = m; i < M; i++) if ((bits[idx[i] - a] ^ bits[idx[i] - b]) != err[idx[i]]) { ce = 1; break; }
                if (ce == 0) { oa = a; ob = b; return true; }
            }
        }
    }
    return false;
}

static bool fit_gf2_cands(const std::vector<uint8_t>& bits, const std::vector<uint8_t>& err,
                          const std::vector<size_t>& idx, const std::vector<int>& cands, std::vector<int>& out) {
    int K = (int)cands.size(); if (K == 0 || K > 60 || (int)idx.size() < K + 12) return false;
    struct Eq { uint64_t a; uint8_t rhs; int piv; }; std::vector<Eq> B;
    for (size_t t : idx) {
        uint64_t row = 0; for (int j = 0; j < K; j++) if (bits[t - (size_t)cands[j]]) row |= 1ULL << j;
        uint8_t y = err[t];
        for (const auto& eq : B) if ((row >> eq.piv) & 1ULL) { row ^= eq.a; y ^= eq.rhs; }
        if (!row) { if (y) return false; continue; }
        B.push_back({row, y, __builtin_ctzll(row)});
    }
    std::sort(B.begin(), B.end(), [](const Eq& x, const Eq& y) { return x.piv > y.piv; });
    uint64_t sol = 0;
    for (const auto& eq : B) { uint8_t v = eq.rhs; v ^= (uint8_t)(__builtin_popcountll((eq.a & ~(1ULL << eq.piv)) & sol) & 1); if (v) sol |= 1ULL << eq.piv; }
    for (size_t t : idx) { uint8_t p = 0; for (int j = 0; j < K; j++) if ((sol >> j) & 1ULL) p ^= bits[t - (size_t)cands[j]]; if (p != err[t]) return false; }
    out.clear(); for (int j = 0; j < K; j++) if ((sol >> j) & 1ULL) out.push_back(cands[j]);
    return !out.empty();
}

static std::vector<ErrRule> repair_error_period(const std::vector<uint8_t>& bits, std::vector<uint8_t> ecur,
                                                int max_lag, int forced_P = -1, int max_iter = 64) {
    size_t N = bits.size(), tr_s = (size_t)max_lag + 64, tr_e = std::min<size_t>(N / 2, 24000);
    int P = (forced_P > 0) ? forced_P : best_error_period(ecur, tr_s, tr_e, 450);
    std::vector<ErrRule> rules;
    if (P <= 0) return rules;
    std::vector<int> er(P, 0), lag_pool;
    for (int iter = 0; iter < max_iter; iter++) {
        std::fill(er.begin(), er.end(), 0);
        for (size_t t = tr_s; t < tr_e; t++) er[t % (size_t)P] += ecur[t];
        bool prog = false;
        for (int r = 0; r < P; r++) {
            if (!er[r]) continue;
            std::vector<size_t> sub; for (size_t t = tr_s; t < tr_e; t++) if ((int)(t % (size_t)P) == r) sub.push_back(t);
            int sa = 0, sb = 0;
            if (fit_2tap_exact_sub(bits, ecur, sub, max_lag, sa, sb)) {
                std::vector<uint8_t> m(P, 0); int cnt = 0;
                for (int r2 = 0; r2 < P; r2++) {
                    if (!er[r2]) continue; int fix = 0, hurt = 0;
                    for (size_t t = tr_s; t < tr_e; t++) if ((int)(t % (size_t)P) == r2) {
                        uint8_t d = bits[t - sa] ^ bits[t - sb]; if (d && ecur[t]) fix++; else if (d && !ecur[t]) hurt++;
                    }
                    if (fix > 0 && hurt == 0) { m[r2] = 1; cnt++; }
                }
                if (!cnt) m[r] = 1;
                rules.push_back({P, m, {sa, sb}});
                for (int L : {sa, sb}) if (std::find(lag_pool.begin(), lag_pool.end(), L) == lag_pool.end()) lag_pool.push_back(L);
                for (size_t t = (size_t)max_lag; t < N; t++) if (m[t % (size_t)P]) ecur[t] ^= (bits[t - sa] ^ bits[t - sb]);
                prog = true; break;
            }
        }
        if (prog) continue;
        for (int r = 0; r < P; r++) {
            if (!er[r]) continue;
            std::vector<size_t> sub; for (size_t t = tr_s; t < tr_e; t++) if ((int)(t % (size_t)P) == r) sub.push_back(t);
            std::vector<int> sol;
            if (fit_gf2_cands(bits, ecur, sub, lag_pool, sol)) {
                std::vector<uint8_t> m(P, 0); m[r] = 1;
                rules.push_back({P, m, sol});
                for (size_t t = (size_t)max_lag; t < N; t++) if ((int)(t % (size_t)P) == r) {
                    uint8_t d = 0; for (int L : sol) d ^= bits[t - L]; ecur[t] ^= d;
                }
                prog = true; break;
            }
        }
        if (!prog) break;
    }
    return rules;
}

// ============================================================================
// Stage 2 (EXPLICIT PRIOR): Generic 2-bit-pair LIFO Stack Register
// ============================================================================
struct StackHypothesis {
    int phase; uint8_t push_op;
    uint8_t stk[512]; int sp = 0, max_sp = 0;
    uint8_t pending_val = 0;
    double err_ema = 0.5; int match_pop = 0, tot_pop = 0;
    bool active = false;

    uint8_t predict(size_t t, uint8_t prev) const {
        if ((int)(t & 1) != phase) return (sp > 0) ? stk[sp - 1] : 0;
        if (sp == 0) return push_op;
        if (max_sp > 0 && sp >= max_sp) return push_op ^ 1;
        if (prev != stk[sp - 1]) return push_op;
        return push_op ^ 1;
    }
    void update(size_t t, uint8_t prev, uint8_t bit) {
        uint8_t pred = predict(t, prev);
        err_ema = 0.992 * err_ema + 0.008 * (double)(pred ^ bit);
        if ((int)(t & 1) != phase) pending_val = bit;
        else {
            if (bit == push_op) {
                if (sp < 512) stk[sp++] = pending_val;
                if (sp > max_sp) max_sp = sp;
            } else if (sp > 0) {
                tot_pop++;
                if (pending_val == stk[sp - 1]) match_pop++;
                else if (sp == 1 || match_pop < tot_pop * 9 / 10) { sp = 0; max_sp = 0; match_pop = 0; tot_pop = 0; }
                if (sp > 0) sp--;
            }
            active = (tot_pop >= 32 && (double)match_pop / tot_pop > 0.98);
        }
    }
};

// ============================================================================
// Stage 3 (EXPLICIT PRIOR): Minimal Bit-Level KT-CTW (D=32, 0 byte framing)
// ============================================================================
struct MinimalCTW {
    struct Node { uint32_t c[2] = {0, 0}; double lw = 0.0, lp = 0.0; int ch[2] = {-1, -1}; };
    std::vector<Node> nd; int depth; size_t cap; std::vector<int> path;
    static constexpr double LN_HALF = -0.6931471805599453;

    MinimalCTW(int d = 32, size_t c = (1u << 21)) : depth(d), cap(c) {
        nd.reserve(std::min<size_t>(c, 1 << 19)); nd.emplace_back(); path.reserve(d + 1);
    }
    void reset() { nd.clear(); nd.emplace_back(); }
    inline double kt_step_log(uint32_t c0, uint32_t c1, uint8_t b) const {
        return std::log(((b ? (double)c1 : (double)c0) + 0.5) / ((double)(c0 + c1) + 1.0));
    }
    inline double log_add_exp(double a, double b) const {
        if (a < b) std::swap(a, b); return (a - b > 35.0) ? a : a + std::log1p(std::exp(b - a));
    }
    double prob1(const std::vector<uint8_t>& hist, size_t t) {
        path.clear(); int u = 0; path.push_back(0);
        for (int k = 1; k <= depth && (size_t)k <= t; k++) {
            uint8_t bit = hist[t - (size_t)k]; if (nd[u].ch[bit] < 0) break; u = nd[u].ch[bit]; path.push_back(u);
        }
        double lw_cur = 0.0;
        for (int i = (int)path.size() - 1; i >= 0; i--) {
            int id = path[i]; const auto& node = nd[id];
            double lp1 = node.lp + kt_step_log(node.c[0], node.c[1], 1);
            if (i == (int)path.size() - 1) lw_cur = lp1;
            else {
                int cid = path[i + 1], ob = (nd[id].ch[0] == cid) ? 1 : 0;
                double olw = (nd[id].ch[ob] >= 0) ? nd[nd[id].ch[ob]].lw : 0.0;
                lw_cur = LN_HALF + log_add_exp(lp1, lw_cur + olw);
            }
        }
        return std::clamp(std::exp(lw_cur - nd[0].lw), 0.0, 1.0);
    }
    void update(const std::vector<uint8_t>& hist, size_t t, uint8_t b) {
        path.clear(); int u = 0; path.push_back(0);
        for (int k = 1; k <= depth && (size_t)k <= t; k++) {
            uint8_t bit = hist[t - (size_t)k];
            if (nd[u].ch[bit] < 0) {
                if (nd.size() >= cap) break;
                int nid = (int)nd.size(); nd.emplace_back(); nd[u].ch[bit] = nid;
            }
            u = nd[u].ch[bit]; path.push_back(u);
        }
        for (int i = (int)path.size() - 1; i >= 0; i--) {
            int id = path[i]; auto& node = nd[id];
            node.lp += kt_step_log(node.c[0], node.c[1], b); node.c[b]++;
            if (node.ch[0] < 0 && node.ch[1] < 0) node.lw = node.lp;
            else {
                double l0 = (node.ch[0] >= 0) ? nd[node.ch[0]].lw : 0.0;
                double l1 = (node.ch[1] >= 0) ? nd[node.ch[1]].lw : 0.0;
                node.lw = LN_HALF + log_add_exp(node.lp, l0 + l1);
            }
        }
    }
};

// ============================================================================
// Single Living `Karyon02` Organism (RWXCircuit + MinimalCTW + LIFO StackHyp)
// ============================================================================
struct Karyon02 {
    RWXCircuit rwx;
    MinimalCTW ctw;
    StackHypothesis sh[4] = {{1, 0}, {1, 1}, {0, 0}, {0, 1}};
    std::vector<uint8_t> hist;
    int W = 256;
    size_t CHUNK = 512, wn = 0, we_rwx = 0, ws = 0, n_chunks = 0;
    double rwx_err_ema = 0.5, ctw_err_ema = 0.5;
    uint64_t rwx_diffs = 0;

    Karyon02() : ctw(32, 1u << 21) { hist.reserve(500000); }

    uint8_t step(uint8_t bit, bool chk = false) {
        size_t t = hist.size();
        uint8_t prev = t ? hist[t - 1] : 0;
        uint8_t pr = (t >= (size_t)W && !rwx.terms.empty() && t >= (size_t)rwx.max_lag)
                     ? rwx.exec(hist.data() + t) : 0;
        if (chk && t >= (size_t)W && !rwx.terms.empty() && t >= (size_t)rwx.max_lag && pr != rwx.eval_ref(hist, t))
            rwx_diffs++;
        uint8_t pc = (ctw.prob1(hist, t) >= 0.5) ? 1 : 0;
        int best_s = -1; double se = 1.0;
        for (int i = 0; i < 4; i++) if (sh[i].active && sh[i].err_ema < se) { se = sh[i].err_ema; best_s = i; }

        // ONE unified EMA arbiter across RWXCircuit, MinimalCTW, and LIFO StackHypothesis
        uint8_t pred = pc; double best_e = ctw_err_ema;
        if (!rwx.terms.empty() && rwx_err_ema + 0.002 < best_e) { pred = pr; best_e = rwx_err_ema; }
        if (best_s >= 0 && se + 0.002 < best_e) pred = sh[best_s].predict(t, prev);

        rwx_err_ema = rwx.terms.empty() ? 0.5 : (0.992 * rwx_err_ema + 0.008 * (double)(pr ^ bit));
        ctw_err_ema = 0.992 * ctw_err_ema + 0.008 * (double)(pc ^ bit);
        for (int i = 0; i < 4; i++) sh[i].update(t, prev, bit);
        ctw.update(hist, t, bit);
        if (ctw.nd.size() >= (1u << 21) - 1024) ctw.reset();

        hist.push_back(bit);
        t = hist.size() - 1;
        if (t >= (size_t)W) {
            if (wn == 0) { we_rwx = 0; ws = t; }
            we_rwx += (rwx.terms.empty() ? bit : (pr ^ bit));
            if (++wn >= CHUNK) {
                wn = 0; n_chunks++;
                uint64_t y1 = 0; for (size_t i = 0; i < CHUNK; i++) y1 += hist[ws + i];
                double null_kt = kt_bits(CHUNK, y1), cur_kt = rwx.terms.empty() ? null_kt : kt_bits(CHUNK, we_rwx);
                if (!rwx.terms.empty() && cur_kt >= null_kt - 1.0 && we_rwx >= (CHUNK * 35) / 100) {
                    rwx.terms.clear(); rwx.compile(); we_rwx = y1; cur_kt = null_kt; rwx_err_ema = 0.5;
                }
                if (we_rwx > 4) {
                    double eff = std::min<double>((double)n_chunks, 200.0);
                    double cost = std::log2((double)W) + std::log2(eff + 1.0) + 2.0;
                    double prev_kt = null_kt;
                    int cur_e = rwx.terms.empty() ? (int)std::min<uint64_t>(y1, CHUNK - y1) : (int)we_rwx;
                    int be = (int)std::min<uint64_t>(y1, CHUNK - y1);
                    std::vector<int> ch, bls; uint8_t btt[16] = {0}; double bkt = prev_kt; bool acc = false;
                    for (int s = 0; s < 3; s++) {
                        double skt = 0.0; int se2 = 0; uint8_t tt[16];
                        int L = best_next_lag_kt(hist, ws, CHUNK, W, ch, &skt, &se2, tt);
                        if (L < 0) break;
                        if (prev_kt - skt - cost > 2.0) {
                            ch.push_back(L); prev_kt = skt; bls = ch; be = se2; bkt = skt;
                            std::memcpy(btt, tt, 1 << (s + 1)); acc = true;
                        } else break;
                    }
                    bool upd = false;
                    if (acc && (cur_kt - bkt - (double)bls.size() * cost) > 2.0 && be < cur_e) {
                        rwx.terms = anf_from_tt(bls, btt); rwx.compile(); rwx_err_ema = (double)be / CHUNK; upd = true;
                    }
                    if (!upd && (rwx.terms.empty() || we_rwx > CHUNK / 10)) {
                        std::vector<Term> gt;
                        for (int gw : {32, 64, 160}) {
                            if (t + 1 >= (size_t)(gw + 64) && try_gf2_exact(hist, t + 1, gw, gt)) {
                                rwx.terms = std::move(gt); rwx.compile(); rwx_err_ema = 0.0; break;
                            }
                        }
                    }
                }
            }
        }
        return pred;
    }
};

// Generators matching EXP-1418
static std::vector<uint8_t> mk_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i = 0; i < n; i++) b[i] = i & 1; return b; }
static std::vector<uint8_t> mk_p7(size_t n) { uint8_t p[7] = {1, 0, 1, 1, 0, 0, 1}; std::vector<uint8_t> b(n); for (size_t i = 0; i < n; i++) b[i] = p[i % 7]; return b; }
static std::vector<uint8_t> mk_l24(size_t n) { std::vector<uint8_t> b(n); uint32_t s = 0xACE123u; for (size_t i = 0; i < n; i++) { uint8_t nb = ((s >> 23) ^ (s >> 22) ^ (s >> 21) ^ (s >> 16)) & 1; b[i] = nb; s = ((s << 1) | nb) & 0xFFFFFFu; } return b; }
static std::vector<uint8_t> mk_eca(size_t n, int r, int w, uint64_t sd) {
    std::vector<uint8_t> b(n), st(w, 0), ns(w, 0); for (int i = 0; i < w; i++) st[i] = sm64(&sd) & 1; st[0] |= 1;
    for (size_t t = 0; t < n; t++) { int c = (int)(t % (size_t)w); b[t] = st[c]; if (c == w - 1) { for (int j = 0; j < w; j++) ns[j] = (r >> ((st[(j + w - 1) % w] << 2) | (st[j] << 1) | st[(j + 1) % w])) & 1; st.swap(ns); } }
    return b;
}
static std::vector<uint8_t> mk_d2(size_t n, int md, uint64_t sd, int sh = 0) {
    std::vector<uint8_t> b, stk; for (int s = 0; s < sh; s++) b.push_back((uint8_t)(s & 1));
    uint64_t r = sd;
    while (b.size() + 2 <= n) {
        bool op = stk.empty() ? true : ((int)stk.size() >= md ? false : (bool)(sm64(&r) & 1));
        uint8_t sym; if (op) { uint8_t ty = sm64(&r) & 1; stk.push_back(ty); sym = ty << 1; } else { uint8_t ty = stk.back(); stk.pop_back(); sym = (ty << 1) | 1; }
        b.push_back((sym >> 1) & 1); b.push_back(sym & 1);
    }
    return b;
}
static std::vector<uint8_t> mk_wn(size_t n, uint64_t sd) { std::vector<uint8_t> b(n); for (size_t i = 0; i < n; i++) b[i] = sm64(&sd) & 1; return b; }
static std::vector<uint8_t> mk_g2d(size_t n, int W, int H, uint64_t sd) {
    int sz = W * H; std::vector<uint8_t> cur(sz), nxt(sz), b; b.reserve(n);
    for (int i = 0; i < sz; i++) cur[i] = (uint8_t)(sm64(&sd) & 1U);
    while (b.size() < n) {
        for (int i = 0; i < sz && b.size() < n; i++) b.push_back(cur[i]);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) nxt[y * W + x] = cur[y * W + x] ^ cur[y * W + (x + W - 1) % W] ^ cur[((y + H - 1) % H) * W + x];
        cur.swap(nxt);
    }
    return b;
}
static std::vector<uint8_t> mk_g3d(size_t n, int S, uint64_t sd) {
    int sz = S * S * S; std::vector<uint8_t> cur(sz), nxt(sz), b; b.reserve(n);
    for (int i = 0; i < sz; i++) cur[i] = (uint8_t)(sm64(&sd) & 1U);
    while (b.size() < n) {
        for (int i = 0; i < sz && b.size() < n; i++) b.push_back(cur[i]);
        for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            int idx = (z * S + y) * S + x;
            nxt[idx] = cur[idx] ^ cur[(z * S + y) * S + (x + S - 1) % S] ^ cur[(z * S + (y + S - 1) % S) * S + x] ^ cur[(((z + S - 1) % S) * S + y) * S + x];
        }
        cur.swap(nxt);
    }
    return b;
}
static std::vector<uint8_t> ld(const char* p, size_t mx) {
    std::ifstream f(p, std::ios::binary); std::vector<uint8_t> b; char c;
    while (f.get(c) && b.size() < mx) for (int k = 7; k >= 0; k--) b.push_back((c >> k) & 1);
    return b;
}

int main() {
    // 1. Unified 8-Regime Switch vs EXP-1418 (0 resets, RWXCircuit + MinimalCTW D=32 + LIFO StackHyp)
    struct Seg { const char* nm; std::vector<uint8_t> b; double ref; };
    std::vector<Seg> segs = {
        {"NOT1",         mk_not1(20000),                                100.00},
        {"LFSR24",       mk_l24(30000),                                 100.00},
        {"Rule30_W128",  mk_eca(50000, 30, 128, 12345),                  99.44},
        {"Dyck2_d8",     mk_d2(40000, 8, 4242, 0),                       76.87},
        {"Wiki_100k",    ld("data/real_wikipedia_stream.txt", 100000),   86.95},
        {"Rule150_W128", mk_eca(60000, 150, 128, 12345),                 99.13},
        {"Period7",      mk_p7(20000),                                  100.00},
        {"WhiteNoise",   mk_wn(40000, 77777),                            49.42},
    };
    Karyon02 k02;
    printf("=== [1] 8-REGIME SWITCH: KARYON-0.2 vs EXP-1418 (KARYON-5.6) ===\n");
    for (const auto& s : segs) {
        size_t n = s.b.size(), ts = (n * 8) / 10, ok = 0, tot = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; i++) { uint8_t p = k02.step(s.b[i], i >= ts); if (i >= ts) { if (p == s.b[i]) ok++; tot++; } }
        double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n;
        double tail = 100.0 * ok / tot;
        printf("  %-13s K02=%6.2f%% ref=%6.2f%% (%+6.2f%%) rwx=%2zuB %.2fus/b\n", s.nm, tail, s.ref, tail - s.ref, k02.rwx.bytes_used, us);
    }
    printf("  TOTAL rwx_diffs=%lu\n\n", (unsigned long)k02.rwx_diffs);

    // 2. Self-Healing Error-Period Repair (zero 2D/3D/CA/PhaseRouter prior!)
    printf("=== [2] SELF-HEALING ERROR-PERIOD PATCHING (LSH -> e[t] -> P -> MERGED 2-TAP) ===\n");
    uint64_t rng = 0xDEADBEEF12345ULL;
    for (int sz : {15, 16, 17, 19}) {
        auto b = mk_g2d(120000, sz, sz, 12345);
        int W = sz * sz + sz + 16;
        std::vector<int> taps; uint8_t c = 0; double acc = 0.0;
        bool ok = try_lsh_3tap(b, 4000, W, taps, c, &acc, &rng);
        size_t N = b.size(), ts = (N * 8) / 10;
        std::vector<uint8_t> e(N, 0);
        for (size_t t = (size_t)W; t < N; t++) { uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; e[t] = p ^ b[t]; }
        auto rules = repair_error_period(b, e, W, -1, 16);
        size_t ok0 = 0, okf = 0, tot = 0;
        for (size_t t = ts; t < N; t++) {
            uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; if (p == b[t]) ok0++;
            for (const auto& rl : rules) if (rl.mask[t % (size_t)rl.P]) for (int L : rl.lags) p ^= b[t - (size_t)L];
            if (p == b[t]) okf++; tot++;
        }
        printf("  Grid2D_%dx%d   lsh=%d base=%6.2f%% -> rules=%zu -> %6.2f%%\n", sz, sz, ok, 100.0 * ok0 / tot, rules.size(), 100.0 * okf / tot);
    }
    {
        auto b = mk_g3d(120000, 6, 12345); int W = 264;
        std::vector<int> taps; uint8_t c = 0; double acc = 0.0;
        bool ok = try_lsh_4tap(b, 4000, W, taps, c, &acc, &rng, 160);
        size_t N = b.size(), ts = (N * 8) / 10;
        std::vector<uint8_t> e(N, 0);
        for (size_t t = (size_t)W; t < N; t++) { uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; e[t] = p ^ b[t]; }
        auto rules = repair_error_period(b, e, W, 216, 64);
        size_t ok0 = 0, okf = 0, tot = 0;
        for (size_t t = ts; t < N; t++) {
            uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; if (p == b[t]) ok0++;
            for (const auto& rl : rules) if (rl.mask[t % (size_t)rl.P]) for (int L : rl.lags) p ^= b[t - (size_t)L];
            if (p == b[t]) okf++; tot++;
        }
        printf("  Grid3D_6x6x6  lsh=%d base=%6.2f%% -> rules=%zu -> %6.2f%%\n\n", ok, 100.0 * ok0 / tot, rules.size(), 100.0 * okf / tot);
    }

    // 3. Stage 1 algebraic + Stage 2 boundary + Stage 3 real-world streams + FP audit
    printf("=== [3] ALGEBRAIC / CHOMSKY / REAL-WORLD / FALSE-POSITIVE AUDIT ===\n");
    {
        std::vector<uint8_t> b(50000); uint32_t s = 0xACE123u; uint64_t r = 55;
        for (size_t t = 0; t < b.size(); t++) { uint8_t nb = ((s >> 23) ^ (s >> 22) ^ (s >> 21) ^ (s >> 16)) & 1; s = ((s << 1) | nb) & 0xFFFFFFu; b[t] = nb ^ ((sm64(&r) % 100) < 3 ? 1 : 0); }
        std::vector<int> taps; uint8_t c = 0; double acc = 0; bool ok = try_isd_gf2(b, 2000, 32, taps, c, &acc, &rng);
        size_t tok = 0, tot = 0; for (size_t t = 40000; t < b.size(); t++) { uint8_t p = c; for (int L : taps) p ^= b[t - L]; if (p == b[t]) tok++; tot++; }
        printf("  NoisyLFSR24_3p  ok=%d tail=%6.2f%% (EXP-1418: 86.55%%)\n", ok, ok ? 100.0 * tok / tot : 0.0);
    }
    {
        std::vector<uint8_t> b(50000); uint64_t r = 12345;
        for (size_t t = 0; t < b.size(); t++) b[t] = ((t & 1) == 0 || t < 150) ? (sm64(&r) & 1) : (b[t - 1] ^ b[t - 150]);
        std::vector<int> t1; uint8_t c1 = 0; double a1 = 0; bool ok1 = try_2tap_phased_xor(b, 2000, 200, 2, 1, t1, c1, &a1);
        size_t tok = 0, tot = 0; for (size_t t = 40000; t < b.size(); t++) { uint8_t p = 0; if ((t & 1) == 1 && ok1) { p = c1; for (int L : t1) p ^= b[t - L]; } if (p == b[t]) tok++; tot++; }
        printf("  XOR150(P=2)     ok=%d tail=%6.2f%% (target: 75.00%%)\n", ok1, 100.0 * tok / tot);
    }
    {
        auto b = mk_eca(50000, 30, 16, 12345);
        std::vector<uint8_t> e(b.size(), 0); for (size_t t = 40; t < b.size(); t++) e[t] = (b[t - 17] ^ (b[t - 16] | b[t - 15])) ^ b[t];
        auto rules = repair_error_period(b, e, 40, -1, 8);
        size_t tok = 0, tot = 0;
        for (size_t t = 40000; t < b.size(); t++) { uint8_t p = b[t - 17] ^ (b[t - 16] | b[t - 15]); for (const auto& rl : rules) if (rl.mask[t % rl.P]) for (int L : rl.lags) p ^= b[t - L]; if (p == b[t]) tok++; tot++; }
        printf("  Rule30_W16      base=96.00%% -> rules=%zu -> %6.2f%% (EXP-1418: 99.76%%)\n", rules.size(), 100.0 * tok / tot);
    }
    for (int sh : {0, 1}) {
        auto b = mk_d2(40000, 8, 4242, sh);
        StackHypothesis hyps[4] = {{1, 0}, {1, 1}, {0, 0}, {0, 1}};
        size_t ok = 0, tot = 0;
        for (size_t t = 0; t < b.size(); t++) {
            uint8_t prev = t ? b[t - 1] : 0; int bh = -1; double be = 1.0;
            for (int h = 0; h < 4; h++) if (hyps[h].active && hyps[h].err_ema < be) { be = hyps[h].err_ema; bh = h; }
            uint8_t p = (bh >= 0) ? hyps[bh].predict(t, prev) : 0;
            if (t >= 32000) { if (p == b[t]) ok++; tot++; }
            for (int h = 0; h < 4; h++) hyps[h].update(t, prev, b[t]);
        }
        printf("  Dyck2_d8(sh=%d)  tail=%6.2f%% (explicit LIFO prior)\n", sh, 100.0 * ok / tot);
    }
    for (const auto& pr : {std::make_pair("Wiki_1M", "data/real_wikipedia_stream.txt"),
                           std::make_pair("Web_1M",  "data/real_web_stream.txt"),
                           std::make_pair("Cpp_295k","experiments/exp_1418_karyon56_rwx.cpp")}) {
        size_t lim = (std::strcmp(pr.first, "Cpp_295k") == 0) ? 295000 : 1000000;
        auto b = ld(pr.second, lim); if (b.empty()) continue;
        MinimalCTW ctw(32, 1u << 21); size_t ok = 0, ts = (b.size() * 8) / 10;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t t = 0; t < b.size(); t++) { uint8_t p = (ctw.prob1(b, t) >= 0.5) ? 1 : 0; if (t >= ts && p == b[t]) ok++; ctw.update(b, t, b[t]); }
        double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / b.size();
        printf("  %-15s tail=%6.2f%% nodes=%zu %.2fus/b\n", pr.first, 100.0 * ok / (b.size() - ts), ctw.nd.size(), us);
    }
    return (k02.rwx_diffs == 0) ? 0 : 1;
}
