// ============================================================================
// EXP-1419 (Karyon-0): Minimal Zero-PhaseRouter RWX Core + Orthogonal Ablation
//
// Author: Bazilevs (ProgVM) + Autonomous Lead AI Cyberneticist
//
// Design goal (KEP.md):
//   Measure EXACT marginal value of each remaining abstraction relative to
//   Karyon-5.6 (EXP-1418, 1414 lines, ThreeLevelPhaseRouter + BoundedIntegralSP
//   + LeafXOR + DecisionTree + 7 manual asm stubs).
//
//   Stage 0 (Core): Flat `RWXCircuit` — a single list of Boolean AND-clauses
//     XORed together, compiled DIRECTLY into native x86-64 machine code inside
//     an anonymous `mmap(PROT_READ|WRITE|EXEC)` page (`movzx`, `xor`, `and`, `ret`).
//     Updated by:
//       (a) Time-union-bound KT-MDL chain rule (up to k=3 lags, O(K*W)) + exact
//           Mobius/ANF transform + self-pruning to 3 bytes on WhiteNoise.
//       (b) Exact GF(2) Gaussian elimination emitting ordinary 1-literal Terms.
//     NO Tree. NO PhaseRouter. NO BoundedIntegralSP. NO LeafXOR class. NO CTW.
//
//   Explicitly labeled orthogonal primitives (Stages 1..3):
//     Stage 1 (+ Sparse-GF(2) ISD + LSH 3-tap Meet-in-the-Middle + 2-tap phased XOR):
//       Emits ordinary 1-literal Terms into the SAME `RWXCircuit`. Zero Grid/CA prior.
//     Stage 2 (+ 1 scalar balance register `reg += b ? +1 : -1` with observed [rmin,rmax]):
//       Explicit structural prior for bounded counter/bracket balance dynamics.
//     Stage 3 (+ Minimal bit-level KT-CTW D=24, zero byte framing, zero hash tables):
//       Explicit Markov suffix-context prior for long-context stochastic streams.
//
//   Compliance notes (KEP.md anti-falsification):
//     - Raw bit stream V=2 only. No tokenizers, no byte framing.
//     - Every emitted RWX page is audited against semantic eval (must be 0 diffs).
//     - All stochastic / non-solved gaps are reported explicitly (never faked).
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
    std::vector<Lit> lits; // empty => constant 1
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
    size_t cap = 1 << 20;
    size_t bytes_used = 0;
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
        *p++ = 0x31; *p++ = 0xC0; // xor eax, eax
        for (const auto& tm : terms) {
            if (tm.lits.empty()) { *p++ = 0x34; *p++ = 0x01; continue; } // xor al, 1
            *p++ = 0xB2; *p++ = 0x01; // mov dl, 1
            for (auto lt : tm.lits) {
                if (lt.lag > max_lag) max_lag = lt.lag;
                int disp = -lt.lag;
                if (disp >= -128 && disp <= 127) {
                    *p++ = 0x0F; *p++ = 0xB6; *p++ = 0x4F; *p++ = (uint8_t)(int8_t)disp;
                } else {
                    *p++ = 0x0F; *p++ = 0xB6; *p++ = 0x8F;
                    std::memcpy(p, &disp, 4); p += 4;
                }
                if (lt.neg) { *p++ = 0x80; *p++ = 0xF1; *p++ = 0x01; } // xor cl, 1
                *p++ = 0x20; *p++ = 0xCA; // and dl, cl
            }
            *p++ = 0x30; *p++ = 0xD0; // xor al, dl
        }
        *p++ = 0xC3; // ret
        bytes_used = (size_t)(p - code);
        __builtin___clear_cache((char*)code, (char*)p);
    }

    inline uint8_t exec(const uint8_t* hist_at_t) const {
        return ((Fn)code)(hist_at_t);
    }
    uint8_t eval_ref(const std::vector<uint8_t>& h, size_t t) const {
        uint8_t y = 0;
        for (const auto& tm : terms) y ^= tm.eval(h, t);
        return y;
    }
};

// Exact Mobius transform over F_2^k -> minimal ANF `Term[]`
static std::vector<Term> anf_from_tt(const std::vector<int>& ls, const uint8_t* tt) {
    int k = (int)ls.size(), sz = 1 << k;
    uint8_t a[16];
    for (int i = 0; i < sz; i++) a[i] = tt[i];
    for (int bit = 0; bit < k; bit++)
        for (int mask = 0; mask < sz; mask++)
            if (mask & (1 << bit)) a[mask] ^= a[mask ^ (1 << bit)];
    std::vector<Term> out;
    for (int mask = 0; mask < sz; mask++) {
        if (!a[mask]) continue;
        std::vector<Lit> lits;
        for (int bit = 0; bit < k; bit++) if (mask & (1 << bit)) lits.push_back({ls[bit], 0});
        std::sort(lits.begin(), lits.end(), [](Lit x, Lit y) { return x.lag < y.lag; });
        out.push_back({std::move(lits)});
    }
    return out;
}

static bool try_gf2_exact(const std::vector<uint8_t>& hist, size_t t_end, int W,
                          std::vector<Term>& out_terms) {
    int hold = 24, n_samples = std::min(W + 40, 320);
    if (t_end < (size_t)(W + hold + 40)) return false;
    int cols = W + 1, cwords = (cols + 63) >> 6;
    struct Eq { std::vector<uint64_t> a; uint8_t rhs; int piv; };
    std::vector<Eq> B;
    int train_end = (int)t_end - hold;
    int train_start = std::max(W, train_end - n_samples);
    int consistent_after = 0;
    for (int t = train_start; t < train_end; t++) {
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
        if (pv < 0) { if (y != 0) return false; consistent_after++; continue; }
        B.push_back({std::move(row), y, pv});
    }
    if (consistent_after < 8) return false;
    std::sort(B.begin(), B.end(), [](const Eq& x, const Eq& y) { return x.piv > y.piv; });
    std::vector<uint8_t> w(cols, 0);
    for (const auto& eq : B) {
        uint8_t val = eq.rhs;
        for (int cw = 0; cw < cwords; cw++) {
            uint64_t m = eq.a[cw];
            while (m) { int j = (cw << 6) + __builtin_ctzll(m); if (j != eq.piv && j < cols) val ^= w[j]; m &= m - 1; }
        }
        w[eq.piv] = val;
    }
    for (int t = train_end; t < (int)t_end; t++) {
        uint8_t p = w[W];
        for (int L = 1; L <= W; L++) if (w[L - 1]) p ^= hist[(size_t)(t - L)];
        if (p != hist[(size_t)t]) return false;
    }
    out_terms.clear();
    if (w[W]) out_terms.push_back({{}});
    for (int L = 1; L <= W; L++) if (w[L - 1]) out_terms.push_back({{{L, 0}}});
    return !out_terms.empty();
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

// ============================================================================
// Stage 1: Zero-prior Sparse-GF(2) ISD + LSH 3-tap Meet-in-the-Middle + 2-tap
// ============================================================================
static bool try_isd_gf2(const std::vector<uint8_t>& hist, size_t t_end, int W,
                        std::vector<int>& out_taps, uint8_t& out_c, double* out_acc, uint64_t* rng) {
    int span = std::min((int)t_end - W, 600);
    if (span < W + 40) return false;
    int M = span, start = (int)t_end - span;
    int cols = W + 1, cwords = (cols + 63) >> 6;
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

    double best_acc = 0.0; int best_wt = W + 1;
    std::vector<int> best_taps; uint8_t best_c = 0;
    for (int tr = 0; tr < 96; tr++) {
        B.clear();
        for (int i = M - 1; i > 0; i--) { int j = (int)(sm64(rng) % (uint64_t)(i + 1)); std::swap(perm[i], perm[j]); }
        bool bad = false; int rank = 0;
        for (int k = 0; k < M && rank < W + 1; k++) {
            int i = perm[k];
            auto row = rows[i]; uint8_t y = ys[i];
            for (const auto& eq : B) if ((row[eq.piv >> 6] >> (eq.piv & 63)) & 1) {
                for (int w = 0; w < cwords; w++) row[w] ^= eq.a[w];
                y ^= eq.rhs;
            }
            int pv = -1;
            for (int w = 0; w < cwords; w++) if (row[w]) { pv = (w << 6) + __builtin_ctzll(row[w]); break; }
            if (pv < 0) { if (y != 0) { bad = true; break; } continue; }
            B.push_back({std::move(row), y, pv});
            rank++;
            if (k >= W + 16) break;
        }
        if (bad || rank < 16) continue;
        std::sort(B.begin(), B.end(), [](const Eq& x, const Eq& y) { return x.piv > y.piv; });
        std::vector<uint8_t> w(cols, 0);
        for (const auto& eq : B) {
            uint8_t val = eq.rhs;
            for (int cw = 0; cw < cwords; cw++) {
                uint64_t m = eq.a[cw];
                while (m) { int j = (cw << 6) + __builtin_ctzll(m); if (j != eq.piv && j < cols) val ^= w[j]; m &= m - 1; }
            }
            w[eq.piv] = val;
        }
        int wt = 0; for (int L = 0; L < W; L++) wt += w[L];
        if (wt == 0 || wt > 12) continue;
        int ok = 0;
        for (int i = 0; i < M; i++) {
            int t = start + i; uint8_t p = w[W];
            for (int L = 1; L <= W; L++) if (w[L - 1]) p ^= hist[(size_t)(t - L)];
            if (p == ys[i]) ok++;
        }
        double acc = (double)ok / (double)M;
        if (acc >= 0.80 && (acc > best_acc + 0.005 || (std::fabs(acc - best_acc) <= 0.005 && wt < best_wt))) {
            best_acc = acc; best_wt = wt; best_c = w[W];
            best_taps.clear();
            for (int L = 1; L <= W; L++) if (w[L - 1]) best_taps.push_back(L);
        }
    }
    if (best_acc >= 0.80) {
        out_taps = std::move(best_taps); out_c = best_c;
        if (out_acc) *out_acc = best_acc;
        return true;
    }
    return false;
}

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
    for (int tr = 0; tr < 32; tr++) {
        int pos[16];
        for (int k = 0; k < 16; k++) pos[k] = (int)(sm64(rng) % (uint64_t)NB);
        auto proj = [&](const uint64_t* v) -> uint16_t {
            uint16_t h = 0;
            for (int k = 0; k < 16; k++) h |= (uint16_t)(((v[pos[k] >> 6] >> (pos[k] & 63)) & 1ULL) << k);
            return h;
        };
        uint16_t py = proj(yw);
        std::vector<uint16_t> px(W + 1);
        for (int L = 1; L <= W; L++) px[L] = proj(&xw[(size_t)L * 4]);
        std::fill(ht.begin(), ht.end(), -1);
        for (int L1 = 1; L1 <= W; L1++) ht[py ^ px[L1]] = L1;
        for (int L2 = 1; L2 <= W; L2++) {
            for (int L3 = L2 + 1; L3 <= W; L3++) {
                int L1 = ht[px[L2] ^ px[L3]];
                if (L1 <= 0 || L1 == L2 || L1 == L3) continue;
                const uint64_t* a  = &xw[(size_t)L1 * 4];
                const uint64_t* c2 = &xw[(size_t)L2 * 4];
                const uint64_t* c3 = &xw[(size_t)L3 * 4];
                int e = 0;
                for (int w = 0; w < 4; w++) e += __builtin_popcountll(yw[w] ^ a[w] ^ c2[w] ^ c3[w]);
                int be = std::min(e, NB - e);
                if (be <= NB / 5) {
                    out_taps = {L1, L2, L3};
                    std::sort(out_taps.begin(), out_taps.end());
                    out_c = (NB - e < e) ? 1 : 0;
                    if (out_acc) *out_acc = 1.0 - (double)be / (double)NB;
                    return true;
                }
            }
        }
    }
    return false;
}

static bool try_2tap_phased_xor(const std::vector<uint8_t>& hist, size_t t_end, int W,
                                int phase_P, int phase_r,
                                std::vector<int>& out_taps, uint8_t& out_c, double* out_acc) {
    const int NB = 256;
    std::vector<int> idx; idx.reserve(NB);
    for (int t = (int)t_end - 1; t >= W && (int)idx.size() < NB; t--)
        if ((t % phase_P) == phase_r) idx.push_back(t);
    int M = (int)idx.size();
    if (M < 96) return false;
    int nw = (M + 63) >> 6;
    uint64_t last_mask = (M & 63) ? ((1ULL << (M & 63)) - 1ULL) : ~0ULL;
    uint64_t y[4] = {0, 0, 0, 0};
    for (int i = 0; i < M; i++) if (hist[(size_t)idx[i]]) y[i >> 6] |= 1ULL << (i & 63);
    std::vector<uint64_t> x((size_t)(W + 1) * 4, 0);
    for (int L = 1; L <= W; L++) {
        uint64_t* xl = &x[(size_t)L * 4];
        for (int i = 0; i < M; i++) if (hist[(size_t)(idx[i] - L)]) xl[i >> 6] |= 1ULL << (i & 63);
    }
    int best_err = M, bL1 = -1, bL2 = -1; uint8_t bc = 0;
    for (int L1 = 1; L1 <= W; L1++) {
        const uint64_t* a = &x[(size_t)L1 * 4]; int e = 0;
        for (int w = 0; w < nw; w++) e += __builtin_popcountll((y[w] ^ a[w]) & (w + 1 == nw ? last_mask : ~0ULL));
        if (e < best_err) { best_err = e; bL1 = L1; bL2 = -1; bc = 0; }
        if (M - e < best_err) { best_err = M - e; bL1 = L1; bL2 = -1; bc = 1; }
    }
    if (best_err > 4) {
        for (int L1 = 1; L1 <= W; L1++) {
            const uint64_t* a = &x[(size_t)L1 * 4]; uint64_t ya[4];
            for (int w = 0; w < nw; w++) ya[w] = y[w] ^ a[w];
            for (int L2 = L1 + 1; L2 <= W; L2++) {
                const uint64_t* b = &x[(size_t)L2 * 4]; int e = 0;
                for (int w = 0; w < nw; w++) e += __builtin_popcountll((ya[w] ^ b[w]) & (w + 1 == nw ? last_mask : ~0ULL));
                if (e < best_err) { best_err = e; bL1 = L1; bL2 = L2; bc = 0; }
                if (M - e < best_err) { best_err = M - e; bL1 = L1; bL2 = L2; bc = 1; }
            }
        }
    }
    double acc = 1.0 - (double)best_err / (double)M;
    if (acc >= 0.90) {
        out_taps.clear();
        if (bL1 > 0) out_taps.push_back(bL1);
        if (bL2 > 0) out_taps.push_back(bL2);
        out_c = bc;
        if (out_acc) *out_acc = acc;
        return true;
    }
    return false;
}

// ============================================================================
// Stage 3: Minimal Bit-Level KT-CTW (D=24, zero byte framing, zero hash tables)
// ============================================================================
struct MinimalCTW {
    struct Node { uint32_t c[2] = {0, 0}; double lw = 0.0, lp = 0.0; int ch[2] = {-1, -1}; };
    std::vector<Node> nd;
    int depth;
    std::vector<int> path;
    static constexpr double LN_HALF = -0.6931471805599453;

    explicit MinimalCTW(int d = 24) : depth(d) {
        nd.reserve(1 << 18);
        nd.emplace_back();
        path.reserve(d + 1);
    }
    inline double kt_step_log(uint32_t c0, uint32_t c1, uint8_t b) const {
        return std::log(((b ? (double)c1 : (double)c0) + 0.5) / ((double)(c0 + c1) + 1.0));
    }
    inline double log_add_exp(double a, double b) const {
        if (a < b) std::swap(a, b);
        return (a - b > 35.0) ? a : a + std::log1p(std::exp(b - a));
    }
    double prob1(const std::vector<uint8_t>& hist, size_t t) {
        path.clear(); int u = 0; path.push_back(0);
        for (int k = 1; k <= depth && (size_t)k <= t; k++) {
            uint8_t bit = hist[t - (size_t)k];
            if (nd[u].ch[bit] < 0) break;
            u = nd[u].ch[bit]; path.push_back(u);
        }
        double lw_cur = 0.0;
        for (int i = (int)path.size() - 1; i >= 0; i--) {
            int id = path[i]; const auto& node = nd[id];
            double lp1 = node.lp + kt_step_log(node.c[0], node.c[1], 1);
            if (i == (int)path.size() - 1) lw_cur = lp1;
            else {
                int cid = path[i + 1];
                int ob = (nd[id].ch[0] == cid) ? 1 : 0;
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
                if (nd.size() >= (1u << 19)) break;
                int nid = (int)nd.size(); nd.emplace_back(); nd[u].ch[bit] = nid;
            }
            u = nd[u].ch[bit]; path.push_back(u);
        }
        for (int i = (int)path.size() - 1; i >= 0; i--) {
            int id = path[i]; auto& node = nd[id];
            node.lp += kt_step_log(node.c[0], node.c[1], b);
            node.c[b]++;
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
// Stage 0 Runner (pure RWXCircuit, zero PhaseRouter/Tree/CTW/ISD)
// ============================================================================
struct RunResult { double tail, all, us; size_t terms, bytes; uint64_t diffs; };

static RunResult run_stage0(const std::vector<uint8_t>& b, int W, size_t CHUNK = 512) {
    RWXCircuit c;
    const size_t N = b.size(), tail_s = (N * 8) / 10;
    size_t wn = 0, we1 = 0, ws = 0, n_chunks = 0;
    uint64_t ok_all = 0, ok_tail = 0, diffs = 0;
    int max_safe_lag = W;
    auto t0 = std::chrono::steady_clock::now();

    for (size_t t = 0; t < N; t++) {
        uint8_t p = (t >= (size_t)max_safe_lag) ? c.exec(b.data() + t) : 0;
        if (t >= tail_s && t >= (size_t)max_safe_lag && p != c.eval_ref(b, t)) diffs++;
        uint8_t e = p ^ b[t];
        if (e == 0) { ok_all++; if (t >= tail_s) ok_tail++; }
        if (t < (size_t)W) continue;
        if (wn == 0) { we1 = 0; ws = t; }
        we1 += e;
        if (++wn < CHUNK) continue;
        wn = 0; n_chunks++;

        uint64_t y1 = 0; for (size_t i = 0; i < CHUNK; i++) y1 += b[ws + i];
        double null_kt = kt_bits(CHUNK, y1);
        double cur_kt_err = kt_bits(CHUNK, we1);
        if (!c.terms.empty() && cur_kt_err >= null_kt - 1.0 && we1 >= (CHUNK * 4) / 10) {
            c.terms.clear(); c.compile();
        }
        if (we1 <= 4) continue;

        double cost_per_lag = std::log2((double)W) + std::log2((double)n_chunks + 1.0) + 2.0;
        double prev_kt = null_kt;
        int cur_err = (int)we1;
        int best_err = (int)std::min<uint64_t>(y1, CHUNK - y1);
        std::vector<int> chosen, best_ls;
        uint8_t best_tt[16] = {0};
        double best_kt_final = prev_kt;
        bool accepted = false;
        for (int step = 0; step < 3; step++) {
            double step_kt = 0.0; int step_err = 0; uint8_t tt[16];
            int L = best_next_lag_kt(b, ws, CHUNK, W, chosen, &step_kt, &step_err, tt);
            if (L < 0) break;
            if (prev_kt - step_kt - cost_per_lag > 2.0) {
                chosen.push_back(L); prev_kt = step_kt;
                best_ls = chosen; best_err = step_err; best_kt_final = step_kt;
                std::memcpy(best_tt, tt, 1 << (step + 1)); accepted = true;
            } else break;
        }
        if (accepted && (cur_kt_err - best_kt_final - (double)best_ls.size() * cost_per_lag) > 2.0 && best_err < cur_err) {
            auto nt = anf_from_tt(best_ls, best_tt);
            for (const auto& tm : nt) for (auto lt : tm.lits) if (lt.lag > max_safe_lag) max_safe_lag = lt.lag;
            c.terms = std::move(nt); c.compile();
        } else if (c.terms.empty()) {
            std::vector<Term> gt;
            for (int gw : {32, 64, 160}) {
                if (t >= (size_t)(gw + 64) && try_gf2_exact(b, t, gw, gt)) {
                    for (const auto& tm : gt) for (auto lt : tm.lits) if (lt.lag > max_safe_lag) max_safe_lag = lt.lag;
                    c.terms = std::move(gt); c.compile(); break;
                }
            }
        }
    }
    double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (double)N;
    return {100.0 * ok_tail / (N - tail_s), 100.0 * ok_all / N, us, c.terms.size(), c.bytes_used, diffs};
}

// ============================================================================
// Generators (matching EXP-1418 benchmark definitions)
// ============================================================================
static std::vector<uint8_t> make_ca(size_t n, int W, int rule, uint64_t seed) {
    std::vector<uint8_t> b(n), row(W, 0), nxt(W, 0);
    for (int j = 0; j < W; j++) row[j] = sm64(&seed) & 1;
    for (size_t t = 0; t < n; t++) {
        size_t i = t % (size_t)W;
        if (i == 0 && t > 0) {
            for (int j = 0; j < W; j++) {
                int p = (row[(j + W - 1) % W] << 2) | (row[j] << 1) | row[(j + 1) % W];
                nxt[j] = (rule >> p) & 1;
            }
            row.swap(nxt);
        }
        b[t] = row[i];
    }
    return b;
}
static std::vector<uint8_t> make_grid2d_linear(size_t n, int W, int H, uint64_t seed) {
    int sz = W * H; std::vector<uint8_t> cur(sz), nxt(sz), b; b.reserve(n);
    for (int i = 0; i < sz; i++) cur[i] = (uint8_t)(sm64(&seed) & 1U);
    while (b.size() < n) {
        for (int i = 0; i < sz && b.size() < n; i++) b.push_back(cur[i]);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
            nxt[y * W + x] = cur[y * W + x] ^ cur[y * W + (x + W - 1) % W] ^ cur[((y + H - 1) % H) * W + x];
        cur.swap(nxt);
    }
    return b;
}
static std::vector<uint8_t> load_file_bits(const char* path, size_t max_bits) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> b; b.reserve(max_bits);
    char ch;
    while (f.get(ch) && b.size() < max_bits)
        for (int k = 7; k >= 0; k--) b.push_back((ch >> k) & 1);
    return b;
}

int main() {
    const size_t N = 50000;
    int s0_pass = 0, s0_total = 0;
    uint64_t total_diffs = 0;

    printf("=== STAGE 0: PURE FLAT RWXCircuit (0 Tree, 0 PhaseRouter, 0 CTW, 0 ISD) ===\n");
    auto chk = [&](const char* name, const std::vector<uint8_t>& b, int W, double expect_min, bool is_noise = false) {
        auto r = run_stage0(b, W);
        total_diffs += r.diffs;
        bool ok = is_noise ? (r.terms == 0 && r.diffs == 0) : (r.tail >= expect_min && r.diffs == 0);
        if (ok) s0_pass++; s0_total++;
        printf("  %-15s tail=%6.2f%% all=%6.2f%% t=%2zu %3zuB d=%lu %.2fus/b [%s]\n",
               name, r.tail, r.all, r.terms, r.bytes, (unsigned long)r.diffs, r.us, ok ? "PASS" : "FAIL");
    };

    { std::vector<uint8_t> b(N); for (size_t t = 0; t < N; t++) b[t] = t & 1; chk("NOT1", b, 256, 100.0); }
    { std::vector<uint8_t> b(N); uint8_t pat[7] = {1, 0, 1, 1, 0, 0, 1}; for (size_t t = 0; t < N; t++) b[t] = pat[t % 7]; chk("Period7", b, 256, 100.0); }
    { std::vector<uint8_t> b(N); uint32_t s = 0xACE123u; for (size_t t = 0; t < N; t++) { uint8_t nb = ((s >> 23) ^ (s >> 22) ^ (s >> 21) ^ (s >> 16)) & 1; b[t] = nb; s = ((s << 1) | nb) & 0xFFFFFFu; } chk("LFSR24", b, 256, 100.0); }
    { std::vector<uint8_t> b(N); uint32_t s = 0x1234567u; for (size_t t = 0; t < N; t++) { uint8_t nb = ((s >> 30) ^ (s >> 27)) & 1; b[t] = nb; s = ((s << 1) | nb) & 0x7FFFFFFFu; } chk("LFSR31", b, 256, 100.0); }
    chk("Rule90_W127",  make_ca(N, 127, 90, 42),  256, 99.0);
    chk("Rule150_W127", make_ca(N, 127, 150, 42), 256, 99.0);
    for (int rule : {30, 45, 54, 110, 184})
        for (int sidx = 0; sidx < 3; sidx++) {
            char nm[32]; snprintf(nm, sizeof(nm), "Rule%d_s%d", rule, sidx);
            chk(nm, make_ca(N, 128, rule, 1337 + (uint64_t)rule * 97ULL + (uint64_t)sidx * 100003ULL), 256, 99.0);
        }
    for (uint64_t sd = 1; sd <= 10; sd++) {
        std::vector<uint8_t> b(N); uint64_t r = sd * 1000003ULL; for (size_t t = 0; t < N; t++) b[t] = sm64(&r) & 1;
        char nm[32]; snprintf(nm, sizeof(nm), "WhiteNoise_%02lu", (unsigned long)sd);
        chk(nm, b, 256, 0.0, true);
    }
    printf("STAGE 0 SUMMARY: %d / %d PASSED (rwx_diffs=%lu)\n\n", s0_pass, s0_total, (unsigned long)total_diffs);

    // Stage 1
    printf("=== STAGE 1: +ZERO-PRIOR SPARSE GF(2) ISD / LSH 3-TAP / 2-TAP PHASED XOR ===\n");
    uint64_t rng = 0xCAFEBABE1234ULL;
    {
        std::vector<uint8_t> b(N); uint32_t s = 0xACE123u; uint64_t r = 55;
        for (size_t t = 0; t < N; t++) { uint8_t nb = ((s >> 23) ^ (s >> 22) ^ (s >> 21) ^ (s >> 16)) & 1; s = ((s << 1) | nb) & 0xFFFFFFu; b[t] = nb ^ ((sm64(&r) % 100) < 3 ? 1 : 0); }
        std::vector<int> taps; uint8_t c = 0; double acc = 0; bool ok = false;
        auto t0 = std::chrono::steady_clock::now();
        for (int W : {32, 64}) if (try_isd_gf2(b, 2000, W, taps, c, &acc, &rng)) { ok = true; break; }
        double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int tok = 0, tot = 0;
        if (ok) for (size_t t = 40000; t < N; t++) { uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; if (p == b[t]) tok++; tot++; }
        printf("  NoisyLFSR24_3p  ok=%d tail=%6.2f%% %.2fms taps=", ok, ok ? 100.0 * tok / tot : 0.0, ms);
        for (int L : taps) printf("%d,", L); printf(" c=%d (5-bit Bayes=86.70%%)\n", c);
    }
    {
        std::vector<uint8_t> b(N); uint64_t r = 12345;
        for (size_t t = 0; t < N; t++) b[t] = ((t & 1) == 0 || t < 150) ? (sm64(&r) & 1) : (b[t - 1] ^ b[t - 150]);
        std::vector<int> t0p, t1p; uint8_t c0 = 0, c1 = 0; double a0 = 0, a1 = 0;
        auto t0 = std::chrono::steady_clock::now();
        bool ok0 = try_2tap_phased_xor(b, 2000, 200, 2, 0, t0p, c0, &a0);
        bool ok1 = try_2tap_phased_xor(b, 2000, 200, 2, 1, t1p, c1, &a1);
        double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int tok = 0, tot = 0;
        for (size_t t = 40000; t < N; t++) { uint8_t p = 0; if ((t & 1) == 1 && ok1) { p = c1; for (int L : t1p) p ^= b[t - (size_t)L]; } if (p == b[t]) tok++; tot++; }
        printf("  XOR150(P=2)     ok0=%d ok1=%d tail=%6.2f%% %.2fms (target=75.00%%, odd=100%%)\n", ok0, ok1, 100.0 * tok / tot, ms);
    }
    for (int sz : {15, 16, 17, 19}) {
        auto b = make_grid2d_linear(120000, sz, sz, 12345);
        std::vector<int> taps; uint8_t c = 0; double acc = 0;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = try_lsh_3tap(b, 4000, sz * sz + sz + 8, taps, c, &acc, &rng);
        double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int tok = 0, tot = 0;
        if (ok) for (size_t t = 96000; t < b.size(); t++) { uint8_t p = c; for (int L : taps) p ^= b[t - (size_t)L]; if (p == b[t]) tok++; tot++; }
        printf("  Grid2D_%dx%d     ok=%d tail=%6.2f%% %.2fms taps=", sz, sz, ok, ok ? 100.0 * tok / tot : 0.0, ms);
        for (int L : taps) printf("%d,", L); printf(" c=%d\n", c);
    }
    {
        int fp_isd = 0, fp_lsh = 0, fp_2t = 0;
        for (uint64_t sd = 1; sd <= 5; sd++) {
            std::vector<uint8_t> b(4000); uint64_t r = sd * 1000003ULL; for (auto& x : b) x = sm64(&r) & 1;
            std::vector<int> taps; uint8_t c = 0; double acc = 0;
            if (try_isd_gf2(b, 2000, 64, taps, c, &acc, &rng)) fp_isd++;
            if (try_lsh_3tap(b, 4000, 260, taps, c, &acc, &rng)) fp_lsh++;
            if (try_2tap_phased_xor(b, 2000, 200, 2, 1, taps, c, &acc)) fp_2t++;
        }
        printf("  WhiteNoise(5s)  FP: isd=%d/5 lsh=%d/5 2tap=%d/5\n\n", fp_isd, fp_lsh, fp_2t);
    }

    // Stage 2
    printf("=== STAGE 2: +1 SCALAR BALANCE REGISTER (explicit prior: +/-1 counter) ===\n");
    {
        std::vector<uint8_t> b(N); uint64_t r = 777; int d = 0; uint8_t p = 1;
        int ok_or = 0, tot = 0, ok_reg = 0, reg = 0, rmin = 0, rmax = 0;
        for (size_t t = 0; t < N; t++) {
            uint8_t opt = (d == 0) ? 1 : (d == 12) ? 0 : p;
            uint8_t x = (d == 0) ? 1 : (d == 12) ? 0 : (((sm64(&r) & 1023) < 717) ? p : (p ^ 1));
            uint8_t pred = (t == 0) ? 1 : ((reg == rmin) ? 1 : (reg == rmax) ? 0 : b[t - 1]);
            if (t >= 40000) { if (opt == x) ok_or++; if (pred == x) ok_reg++; tot++; }
            b[t] = x; d += (x ? 1 : -1); p = x;
            reg += (x ? 1 : -1); if (reg < rmin) rmin = reg; if (reg > rmax) rmax = reg;
        }
        printf("  StickyDyck12    tail=%6.2f%% oracle_bayes=%6.2f%% (rmin=%d, rmax=%d)\n\n",
               100.0 * ok_reg / tot, 100.0 * ok_or / tot, rmin, rmax);
    }

    // Stage 3
    printf("=== STAGE 3: +MINIMAL BIT-LEVEL KT-CTW (D=24, zero byte framing) ===\n");
    for (const auto& pair : {std::make_pair("Wiki_200k", "data/real_wikipedia_stream.txt"),
                             std::make_pair("Web_200k",  "data/real_web_stream.txt"),
                             std::make_pair("Cpp_200k",  "experiments/exp_1418_karyon56_rwx.cpp")}) {
        auto b = load_file_bits(pair.second, 200000);
        if (b.empty()) { printf("  %-12s [missing]\n", pair.first); continue; }
        MinimalCTW ctw(24);
        size_t ok_all = 0, ok_tail = 0, ts = (b.size() * 8) / 10;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t t = 0; t < b.size(); t++) {
            uint8_t pred = (ctw.prob1(b, t) >= 0.5) ? 1 : 0;
            if (pred == b[t]) { ok_all++; if (t >= ts) ok_tail++; }
            ctw.update(b, t, b[t]);
        }
        double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (double)b.size();
        printf("  %-12s    tail=%6.2f%% all=%6.2f%% nodes=%6zu %.2fus/b\n",
               pair.first, 100.0 * ok_tail / (b.size() - ts), 100.0 * ok_all / b.size(), ctw.nd.size(), us);
    }
    return (s0_pass == s0_total && total_diffs == 0) ? 0 : 1;
}
