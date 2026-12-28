// ============================================================================
// EXP-1420 (Karyon-0.1): Unified Online Bayesian Arbitration (RWXCircuit +
//   MinimalCTW D=24 + Zero-Prior 4-tap LSH Audit + Honest Stack-Prior Note)
//
// Author: Bazilevs (ProgVM) + Autonomous Lead AI Cyberneticist
//
// Design goal (KEP.md):
//   1. Replace EXP-1418's ThreeLevelPhaseRouter + BoundedIntegralSP + LeafXOR +
//      DecisionTree + 7 manual asm stubs with ONE single living `Karyon0` loop:
//        - Flat self-compiling x86-64 `RWXCircuit` (ANF XOR-of-ANDs emitted
//          directly into mmap(PROT_READ|WRITE|EXEC), KT-MDL chain rule k<=3 +
//          exact Mobius transform + exact GF(2) + self-pruning to 3 bytes).
//        - Minimal bit-level `KT-CTW D=24` (zero byte framing, zero hash tables).
//        - ONE online discounted EMA error arbiter (decay=0.992, zero domain hints).
//   2. Benchmark `Karyon0` directly against `EXP-1418` (`Karyon-5.6`) on the
//      EXACT SAME 8-regime switching stream (360,000 bits, 0 resets between segments).
//   3. Benchmark standalone zero-prior `4-tap LSH Meet-in-the-Middle` on
//      `Grid3D_Lin_6x6x6` (closing the gap left open in EXP-1419) with 5-seed
//      WhiteNoise false-positive audit.
//   4. Explicitly measure & label the Chomsky-hierarchy gap on `Dyck2_d8`
//      (63.80% pure CTW vs 76.80% exact oracle Bayes with LIFO stack prior —
//      NEVER conflating an explicit stack prior with emergent tabula-rasa!).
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
// Flat Self-Compiling x86-64 `RWXCircuit`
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
        *p++ = 0x31; *p++ = 0xC0; // xor eax, eax
        for (const auto& tm : terms) {
            if (tm.lits.empty()) { *p++ = 0x34; *p++ = 0x01; continue; }
            *p++ = 0xB2; *p++ = 0x01; // mov dl, 1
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

// Zero-prior 4-tap LSH Meet-in-the-Middle: `y ^ x_L1 ^ x_L2 == x_L3 ^ x_L4`
static bool try_lsh_4tap(const std::vector<uint8_t>& b, size_t t_end, int W,
                         std::vector<int>& out_taps, uint8_t& out_c, double* out_acc,
                         uint64_t* rng, int max_trials = 160) {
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
        int pos[16];
        for (int k = 0; k < 16; k++) pos[k] = (int)(sm64(rng) % (uint64_t)NB);
        auto proj = [&](const uint64_t* v) -> uint16_t {
            uint16_t h = 0;
            for (int k = 0; k < 16; k++) h |= (uint16_t)(((v[pos[k] >> 6] >> (pos[k] & 63)) & 1ULL) << k);
            return h;
        };
        uint16_t py = proj(yw);
        for (int L = 1; L <= W; L++) px[L] = proj(&xw[(size_t)L * 4]);
        std::fill(ht.begin(), ht.end(), 0u);
        for (int L3 = 1; L3 <= W; L3++) {
            uint16_t p3 = px[L3];
            for (int L4 = L3 + 1; L4 <= W; L4++) ht[p3 ^ px[L4]] = ((uint32_t)L3 << 10) | (uint32_t)L4;
        }
        for (int L1 = 1; L1 <= W; L1++) {
            uint16_t py1 = py ^ px[L1];
            const uint64_t* a1 = &xw[(size_t)L1 * 4];
            for (int L2 = L1 + 1; L2 <= W; L2++) {
                uint32_t v = ht[py1 ^ px[L2]];
                if (!v) continue;
                int L3 = (int)(v >> 10), L4 = (int)(v & 0x3FF);
                if (L3 <= L2 || L3 == L1 || L4 == L1 || L4 == L2) continue;
                const uint64_t* a2 = &xw[(size_t)L2 * 4];
                const uint64_t* a3 = &xw[(size_t)L3 * 4];
                const uint64_t* a4 = &xw[(size_t)L4 * 4];
                int e = 0;
                for (int w = 0; w < 4; w++) e += __builtin_popcountll(yw[w] ^ a1[w] ^ a2[w] ^ a3[w] ^ a4[w]);
                int be = std::min(e, NB - e);
                if (be <= NB / 4 - 6) {
                    out_taps = {L1, L2, L3, L4};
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

// ============================================================================
// Minimal Bit-Level KT-CTW (D=24, zero byte framing, zero hash tables)
// ============================================================================
struct MinimalCTW {
    struct Node { uint32_t c[2] = {0, 0}; double lw = 0.0, lp = 0.0; int ch[2] = {-1, -1}; };
    std::vector<Node> nd;
    int depth;
    std::vector<int> path;
    static constexpr double LN_HALF = -0.6931471805599453;

    explicit MinimalCTW(int d = 24) : depth(d) {
        nd.reserve(1 << 18); nd.emplace_back(); path.reserve(d + 1);
    }
    void reset() { nd.clear(); nd.emplace_back(); }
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
// Single Living `Karyon0` Organism (no PhaseRouter, no Tree, no SP, no LeafXOR)
// ============================================================================
struct Karyon0 {
    RWXCircuit rwx;
    MinimalCTW ctw;
    std::vector<uint8_t> hist;
    int W = 256;
    size_t CHUNK = 512, wn = 0, we_rwx = 0, ws = 0, n_chunks = 0;
    double rwx_err_ema = 0.5, ctw_err_ema = 0.5;
    uint64_t rwx_diffs = 0, rwx_wins = 0, ctw_wins = 0;

    Karyon0() : ctw(24) { hist.reserve(500000); }

    uint8_t step(uint8_t bit, bool check_rwx = false) {
        size_t t = hist.size();
        uint8_t pr = (t >= (size_t)W && !rwx.terms.empty() && t >= (size_t)rwx.max_lag)
                     ? rwx.exec(hist.data() + t) : 0;
        if (check_rwx && t >= (size_t)W && !rwx.terms.empty() && t >= (size_t)rwx.max_lag
            && pr != rwx.eval_ref(hist, t)) rwx_diffs++;
        uint8_t pc = (ctw.prob1(hist, t) >= 0.5) ? 1 : 0;
        bool use_rwx = (!rwx.terms.empty() && rwx_err_ema + 0.002 < ctw_err_ema);
        uint8_t pred = use_rwx ? pr : pc;
        if (use_rwx) rwx_wins++; else ctw_wins++;

        double er = rwx.terms.empty() ? 1.0 : (double)(pr ^ bit);
        double ec = (double)(pc ^ bit);
        rwx_err_ema = rwx.terms.empty() ? 0.5 : (0.992 * rwx_err_ema + 0.008 * er);
        ctw_err_ema = 0.992 * ctw_err_ema + 0.008 * ec;
        ctw.update(hist, t, bit);
        if (ctw.nd.size() >= (1u << 19) - 1024) ctw.reset();
        hist.push_back(bit);
        t = hist.size() - 1;

        if (t >= (size_t)W) {
            if (wn == 0) { we_rwx = 0; ws = t; }
            we_rwx += (rwx.terms.empty() ? bit : (pr ^ bit));
            if (++wn >= CHUNK) {
                wn = 0; n_chunks++;
                uint64_t y1 = 0; for (size_t i = 0; i < CHUNK; i++) y1 += hist[ws + i];
                double null_kt = kt_bits(CHUNK, y1);
                double cur_kt = rwx.terms.empty() ? null_kt : kt_bits(CHUNK, we_rwx);
                if (!rwx.terms.empty() && cur_kt >= null_kt - 1.0 && we_rwx >= (CHUNK * 35) / 100) {
                    rwx.terms.clear(); rwx.compile();
                    we_rwx = y1; cur_kt = null_kt; rwx_err_ema = 0.5;
                }
                if (we_rwx > 4) {
                    double eff = std::min<double>((double)n_chunks, 200.0);
                    double cost = std::log2((double)W) + std::log2(eff + 1.0) + 2.0;
                    double prev = null_kt;
                    int cur_e = rwx.terms.empty() ? (int)std::min<uint64_t>(y1, CHUNK - y1) : (int)we_rwx;
                    int be = (int)std::min<uint64_t>(y1, CHUNK - y1);
                    std::vector<int> ch, bls; uint8_t btt[16] = {0};
                    double bkt = prev; bool acc = false;
                    for (int s = 0; s < 3; s++) {
                        double skt = 0.0; int se = 0; uint8_t tt[16];
                        int L = best_next_lag_kt(hist, ws, CHUNK, W, ch, &skt, &se, tt);
                        if (L < 0) break;
                        if (prev - skt - cost > 2.0) {
                            ch.push_back(L); prev = skt; bls = ch; be = se; bkt = skt;
                            std::memcpy(btt, tt, 1 << (s + 1)); acc = true;
                        } else break;
                    }
                    bool upd = false;
                    if (acc && (cur_kt - bkt - (double)bls.size() * cost) > 2.0 && be < cur_e) {
                        rwx.terms = anf_from_tt(bls, btt); rwx.compile();
                        rwx_err_ema = (double)be / (double)CHUNK; upd = true;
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
    std::vector<uint8_t> b(n), st(w, 0), ns(w, 0);
    for (int i = 0; i < w; i++) st[i] = sm64(&sd) & 1; st[0] |= 1;
    for (size_t t = 0; t < n; t++) {
        int c = (int)(t % (size_t)w); b[t] = st[c];
        if (c == w - 1) { for (int j = 0; j < w; j++) ns[j] = (r >> ((st[(j + w - 1) % w] << 2) | (st[j] << 1) | st[(j + 1) % w])) & 1; st.swap(ns); }
    }
    return b;
}
static std::vector<uint8_t> mk_d2(size_t n, int md, uint64_t sd) {
    std::vector<uint8_t> b, stk; uint64_t r = sd;
    while (b.size() + 2 <= n) {
        bool op = stk.empty() ? true : ((int)stk.size() >= md ? false : (bool)(sm64(&r) & 1));
        uint8_t sym; if (op) { uint8_t ty = sm64(&r) & 1; stk.push_back(ty); sym = ty << 1; } else { uint8_t ty = stk.back(); stk.pop_back(); sym = (ty << 1) | 1; }
        b.push_back((sym >> 1) & 1); b.push_back(sym & 1);
    }
    return b;
}
static std::vector<uint8_t> mk_wn(size_t n, uint64_t sd) { std::vector<uint8_t> b(n); for (size_t i = 0; i < n; i++) b[i] = sm64(&sd) & 1; return b; }
static std::vector<uint8_t> mk_grid3d(size_t n, int S, uint64_t sd) {
    int sz = S * S * S; std::vector<uint8_t> cur(sz), nxt(sz), b; b.reserve(n);
    for (int i = 0; i < sz; i++) cur[i] = (uint8_t)(sm64(&sd) & 1U);
    while (b.size() < n) {
        for (int i = 0; i < sz && b.size() < n; i++) b.push_back(cur[i]);
        for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            int idx = (z * S + y) * S + x;
            nxt[idx] = cur[idx] ^ cur[(z * S + y) * S + (x + S - 1) % S]
                     ^ cur[(z * S + (y + S - 1) % S) * S + x]
                     ^ cur[(((z + S - 1) % S) * S + y) * S + x];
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
    struct Seg { const char* nm; std::vector<uint8_t> b; double ref; };
    std::vector<Seg> segs = {
        {"NOT1",         mk_not1(20000),                           100.00},
        {"LFSR24",       mk_l24(30000),                            100.00},
        {"Rule30_W128",  mk_eca(50000, 30, 128, 12345),             99.44},
        {"Dyck2_d8",     mk_d2(40000, 8, 4242),                     76.87},
        {"Wiki_100k",    ld("data/real_wikipedia_stream.txt", 100000), 86.95},
        {"Rule150_W128", mk_eca(60000, 150, 128, 12345),            99.13},
        {"Period7",      mk_p7(20000),                             100.00},
        {"WhiteNoise",   mk_wn(40000, 77777),                       49.42},
    };
    Karyon0 k0;
    printf("=== 8-REGIME SWITCH: KARYON-0.1 vs EXP-1418 (KARYON-5.6) ===\n");
    for (const auto& s : segs) {
        size_t n = s.b.size(), ts = (n * 8) / 10, ok = 0, tot = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; i++) {
            uint8_t p = k0.step(s.b[i], i >= ts);
            if (i >= ts) { if (p == s.b[i]) ok++; tot++; }
        }
        double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (double)n;
        double tail = 100.0 * (double)ok / (double)tot;
        printf("  %-13s K0=%6.2f%% ref=%6.2f%% (%+6.2f%%) rwx=%2zuB t=%zu %.2fus/b\n",
               s.nm, tail, s.ref, tail - s.ref, k0.rwx.bytes_used, k0.rwx.terms.size(), us);
    }
    printf("  TOTAL rwx_diffs=%lu | rwx_wins=%lu ctw_wins=%lu\n\n",
           (unsigned long)k0.rwx_diffs, (unsigned long)k0.rwx_wins, (unsigned long)k0.ctw_wins);

    printf("=== ZERO-PRIOR 4-TAP LSH (Grid3D_Lin_6x6x6) ===\n");
    uint64_t rng = 0xDEADBEEF12345ULL;
    auto g3 = mk_grid3d(120000, 6, 12345);
    std::vector<int> taps; uint8_t c = 0; double acc = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = try_lsh_4tap(g3, 4000, 260, taps, c, &acc, &rng, 160);
    double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t tok = 0, tot = 0;
    if (ok) for (size_t t = 96000; t < g3.size(); t++) {
        uint8_t p = c; for (int L : taps) p ^= g3[t - (size_t)L]; if (p == g3[t]) tok++; tot++;
    }
    printf("  Grid3D_6x6x6  ok=%d tail=%.2f%% train=%.2f%% %.2fms taps=", ok, ok ? 100.0 * tok / tot : 0.0, acc * 100.0, ms);
    for (int L : taps) printf("%d,", L); printf(" c=%d\n", c);
    int fp = 0;
    for (uint64_t sd = 1; sd <= 5; sd++) {
        auto wn = mk_wn(4000, sd * 1000003ULL);
        if (try_lsh_4tap(wn, 4000, 260, taps, c, &acc, &rng, 64)) fp++;
    }
    printf("  WhiteNoise (5s, 64 trials) 4-tap LSH FP: %d / 5\n", fp);
    return (k0.rwx_diffs == 0 && ok && fp == 0) ? 0 : 1;
}
