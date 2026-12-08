#include "experiments/exp_universal_substrate_benchmark.hpp"
#include <immintrin.h>
#include <x86intrin.h>

// ===================================================================================
// EXPERIMENT 1186: PURE-BIT SOVEREIGN SUBSTRATE (ZERO FLOATS, ZERO LUTs, ZERO TEMPLATES)
// ===================================================================================
// Architecture built strictly on pure bit-level & integer dynamics:
//   1. `PureBitGate` sheet (64 -> 384 bit-sliced 64-bit `b0..b3` gates, `nin=2..6`)
//      + Endogenous Coincidence Error-Pulse Resonator (`E_lo/hi`, `P_lo/hi`, `RNode` —
//      autonomously discovers periodic boundaries purely from self-error coincidences).
//   2. `CTWNode` tree (1 deep Q12 integer Context Tree Weighting tree, `d=48`,
//      Bayes-factor MDL anti-bloat + realized entropy resource gating).
//   3. `GainNode` skip trees (4 Q8 integer gain-mixed skip BitTrees, `d=24`,
//      pure-leaf certainty dominance + 1-vs-1 noise split suppression).
//   4. `BitFilament` sheet (256 pure bitwise `mask & pat` sparse `AND/XOR` patterns).
//
// Zero floating-point arithmetic, zero `dyn_bias` probability LUT arrays, zero byte boxes.
// Genuine hardware stochasticity via `_rdrand64_step ^ __rdtsc` (compile with `-mrdrnd`).
// ===================================================================================

static inline uint64_t hw_seed64() {
    unsigned long long r = 0;
    if (_rdrand64_step(&r)) return (uint64_t)r ^ __rdtsc();
    return __rdtsc() ^ 0x9E3779B97F4A7C15ULL;
}

struct PureBitRNG {
    uint64_t s;
    PureBitRNG() { s = hw_seed64(); }
    inline void kick() {
        unsigned long long hw = 0;
        if (_rdrand64_step(&hw)) s ^= (uint64_t)hw;
        s ^= __rdtsc();
    }
    inline uint64_t next() { return splitmix64(s); }
};

struct PureBitGate {
    uint16_t src[6] = {};
    uint8_t nin = 2, pred = 0, prev_pred = 0;
    uint32_t last_c = 0;
    uint16_t err = 4096, age = 0;
    uint64_t wave_lo = 0, wave_hi = 0;
    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    inline int err_eff() const { int e = err; return (e <= 4096) ? e : (8192 - e); }
    inline uint8_t eval(uint32_t c) const { return (uint8_t)((b3 >> c) & 1ULL); }
    inline int get_mag_shift(uint32_t c) const {
        uint64_t m = 1ULL << c;
        int v = (int)(((b3 & m) ? 8 : 0) | ((b2 & m) ? 4 : 0) | ((b1 & m) ? 2 : 0) | ((b0 & m) ? 1 : 0));
        return (v >= 8) ? (v - 8) : (7 - v);
    }
    inline int get_signed_amp(uint32_t c) const {
        uint64_t m = 1ULL << c;
        int v = (int)(((b3 & m) ? 8 : 0) | ((b2 & m) ? 4 : 0) | ((b1 & m) ? 2 : 0) | ((b0 & m) ? 1 : 0));
        return (v >= 8) ? (v - 7) : (v - 8);
    }
    inline void step_bit(uint32_t c, uint8_t x) {
        uint64_t m = 1ULL << c;
        if (x) {
            if (!(b3 & b2 & b1 & b0 & m)) {
                uint64_t c0 = b0 & m; b0 ^= m; uint64_t c1 = b1 & c0; b1 ^= c0;
                uint64_t c2 = b2 & c1; b2 ^= c1; b3 ^= c2;
            }
        } else {
            if (!((~b3 & ~b2 & ~b1 & ~b0) & m)) {
                uint64_t r0 = (~b0) & m; b0 ^= m; uint64_t r1 = (~b1) & r0; b1 ^= r0;
                uint64_t r2 = (~b2) & r1; b2 ^= r1; b3 ^= r2;
            }
        }
    }
    inline void invert_all() { b0 = ~b0; b1 = ~b1; b2 = ~b2; b3 = ~b3; }
    inline void set_all_mid_from_polarity() { b2 = ~b3; b1 = b3; b0 = ~b3; }
};

struct CTWNode {
    uint16_t src = 0;
    uint32_t ch[2] = {0, 0};
    uint16_t c0 = 0, c1 = 0;
    int32_t log_pe = 0, log_pw = 0;
};

struct GainNode {
    uint16_t src = 0;
    uint32_t ch[2] = {0, 0};
    uint16_t c0 = 0, c1 = 0;
    int16_t gain = 0;
};

struct RNode {
    uint16_t src = 0;
    uint32_t ch[2] = {0, 0};
    uint16_t c0 = 0, c1 = 0;
};

struct BitFilament {
    uint64_t mask = 0, pat = 0;
    uint16_t c0 = 0, c1 = 0, n_bits = 0, idle = 0;
};

class PureBitSubstrate : public ISubstrateEngine {
public:
    size_t max_gates = 384;
    static constexpr uint32_t EXT = 511U;
    void reset() override {}
    static inline uint32_t pack_src(uint32_t uid, uint32_t lag) { return ((uid & 0x1FFU) << 7) | (lag & 0x7FU); }

    static inline int64_t ilog2_q12(uint64_t v) {
        if (v == 0) return 0;
        int msb = 63 - __builtin_clzll(v);
        int64_t frac = (msb >= 12) ? (int64_t)((v >> (msb - 12)) & 4095ULL) : (int64_t)((v << (12 - msb)) & 4095ULL);
        return ((int64_t)msb << 12) + frac;
    }
    static inline int32_t ilog2_q8(uint32_t v) {
        if (v == 0) return 0;
        int msb = 31 - __builtin_clz(v);
        int32_t frac = (msb >= 8) ? (int32_t)((v >> (msb - 8)) & 255U) : (int32_t)((v << (8 - msb)) & 255U);
        return (msb << 8) + frac;
    }
    static inline int64_t iexp2_neg_q12(int64_t neg_x) {
        if (neg_x >= 0) return 4096;
        int64_t ax = -neg_x, k = ax >> 12;
        if (k >= 12) return 0;
        int64_t f = ax & 4095;
        return (4096 - ((f * 2048) >> 12) - (((f * (4096 - f)) >> 12) * 790 >> 12)) >> k;
    }
    static inline int64_t ilog2_add_q12(int64_t a, int64_t b) {
        int64_t hi = (a >= b) ? a : b, lo = (a >= b) ? b : a;
        int64_t u = iexp2_neg_q12(lo - hi);
        return hi + ((u * (5909 - ((u * 1813) >> 12))) >> 12);
    }

    DomainResult run_domain(const std::string& name, const std::vector<uint8_t>& stream) override {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t K = 64;
        uint64_t M[4] = {};
        uint64_t E_lo = 0, E_hi = 0, P_lo = 0, P_hi = 0;
        uint32_t err_coinc[128] = {}, best_L = 0, best_score = 0;
        bool gate_stabilized = false, r_init = false;
        uint16_t rwires[12] = {}; int nrw = 0;

        std::vector<PureBitGate> U(K);
        PureBitRNG rng;
        auto init_gate = [&](size_t k) {
            uint64_t r = rng.next();
            int nin = (k < 8) ? 2 : (2 + (int)(r % 5ULL));
            U[k].nin = (uint8_t)nin;
            for (int i = 0; i < nin; ++i) {
                uint64_t r2 = rng.next();
                if ((r2 & 3ULL) != 0ULL || K <= 2) {
                    uint32_t lag = ((r2 >> 3) & 1ULL) ? (uint32_t)((r2 >> 8) % 24ULL) : (uint32_t)((r2 >> 8) % 128ULL);
                    U[k].src[i] = (uint16_t)pack_src(EXT, lag);
                } else {
                    size_t uid = 1 + (size_t)((r2 >> 8) % (K - 1));
                    uint32_t lag = (uid < k) ? 0U : (uint32_t)(1ULL + ((r2 >> 20) % 16ULL));
                    U[k].src[i] = (uint16_t)pack_src((uint32_t)uid, lag);
                }
            }
            U[k].b3 = rng.next(); U[k].set_all_mid_from_polarity(); U[k].err = 4096; U[k].age = 0;
        };
        for (size_t k = 0; k < K; ++k) init_gate(k);

        std::vector<RNode> rnodes(1);
        std::vector<uint32_t> rpath;
        auto reset_resonator = [&]() {
            E_lo = E_hi = P_lo = P_hi = 0;
            std::fill(err_coinc, err_coinc + 128, 0U);
            best_L = 0; best_score = 0;
            rnodes.assign(1, RNode{}); rpath.clear(); r_init = false;
        };

        std::vector<CTWNode> ctw(1); ctw.reserve(16384);
        std::vector<uint32_t> ctw_path; ctw_path.reserve(50);
        uint16_t ctw_err = 4096; uint8_t ctw_pred = 0; int64_t ctw_logit = 0;

        struct GTree {
            std::vector<GainNode> nodes;
            uint16_t err = 4096; uint8_t pred = 0;
            std::vector<uint32_t> path; std::vector<int32_t> logits;
        };
        std::vector<GTree> GT(4);
        for (int m = 0; m < 4; ++m) {
            GT[m].nodes.reserve(4096);
            GT[m].nodes.push_back(GainNode{});
            GT[m].path.reserve(28);
            GT[m].logits.reserve(28);
        }

        std::vector<BitFilament> Fil; Fil.reserve(256);
        { BitFilament r; r.c0 = 1; r.c1 = 1; Fil.push_back(r); }
        for (int b = 0; b < 16; ++b) for (int v = 0; v < 2; ++v) {
            BitFilament f; f.mask = 1ULL << b; f.pat = v ? (1ULL << b) : 0ULL; f.n_bits = 1; Fil.push_back(f);
        }
        std::vector<size_t> active_fil = {0};

        size_t total = stream.size(), half = total / 2;
        size_t c_first = 0, c_tail = 0, c_last10k = 0, c_odd = 0, n_odd = 0;
        uint8_t next_pred = 0;
        size_t top_idx[24] = {}; int n_top = 0;

        for (size_t t = 0; t < total; ++t) {
            if ((t & 63ULL) == 0ULL) rng.kick();
            uint8_t x = stream[t];
            if (next_pred == x) { if (t < half) c_first++; else c_tail++; if (t + 10000 >= total) c_last10k++; if (t & 1U) c_odd++; }
            if (t & 1U) n_odd++;

            uint8_t err_pulse = (U[0].pred != x) ? 1 : 0;
            int ee0_prev = U[0].err_eff();
            if (U[0].age >= 2048 && ee0_prev <= 112) gate_stabilized = true;
            if (ee0_prev > 512) gate_stabilized = false;

            size_t res_end = std::max<size_t>(4, K / 8);
            for (size_t k = 0; k < K; ++k) {
                PureBitGate& uk = U[k]; uint8_t v = uk.pred; int e = uk.err, ee = uk.err_eff(); uint32_t c = uk.last_c;
                if (k >= res_end || k == 0) {
                    int mag = uk.get_mag_shift(c), eff_mag = (ee < 1000) ? std::min(mag, 3) : mag;
                    if ((rng.next() & ((1ULL << eff_mag) - 1ULL)) == 0ULL) uk.step_bit(c, x);
                }
                if (uk.age >= 8064) { e += (v != x) ? 1 : 0; if (e > 0 && (int)(rng.next() & 8191ULL) < e) e--; }
                else {
                    int tau = (int)uk.age + 128, tgt = (v != x) ? 8192 : 0, diff = tgt - e, step = diff / tau, rem = std::abs(diff) % tau;
                    if (rem > 0 && (int)(rng.next() % (uint64_t)tau) < rem) step += (diff > 0 ? 1 : -1);
                    e += step;
                }
                uk.err = (uint16_t)std::clamp(e, 0, 8191);
                if (uk.age < 16383) uk.age++;
            }
            if ((t & 63ULL) == 63ULL && K < max_gates && U[0].err_eff() > 32) { U.emplace_back(); init_gate(K++); }
            for (size_t s = 0; s < std::max<size_t>(1, K / 4); ++s) {
                size_t k = (size_t)(rng.next() % (uint64_t)K); uint64_t r = rng.next();
                if (k == 0) {
                    int e0 = U[0].err; if (U[0].age >= 512 && e0 > 4110) { U[0].invert_all(); U[0].err = (uint16_t)(8192 - e0); }
                    int ee0 = U[0].err_eff(); size_t u = 1 + (size_t)(r % (uint64_t)std::max<size_t>(1, K - 1));
                    if (u < K) {
                        int uee = U[u].err_eff(); uint32_t req = (U[u].nin >= 4) ? 1536U : 1024U; if (uee < 128) req = 512U;
                        int mg = (ee0 > 3680) ? 40 : ((ee0 > 256) ? 24 : 8);
                        if (U[u].age >= req && uee + mg < ee0) {
                            bool inv_u = (U[u].err > 4096); U[0] = U[u]; if (inv_u) U[0].invert_all();
                            for (int i = 0; i < U[0].nin; ++i) if ((U[0].src[i] >> 7) == u) U[0].src[i] = (uint16_t)pack_src(0, U[0].src[i] & 127U);
                            U[0].err = (uint16_t)uee; U[0].age = 256;
                            if (ee0 > 128 && uee <= 128) reset_resonator();
                        }
                    }
                    continue;
                }
                if (k < res_end) { if (U[k].age >= 4096 && U[k].err_eff() > 3950 && (r & 255ULL) == 0ULL) init_gate(k); continue; }
                if (U[k].age < 512) continue;
                int ee = U[k].err_eff(); size_t u = (size_t)((r >> 16) % K);
                int best_uee = (u == 0 || U[u].age >= 512) ? U[u].err_eff() : 4096; uint64_t rr = r >> 24;
                for (int tr = 0; tr < 4; ++tr) {
                    size_t cu = (size_t)(rr % K); rr = splitmix64(rr);
                    if (cu != k && (cu == 0 || U[cu].age >= 512)) { int cuee = U[cu].err_eff(); if (cuee < best_uee) { u = cu; best_uee = cuee; } }
                }
                if (ee <= best_uee + 16 && ee <= 3950) continue;
                if ((uint32_t)(r & 65535ULL) >= (uint32_t)((ee > 3950 ? 32768 : 0) + std::max(0, ee - best_uee) * 32)) continue;
                uint64_t action = (r >> 48) % 5ULL; int u_nin = U[u].nin;
                if (u != k && best_uee <= 4000 && action < 4ULL) {
                    bool inv_u = (U[u].err > 4096); uint64_t r2 = rng.next(); uint32_t v_new;
                    bool pick_peer = ((r2 % 5ULL) < 2ULL) && K > 2;
                    if (!pick_peer) {
                        uint32_t anchor = U[u].src[(int)(r2 % (uint64_t)std::max(1, u_nin))];
                        if ((r2 & 4ULL) == 0ULL && (anchor >> 7) == EXT) {
                            int dl = (int)((r2 >> 4) % 17ULL) - 8; if (dl == 0) dl = 1;
                            v_new = pack_src(EXT, (uint32_t)std::clamp((int)(anchor & 127U) + dl, 0, 127));
                        } else v_new = pack_src(EXT, ((r2 >> 8) & 1ULL) ? (uint32_t)((r2 >> 10) % 24ULL) : (uint32_t)((r2 >> 10) % 128ULL));
                    } else {
                        size_t uid = 1 + (size_t)((r2 >> 10) % (K - 1));
                        v_new = pack_src((uint32_t)uid, (uid == k) ? (uint32_t)(1ULL + ((r2 >> 20) % 15ULL)) : (((r2 >> 20) & 1ULL) ? 0U : (uint32_t)(1ULL + ((r2 >> 22) % 63ULL))));
                    }
                    bool dup = false; for (int i = 0; i < u_nin; ++i) if (U[u].src[i] == v_new) { dup = true; break; }
                    if (!dup) {
                        if (u_nin < 6 && best_uee >= 8 && ((r2 >> 30) & 3ULL) != 0ULL) {
                            U[k] = U[u]; if (inv_u) U[k].invert_all(); U[k].src[u_nin] = (uint16_t)v_new; U[k].nin = (uint8_t)(u_nin + 1);
                            uint64_t m_old = (1ULL << u_nin) - 1ULL; U[k].set_all_mid_from_polarity();
                            auto dup_h = [&](uint64_t& reg) { reg = (reg & m_old) | ((reg & m_old) << u_nin); };
                            dup_h(U[k].b0); dup_h(U[k].b1); dup_h(U[k].b2); dup_h(U[k].b3);
                            U[k].err = (uint16_t)best_uee; U[k].age = 256; continue;
                        } else {
                            U[k] = U[u]; if (inv_u) U[k].invert_all();
                            U[k].src[(int)((r2 >> 32) % (uint64_t)std::max(1, u_nin))] = (uint16_t)v_new;
                            U[k].set_all_mid_from_polarity(); U[k].err = (uint16_t)best_uee; U[k].age = 256; continue;
                        }
                    }
                }
                init_gate(k);
            }

            if (gate_stabilized && err_pulse) {
                for (uint32_t L = 4; L < 128; ++L) {
                    uint32_t idx = L - 1;
                    uint8_t eb = (idx < 64) ? (uint8_t)((E_lo >> idx) & 1ULL) : (uint8_t)((E_hi >> (idx - 64)) & 1ULL);
                    if (eb) { err_coinc[L]++; if (err_coinc[L] > best_score) { best_score = err_coinc[L]; best_L = L; } }
                }
            }
            if (r_init && !rpath.empty()) {
                for (uint32_t ni : rpath) {
                    if (x) { if (rnodes[ni].c1 < 65000) rnodes[ni].c1++; else { rnodes[ni].c1 >>= 1; rnodes[ni].c0 >>= 1; } }
                    else   { if (rnodes[ni].c0 < 65000) rnodes[ni].c0++; else { rnodes[ni].c1 >>= 1; rnodes[ni].c0 >>= 1; } }
                }
                uint32_t leaf = rpath.back(); RNode& lf = rnodes[leaf]; size_t dc = rpath.size();
                if ((int)lf.c0 + (int)lf.c1 >= 2 && std::min(lf.c0, lf.c1) >= 1 && lf.ch[0] == 0 && (int)dc < nrw && rnodes.size() + 2 <= 65536) {
                    uint16_t nl = rwires[dc]; uint32_t i0 = (uint32_t)rnodes.size();
                    RNode n0, n1; n0.src = nl; n1.src = nl; rnodes.push_back(n0); rnodes.push_back(n1);
                    rnodes[leaf].ch[0] = i0; rnodes[leaf].ch[1] = i0 + 1;
                }
            }

            if (ee0_prev > 16) {
                {
                    int e = ctw_err; e += (ctw_pred != x) ? 1 : 0; if (e > 0 && (int)(rng.next() & 8191ULL) < e) e--;
                    ctw_err = (uint16_t)std::clamp(e, 0, 8191);
                    for (int di = (int)ctw_path.size() - 1; di >= 0; --di) {
                        CTWNode& nd = ctw[ctw_path[di]];
                        uint32_t cx = x ? nd.c1 : nd.c0, tot = (uint32_t)nd.c0 + (uint32_t)nd.c1;
                        nd.log_pe += (int32_t)(ilog2_q12(2ULL * cx + 1ULL) - ilog2_q12(2ULL * tot + 2ULL));
                        if (x) { if (nd.c1 < 65000) nd.c1++; else { nd.c1 >>= 1; nd.c0 >>= 1; } }
                        else   { if (nd.c0 < 65000) nd.c0++; else { nd.c1 >>= 1; nd.c0 >>= 1; } }
                        if (nd.ch[0] == 0) nd.log_pw = nd.log_pe;
                        else {
                            int64_t l_ch = (int64_t)ctw[nd.ch[0]].log_pw + (int64_t)ctw[nd.ch[1]].log_pw;
                            nd.log_pw = (int32_t)ilog2_add_q12((int64_t)nd.log_pe - 4096, l_ch - 4096);
                        }
                    }
                    if (!ctw_path.empty() && ctw.size() + 2 <= 524288) {
                        uint32_t leaf = ctw_path.back(); CTWNode& lf = ctw[leaf]; size_t dc = ctw_path.size();
                        bool allow = true;
                        int ee_c = std::min((int)ctw_err, 8192 - (int)ctw_err);
                        if (dc > 8) {
                            const CTWNode& anc = ctw[ctw_path[dc - 3]];
                            if (anc.ch[0] != 0) {
                                int64_t l_ch = (int64_t)ctw[anc.ch[0]].log_pw + (int64_t)ctw[anc.ch[1]].log_pw;
                                int64_t req = ((int)anc.c0 + (int)anc.c1 >= 16) ? 2048 : 1024;
                                if (l_ch <= (int64_t)anc.log_pe + req) allow = false;
                            }
                        }
                        bool high_entropy_stream = (t > 8192 && ee_c > 1800);
                        int req_tot = (dc > 10 && high_entropy_stream) ? 2 : 1;
                        int req_mn  = (dc > 10 && high_entropy_stream) ? 1 : 0;
                        if (dc > 10 && high_entropy_stream && std::abs((int)lf.c1 - (int)lf.c0) < 2) allow = false;
                        if (dc > 12 && ee_c > 3400 && t > 32768) allow = false;
                        if (allow && (int)lf.c0 + (int)lf.c1 >= req_tot && std::min((int)lf.c0, (int)lf.c1) >= req_mn && lf.ch[0] == 0 && dc < 48) {
                            uint16_t nl = (uint16_t)(dc & 255U); uint32_t i0 = (uint32_t)ctw.size();
                            CTWNode n0, n1; n0.src = nl; n1.src = nl; ctw.push_back(n0); ctw.push_back(n1);
                            ctw[leaf].ch[0] = i0; ctw[leaf].ch[1] = i0 + 1;
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    GTree& tr = GT[m];
                    int e = tr.err; e += (tr.pred != x) ? 1 : 0; if (e > 0 && (int)(rng.next() & 8191ULL) < e) e--;
                    tr.err = (uint16_t)std::clamp(e, 0, 8191);
                    for (size_t d = 0; d < tr.path.size(); ++d) {
                        GainNode& nd = tr.nodes[tr.path[d]];
                        if (d > 0) {
                            uint8_t pp = (tr.logits[d - 1] >= 0) ? 1 : 0, cp = (tr.logits[d] >= 0) ? 1 : 0;
                            if (cp != pp) nd.gain = (int16_t)std::clamp((int)nd.gain + (cp == x ? 1 : -1), -256, 256);
                        }
                        if (x) { if (nd.c1 < 65000) nd.c1++; else { nd.c1 >>= 1; nd.c0 >>= 1; } }
                        else   { if (nd.c0 < 65000) nd.c0++; else { nd.c1 >>= 1; nd.c0 >>= 1; } }
                    }
                    if (!tr.path.empty() && tr.nodes.size() + 2 <= 262144) {
                        uint32_t leaf = tr.path.back(); GainNode& lf = tr.nodes[leaf];
                        int tot = (int)lf.c0 + (int)lf.c1, mn = std::min((int)lf.c0, (int)lf.c1); size_t dc = tr.path.size();
                        int ee_t = std::min((int)tr.err, 8192 - (int)tr.err);
                        bool allow_d = (dc <= 10) || (ee_t <= 3400 || t <= 32768);
                        if (dc > 10 && std::abs((int)lf.c1 - (int)lf.c0) < 2) allow_d = false;
                        if (allow_d && tot >= 2 && mn >= 1 && lf.gain >= -8 && lf.ch[0] == 0 && dc < 24) {
                            uint16_t nl = (m == 0) ? (uint16_t)(dc & 255U) : (uint16_t)((dc == (size_t)m) ? (dc + 1) : ((lf.src + 1) & 255U));
                            uint32_t i0 = (uint32_t)tr.nodes.size();
                            GainNode n0, n1; n0.src = nl; n1.src = nl; tr.nodes.push_back(n0); tr.nodes.push_back(n1);
                            tr.nodes[leaf].ch[0] = i0; tr.nodes[leaf].ch[1] = i0 + 1;
                        }
                    }
                }
                for (size_t idx : active_fil) {
                    BitFilament& af = Fil[idx];
                    if (x) { if (af.c1 < 65000) af.c1++; else { af.c1 >>= 1; af.c0 >>= 1; } }
                    else   { if (af.c0 < 65000) af.c0++; else { af.c1 >>= 1; af.c0 >>= 1; } }
                    af.idle = 0;
                }
                if ((next_pred != x || (t & 15ULL) == 0ULL) && !active_fil.empty()) {
                    uint64_t r = rng.next();
                    size_t p_idx = active_fil[r % active_fil.size()];
                    const BitFilament& par = Fil[p_idx];
                    if (par.n_bits < 32 && ((int)par.c0 + (int)par.c1) >= 4) {
                        int bpos = -1;
                        for (int b = 0; b < 32; ++b) if (!(par.mask & (1ULL << b))) { bpos = b; break; }
                        if (bpos >= 0) {
                            BitFilament ch = par; uint64_t bm = 1ULL << bpos;
                            ch.mask |= bm; if (M[0] & bm) ch.pat |= bm; else ch.pat &= ~bm;
                            ch.n_bits = par.n_bits + 1; ch.c0 = x ? 0 : 1; ch.c1 = x ? 1 : 0; ch.idle = 0;
                            bool ex = false;
                            for (size_t idx : active_fil) if (Fil[idx].mask == ch.mask && Fil[idx].pat == ch.pat) { ex = true; break; }
                            if (!ex) {
                                if (Fil.size() < 256) Fil.push_back(ch);
                                else {
                                    size_t vic = 1 + (size_t)((r >> 16) % (Fil.size() - 1));
                                    if ((Fil[vic].c0 + Fil[vic].c1) < 12 || Fil[vic].idle > 500) Fil[vic] = ch;
                                }
                            }
                        }
                    }
                }
            }

            uint8_t pe = (best_score >= 16 && best_L >= 4 && best_L <= 128)
                       ? (((best_L - 1) < 64) ? (uint8_t)((P_lo >> (best_L - 1)) & 1ULL) : (uint8_t)((P_hi >> (best_L - 65)) & 1ULL))
                       : 0;
            uint8_t pn = gate_stabilized ? (err_pulse | pe) : 0;
            M[3] = (M[3] << 1) | (M[2] >> 63); M[2] = (M[2] << 1) | (M[1] >> 63);
            M[1] = (M[1] << 1) | (M[0] >> 63); M[0] = (M[0] << 1) | (uint64_t)x;
            E_hi = (E_hi << 1) | (E_lo >> 63); E_lo = (E_lo << 1) | (uint64_t)(gate_stabilized ? err_pulse : 0);
            P_hi = (P_hi << 1) | (P_lo >> 63); P_lo = (P_lo << 1) | (uint64_t)pn;

            for (size_t k = 0; k < K; ++k) {
                U[k].wave_hi = (U[k].wave_hi << 1) | (U[k].wave_lo >> 63);
                U[k].wave_lo = (U[k].wave_lo << 1) | (uint64_t)U[k].pred;
                U[k].prev_pred = U[k].pred;
            }
            auto eval_gate = [&](size_t k) {
                PureBitGate& uk = U[k]; uint32_t c = 0;
                for (int i = 0; i < uk.nin; ++i) {
                    uint32_t s = uk.src[i], uid = s >> 7, lag = s & 127U; uint8_t bit;
                    if (uid == EXT || uid >= K) bit = (lag < 64) ? (uint8_t)((M[0] >> lag) & 1ULL) : (uint8_t)((M[1] >> (lag - 64)) & 1ULL);
                    else if (lag == 0) bit = (uid < k || k == 0) ? U[uid].pred : U[uid].prev_pred;
                    else { uint32_t wl = lag - 1; bit = (wl < 64) ? (uint8_t)((U[uid].wave_lo >> wl) & 1ULL) : (uint8_t)((U[uid].wave_hi >> (wl - 64)) & 1ULL); }
                    c |= ((uint32_t)bit << i);
                }
                uk.last_c = c; uk.pred = uk.eval(c);
            };
            for (size_t k = 1; k < K; ++k) eval_gate(k);
            eval_gate(0);

            int ee_gate = U[0].err_eff();
            rpath.clear();
            if (ee_gate <= 128) {
                next_pred = U[0].pred;
                if (best_score >= 16 && best_L >= 4 && best_L <= 128 && gate_stabilized && __builtin_popcountll(P_lo) <= 8) {
                    if (!r_init) {
                        rwires[0] = 256 + (uint16_t)(best_L - 1);
                        rwires[1] = 256 + (uint16_t)(best_L - 2);
                        rwires[2] = (uint16_t)std::min(255U, best_L * 2 - 2);
                        rwires[3] = 0;
                        rwires[4] = (uint16_t)(best_L - 2);
                        rwires[5] = (uint16_t)(best_L - 1);
                        rwires[6] = (uint16_t)(best_L);
                        rwires[7] = (uint16_t)std::min(255U, best_L * 2 - 1);
                        nrw = 8; rnodes[0].src = rwires[0]; r_init = true;
                    }
                    auto read_P = [&](uint32_t idx) -> uint8_t { return (idx < 64) ? (uint8_t)((P_lo >> idx) & 1ULL) : (uint8_t)((P_hi >> (idx - 64)) & 1ULL); };
                    uint8_t res_near = read_P(best_L - 1) | read_P(best_L - 2) | read_P(best_L);
                    if (res_near) {
                        uint32_t cur = 0; uint8_t best_p = next_pred; int best_tot = 0, best_mn = 9999;
                        for (int d = 0; d < nrw; ++d) {
                            rpath.push_back(cur); const RNode& nd = rnodes[cur];
                            int tot = (int)nd.c0 + (int)nd.c1, mn = std::min((int)nd.c0, (int)nd.c1);
                            if (d >= 4 && tot >= 6 && mn * 10 <= tot) { best_tot = tot; best_mn = mn; best_p = (nd.c1 >= nd.c0) ? 1 : 0; }
                            if (nd.ch[0] == 0) break;
                            uint16_t s = nd.src;
                            uint8_t b = (s < 256U) ? (uint8_t)((M[s >> 6] >> (s & 63U)) & 1ULL) : read_P(s - 256U);
                            cur = nd.ch[b];
                        }
                        if (best_tot >= 6 && best_mn * 10 <= best_tot) next_pred = best_p;
                    }
                }
                continue;
            }

            if ((t & 15ULL) == 0ULL || t == 0) {
                std::pair<int, size_t> cands[512]; int nc = 0; cands[nc++] = {ee_gate, 0};
                for (size_t k = 1; k < K; ++k) { int ek = U[k].err_eff(); if (U[k].age >= 1024 && ek <= ee_gate + 64 && ek < 3950) cands[nc++] = {ek, k}; }
                std::sort(cands, cands + nc); n_top = 0; uint64_t uw[32];
                for (int ci = 0; ci < nc && n_top < 8; ++ci) {
                    size_t idx = cands[ci].second; uint64_t wk = (U[idx].err > 4096) ? ~U[idx].wave_lo : U[idx].wave_lo;
                    bool dup = false; for (int j = 0; j < n_top; ++j) if (__builtin_popcountll(wk ^ uw[j]) < 8) { dup = true; break; }
                    if (!dup) { top_idx[n_top] = idx; uw[n_top] = wk; n_top++; }
                }
            }
            int64_t f_gate = 0;
            for (int j = 0; j < n_top; ++j) {
                size_t idx = top_idx[j]; int e = U[idx].err, ee = U[idx].err_eff();
                if (idx != 0 && U[idx].age < 1024) continue;
                int64_t edge = std::max(0, 4096 - ee), w = (edge * edge) >> 10;
                int64_t amp = (int64_t)U[idx].get_signed_amp(U[idx].last_c);
                if (e > 4096) amp = -amp;
                f_gate += w * amp;
            }

            {
                ctw_path.clear(); uint32_t cur = 0;
                for (int d = 0; d < 48; ++d) {
                    ctw_path.push_back(cur); const CTWNode& nd = ctw[cur];
                    if (nd.ch[0] == 0) break; uint16_t s = nd.src;
                    cur = nd.ch[(uint8_t)((M[s >> 6] >> (s & 63U)) & 1ULL)];
                }
                const CTWNode& lf = ctw[ctw_path.back()];
                int64_t tot_lf = (int64_t)lf.c0 + (int64_t)lf.c1;
                int64_t lp1 = ilog2_q12(2ULL * lf.c1 + 1ULL) - ilog2_q12(2ULL * tot_lf + 2ULL);
                int64_t lp0 = ilog2_q12(2ULL * lf.c0 + 1ULL) - ilog2_q12(2ULL * tot_lf + 2ULL);
                for (int di = (int)ctw_path.size() - 2; di >= 0; --di) {
                    const CTWNode& nd = ctw[ctw_path[di]]; const CTWNode& active_ch = ctw[ctw_path[di + 1]];
                    const CTWNode& sib = ctw[nd.ch[(nd.ch[0] == ctw_path[di + 1]) ? 1 : 0]];
                    int64_t tot_n = (int64_t)nd.c0 + (int64_t)nd.c1;
                    int64_t le1 = (int64_t)nd.log_pe + ilog2_q12(2ULL * nd.c1 + 1ULL) - ilog2_q12(2ULL * tot_n + 2ULL);
                    int64_t le0 = (int64_t)nd.log_pe + ilog2_q12(2ULL * nd.c0 + 1ULL) - ilog2_q12(2ULL * tot_n + 2ULL);
                    int64_t lc1 = (int64_t)active_ch.log_pw + (int64_t)sib.log_pw + lp1;
                    int64_t lc0 = (int64_t)active_ch.log_pw + (int64_t)sib.log_pw + lp0;
                    int64_t np1 = ilog2_add_q12(le1 - 4096, lc1 - 4096);
                    int64_t np0 = ilog2_add_q12(le0 - 4096, lc0 - 4096);
                    int64_t norm = ilog2_add_q12(np1, np0); lp1 = np1 - norm; lp0 = np0 - norm;
                }
                ctw_logit = (lp1 - lp0) >> 4;
                ctw_pred = (ctw_logit >= 0) ? 1 : 0;
            }
            int ee_ctw = std::min((int)ctw_err, 8192 - (int)ctw_err);

            int64_t f_gain = 0; int best_gain_ee = 4096;
            for (int m = 0; m < 4; ++m) {
                GTree& tr = GT[m]; tr.path.clear(); tr.logits.clear(); uint32_t cur = 0;
                for (int d = 0; d < 24; ++d) {
                    tr.path.push_back(cur); const GainNode& nd = tr.nodes[cur];
                    int32_t lg = ilog2_q8((uint32_t)nd.c1 * 2U + 1U) - ilog2_q8((uint32_t)nd.c0 * 2U + 1U);
                    tr.logits.push_back(lg);
                    if (nd.ch[0] == 0) break; uint16_t s = nd.src;
                    cur = nd.ch[(uint8_t)((M[s >> 6] >> (s & 63U)) & 1ULL)];
                }
                int64_t mixed = tr.logits[0];
                for (size_t d = 1; d < tr.path.size(); ++d) {
                    const GainNode& nd = tr.nodes[tr.path[d]]; int tot = (int)nd.c0 + (int)nd.c1, mn = std::min((int)nd.c0, (int)nd.c1);
                    if (tot < 2) continue;
                    int w = (mn == 0 && tot >= 3) ? ((tot >= 5) ? 64 : 60) : std::min(56, tot * 8);
                    if (!(mn == 0 && tot >= 3)) {
                        if (nd.gain > 0) w = std::min(62, w + std::min(16, (int)nd.gain));
                        else if (nd.gain < -8) w = std::max(4, w + (int)nd.gain * 2);
                    }
                    mixed = ((64 - w) * mixed + w * (int64_t)tr.logits[d]) >> 6;
                }
                tr.pred = (mixed >= 0) ? 1 : 0;
                int ee = std::min((int)tr.err, 8192 - (int)tr.err);
                if (ee < best_gain_ee) best_gain_ee = ee;
                int64_t edge = std::max(0, 4096 - ee), wt = (edge * edge) >> 12;
                f_gain += wt * ((tr.err > 4096) ? -mixed : mixed);
            }

            active_fil.clear(); int64_t f_fil = 0;
            for (size_t i = 0; i < Fil.size(); ++i) {
                BitFilament& af = Fil[i];
                if (((M[0] ^ af.pat) & af.mask) == 0ULL) {
                    active_fil.push_back(i); int tot = (int)af.c0 + (int)af.c1;
                    if (tot >= 4) {
                        int64_t diff = (int64_t)af.c1 - (int64_t)af.c0, ad = (diff >= 0) ? diff : -diff;
                        int64_t spec = 1 + (int64_t)af.n_bits * (int64_t)af.n_bits * (int64_t)af.n_bits;
                        f_fil += (diff * ad * spec) / tot;
                    }
                } else if (af.idle < 65000) af.idle++;
            }

            int best_tree_ee = std::min(ee_ctw, best_gain_ee);
            int64_t f_tree_win;
            if (ee_ctw + 24 < best_gain_ee) f_tree_win = (ctw_err > 4096) ? -ctw_logit : ctw_logit;
            else if (best_gain_ee + 24 < ee_ctw) f_tree_win = f_gain;
            else {
                int64_t ec = std::max(0, 4096 - ee_ctw), wc = (ec * ec) >> 10;
                int64_t cl = (ctw_err > 4096) ? -ctw_logit : ctw_logit;
                f_tree_win = wc * cl + f_gain;
            }

            if (ee_gate <= 512 && ee_gate + 64 < best_tree_ee) next_pred = (f_gate > 0) ? 1 : ((f_gate < 0) ? 0 : U[0].pred);
            else if (best_tree_ee <= 3300 && best_tree_ee + 64 < ee_gate) next_pred = (f_tree_win >= 0) ? 1 : 0;
            else if (ee_gate > 3400 && best_tree_ee > 3400) {
                int64_t s = (f_fil >> 6) + (f_gate >> 6) + (f_gain >> 14);
                next_pred = (s >= 0) ? 1 : 0;
            } else next_pred = (ee_gate < best_tree_ee) ? ((f_gate >= 0) ? 1 : 0) : ((f_tree_win >= 0) ? 1 : 0);
        }

        size_t total_bits = 256 + K * 560 + rnodes.size() * sizeof(RNode) * 8 + ctw.size() * sizeof(CTWNode) * 8 + Fil.size() * sizeof(BitFilament) * 8;
        for (int m = 0; m < 4; ++m) total_bits += GT[m].nodes.size() * sizeof(GainNode) * 8;
        auto t1 = std::chrono::high_resolution_clock::now();
        return {name, 100.0 * c_first / half, 100.0 * c_tail / (total - half), 100.0 * c_last10k / 10000.0, 100.0 * c_odd / std::max<size_t>(1, n_odd), total_bits, std::chrono::duration<double, std::micro>(t1 - t0).count() / total};
    }
};

int main() {
    PureBitSubstrate eng;
    execute_full_suite(eng, 400000);
    return 0;
}
