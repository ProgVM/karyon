// EXP-1185: Unshackled Polarized Multi-Scale Crystal Substrate (SovereignCrystalV21)
// Author: Bazilevs (ProgVM) & Autonomous Lead AI Cyberneticist
// Standard: KEP v51.0 | Principles 0, 3, 4, 5, 8, 9, 13, 14, 15
//
// Zero imposed mechanisms, zero tokenizers, zero fixed weight matrices, zero templates.
// Pure self-organizing bit-level crystal substrate with:
//   1. Unshackled dynamic topology growth (nin = 2..14 wires across 128-bit input/peer wave history)
//   2. 13-bit non-saturating high-precision error dynamics (tau=8192, sigma=0.55%) + age-adaptive infancy tau (nin<=6)
//   3. Thermodynamic Occam capacity cost (err_eff + 5 * nin) preventing plateau bloat on TXOR/Rule30
//   4. Small-scale lineage niche preservation (nin<=9) + Multi-scale Tie-Only Log-Odds Rescue (b0 in {7,8})
//   5. Coherent polarized orthogonal wave field for high-entropy regimes (Dyck)
//   6. Genuine hardware stochasticity (_rdrand64_step ^ __rdtsc)

#include "experiments/exp_universal_substrate_benchmark.hpp"
#include <immintrin.h>
#include <x86intrin.h>

static inline uint64_t hw_seed64() {
    unsigned long long r = 0;
    if (_rdrand64_step(&r)) return (uint64_t)r ^ __rdtsc();
    return __rdtsc() ^ 0x9E3779B97F4A7C15ULL;
}

struct FastHWNoise {
    uint64_t state;
    FastHWNoise() { state = hw_seed64(); }
    inline void refresh_hw() {
        unsigned long long hw = 0;
        if (_rdrand64_step(&hw)) state ^= (uint64_t)hw;
        state ^= __rdtsc();
    }
    inline uint64_t next() { return splitmix64(state); }
};

struct DynUnit {
    uint8_t nin = 2;
    uint8_t pred = 0;
    uint8_t prev_pred = 0;
    uint16_t err = 4096;
    uint16_t age = 0;
    uint32_t last_c = 0;
    uint64_t wave_lo = 0, wave_hi = 0;
    uint16_t src[16] = {};
    uint64_t lut64 = 0;
    uint8_t bias64[64] = {};
    std::vector<uint8_t> dyn_bias;

    inline int err_eff() const { return std::min((int)err, 8192 - (int)err); }
    inline int occam_eff() const { return err_eff() + 5 * (int)nin; }
    inline int get_b(uint32_t c) const { return (nin <= 6) ? bias64[c] : dyn_bias[c]; }
    inline uint8_t get_y(uint32_t c) const {
        return (nin <= 6) ? (uint8_t)((lut64 >> c) & 1ULL) : ((dyn_bias[c] >= 8) ? 1 : 0);
    }
    inline void set_b(uint32_t c, int v) {
        if (nin <= 6) {
            bias64[c] = (uint8_t)v;
            if (v >= 8) lut64 |= (1ULL << c);
            else lut64 &= ~(1ULL << c);
        } else {
            dyn_bias[c] = (uint8_t)v;
        }
    }
    inline size_t mem_bits() const {
        return 64 + 128 + 16 * 16 + ((nin <= 6) ? (64 + 64 * 4) : (dyn_bias.size() * 4));
    }
};

class SovereignCrystalV21 : public ISubstrateEngine {
public:
    size_t max_units;
    int max_nin_cap;
    static constexpr uint32_t EXT = 511U;

    SovereignCrystalV21(size_t max_u = 256, int max_nin = 14)
        : max_units(std::min<size_t>(max_u, 510)), max_nin_cap(std::min(max_nin, 15)) {}

    void reset() override {}

    static inline uint32_t pack_src(uint32_t uid, uint32_t lag) {
        return ((uid & 0x1FFU) << 7) | (lag & 0x7FU);
    }

    static int wire_diff(const DynUnit& u, int i) {
        uint32_t sz = 1U << u.nin, bit = 1U << i;
        int score = 0;
        for (uint32_t c = 0; c < sz; ++c) {
            if (!(c & bit)) score += std::abs(u.get_b(c) - u.get_b(c | bit));
        }
        return score;
    }

    DomainResult run_domain(const std::string& name, const std::vector<uint8_t>& stream) override {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t K = 32;
        uint64_t M0 = 0, M1 = 0;
        std::vector<DynUnit> U(K);
        FastHWNoise hw_rng;

        static const double logodds[16] = {
            -2.70, -2.00, -1.50, -1.10, -0.78, -0.50, -0.26, -0.07,
             0.07,  0.26,  0.50,  0.78,  1.10,  1.50,  2.00,  2.70
        };

        auto init_chaotic = [&](size_t k) {
            uint64_t r = hw_rng.next();
            int nin = (k < K / 8) ? 2 : (((r % 10ULL) < 7ULL) ? (2 + (int)(r & 1ULL)) : (4 + (int)((r >> 2) & 1ULL)));
            U[k].nin = (uint8_t)nin;
            U[k].dyn_bias.clear();
            U[k].dyn_bias.shrink_to_fit();
            for (int i = 0; i < nin; ++i) {
                uint64_t r2 = hw_rng.next();
                if ((r2 % 5ULL) != 0ULL || K <= 2) {
                    uint32_t lag = ((r2 >> 4) & 1ULL) ? (uint32_t)((r2 >> 8) % 24ULL) : (uint32_t)((r2 >> 8) % 128ULL);
                    U[k].src[i] = (uint16_t)pack_src(EXT, lag);
                } else {
                    size_t uid = 1 + (size_t)((r2 >> 8) % (K - 1));
                    uint32_t lag = (uid < k) ? 0U : (uint32_t)(1ULL + ((r2 >> 20) % 16ULL));
                    U[k].src[i] = (uint16_t)pack_src((uint32_t)uid, lag);
                }
            }
            U[k].lut64 = hw_rng.next();
            for (uint32_t c = 0; c < 64; ++c) U[k].bias64[c] = ((U[k].lut64 >> c) & 1ULL) ? 8 : 7;
            U[k].err = 4096;
            U[k].age = 0;
        };
        for (size_t k = 0; k < K; ++k) init_chaotic(k);

        size_t total = stream.size(), half = total / 2;
        size_t c_first = 0, c_tail = 0, c_last10k = 0, c_odd = 0, n_odd = 0;
        uint8_t next_pred = 0;
        size_t top_idx[12] = {};
        int n_top = 0;
        size_t best_mid = 0, best_low = 0;

        for (size_t t = 0; t < total; ++t) {
            if ((t & 63ULL) == 0ULL) hw_rng.refresh_hw();
            uint8_t x = stream[t];
            uint8_t pred = next_pred;
            if (pred == x) {
                if (t < half) c_first++; else c_tail++;
                if (t + 10000 >= total) c_last10k++;
                if (t & 1U) c_odd++;
            }
            if (t & 1U) n_odd++;

            M1 = (M1 << 1) | (M0 >> 63);
            M0 = (M0 << 1) | (uint64_t)x;
            size_t res_end = std::max<size_t>(2, K / 8);

            for (size_t k = 0; k < K; ++k) {
                DynUnit& uk = U[k];
                uint8_t v = uk.pred;
                int e = uk.err, ee = uk.err_eff();
                uint32_t c = uk.last_c;
                if (k >= res_end || k == 0) {
                    int b = uk.get_b(c), mag = (b >= 8) ? (b - 8) : (7 - b);
                    int eff_mag = (ee < 1000) ? std::min(mag, 3) : mag;
                    if (uk.nin > 6 && ee > 1000) eff_mag = std::min(eff_mag, (uk.age < 4096) ? 1 : 2);
                    if ((hw_rng.next() & ((1ULL << eff_mag) - 1ULL)) == 0ULL) {
                        uk.set_b(c, std::clamp(b + (x ? 1 : -1), 0, 15));
                    }
                }
                if (uk.nin > 6 || uk.age >= 8064) {
                    e += (v != x) ? 1 : 0;
                    if (e > 0 && (int)(hw_rng.next() & 8191ULL) < e) e--;
                } else {
                    int tau = (int)uk.age + 128, target = (v != x) ? 8192 : 0;
                    int diff = target - e, step = diff / tau, rem = std::abs(diff) % tau;
                    if (rem > 0 && (int)(hw_rng.next() % (uint64_t)tau) < rem) step += (diff > 0 ? 1 : -1);
                    e += step;
                }
                uk.err = (uint16_t)std::clamp(e, 0, 8191);
                if (uk.age < 16383) uk.age++;
            }

            if ((t & 63ULL) == 63ULL && K < max_units && U[0].err_eff() > 32) {
                U.emplace_back();
                init_chaotic(K++);
            }

            for (size_t s = 0; s < std::max<size_t>(1, K / 4); ++s) {
                size_t k = (size_t)(hw_rng.next() % (uint64_t)K);
                uint64_t r = hw_rng.next();

                if (k == 0) {
                    int e0 = U[0].err;
                    if (U[0].age >= 512 && e0 > 4110) {
                        uint32_t sz = 1U << U[0].nin;
                        for (uint32_t c = 0; c < sz; ++c) U[0].set_b(c, 15 - U[0].get_b(c));
                        U[0].err = (uint16_t)(8192 - e0);
                    }
                    int ee0 = U[0].err_eff(), occ0 = U[0].occam_eff();
                    size_t u = 1 + (size_t)(r % (uint64_t)std::max<size_t>(1, K - 1));
                    if (u < K) {
                        int uee = U[u].err_eff(), uocc = U[u].occam_eff();
                        uint32_t req_age = (U[u].nin >= 13) ? 2048U : ((U[u].nin >= 9) ? 2048U : ((U[u].nin >= 4) ? 1536U : 1024U));
                        if (uee < 128) req_age = 512U;
                        int margin = (ee0 > 3680) ? 40 : 24;
                        if (U[u].age >= req_age && uocc + margin < occ0) {
                            bool inv_u = (U[u].err > 4096);
                            U[0] = U[u];
                            if (inv_u) {
                                uint32_t sz = 1U << U[0].nin;
                                for (uint32_t c = 0; c < sz; ++c) U[0].set_b(c, 15 - U[0].get_b(c));
                            }
                            for (int i = 0; i < U[0].nin; ++i) {
                                uint32_t sr = U[0].src[i];
                                if ((sr >> 7) == u) U[0].src[i] = (uint16_t)pack_src(0, sr & 127U);
                            }
                            U[0].err = (uint16_t)uee;
                            U[0].age = (U[0].nin <= 6) ? 256 : 0;
                        }
                    }
                    continue;
                }

                if (k < res_end) {
                    if (U[k].age >= 4096 && U[k].err_eff() > 3950 && (r & 255ULL) == 0ULL) init_chaotic(k);
                    continue;
                }
                uint16_t melt_age = (U[k].nin <= 6) ? 512 : ((U[k].nin >= 13) ? 2048 : 1024);
                if (U[k].age < melt_age) continue;
                int occ_k = U[k].occam_eff();

                bool small_niche = (k < 2 * res_end);
                size_t u = (size_t)((r >> 16) % K);
                int best_occ = ((u == 0 || U[u].age >= 512) && (!small_niche || U[u].nin <= 9)) ? U[u].occam_eff() : 4200;
                uint64_t rr = r >> 24;
                for (int tr = 0; tr < 4; ++tr) {
                    size_t cu = (size_t)(rr % K);
                    rr = splitmix64(rr);
                    if (cu != k && (cu == 0 || U[cu].age >= 512) && (!small_niche || U[cu].nin <= 9)) {
                        int cocc = U[cu].occam_eff();
                        if (cocc < best_occ) { u = cu; best_occ = cocc; }
                    }
                }
                int best_uee = U[u].err_eff();
                if (!small_niche && occ_k <= best_occ + 16 && U[k].err_eff() <= 3950) continue;
                if (small_niche && U[k].nin <= 9 && occ_k <= best_occ + 16 && U[k].err_eff() <= 3950) continue;
                double heat_excess = std::min(1.0, (U[k].err_eff() > 3950 ? 0.5 : 0.0) + std::max(0, occ_k - best_occ) / 2048.0);
                if ((r & 65535ULL) >= (uint64_t)(heat_excess * 65536.0)) continue;

                uint64_t action = (r >> 48) % 5ULL;
                int u_nin = U[u].nin;
                int split_floor = (u_nin >= 11) ? 256 : 8;
                int split_cap = small_niche ? 9 : max_nin_cap;
                bool can_split_above_6 = (u_nin < split_cap) && (best_uee >= split_floor && best_uee < 3400) &&
                                         (U[u].age >= (uint32_t)(256U << std::min(3, u_nin - 5)));
                bool can_split = (u_nin < 6 && best_uee >= 8) || can_split_above_6;

                if (u != k && best_uee <= 4000 && action < 4ULL && (!small_niche || u_nin <= 9)) {
                    int ue = U[u].err;
                    bool inv_u = (ue > 4096);
                    uint64_t r2 = hw_rng.next();
                    uint32_t v_new;
                    bool pick_peer = ((r2 & 3ULL) == 0ULL) && K > 2 && u_nin < 6;
                    if (!pick_peer) {
                        uint32_t anchor = U[u].src[(int)(r2 % (uint64_t)std::max(1, u_nin))];
                        if ((r2 & 4ULL) == 0ULL && (anchor >> 7) == EXT) {
                            int dl = (int)((r2 >> 4) % 17ULL) - 8;
                            if (dl == 0) dl = 1;
                            v_new = pack_src(EXT, (uint32_t)std::clamp((int)(anchor & 127U) + dl, 0, 127));
                        } else {
                            v_new = pack_src(EXT, ((r2 >> 8) & 1ULL) ? (uint32_t)((r2 >> 10) % 24ULL) : (uint32_t)((r2 >> 10) % 128ULL));
                        }
                    } else {
                        size_t uid = 1 + (size_t)((r2 >> 10) % (K - 1));
                        v_new = pack_src((uint32_t)uid, (uid == k) ? (uint32_t)(1ULL + ((r2 >> 20) % 15ULL)) : (((r2 >> 20) & 1ULL) ? 0U : (uint32_t)(1ULL + ((r2 >> 22) % 63ULL))));
                    }
                    bool dup = false;
                    for (int i = 0; i < u_nin; ++i) if (U[u].src[i] == v_new) { dup = true; break; }
                    if (!dup) {
                        int min_i = 0;
                        bool has_dead_impurity = false;
                        if (best_uee > 256 && u_nin >= 4 && u_nin <= 7) {
                            int min_dp = 1e9, max_dp = 0;
                            for (int i = 0; i < u_nin; ++i) {
                                int dp = wire_diff(U[u], i);
                                if (dp < min_dp) { min_dp = dp; min_i = i; }
                                if (dp > max_dp) max_dp = dp;
                            }
                            has_dead_impurity = (max_dp > 0 && min_dp * 6 < max_dp);
                        }
                        if (can_split && !has_dead_impurity && ((r2 >> 30) & 3ULL) != 0ULL) {
                            U[k].nin = (uint8_t)(u_nin + 1);
                            for (int i = 0; i < u_nin; ++i) U[k].src[i] = U[u].src[i];
                            U[k].src[u_nin] = (uint16_t)v_new;
                            uint32_t old_sz = 1U << u_nin;
                            int lo_cl = (u_nin >= 10) ? 2 : 4, hi_cl = (u_nin >= 10) ? 13 : 11;
                            if (U[k].nin <= 6) {
                                U[k].dyn_bias.clear();
                                U[k].dyn_bias.shrink_to_fit();
                                uint64_t new_lut = 0ULL;
                                for (uint32_t c = 0; c < old_sz; ++c) {
                                    int ob = U[u].get_b(c);
                                    if (inv_u) ob = 15 - ob;
                                    int nb = std::clamp(ob, lo_cl, hi_cl);
                                    U[k].bias64[c] = (uint8_t)nb;
                                    U[k].bias64[c + old_sz] = (uint8_t)nb;
                                    if (nb >= 8) new_lut |= (1ULL << c) | (1ULL << (c + old_sz));
                                }
                                U[k].lut64 = new_lut;
                            } else {
                                U[k].dyn_bias.resize(1U << U[k].nin);
                                for (uint32_t c = 0; c < old_sz; ++c) {
                                    int ob = U[u].get_b(c);
                                    if (inv_u) ob = 15 - ob;
                                    int nb = std::clamp(ob, lo_cl, hi_cl);
                                    U[k].dyn_bias[c] = (uint8_t)nb;
                                    U[k].dyn_bias[c + old_sz] = (uint8_t)nb;
                                }
                            }
                            U[k].err = (uint16_t)best_uee;
                            U[k].age = (U[k].nin <= 6) ? 256 : 0;
                            continue;
                        } else {
                            U[k] = U[u];
                            int slot = (best_uee > 256 && u_nin >= 4 && u_nin <= 7 && ((r2 % 5ULL) != 0ULL)) ? min_i : (int)((r2 >> 32) % (uint64_t)std::max(1, u_nin));
                            U[k].src[slot] = (uint16_t)v_new;
                            uint32_t sz = 1U << u_nin, sbit = 1U << slot;
                            for (uint32_t c = 0; c < sz; ++c) {
                                if (best_uee > 256) {
                                    int b0 = U[u].get_b(c & ~sbit), b1 = U[u].get_b(c | sbit);
                                    if (inv_u) { b0 = 15 - b0; b1 = 15 - b1; }
                                    U[k].set_b(c, std::clamp((b0 + b1) / 2, 4, 11));
                                } else {
                                    int nb = inv_u ? (15 - U[k].get_b(c)) : U[k].get_b(c);
                                    U[k].set_b(c, nb >= 8 ? 10 : 5);
                                }
                            }
                            U[k].err = (uint16_t)best_uee;
                            U[k].age = (U[k].nin <= 6) ? 256 : 0;
                            continue;
                        }
                    }
                }
                init_chaotic(k);
            }

            for (size_t k = 0; k < K; ++k) {
                U[k].wave_hi = (U[k].wave_hi << 1) | (U[k].wave_lo >> 63);
                U[k].wave_lo = (U[k].wave_lo << 1) | (uint64_t)U[k].pred;
                U[k].prev_pred = U[k].pred;
            }
            auto eval_unit = [&](size_t k) {
                DynUnit& uk = U[k];
                uint32_t c = 0;
                for (int i = 0; i < uk.nin; ++i) {
                    uint32_t s = uk.src[i], uid = s >> 7, lag = s & 127U;
                    uint8_t bit;
                    if (uid == EXT || uid >= K) bit = (lag < 64) ? (uint8_t)((M0 >> lag) & 1ULL) : (uint8_t)((M1 >> (lag - 64)) & 1ULL);
                    else if (lag == 0) bit = (uid < k || k == 0) ? U[uid].pred : U[uid].prev_pred;
                    else { uint32_t wl = lag - 1; bit = (wl < 64) ? (uint8_t)((U[uid].wave_lo >> wl) & 1ULL) : (uint8_t)((U[uid].wave_hi >> (wl - 64)) & 1ULL); }
                    c |= ((uint32_t)bit << i);
                }
                uk.last_c = c;
                uk.pred = uk.get_y(c);
            };
            for (size_t k = 1; k < K; ++k) eval_unit(k);
            eval_unit(0);

            int ee0 = U[0].err_eff();
            if (ee0 <= 3200) {
                if (U[0].nin >= 10) {
                    int b0 = U[0].get_b(U[0].last_c);
                    if (b0 == 7 || b0 == 8) {
                        if ((t & 31ULL) == 0ULL) {
                            best_mid = 0;
                            best_low = 0;
                            int mid_ee = 4096, low_ee = 4096;
                            for (size_t k = 1; k < K; ++k) {
                                if (U[k].age < 1024) continue;
                                int ek = U[k].err_eff();
                                if (U[k].nin <= 6 && ek < low_ee) { low_ee = ek; best_low = k; }
                                else if (U[k].nin >= 7 && U[k].nin <= 10 && ek < mid_ee) { mid_ee = ek; best_mid = k; }
                            }
                        }
                        double f = 0.0;
                        if (best_mid > 0 && U[best_mid].age >= 1024 && U[best_mid].err_eff() < 3200) {
                            int bm = U[best_mid].get_b(U[best_mid].last_c);
                            double wm = 4096.0 / (U[best_mid].err_eff() + 64.0);
                            double am = logodds[bm];
                            if (U[best_mid].err > 4096) am = -am;
                            f += wm * am;
                        }
                        if (best_low > 0 && U[best_low].age >= 1024 && U[best_low].err_eff() < 3200) {
                            int bl = U[best_low].get_b(U[best_low].last_c);
                            double wl = 4096.0 / (U[best_low].err_eff() + 64.0);
                            double al = logodds[bl];
                            if (U[best_low].err > 4096) al = -al;
                            f += wl * al;
                        }
                        if (f != 0.0) { next_pred = (f > 0.0) ? 1 : 0; continue; }
                    }
                }
                next_pred = U[0].pred;
            } else {
                if ((t & 15ULL) == 0ULL || t == 0) {
                    std::pair<int, size_t> cands[512];
                    int nc = 0;
                    cands[nc++] = {ee0, 0};
                    for (size_t k = 1; k < K; ++k) {
                        int ek = U[k].err_eff();
                        if (U[k].age >= 1024 && ek <= ee0 + 64 && ek < 3950) cands[nc++] = {ek, k};
                    }
                    std::sort(cands, cands + nc);
                    n_top = 0;
                    uint64_t used_waves[12];
                    for (int ci = 0; ci < nc && n_top < 8; ++ci) {
                        size_t idx = cands[ci].second;
                        uint64_t wk = (U[idx].err > 4096) ? ~U[idx].wave_lo : U[idx].wave_lo;
                        bool dup = false;
                        for (int j = 0; j < n_top; ++j) if (__builtin_popcountll(wk ^ used_waves[j]) < 10) { dup = true; break; }
                        if (!dup) { top_idx[n_top] = idx; used_waves[n_top] = wk; n_top++; }
                    }
                }
                double field = 0.0;
                for (int j = 0; j < n_top; ++j) {
                    size_t idx = top_idx[j];
                    int e = U[idx].err, ee = U[idx].err_eff();
                    if (idx != 0 && (U[idx].age < 1024 || ee > ee0 + 64)) continue;
                    double edge = std::max(0.0, 1.0 - ee / 4096.0);
                    double e2 = edge * edge;
                    double w = (e2 * e2) * 4096.0 / (ee + 64.0);
                    double amp = logodds[U[idx].get_b(U[idx].last_c)];
                    if (e > 4096) amp = -amp;
                    field += w * amp;
                }
                next_pred = (field > 0.0) ? 1 : ((field < 0.0) ? 0 : U[0].pred);
            }
        }
        size_t total_bits = 128;
        for (size_t k = 0; k < K; ++k) total_bits += U[k].mem_bits();
        auto t1 = std::chrono::high_resolution_clock::now();
        return {name, 100.0 * c_first / half, 100.0 * c_tail / (total - half),
                100.0 * c_last10k / 10000.0, 100.0 * c_odd / std::max<size_t>(1, n_odd),
                total_bits, std::chrono::duration<double, std::micro>(t1 - t0).count() / total};
    }
};

int main() {
    SovereignCrystalV21 engine(256, 14);
    execute_full_suite(engine, 400000);
    return 0;
}
