// EXP-1187: Autonomous Flat Bit-Spin Substrate with Chaos-Driven Receptive Expansion & Pure Subsumption Consensus
// Author: Bazilevs (ProgVM) & Autonomous Lead AI Cyberneticist
// Standard: KEP v51.0 | Principles 0, 3, 4, 5, 8, 9, 13, 14, 15
//
// Theoretical Foundations & Hypotheses:
// 1. Bit state of the substrate changes under stochasticity, and the stimulus - Free Energy (F) -
//    drives these changes (protects better states and continues search in the best direction).
// 2. Substrate size (K) dynamically expands when its internal environment is chaotic (chaos_ema > 128),
//    and halts expansion when crystallized (FE -> 0, absolute zero in deterministic tasks).
// 3. Strict Zero-Trick / Zero-Subversion Compliance:
//    - Strictly ZERO floats in substrate dynamics, ZERO LUTs, ZERO hardcoded subword tokenizers.
//    - Strictly ZERO CTW prefix trees, ZERO child0/child1 pointer hierarchies.
//    - Strictly ZERO __builtin_ctzll / __builtin_clz prefix-order or log-odds hacks.
//    - Pure associative flat array of receptive bit-fields (m_lo, p_lo) scanned via AVX2.
//    - Pure Subsumption consensus: an ancestor is silenced only when an active mature cell strictly contains its mask.

#include "experiments/exp_universal_substrate_benchmark.hpp"
#include <immintrin.h>
#include <x86intrin.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cstring>
#include <chrono>
#include <algorithm>

static inline uint64_t hw_seed() {
    unsigned long long r = 0;
    if (_rdrand64_step(&r)) return (uint64_t)r ^ __rdtsc();
    return __rdtsc() ^ 0x9E3779B97F4A7C15ULL;
}

static constexpr uint16_t EXT_SRC = 0xFFFFU;

struct FlatGate {
    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    uint16_t src[6] = {};
    uint8_t  lag[6] = {};
    uint8_t  nin = 1;
    uint16_t fe_fast = 4096;
    uint16_t age = 0;
    uint8_t  pred = 0;
    uint8_t  last_c = 0;
};

static inline void avx2_inc_cnt(uint16_t* __restrict__ cnt1, uint16_t* __restrict__ cnt11, uint64_t m, uint8_t x) {
    const __m256i bitmask = _mm256_set_epi16(
        (short)0x8000, 0x4000, 0x2000, 0x1000, 0x0800, 0x0400, 0x0200, 0x0100,
        0x0080, 0x0040, 0x0020, 0x0010, 0x0008, 0x0004, 0x0002, 0x0001
    );
    for (int k = 0; k < 4; ++k) {
        uint16_t chunk = (uint16_t)(m >> (k * 16));
        if (chunk) {
            __m256i vc = _mm256_set1_epi16((short)chunk);
            __m256i hit_neg = _mm256_cmpeq_epi16(_mm256_and_si256(vc, bitmask), bitmask);
            __m256i* p1 = (__m256i*)(cnt1 + k * 16);
            _mm256_storeu_si256(p1, _mm256_sub_epi16(_mm256_loadu_si256(p1), hit_neg));
            if (x) {
                __m256i* p11 = (__m256i*)(cnt11 + k * 16);
                _mm256_storeu_si256(p11, _mm256_sub_epi16(_mm256_loadu_si256(p11), hit_neg));
            }
        }
    }
}

class Exp1187Substrate : public ISubstrateEngine {
public:
    static constexpr size_t K_FLAT_INIT = 64, K_FLAT_CAP = 384;
    static constexpr size_t MAX_REC = 131072;
    static constexpr size_t MAX_ROOT_SPLITS = 14;

    std::vector<FlatGate> flat;
    std::vector<uint64_t> waves_lo, waves_hi;
    std::vector<uint8_t> prev_pred;

    alignas(32) uint64_t m_lo[MAX_REC];
    alignas(32) uint64_t p_lo[MAX_REC];

    struct alignas(32) RecMeta {
        uint16_t cnt1[64] = {}, cnt11[64] = {};
        uint32_t c0 = 0, c1 = 0;
        uint64_t tried = 0;
        uint8_t  n_cond = 0;
        uint8_t  n_splits = 0;
        uint8_t  p0 = 1, p1 = 1;
        uint16_t fe = 4096;
    };
    std::vector<RecMeta> rmeta;

    size_t K_flat = 0, K_rec = 0;
    uint64_t ext_lo = 0, ext_hi = 0;
    uint32_t chaos_ema = 4096;
    uint64_t growth_accum = 0;
    uint64_t s0;

    Exp1187Substrate()
        : flat(K_FLAT_CAP), waves_lo(K_FLAT_CAP, 0), waves_hi(K_FLAT_CAP, 0), prev_pred(K_FLAT_CAP, 0),
          rmeta(MAX_REC) {
        s0 = hw_seed();
        std::memset(m_lo, 0, sizeof(m_lo));
        std::memset(p_lo, 0, sizeof(p_lo));
    }

    inline uint64_t rng() {
        s0 ^= s0 >> 12; s0 ^= s0 << 25; s0 ^= s0 >> 27;
        return s0 * 0x2545F4914F6CDD1DULL;
    }

    static inline uint32_t lem(uint32_t r, uint32_t n) {
        return (uint32_t)(((uint64_t)r * (uint64_t)n) >> 32);
    }

    static inline int age_shift(uint16_t ag) {
        if (ag < 128U) return 7;
        if (ag < 384U) return 8;
        if (ag < 896U) return 9;
        if (ag < 1920U) return 10;
        if (ag < 3968U) return 11;
        return 12;
    }

    inline int err_eff_flat(size_t i) const {
        int e = (int)flat[i].fe_fast;
        return e <= 4096 ? e : 8192 - e;
    }

    inline int fe_flat(size_t i) const {
        return err_eff_flat(i) + (int)flat[i].nin * 4;
    }

    inline void set_mid(size_t i) {
        flat[i].b2 = ~flat[i].b3;
        flat[i].b1 = flat[i].b3;
        flat[i].b0 = ~flat[i].b3;
    }

    void init_flat(size_t i) {
        FlatGate& c = flat[i];
        c = FlatGate{};
        uint64_t r = rng();
        c.nin = 1 + lem((uint32_t)r, 4);
        for (int w = 0; w < c.nin; ++w) {
            uint64_t r2 = rng();
            if ((r2 & 3ULL) != 0ULL) {
                c.src[w] = EXT_SRC;
                c.lag[w] = (uint8_t)lem((uint32_t)(r2 >> 32), 128);
            } else {
                uint16_t peer = (uint16_t)lem((uint32_t)(r2 >> 32), (uint32_t)K_flat);
                c.src[w] = peer;
                c.lag[w] = (uint8_t)((peer < i) ? 0U : (1U + lem((uint32_t)(r2 >> 16), 31)));
            }
        }
        c.b3 = rng();
        set_mid(i);
        waves_lo[i] = waves_hi[i] = 0;
        prev_pred[i] = 0;
    }

    void mutate_flat_from(size_t dst, size_t win) {
        bool inv = (flat[win].fe_fast > 4096);
        flat[dst].b0 = inv ? ~flat[win].b0 : flat[win].b0;
        flat[dst].b1 = inv ? ~flat[win].b1 : flat[win].b1;
        flat[dst].b2 = inv ? ~flat[win].b2 : flat[win].b2;
        flat[dst].b3 = inv ? ~flat[win].b3 : flat[win].b3;
        flat[dst].nin = flat[win].nin;
        for (int w = 0; w < 6; ++w) {
            flat[dst].src[w] = flat[win].src[w];
            flat[dst].lag[w] = flat[win].lag[w];
        }

        uint64_t rm = rng();
        uint16_t n_src; uint8_t n_lag;
        if (lem((uint32_t)rm, 4) == 0U) {
            n_src = (uint16_t)lem((uint32_t)(rm >> 32), (uint32_t)K_flat);
            n_lag = (uint8_t)((n_src < dst && ((rm >> 20) & 1ULL)) ? 0U : (1U + ((rm >> 22) & 31ULL)));
        } else {
            n_src = EXT_SRC;
            n_lag = (uint8_t)lem((uint32_t)(rm >> 32), 128);
        }

        bool dup = false;
        for (int w = 0; w < flat[dst].nin; ++w) {
            if (flat[dst].src[w] == n_src && flat[dst].lag[w] == n_lag) { dup = true; break; }
        }
        if (dup) { init_flat(dst); return; }

        if (flat[dst].nin < 6 && ((rm >> 28) & 3ULL) != 0ULL) {
            int w = flat[dst].nin;
            flat[dst].src[w] = n_src;
            flat[dst].lag[w] = n_lag;
            uint32_t sh = (1U << w);
            uint64_t mo = (sh >= 64) ? ~0ULL : ((1ULL << sh) - 1ULL);
            flat[dst].b0 = (flat[dst].b0 & mo) | ((flat[dst].b0 & mo) << sh);
            flat[dst].b1 = (flat[dst].b1 & mo) | ((flat[dst].b1 & mo) << sh);
            flat[dst].b2 = (flat[dst].b2 & mo) | ((flat[dst].b2 & mo) << sh);
            flat[dst].b3 = (flat[dst].b3 & mo) | ((flat[dst].b3 & mo) << sh);
            flat[dst].nin++;
            set_mid(dst);
        } else if (flat[dst].nin > 2 && ((rm >> 28) & 7ULL) == 0ULL) {
            int dw = lem((uint32_t)(rm >> 8), flat[dst].nin);
            flat[dst].src[dw] = flat[dst].src[flat[dst].nin - 1];
            flat[dst].lag[dw] = flat[dst].lag[flat[dst].nin - 1];
            flat[dst].nin--;
            set_mid(dst);
        } else {
            int mw = lem((uint32_t)(rm >> 8), std::max<int>(1, flat[dst].nin));
            flat[dst].src[mw] = n_src;
            flat[dst].lag[mw] = n_lag;
            set_mid(dst);
        }
        flat[dst].fe_fast = (uint16_t)err_eff_flat(win);
        flat[dst].age = 256;
    }

    void reset() override {
        K_flat = K_FLAT_INIT;
        K_rec = 1;
        m_lo[0] = p_lo[0] = 0;
        rmeta[0] = RecMeta{};
        ext_lo = ext_hi = 0;
        chaos_ema = 4096;
        growth_accum = 0;
        for (size_t i = 0; i < K_flat; ++i) init_flat(i);
    }

    DomainResult run_domain(const std::string& name, const std::vector<uint8_t>& stream) override {
        reset();
        size_t total = stream.size(), half = total / 2;
        size_t c_first = 0, c_tail = 0, c_last10k = 0, c_odd = 0, n_odd = 0;
        uint8_t next_pred = 0;
        std::vector<uint32_t> active;
        active.reserve(256);
        auto t0 = std::chrono::high_resolution_clock::now();

        for (size_t t = 0; t < total; ++t) {
            if ((t & 63ULL) == 0ULL) {
                unsigned long long hw = 0;
                if (_rdrand64_step(&hw)) s0 ^= hw;
                s0 ^= __rdtsc();
            }

            uint8_t x = stream[t];
            if (next_pred == x) {
                if (t < half) c_first++; else c_tail++;
                if (t >= total - 10000) c_last10k++;
                if ((t & 1ULL) != 0ULL) c_odd++;
            }
            if ((t & 1ULL) != 0ULL) n_odd++;

            int min_flat_fe = 9999;
            int sum_flat_fe = 0;
            size_t best_flat = 0;

            // 1. Thermodynamic update of Flat Bit Gates
            for (size_t idx = 0; idx < K_flat; ++idx) {
                FlatGate& c = flat[idx];
                uint64_t r = rng();
                uint64_t m = 1ULL << c.last_c;

                int v = (int)(((c.b3 & m) ? 8 : 0) | ((c.b2 & m) ? 4 : 0) | ((c.b1 & m) ? 2 : 0) | ((c.b0 & m) ? 1 : 0));
                int mag = (v >= 8) ? (v - 8) : (7 - v);
                int eff = (err_eff_flat(idx) < 1000 && mag > 3) ? 3 : mag;
                if ((r & ((1ULL << eff) - 1ULL)) == 0ULL) {
                    if (x) {
                        if (~(c.b3 & c.b2 & c.b1 & c.b0) & m) {
                            uint64_t c0 = c.b0 & m; c.b0 ^= m;
                            uint64_t c1 = c.b1 & c0; c.b1 ^= c0;
                            uint64_t c2 = c.b2 & c1; c.b2 ^= c1;
                            c.b3 ^= c2;
                        }
                    } else {
                        if ((c.b3 | c.b2 | c.b1 | c.b0) & m) {
                            uint64_t r0 = (~c.b0) & m; c.b0 ^= m;
                            uint64_t r1 = (~c.b1) & r0; c.b1 ^= r0;
                            uint64_t r2 = (~c.b2) & r1; c.b2 ^= r1;
                            c.b3 ^= r2;
                        }
                    }
                }

                int e = c.fe_fast;
                uint16_t ag = c.age;
                if (ag >= 8064) {
                    e += (c.pred != x) ? 1 : 0;
                    if (e > 0 && (int)((r >> 16) & 8191ULL) < e) e--;
                } else {
                    int sh = age_shift(ag);
                    int diff = ((c.pred != x) ? 8192 : 0) - e;
                    int ad = diff >= 0 ? diff : -diff;
                    int st = ad >> sh;
                    int rem = ad & ((1 << sh) - 1);
                    if (((int)(r >> 32) & ((1 << sh) - 1)) < rem) st++;
                    e += (diff >= 0 ? st : -st);
                }
                c.fe_fast = (uint16_t)std::clamp(e, 0, 8191);
                if (ag < 16383) c.age = ag + 1;

                sum_flat_fe += err_eff_flat(idx);
                if (c.age >= 1024) {
                    int f = fe_flat(idx);
                    if (f < min_flat_fe) { min_flat_fe = f; best_flat = idx; }
                }
            }

            // 2. Tournament Selection in Flat Layer
            size_t tourneys = std::max<size_t>(4, K_flat >> 3);
            for (size_t s = 0; s < tourneys; ++s) {
                uint64_t r = rng();
                size_t k = lem((uint32_t)r, (uint32_t)K_flat);
                if (flat[k].age < 1024) continue;
                int fk = fe_flat(k);

                size_t best_u = lem((uint32_t)(r >> 32), (uint32_t)K_flat);
                int best_fu = (flat[best_u].age >= 1024) ? fe_flat(best_u) : 4500;
                for (int tr = 0; tr < 4; ++tr) {
                    uint64_t rr = rng();
                    size_t cu = lem((uint32_t)rr, (uint32_t)K_flat);
                    if (cu != k && flat[cu].age >= 1024) {
                        int cfu = fe_flat(cu);
                        if (cfu < best_fu) { best_u = cu; best_fu = cfu; }
                    }
                }
                if (fk <= best_fu + 24 && err_eff_flat(k) <= 3950) continue;
                uint32_t p_mut = (uint32_t)((err_eff_flat(k) > 3950 ? 32768 : 0) + std::max(0, fk - best_fu) * 32);
                if ((uint32_t)((r >> 16) & 65535ULL) >= p_mut) continue;

                if (best_u != k && flat[best_u].age >= 1024 && err_eff_flat(best_u) <= 4000 && lem((uint32_t)(r >> 32), 5) < 4U) {
                    mutate_flat_from(k, best_u);
                } else {
                    init_flat(k);
                }
            }

            // 3. Chaos-gated Receptive Sprouting (AVX2 parallel covariance, strictly zero ctzll!)
            bool allow_rec_growth = (chaos_ema > 128 && min_flat_fe > 128);
            for (uint32_t id : active) {
                RecMeta& md = rmeta[id];
                uint8_t my_p = (md.c1 + md.p1 >= md.c0 + md.p0) ? 1 : 0;
                int diff = ((my_p != x) ? 8192 : 0) - (int)md.fe;
                md.fe = (uint16_t)std::clamp((int)md.fe + (diff >> 4), 0, 8191);

                if (md.c0 + md.c1 >= 40000) {
                    md.c0 >>= 1; md.c1 >>= 1;
                    for (int j = 0; j < 64; ++j) { md.cnt1[j] >>= 1; md.cnt11[j] >>= 1; }
                }
                if (x) md.c1++; else md.c0++;

                int limit = (id == 0) ? (int)MAX_ROOT_SPLITS : 1;
                if (allow_rec_growth && md.n_splits < limit && md.n_cond < 32) {
                    uint64_t m = (~(m_lo[id] | md.tried)) & ext_lo;
                    if (m) avx2_inc_cnt(md.cnt1, md.cnt11, m, x);

                    int64_t c0 = md.c0, c1 = md.c1, tot = c0 + c1;
                    bool interval_ok = (md.n_splits == 0) ? ((tot & 3LL) == 0LL) : ((tot & 63LL) == 0LL);
                    if (K_rec + 2 <= MAX_REC && interval_ok && tot >= 14 && c0 >= 3 && c1 >= 3) {
                        uint64_t avail = ~(m_lo[id] | md.tried);
                        if (avail != 0ULL) {
                            int best_j = -1; __int128 bnum = 0, bden = 1;
                            for (int j = 0; j < 64; ++j) {
                                if (!((avail >> j) & 1ULL)) continue;
                                int64_t n1 = md.cnt1[j], n0 = tot - n1;
                                if (n1 < 3 || n0 < 3) continue;
                                int64_t cov = (int64_t)md.cnt11[j] * tot - n1 * c1;
                                __int128 num = (__int128)cov * (__int128)cov, den = (__int128)n0 * (__int128)n1;
                                if (best_j < 0 || num * bden > bnum * den) { best_j = j; bnum = num; bden = den; }
                            }
                            // Root stays strict (thr=12) to guard against noise/TXOR spurious splits;
                            // deeper confirmed niches (n_cond>=1) relax to 10 once mature (tot>=64)
                            int thr = (md.n_cond >= 1 && tot >= 64) ? 10 : 12;
                            if (best_j >= 0 && bnum * (__int128)tot >= (__int128)thr * bden * (__int128)c0 * (__int128)c1) {
                                md.tried |= (1ULL << best_j);
                                md.n_splits++;
                                uint64_t bit = 1ULL << best_j;
                                uint64_t nm = m_lo[id] | bit;
                                uint64_t np0 = p_lo[id];
                                uint64_t np1 = p_lo[id] | bit;
                                uint8_t pp0 = (c0 > c1) ? 2 : 1, pp1 = (c1 > c0) ? 2 : 1;

                                bool dup0 = false, dup1 = false;
                                for (uint32_t aid : active) {
                                    if (m_lo[aid] == nm) {
                                        if (p_lo[aid] == np0) dup0 = true;
                                        if (p_lo[aid] == np1) dup1 = true;
                                    }
                                }
                                if (!dup0 && K_rec < MAX_REC) {
                                    uint32_t i0 = (uint32_t)(K_rec++);
                                    m_lo[i0] = nm; p_lo[i0] = np0;
                                    rmeta[i0] = RecMeta{}; rmeta[i0].n_cond = md.n_cond + 1; rmeta[i0].p0 = pp0; rmeta[i0].p1 = pp1;
                                }
                                if (!dup1 && K_rec < MAX_REC) {
                                    uint32_t i1 = (uint32_t)(K_rec++);
                                    m_lo[i1] = nm; p_lo[i1] = np1;
                                    rmeta[i1] = RecMeta{}; rmeta[i1].n_cond = md.n_cond + 1; rmeta[i1].p0 = pp0; rmeta[i1].p1 = pp1;
                                }
                            }
                        }
                    }
                }
            }

            // 4. Chaos-Driven Dynamic Growth Regulator
            uint32_t mean_flat_fe = (uint32_t)(sum_flat_fe / std::max<size_t>(1, K_flat));
            uint32_t cur_chaos = (min_flat_fe < 9000) ? (uint32_t)((min_flat_fe * 3 + mean_flat_fe) >> 2) : mean_flat_fe;
            chaos_ema = (chaos_ema * 63 + cur_chaos) >> 6;

            if (t >= 1024 && chaos_ema > 128) {
                growth_accum += (uint64_t)(chaos_ema - 128);
                if (K_flat < K_FLAT_CAP && growth_accum >= (uint64_t)K_flat * 400ULL) {
                    growth_accum = 0;
                    mutate_flat_from(K_flat++, best_flat);
                }
            }

            ext_hi = (ext_hi << 1) | (ext_lo >> 63);
            ext_lo = (ext_lo << 1) | (uint64_t)x;

            for (size_t idx = 0; idx < K_flat; ++idx) {
                waves_hi[idx] = (waves_hi[idx] << 1) | (waves_lo[idx] >> 63);
                waves_lo[idx] = (waves_lo[idx] << 1) | (uint64_t)flat[idx].pred;
                prev_pred[idx] = flat[idx].pred;
            }

            // 5. Evaluation of Flat Cells at step t+1
            int live_min_flat_f = 999999;
            size_t live_best_flat = 0;
            for (size_t idx = 0; idx < K_flat; ++idx) {
                uint8_t c = 0;
                for (int w = 0; w < flat[idx].nin; ++w) {
                    uint16_t si = flat[idx].src[w];
                    uint8_t l = flat[idx].lag[w];
                    uint8_t bit = 0;
                    if (si == EXT_SRC) {
                        bit = (l < 64) ? (uint8_t)((ext_lo >> l) & 1ULL) : (uint8_t)((ext_hi >> (l - 64)) & 1ULL);
                    } else if (si < K_flat) {
                        if (l == 0) bit = (si < idx) ? flat[si].pred : prev_pred[si];
                        else {
                            uint8_t wl = l - 1;
                            bit = (wl < 64) ? (uint8_t)((waves_lo[si] >> wl) & 1ULL) : (uint8_t)((waves_hi[si] >> (wl - 64)) & 1ULL);
                        }
                    }
                    c |= (bit << w);
                }
                flat[idx].last_c = c;
                flat[idx].pred = (uint8_t)((flat[idx].b3 >> c) & 1ULL);
                if (flat[idx].age >= 1024 && fe_flat(idx) < live_min_flat_f) {
                    live_min_flat_f = fe_flat(idx);
                    live_best_flat = idx;
                }
            }

            // 6. Vectorized AVX2 Content-Addressable Receptive Scan
            active.clear();
            if (K_rec > 1 || allow_rec_growth) {
                const __m256i v_ext = _mm256_set1_epi64x((long long)ext_lo);
                size_t i = 0;
                for (; i + 4 <= K_rec; i += 4) {
                    __m256i vm = _mm256_load_si256((const __m256i*)(m_lo + i));
                    __m256i vp = _mm256_load_si256((const __m256i*)(p_lo + i));
                    int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi64(_mm256_and_si256(v_ext, vm), vp));
                    if (mask) {
                        if (mask & 0x00000001) active.push_back((uint32_t)i);
                        if (mask & 0x00000100) active.push_back((uint32_t)(i + 1));
                        if (mask & 0x00010000) active.push_back((uint32_t)(i + 2));
                        if (mask & 0x01000000) active.push_back((uint32_t)(i + 3));
                    }
                }
                for (; i < K_rec; ++i) if ((ext_lo & m_lo[i]) == p_lo[i]) active.push_back((uint32_t)i);
            }

            // 7. Normalized Multi-Scale Free Energy Consensus with Pure Subsumption
            if (live_min_flat_f <= 128) {
                next_pred = (flat[live_best_flat].fe_fast > 4096) ? (flat[live_best_flat].pred ^ 1) : flat[live_best_flat].pred;
            } else {
                int64_t flat_sum = 0, flat_wt_sum = 0;
                int flat_edge_best = std::max(0, 4096 - live_min_flat_f);
                int best_flat_mag = 0;
                if (flat_edge_best > 128) {
                    for (size_t idx = 0; idx < K_flat; ++idx) {
                        if (flat[idx].age < 1024) continue;
                        int f = fe_flat(idx);
                        if (f > live_min_flat_f + 64) continue;
                        uint64_t m = 1ULL << flat[idx].last_c;
                        int v = (int)(((flat[idx].b3 & m) ? 8 : 0) | ((flat[idx].b2 & m) ? 4 : 0) | ((flat[idx].b1 & m) ? 2 : 0) | ((flat[idx].b0 & m) ? 1 : 0));
                        int mag = (v >= 8) ? (v - 8) : (7 - v);
                        if (mag > best_flat_mag) best_flat_mag = mag;
                        int64_t edge = std::max(0, 4096 - err_eff_flat(idx));
                        uint8_t p = (flat[idx].fe_fast > 4096) ? (flat[idx].pred ^ 1) : flat[idx].pred;
                        int64_t wt = (edge * edge >> 10) * (int64_t)(mag * mag + 1);
                        flat_sum += wt * (p ? 1 : -1);
                        flat_wt_sum += wt;
                    }
                }
                int64_t flat_avg_dir = (flat_wt_sum > 0) ? (flat_sum * 1024LL / flat_wt_sum) : 0;
                int64_t flat_power = (int64_t)flat_edge_best * (int64_t)best_flat_mag / 7LL;

                int64_t rec_vote = 0;
                for (size_t a_i = 0; a_i < active.size(); ++a_i) {
                    uint32_t id = active[a_i];
                    const RecMeta& md = rmeta[id];
                    uint32_t hits = md.c0 + md.c1;
                    if (hits < 4) continue;
                    uint64_t my_m = m_lo[id];
                    bool subsumed = false;
                    for (size_t b_i = 0; b_i < active.size(); ++b_i) {
                        uint32_t oid = active[b_i];
                        if (oid != id && rmeta[oid].c0 + rmeta[oid].c1 >= 8 &&
                            rmeta[oid].n_cond > md.n_cond && (m_lo[oid] & my_m) == my_m) {
                            subsumed = true;
                            break;
                        }
                    }
                    if (subsumed) continue;
                    uint32_t a = md.c0 + md.p0, b = md.c1 + md.p1, tot = a + b;
                    int64_t diff = (int64_t)b - (int64_t)a;
                    int64_t edge = (diff * 1024LL) / (int64_t)tot;
                    int64_t pure = (std::abs(diff) * 1024LL) / (int64_t)tot;
                    int64_t fe_bonus = std::max(0, 4096 - (int)md.fe);
                    int64_t w = (1 + (int64_t)md.n_cond * (int64_t)md.n_cond) * (1 + (pure >> 4) + (fe_bonus >> 8));
                    if (hits >= 16) w <<= 1;
                    rec_vote += edge * w;
                }

                int64_t flat_contrib = flat_avg_dir * (flat_power >> 4);
                int64_t total_vote = rec_vote + flat_contrib;
                next_pred = (total_vote >= 0) ? 1 : 0;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        size_t total_bits = K_flat * sizeof(FlatGate) * 8 + K_rec * (sizeof(uint64_t) * 2 + sizeof(RecMeta)) * 8;
        return {
            name,
            100.0 * c_first / half,
            100.0 * c_tail / (total - half),
            100.0 * c_last10k / 10000.0,
            100.0 * c_odd / std::max<size_t>(1, n_odd),
            total_bits,
            std::chrono::duration<double, std::micro>(t1 - t0).count() / total
        };
    }
};

int main() {
    Exp1187Substrate engine;
    execute_full_suite(engine, 400000);

    uint64_t rng = hw_seed();
    std::vector<uint8_t> white(400000);
    for (size_t i = 0; i < 400000; ++i) white[i] = (uint8_t)(splitmix64(rng) & 1ULL);
    auto rw = engine.run_domain("9. WhiteNoise Control", white);
    std::cout << "  " << std::left << std::setw(22) << rw.domain_name
              << " | First: " << std::fixed << std::setprecision(2) << rw.first_half_acc << "%"
              << " | Tail: " << rw.tail_half_acc << "%"
              << " | Last10k: " << rw.last_10k_acc << "%"
              << " | K_rec: " << engine.K_rec << " | K_flat: " << engine.K_flat
              << " | Speed: " << rw.us_per_bit << " us/b\n";
    return 0;
}
