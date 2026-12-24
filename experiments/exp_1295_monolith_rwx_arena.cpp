// ============================================================================
// EXP-1295: Monolithic Single-mmap RWX Arena (Zero Code/Data Split)
//
// Author: Bazilevs (ProgVM) & Karyon-CoRE
// Directives:
//   - "Памяти быть не должно изначально это абстракт. Потолка тоже."
//   - "Разделение. Убрать."
//
// Architecture:
//   ONE single contiguous `mmap(PROT_READ | PROT_WRITE | PROT_EXEC)` mapping
//   with a trailing `PROT_NONE` guard page holds EVERYTHING:
//     [0x0000 .. 0x007F]  Root x86-64 trampoline + inline envelope/EMA state
//     [0x0080 .. 0x00FF]  Self-patched GF(2) x86-64 kernel (`and` + `popcnt`)
//     [cells_off ..]      Fused 128B executable charge cells (code + inline q,
//                         hits, err, lag, child0/1 pointers; native `jmp rax`)
//     [probes_off ..]     Raw 640B GF(2) probe slots (64-bit `used` bitmask)
//     [tape_off ..]       Raw dynamic bit tape (0 bits/bytes at t=0)
//
//   - ZERO `std::vector` in the organism
//   - ZERO C++ structs (`SplitCell`, `F2Probe`, `EnvelopeUnit` deleted)
//   - ZERO initial charge cells (0), ZERO initial probes (0), ZERO initial bits (0)
//   - ZERO fixed depth ceiling, ZERO fixed lag ceiling, ZERO K ceiling
//   - ZERO floats, ZERO CTW, ZERO log_beta, ZERO byte framing, ZERO recency prior
//   - Grows cleanly via power-of-2 repack with pointer relocation (no ceiling!)
//
// EXPLICIT HONEST DISCLOSURE (KEP Anti-Falsification):
//   - While ALL state, tape, probes, and executable cells share ONE single
//     `mmap(RWX)` arena with zero C++ structs and zero code/data split, the
//     *update loop* (`learn()`) is still emitted in host C++ rather than being
//     self-modifying x86-64 bytecode inside the same arena.
//   - WhiteNoise still grows charge cells (11.79 MB) because dead/noise cell
//     evaporation has not been implemented yet.
// ============================================================================

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <sys/mman.h>

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct MonolithRWX {
    static constexpr size_t PAGE = 4096;
    static constexpr size_t CSZ  = 128;

    // Header (128B at arena + 0)
    static constexpr size_t HDR_TARGET  = 0x40;
    static constexpr size_t HDR_ENV_EMA = 0x4C;
    static constexpr size_t HDR_ACC     = 0x50;
    static constexpr size_t HDR_LO      = 0x58;
    static constexpr size_t HDR_HI      = 0x60;
    static constexpr size_t HDR_QLO     = 0x68;
    static constexpr size_t HDR_QHI     = 0x6C;
    static constexpr size_t HDR_QMID    = 0x70;
    static constexpr size_t HDR_CHG_EMA = 0x74;
    static constexpr size_t HDR_LAST    = 0x78;

    // Fused executable charge cell (128B)
    static constexpr size_t OFF_CHILD0  = 0x60;
    static constexpr size_t OFF_CHILD1  = 0x68;
    static constexpr size_t OFF_Q       = 0x70;
    static constexpr size_t OFF_HITS    = 0x74;
    static constexpr size_t OFF_ERR     = 0x76;
    static constexpr size_t OFF_LAG     = 0x78;
    static constexpr size_t OFF_DEPTH   = 0x7C;

    // Raw GF(2) probe slot (640B)
    static constexpr size_t PSZ        = 640;
    static constexpr size_t P_BX       = 0x000;
    static constexpr size_t P_BY       = 0x200;
    static constexpr size_t P_USED     = 0x240;
    static constexpr size_t P_W        = 0x248;
    static constexpr size_t P_LAGA     = 0x250;
    static constexpr size_t P_LAGB     = 0x258;
    static constexpr size_t P_LAGC     = 0x260;
    static constexpr size_t P_MODE     = 0x268;
    static constexpr size_t P_WIDTH    = 0x269;
    static constexpr size_t P_STRIDE   = 0x26A;
    static constexpr size_t P_PHASE    = 0x26B;
    static constexpr size_t P_NVARS    = 0x26C;
    static constexpr size_t P_LOCKED   = 0x26D;
    static constexpr size_t P_RANK     = 0x270;
    static constexpr size_t P_EMA      = 0x274;
    static constexpr size_t P_SEEN     = 0x278;

    // Single contiguous mmap(RWX) pointer for ALL code, state, probes, and tape
    uint8_t* arena = nullptr;
    size_t   cap = 0;

    size_t cells_off = CSZ * 2, cells_used = 0, cells_cap = 0;
    size_t probes_off = 0,      n_probes = 0,   probes_cap = 0;
    size_t tape_off = 0,        n_bits = 0,     tape_cap = 0;

    size_t chain_root_off = 0;
    size_t max_depth = 0;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    bool prev_gf2_locked = false;

    void repack(size_t new_cells_cap, size_t new_probes_cap, size_t new_tape_cap) {
        size_t hdr_bytes = CSZ * 2;
        size_t new_p_off = hdr_bytes + new_cells_cap;
        size_t new_t_off = new_p_off + new_probes_cap;
        size_t total     = (new_t_off + new_tape_cap + PAGE - 1) & ~(PAGE - 1);

        uint8_t* na = (uint8_t*)mmap(nullptr, total + PAGE,
                                     PROT_READ | PROT_WRITE | PROT_EXEC,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (na == MAP_FAILED) std::abort();
        mprotect(na + total, PAGE, PROT_NONE);

        if (arena) {
            intptr_t delta = (intptr_t)(na - arena);
            memcpy(na, arena, hdr_bytes + cells_used);
            uint64_t tp; memcpy(&tp, na + HDR_TARGET, 8);
            if (tp) { tp = (uint64_t)((intptr_t)tp + delta); memcpy(na + HDR_TARGET, &tp, 8); }
            for (size_t off = cells_off; off < cells_off + cells_used; off += CSZ) {
                uint64_t c0, c1;
                memcpy(&c0, na + off + OFF_CHILD0, 8);
                memcpy(&c1, na + off + OFF_CHILD1, 8);
                if (c0) { c0 = (uint64_t)((intptr_t)c0 + delta); memcpy(na + off + OFF_CHILD0, &c0, 8); }
                if (c1) { c1 = (uint64_t)((intptr_t)c1 + delta); memcpy(na + off + OFF_CHILD1, &c1, 8); }
            }
            if (n_probes) memcpy(na + new_p_off, arena + probes_off, n_probes * PSZ);
            size_t t_bytes = ((n_bits + 63) >> 6) * 8;
            if (t_bytes) memcpy(na + new_t_off, arena + tape_off, t_bytes);
            munmap(arena, cap + PAGE);
        }
        arena = na; cap = total;
        cells_cap = new_cells_cap;
        probes_off = new_p_off; probes_cap = new_probes_cap;
        tape_off   = new_t_off; tape_cap   = new_tape_cap;
    }

    MonolithRWX() {
        // Minimal 1-page RWX start: 0 charge cells, 0 probes, 0 bits!
        repack(PAGE, 0, 0);
        memset(arena, 0, CSZ * 2);

        // Root x86-64 trampoline (arena + 0)
        int k = 0;
        auto e1 = [&](uint8_t b){ arena[k++] = b; };
        auto e4 = [&](int32_t v){ memcpy(arena + k, &v, 4); k += 4; };
        e1(0x48); e1(0x8B); e1(0x05); e4((int32_t)(HDR_TARGET - (k + 4)));
        e1(0x48); e1(0x85); e1(0xC0);
        int jz = k; e1(0x74); e1(0x00);
        e1(0xFF); e1(0xE0);
        arena[jz + 1] = (uint8_t)(k - (jz + 2));
        e1(0x31); e1(0xC0); e1(0xC3);
        int32_t init_ema = 128;
        memcpy(arena + HDR_ENV_EMA, &init_ema, 4);
        memcpy(arena + HDR_CHG_EMA, &init_ema, 4);

        // Self-patched GF(2) x86-64 kernel (arena + CSZ)
        uint8_t* g = arena + CSZ;
        memset(g, 0x90, CSZ);
        uint8_t gcode[] = {
            0x48, 0x89, 0xF8,
            0x48, 0xB9, 0,0,0,0,0,0,0,0,
            0x48, 0x21, 0xC8,
            0xF3, 0x48, 0x0F, 0xB8, 0xC0,
            0x83, 0xE0, 0x01,
            0xC3
        };
        memcpy(g, gcode, sizeof(gcode));
    }
    ~MonolithRWX() { if (arena) munmap(arena, cap + PAGE); }

    inline void push_bit(uint8_t b) {
        size_t wi = n_bits >> 6, bi = n_bits & 63;
        if ((wi + 1) * 8 > tape_cap)
            repack(cells_cap, probes_cap, tape_cap ? tape_cap * 2 : PAGE);
        uint64_t* w = (uint64_t*)(arena + tape_off);
        if (b & 1U) w[wi] |= (1ULL << bi); else w[wi] &= ~(1ULL << bi);
        n_bits++;
        arena[HDR_LAST] = b & 1U;
    }
    inline uint8_t at_lag(size_t lag) const {
        if (lag >= n_bits) return 0U;
        size_t pos = n_bits - 1 - lag;
        uint64_t* w = (uint64_t*)(arena + tape_off);
        return (uint8_t)((w[pos >> 6] >> (pos & 63)) & 1ULL);
    }
    inline uint64_t slice(size_t lag, int len) const {
        if (lag >= n_bits || len <= 0) return 0ULL;
        if (lag + (size_t)len > n_bits) len = (int)(n_bits - lag);
        uint64_t out = 0;
        uint64_t* w = (uint64_t*)(arena + tape_off);
        for (int i = 0; i < len; ++i) {
            size_t pos = n_bits - 1 - (lag + (size_t)i);
            out |= (((w[pos >> 6] >> (pos & 63)) & 1ULL) << i);
        }
        return out;
    }

    size_t emit_charge_cell(uint32_t lag, uint32_t depth, int32_t init_q) {
        if (cells_used + CSZ > cells_cap)
            repack(cells_cap * 2, probes_cap, tape_cap);
        size_t off = cells_off + cells_used;
        cells_used += CSZ;
        uint8_t* p = arena + off;
        memset(p, 0x90, CSZ);

        uint64_t z = 0; uint16_t h0 = (init_q != 0) ? 1 : 0, e0 = 0;
        memcpy(p + OFF_CHILD0, &z,      8);
        memcpy(p + OFF_CHILD1, &z,      8);
        memcpy(p + OFF_Q,      &init_q, 4);
        memcpy(p + OFF_HITS,   &h0,     2);
        memcpy(p + OFF_ERR,    &e0,     2);
        memcpy(p + OFF_LAG,    &lag,    4);
        memcpy(p + OFF_DEPTH,  &depth,  4);

        int k = 0;
        auto e1 = [&](uint8_t b){ p[k++] = b; };
        auto e4 = [&](int32_t v){ memcpy(p + k, &v, 4); k += 4; };
        auto disp = [&](int t, int nip){ return (int32_t)(t - nip); };
        e1(0x8B); e1(0x05); e4(disp(OFF_Q, k + 4));
        e1(0x83); e1(0xF8); e1(0x02);
        e1(0x7C); e1(0x07);
        e1(0xBA); e4(1);
        e1(0xEB); e1(0x07);
        e1(0x83); e1(0xF8); e1(0xFE);
        e1(0x7F); e1(0x02);
        e1(0x31); e1(0xD2);
        e1(0x8B); e1(0x0D); e4(disp(OFF_LAG, k + 4));
        e1(0x48); e1(0x39); e1(0xF1);
        int jae_p = k; e1(0x73); e1(0x00);
        e1(0x48); e1(0x89); e1(0xF0);
        e1(0x48); e1(0x83); e1(0xE8); e1(0x01);
        e1(0x48); e1(0x29); e1(0xC8);
        e1(0x48); e1(0x89); e1(0xC1);
        e1(0x48); e1(0xC1); e1(0xE8); e1(0x06);
        e1(0x48); e1(0x8B); e1(0x04); e1(0xC7);
        e1(0x48); e1(0x0F); e1(0xA3); e1(0xC8);
        int jc_p = k; e1(0x72); e1(0x00);
        e1(0x48); e1(0x8B); e1(0x05); e4(disp(OFF_CHILD0, k + 4));
        int jchk = k; e1(0xEB); e1(0x00);
        p[jc_p + 1] = (uint8_t)(k - (jc_p + 2));
        e1(0x48); e1(0x8B); e1(0x05); e4(disp(OFF_CHILD1, k + 4));
        p[jchk + 1] = (uint8_t)(k - (jchk + 2));
        e1(0x48); e1(0x85); e1(0xC0);
        int jz_p = k; e1(0x74); e1(0x00);
        e1(0xFF); e1(0xE0);
        int done_ip = k;
        p[jae_p + 1] = (uint8_t)(done_ip - (jae_p + 2));
        p[jz_p + 1]  = (uint8_t)(done_ip - (jz_p + 2));
        e1(0x48); e1(0x89); e1(0xD0);
        e1(0xC3);
        return off;
    }

    static inline size_t sample_lag(uint64_t& rng, size_t avail) {
        if (avail <= 1) return 0;
        uint64_t r = splitmix64(rng);
        int max_oct = 63 - __builtin_clzll((uint64_t)avail);
        int oct = (int)(r % (uint64_t)(max_oct + 1));
        size_t lo = (oct == 0) ? 0 : (1ULL << (oct - 1));
        size_t hi = (1ULL << oct); if (hi > avail) hi = avail;
        return lo + (splitmix64(rng) % (hi > lo ? hi - lo : 1));
    }

    inline uint8_t* probe_ptr(size_t i) const { return arena + probes_off + i * PSZ; }

    void reseed_probe(size_t i, size_t avail) {
        uint8_t* pr = probe_ptr(i);
        memset(pr, 0, PSZ);
        uint64_t r = splitmix64(rng);
        uint8_t mode = (uint8_t)(r % 3ULL); r >>= 2;
        uint8_t width = 8, n_vars = 16;
        uint64_t la = 0, lb = 0, lc = 0;
        if (mode == 0) {
            static const uint8_t LW[4] = {8, 16, 32, 64};
            width = LW[r & 3U]; n_vars = width;
            la = (avail > width) ? sample_lag(rng, avail - width) : 0;
        } else if (mode == 1) {
            width = 8; n_vars = 24;
            la = sample_lag(rng, avail); lb = sample_lag(rng, avail); lc = sample_lag(rng, avail);
        } else {
            width = (r & 1U) ? 16 : 8; n_vars = (uint8_t)(4 * width);
            la = (avail > (size_t)(width + 2)) ? sample_lag(rng, avail - (size_t)(width + 2)) : 0;
        }
        uint64_t sr = splitmix64(rng);
        uint8_t stride = (uint8_t)((sr & 3ULL) + 1);
        uint8_t phase  = (uint8_t)((sr >> 2) % stride);
        int32_t ema = 128;
        memcpy(pr + P_LAGA, &la, 8); memcpy(pr + P_LAGB, &lb, 8); memcpy(pr + P_LAGC, &lc, 8);
        pr[P_MODE] = mode; pr[P_WIDTH] = width; pr[P_STRIDE] = stride; pr[P_PHASE] = phase; pr[P_NVARS] = n_vars;
        memcpy(pr + P_EMA, &ema, 4);
    }

    inline uint64_t extract_probe(const uint8_t* pr) const {
        uint8_t mode = pr[P_MODE], width = pr[P_WIDTH];
        uint64_t la, lb, lc;
        memcpy(&la, pr + P_LAGA, 8);
        if (mode == 0) return slice(la, width);
        if (mode == 1) {
            memcpy(&lb, pr + P_LAGB, 8); memcpy(&lc, pr + P_LAGC, 8);
            return slice(la, 8) | (slice(lb, 8) << 8) | (slice(lc, 8) << 16);
        }
        uint64_t x0 = slice(la, width), x1 = slice(la + 1, width), x2 = slice(la + 2, width);
        uint64_t q1 = x0 & x1, q2 = x0 & x2, c1 = q1 & x2;
        return x0 | (q1 << width) | (q2 << (2 * width)) | (c1 << (3 * width));
    }

    inline bool learn_probe(uint8_t* pr, uint64_t phi, uint8_t tgt) {
        uint64_t* bx = (uint64_t*)(pr + P_BX);
        uint8_t*  by = pr + P_BY;
        uint64_t used_m; memcpy(&used_m, pr + P_USED, 8);
        uint64_t r = phi; uint8_t rhs = tgt & 1U;
        uint64_t m = r & used_m;
        while (m) {
            int p = __builtin_ctzll(m); m &= m - 1;
            if ((r >> p) & 1ULL) { r ^= bx[p]; rhs ^= by[p]; m = r & used_m; }
        }
        if (!r) return (rhs == 0);
        int pn = __builtin_ctzll(r);
        uint64_t pm = 1ULL << pn;
        uint64_t um = used_m;
        while (um) {
            int q = __builtin_ctzll(um); um &= um - 1;
            if (bx[q] & pm) { bx[q] ^= r; by[q] ^= rhs; }
        }
        bx[pn] = r; by[pn] = rhs;
        used_m |= pm; memcpy(pr + P_USED, &used_m, 8);
        int32_t rk; memcpy(&rk, pr + P_RANK, 4); rk++; memcpy(pr + P_RANK, &rk, 4);
        uint64_t nw = 0; um = used_m;
        while (um) { int q = __builtin_ctzll(um); um &= um - 1; if (by[q]) nw |= (1ULL << q); }
        memcpy(pr + P_W, &nw, 8);
        return true;
    }

    inline uint8_t exec_gf2(uint64_t w, uint64_t phi) {
        memcpy(arena + CSZ + 5, &w, 8);
        uint64_t tgt = (uint64_t)(arena + CSZ);
        memcpy(arena + HDR_TARGET, &tgt, 8);
        using Fn = uint64_t(*)(uint64_t, uint64_t, uint64_t);
        return (uint8_t)reinterpret_cast<Fn>(arena)(phi, 0, 0);
    }
    inline uint8_t exec_chain() {
        if (!chain_root_off) return 0U;
        uint64_t tgt = (uint64_t)(arena + chain_root_off);
        memcpy(arena + HDR_TARGET, &tgt, 8);
        int32_t rq = 0; memcpy(&rq, arena + chain_root_off + OFF_Q, 4);
        using Fn = uint64_t(*)(const uint64_t*, uint64_t, uint64_t);
        return (uint8_t)reinterpret_cast<Fn>(arena)((const uint64_t*)(arena + tape_off), n_bits, (rq >= 0) ? 1ULL : 0ULL);
    }
    inline uint8_t exec_env() const {
        int64_t acc, lo, hi; int32_t qlo, qhi, qmid;
        memcpy(&acc, arena + HDR_ACC, 8); memcpy(&lo, arena + HDR_LO, 8); memcpy(&hi, arena + HDR_HI, 8);
        memcpy(&qlo, arena + HDR_QLO, 4); memcpy(&qhi, arena + HDR_QHI, 4); memcpy(&qmid, arena + HDR_QMID, 4);
        uint8_t lb = arena[HDR_LAST];
        if (acc == lo && (qlo > 4 || qlo < -4)) return (qlo >= 0) ? 1U : 0U;
        if (acc == hi && (qhi > 4 || qhi < -4)) return (qhi >= 0) ? 1U : 0U;
        return (qmid >= 0) ? lb : (lb ^ 1U);
    }

    inline uint8_t predict(size_t t, char& src) {
        int32_t chg_ema, env_ema;
        memcpy(&chg_ema, arena + HDR_CHG_EMA, 4);
        memcpy(&env_ema, arena + HDR_ENV_EMA, 4);
        int best_err = chg_ema; src = 'C';
        if (env_ema + 2 < best_err) { best_err = env_ema; src = 'E'; }

        int best_f2 = -1, best_f2_err = 1000;
        for (size_t i = 0; i < n_probes; ++i) {
            uint8_t* pr = probe_ptr(i);
            if ((int)(t % pr[P_STRIDE]) != pr[P_PHASE]) continue;
            int32_t seen, ema; memcpy(&seen, pr + P_SEEN, 4); memcpy(&ema, pr + P_EMA, 4);
            if (pr[P_LOCKED] && seen >= 64 && ema < best_f2_err) { best_f2_err = ema; best_f2 = (int)i; }
        }
        prev_gf2_locked = false;
        if (best_f2 >= 0 && best_f2_err <= best_err) {
            uint8_t* pr = probe_ptr(best_f2);
            uint64_t w; memcpy(&w, pr + P_W, 8);
            src = 'G'; prev_gf2_locked = true;
            return exec_gf2(w, extract_probe(pr));
        }
        return (src == 'E') ? exec_env() : exec_chain();
    }

    inline void learn(size_t t, uint8_t tgt) {
        {
            uint8_t pr = exec_env();
            int32_t ema; memcpy(&ema, arena + HDR_ENV_EMA, 4);
            ema += ((int32_t)(pr ^ tgt) * 256 - ema) >> 6;
            memcpy(arena + HDR_ENV_EMA, &ema, 4);
            int64_t acc, lo, hi; int32_t qlo, qhi, qmid;
            memcpy(&acc, arena+HDR_ACC, 8); memcpy(&lo, arena+HDR_LO, 8); memcpy(&hi, arena+HDR_HI, 8);
            memcpy(&qlo, arena+HDR_QLO, 4); memcpy(&qhi, arena+HDR_QHI, 4); memcpy(&qmid, arena+HDR_QMID, 4);
            int32_t d = tgt ? 1 : -1; uint8_t lb = arena[HDR_LAST];
            if (acc == lo) { qlo += d; if (qlo > 127) qlo = 127; else if (qlo < -127) qlo = -127; }
            else if (acc == hi) { qhi += d; if (qhi > 127) qhi = 127; else if (qhi < -127) qhi = -127; }
            else { int32_t sd = (tgt == lb) ? 1 : -1; qmid += sd; if (qmid > 127) qmid = 127; else if (qmid < -127) qmid = -127; }
            acc += d; if (acc < lo) lo = acc; if (acc > hi) hi = acc;
            memcpy(arena+HDR_ACC, &acc, 8); memcpy(arena+HDR_LO, &lo, 8); memcpy(arena+HDR_HI, &hi, 8);
            memcpy(arena+HDR_QLO, &qlo, 4); memcpy(arena+HDR_QHI, &qhi, 4); memcpy(arena+HDR_QMID, &qmid, 4);
        }
        {
            uint8_t pr = exec_chain();
            int32_t ema; memcpy(&ema, arena + HDR_CHG_EMA, 4);
            ema += ((int32_t)(pr ^ tgt) * 256 - ema) >> 6;
            memcpy(arena + HDR_CHG_EMA, &ema, 4);
            bool allow_grow = !prev_gf2_locked;
            if (!chain_root_off) { if (allow_grow) chain_root_off = emit_charge_cell(0, 0, 0); }
            else {
                int32_t d = tgt ? 1 : -1; size_t off = chain_root_off;
                while (true) {
                    uint8_t* p = arena + off;
                    int32_t q; uint16_t hits, err; uint32_t lag, depth;
                    memcpy(&q, p+OFF_Q, 4); memcpy(&hits, p+OFF_HITS, 2); memcpy(&err, p+OFF_ERR, 2);
                    memcpy(&lag, p+OFF_LAG, 4); memcpy(&depth, p+OFF_DEPTH, 4);
                    if (hits < 65535) hits++;
                    if ((((q >= 0) ? 1U : 0U) ^ tgt) && err < 65535) err++;
                    q += d; if (q > 127) q = 127; else if (q < -127) q = -127;
                    memcpy(p+OFF_Q, &q, 4); memcpy(p+OFF_HITS, &hits, 2); memcpy(p+OFF_ERR, &err, 2);
                    if (lag >= n_bits) break;
                    size_t cf = at_lag(lag) ? OFF_CHILD1 : OFF_CHILD0;
                    uint64_t chp; memcpy(&chp, p + cf, 8);
                    if (!chp) {
                        if (allow_grow && hits >= 2 && err >= 1) {
                            size_t co = emit_charge_cell(lag + 1, depth + 1, d);
                            uint64_t np = (uint64_t)(arena + co);
                            memcpy(arena + off + cf, &np, 8);
                            if (depth + 1 > max_depth) max_depth = depth + 1;
                        }
                        break;
                    }
                    off = (size_t)((uint8_t*)chp - arena);
                }
            }
        }
        size_t want = (size_t)(12 * (1 + (63 - __builtin_clzll((uint64_t)(t + 2)))));
        while (n_probes < want) {
            if ((n_probes + 1) * PSZ > probes_cap)
                repack(cells_cap, probes_cap ? probes_cap * 2 : PAGE * 8, tape_cap);
            size_t idx = n_probes++;
            reseed_probe(idx, n_bits > 0 ? n_bits : 1);
        }
        size_t avail = n_bits > 0 ? n_bits : 1;
        for (size_t i = 0; i < n_probes; ++i) {
            uint8_t* pr = probe_ptr(i);
            if ((int)(t % pr[P_STRIDE]) != pr[P_PHASE]) continue;
            uint64_t phi = extract_probe(pr);
            uint64_t w; memcpy(&w, pr + P_W, 8);
            uint8_t diff = (uint8_t)(__builtin_popcountll(w & phi) & 1) ^ tgt;
            int32_t seen, ema; memcpy(&seen, pr+P_SEEN, 4); memcpy(&ema, pr+P_EMA, 4);
            seen++; ema += ((int32_t)diff * 256 - ema) >> 5;
            memcpy(pr+P_SEEN, &seen, 4); memcpy(pr+P_EMA, &ema, 4);
            if (pr[P_LOCKED]) { if (seen > 256 && ema > 64) reseed_probe(i, avail); continue; }
            bool ok = learn_probe(pr, phi, tgt);
            if (!ok) {
                if (seen >= 96 && ema <= 16) pr[P_LOCKED] = 1;
                else reseed_probe(i, avail);
            } else if (seen >= 192 && ema <= 16) pr[P_LOCKED] = 1;
            else if (seen >= 512 && ema >= 96) reseed_probe(i, avail);
        }
    }
};

// Benchmarks
static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i = 0; i < n; ++i) b[i] = i & 1U; return b; }
static std::vector<uint8_t> make_lfsr24(size_t n) {
    std::vector<uint8_t> b(n); uint32_t s = 0xACE123U;
    for (size_t i = 0; i < n; ++i) { b[i] = s & 1U; uint32_t fb = ((s>>0)^(s>>1)^(s>>2)^(s>>7))&1U; s = ((s>>1)|(fb<<23))&0xFFFFFFU; }
    return b;
}
static std::vector<uint8_t> make_xor_lag(size_t n, size_t lag, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) b[i] = ((i&1U)==0 || i<lag) ? (uint8_t)(splitmix64(rng)&1U) : (b[i-1]^b[i-lag]);
    return b;
}
static std::vector<uint8_t> make_eca(size_t n, int rule, int width, uint64_t seed) {
    std::vector<uint8_t> b(n), st(width, 0), ns(width, 0); bool any = false;
    for (int i = 0; i < width; ++i) { st[i] = (uint8_t)(splitmix64(seed)&1U); any |= st[i]; }
    if (!any) st[0] = 1;
    for (size_t t = 0; t < n; ++t) {
        int c = (int)(t % (size_t)width); b[t] = st[c];
        if (c == width - 1) {
            for (int j = 0; j < width; ++j)
                ns[j] = (uint8_t)((rule >> ((st[(j+width-1)%width]<<2)|(st[j]<<1)|st[(j+1)%width])) & 1);
            st.swap(ns);
        }
    }
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d = 12, uint64_t seed = 999888ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed; int d = 0; uint8_t prev = 1;
    for (size_t i = 0; i < n; ++i) {
        uint8_t bit = (d==0)?1:(d>=max_d?0:(((splitmix64(rng)&1023ULL)<717)?prev:(prev^1U)));
        b[i] = bit; prev = bit; d += (bit?1:-1);
    }
    return b;
}
static std::vector<uint8_t> make_whitenoise(size_t n, uint64_t seed = 777777ULL) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(splitmix64(rng)&1U);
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
        {"NOT1",          make_not1(50000),                     false},
        {"LFSR24",        make_lfsr24(150000),                  false},
        {"Rule30_W1024",  make_eca(200000, 30, 1024, 102430ULL),false},
        {"Rule110_W1024", make_eca(200000, 110,1024, 102410ULL),false},
        {"XOR8192",       make_xor_lag(200000, 8192, 819292ULL),true},
        {"StickyDyck12",  make_sticky_dyck(150000, 12),         false},
        {"WhiteNoise",    make_whitenoise(150000),              false},
    };
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 400000);
    if (wiki.size() == 400000) doms.push_back({"Wiki_400k", wiki, false});

    std::cout << "=== EXP-1295: MONOLITHIC SINGLE-MMAP RWX ARENA ===\n";
    std::cout << std::left << std::setw(15) << "Domain"
              << std::setw(9)  << "Tail%"
              << std::setw(9)  << "Odd%"
              << std::setw(11) << "Cells(KB)"
              << std::setw(7)  << "MaxD"
              << std::setw(11) << "G/E/C%"
              << "us/bit\n";
    std::cout << std::string(71, '-') << "\n";

    for (auto& d : doms) {
        auto* m = new MonolithRWX();
        size_t N = d.bits.size(), ts = N * 8 / 10, ok = 0, tot = 0, ook = 0, otot = 0, cg = 0, ce = 0, cc = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t t = 0; t + 1 < N; ++t) {
            m->push_bit(d.bits[t]);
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
        std::string gec = std::to_string((int)(100.0*cg/tot)) + "/" + std::to_string((int)(100.0*ce/tot)) + "/" + std::to_string((int)(100.0*cc/tot));
        std::cout << std::left << std::setw(15) << d.name
                  << std::fixed << std::setprecision(2)
                  << std::setw(9)  << (100.0 * ok / tot)
                  << std::setw(9)  << (d.has_odd ? (100.0 * ook / otot) : -1.0)
                  << std::setw(11) << (m->cells_used / 1024.0)
                  << std::setw(7)  << m->max_depth
                  << std::setw(11) << gec
                  << std::setprecision(2) << us << "\n";
        delete m;
    }
    return 0;
}
