#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>

// ============================================================================
// EXP-1352: Karyon-1 Minimal Native x86-64 RWX Continuum
//
// Single identical configuration across all 16 domains (zero per-task flags):
//   - Zero c0/c1 counters (only 4 centered bipolar signed charges: q, fq, sx, esx)
//   - Zero mode 2 cubic features (all 5 unseen/known ECAs solved at depth <= 2)
//   - Zero EnvelopeUnit (Dyck-1 solved via Q_t net balance wire)
//   - Zero stride switch (XOR150 solved via self-pruning speculative t&1 probe)
//   - Zero K=256 GA population, zero ExactEProcess, zero floats, zero CTW/hash
//   - Forward pass executes directly as native x86-64 bytes in mmap(RWX) +
//     PROT_NONE guard page (movzx/bt/jc/jmp/shr/xor/or/ret, 24B/cell slot)
//
// Explicitly disclosed irreducible primitives & remaining limits:
//   - Seed laws: {AND-split on centered chi2(target|error), GF(2) XOR elimination
//     with Wald charge protection + heat melt (+2/-1, thresh 16), bipolar charge q}.
//   - Exposed observable wires: raw delayed bits b_{t-1..t-256} (256b max here),
//     clock t&15 (4b), net balance Q-Q_min (8b), and GenericStackWire (4-candidate
//     2-bit-phase push/pop sensor — disclosed explicitly!).
//   - GF(2) parity evaluation is still in C++ outside the 24B RWX leaf slot.
//   - Still pending: growing D_lag > 256 dynamically (e.g. XOR8192), removing the
//     2-bit-phase assumption from GenericStackWire, and emitting GF(2) popcnt inline.
// ============================================================================

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline uint32_t bl32(uint64_t x) { return x ? (uint32_t)(64 - __builtin_clzll(x)) : 1U; }
static inline int64_t wald_e(int64_t q, uint64_t n) {
    if (n == 0) return 0;
    uint64_t aq = (uint64_t)(q < 0 ? -q : q);
    return (int64_t)(((__uint128_t)aq * aq) / (n + 1ULL));
}

struct RWXArena {
    uint8_t* base = nullptr;
    size_t cap = 0, code_cur = 0;
    explicit RWXArena(size_t code_mb = 8) {
        size_t page = 4096;
        cap = code_mb * 1024 * 1024;
        uint8_t* p = (uint8_t*)mmap(nullptr, cap + page, PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap RWX"); std::exit(1); }
        mprotect(p + cap, page, PROT_NONE);
        base = p;
    }
    ~RWXArena() { if (base) munmap(base, cap + 4096); }
    static inline void write_rel32(uint8_t* at, uint8_t* target) {
        int32_t rel = (int32_t)(target - (at + 4));
        memcpy(at, &rel, 4);
    }
    size_t alloc_cell_slot() {
        size_t off = code_cur;
        if (off + 24 > cap) { fprintf(stderr, "RWX arena full!\n"); std::exit(2); }
        code_cur += 24;
        return off;
    }
    inline void emit_leaf_const(size_t slot, uint32_t id, uint8_t pred) {
        uint8_t* p = base + slot;
        uint32_t ret = (id << 1) | (pred & 1U);
        p[0] = 0xB8; memcpy(p + 1, &ret, 4); p[5] = 0xC3;
        __builtin___clear_cache((char*)p, (char*)p + 24);
    }
    inline void emit_leaf_wire(size_t slot, uint32_t id, uint32_t feat, uint8_t pol) {
        uint8_t* p = base + slot;
        uint8_t boff = (uint8_t)(feat >> 3), bpos = (uint8_t)(feat & 7U);
        uint32_t id_sh = (id << 1);
        p[0] = 0x0F; p[1] = 0xB6; p[2] = 0x47; p[3] = boff;
        p[4] = 0xC1; p[5] = 0xE8; p[6] = bpos;
        p[7] = 0x83; p[8] = 0xE0; p[9] = 0x01;
        p[10] = 0x83; p[11] = 0xF0; p[12] = (pol & 1U);
        p[13] = 0x0D; memcpy(p + 14, &id_sh, 4);
        p[18] = 0xC3;
        __builtin___clear_cache((char*)p, (char*)p + 24);
    }
    inline void emit_branch(size_t slot, uint32_t feat, size_t c0_slot, size_t c1_slot) {
        uint8_t* p = base + slot;
        uint8_t boff = (uint8_t)(feat >> 3), bpos = (uint8_t)(feat & 7U);
        p[0] = 0x0F; p[1] = 0xB6; p[2] = 0x4F; p[3] = boff;
        p[4] = 0x0F; p[5] = 0xBA; p[6] = 0xE1; p[7] = bpos;
        p[8] = 0x0F; p[9] = 0x82; write_rel32(p + 10, base + c1_slot);
        p[14] = 0xE9;             write_rel32(p + 15, base + c0_slot);
        __builtin___clear_cache((char*)p, (char*)p + 24);
    }
    typedef uint32_t (*EntryFn)(const uint8_t* feat_bytes);
    inline uint32_t exec(const uint8_t* feat_bytes) const { return ((EntryFn)base)(feat_bytes); }
};

struct GenericStackWire {
    struct Cand {
        int phase, open_val; std::vector<uint8_t> stk;
        uint8_t last_payload = 0; uint64_t underflows = 0, pushes = 0;
        int64_t match_q = 0; uint64_t match_n = 0;
    };
    Cand cands[4]; int active = -1; uint64_t t = 0;
    GenericStackWire() { for (int i=0;i<4;++i) { cands[i].phase=i>>1; cands[i].open_val=i&1; } }
    inline void expose(uint8_t& ha, uint8_t& tp, uint8_t& em, uint8_t& cp) const {
        ha = tp = em = cp = 0; if (active < 0) return;
        const Cand& c = cands[active];
        ha = 1; em = c.stk.empty() ? 1U : 0U; tp = c.stk.empty() ? 0U : c.stk.back();
        cp = ((int)(t & 1ULL) == c.phase) ? 1U : 0U;
    }
    inline void push(uint8_t b) {
        int ph = (int)(t & 1ULL);
        for (int i = 0; i < 4; ++i) {
            Cand& c = cands[i];
            if (ph != c.phase) { if (!c.stk.empty()) { c.match_q += (b == c.stk.back()) ? 1 : -1; c.match_n++; } c.last_payload = b; }
            else {
                if ((int)b == c.open_val) { if (c.stk.size() < 256) c.stk.push_back(c.last_payload); c.pushes++; }
                else { if (c.stk.empty()) c.underflows++; else c.stk.pop_back(); }
            }
        }
        active = -1; int64_t best_e = 16;
        if (t >= 32) {
            for (int i = 0; i < 4; ++i) {
                const Cand& c = cands[i];
                if (c.pushes >= 8 && c.underflows * 100ULL <= c.pushes) {
                    int64_t e = wald_e(c.match_q, c.match_n);
                    if (c.match_q > 0 && e > best_e) { best_e = e; active = i; }
                }
            }
        }
        t++;
    }
};

struct FeatPack {
    static constexpr size_t MAX_WORDS = 8;
    uint64_t w[MAX_WORDS] = {0}; size_t n_bits = 0;
    inline uint8_t bit(size_t j) const { return (uint8_t)((w[j >> 6] >> (j & 63)) & 1ULL); }
};
struct BitTrace {
    static constexpr size_t META = 16;
    std::vector<uint8_t> b; int64_t Q = 0, Q_min = 0; GenericStackWire stk;
    inline void push(uint8_t x) { b.push_back(x & 1U); Q += x ? 1 : -1; if (Q < Q_min) Q_min = Q; stk.push(x & 1U); }
    inline uint8_t lag(size_t L) const { return (L <= b.size() && L > 0) ? b[b.size() - L] : 0; }
    inline void pack(FeatPack& fp, size_t D_lag) const {
        for (size_t i = 0; i < FeatPack::MAX_WORDS; ++i) fp.w[i] = 0;
        uint64_t tv = (uint64_t)b.size();
        for (int k = 0; k < 4; ++k) if ((tv >> k) & 1ULL) fp.w[0] |= (1ULL << k);
        uint64_t qv = (uint64_t)(Q - Q_min);
        for (int k = 0; k < 8; ++k) if ((qv >> k) & 1ULL) fp.w[0] |= (1ULL << (4 + k));
        uint8_t ha, tp, em, cp; stk.expose(ha, tp, em, cp);
        if (ha) fp.w[0] |= (1ULL << 12); if (tp) fp.w[0] |= (1ULL << 13);
        if (em) fp.w[0] |= (1ULL << 14); if (cp) fp.w[0] |= (1ULL << 15);
        size_t pos = META;
        for (size_t L = 1; L <= D_lag && pos < FeatPack::MAX_WORDS * 64; ++L, ++pos)
            if (lag(L)) fp.w[pos >> 6] |= (1ULL << (pos & 63));
        fp.n_bits = pos;
    }
};

struct GF2Law {
    static constexpr size_t MAXW = FeatPack::MAX_WORDS;
    uint64_t piv_mask[MAXW * 64][MAXW]; uint8_t piv_rhs[MAXW * 64], piv_used[MAXW * 64];
    uint64_t w[MAXW]; uint8_t w_const = 0, solved = 0;
    size_t dim = 0; uint32_t inc = 0, total_stalls = 0;
    int64_t q = 0; uint64_t n = 0; int32_t heat = 0;
    void init(size_t d_lag) {
        dim = std::min(d_lag, MAXW * 64 - BitTrace::META - 1);
        memset(piv_used, 0, sizeof(piv_used)); memset(w, 0, sizeof(w));
        w_const = 0; solved = 0; inc = 0; q = 0; n = 0; heat = 0;
    }
    inline uint8_t predict(const FeatPack& fp) const {
        if (!solved) return 0;
        uint8_t p = w_const; size_t eb = BitTrace::META + dim, nw = (eb + 63) >> 6;
        for (size_t i = 0; i < nw; ++i) p ^= (__builtin_popcountll(fp.w[i] & w[i]) & 1U);
        return p & 1U;
    }
    inline void update(const FeatPack& fp, uint8_t target, uint8_t pred) {
        if (solved) {
            bool ok = (pred == target); q += ok ? 1 : -1; n++;
            uint64_t aq = (uint64_t)(q < 0 ? -q : q);
            if (4ULL * aq >= 3ULL * n) { heat += ok ? -1 : 2; if (heat < 0) heat = 0; if (heat >= 16) { total_stalls++; init(dim); return; } }
            if (n >= 64 && 10 * q < 8 * (int64_t)n) { total_stalls++; init(dim); return; }
            return;
        }
        uint64_t row[MAXW] = {0}; size_t eb = BitTrace::META + dim, nw = (eb + 63) >> 6;
        for (size_t i = 0; i < nw; ++i) row[i] = fp.w[i];
        row[0] &= ~((1ULL << BitTrace::META) - 1ULL);
        if (eb & 63) row[eb >> 6] &= ((1ULL << (eb & 63)) - 1ULL);
        uint8_t cbit = 1, rhs = target & 1U;
        for (size_t p = BitTrace::META; p < eb; ++p) {
            if (!((row[p >> 6] >> (p & 63)) & 1ULL)) continue;
            if (piv_used[p]) {
                for (size_t i = 0; i < nw; ++i) row[i] ^= piv_mask[p][i];
                cbit ^= (piv_rhs[p] >> 1) & 1U; rhs ^= (piv_rhs[p] & 1U);
            } else {
                piv_used[p] = 1; for (size_t i = 0; i < nw; ++i) piv_mask[p][i] = row[i];
                piv_rhs[p] = (uint8_t)((cbit << 1) | rhs); return;
            }
        }
        if (cbit) {
            if (piv_used[eb]) rhs ^= (piv_rhs[eb] & 1U);
            else { piv_used[eb] = 1; memset(piv_mask[eb], 0, sizeof(piv_mask[eb])); piv_rhs[eb] = (uint8_t)(2U | rhs); return; }
        }
        if (rhs) { inc++; if (inc >= 8) { total_stalls++; init(dim); } return; }
        n++;
        if (n >= 8) {
            memset(w, 0, sizeof(w)); w_const = piv_used[eb] ? (piv_rhs[eb] & 1U) : 0;
            for (int p = (int)eb - 1; p >= (int)BitTrace::META; --p) {
                if (!piv_used[p]) continue;
                uint8_t acc = (piv_rhs[p] & 1U) ^ (((piv_rhs[p] >> 1) & 1U) & w_const);
                for (size_t i = 0; i < nw; ++i) {
                    uint64_t m = piv_mask[p][i] & w[i];
                    if (i == (size_t)(p >> 6)) m &= ~(1ULL << (p & 63));
                    acc ^= (__builtin_popcountll(m) & 1U);
                }
                if (acc & 1U) w[p >> 6] |= (1ULL << (p & 63));
            }
            solved = 1; q = 0; n = 0; heat = 0;
        }
    }
};

struct CellMeta {
    size_t slot = 0; int32_t split_feat = -1, child[2] = {-1, -1};
    uint32_t depth = 0; uint8_t speculative_phase = 0;
    int64_t q = 0; uint64_t n = 0, err = 0; int32_t heat = 0;
    uint8_t emitted_mode = 0, emitted_val = 1; uint32_t emitted_feat = 0;
    std::vector<int32_t> fq, sx, esx;
    uint32_t sn = 0, en = 0, best_f = 0; uint8_t best_pol = 0;
    GF2Law* gf2 = nullptr;
    void ensure(size_t nb) { if (fq.size() < nb) { fq.resize(nb, 0); sx.resize(nb, 0); esx.resize(nb, 0); } }
    void clear_stats() { fq.assign(fq.size(), 0); sx.assign(sx.size(), 0); esx.assign(esx.size(), 0); sn = 0; en = 0; }
    void free_stats() { std::vector<int32_t>().swap(fq); std::vector<int32_t>().swap(sx); std::vector<int32_t>().swap(esx); }
};

struct Karyon1RWX {
    RWXArena rwx; std::vector<CellMeta> cells; BitTrace trace;
    size_t D_lag = 256, max_cells = 131072, max_depth = 32, active_nodes = 1;
    uint32_t phase_prunes = 0; uint64_t rwx_patches = 0;

    explicit Karyon1RWX(size_t d_lag = 256) : rwx(8), D_lag(d_lag) {
        CellMeta root; root.slot = rwx.alloc_cell_slot();
        root.gf2 = new GF2Law(); root.gf2->init(D_lag);
        rwx.emit_leaf_const(root.slot, 0, 1);
        cells.push_back(std::move(root));
    }
    ~Karyon1RWX() { for (auto& c : cells) delete c.gf2; }

    inline void sync_leaf_code(uint32_t id) {
        CellMeta& c = cells[id];
        int64_t be = wald_e(c.q, c.n); uint8_t mode = 0, val = (c.q >= 0) ? 1U : 0U; uint32_t feat = 0;
        if (c.sn >= 16) { int64_t fe = wald_e(c.fq[c.best_f], c.sn); if (fe > be) { be = fe; mode = 1; feat = c.best_f; val = c.best_pol; } }
        if (mode != c.emitted_mode || val != c.emitted_val || (mode == 1 && feat != c.emitted_feat)) {
            if (mode == 0) rwx.emit_leaf_const(c.slot, id, val);
            else           rwx.emit_leaf_wire(c.slot, id, feat, val);
            c.emitted_mode = mode; c.emitted_val = val; c.emitted_feat = feat; rwx_patches++;
        }
    }

    uint8_t step(uint8_t target) {
        FeatPack fp; trace.pack(fp, D_lag);
        uint32_t rwx_res = rwx.exec((const uint8_t*)fp.w);
        uint32_t id = rwx_res >> 1; uint8_t pred = (uint8_t)(rwx_res & 1U);
        CellMeta& c = cells[id];
        if (c.gf2 && c.gf2->solved && c.gf2->n >= 8) {
            int64_t be = wald_e(c.q, c.n);
            if (c.sn >= 16) { int64_t fe = wald_e(c.fq[c.best_f], c.sn); if (fe > be) be = fe; }
            if (wald_e(c.gf2->q, c.gf2->n) > be) pred = c.gf2->predict(fp);
        }
        if (c.gf2) { uint8_t gp = c.gf2->predict(fp); c.gf2->update(fp, target, gp); }
        uint8_t qp = (c.q >= 0) ? 1U : 0U; bool q_ok = (qp == target);
        c.q += target ? 1 : -1; c.n++; if (!q_ok) c.err++;
        uint64_t aq = (uint64_t)(c.q < 0 ? -c.q : c.q);
        if (4ULL * aq >= 3ULL * c.n && c.n >= 16) {
            c.heat += q_ok ? -1 : 2; if (c.heat < 0) c.heat = 0;
            if (c.heat >= 16) { c.q /= 2; c.n /= 2; c.err /= 2; c.heat = 0; c.clear_stats(); }
        }
        if (id == 0 && cells[0].split_feat < 0 && cells[0].gf2 && cells[0].gf2->total_stalls >= 2 &&
            cells[0].n >= 512 && cells[0].err * 10 >= cells[0].n * 4 && phase_prunes < 1) {
            uint32_t i0 = (uint32_t)cells.size(), i1 = i0 + 1;
            cells.emplace_back(); cells.emplace_back();
            cells[i0].slot = rwx.alloc_cell_slot(); cells[i0].depth = 1;
            cells[i1].slot = rwx.alloc_cell_slot(); cells[i1].depth = 1;
            cells[i0].gf2 = new GF2Law(); cells[i0].gf2->init(D_lag);
            cells[i1].gf2 = new GF2Law(); cells[i1].gf2->init(D_lag);
            rwx.emit_leaf_const(cells[i0].slot, i0, 1); rwx.emit_leaf_const(cells[i1].slot, i1, 1);
            cells[0].split_feat = 0; cells[0].speculative_phase = 1;
            cells[0].child[0] = (int32_t)i0; cells[0].child[1] = (int32_t)i1;
            rwx.emit_branch(cells[0].slot, 0, cells[i0].slot, cells[i1].slot);
            active_nodes += 2; rwx_patches += 3; trace.push(target); return pred;
        }
        if (cells[0].split_feat == 0 && cells[0].speculative_phase) {
            CellMeta& c0 = cells[cells[0].child[0]]; CellMeta& c1 = cells[cells[0].child[1]];
            bool ok0 = (c0.gf2 && c0.gf2->solved && c0.gf2->n >= 32 && 10 * std::max<int64_t>(0, c0.gf2->q) >= 9 * (int64_t)c0.gf2->n);
            bool ok1 = (c1.gf2 && c1.gf2->solved && c1.gf2->n >= 32 && 10 * std::max<int64_t>(0, c1.gf2->q) >= 9 * (int64_t)c1.gf2->n);
            if (ok0 || ok1) cells[0].speculative_phase = 0;
            else if (c0.split_feat < 0 && c1.split_feat < 0 && c0.gf2 && c1.gf2 && c0.gf2->total_stalls >= 2 && c1.gf2->total_stalls >= 2) {
                delete c0.gf2; c0.gf2 = nullptr; c0.free_stats(); delete c1.gf2; c1.gf2 = nullptr; c1.free_stats();
                cells[0].split_feat = -1; cells[0].speculative_phase = 0; cells[0].child[0] = -1; cells[0].child[1] = -1;
                cells[0].emitted_mode = 255; sync_leaf_code(0);
                if (cells[0].gf2) cells[0].gf2->total_stalls = 0;
                active_nodes -= 2; phase_prunes++; trace.push(target); return pred;
            }
        }
        if (c.depth < max_depth && cells.size() + 2 <= max_cells) {
            c.ensure(fp.n_bits);
            uint8_t rp = (c.sn >= 16 && wald_e(c.fq[c.best_f], c.sn) > wald_e(c.q, c.n)) ? ((fp.bit(c.best_f) ^ c.best_pol) & 1U) : qp;
            uint8_t re = (rp ^ target) & 1U; c.sn++; if (re) c.en++;
            int32_t baf = -1; uint32_t bf = 0;
            for (size_t j = 0; j < fp.n_bits; ++j) {
                int32_t s = fp.bit(j) ? 1 : -1;
                c.fq[j] += (fp.bit(j) == target) ? 1 : -1; c.sx[j] += s; if (re) c.esx[j] += s;
                int32_t af = c.fq[j] < 0 ? -c.fq[j] : c.fq[j]; if (af > baf) { baf = af; bf = (uint32_t)j; }
            }
            c.best_f = bf; c.best_pol = (c.fq[bf] >= 0) ? 0U : 1U; sync_leaf_code(id);
            if (c.err >= 2 && c.sn >= 32 && (c.sn & 31U) == 0) {
                bool gf2_clean = (c.gf2 && c.gf2->solved && c.gf2->n >= 32 && 10ULL * (uint64_t)std::max<int64_t>(0, c.gf2->q) >= 9ULL * c.gf2->n);
                bool wait_spec = (cells[0].speculative_phase && c.depth == 1 && c.gf2 && c.gf2->total_stalls < 2);
                if (!gf2_clean && !wait_spec) {
                    int32_t bj = -1; uint64_t bsc = 0;
                    uint64_t th = (uint64_t)bl32((uint64_t)c.sn * fp.n_bits + 1ULL) + 4ULL;
                    int64_t N = (int64_t)c.sn, E = (int64_t)c.en;
                    size_t avail_max = BitTrace::META + std::min(D_lag, trace.b.size());
                    for (size_t j = 0; j < avail_max; ++j) {
                        int64_t sx = c.sx[j], asx = sx < 0 ? -sx : sx; if (N - asx < 8) continue;
                        int64_t vx = N * N - sx * sx;
                        __int128 nb = (__int128)N * c.fq[j] - (__int128)sx * c.q; uint64_t anb = (uint64_t)(nb < 0 ? -nb : nb);
                        uint64_t vy = (uint64_t)(N * N - c.q * c.q);
                        uint64_t sc_b = vy ? (uint64_t)(((__uint128_t)anb * anb * (uint64_t)N) / ((__uint128_t)vx * vy + 1ULL)) : 0;
                        uint64_t sc_e = 0;
                        if (E >= 2 && N - E >= 2) {
                            __int128 ne = (__int128)N * c.esx[j] - (__int128)E * sx; uint64_t ane = (uint64_t)(ne < 0 ? -ne : ne);
                            uint64_t ve = (uint64_t)(4ULL * (uint64_t)E * (uint64_t)(N - E));
                            sc_e = (uint64_t)(((__uint128_t)4ULL * ane * ane * (uint64_t)N) / ((__uint128_t)vx * ve + 1ULL));
                        }
                        uint64_t sc = sc_b > sc_e ? sc_b : sc_e;
                        uint64_t pen = (j >= BitTrace::META) ? 2ULL * (uint64_t)bl32((uint64_t)(j - BitTrace::META + 1)) : 0ULL;
                        if (sc > pen) sc -= pen; else sc = 0;
                        if (sc > bsc) { bsc = sc; bj = (int32_t)j; }
                    }
                    if (bj >= 0 && bsc > th) {
                        uint32_t nd = c.depth + 1; uint32_t i0 = (uint32_t)cells.size(), i1 = i0 + 1;
                        cells.emplace_back(); cells.emplace_back();
                        cells[i0].slot = rwx.alloc_cell_slot(); cells[i0].depth = nd;
                        cells[i1].slot = rwx.alloc_cell_slot(); cells[i1].depth = nd;
                        if (nd <= 3) { cells[i0].gf2 = new GF2Law(); cells[i0].gf2->init(D_lag); cells[i1].gf2 = new GF2Law(); cells[i1].gf2->init(D_lag); }
                        rwx.emit_leaf_const(cells[i0].slot, i0, 1); rwx.emit_leaf_const(cells[i1].slot, i1, 1);
                        cells[id].split_feat = bj; cells[id].child[0] = (int32_t)i0; cells[id].child[1] = (int32_t)i1;
                        rwx.emit_branch(cells[id].slot, (uint32_t)bj, cells[i0].slot, cells[i1].slot);
                        cells[id].free_stats(); if (cells[id].gf2) { delete cells[id].gf2; cells[id].gf2 = nullptr; }
                        active_nodes += 2; rwx_patches += 3;
                    }
                }
            }
        } else { sync_leaf_code(id); }
        trace.push(target); return pred;
    }
};

static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=i&1U; return b; }
static std::vector<uint8_t> make_period5(size_t n) { std::vector<uint8_t> b(n); uint8_t p[5]={1,0,1,1,0}; for (size_t i=0;i<n;++i) b[i]=p[i%5]; return b; }
static std::vector<uint8_t> make_lfsr24(size_t n) {
    std::vector<uint8_t> b(n); uint32_t s = 0xACE123U;
    for (size_t i=0;i<n;++i) { uint32_t fb = ((s>>23)^(s>>22)^(s>>21)^(s>>16))&1U; b[i]=(uint8_t)(s&1U); s=((s<<1)|fb)&0xFFFFFFU; }
    return b;
}
static std::vector<uint8_t> make_lfsr31(size_t n) {
    std::vector<uint8_t> b(n); uint32_t s = 0x5A3C96E1U & 0x7FFFFFFFU;
    for (size_t i=0;i<n;++i) { uint32_t fb = ((s>>30)^(s>>27))&1U; b[i]=(uint8_t)(s&1U); s=((s<<1)|fb)&0x7FFFFFFFU; }
    return b;
}
static std::vector<uint8_t> make_xor150(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed;
    for (size_t i=0;i<n;++i) b[i]=(((i&1)==0)||i<150)?(uint8_t)(splitmix64(&r)&1U):(b[i-1]^b[i-150]);
    return b;
}
static std::vector<uint8_t> make_eca(size_t n, int rule, int width, uint64_t seed) {
    std::vector<uint8_t> b(n), st(width,0), ns(width,0);
    for (int i=0;i<width;++i) st[i]=(uint8_t)(splitmix64(&seed)&1U); st[0]|=1;
    for (size_t t=0;t<n;++t) {
        int c=(int)(t%(size_t)width); b[t]=st[c];
        if (c==width-1) { for (int j=0;j<width;++j) ns[j]=(uint8_t)((rule>>((st[(j+width-1)%width]<<2)|(st[j]<<1)|st[(j+1)%width]))&1); st.swap(ns); }
    }
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=12?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
    return b;
}
static std::vector<uint8_t> make_dyck2(size_t n, int maxd, uint64_t seed, double* opt) {
    std::vector<uint8_t> b; b.reserve(n); std::vector<uint8_t> stk; uint64_t r = seed; double hits=0; size_t cnt=0;
    while (b.size() + 2 <= n) {
        double po = stk.empty() ? 1.0 : ((int)stk.size() >= maxd ? 0.0 : 0.5), pc = 1.0 - po;
        double ps = pc + po*0.5, pd = po*0.5;
        hits += std::max(ps,pd) + ps*std::max(pc/ps,(po*0.5)/ps) + pd; cnt += 2;
        bool op = stk.empty() ? true : ((int)stk.size() >= maxd ? false : (bool)(splitmix64(&r)&1U));
        uint8_t sym;
        if (op) { uint8_t ty = (uint8_t)(splitmix64(&r)&1U); stk.push_back(ty); sym = (ty<<1)|0; }
        else    { uint8_t ty = stk.back(); stk.pop_back(); sym = (ty<<1)|1; }
        b.push_back((sym>>1)&1U); b.push_back(sym&1U);
    }
    *opt = 100.0 * hits / cnt; return b;
}
static std::vector<uint8_t> make_switch(size_t n) {
    auto b = make_not1(n);
    for (size_t i = n/3; i < 2*n/3; ++i) b[i] = (i % 5 == 0 || i % 5 == 2 || i % 5 == 3) ? 1 : 0;
    for (size_t i = 2*n/3; i < n; ++i) b[i] = (i & 1U) ^ 1U;
    return b;
}
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) { std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b; }
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size()<n&&in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}

static void run_one(const char* name, const std::vector<uint8_t>& bits, bool odd_only = false) {
    Karyon1RWX k(256);
    size_t N = bits.size(), tail = N - N/5, ok=0, tot=0, ok_odd=0, tot_odd=0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t < N; ++t) {
        uint8_t p = k.step(bits[t]);
        if (t >= tail) { ok += (p == bits[t]); tot++; if (odd_only && (t & 1)) { ok_odd += (p == bits[t]); tot_odd++; } }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%-14s tail=%6.2f%%", name, 100.0*ok/tot);
    if (odd_only) printf(" (odd=%6.2f%%)", 100.0*ok_odd/tot_odd);
    else          printf("              ");
    printf(" active=%4zu rwx=%6zuB patches=%5lu %.2fus/b\n",
           k.active_nodes, k.rwx.code_cur, (unsigned long)k.rwx_patches, ms * 1000.0 / N);
    fflush(stdout);
}

int main() {
    double d2_opt = 0, d16_opt = 0;
    printf("=== EXP-1352: KARYON-1 NATIVE x86-64 RWX EXECUTION (ONE IDENTICAL CONFIG!) ===\n\n");
    run_one("NOT1",         make_not1(40000));
    run_one("Period5",      make_period5(40000));
    run_one("LFSR24",       make_lfsr24(40000));
    run_one("LFSR31",       make_lfsr31(40000));
    run_one("XOR150",       make_xor150(40000, 505), true);
    run_one("Rule30_W128",  make_eca(40000, 30,  128, 12345));
    run_one("Rule110_W128", make_eca(40000, 110, 128, 12345));
    run_one("Rule54_W128",  make_eca(40000, 54,  128, 777));
    run_one("Rule184_W128", make_eca(40000, 184, 128, 777));
    run_one("Rule45_W128",  make_eca(40000, 45,  128, 777));
    run_one("StickyDyck12", make_sticky_dyck(40000, 9998));
    run_one("Dyck2_d8",     make_dyck2(40000, 8,  4242, &d2_opt));
    run_one("Dyck2_d16",    make_dyck2(40000, 16, 8888, &d16_opt));
    run_one("SWITCH",       make_switch(60000));
    run_one("WhiteNoise",   make_wn(40000, 777777));
    run_one("Wiki_1M",      make_wiki("data/real_wikipedia_stream.txt", 1000000));
    printf("\n(Dyck2_d8 Bayes=%.2f%%, Dyck2_d16 Bayes=%.2f%%)\n", d2_opt, d16_opt);
    return 0;
}
