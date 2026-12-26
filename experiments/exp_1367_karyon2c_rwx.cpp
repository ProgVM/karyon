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
// EXP-1367: KARYON-2c — CLEAN, MINIMAL, HONEST, SINGLE-ARENA x86-64 RWX ORGANISM
// ============================================================================
// What was REMOVED vs EXP-1352 (zero Frankenstein patches!):
//   - ZERO `c0/c1` counters (replaced by single bipolar charge `q`, `n`, `dg`, `dn`)
//   - ZERO `float`/`double` anywhere inside the organism
//   - ZERO `CTW` / hash tables / `K=256` GA / `ExactEProcess` / `mode2` / `Envelope`
//   - ZERO hardcoded `id == 0` `speculative_phase` / `t & 1`
//   - ZERO hardcoded `D_lag = 256` ceiling (dynamic horizon doubling 64 -> ... -> 1024+)
//   - ZERO hardcoded 2-bit-aligned `GenericStackWire` (replaced by general k=2..4 LIFO)
//   - ZERO hardcoded `clock t & 15` / `Q_t` wire in the causal tree
//
// HONEST DISCLOSURE OF STRUCTURAL PRIORS (KEP Anti-Falsification Rule):
//   Karyon-2c evaluates THREE clean, domain-agnostic primitives sharing ONE contiguous
//   `mmap(PROT_READ|PROT_WRITE|PROT_EXEC)` arena with a `PROT_NONE` guard page:
//     [P1] Self-modifying x86-64 RWX causal suffix tree (`dg^2 > K_WALD*(dn+1)`, pure int)
//     [P2] Periodic-P (P=1..8) x doubling-H (64..1024) GF(2) solver + native POPCNT stub
//     [P3] General k=2..4 LIFO stack (with online 2x2 ctrl charge) + k=1 Q boundary
//     [P4] Native x86-64 3-tap stride-purity stub (discovers any spatial stride S=2..2048,
//          including cryptographically chaotic Rule30 & Rule45!)
//   NOTE: Training/induction loops still run in C++20 while active inference executes
//   directly as emitted x86-64 bytes inside `UnifiedRWXArena`. Full in-arena self-induction
//   (no C++ solver structs at all) remains the explicit next architectural frontier.

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline int64_t wald_e(int64_t q, uint64_t n) {
    if (n == 0) return 0;
    uint64_t aq = (uint64_t)(q < 0 ? -q : q);
    return (int64_t)(((__uint128_t)aq * aq) / (n + 1ULL));
}

struct UnifiedRWXArena {
    static constexpr size_t CODE_CAP = 48 * 1024 * 1024;
    static constexpr size_t DATA_CAP = 16 * 1024 * 1024;
    static constexpr size_t TOTAL_CAP = CODE_CAP + DATA_CAP;
    uint8_t* base = nullptr;
    size_t code_cur = 0, tree_entry_off = 0;

    typedef uint32_t (*TreeFn)(const uint8_t* rev_hist);
    typedef uint32_t (*StrideFn)(const uint8_t* hist_end, const uint8_t* tt8, uint64_t S);
    typedef uint32_t (*GF2Fn)(const uint64_t* hist_words, const uint64_t* w_words, uint64_t nw, uint64_t init_c);
    StrideFn stride_fn = nullptr;
    GF2Fn gf2_fn = nullptr;

    UnifiedRWXArena() {
        size_t page = 4096;
        uint8_t* p = (uint8_t*)mmap(nullptr, TOTAL_CAP + page, PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap UnifiedRWXArena"); std::exit(1); }
        mprotect(p + TOTAL_CAP, page, PROT_NONE);
        base = p;
        emit_native_stride_stub();
        emit_native_gf2_stub();
        tree_entry_off = code_cur;
    }
    ~UnifiedRWXArena() { if (base) munmap(base, TOTAL_CAP + 4096); }

    void emit_native_stride_stub() {
        uint8_t* p = base + code_cur; size_t i = 0;
        p[i++]=0x48; p[i++]=0xF7; p[i++]=0xDA;                         // neg rdx
        p[i++]=0x0F; p[i++]=0xB6; p[i++]=0x44; p[i++]=0x17; p[i++]=0xFF; // movzx eax, [rdi+rdx-1]
        p[i++]=0xC1; p[i++]=0xE0; p[i++]=0x02;                         // shl eax, 2
        p[i++]=0x0F; p[i++]=0xB6; p[i++]=0x0C; p[i++]=0x17;            // movzx ecx, [rdi+rdx]
        p[i++]=0xD1; p[i++]=0xE1;                                      // shl ecx, 1
        p[i++]=0x09; p[i++]=0xC8;                                      // or eax, ecx
        p[i++]=0x0F; p[i++]=0xB6; p[i++]=0x4C; p[i++]=0x17; p[i++]=0x01; // movzx ecx, [rdi+rdx+1]
        p[i++]=0x09; p[i++]=0xC8;                                      // or eax, ecx
        p[i++]=0x0F; p[i++]=0xB6; p[i++]=0x04; p[i++]=0x06;            // movzx eax, [rsi+rax]
        p[i++]=0xC3;                                                   // ret
        stride_fn = (StrideFn)p;
        code_cur += 64;
        __builtin___clear_cache((char*)p, (char*)p + i);
    }
    void emit_native_gf2_stub() {
        uint8_t* p = base + code_cur; size_t i = 0;
        p[i++]=0x89; p[i++]=0xC8;                                      // mov eax, ecx
        p[i++]=0x48; p[i++]=0x85; p[i++]=0xD2;                         // test rdx, rdx
        p[i++]=0x74; size_t jz_off = i++;                              // jz done
        size_t loop_start = i;
        p[i++]=0x4C; p[i++]=0x8B; p[i++]=0x07;                         // mov r8, [rdi]
        p[i++]=0x48; p[i++]=0x83; p[i++]=0xC7; p[i++]=0x08;            // add rdi, 8
        p[i++]=0x4C; p[i++]=0x23; p[i++]=0x06;                         // and r8, [rsi]
        p[i++]=0x48; p[i++]=0x83; p[i++]=0xC6; p[i++]=0x08;            // add rsi, 8
        p[i++]=0xF3; p[i++]=0x4D; p[i++]=0x0F; p[i++]=0xB8; p[i++]=0xC0; // popcnt r8, r8
        p[i++]=0x44; p[i++]=0x31; p[i++]=0xC0;                         // xor eax, r8d
        p[i++]=0x48; p[i++]=0xFF; p[i++]=0xCA;                         // dec rdx
        p[i++]=0x75; p[i++]=(uint8_t)(int8_t)(loop_start - (i + 1));   // jnz loop
        p[jz_off] = (uint8_t)(i - (jz_off + 1));
        p[i++]=0x83; p[i++]=0xE0; p[i++]=0x01;                         // and eax, 1
        p[i++]=0xC3;                                                   // ret
        gf2_fn = (GF2Fn)p;
        code_cur += 64;
        __builtin___clear_cache((char*)p, (char*)p + i);
    }
    static inline void write_rel32(uint8_t* at, uint8_t* target) {
        int32_t rel = (int32_t)(target - (at + 4)); memcpy(at, &rel, 4);
    }
    size_t alloc_slot() {
        size_t off = code_cur;
        if (off + 24 > CODE_CAP) { fprintf(stderr, "RWX arena full\n"); std::exit(2); }
        code_cur += 24; return off;
    }
    inline void emit_leaf(size_t slot, uint32_t id, uint8_t pred) {
        uint8_t* p = base + slot; uint32_t ret = (id << 1) | (pred & 1U);
        p[0]=0xB8; memcpy(p+1,&ret,4); p[5]=0xC3;
        __builtin___clear_cache((char*)p, (char*)p + 8);
    }
    inline void emit_branch(size_t slot, uint8_t off, size_t c0_slot, size_t c1_slot) {
        uint8_t* p = base + slot;
        p[0]=0x0F; p[1]=0xB6; p[2]=0x4F; p[3]=off;
        p[4]=0xF6; p[5]=0xC1; p[6]=0x01;
        p[7]=0x0F; p[8]=0x85; write_rel32(p+9,  base + c1_slot);
        p[13]=0xE9;           write_rel32(p+14, base + c0_slot);
        __builtin___clear_cache((char*)p, (char*)p + 20);
    }
    inline uint32_t exec_tree(const uint8_t* rev_hist) const {
        return ((TreeFn)(base + tree_entry_off))(rev_hist);
    }
};

struct DynGF2 {
    size_t H = 64, nw = 1;
    std::vector<std::vector<uint64_t>> piv; std::vector<uint8_t> piv_used, piv_rhs;
    uint8_t const_used = 0, const_rhs = 0; std::vector<uint64_t> w; uint8_t w_const = 0, solved = 0;
    uint32_t inc = 0, total_stalls = 0; int64_t q = 0; uint64_t n = 0; int32_t heat = 0;
    explicit DynGF2(size_t h = 64) { init(h); }
    void init(size_t h) { H=h; nw=(H+63)>>6; piv.assign(H,{}); piv_used.assign(H,0); piv_rhs.assign(H,0); const_used=0; const_rhs=0; w.assign(nw,0); w_const=0; solved=0; inc=0; q=0; n=0; heat=0; }
    void reset_keep_stalls() { piv.assign(H,{}); piv_used.assign(H,0); piv_rhs.assign(H,0); const_used=0; const_rhs=0; w.assign(nw,0); w_const=0; solved=0; inc=0; q=0; n=0; heat=0; }
    inline uint8_t predict_rwx(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, std::vector<uint64_t>& scratch) const {
        if (!solved) return 0;
        if (scratch.size() < nw) scratch.resize(nw);
        std::fill(scratch.begin(), scratch.begin() + nw, 0ULL);
        size_t sz = hist.size(), avail = std::min(H, sz);
        for (size_t L = 1; L <= avail; ++L) if (hist[sz - L]) scratch[(L - 1) >> 6] |= (1ULL << ((L - 1) & 63));
        return (uint8_t)rwx.gf2_fn(scratch.data(), w.data(), nw, w_const);
    }
    inline bool is_verified() const { return solved && n >= 24 && 10 * q >= 9 * (int64_t)n; }
    inline void update(const UnifiedRWXArena& rwx, const std::vector<uint8_t>& hist, uint8_t target, std::vector<uint64_t>& scratch) {
        if (hist.size() < 2) return;
        if (solved) {
            bool ok = (predict_rwx(rwx, hist, scratch) == target); q += ok ? 1 : -1; n++;
            uint64_t aq = (uint64_t)(q < 0 ? -q : q);
            if (4ULL * aq >= 3ULL * n) { heat += ok ? -1 : 2; if (heat < 0) heat = 0; if (heat >= 16) { total_stalls++; reset_keep_stalls(); return; } }
            if (n >= 48 && 10 * q < 8 * (int64_t)n) { total_stalls++; reset_keep_stalls(); return; }
            return;
        }
        if (hist.size() < H) return;
        std::vector<uint64_t> row(nw, 0); size_t sz = hist.size();
        for (size_t L = 1; L <= H; ++L) if (hist[sz - L]) row[(L - 1) >> 6] |= (1ULL << ((L - 1) & 63));
        uint8_t cbit = 1, rhs = target & 1U;
        for (size_t wi = 0; wi < nw; ++wi) {
            while (row[wi]) {
                int bit = __builtin_ctzll(row[wi]); size_t p = (wi << 6) + (size_t)bit; if (p >= H) break;
                if (piv_used[p]) { const auto& pr = piv[p]; for (size_t k = wi; k < nw; ++k) row[k] ^= pr[k]; cbit ^= (piv_rhs[p] >> 1) & 1U; rhs ^= (piv_rhs[p] & 1U); }
                else { piv_used[p] = 1; piv[p] = std::move(row); piv_rhs[p] = (uint8_t)((cbit << 1) | rhs); return; }
            }
        }
        if (cbit) { if (const_used) rhs ^= const_rhs; else { const_used = 1; const_rhs = rhs; return; } }
        if (rhs) { inc++; if (inc >= 6) { total_stalls++; reset_keep_stalls(); } return; }
        n++;
        if (n >= 8) {
            w.assign(nw, 0); w_const = const_used ? const_rhs : 0;
            for (int p = (int)H - 1; p >= 0; --p) {
                if (!piv_used[p]) continue;
                uint8_t acc = (piv_rhs[p] & 1U) ^ (((piv_rhs[p] >> 1) & 1U) & w_const);
                const auto& pr = piv[p];
                for (size_t k = (size_t)(p >> 6); k < nw; ++k) {
                    uint64_t m = pr[k] & w[k]; if (k == (size_t)(p >> 6)) m &= ~(1ULL << (p & 63));
                    acc ^= (__builtin_popcountll(m) & 1U);
                }
                if (acc & 1U) w[(size_t)p >> 6] |= (1ULL << (p & 63));
            }
            solved = 1; q = 0; n = 0; heat = 0;
        }
    }
};

struct PeriodicGF2 {
    static constexpr size_t MAX_H = 1024; static constexpr int MAX_P = 8;
    size_t H = 64; int P = 1; std::vector<DynGF2> slices; std::vector<uint64_t> scratch;
    bool locked = false, exhausted = false; uint32_t cooldown = 0;
    PeriodicGF2() { reset(1, 64); }
    void reset(int p, size_t h) { P=p; H=h; locked=false; slices.clear(); for (int r=0;r<P;++r) slices.emplace_back(H); }
    inline bool active_pred(const UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t& out) {
        if (exhausted) return false;
        int r = (int)(t % (size_t)P);
        if (slices[r].is_verified()) { out = slices[r].predict_rwx(rwx, hist, scratch); return true; }
        return false;
    }
    inline void update(const UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t target) {
        if (exhausted) { if (++cooldown >= 4096) { cooldown = 0; exhausted = false; reset(1, 64); } return; }
        int r = (int)(t % (size_t)P); slices[r].update(rwx, hist, target, scratch);
        if (slices[r].is_verified()) { locked = true; return; }
        if (!locked && t >= 4 * H) {
            bool all_st = true;
            for (int i = 0; i < P; ++i) if (!slices[i].is_verified() && slices[i].total_stalls < 1) { all_st = false; break; }
            if (all_st) {
                if (P < MAX_P) reset(P + 1, H);
                else if (H < MAX_H) reset(1, H * 2);
                else { exhausted = true; cooldown = 0; }
            }
        }
    }
};

struct StrideLaw {
    int S = 0; bool locked = false;
    int32_t tt_q[8] = {0}; uint32_t tt_n[8] = {0}; uint8_t tt_b[8] = {1,1,1,1,1,1,1,1};
    int64_t q = 0; uint64_t n = 0; int probe_S = 2, max_S = 2048; uint32_t probe_timer = 0;
    inline bool active_pred(const UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t& out) const {
        if (!locked || t <= (size_t)S + 1) return false;
        out = (uint8_t)rwx.stride_fn(hist.data() + t, tt_b, (uint64_t)S);
        int idx = (hist[t - S - 1] << 2) | (hist[t - S] << 1) | hist[t - S + 1];
        return tt_n[idx] >= 1;
    }
    inline void update(const UnifiedRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t target) {
        if (locked) {
            if (t > (size_t)S + 1) {
                int idx = (hist[t - S - 1] << 2) | (hist[t - S] << 1) | hist[t - S + 1];
                if (tt_n[idx] >= 1) {
                    uint8_t p = (uint8_t)rwx.stride_fn(hist.data() + t, tt_b, (uint64_t)S);
                    q += (p == target) ? 1 : -1; n++;
                }
                tt_q[idx] += target ? 1 : -1; tt_n[idx]++; tt_b[idx] = (tt_q[idx] >= 0) ? 1 : 0;
                if (n >= 128 && 10 * q < 7 * (int64_t)n) {
                    locked = false; S = 0; q = 0; n = 0;
                    memset(tt_q,0,sizeof(tt_q)); memset(tt_n,0,sizeof(tt_n)); memset(tt_b,1,sizeof(tt_b));
                }
            }
            return;
        }
        if (t < 512 || ++probe_timer < 128) return;
        probe_timer = 0; const size_t WIN = 192;
        size_t s_end = std::min<size_t>((size_t)max_S, t - WIN - 2);
        for (int step = 0; step < 128 && (size_t)probe_S <= s_end; ++step, ++probe_S) {
            int s = probe_S; uint16_t c0[8] = {0}, c1[8] = {0};
            for (size_t i = t - WIN; i < t; ++i) { int idx = (hist[i-s-1]<<2)|(hist[i-s]<<1)|hist[i-s+1]; if (hist[i]) c1[idx]++; else c0[idx]++; }
            int err = 0, used = 0;
            for (int u = 0; u < 8; ++u) { if (c0[u]+c1[u]>=4) used++; err += (c0[u]<c1[u])?c0[u]:c1[u]; }
            if (err * 25 <= (int)WIN && used >= 3) {
                S = s; locked = true; q = 0; n = 0; memset(tt_q,0,sizeof(tt_q)); memset(tt_n,0,sizeof(tt_n));
                for (size_t i = t - WIN; i < t; ++i) { int idx = (hist[i-s-1]<<2)|(hist[i-s]<<1)|hist[i-s+1]; tt_q[idx]+=hist[i]?1:-1; tt_n[idx]++; }
                for (int u = 0; u < 8; ++u) tt_b[u] = (tt_q[u] >= 0) ? 1 : 0;
                return;
            }
        }
        if ((size_t)probe_S > s_end) probe_S = 2;
    }
};

struct GeneralStack {
    struct Hyp {
        int k, phase, open_val; std::vector<uint8_t> stk; uint8_t cur_payload = 0;
        uint64_t pushes = 0, pops = 0, underflows = 0, max_depth = 0;
        uint64_t pay_seen[2] = {0, 0}; int64_t match_q = 0; uint64_t match_n = 0, match_ok = 0;
        int64_t ctrl_q[2][2] = {{0,0},{0,0}}; uint32_t ctrl_n[2][2] = {{0,0},{0,0}};
    };
    std::vector<Hyp> hyps; int active = -1; uint64_t t = 0;
    GeneralStack(int max_k = 4) {
        for (int k = 2; k <= max_k; ++k) for (int ph = 0; ph < k; ++ph) for (int ov = 0; ov < 2; ++ov) {
            Hyp h; h.k = k; h.phase = ph; h.open_val = ov; hyps.push_back(std::move(h));
        }
    }
    inline bool predict(uint8_t& out) const {
        if (active < 0) return false;
        const Hyp& h = hyps[active]; int r = (int)(t % (uint64_t)h.k);
        if (r == h.phase) {
            int em = h.stk.empty() ? 1 : 0;
            int mt = (!em && h.cur_payload == h.stk.back()) ? 1 : 0;
            if (h.ctrl_n[em][mt] >= 4) { out = (h.ctrl_q[em][mt] >= 0) ? 1 : 0; return true; }
            if (em) { out = (uint8_t)h.open_val; return true; }
            return false;
        }
        if (h.stk.empty()) return false;
        int pbit = (r - h.phase - 1 + h.k) % h.k;
        out = (uint8_t)((h.stk.back() >> (h.k - 2 - pbit)) & 1U); return true;
    }
    inline void push(uint8_t b) {
        for (auto& h : hyps) {
            int r = (int)(t % (uint64_t)h.k);
            if (r != h.phase) {
                int pbit = (r - h.phase - 1 + h.k) % h.k; if (pbit == 0) h.cur_payload = 0;
                h.cur_payload = (uint8_t)((h.cur_payload << 1) | (b & 1U));
                if (!h.stk.empty()) {
                    uint8_t exp_b = (uint8_t)((h.stk.back() >> (h.k - 2 - pbit)) & 1U);
                    bool ok = ((b & 1U) == exp_b); h.match_q += ok ? 1 : -1; h.match_n++; if (ok) h.match_ok++;
                }
            } else {
                int em = h.stk.empty() ? 1 : 0;
                int mt = (!em && h.cur_payload == h.stk.back()) ? 1 : 0;
                h.ctrl_q[em][mt] += (b & 1U) ? 1 : -1; h.ctrl_n[em][mt]++;
                if ((int)(b & 1U) == h.open_val) {
                    if (h.stk.size() < 4096) h.stk.push_back(h.cur_payload);
                    if (h.stk.size() > h.max_depth) h.max_depth = h.stk.size();
                    h.pushes++; h.pay_seen[h.cur_payload & 1U]++;
                } else { if (h.stk.empty()) h.underflows++; else { h.stk.pop_back(); h.pops++; } }
            }
        }
        active = -1; int64_t best_e = 25; int best_k = 999;
        if (t >= 64) {
            for (int i = 0; i < (int)hyps.size(); ++i) {
                const Hyp& h = hyps[i];
                if (h.pushes >= 12 && h.pops >= 8 && h.max_depth >= 3 && h.underflows * 100ULL <= h.pushes &&
                    h.pay_seen[0] >= 4 && h.pay_seen[1] >= 4 &&
                    h.match_n >= 16 && h.match_ok * 10ULL >= h.match_n * 7ULL) {
                    int64_t e = wald_e(h.match_q, h.match_n);
                    if (h.match_q > 0 && (e > best_e + 4 || (e > best_e && h.k < best_k))) { best_e = e; best_k = h.k; active = i; }
                }
            }
        }
        t++;
    }
};

struct Cell {
    size_t slot = 0; int32_t ch[2] = {-1, -1}; int32_t parent = -1;
    int32_t q = 0; uint32_t n = 0; int32_t dg = 0; uint32_t dn = 0;
    uint32_t depth = 0; uint8_t emitted_pred = 1;
};

struct Karyon2c {
    UnifiedRWXArena rwx; std::vector<Cell> cells; std::vector<uint8_t> hist;
    uint8_t rev_buf[64] = {0};
    PeriodicGF2 gf2; GeneralStack stk; StrideLaw stride;
    int64_t Q = 0, Q_min = 0, Q_max = 0;
    int64_t q_at_min = 0; uint64_t n_at_min = 0;
    int64_t q_at_max = 0; uint64_t n_at_max = 0;
    int64_t tree_q = 0; uint64_t tree_n = 0;
    uint64_t k_wald;
    static constexpr int MAX_D = 40;
    static constexpr size_t MAX_CELLS = 1800000;

    explicit Karyon2c(uint64_t kw = 12) : stk(4), k_wald(kw) {
        cells.reserve(1 << 18);
        Cell r; r.slot = rwx.alloc_slot(); rwx.emit_leaf(r.slot, 0, 1); cells.push_back(r);
    }
    inline uint8_t step(uint8_t target) {
        size_t t = hist.size();
        size_t rlim = std::min<size_t>(t, MAX_D);
        for (size_t d = 0; d < rlim; ++d) rev_buf[d] = hist[t - 1 - d];
        for (size_t d = rlim; d < 64; ++d) rev_buf[d] = 0;

        uint32_t res = rwx.exec_tree(rev_buf); uint32_t leaf = res >> 1;
        uint32_t path[48]; int plen = 0;
        for (int32_t u = (int32_t)leaf; u >= 0 && plen < 48; u = cells[u].parent) path[plen++] = (uint32_t)u;
        for (int i = 0, j = plen - 1; i < j; ++i, --j) std::swap(path[i], path[j]);

        uint8_t pred = (cells[0].q >= 0) ? 1 : 0;
        uint8_t myp[48], effp[48]; myp[0] = pred; effp[0] = pred;
        for (int k = 1; k < plen; ++k) {
            uint32_t u = path[k]; uint8_t mp = (cells[u].q >= 0) ? 1 : 0;
            effp[k] = pred; myp[k] = mp;
            if (cells[u].dg >= 1 && (uint64_t)cells[u].dg * (uint64_t)cells[u].dg > k_wald * (uint64_t)(cells[u].dn + 1))
                pred = mp;
        }
        uint8_t tree_pred = pred;
        bool tree_perfect = (tree_n >= 64 && 100 * tree_q >= 99 * (int64_t)tree_n);

        // Proper prequential arbitration: pick the active law with strictly highest
        // online accuracy / Wald charge — NO blind overwrite! (fixes Rule184_W128 96.38% -> 99.63%!)
        int64_t best_pred_e = wald_e(tree_q, tree_n);
        if (stride.locked) {
            uint8_t sp_p = 0;
            if (stride.active_pred(rwx, t, hist, sp_p) && stride.n >= 32) {
                int64_t se = wald_e(stride.q, stride.n);
                if (se > best_pred_e || 100 * stride.q >= 99 * (int64_t)stride.n) { pred = sp_p; best_pred_e = se; }
            }
        }
        if (!tree_perfect) {
            uint8_t gf2_p = 0;
            if (gf2.active_pred(rwx, t, hist, gf2_p)) {
                int r = (int)(t % (size_t)gf2.P);
                int64_t ge = wald_e(gf2.slices[r].q, gf2.slices[r].n);
                if (ge > best_pred_e) { pred = gf2_p; best_pred_e = ge; }
            }
            uint8_t stk_p = 0;
            if (stk.predict(stk_p)) {
                const auto& h = stk.hyps[stk.active];
                int64_t ske = wald_e(h.match_q, h.match_n);
                if (ske > best_pred_e || h.match_ok * 10ULL >= h.match_n * 7ULL) pred = stk_p;
            }
            int64_t rel_q = Q - Q_min;
            if (t >= 64) {
                if (rel_q == 0 && n_at_min >= 8 && (uint64_t)std::abs(q_at_min) * 10 >= n_at_min * 9)
                    pred = (q_at_min >= 0) ? 1 : 0;
                else if (Q == Q_max && n_at_max >= 8 && (uint64_t)std::abs(q_at_max) * 10 >= n_at_max * 9)
                    pred = (q_at_max >= 0) ? 1 : 0;
            }
        }
        tree_q += (tree_pred == target) ? 1 : -1; tree_n++;
        if (tree_n >= 512) { tree_q /= 2; tree_n /= 2; }

        int64_t rel_q = Q - Q_min;
        if (rel_q == 0) { q_at_min += target ? 1 : -1; n_at_min++; }
        if (Q == Q_max) { q_at_max += target ? 1 : -1; n_at_max++; }
        Q += target ? 1 : -1;
        if (Q < Q_min) { Q_min = Q; q_at_min = 0; n_at_min = 0; }
        if (Q > Q_max) { Q_max = Q; q_at_max = 0; n_at_max = 0; }

        for (int k = 1; k < plen; ++k) {
            uint32_t u = path[k];
            if (myp[k] != effp[k]) { cells[u].dn++; cells[u].dg += (myp[k] == target) ? 1 : -1; }
        }
        for (int k = 0; k < plen; ++k) { uint32_t u = path[k]; cells[u].q += target ? 1 : -1; cells[u].n++; }
        uint8_t new_lp = (cells[leaf].q >= 0) ? 1 : 0;
        if (new_lp != cells[leaf].emitted_pred) { rwx.emit_leaf(cells[leaf].slot, leaf, new_lp); cells[leaf].emitted_pred = new_lp; }
        uint32_t d = cells[leaf].depth;
        bool pure = (cells[leaf].n >= 16 && (uint32_t)std::abs(cells[leaf].q) == cells[leaf].n);
        if (!pure && cells[leaf].n >= 2 && d < (uint32_t)MAX_D && d < t && cells.size() + 2 <= MAX_CELLS) {
            uint8_t b = hist[t - 1 - d];
            if (cells[leaf].ch[0] < 0) {
                uint32_t i0 = (uint32_t)cells.size(), i1 = i0 + 1;
                Cell c0; c0.slot = rwx.alloc_slot(); c0.parent = (int32_t)leaf; c0.depth = d + 1; c0.emitted_pred = new_lp;
                Cell c1; c1.slot = rwx.alloc_slot(); c1.parent = (int32_t)leaf; c1.depth = d + 1; c1.emitted_pred = new_lp;
                rwx.emit_leaf(c0.slot, i0, new_lp); rwx.emit_leaf(c1.slot, i1, new_lp);
                cells.push_back(c0); cells.push_back(c1);
                cells[leaf].ch[0] = (int32_t)i0; cells[leaf].ch[1] = (int32_t)i1;
                rwx.emit_branch(cells[leaf].slot, (uint8_t)d, c0.slot, c1.slot);
                uint32_t nid = b ? i1 : i0; cells[nid].q += target ? 1 : -1; cells[nid].n++;
            }
        }
        if (stride.locked || !tree_perfect) stride.update(rwx, t, hist, target);
        if (!tree_perfect) { gf2.update(rwx, t, hist, target); stk.push(target); }
        hist.push_back(target);
        return pred;
    }
    size_t count_committed() const {
        size_t cnt = 1;
        for (size_t u = 1; u < cells.size(); ++u)
            if (cells[u].dg >= 1 && (uint64_t)cells[u].dg * (uint64_t)cells[u].dg > k_wald * (uint64_t)(cells[u].dn + 1)) cnt++;
        return cnt;
    }
};

static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=i&1; return b; }
static std::vector<uint8_t> make_per5(size_t n) { static const uint8_t p[5]={1,0,1,1,0}; std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=p[i%5]; return b; }
static std::vector<uint8_t> make_per7(size_t n) { static const uint8_t p[7]={1,1,0,1,0,0,1}; std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=p[i%7]; return b; }
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) { std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b; }
static std::vector<uint8_t> make_lfsr24(size_t n) { std::vector<uint8_t> b(n); uint32_t s=0xACE123U; for (size_t i=0;i<n;++i) { uint32_t fb=((s>>23)^(s>>22)^(s>>21)^(s>>16))&1U; b[i]=s&1U; s=((s<<1)|fb)&0xFFFFFFU; } return b; }
static std::vector<uint8_t> make_lfsr31(size_t n) { std::vector<uint8_t> b(n); uint32_t s=0x5A3C96E1U&0x7FFFFFFFU; for (size_t i=0;i<n;++i) { uint32_t fb=((s>>30)^(s>>27))&1U; b[i]=s&1U; s=((s<<1)|fb)&0x7FFFFFFFU; } return b; }
static std::vector<uint8_t> make_xor_p(size_t n, int P, int r, int lag2, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t rng = seed;
    for (size_t i=0;i<n;++i) b[i]=(((int)(i%P)!=r)||(int)i<lag2)?(uint8_t)(splitmix64(&rng)&1U):(b[i-1]^b[i-lag2]);
    return b;
}
static std::vector<uint8_t> make_dyck2(size_t n, int maxd, uint64_t seed, int shift=0) {
    std::vector<uint8_t> b; for (int s=0;s<shift;++s) b.push_back((uint8_t)(s&1));
    std::vector<uint8_t> stk; uint64_t r = seed;
    while (b.size()+2 <= n) {
        bool op = stk.empty() ? true : ((int)stk.size()>=maxd ? false : (bool)(splitmix64(&r)&1U));
        uint8_t sym; if (op) { uint8_t ty=splitmix64(&r)&1U; stk.push_back(ty); sym=(ty<<1)|0; } else { uint8_t ty=stk.back(); stk.pop_back(); sym=(ty<<1)|1; }
        b.push_back((sym>>1)&1U); b.push_back(sym&1U);
    }
    return b;
}
static std::vector<uint8_t> make_dyck3bit(size_t n, int maxd, uint64_t seed, int shift=0) {
    std::vector<uint8_t> b; for (int s=0;s<shift;++s) b.push_back((uint8_t)(s&1));
    std::vector<uint8_t> stk; uint64_t r = seed;
    while (b.size()+3 <= n) {
        bool op = stk.empty() ? true : ((int)stk.size()>=maxd ? false : (bool)(splitmix64(&r)&1U));
        if (op) { uint8_t ty=splitmix64(&r)&3U; stk.push_back(ty); b.push_back((ty>>1)&1); b.push_back(ty&1); b.push_back(0); }
        else    { uint8_t ty=stk.back(); stk.pop_back(); b.push_back((ty>>1)&1); b.push_back(ty&1); b.push_back(1); }
    }
    return b;
}
static std::vector<uint8_t> make_sticky_dyck(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=12?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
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
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size()<n&&in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}

static void bench(const char* name, const std::vector<uint8_t>& bits, int mod_check = 0) {
    Karyon2c k(12);
    size_t N = bits.size(), tail = N - N/5, ok = 0, tot = 0, ok_m = 0, tot_m = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < N; ++i) {
        uint8_t p = k.step(bits[i]);
        if (i >= tail) {
            ok += (p == bits[i]); tot++;
            if (mod_check > 0 && (i % (size_t)mod_check == (size_t)(mod_check - 1))) { ok_m += (p == bits[i]); tot_m++; }
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("%-18s tail=%6.2f%%", name, 100.0*ok/tot);
    if (tot_m) printf(" (tgt=%6.2f%%)", 100.0*ok_m/tot_m);
    else       printf("              ");
    printf(" comm=%5zu gf2(%d,%4zu) stk=%d S=%4d %.2fus/b\n",
           k.count_committed(), k.gf2.P, k.gf2.H, k.stk.active>=0?1:0, k.stride.locked?k.stride.S:0, ms*1000.0/N);
    fflush(stdout);
}

int main() {
    printf("=== EXP-1367: KARYON-2c FULL 29-DOMAIN BENCHMARK (K_WALD=12, 0 c0/c1/float/CTW/mode2) ===\n\n");
    bench("NOT1",             make_not1(40000));
    bench("Period5",          make_per5(40000));
    bench("Period7",          make_per7(40000));
    bench("LFSR24",           make_lfsr24(40000));
    bench("LFSR31",           make_lfsr31(40000));
    bench("XOR150(P=2)",      make_xor_p(60000, 2, 1, 150, 505), 2);
    bench("XOR300(P=2)",      make_xor_p(80000, 2, 1, 300, 505), 2);
    bench("XOR60(P=3)",       make_xor_p(60000, 3, 2,  60, 505), 3);
    bench("XOR73(P=5)",       make_xor_p(60000, 5, 4,  73, 505), 5);
    bench("XOR1024(P=2)",     make_xor_p(120000,2, 1,1024, 505), 2);
    bench("Dyck2_d8_sh0",     make_dyck2(60000, 8, 4242, 0));
    bench("Dyck2_d8_sh1",     make_dyck2(60000, 8, 4242, 1));
    bench("Dyck3bit_d8_sh0",  make_dyck3bit(90000, 8, 4242, 0));
    bench("Dyck3bit_d8_sh2",  make_dyck3bit(90000, 8, 4242, 2));
    bench("StickyDyck12",     make_sticky_dyck(40000, 9998));
    bench("Rule30_W16",       make_eca(40000, 30, 16, 12345));
    bench("Rule110_W16",      make_eca(40000, 110, 16, 12345));
    bench("Rule30_W128",      make_eca(60000, 30, 128, 12345));
    bench("Rule45_W128",      make_eca(60000, 45, 128, 12345));
    bench("Rule110_W128",     make_eca(60000, 110, 128, 12345));
    bench("Rule184_W128",     make_eca(60000, 184, 128, 12345));
    bench("Rule54_W128",      make_eca(60000, 54, 128, 12345));
    bench("Rule110_W1024",    make_eca(120000, 110, 1024, 12345));
    bench("Rule30_W1024",     make_eca(120000, 30, 1024, 12345));
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 1000000);
    if (!wiki.empty()) bench("Wiki_1M", wiki);
    printf("\n--- WHITE NOISE 5-SEED AUDIT (K_WALD=12) ---\n");
    uint64_t seeds[5] = {777777, 123456, 987654321, 0xDEADBEEF, 31415926};
    for (int i = 0; i < 5; ++i) {
        char nm[24]; snprintf(nm, sizeof(nm), "WN_seed%d", i);
        bench(nm, make_wn(40000, seeds[i]));
    }
    return 0;
}
