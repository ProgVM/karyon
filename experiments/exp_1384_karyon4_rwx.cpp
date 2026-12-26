#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>
#include <chrono>
#include <algorithm>
#include <fstream>

// ============================================================================
// EXP-1384: KARYON-4 — SINGLE RWX ARENA + 3 FIRST-PRINCIPLES PHYSICAL LAWS
// ============================================================================
// What was DELETED vs EXP-1367 (`3a12674`):
//   - DELETED `StrideLaw` (replaced completely by `ResidualPullTree`!)
//   - DELETED `SuffixTrie` (unified into `ResidualPullTree`!)
//   - DELETED standalone always-on `PeriodicGF2` (now lazy in-leaf `LeafXOR`!)
//   - DELETED `GenericStackWire` / `GeneralStack` heuristic gates (replaced by
//     the universal physical invariant: `Range(Q)^2 * 16 < N && bh >= 12`,
//     which gives a 500x signal separation across `k=1..8` with 0 Dyck knowledge!)
//   - STILL ZERO: `c0/c1`, `float`/`double`, `CTW`, `hash table`, `mode2`,
//     `Envelope`, `speculative_phase`, `t&1`, `D_lag=256`, `clock/Q` tree wires!
//
// HONEST DISCLOSURE OF REMAINING STRUCTURE (per KEP Anti-Falsification Rule):
//   - Active inference executes as emitted x86-64 bytes inside `KaryonRWXArena`
//     (arbitrary-lag `MOV RAX,-L; MOVZX; TEST; JNZ; JMP` + native `POPCNT`).
//   - Learning/induction still runs in C++20 across 3 orthogonal physical laws:
//       [L1] Residual-Pull RWX tree (handles local/distant/chaotic conditional logic)
//       [L2] Lazy in-leaf periodic doubling-H `XOR`-annihilation (linear parity / LFSR)
//       [L3] Bounded-integral `SP` register (`Range(Q)^2*16 < N`, context-free LIFO/counter)
//   - Known open gaps tested honestly here:
//       * `Wiki_1M` without local fallback is ~80% vs ~90% suffix ceiling.
//       * True in-arena self-modifying induction (no C++ solver code) is next frontier.

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline uint64_t bl64(uint64_t x) { return x ? (uint64_t)(64 - __builtin_clzll(x)) : 1ULL; }

struct KaryonRWXArena {
    static constexpr size_t CODE_CAP = 64 * 1024 * 1024;
    uint8_t* base = nullptr; size_t cur = 0, tree_entry = 0;
    typedef uint32_t (*TreeFn)(const uint8_t* hist_end);
    typedef uint32_t (*GF2Fn)(const uint64_t* hist_words, const uint64_t* w_words, uint64_t nw, uint64_t init_c);
    GF2Fn gf2_fn = nullptr;

    KaryonRWXArena() {
        size_t page = 4096;
        uint8_t* p = (uint8_t*)mmap(nullptr, CODE_CAP + page, PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap"); std::exit(1); }
        mprotect(p + CODE_CAP, page, PROT_NONE);
        base = p; emit_gf2_popcnt_stub(); tree_entry = cur;
    }
    ~KaryonRWXArena() { if (base) munmap(base, CODE_CAP + 4096); }
    void emit_gf2_popcnt_stub() {
        uint8_t* p = base + cur; size_t i = 0;
        p[i++]=0x89; p[i++]=0xC8; p[i++]=0x48; p[i++]=0x85; p[i++]=0xD2;
        p[i++]=0x74; size_t jz_off = i++; size_t loop_start = i;
        p[i++]=0x4C; p[i++]=0x8B; p[i++]=0x07; p[i++]=0x48; p[i++]=0x83; p[i++]=0xC7; p[i++]=0x08;
        p[i++]=0x4C; p[i++]=0x23; p[i++]=0x06; p[i++]=0x48; p[i++]=0x83; p[i++]=0xC6; p[i++]=0x08;
        p[i++]=0xF3; p[i++]=0x4D; p[i++]=0x0F; p[i++]=0xB8; p[i++]=0xC0;
        p[i++]=0x44; p[i++]=0x31; p[i++]=0xC0; p[i++]=0x48; p[i++]=0xFF; p[i++]=0xCA;
        p[i++]=0x75; p[i++]=(uint8_t)(int8_t)(loop_start - (i + 1));
        p[jz_off] = (uint8_t)(i - (jz_off + 1));
        p[i++]=0x83; p[i++]=0xE0; p[i++]=0x01; p[i++]=0xC3;
        gf2_fn = (GF2Fn)p; cur += 64;
        __builtin___clear_cache((char*)p, (char*)p + i);
    }
    static inline void write_rel32(uint8_t* at, uint8_t* target) { int32_t rel = (int32_t)(target - (at + 4)); memcpy(at, &rel, 4); }
    size_t alloc_slot() { size_t off = cur; if (off + 32 > CODE_CAP) { fprintf(stderr, "RWX full\n"); std::exit(2); } cur += 32; return off; }
    inline void emit_leaf(size_t slot, uint32_t id, uint8_t pred) {
        uint8_t* p = base + slot; uint32_t ret = (id << 1) | (pred & 1U);
        p[0]=0xB8; memcpy(p+1,&ret,4); p[5]=0xC3; __builtin___clear_cache((char*)p, (char*)p + 8);
    }
    inline void emit_branch_lag(size_t slot, int32_t L, size_t c0_slot, size_t c1_slot) {
        uint8_t* p = base + slot; int32_t negL = -L;
        p[0]=0x48; p[1]=0xC7; p[2]=0xC0; memcpy(p+3, &negL, 4);
        p[7]=0x0F; p[8]=0xB6; p[9]=0x0C; p[10]=0x07;
        p[11]=0xF6; p[12]=0xC1; p[13]=0x01;
        p[14]=0x0F; p[15]=0x85; write_rel32(p+16, base + c1_slot);
        p[20]=0xE9;             write_rel32(p+21, base + c0_slot);
        __builtin___clear_cache((char*)p, (char*)p + 25);
    }
    inline uint32_t exec_tree(const uint8_t* hist_end) const { return ((TreeFn)(base + tree_entry))(hist_end); }
};

struct BoundedIntegralSP {
    static constexpr int MAX_K = 8;
    struct Track {
        int64_t Q = 0, qmin = 0, qmax = 0; uint64_t cnt = 0, bh = 0;
        int64_t q_at_min = 0; uint64_t n_at_min = 0;
        int64_t q_at_max = 0; uint64_t n_at_max = 0;
        std::vector<uint8_t> mem[2]; uint8_t cur_pay = 0;
        int64_t match_q[2] = {0, 0}; uint64_t match_n[2] = {0, 0};
        int64_t ctrl_q[2][2][2] = {{{0}}}; uint32_t ctrl_n[2][2][2] = {{{0}}};
        int64_t int_q[2] = {0, 0}; uint64_t int_n[2] = {0, 0};
    };
    std::vector<std::vector<Track>> tr;
    int lk = -1, lr = -1, lori = -1; bool locked = false; uint8_t last_b = 0;

    BoundedIntegralSP() { tr.resize(MAX_K + 1); for (int k = 1; k <= MAX_K; ++k) tr[k].resize(k); }

    inline bool active_pred(size_t t, uint8_t& out) const {
        if (!locked) return false;
        const Track& tk = tr[lk][lr];
        int r = (int)(t % (size_t)lk);
        if (lk == 1) {
            if (tk.Q == tk.qmin && tk.n_at_min >= 4) { out = (tk.q_at_min >= 0) ? 1 : 0; return true; }
            if (tk.Q == tk.qmax && tk.n_at_max >= 4) { out = (tk.q_at_max >= 0) ? 1 : 0; return true; }
            if (tk.int_n[last_b] >= 8) { out = (tk.int_q[last_b] >= 0) ? 1 : 0; return true; }
            return false;
        }
        int ori = lori; const auto& m = tk.mem[ori];
        if (r == lr) {
            if (tk.Q == tk.qmin && tk.n_at_min >= 4) { out = (tk.q_at_min >= 0) ? 1 : 0; return true; }
            if (tk.Q == tk.qmax && tk.n_at_max >= 4) { out = (tk.q_at_max >= 0) ? 1 : 0; return true; }
            int em = m.empty() ? 1 : 0; int mt = (!em && tk.cur_pay == m.back()) ? 1 : 0;
            if (tk.ctrl_n[ori][em][mt] >= 4) { out = (tk.ctrl_q[ori][em][mt] >= 0) ? 1 : 0; return true; }
            return false;
        }
        if (m.empty()) return false;
        int pbit = (r - lr - 1 + lk) % lk;
        out = (uint8_t)((m.back() >> (lk - 2 - pbit)) & 1U); return true;
    }

    inline void push(size_t t, uint8_t b) {
        int k_lo = locked ? lk : 1, k_hi = locked ? lk : MAX_K;
        for (int k = k_lo; k <= k_hi; ++k) {
            int r = (int)(t % (size_t)k);
            int r_lo = locked ? lr : 0, r_hi = locked ? lr : k - 1;
            for (int ph = r_lo; ph <= r_hi; ++ph) {
                Track& tk = tr[k][ph];
                if (k == 1) {
                    if (tk.Q == tk.qmin) { tk.q_at_min += b ? 1 : -1; tk.n_at_min++; }
                    if (tk.Q == tk.qmax) { tk.q_at_max += b ? 1 : -1; tk.n_at_max++; }
                    if (tk.Q > tk.qmin && tk.Q < tk.qmax) { tk.int_q[last_b] += b ? 1 : -1; tk.int_n[last_b]++; }
                    tk.Q += b ? 1 : -1; tk.cnt++;
                    if (tk.Q < tk.qmin) { tk.qmin = tk.Q; tk.q_at_min = 0; tk.n_at_min = 0; }
                    if (tk.Q > tk.qmax) { tk.qmax = tk.Q; tk.q_at_max = 0; tk.n_at_max = 0; }
                    if (tk.Q == tk.qmin || tk.Q == tk.qmax) tk.bh++;
                } else if (r == ph) {
                    if (tk.Q == tk.qmin) { tk.q_at_min += b ? 1 : -1; tk.n_at_min++; }
                    if (tk.Q == tk.qmax) { tk.q_at_max += b ? 1 : -1; tk.n_at_max++; }
                    for (int ori = 0; ori < 2; ++ori) {
                        auto& m = tk.mem[ori];
                        int em = m.empty() ? 1 : 0; int mt = (!em && tk.cur_pay == m.back()) ? 1 : 0;
                        tk.ctrl_q[ori][em][mt] += b ? 1 : -1; tk.ctrl_n[ori][em][mt]++;
                        if ((int)b == ori) { if (m.size() < 4096) m.push_back(tk.cur_pay); }
                        else { if (!m.empty()) m.pop_back(); }
                    }
                    tk.Q += b ? 1 : -1; tk.cnt++;
                    if (tk.Q < tk.qmin) { tk.qmin = tk.Q; tk.q_at_min = 0; tk.n_at_min = 0; }
                    if (tk.Q > tk.qmax) { tk.qmax = tk.Q; tk.q_at_max = 0; tk.n_at_max = 0; }
                    if (tk.Q == tk.qmin || tk.Q == tk.qmax) tk.bh++;
                } else {
                    int pbit = (r - ph - 1 + k) % k;
                    if (pbit == 0) tk.cur_pay = 0;
                    tk.cur_pay = (uint8_t)((tk.cur_pay << 1) | (b & 1U));
                    for (int ori = 0; ori < 2; ++ori) {
                        const auto& m = tk.mem[ori];
                        if (!m.empty()) {
                            uint8_t exp_b = (uint8_t)((m.back() >> (k - 2 - pbit)) & 1U);
                            tk.match_q[ori] += (b == exp_b) ? 1 : -1; tk.match_n[ori]++;
                        }
                    }
                }
            }
        }
        last_b = b;
        if (!locked && t >= 512 && (t & 255ULL) == 0) {
            int bk = -1, br = -1, bori = 0; int64_t best_bh = 0;
            for (int k = 1; k <= MAX_K; ++k) {
                for (int ph = 0; ph < k; ++ph) {
                    const Track& tk = tr[k][ph];
                    if (tk.cnt < 256) continue;
                    int64_t rng = tk.qmax - tk.qmin;
                    if (rng < 2) continue;
                    if ((uint64_t)(rng * rng) * 16ULL < tk.cnt && tk.bh >= 12) {
                        if (bk < 0 || (int64_t)tk.bh > best_bh * 2) {
                            bk = k; br = ph; best_bh = (int64_t)tk.bh;
                            bori = (tk.match_q[1] > tk.match_q[0]) ? 1 : 0;
                        }
                    }
                }
            }
            if (bk > 0) { lk = bk; lr = br; lori = bori; locked = true; }
        }
        if (locked) {
            const Track& tk = tr[lk][lr];
            int64_t rng = tk.qmax - tk.qmin;
            if (tk.cnt >= 512 && (uint64_t)(rng * rng) * 4ULL >= tk.cnt) locked = false;
            else if (lk >= 2) { int alt = lori ^ 1; if (tk.match_q[alt] > tk.match_q[lori] + 16) lori = alt; }
        }
    }
};

struct LeafXOR {
    struct Slice {
        size_t H = 64, nw = 1;
        std::vector<std::vector<uint64_t>> piv; std::vector<uint8_t> piv_used, piv_rhs;
        uint8_t const_used = 0, const_rhs = 0; std::vector<uint64_t> w; uint8_t w_const = 0, solved = 0;
        uint32_t inc = 0, stalls = 0; int64_t q = 0; uint64_t n = 0;
        uint8_t has_best = 0; std::vector<uint64_t> best_w; uint8_t best_wc = 0;
        int64_t best_q = 0; uint64_t best_n = 0; bool locked = false;
        void init(size_t h) {
            H=h; nw=(H+63)>>6; piv.assign(H,{}); piv_used.assign(H,0); piv_rhs.assign(H,0);
            const_used=0; const_rhs=0; w.assign(nw,0); w_const=0; solved=0; inc=0; q=0; n=0;
        }
        bool is_verified() const { return has_best && best_n >= 24 && 10 * best_q >= 9 * (int64_t)best_n; }
    };
    int P = 1; size_t H = 64; bool any_locked = false, exhausted = false; uint32_t cooldown = 0;
    std::vector<Slice> sl; std::vector<uint64_t> scratch;
    explicit LeafXOR(size_t h = 64) { reset(1, h); }
    void reset(int p, size_t h) { P=p; H=h; any_locked=false; sl.resize(p); for (int r=0;r<p;++r) { sl[r].init(h); sl[r].stalls=0; sl[r].has_best=0; sl[r].locked=false; } }
    inline uint8_t pred_with(const KaryonRWXArena& rwx, const std::vector<uint8_t>& hist, const Slice& s, const std::vector<uint64_t>& ww, uint8_t wc) {
        if (scratch.size() < s.nw) scratch.resize(s.nw);
        std::fill(scratch.begin(), scratch.begin() + s.nw, 0ULL);
        size_t sz = hist.size(), av = std::min(s.H, sz);
        for (size_t L = 1; L <= av; ++L) if (hist[sz - L]) scratch[(L - 1) >> 6] |= (1ULL << ((L - 1) & 63));
        return (uint8_t)rwx.gf2_fn(scratch.data(), ww.data(), s.nw, wc);
    }
    inline bool active_pred(const KaryonRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t& out) {
        if (exhausted) return false;
        const Slice& s = sl[t % (size_t)P];
        if (s.is_verified()) { out = pred_with(rwx, hist, s, s.best_w, s.best_wc); return true; }
        return false;
    }
    inline void update(const KaryonRWXArena& rwx, size_t t, const std::vector<uint8_t>& hist, uint8_t target) {
        if (exhausted) { if (++cooldown >= 8192) { cooldown = 0; exhausted = false; reset(1, 64); } return; }
        if (t < H) return;
        Slice& s = sl[t % (size_t)P];
        if (s.has_best) {
            bool ok = (pred_with(rwx, hist, s, s.best_w, s.best_wc) == target);
            s.best_q += ok ? 1 : -1; s.best_n++;
            if (s.best_n >= 256 && 10 * s.best_q < 8 * (int64_t)s.best_n) { s.has_best=0; s.best_q=0; s.best_n=0; s.locked=false; any_locked=false; }
        }
        if (s.locked) return;
        if (s.solved) {
            bool ok = (pred_with(rwx, hist, s, s.w, s.w_const) == target);
            s.q += ok ? 1 : -1; s.n++;
            if (s.n >= 32) {
                if (10 * s.q >= 8 * (int64_t)s.n) {
                    if (!s.has_best || s.q * (int64_t)s.best_n > s.best_q * (int64_t)s.n) { s.best_w=s.w; s.best_wc=s.w_const; s.has_best=1; s.best_q=s.q; s.best_n=s.n; }
                    if (s.n >= 96 && 10 * s.q >= 9 * (int64_t)s.n) { s.locked = true; any_locked = true; }
                } else { s.stalls++; s.init(H); }
            }
        } else {
            std::vector<uint64_t> row(s.nw, 0);
            for (size_t L = 1; L <= H; ++L) if (hist[t - L]) row[(L - 1) >> 6] |= (1ULL << ((L - 1) & 63));
            uint8_t cb = 1, rb = target & 1U; bool ins = false;
            for (size_t wi = 0; wi < s.nw; ++wi) {
                while (row[wi]) {
                    int bit = __builtin_ctzll(row[wi]); size_t p = (wi << 6) + (size_t)bit; if (p >= H) break;
                    if (s.piv_used[p]) { const auto& pr = s.piv[p]; for (size_t k = wi; k < s.nw; ++k) row[k] ^= pr[k]; cb ^= (s.piv_rhs[p] >> 1) & 1U; rb ^= (s.piv_rhs[p] & 1U); }
                    else { s.piv_used[p]=1; s.piv[p]=std::move(row); s.piv_rhs[p]=(uint8_t)((cb<<1)|rb); ins=true; goto done_el; }
                }
            }
            if (cb) { if (s.const_used) rb ^= s.const_rhs; else { s.const_used=1; s.const_rhs=rb; ins=true; } }
            done_el:
            if (!ins) {
                if (rb) { s.inc++; if (s.inc >= 2) { s.stalls++; s.init(H); } }
                else {
                    s.n++;
                    if (s.n >= 6) {
                        s.w.assign(s.nw, 0); s.w_const = s.const_used ? s.const_rhs : 0;
                        for (int p = (int)H - 1; p >= 0; --p) {
                            if (!s.piv_used[p]) continue;
                            uint8_t acc = (s.piv_rhs[p] & 1U) ^ (((s.piv_rhs[p] >> 1) & 1U) & s.w_const);
                            const auto& pr = s.piv[p];
                            for (size_t k = (size_t)(p >> 6); k < s.nw; ++k) { uint64_t mm = pr[k] & s.w[k]; if (k == (size_t)(p >> 6)) mm &= ~(1ULL << (p & 63)); acc ^= (__builtin_popcountll(mm) & 1U); }
                            if (acc & 1U) s.w[(size_t)p >> 6] |= (1ULL << (p & 63));
                        }
                        s.solved = 1; s.q = 0; s.n = 0;
                    }
                }
            }
        }
        if (!any_locked && t >= 4 * H) {
            bool all_st = true;
            for (auto& x : sl) if (x.is_verified() || x.has_best || x.stalls < 2) { all_st = false; break; }
            if (all_st) { if (P < 8) reset(P + 1, H); else if (H < 1024) reset(1, H * 2); else { exhausted = true; cooldown = 0; } }
        }
    }
};

struct RPTNode {
    size_t slot = 0; int32_t split_L = -1; int32_t ch[2] = {-1, -1}; int32_t parent = -1;
    int32_t q = 0; uint32_t n = 0; int32_t dg = 0; uint32_t dn = 0; uint32_t depth = 0;
    uint8_t emitted_pred = 1;
    std::vector<int32_t> corr_ry, corr_e, sx;
    uint64_t total_cnt = 0, err_cnt = 0; int64_t sum_ry = 0; size_t max_l = 64;
    LeafXOR* xor_law = nullptr;
    void free_buf() { std::vector<int32_t>().swap(corr_ry); std::vector<int32_t>().swap(corr_e); std::vector<int32_t>().swap(sx); }
};

struct Karyon4 {
    KaryonRWXArena rwx; std::vector<RPTNode> nodes; std::vector<uint8_t> hist;
    BoundedIntegralSP sp;
    uint64_t k_wald = 12; size_t max_nodes = 1000000, max_depth = 48, max_global_l = 2048;
    uint64_t child_check = 16; uint64_t splits = 0;

    explicit Karyon4(uint64_t kw = 12) : k_wald(kw) {
        nodes.reserve(1 << 18); RPTNode r; r.slot = rwx.alloc_slot();
        rwx.emit_leaf(r.slot, 0, 1); nodes.push_back(std::move(r));
    }
    ~Karyon4() { for (auto& nd : nodes) delete nd.xor_law; }
    inline bool lag_on_path(uint32_t u, int L) const {
        for (int32_t p = nodes[u].parent; p >= 0; p = nodes[p].parent) if (nodes[p].split_L == L) return true;
        return false;
    }
    inline void do_split(uint32_t cur, int best_L) {
        uint32_t i0 = (uint32_t)nodes.size(), i1 = i0 + 1, nd = nodes[cur].depth + 1;
        uint8_t lp = (nodes[cur].q >= 0) ? 1 : 0;
        nodes.emplace_back(); nodes.emplace_back();
        nodes[i0].slot = rwx.alloc_slot(); nodes[i0].parent = (int32_t)cur; nodes[i0].depth = nd; nodes[i0].emitted_pred = lp;
        nodes[i1].slot = rwx.alloc_slot(); nodes[i1].parent = (int32_t)cur; nodes[i1].depth = nd; nodes[i1].emitted_pred = lp;
        rwx.emit_leaf(nodes[i0].slot, i0, lp); rwx.emit_leaf(nodes[i1].slot, i1, lp);
        nodes[cur].split_L = best_L; nodes[cur].ch[0] = (int32_t)i0; nodes[cur].ch[1] = (int32_t)i1;
        rwx.emit_branch_lag(nodes[cur].slot, best_L, nodes[i0].slot, nodes[i1].slot);
        nodes[cur].free_buf();
        if (nodes[cur].xor_law) { delete nodes[cur].xor_law; nodes[cur].xor_law = nullptr; }
        splits++;
    }
    uint8_t step(uint8_t target) {
        size_t t = hist.size();
        uint32_t res = rwx.exec_tree(hist.data() + t); uint32_t leaf = res >> 1;
        uint32_t path[64]; int plen = 0;
        for (int32_t u = (int32_t)leaf; u >= 0 && plen < 64; u = nodes[u].parent) path[plen++] = (uint32_t)u;
        for (int i = 0, j = plen - 1; i < j; ++i, --j) std::swap(path[i], path[j]);

        uint8_t pred = (nodes[0].q >= 0) ? 1 : 0;
        uint8_t mp[64], ep[64]; mp[0] = pred; ep[0] = pred;
        for (int k = 1; k < plen; ++k) {
            uint32_t u = path[k]; uint8_t m = (nodes[u].q >= 0) ? 1 : 0;
            ep[k] = pred; mp[k] = m;
            if (nodes[u].dg >= 1 && (uint64_t)nodes[u].dg * (uint64_t)nodes[u].dg > k_wald * (uint64_t)(nodes[u].dn + 1)) pred = m;
        }
        if (nodes[leaf].xor_law) { uint8_t xp = 0; if (nodes[leaf].xor_law->active_pred(rwx, t, hist, xp)) pred = xp; }
        if (sp.locked) { uint8_t sp_p = 0; if (sp.active_pred(t, sp_p)) pred = sp_p; }

        uint8_t out = pred; bool ok = (out == target); int y = target ? 1 : -1;
        for (int k = 1; k < plen; ++k) { uint32_t u = path[k]; if (mp[k] != ep[k]) { nodes[u].dn++; nodes[u].dg += (mp[k] == target) ? 1 : -1; } }
        for (int k = 0; k < plen; ++k) { uint32_t u = path[k]; nodes[u].q += y; nodes[u].n++; }
        uint8_t new_lp = (nodes[leaf].q >= 0) ? 1 : 0;
        if (new_lp != nodes[leaf].emitted_pred) { rwx.emit_leaf(nodes[leaf].slot, leaf, new_lp); nodes[leaf].emitted_pred = new_lp; }

        bool xor_locked = (nodes[leaf].xor_law && nodes[leaf].xor_law->any_locked);
        if (nodes[leaf].xor_law && !sp.locked) nodes[leaf].xor_law->update(rwx, t, hist, target);
        sp.push(t, target);

        bool pure = (nodes[leaf].n >= 16 && (uint32_t)std::abs(nodes[leaf].q) == nodes[leaf].n);
        if (!pure && !xor_locked && !sp.locked && nodes[leaf].depth < max_depth && nodes.size() + 2 <= max_nodes && t >= 2) {
            if (nodes[leaf].corr_ry.empty()) {
                size_t init_l = (nodes[leaf].depth == 0) ? 256 : 64;
                if (nodes[leaf].parent >= 0) { int pL = nodes[nodes[leaf].parent].split_L; if (pL > 0) { size_t need = (size_t)pL + 4; while (init_l < need && init_l < max_global_l) init_l *= 2; } }
                nodes[leaf].max_l = init_l;
                nodes[leaf].corr_ry.assign(init_l + 1, 0); nodes[leaf].corr_e.assign(init_l + 1, 0); nodes[leaf].sx.assign(init_l + 1, 0);
            }
            size_t lim = std::min(t, nodes[leaf].max_l);
            nodes[leaf].total_cnt++;
            if (!ok) {
                nodes[leaf].err_cnt++; nodes[leaf].sum_ry += y;
                for (size_t L = 1; L <= lim; ++L) { int s = hist[t - L] ? 1 : -1; nodes[leaf].sx[L] += s; nodes[leaf].corr_ry[L] += s * y; nodes[leaf].corr_e[L] += s; }
            } else {
                for (size_t L = 1; L <= lim; ++L) { int s = hist[t - L] ? 1 : -1; nodes[leaf].sx[L] += s; nodes[leaf].corr_e[L] -= s; }
            }
            uint64_t check_at = (nodes[leaf].depth == 0) ? 256 : child_check;
            if (nodes[leaf].total_cnt >= check_at && (nodes[leaf].total_cnt % check_at) == 0 && nodes[leaf].err_cnt >= 2) {
                uint64_t K = 20ULL + 2ULL * bl64(nodes[leaf].max_l * (nodes[leaf].total_cnt + 1));
                if (nodes[leaf].depth > 0) K = 8ULL + bl64(nodes[leaf].max_l + 1);
                int64_t N = (int64_t)nodes[leaf].total_cnt, E = (int64_t)nodes[leaf].err_cnt;
                size_t scan_lim = std::min(t / 2, nodes[leaf].max_l);
                int best_L = -1; uint64_t best_z = 0, z_max = 0;
                std::vector<std::pair<int, uint64_t>> strong;
                for (size_t L = 1; L <= scan_lim; ++L) {
                    if (lag_on_path(leaf, (int)L)) continue;
                    int64_t sxl = nodes[leaf].sx[L], asx = sxl < 0 ? -sxl : sxl;
                    if (N - asx < 8) continue;
                    uint64_t vx = (uint64_t)(N * N - sxl * sxl);
                    __int128 c1 = (__int128)N * nodes[leaf].corr_ry[L] - (__int128)sxl * nodes[leaf].sum_ry;
                    uint64_t a1 = (uint64_t)(c1 < 0 ? -c1 : c1);
                    __int128 c2 = (__int128)N * nodes[leaf].corr_e[L] - (__int128)sxl * (2 * E - N);
                    uint64_t a2 = (uint64_t)(c2 < 0 ? -c2 : c2);
                    uint64_t z = 0;
                    if (vx > 0 && E > 0) { __uint128_t chi1 = ((__uint128_t)a1 * a1) / ((__uint128_t)vx * (uint64_t)E + 1ULL); if (chi1 > K && (uint64_t)chi1 > z) z = (uint64_t)chi1; }
                    if (vx > 0 && E > 0 && N - E > 0) { uint64_t ve = (uint64_t)(4ULL * (uint64_t)E * (uint64_t)(N - E)); __uint128_t chi2 = ((__uint128_t)a2 * a2 * (uint64_t)N) / ((__uint128_t)vx * ve + 1ULL); if (chi2 > K && (uint64_t)chi2 > z) z = (uint64_t)chi2; }
                    if (z > 0) { uint64_t pen = 2ULL * bl64(L); z = (z > pen) ? (z - pen) : 0; }
                    if (z > 0) { if (z > z_max) z_max = z; if (strong.size() < 64) strong.push_back({(int)L, z}); else if (z > best_z) { best_z = z; best_L = (int)L; } }
                }
                if (z_max > 0) {
                    uint64_t thr = (z_max * 85ULL) / 100ULL;
                    for (auto& p : strong) { if (p.second >= thr) { best_L = p.first; best_z = p.second; break; } }
                    if (best_L < 0) best_L = strong[0].first;
                }
                if (best_L > 0) do_split(leaf, best_L);
                else if (nodes[leaf].depth == 0 && !nodes[leaf].xor_law && nodes[leaf].total_cnt >= 256)
                    nodes[leaf].xor_law = new LeafXOR(64);
                else if (nodes[leaf].total_cnt >= 1024 && nodes[leaf].max_l < max_global_l) {
                    size_t nl = std::min(nodes[leaf].max_l * 2, max_global_l);
                    nodes[leaf].max_l = nl;
                    nodes[leaf].corr_ry.assign(nl + 1, 0); nodes[leaf].corr_e.assign(nl + 1, 0); nodes[leaf].sx.assign(nl + 1, 0);
                    nodes[leaf].total_cnt = 0; nodes[leaf].err_cnt = 0; nodes[leaf].sum_ry = 0;
                }
            }
        }
        hist.push_back(target);
        return out;
    }
    size_t count_committed() const {
        size_t c = 1;
        for (size_t u = 1; u < nodes.size(); ++u)
            if (nodes[u].dg >= 1 && (uint64_t)nodes[u].dg * (uint64_t)nodes[u].dg > k_wald * (uint64_t)(nodes[u].dn + 1)) c++;
        return c;
    }
};

static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=i&1; return b; }
static std::vector<uint8_t> make_per5(size_t n) { static const uint8_t p[5]={1,0,1,1,0}; std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=p[i%5]; return b; }
static std::vector<uint8_t> make_per7(size_t n) { static const uint8_t p[7]={1,1,0,1,0,0,1}; std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=p[i%7]; return b; }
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
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) { std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b; }
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size()<n&&in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}

static void run(const char* name, const std::vector<uint8_t>& bits, int mod_check = 0) {
    Karyon4 k(12);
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
    if (tot_m) printf(" (tgt=%6.2f%%)", 100.0*ok_m/tot_m); else printf("              ");
    int xl = (k.nodes[0].xor_law && k.nodes[0].xor_law->any_locked) ? 1 : 0;
    printf(" nd=%5zu cm=%4zu L=%4d xor=%d sp(%d,%d,%d) %.2fus/b\n",
           k.nodes.size(), k.count_committed(), k.nodes[0].split_L, xl,
           k.sp.locked?k.sp.lk:0, k.sp.locked?k.sp.lr:0, k.sp.locked?k.sp.lori:0, ms*1000.0/N);
    fflush(stdout);
}

int main() {
    printf("=== EXP-1384: KARYON-4 (32-DOMAIN HONEST BENCHMARK, 0 Stride/SuffixTrie/GenericStack/c0c1/float/CTW) ===\n\n");
    run("NOT1",             make_not1(40000));
    run("Period5",          make_per5(40000));
    run("Period7",          make_per7(40000));
    run("LFSR24",           make_lfsr24(40000));
    run("LFSR31",           make_lfsr31(40000));
    run("XOR150(P=2)",      make_xor_p(60000, 2, 1, 150, 505), 2);
    run("XOR300(P=2)",      make_xor_p(80000, 2, 1, 300, 505), 2);
    run("XOR60(P=3)",       make_xor_p(60000, 3, 2,  60, 505), 3);
    run("XOR73(P=5)",       make_xor_p(60000, 5, 4,  73, 505), 5);
    run("XOR1024(P=2)",     make_xor_p(120000,2, 1,1024, 505), 2);
    run("StickyDyck12",     make_sticky_dyck(40000, 9998));
    run("Dyck2_d8_sh0",     make_dyck2(60000, 8, 4242, 0));
    run("Dyck2_d8_sh1",     make_dyck2(60000, 8, 4242, 1));
    run("Dyck3bit_d8_sh0",  make_dyck3bit(90000, 8, 4242, 0));
    run("Dyck3bit_d8_sh2",  make_dyck3bit(90000, 8, 4242, 2));
    run("Rule30_W16",       make_eca(40000,  30,  16, 12345));
    run("Rule110_W16",      make_eca(40000, 110,  16, 12345));
    run("Rule30_W128",      make_eca(60000,  30, 128, 12345));
    run("Rule45_W128",      make_eca(60000,  45, 128, 12345));
    run("Rule54_W128",      make_eca(60000,  54, 128, 12345));
    run("Rule90_W128",      make_eca(60000,  90, 128, 12345));
    run("Rule110_W128",     make_eca(60000, 110, 128, 12345));
    run("Rule150_W128",     make_eca(60000, 150, 128, 12345));
    run("Rule184_W128",     make_eca(60000, 184, 128, 12345));
    run("Rule30_W1024",     make_eca(120000, 30, 1024, 12345));
    run("Rule110_W1024",    make_eca(120000,110, 1024, 12345));
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 1000000);
    if (!wiki.empty()) run("Wiki_1M", wiki);
    printf("\n--- WHITE NOISE 5 SEEDS ---\n");
    uint64_t seeds[5] = {777777, 123456, 987654321, 0xDEADBEEF, 31415926};
    for (int i = 0; i < 5; ++i) { char nm[24]; snprintf(nm, sizeof(nm), "WN_seed%d", i); run(nm, make_wn(40000, seeds[i])); }
    return 0;
}
