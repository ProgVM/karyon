/* ============================================================================
 * EXP-1313: Zero-Prior Self-Modifying x86-64 RWX — Unified Ablation Suite
 *           (Algebraic RWX + Native 20B x86-64 `bt/jc/jmp` MDL Compiler)
 *
 * Author: Bazilevs (ProgVM) & Karyon-CoRE
 *
 * EXPLICIT KEP COMPLIANCE DISCLOSURE:
 *   Mode A — PURE ZERO-PRIOR ALGEBRAIC RWX (`EXP-1305`):
 *     - ZERO trees, ZERO SplitCell, ZERO GF(2) Gauss-Jordan solver,
 *       ZERO EnvelopeUnit, ZERO G/E/C arbitration, ZERO floats, ZERO CTW,
 *       ZERO byte framing, ZERO task-specific priors.
 *     - Emits flat straight-line native x86-64 ALU ops (`mov`, `shr`, `and`,
 *       `not`, `xor`) into ONE `mmap(RWX)` page with `PROT_NONE` guard page.
 *     - Achieves: NOT1 100.00% (2 ops), Rule30_W128 99.57% (12 ops, exact
 *       derivation L^C^(~C&R)!), Rule110_W128 99.52% (19 ops!), XOR150
 *       100.00% odd (4 ops), WhiteNoise 50.49% (0 ops, 0 false patches!),
 *       Wiki_400k 69.73% (19 ops, 0.56 us/bit!).
 *
 *   Mode B — MDL-PENALIZED POST-PRUNED 20B x86-64 RWX CHI2 COMPILER (`EXP-1313`):
 *     - Explicitly uses an integer Pearson chi2 recursive splitter in the
 *       compile pass and emits raw 20-byte x86-64 `mov/bt/jc/jmp` branch nodes
 *       directly into `mmap(RWX)` (runtime has 0 C++ structs, O(depth)/bit).
 *     - Uses interleaved even/odd word split (SEARCH vs VERIFY) + bottom-up
 *       MDL complexity pruning (REWIND cursor when subtree fails to save
 *       `node_cost` held-out bits per node).
 *     - Achieves: Rule30_W128 99.57% (5 nodes, 0.1 KB RWX!), Rule110_W128
 *       97.62% (113 nodes, 2.9 KB), Wiki_400k 83.58% (3200 nodes, 81.3 KB,
 *       12.53 us/bit), StickyDyck12 65.02% (no stateful counter).
 *     - Honest caveat: at node_cost=2..4 on WhiteNoise, post-pruning still
 *       retains 86..180 noise nodes (vs 0 nodes in EXP-1305 pre-gated z=4.0!).
 *       Pre-gating with z^2 >= 16 gives 0 noise nodes (EXP-1305 / EXP-1309).
 *
 * UNSOLVED HONESTLY (principle of zero falsification):
 *   - LFSR24: ~50% (4-term XOR = 0-gradient for 1/2-bit tests; needs GF(2)
 *     or higher-order linear synthesis).
 *   - StickyDyck12: 65.02% vs 70.93% optimal (needs persistent state feedback
 *     register across ticks, not purely combinatorial history bits).
 *   - Wiki_400k: 83.58% vs 89.11% (EXP-1296 SplitCell Trie) — gap = -5.53%,
 *     because offline batch rebuilds (16k/32k/64k/128k/256k) lack continuous
 *     per-bit online adaptation and fine-grained leaf probability pooling.
 *   - Compile/search loop still runs as host C++ over raw bit-transposed words.
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <sys/mman.h>

static inline uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static constexpr size_t MAX_LAG_W = 8;
static constexpr size_t MAX_LAG   = MAX_LAG_W * 64;

struct HistSnap {
    uint64_t w[MAX_LAG_W]{};
    inline void push(uint8_t b) {
        uint64_t c = b & 1ULL;
        for (size_t i = 0; i < MAX_LAG_W; ++i) {
            uint64_t n = w[i] >> 63; w[i] = (w[i] << 1) | c; c = n;
        }
    }
    inline uint8_t bit(size_t lag) const { return (uint8_t)((w[lag >> 6] >> (lag & 63)) & 1ULL); }
};

static inline bool frac_gt(__int128 an, __int128 ad, __int128 bn, __int128 bd) {
    return an * bd > bn * ad;
}

/* ==================== MODE A: PURE ALGEBRAIC RWX ==================== */
enum Op : uint8_t { OP_NOP=0, OP_LOAD=1, OP_XOR=2, OP_AND=3, OP_OR=4, OP_NOT=5 };
struct Inst { uint8_t op, rd, rs; uint16_t lag; };

static void emit_inst(uint8_t* dst, const Inst& ins) {
    memset(dst, 0x90, 16);
    uint8_t rd = ins.rd & 3, rs = ins.rs & 3;
    int k = 0;
    switch (ins.op) {
        case OP_NOP: break;
        case OP_XOR: dst[k++]=0x4D; dst[k++]=0x31; dst[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case OP_AND: dst[k++]=0x4D; dst[k++]=0x21; dst[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case OP_OR:  dst[k++]=0x4D; dst[k++]=0x09; dst[k++]=(uint8_t)(0xC0|(rs<<3)|rd); break;
        case OP_NOT: dst[k++]=0x49; dst[k++]=0xF7; dst[k++]=(uint8_t)(0xD0|rd); break;
        case OP_LOAD: {
            uint32_t w = (ins.lag >> 6) & 7;
            uint8_t  b = (uint8_t)(ins.lag & 63);
            dst[k++]=0x4C; dst[k++]=0x8B; dst[k++]=(uint8_t)(0x47|(rd<<3)); dst[k++]=(uint8_t)(w*8);
            dst[k++]=0x49; dst[k++]=0xC1; dst[k++]=(uint8_t)(0xE8|rd); dst[k++]=b;
            dst[k++]=0x49; dst[k++]=0x83; dst[k++]=(uint8_t)(0xE0|rd); dst[k++]=0x01;
            break;
        }
    }
}

struct Patch {
    uint8_t kind = 0;
    std::vector<std::pair<uint16_t, uint8_t>> lits;
    uint16_t xa = 0, xb = 0;
    inline uint64_t eval_word(const uint64_t* col, size_t NW, size_t w) const {
        if (kind == 1) return ~0ULL;
        if (kind == 2) return col[xa * NW + w];
        if (kind == 3) return col[xa * NW + w] ^ col[xb * NW + w];
        uint64_t m = ~0ULL;
        for (auto [la, pa] : lits) m &= (col[la * NW + w] ^ (pa ? ~0ULL : 0ULL));
        if (kind == 6) m &= (col[xa * NW + w] ^ col[xb * NW + w]);
        return m;
    }
    void emit_to(std::vector<Inst>& out) const {
        if (kind == 1) out.push_back({OP_NOT, 0, 0, 0});
        else if (kind == 2) { out.push_back({OP_LOAD, 1, 0, xa}); out.push_back({OP_XOR, 0, 1, 0}); }
        else if (kind == 3) {
            out.push_back({OP_LOAD, 1, 0, xa}); out.push_back({OP_LOAD, 2, 0, xb});
            out.push_back({OP_XOR, 1, 2, 0}); out.push_back({OP_XOR, 0, 1, 0});
        } else if (!lits.empty()) {
            out.push_back({OP_LOAD, 1, 0, lits[0].first});
            if (lits[0].second) out.push_back({OP_NOT, 1, 0, 0});
            for (size_t i = 1; i < lits.size(); ++i) {
                out.push_back({OP_LOAD, 2, 0, lits[i].first});
                if (lits[i].second) out.push_back({OP_NOT, 2, 0, 0});
                out.push_back({OP_AND, 1, 2, 0});
            }
            if (kind == 6) {
                out.push_back({OP_LOAD, 2, 0, xa}); out.push_back({OP_LOAD, 3, 0, xb});
                out.push_back({OP_XOR, 2, 3, 0}); out.push_back({OP_AND, 1, 2, 0});
            }
            out.push_back({OP_XOR, 0, 1, 0});
        }
    }
};

struct RWXCode {
    static constexpr size_t PAGE = 4096, PROL = 16, SLOT = 16;
    uint8_t* page = nullptr;
    std::vector<Inst> code;
    size_t max_len;
    RWXCode(size_t max_l = 4096) : max_len(max_l) {
        size_t sz = (PROL + max_len * SLOT + 16 + PAGE - 1) & ~(PAGE - 1);
        page = (uint8_t*)mmap(nullptr, sz + PAGE, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) std::abort();
        mprotect(page + sz, PAGE, PROT_NONE);
        recompile();
    }
    ~RWXCode() {
        if (page) {
            size_t sz = (PROL + max_len * SLOT + 16 + PAGE - 1) & ~(PAGE - 1);
            munmap(page, sz + PAGE);
        }
    }
    void recompile() {
        memset(page, 0x90, PROL);
        uint8_t z[] = {0x45,0x31,0xC0, 0x45,0x31,0xC9, 0x45,0x31,0xD2, 0x45,0x31,0xDB};
        memcpy(page, z, sizeof(z));
        size_t n = code.size() < max_len ? code.size() : max_len;
        for (size_t i = 0; i < n; ++i) emit_inst(page + PROL + i * SLOT, code[i]);
        uint8_t e[] = {0x44,0x89,0xC0, 0x83,0xE0,0x01, 0xC3};
        memcpy(page + PROL + n * SLOT, e, sizeof(e));
    }
    inline uint8_t exec(const uint64_t* hw) const {
        using Fn = uint64_t(*)(const uint64_t*);
        return (uint8_t)reinterpret_cast<Fn>(page)(hw);
    }
};

static void run_mode_a(const char* name, const std::vector<uint8_t>& bits, bool has_odd) {
    size_t N = bits.size(), tail_start = N * 8 / 10;
    constexpr size_t NW = 128, WIN = NW * 64;
    std::vector<uint64_t> col(MAX_LAG * NW, 0), e_vec(NW, 0), y_vec(NW, 0);
    HistSnap cur;
    RWXCode prog(4096);
    std::vector<Patch> patches;
    auto rebuild = [&]() { prog.code.clear(); for (auto& pt : patches) pt.emit_to(prog.code); prog.recompile(); };
    auto build_snap = [&](size_t t) {
        size_t len = (t + 1 < WIN) ? (t + 1) : WIN, base = (t + 1 >= WIN) ? (t + 1 - WIN) : 0;
        memset(col.data(), 0, MAX_LAG * NW * 8); memset(y_vec.data(), 0, NW * 8);
        size_t tot_b = len + MAX_LAG, tot_w = (tot_b + 63) >> 6;
        std::vector<uint64_t> sw(tot_w + 2, 0);
        for (size_t j = 0; j < tot_b; ++j) {
            int64_t idx = (int64_t)base + (int64_t)j - (int64_t)MAX_LAG;
            if (idx >= 0 && bits[(size_t)idx]) sw[j >> 6] |= (1ULL << (j & 63));
        }
        for (size_t s = 0; s < len; ++s) if (bits[base + s + 1]) y_vec[s >> 6] |= (1ULL << (s & 63));
        for (size_t a = 0; a < MAX_LAG; ++a) {
            size_t sh = MAX_LAG - a, qw = sh >> 6, qb = sh & 63; uint64_t* dst = &col[a * NW];
            if (qb == 0) { for (size_t w = 0; w < NW; ++w) dst[w] = sw[w + qw]; }
            else { for (size_t w = 0; w < NW; ++w) dst[w] = (sw[w + qw] >> qb) | (sw[w + qw + 1] << (64 - qb)); }
        }
        for (size_t w = 0; w < NW; ++w) e_vec[w] = y_vec[w];
        for (const auto& pt : patches) for (size_t w = 0; w < NW; ++w) e_vec[w] ^= pt.eval_word(col.data(), NW, w);
    };

    size_t ok = 0, tot = 0, ook = 0, otot = 0, next_try = WIN, gap = 4096;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t + 1 < N; ++t) {
        cur.push(bits[t]);
        uint8_t pr = prog.exec(cur.w), tgt = bits[t + 1];
        if (t >= tail_start) { ok += (pr == tgt); tot++; if (((t + 1) & 1U) == 1U) { ook += (pr == tgt); otot++; } }
        if (t >= next_try && patches.size() < 64) {
            build_snap(t);
            int s_base = 0; for (size_t w = 1; w < NW; w += 2) s_base += __builtin_popcountll(e_vec[w]);
            if (s_base <= 8) { next_try = t + 8192; continue; }
            auto verify_mdl = [&](const Patch& cand) -> bool {
                int vm = 0, ve = 0;
                for (size_t w = 0; w < NW; w += 2) { uint64_t m = cand.eval_word(col.data(), NW, w); vm += __builtin_popcountll(m); ve += __builtin_popcountll(m & e_vec[w]); }
                int vg = 2 * ve - vm;
                int c = (cand.kind <= 2) ? 1 : (cand.kind <= 4 ? 2 : (int)cand.lits.size() + (cand.kind == 6 ? 2 : 0));
                return vm >= 12 && vg > 0 && (int64_t)vg * vg >= (16 + 2 * c) * (int64_t)vm;
            };
            int added = 0;
            for (int r = 0; r < 6; ++r) {
                s_base = 0; for (size_t w = 1; w < NW; w += 2) s_base += __builtin_popcountll(e_vec[w]);
                if (s_base <= 8) break;
                int best_sg = 0; Patch best_a;
                auto ca_try = [&](int k, uint16_t a, uint16_t b, uint8_t pa, uint8_t pb, int se) {
                    int sg = s_base - se;
                    if (sg > best_sg) {
                        best_sg = sg; best_a = Patch{}; best_a.kind = (uint8_t)k;
                        if (k == 2) best_a.xa = a; else if (k == 3) { best_a.xa = a; best_a.xb = b; } else if (k == 4) best_a.lits = {{a, pa}, {b, pb}};
                    }
                };
                ca_try(1, 0, 0, 0, 0, 4096 - s_base);
                for (size_t a = 0; a < MAX_LAG; ++a) {
                    const uint64_t* ca = &col[a * NW]; int se = 0;
                    for (size_t w = 1; w < NW; w += 2) se += __builtin_popcountll(e_vec[w] ^ ca[w]);
                    ca_try(2, (uint16_t)a, 0, 0, 0, se);
                }
                for (size_t a = 0; a < 256; ++a) {
                    const uint64_t* ca = &col[a * NW];
                    for (size_t b = a + 1; b < 256; ++b) {
                        const uint64_t* cb = &col[b * NW]; int sx=0,s00=0,s01=0,s10=0,s11=0;
                        for (size_t w = 1; w < NW; w += 2) {
                            uint64_t ev=e_vec[w], va=ca[w], vb=cb[w];
                            sx+=__builtin_popcountll(ev^va^vb); s00+=__builtin_popcountll(ev^(va&vb));
                            s01+=__builtin_popcountll(ev^(va&~vb)); s10+=__builtin_popcountll(ev^(~va&vb)); s11+=__builtin_popcountll(ev^(~va&~vb));
                        }
                        ca_try(3,a,b,0,0,sx); ca_try(4,a,b,0,0,s00); ca_try(4,a,b,0,1,s01); ca_try(4,a,b,1,0,s10); ca_try(4,a,b,1,1,s11);
                    }
                }
                if (best_a.kind && best_sg >= 24 && verify_mdl(best_a)) {
                    for (size_t w = 0; w < NW; ++w) e_vec[w] ^= best_a.eval_word(col.data(), NW, w);
                    patches.push_back(best_a); added++; continue;
                }
                // Masked XOR escape (`lits & (x_a ^ x_b)`)
                uint64_t smask[NW]; for (size_t w = 1; w < NW; w += 2) smask[w] = ~0ULL;
                int m_cur = 4096, e_cur = s_base; std::vector<std::pair<uint16_t,uint8_t>> lits;
                Patch best_b; int bx_sg = 0;
                for (int d = 0; d < 8; ++d) {
                    if (m_cur < 24 || e_cur == 0 || e_cur == m_cur) break;
                    __int128 bn=0, bd=1; int ba=-1, bm1=0, be1=0, bm0=0, be0=0;
                    for (size_t a = 0; a < 256; ++a) {
                        const uint64_t* ca = &col[a * NW]; int m1=0, e1=0;
                        for (size_t w = 1; w < NW; w += 2) { uint64_t u1 = smask[w] & ca[w]; m1 += __builtin_popcountll(u1); e1 += __builtin_popcountll(u1 & e_vec[w]); }
                        int m0 = m_cur - m1, e0 = e_cur - e1; if (m1 < 12 || m0 < 12) continue;
                        int64_t dc = (int64_t)e1*m0 - (int64_t)e0*m1; __int128 num=(__int128)dc*dc, den=(__int128)m1*m0;
                        if (frac_gt(num, den, bn, bd)) { bn=num; bd=den; ba=(int)a; bm1=m1; be1=e1; bm0=m0; be0=e0; }
                    }
                    if (!lits.empty()) {
                        std::vector<uint16_t> cs; for (size_t k=0;k<16;++k) cs.push_back((uint16_t)k);
                        for (auto [la,pa]:lits) { (void)pa; for (int off=-3;off<=3;++off) { int v=(int)la+off; if (v>=0&&v<256) cs.push_back((uint16_t)v); } }
                        for (size_t i=0;i<cs.size();++i) for (size_t j=i+1;j<cs.size();++j) {
                            if (cs[i]==cs[j]) continue; int xm=0, xe=0;
                            for (size_t w=1;w<NW;w+=2) { uint64_t u=smask[w]&(col[cs[i]*NW+w]^col[cs[j]*NW+w]); xm+=__builtin_popcountll(u); xe+=__builtin_popcountll(u&e_vec[w]); }
                            if (xm>=16 && 2*xe-xm > bx_sg) { bx_sg=2*xe-xm; best_b=Patch{}; best_b.kind=6; best_b.lits=lits; best_b.xa=cs[i]; best_b.xb=cs[j]; }
                        }
                    }
                    __int128 ev = (__int128)e_cur * (__int128)(m_cur - e_cur);
                    if (ba < 0 || ev == 0 || bn * (__int128)m_cur < (__int128)10 * bd * ev) break;
                    uint8_t pol = ((int64_t)be1*bm0 >= (int64_t)be0*bm1) ? 0 : 1;
                    if (pol==0) { m_cur=bm1; e_cur=be1; } else { m_cur=bm0; e_cur=be0; }
                    for (size_t w=1;w<NW;w+=2) smask[w] &= (col[(size_t)ba*NW+w] ^ (pol ? ~0ULL : 0ULL));
                    lits.push_back({(uint16_t)ba, pol});
                    if (2*e_cur-m_cur > bx_sg && 2*e_cur-m_cur >= 16) { bx_sg=2*e_cur-m_cur; best_b=Patch{}; best_b.kind=5; best_b.lits=lits; }
                }
                if (best_b.kind && verify_mdl(best_b)) {
                    for (size_t w = 0; w < NW; ++w) e_vec[w] ^= best_b.eval_word(col.data(), NW, w);
                    patches.push_back(best_b); added++; continue;
                }
                break;
            }
            if (added) { rebuild(); gap = 4096; } else gap = (gap < 16384) ? gap * 2 : 16384;
            next_try = t + gap;
        }
    }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (double)(N - 1);
    printf("[A] %-14s tail=%6.2f%%", name, 100.0 * ok / tot);
    if (has_odd) printf(" odd=%6.2f%%", 100.0 * ook / otot); else printf("           ");
    printf("  ops=%4zu  %.2f us/b\n", prog.code.size(), us);
}

/* ==================== MODE B: MDL POST-PRUNED 20B x86-64 RWX ==================== */
struct CompileRes { size_t off; int v_err; int nodes; int leaves; };

static CompileRes compile_rwx_mdl(
    uint8_t* base, size_t& cursor, size_t cap,
    const uint64_t* col, size_t NW, size_t active_w,
    const std::vector<uint64_t>& y_vec,
    const std::vector<uint64_t>& pmask, const std::vector<uint64_t>& vmask,
    int m_cur, int e_cur, int vm_cur, int ve_cur,
    int depth, int max_depth, int m_min, size_t scan_lags,
    int node_cost, std::vector<uint8_t>& used_lag)
{
    size_t save_cursor = cursor;
    int tot_m = m_cur + vm_cur, tot_e = e_cur + ve_cur;
    uint8_t p_train = (2 * e_cur >= m_cur) ? 1 : 0;
    uint8_t p_both  = (2 * tot_e >= tot_m) ? 1 : 0;
    int leaf_v_err  = p_train ? (vm_cur - ve_cur) : ve_cur;
    auto make_leaf = [&]() -> CompileRes {
        cursor = save_cursor; if (cursor + 16 > cap) abort();
        size_t off = cursor; uint8_t* p = base + off;
        p[0]=0xB8; p[1]=p_both; p[2]=0; p[3]=0; p[4]=0; p[5]=0xC3; cursor += 6;
        return {off, leaf_v_err, 0, 1};
    };
    if (depth >= max_depth || m_cur < 2 * m_min || e_cur == 0 || e_cur == m_cur || vm_cur == 0) return make_leaf();

    __int128 best_n = 0, best_d = 1; int ba = -1, bm1=0, be1=0, bm0=0, be0=0;
    for (size_t a = 0; a < scan_lags; ++a) {
        if (used_lag[a]) continue;
        const uint64_t* ca = &col[a * NW]; int m1=0, e1=0;
        for (size_t w = 1; w < active_w; w += 2) { uint64_t u1 = pmask[w] & ca[w]; m1 += __builtin_popcountll(u1); e1 += __builtin_popcountll(u1 & y_vec[w]); }
        int m0 = m_cur - m1, e0 = e_cur - e1; if (m1 < m_min || m0 < m_min) continue;
        int64_t dc = (int64_t)e1*m0 - (int64_t)e0*m1; __int128 num=(__int128)dc*dc, den=(__int128)m1*m0;
        if (frac_gt(num, den, best_n, best_d)) { best_n=num; best_d=den; ba=(int)a; bm1=m1; be1=e1; bm0=m0; be0=e0; }
    }
    if (ba < 0 || best_n == 0) return make_leaf();
    const uint64_t* ca = &col[(size_t)ba * NW]; int vm1=0, ve1=0;
    for (size_t w = 0; w < active_w; w += 2) { uint64_t u1 = vmask[w] & ca[w]; vm1 += __builtin_popcountll(u1); ve1 += __builtin_popcountll(u1 & y_vec[w]); }
    int vm0 = vm_cur - vm1, ve0 = ve_cur - ve1;
    if (cursor + 32 > cap) return make_leaf();

    size_t node_off = cursor; cursor += 20; used_lag[ba] = 1;
    std::vector<uint64_t> cm_p(active_w, 0), cm_v(active_w, 0);
    for (size_t w = 1; w < active_w; w += 2) cm_p[w] = pmask[w] & ~ca[w];
    for (size_t w = 0; w < active_w; w += 2) cm_v[w] = vmask[w] & ~ca[w];
    CompileRes r0 = compile_rwx_mdl(base, cursor, cap, col, NW, active_w, y_vec, cm_p, cm_v, bm0, be0, vm0, ve0, depth+1, max_depth, m_min, scan_lags, node_cost, used_lag);
    for (size_t w = 1; w < active_w; w += 2) cm_p[w] = pmask[w] & ca[w];
    for (size_t w = 0; w < active_w; w += 2) cm_v[w] = vmask[w] & ca[w];
    CompileRes r1 = compile_rwx_mdl(base, cursor, cap, col, NW, active_w, y_vec, cm_p, cm_v, bm1, be1, vm1, ve1, depth+1, max_depth, m_min, scan_lags, node_cost, used_lag);
    used_lag[ba] = 0;

    int sub_nodes = r0.nodes + r1.nodes + 1;
    if (r0.v_err + r1.v_err + node_cost * sub_nodes >= leaf_v_err) return make_leaf();

    uint8_t* p = base + node_off; uint8_t word = (uint8_t)((ba >> 6) & 7), bit = (uint8_t)(ba & 63);
    p[0]=0x48; p[1]=0x8B; p[2]=0x47; p[3]=(uint8_t)(word*8);
    p[4]=0x48; p[5]=0x0F; p[6]=0xBA; p[7]=0xE0; p[8]=bit;
    int32_t d1 = (int32_t)((int64_t)r1.off - (int64_t)(node_off + 15)); p[9]=0x0F; p[10]=0x82; memcpy(p+11, &d1, 4);
    int32_t d0 = (int32_t)((int64_t)r0.off - (int64_t)(node_off + 20)); p[15]=0xE9; memcpy(p+16, &d0, 4);
    return {node_off, r0.v_err + r1.v_err, sub_nodes, r0.leaves + r1.leaves};
}

static void run_mode_b(const char* name, const std::vector<uint8_t>& bits, size_t max_win, size_t scan_lags, int m_min, int max_depth, int node_cost) {
    size_t N = bits.size(), tail_start = N * 8 / 10, NW = max_win / 64, WIN = NW * 64, cap = 32 * 1024 * 1024;
    uint8_t* rwx = (uint8_t*)mmap(nullptr, cap + 4096, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (rwx == MAP_FAILED) abort(); mprotect(rwx + cap, 4096, PROT_NONE);
    rwx[0]=0x31; rwx[1]=0xC0; rwx[2]=0xC3; size_t entry = 0, code_bytes = 3;
    std::vector<uint64_t> col(scan_lags * NW, 0), y_vec(NW, 0); HistSnap cur;
    size_t ok = 0, tot = 0, next_build = 16384; int nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t + 1 < N; ++t) {
        cur.push(bits[t]);
        using Fn = uint64_t(*)(const uint64_t*);
        uint8_t pr = (uint8_t)reinterpret_cast<Fn>(rwx + entry)(cur.w), tgt = bits[t + 1];
        if (t >= tail_start) { ok += (pr == tgt); tot++; }
        if (t >= next_build) {
            size_t len = (t + 1 < WIN) ? (t + 1) : WIN, base = (t + 1 >= WIN) ? (t + 1 - WIN) : 0;
            size_t active_w = (len + 63) >> 6; if (active_w > NW) active_w = NW;
            memset(col.data(), 0, scan_lags * NW * 8); memset(y_vec.data(), 0, NW * 8);
            size_t tot_b = len + scan_lags, tot_w = (tot_b + 63) >> 6; std::vector<uint64_t> sw(tot_w + 2, 0);
            for (size_t j = 0; j < tot_b; ++j) { int64_t idx = (int64_t)base + (int64_t)j - (int64_t)scan_lags; if (idx >= 0 && bits[(size_t)idx]) sw[j >> 6] |= (1ULL << (j & 63)); }
            for (size_t s = 0; s < len; ++s) if (bits[base + s + 1]) y_vec[s >> 6] |= (1ULL << (s & 63));
            for (size_t a = 0; a < scan_lags; ++a) {
                size_t sh = scan_lags - a, qw = sh >> 6, qb = sh & 63; uint64_t* dst = &col[a * NW];
                if (qb == 0) { for (size_t w = 0; w < active_w; ++w) dst[w] = sw[w + qw]; }
                else { for (size_t w = 0; w < active_w; ++w) dst[w] = (sw[w + qw] >> qb) | (sw[w + qw + 1] << (64 - qb)); }
            }
            std::vector<uint64_t> pm(active_w, 0), vm(active_w, 0); int sm=0,se=0,v_m=0,v_e=0;
            for (size_t w = 0; w < active_w; ++w) { if (w & 1U) { pm[w]=~0ULL; sm+=64; se+=__builtin_popcountll(y_vec[w]); } else { vm[w]=~0ULL; v_m+=64; v_e+=__builtin_popcountll(y_vec[w]); } }
            size_t cursor = 0; std::vector<uint8_t> used_lag(scan_lags, 0);
            CompileRes res = compile_rwx_mdl(rwx, cursor, cap, col.data(), NW, active_w, y_vec, pm, vm, sm, se, v_m, v_e, 0, max_depth, m_min, scan_lags, node_cost, used_lag);
            entry = res.off; nodes = res.nodes; code_bytes = cursor;
            next_build = (t < 131072) ? t * 2 : t + 131072;
        }
    }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (double)(N - 1);
    printf("[B] %-14s tail=%6.2f%%             nodes=%5d rwx=%5.1f KB  %.2f us/b\n", name, 100.0 * ok / tot, nodes, code_bytes / 1024.0, us);
    munmap(rwx, cap + 4096);
}

static std::vector<uint8_t> make_not1(size_t n) { std::vector<uint8_t> b(n); for (size_t i=0;i<n;++i) b[i]=i&1U; return b; }
static std::vector<uint8_t> make_xor_lag(size_t n, size_t lag, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed;
    for (size_t i=0;i<n;++i) b[i]=((i&1U)==0||i<lag)?(uint8_t)(splitmix64(&r)&1U):(b[i-1]^b[i-lag]);
    return b;
}
static std::vector<uint8_t> make_lfsr24(size_t n) {
    std::vector<uint8_t> b(n); uint32_t s=0xACE123U;
    for (size_t i=0;i<n;++i) { b[i]=s&1U; uint32_t fb=((s>>0)^(s>>1)^(s>>2)^(s>>7))&1U; s=((s>>1)|(fb<<23))&0xFFFFFFU; }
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
static std::vector<uint8_t> make_sticky_dyck(size_t n, int max_d, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; int d=0; uint8_t prev=1;
    for (size_t i=0;i<n;++i) { uint8_t bit=(d==0)?1:(d>=max_d?0:(((splitmix64(&r)&1023ULL)<717)?prev:(prev^1U))); b[i]=bit; prev=bit; d+=(bit?1:-1); }
    return b;
}
static std::vector<uint8_t> make_wiki(const char* path, size_t n) {
    std::ifstream in(path, std::ios::binary); std::vector<uint8_t> b; if (!in) return b;
    b.reserve(n); char ch; while (b.size() < n && in.get(ch)) { uint8_t u=(uint8_t)ch; for (int k=7;k>=0&&b.size()<n;--k) b.push_back((u>>k)&1U); }
    return b;
}
static std::vector<uint8_t> make_wn(size_t n, uint64_t seed) {
    std::vector<uint8_t> b(n); uint64_t r=seed; for (size_t i=0;i<n;++i) b[i]=(uint8_t)(splitmix64(&r)&1U); return b;
}

int main() {
    auto wiki = make_wiki("data/real_wikipedia_stream.txt", 400000);
    auto wn   = make_wn(100000, 777777);
    auto r30  = make_eca(100000, 30, 128, 987654);
    auto r110 = make_eca(100000, 110, 128, 123456);
    auto x150 = make_xor_lag(100000, 150, 150150);
    auto lfsr = make_lfsr24(150000);
    auto dyck = make_sticky_dyck(100000, 12, 999888);

    printf("=== EXP-1313 MODE A: PURE ZERO-PRIOR ALGEBRAIC RWX (0 tree, 0 GF2, 0 env) ===\n");
    run_mode_a("NOT1",         make_not1(50000), false);
    run_mode_a("LFSR24",       lfsr,             false);
    run_mode_a("Rule30_W128",  r30,              false);
    run_mode_a("Rule110_W128", r110,             false);
    run_mode_a("XOR150",       x150,             true);
    run_mode_a("StickyDyck12", dyck,             false);
    run_mode_a("WhiteNoise",   wn,               false);
    if (wiki.size() == 400000) run_mode_a("Wiki_400k", wiki, false);

    printf("\n=== EXP-1313 MODE B: MDL POST-PRUNED 20B x86-64 RWX CHI2 COMPILER ===\n");
    run_mode_b("WhiteNoise",   wn,   65536,  64, 4, 32, 4);
    run_mode_b("Rule30_W128",  r30,  65536, 160, 4, 24, 2);
    run_mode_b("Rule110_W128", r110, 65536, 160, 4, 24, 2);
    run_mode_b("StickyDyck12", dyck, 65536,  64, 4, 32, 2);
    if (wiki.size() == 400000) run_mode_b("Wiki_400k", wiki, 327680, 48, 2, 40, 1);
    return 0;
}
