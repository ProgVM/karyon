#include "kcore_v2.h"

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// EXP-1435: Minimal native x86-64 emitter & executor on top of include/kcore_v2.h.
// - TOPO + STATE are the single source of truth (plain uint64_t link/word arrays).
// - No classes, no parsers, no external lookup tables, no runtime abstractions.
// - Emits raw x86-64 SysV ABI machine code into an RWX mapping only from TOPO,
//   caches it inside the container CODE section bound to (host_isa_id, topo_crc64).
// - Verifies:
//     1. Valid CODE cache accepted and executed directly on x86-64.
//     2. Exact bitwise checksum match vs portable C reference (opt and ASan+UBSan).
//     3. Rejection on foreign host_isa_id (ARM64 and RISCV64) while truth stays KCORE_OK.
//     4. TOPO mutation + kcore_v2_on_topo_changed() invalidates CODE (KCORE_ERR_CODE_INVALID).
//     5. Stale CODE against updated topo_crc64 rejected (KCORE_ERR_CODE_STALE_TOPO).
//     6. Re-emit + kcore_v2_bind_code() restores KCORE_OK and produces exact new checksum.
//     7. Bit-flip in CODE rejected (KCORE_ERR_CODE_CRC) while truth stays KCORE_OK.
//     8. Direct mmap(off_t) of each section (TOPO, STATE, CODE) with PROT_EXEC for CODE.

#if !defined(__x86_64__)
#error "EXP-1435 targets x86-64 SysV ABI native emission"
#endif

static constexpr size_t NUM_WORDS = 64;
static constexpr size_t TOPO_BYTES = NUM_WORDS * sizeof(uint64_t);   // 512 B (padded to 4096)
static constexpr size_t STATE_BYTES = NUM_WORDS * sizeof(uint64_t);  // 512 B (padded to 4096)

// SysV ABI: uint64_t fn(uint64_t* state /* rdi */, uint64_t rounds /* rsi */)
using NativeKernelFn = uint64_t (*)(uint64_t* state, uint64_t rounds);

static int write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::write(fd, p + done, len - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        done += static_cast<size_t>(w);
    }
    return 0;
}

static inline void emit_u8(std::vector<uint8_t>& out, uint8_t b) {
    out.push_back(b);
}

static inline void emit_i32(std::vector<uint8_t>& out, int32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
}

// Portable C reference executing the exact same TOPO wiring rule:
// For each round:
//   For i in 0..n-1:
//     dst = i, src = topo[i] % n
//     v = (state[dst] << 1) | (state[dst] >> 63)   // rol 1
//     v ^= state[src]
//     state[dst] = v
//     acc ^= v
static uint64_t ref_execute(const uint64_t* topo, size_t n, uint64_t* state, uint64_t rounds) {
    uint64_t acc = 0;
    for (uint64_t r = 0; r < rounds; r++) {
        for (size_t i = 0; i < n; i++) {
            size_t src = static_cast<size_t>(topo[i] % n);
            uint64_t v = state[i];
            v = (v << 1) | (v >> 63);
            v ^= state[src];
            state[i] = v;
            acc ^= v;
        }
    }
    return acc;
}

// Minimal raw x86-64 machine-code emitter directly from TOPO.
// Uses only rdi (state), rsi (rounds), rax (acc), rcx (tmp).
// Zero external calls, zero pointers baked into CODE (position-independent!).
static std::vector<uint8_t> emit_x86_64_from_topo(const uint64_t* topo, size_t n) {
    std::vector<uint8_t> code;
    code.reserve(64 + n * 32);

    // xor eax, eax              (31 c0)          acc = 0
    emit_u8(code, 0x31); emit_u8(code, 0xC0);
    // test rsi, rsi             (48 85 f6)       if rounds == 0 return 0
    emit_u8(code, 0x48); emit_u8(code, 0x85); emit_u8(code, 0xF6);
    // je done                   (0f 84 rel32)
    emit_u8(code, 0x0F); emit_u8(code, 0x84);
    size_t je_patch_pos = code.size();
    emit_i32(code, 0);

    size_t loop_start = code.size();
    for (size_t i = 0; i < n; i++) {
        size_t src = static_cast<size_t>(topo[i] % n);
        int32_t dst_disp = static_cast<int32_t>(i * 8u);
        int32_t src_disp = static_cast<int32_t>(src * 8u);

        // mov rcx, [rdi + dst_disp]   (48 8b 8f disp32)
        emit_u8(code, 0x48); emit_u8(code, 0x8B); emit_u8(code, 0x8F); emit_i32(code, dst_disp);
        // rol rcx, 1                  (48 d1 c1)
        emit_u8(code, 0x48); emit_u8(code, 0xD1); emit_u8(code, 0xC1);
        // xor rcx, [rdi + src_disp]   (48 33 8f disp32)
        emit_u8(code, 0x48); emit_u8(code, 0x33); emit_u8(code, 0x8F); emit_i32(code, src_disp);
        // mov [rdi + dst_disp], rcx   (48 89 8f disp32)
        emit_u8(code, 0x48); emit_u8(code, 0x89); emit_u8(code, 0x8F); emit_i32(code, dst_disp);
        // xor rax, rcx                (48 31 c8)
        emit_u8(code, 0x48); emit_u8(code, 0x31); emit_u8(code, 0xC8);
    }

    // dec rsi                   (48 ff ce)
    emit_u8(code, 0x48); emit_u8(code, 0xFF); emit_u8(code, 0xCE);
    // jne loop_start            (0f 85 rel32)
    emit_u8(code, 0x0F); emit_u8(code, 0x85);
    int32_t back_rel = static_cast<int32_t>(loop_start) - static_cast<int32_t>(code.size() + 4);
    emit_i32(code, back_rel);

    size_t done_pos = code.size();
    int32_t fwd_rel = static_cast<int32_t>(done_pos) - static_cast<int32_t>(je_patch_pos + 4);
    std::memcpy(code.data() + je_patch_pos, &fwd_rel, 4);

    // ret                       (c3)
    emit_u8(code, 0xC3);
    return code;
}

static uint64_t exec_code_page(const uint8_t* code_bytes, size_t code_len,
                               uint64_t* state, uint64_t rounds) {
    size_t map_len = static_cast<size_t>(kcore_v2_align_up(code_len));
    assert(map_len >= KCORE_V2_PAGE_SIZE);
    void* exec_mem = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(exec_mem != MAP_FAILED);
    std::memcpy(exec_mem, code_bytes, code_len);
    assert(::mprotect(exec_mem, map_len, PROT_READ | PROT_EXEC) == 0);

    NativeKernelFn fn = reinterpret_cast<NativeKernelFn>(exec_mem);
    uint64_t acc = fn(state, rounds);

    assert(::munmap(exec_mem, map_len) == 0);
    return acc;
}

static uint64_t run_container_if_valid(const KCoreHeaderV2* h,
                                       const uint8_t* map,
                                       uint64_t file_size,
                                       uint32_t host_isa_id,
                                       uint64_t* state_work,
                                       uint64_t rounds,
                                       int* out_err) {
    int err = kcore_v2_verify_code(h, map, file_size, host_isa_id);
    if (out_err) *out_err = err;
    if (err != KCORE_OK) return 0;
    return exec_code_page(map + h->code_off, static_cast<size_t>(h->code_len), state_work, rounds);
}

static uint64_t create_container(int fd,
                                 const uint64_t* topo, size_t topo_bytes,
                                 const uint64_t* state, size_t state_bytes,
                                 const std::vector<uint8_t>& code,
                                 uint32_t code_isa_id,
                                 size_t code_slot_bytes) {
    uint64_t cur = KCORE_V2_PAGE_SIZE;
    KCoreHeaderV2 h;
    std::memset(&h, 0, sizeof(h));
    h.magic     = KCORE_V2_MAGIC;
    h.version   = KCORE_V2_VERSION;
    h.page_size = KCORE_V2_PAGE_SIZE;

    h.topo_off   = cur;
    h.topo_len   = topo_bytes;
    h.topo_crc64 = kcore_v2_crc64(topo, topo_bytes);
    cur += kcore_v2_align_up(topo_bytes);

    h.state_off   = cur;
    h.state_len   = state_bytes;
    h.state_crc64 = kcore_v2_crc64(state, state_bytes);
    cur += kcore_v2_align_up(state_bytes);

    h.code_off = cur;
    assert(code.size() <= code_slot_bytes);
    kcore_v2_bind_code(&h, code_isa_id, code.data(), code.size());
    cur += kcore_v2_align_up(code_slot_bytes);

    kcore_v2_seal_header(&h);
    uint64_t total = cur;

    assert(::ftruncate(fd, static_cast<off_t>(total)) == 0);
    assert(::lseek(fd, 0, SEEK_SET) == 0);
    assert(write_all(fd, &h, sizeof(h)) == 0);
    assert(::lseek(fd, static_cast<off_t>(h.topo_off), SEEK_SET) == static_cast<off_t>(h.topo_off));
    assert(write_all(fd, topo, topo_bytes) == 0);
    assert(::lseek(fd, static_cast<off_t>(h.state_off), SEEK_SET) == static_cast<off_t>(h.state_off));
    assert(write_all(fd, state, state_bytes) == 0);
    assert(::lseek(fd, static_cast<off_t>(h.code_off), SEEK_SET) == static_cast<off_t>(h.code_off));
    assert(write_all(fd, code.data(), code.size()) == 0);
    return total;
}

int main() {
    const uint32_t host_isa = kcore_v2_host_isa();
    assert(host_isa == KCORE_ISA_X86_64);
    const uint64_t rounds = 200;

    // 1. Prepare TOPO + STATE (single source of truth)
    uint64_t topo[NUM_WORDS];
    uint64_t state_init[NUM_WORDS];
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < NUM_WORDS; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        topo[i] = (i * 13ULL + 7ULL) % NUM_WORDS;
        state_init[i] = s | 1ULL;
    }

    // 2. Emit x86-64 CODE from TOPO and write page-aligned .kcore v2 container
    std::vector<uint8_t> code1 = emit_x86_64_from_topo(topo, NUM_WORDS);
    const size_t code_slot_bytes = static_cast<size_t>(kcore_v2_align_up(code1.size()));

    const char* tmpdir = std::getenv("TMPDIR");
    std::string tmpl = (tmpdir && tmpdir[0] != '\0') ? std::string(tmpdir) : std::string(".");
    if (tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "kcore_v2_x86_XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    int fd = ::mkstemp(path_buf.data());
    assert(fd >= 0);
    const char* path = path_buf.data();

    uint64_t file_size = create_container(fd, topo, TOPO_BYTES, state_init, STATE_BYTES,
                                          code1, host_isa, code_slot_bytes);
    uint8_t* map = static_cast<uint8_t*>(::mmap(nullptr, static_cast<size_t>(file_size),
                                                PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    assert(map != MAP_FAILED);
    KCoreHeaderV2* h = reinterpret_cast<KCoreHeaderV2*>(map);

    // Check 1: Valid x86-64 CODE cache matches portable C reference bit-for-bit
    uint64_t st_ref[NUM_WORDS], st_jit[NUM_WORDS];
    std::memcpy(st_ref, map + h->state_off, STATE_BYTES);
    std::memcpy(st_jit, map + h->state_off, STATE_BYTES);
    uint64_t ref_acc1 = ref_execute(reinterpret_cast<const uint64_t*>(map + h->topo_off),
                                    NUM_WORDS, st_ref, rounds);
    int err = -1;
    uint64_t jit_acc1 = run_container_if_valid(h, map, file_size, host_isa, st_jit, rounds, &err);
    assert(err == KCORE_OK);
    assert(jit_acc1 == ref_acc1);
    assert(std::memcmp(st_jit, st_ref, STATE_BYTES) == 0);
    std::printf("[PASS] 1. valid x86-64 CODE | code=%zu B | acc=0x%016llx | state_crc=0x%016llx\n",
                code1.size(),
                static_cast<unsigned long long>(jit_acc1),
                static_cast<unsigned long long>(kcore_v2_crc64(st_jit, STATE_BYTES)));

    // Check 2: Foreign host_isa_id ARM64 rejected cleanly; truth still valid
    (void)run_container_if_valid(h, map, file_size, KCORE_ISA_ARM64, st_jit, rounds, &err);
    assert(err == KCORE_ERR_CODE_ISA);
    assert(kcore_v2_verify_truth(h, map, file_size) == KCORE_OK);
    std::printf("[PASS] 2. host_isa_id=ARM64(%u) rejected (err=%d KCORE_ERR_CODE_ISA); truth=OK\n",
                KCORE_ISA_ARM64, err);

    // Check 3: Foreign host_isa_id RISCV64 rejected cleanly; truth still valid
    (void)run_container_if_valid(h, map, file_size, KCORE_ISA_RISCV64, st_jit, rounds, &err);
    assert(err == KCORE_ERR_CODE_ISA);
    assert(kcore_v2_verify_truth(h, map, file_size) == KCORE_OK);
    std::printf("[PASS] 3. host_isa_id=RISCV64(%u) rejected (err=%d KCORE_ERR_CODE_ISA); truth=OK\n",
                KCORE_ISA_RISCV64, err);

    // Check 4: Silent CODE corruption rejected (KCORE_ERR_CODE_CRC); truth stays OK
    map[h->code_off + 7] ^= 0x40u;
    (void)run_container_if_valid(h, map, file_size, host_isa, st_jit, rounds, &err);
    assert(err == KCORE_ERR_CODE_CRC);
    assert(kcore_v2_verify_truth(h, map, file_size) == KCORE_OK);
    map[h->code_off + 7] ^= 0x40u;
    assert(kcore_v2_verify_code(h, map, file_size, host_isa) == KCORE_OK);
    std::printf("[PASS] 4. CODE bit-flip rejected (err=%d KCORE_ERR_CODE_CRC); truth=OK\n", err);

    // Check 5: Stale CODE (TOPO changed & topo_crc64 updated without invalidating CODE)
    KCoreHeaderV2 stale = *h;
    uint64_t* mapped_topo = reinterpret_cast<uint64_t*>(map + h->topo_off);
    uint64_t orig_link = mapped_topo[5];
    mapped_topo[5] = (orig_link + 19ULL) % NUM_WORDS;
    stale.topo_crc64 = kcore_v2_crc64(mapped_topo, TOPO_BYTES);
    kcore_v2_seal_header(&stale);
    assert(kcore_v2_verify_truth(&stale, map, file_size) == KCORE_OK);
    (void)run_container_if_valid(&stale, map, file_size, host_isa, st_jit, rounds, &err);
    assert(err == KCORE_ERR_CODE_STALE_TOPO);
    std::printf("[PASS] 5. stale CODE vs updated topo_crc64 rejected (err=%d KCORE_ERR_CODE_STALE_TOPO)\n", err);

    // Check 6: Mandatory kcore_v2_on_topo_changed() invalidates CODE
    kcore_v2_on_topo_changed(h, mapped_topo, TOPO_BYTES);
    assert(kcore_v2_verify_truth(h, map, file_size) == KCORE_OK);
    (void)run_container_if_valid(h, map, file_size, host_isa, st_jit, rounds, &err);
    assert(err == KCORE_ERR_CODE_INVALID);
    std::printf("[PASS] 6. kcore_v2_on_topo_changed() invalidated CODE (err=%d KCORE_ERR_CODE_INVALID); truth=OK\n", err);

    // Check 7: Re-emit CODE from modified TOPO, bind via kcore_v2_bind_code(), verify exact match
    std::vector<uint8_t> code2 = emit_x86_64_from_topo(mapped_topo, NUM_WORDS);
    assert(code2.size() <= code_slot_bytes);
    assert(std::memcmp(code1.data(), code2.data(), code2.size()) != 0);
    std::memcpy(map + h->code_off, code2.data(), code2.size());
    kcore_v2_bind_code(h, host_isa, map + h->code_off, code2.size());

    std::memcpy(st_ref, map + h->state_off, STATE_BYTES);
    std::memcpy(st_jit, map + h->state_off, STATE_BYTES);
    uint64_t ref_acc2 = ref_execute(mapped_topo, NUM_WORDS, st_ref, rounds);
    uint64_t jit_acc2 = run_container_if_valid(h, map, file_size, host_isa, st_jit, rounds, &err);
    assert(err == KCORE_OK);
    assert(jit_acc2 == ref_acc2);
    assert(jit_acc2 != jit_acc1);
    assert(std::memcmp(st_jit, st_ref, STATE_BYTES) == 0);
    std::printf("[PASS] 7. rebound x86-64 CODE | code=%zu B | acc=0x%016llx | state_crc=0x%016llx\n",
                code2.size(),
                static_cast<unsigned long long>(jit_acc2),
                static_cast<unsigned long long>(kcore_v2_crc64(st_jit, STATE_BYTES)));

    // Check 8: Direct mmap(off_t) of CODE section with PROT_READ|PROT_EXEC from file fd
    assert(::msync(map, static_cast<size_t>(file_size), MS_SYNC) == 0);
    void* direct_exec = ::mmap(nullptr, static_cast<size_t>(kcore_v2_align_up(h->code_len)),
                               PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, static_cast<off_t>(h->code_off));
    assert(direct_exec != MAP_FAILED);
    std::memcpy(st_jit, map + h->state_off, STATE_BYTES);
    NativeKernelFn direct_fn = reinterpret_cast<NativeKernelFn>(direct_exec);
    uint64_t direct_acc = direct_fn(st_jit, rounds);
    assert(direct_acc == ref_acc2);
    assert(std::memcmp(st_jit, st_ref, STATE_BYTES) == 0);
    assert(::munmap(direct_exec, static_cast<size_t>(kcore_v2_align_up(h->code_len))) == 0);
    std::printf("[PASS] 8. direct file mmap(PROT_READ|PROT_EXEC, code_off=%llu) | acc=0x%016llx\n",
                static_cast<unsigned long long>(h->code_off),
                static_cast<unsigned long long>(direct_acc));

    // Check 9: Final header/section integrity check before unmap
    assert(kcore_v2_verify_code(h, map, file_size, host_isa) == KCORE_OK);
    uint64_t final_topo_crc = h->topo_crc64;
    uint64_t code1_crc = kcore_v2_crc64(code1.data(), code1.size());
    uint64_t code2_crc = kcore_v2_crc64(code2.data(), code2.size());

    assert(::munmap(map, static_cast<size_t>(file_size)) == 0);
    ::close(fd);
    ::unlink(path);

    std::printf("ALL 9 CHECKS PASSED | file_size=%llu B | topo_crc=0x%016llx | code1_crc=0x%016llx | code2_crc=0x%016llx\n",
                static_cast<unsigned long long>(file_size),
                static_cast<unsigned long long>(final_topo_crc),
                static_cast<unsigned long long>(code1_crc),
                static_cast<unsigned long long>(code2_crc));
    return 0;
}
