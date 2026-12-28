#include "kcore_v2.h"

#include <cassert>
#include <cerrno>
#include <chrono>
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

static uint64_t crc64_bit_ref(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL;
    for (size_t i = 0; i < len; i++) {
        crc ^= static_cast<uint64_t>(p[i]);
        for (int b = 0; b < 8; b++) {
            uint64_t mask = static_cast<uint64_t>(-static_cast<int64_t>(crc & 1ULL));
            crc = (crc >> 1) ^ (0xC96C5795D7870F42ULL & mask);
        }
    }
    return ~crc;
}

static uint64_t create_kcore_file(int fd,
                                  const std::vector<uint8_t>& topo,
                                  const std::vector<uint8_t>& state,
                                  const std::vector<uint8_t>& code,
                                  const std::vector<uint8_t>& meta,
                                  uint32_t code_isa_id) {
    uint64_t cur = KCORE_V2_PAGE_SIZE;
    KCoreHeaderV2 h;
    std::memset(&h, 0, sizeof(h));
    h.magic     = KCORE_V2_MAGIC;
    h.version   = KCORE_V2_VERSION;
    h.page_size = KCORE_V2_PAGE_SIZE;

    h.topo_off   = cur;
    h.topo_len   = topo.size();
    h.topo_crc64 = kcore_v2_crc64(topo.data(), topo.size());
    cur += kcore_v2_align_up(topo.size());

    h.state_off   = cur;
    h.state_len   = state.size();
    h.state_crc64 = kcore_v2_crc64(state.data(), state.size());
    cur += kcore_v2_align_up(state.size());

    if (!code.empty()) {
        h.code_off = cur;
        kcore_v2_bind_code(&h, code_isa_id, code.data(), code.size());
        cur += kcore_v2_align_up(code.size());
    } else {
        h.code_off = 0;
        h.code_len = 0;
    }

    if (!meta.empty()) {
        h.meta_off = cur;
        h.meta_len = meta.size();
        cur += kcore_v2_align_up(meta.size());
    } else {
        h.meta_off = 0;
        h.meta_len = 0;
    }

    kcore_v2_seal_header(&h);
    uint64_t total = cur;

    assert(::ftruncate(fd, static_cast<off_t>(total)) == 0);
    assert(::lseek(fd, 0, SEEK_SET) == 0);
    assert(write_all(fd, &h, sizeof(h)) == 0);

    assert(::lseek(fd, static_cast<off_t>(h.topo_off), SEEK_SET) == static_cast<off_t>(h.topo_off));
    assert(write_all(fd, topo.data(), topo.size()) == 0);

    assert(::lseek(fd, static_cast<off_t>(h.state_off), SEEK_SET) == static_cast<off_t>(h.state_off));
    assert(write_all(fd, state.data(), state.size()) == 0);

    if (!code.empty()) {
        assert(::lseek(fd, static_cast<off_t>(h.code_off), SEEK_SET) == static_cast<off_t>(h.code_off));
        assert(write_all(fd, code.data(), code.size()) == 0);
    }
    if (!meta.empty()) {
        assert(::lseek(fd, static_cast<off_t>(h.meta_off), SEEK_SET) == static_cast<off_t>(h.meta_off));
        assert(write_all(fd, meta.data(), meta.size()) == 0);
    }
    return total;
}

static void check_section_mmap(int fd, uint64_t off, uint64_t len, const std::vector<uint8_t>& expected) {
    assert(kcore_v2_is_page_aligned(off));
    size_t map_len = static_cast<size_t>(kcore_v2_align_up(len));
    void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(off));
    assert(p != MAP_FAILED);
    assert(std::memcmp(p, expected.data(), expected.size()) == 0);
    assert(::munmap(p, map_len) == 0);
}

int main() {
    const uint32_t host_isa = kcore_v2_host_isa();
    assert(host_isa != KCORE_ISA_NONE);

    // 0. Check LUT CRC64-ECMA-182 against standard check vector & bitwise reference
    static const char k_check_vec[] = "123456789";
    uint64_t cv = kcore_v2_crc64(k_check_vec, 9);
    assert(cv == 0x995DC9BBDF1939FAULL);
    assert(cv == crc64_bit_ref(k_check_vec, 9));
    assert(kcore_v2_crc64("", 0) == 0ULL);

    // Temporary file created via mkstemp (no hardcoded /tmp path)
    const char* tmpdir = std::getenv("TMPDIR");
    std::string tmpl = (tmpdir && tmpdir[0] != '\0') ? std::string(tmpdir) : std::string(".");
    if (tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "kcore_v2_test_XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    int fd = ::mkstemp(path_buf.data());
    assert(fd >= 0);
    const char* path = path_buf.data();

    // Non-page-multiple lengths to verify strict 4096 B padding & offset alignment
    std::vector<uint8_t> topo(173);
    std::vector<uint8_t> state(5003);
    std::vector<uint8_t> code(91);
    std::vector<uint8_t> meta(37);
    for (size_t i = 0; i < topo.size();  i++) topo[i]  = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    for (size_t i = 0; i < state.size(); i++) state[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
    for (size_t i = 0; i < code.size();  i++) code[i]  = static_cast<uint8_t>((0x90u + (i & 0x3Fu)) & 0xFFu);
    const char* meta_str = "opaque-meta-not-parsed-by-core-v2-!!!";
    std::memcpy(meta.data(), meta_str, meta.size());

    // Confirm LUT CRC64 matches bitwise reference on all payload sections
    assert(kcore_v2_crc64(topo.data(), topo.size())   == crc64_bit_ref(topo.data(), topo.size()));
    assert(kcore_v2_crc64(state.data(), state.size()) == crc64_bit_ref(state.data(), state.size()));
    assert(kcore_v2_crc64(code.data(), code.size())   == crc64_bit_ref(code.data(), code.size()));

    // 1. Write valid container
    uint64_t expected_size = create_kcore_file(fd, topo, state, code, meta, host_isa);

    struct stat st {};
    assert(::fstat(fd, &st) == 0);
    assert(static_cast<uint64_t>(st.st_size) == expected_size);

    uint8_t* map = static_cast<uint8_t*>(::mmap(nullptr, static_cast<size_t>(st.st_size),
                                                PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    assert(map != MAP_FAILED);

    KCoreHeaderV2* h = reinterpret_cast<KCoreHeaderV2*>(map);
    assert(h->topo_off == 4096u);
    assert(h->state_off == 8192u);
    assert(h->code_off == 16384u);
    assert(h->meta_off == 20480u);
    assert(expected_size == 24576u);

    // Test 1: valid host_isa round-trip
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_OK);
    std::printf("[PASS] 1. valid round-trip & code cache accepted (host_isa=%u, file=%llu B)\n",
                host_isa, static_cast<unsigned long long>(expected_size));

    // Test 2: direct per-section mmap(off_t) verification
    check_section_mmap(fd, h->topo_off,  h->topo_len,  topo);
    check_section_mmap(fd, h->state_off, h->state_len, state);
    check_section_mmap(fd, h->code_off,  h->code_len,  code);
    check_section_mmap(fd, h->meta_off,  h->meta_len,  meta);
    std::printf("[PASS] 2. per-section mmap(off_t) alignment & payload exact match\n");

    // Test 3: foreign ISA rejected cleanly while truth (TOPO+STATE) remains valid
    uint32_t foreign_isa = (host_isa == KCORE_ISA_ARM64) ? KCORE_ISA_X86_64 : KCORE_ISA_ARM64;
    assert(kcore_v2_verify_truth(h, map, expected_size) == KCORE_OK);
    assert(kcore_v2_verify_code(h, map, expected_size, foreign_isa) == KCORE_ERR_CODE_ISA);
    std::printf("[PASS] 3. foreign isa_id=%u rejected (KCORE_ERR_CODE_ISA), truth remains KCORE_OK\n", foreign_isa);

    // Test 4: header unaligned offset rejected
    KCoreHeaderV2 bad_h = *h;
    bad_h.state_off += 64u;
    kcore_v2_seal_header(&bad_h);
    assert(kcore_v2_validate_header(&bad_h, expected_size) == KCORE_ERR_STATE_BOUNDS);
    std::printf("[PASS] 4. unaligned section offset rejected (KCORE_ERR_STATE_BOUNDS)\n");

    // Test 5: overlapping sections rejected
    bad_h = *h;
    bad_h.state_off = bad_h.topo_off;
    kcore_v2_seal_header(&bad_h);
    assert(kcore_v2_validate_header(&bad_h, expected_size) == KCORE_ERR_OVERLAP);
    std::printf("[PASS] 5. overlapping sections rejected (KCORE_ERR_OVERLAP)\n");

    // Test 6: silent TOPO bit-flip without updating header -> CRC64 catches it
    map[h->topo_off + 10] ^= 0x01u;
    assert(kcore_v2_verify_truth(h, map, expected_size) == KCORE_ERR_TOPO_CRC);
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_ERR_TOPO_CRC);
    map[h->topo_off + 10] ^= 0x01u;
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_OK);
    std::printf("[PASS] 6. silent TOPO flip rejected (KCORE_ERR_TOPO_CRC)\n");

    // Test 7: STATE bit-flip -> CRC64 catches it
    map[h->state_off + 77] ^= 0x80u;
    assert(kcore_v2_verify_truth(h, map, expected_size) == KCORE_ERR_STATE_CRC);
    map[h->state_off + 77] ^= 0x80u;
    std::printf("[PASS] 7. silent STATE flip rejected (KCORE_ERR_STATE_CRC)\n");

    // Test 8: CODE bit-flip -> rejected while truth stays OK
    map[h->code_off + 3] ^= 0x04u;
    assert(kcore_v2_verify_truth(h, map, expected_size) == KCORE_OK);
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_ERR_CODE_CRC);
    map[h->code_off + 3] ^= 0x04u;
    std::printf("[PASS] 8. silent CODE flip rejected (KCORE_ERR_CODE_CRC), truth remains KCORE_OK\n");

    // Test 9: TOPO modified AND topo_crc64 updated WITHOUT invalidating CODE -> STALE_TOPO caught
    KCoreHeaderV2 stale = *h;
    map[stale.topo_off + 5] ^= 0x02u;
    stale.topo_crc64 = kcore_v2_crc64(map + stale.topo_off, static_cast<size_t>(stale.topo_len));
    kcore_v2_seal_header(&stale);
    assert(kcore_v2_verify_truth(&stale, map, expected_size) == KCORE_OK);
    assert(kcore_v2_verify_code(&stale, map, expected_size, host_isa) == KCORE_ERR_CODE_STALE_TOPO);
    map[stale.topo_off + 5] ^= 0x02u;
    std::printf("[PASS] 9. stale CODE against updated topo_crc64 rejected (KCORE_ERR_CODE_STALE_TOPO)\n");

    // Test 10: mandatory kcore_v2_on_topo_changed() hook invalidates CODE, then rebind restores OK
    map[h->topo_off + 12] ^= 0x10u;
    kcore_v2_on_topo_changed(h, map + h->topo_off, static_cast<size_t>(h->topo_len));
    assert(kcore_v2_verify_truth(h, map, expected_size) == KCORE_OK);
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_ERR_CODE_INVALID);
    std::vector<uint8_t> code2 = code;
    code2[0] ^= 0x55u;
    std::memcpy(map + h->code_off, code2.data(), code2.size());
    kcore_v2_bind_code(h, host_isa, map + h->code_off, code2.size());
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_OK);
    std::printf("[PASS] 10. on_topo_changed() invalidates CODE; rebind restores KCORE_OK\n");

    // Test 11: corrupted header CRC64 caught
    uint8_t saved_byte = map[12];
    map[12] ^= 0x01u;
    assert(kcore_v2_validate_header(h, expected_size) == KCORE_ERR_HEADER_CRC);
    map[12] = saved_byte;
    assert(kcore_v2_verify_code(h, map, expected_size, host_isa) == KCORE_OK);
    std::printf("[PASS] 11. corrupted header rejected (KCORE_ERR_HEADER_CRC)\n");

    // Cleanup mapped test file
    assert(::munmap(map, static_cast<size_t>(st.st_size)) == 0);
    ::close(fd);
    ::unlink(path);

    // Quick CRC64 LUT throughput check on 16 MiB buffer
    std::vector<uint8_t> bench(16u * 1024u * 1024u);
    for (size_t i = 0; i < bench.size(); i++) bench[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    auto t0 = std::chrono::steady_clock::now();
    volatile uint64_t b_crc = kcore_v2_crc64(bench.data(), bench.size());
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double mbps = (static_cast<double>(bench.size()) / (1024.0 * 1024.0)) / (ms / 1000.0);
    std::printf("CRC64_LUT 16MiB: crc=0x%016llx | %.2f ms | %.1f MiB/s\n",
                static_cast<unsigned long long>(b_crc), ms, mbps);

    std::printf("ALL 11 TESTS PASSED | sizeof(KCoreHeaderV2)=%zu | page_size=%u\n",
                sizeof(KCoreHeaderV2), KCORE_V2_PAGE_SIZE);
    return 0;
}
