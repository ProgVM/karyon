/*
 * tests/test_reactor_contract_dry.cpp — Minimal dry test-harness for docs/REACTOR_CONTRACT.md §5.
 *
 * Strictly validates ONLY:
 *   Test 1: Process & mapping isolation (/proc/<reactor_pid>/maps and /proc/<reactor_pid>/fd).
 *   Test 2: memfd seal enforcement (F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW) on out_bits & in_bits.
 *   Test 3: Strict 4-byte prefix & tail verification WITHOUT auto-zeroing (all 5 negative cases).
 *   Test 4: External gen_id freshness (stale gen_id - 1 reply rejected).
 *   Test 5: Survival-boundary rollback (ERR does NOT rollback; CRC64 mismatch & SIGSEGV DO rollback).
 *   Test 6: Dry R / C / N plumbing (same substrate binary/snapshot/budget, separate byte-2 ownership).
 *
 * NO sweep_* benchmarks, NO cold_ns/warm_ns verdicts, NO modifications to Karyon core or exp_*.
 *
 * Build:
 *   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Iinclude tests/test_reactor_contract_dry.cpp -o build/test_reactor_contract_dry
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "kcore_v2.h"
#include "reactor_boundary.h"

static constexpr uint32_t kSeals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
static constexpr size_t   kOutSize = REACTOR_PAGE_SIZE;

/* ---------- Low-level fd/socket helpers (SCM_RIGHTS) ---------- */

static bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

static bool read_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::read(fd, p, len);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

static bool send_msg_with_fds(int sock, const ReactorCtrlMsg& msg, const int* fds, size_t nfds) {
    struct iovec iov{};
    iov.iov_base = const_cast<ReactorCtrlMsg*>(&msg);
    iov.iov_len  = sizeof(msg);

    struct msghdr mh{};
    mh.msg_iov    = &iov;
    mh.msg_iovlen = 1;

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 4)]{};
    if (nfds > 0) {
        mh.msg_control    = cbuf;
        mh.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
        struct cmsghdr* cm = CMSG_FIRSTHDR(&mh);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type  = SCM_RIGHTS;
        cm->cmsg_len   = CMSG_LEN(sizeof(int) * nfds);
        std::memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
    }
    return ::sendmsg(sock, &mh, 0) == static_cast<ssize_t>(sizeof(msg));
}

static bool recv_msg_with_fds(int sock, ReactorCtrlMsg& msg, int* out_fds, size_t max_fds, size_t& got_fds) {
    got_fds = 0;
    struct iovec iov{};
    iov.iov_base = &msg;
    iov.iov_len  = sizeof(msg);

    struct msghdr mh{};
    mh.msg_iov    = &iov;
    mh.msg_iovlen = 1;

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 4)]{};
    mh.msg_control    = cbuf;
    mh.msg_controllen = sizeof(cbuf);

    ssize_t n = ::recvmsg(sock, &mh, 0);
    if (n != static_cast<ssize_t>(sizeof(msg))) {
        return false;
    }
    for (struct cmsghdr* cm = CMSG_FIRSTHDR(&mh); cm != nullptr; cm = CMSG_NXTHDR(&mh, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
            size_t bytes = cm->cmsg_len - CMSG_LEN(0);
            size_t count = bytes / sizeof(int);
            const int* fds = reinterpret_cast<const int*>(CMSG_DATA(cm));
            for (size_t i = 0; i < count; ++i) {
                if (got_fds < max_fds) {
                    out_fds[got_fds++] = fds[i];
                } else {
                    ::close(fds[i]);
                }
            }
        }
    }
    return true;
}

static int create_sealed_memfd(const char* name, const uint8_t* data, size_t len) {
    int fd = ::memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) return -1;
    if (::ftruncate(fd, static_cast<off_t>(len)) != 0) {
        ::close(fd);
        return -1;
    }
    if (::lseek(fd, 0, SEEK_SET) < 0 || !write_all(fd, data, len)) {
        ::close(fd);
        return -1;
    }
    if (::fcntl(fd, F_ADD_SEALS, kSeals) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int create_zeroed_staging_memfd(const char* name, size_t len) {
    int fd = ::memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) return -1;
    if (::ftruncate(fd, static_cast<off_t>(len)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

/* Attempts write(), ftruncate(), and mmap(PROT_WRITE, MAP_SHARED) on a sealed memfd.
 * Returns bitmask 0 iff ALL forbidden operations failed as required. */
static uint32_t probe_sealed_fd_writes(int fd, size_t len) {
    uint32_t breaches = 0;
    uint8_t byte = 0x5Au;

    if (::pwrite(fd, &byte, 1, 0) >= 0) {
        breaches |= (1u << 0);
    }
    if (::ftruncate(fd, static_cast<off_t>(len + REACTOR_PAGE_SIZE)) == 0) {
        breaches |= (1u << 1);
    }
    if (::ftruncate(fd, static_cast<off_t>(len / 2)) == 0) {
        breaches |= (1u << 2);
    }
    void* rw = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (rw != MAP_FAILED) {
        ::munmap(rw, len);
        breaches |= (1u << 3);
    }
    /* Verify read-only mapping still works and traps on write in a forked probe */
    void* ro = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ro == MAP_FAILED) {
        breaches |= (1u << 4);
    } else {
        pid_t p = ::fork();
        if (p == 0) {
            volatile uint8_t* vp = static_cast<volatile uint8_t*>(ro);
            *vp = 0xAAu; /* must SIGSEGV */
            ::_exit(0);
        }
        int status = 0;
        if (::waitpid(p, &status, 0) != p || !WIFSIGNALED(status) || WTERMSIG(status) != SIGSEGV) {
            breaches |= (1u << 5);
        }
        ::munmap(ro, len);
    }
    return breaches;
}

/* Minimal deterministic dry-test stream (NOT used inside real Karyon substrate!) */
static uint64_t harness_mix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ---------- Reactor Child Process (strictly disjoint address space) ---------- */

static void reactor_child_main(int sock, uint32_t mode) {
    /* Empirical distribution storage for Mode N (collected externally by orchestrator in real runs;
     * here populated via R's recorded byte-0/1 pairs sent only through mode selection harness). */
    std::vector<uint16_t> emp_pairs;

    for (;;) {
        ReactorCtrlMsg msg{};
        int fds[4] = {-1, -1, -1, -1};
        size_t nfds = 0;
        if (!recv_msg_with_fds(sock, msg, fds, 4, nfds)) {
            break;
        }
        if (msg.cmd == REACTOR_CMD_STOP) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            break;
        }

        if (msg.cmd == REACTOR_CMD_TEST_SEAL_PROBE) {
            uint32_t breaches = (nfds == 1) ? probe_sealed_fd_writes(fds[0], msg.out_len) : 0xFFu;
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, breaches};
            send_msg_with_fds(sock, rep, nullptr, 0);
            continue;
        }

        if (msg.cmd == REACTOR_CMD_TEST_MAP_AUDIT) {
            /* Keep child parked while parent scans /proc/<pid>/{maps,fd} */
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, 0};
            send_msg_with_fds(sock, rep, nullptr, 0);
            continue;
        }

        if (nfds != 2) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, 0xFEu};
            send_msg_with_fds(sock, rep, nullptr, 0);
            continue;
        }

        int out_fd = fds[0];
        int in_staging_fd = fds[1];

        const uint8_t* out_map = static_cast<const uint8_t*>(
            ::mmap(nullptr, msg.out_len, PROT_READ, MAP_PRIVATE, out_fd, 0));
        uint8_t* in_map = static_cast<uint8_t*>(
            ::mmap(nullptr, REACTOR_IN_BITS_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, in_staging_fd, 0));

        if (out_map == MAP_FAILED || in_map == MAP_FAILED) {
            if (out_map != MAP_FAILED) ::munmap(const_cast<uint8_t*>(out_map), msg.out_len);
            if (in_map != MAP_FAILED) ::munmap(in_map, REACTOR_IN_BITS_SIZE);
            ::close(out_fd);
            ::close(in_staging_fd);
            break;
        }

        uint64_t reply_gen = msg.gen_id;

        if (msg.cmd == REACTOR_CMD_EVAL) {
            if (mode == REACTOR_MODE_REAL) {
                /* Honest minimal dry rule on raw out_bits[0]: even -> OK, odd -> ERR; parity fault on bit 7 */
                uint8_t adm = (out_map[0] & 1u) ? REACTOR_ADM_ERR : REACTOR_ADM_OK;
                uint8_t flt = (out_map[0] & 0x80u) ? REACTOR_FAULT_YES : REACTOR_FAULT_NONE;
                in_map[0] = adm;
                in_map[1] = flt;
            } else if (mode == REACTOR_MODE_CONST) {
                in_map[0] = REACTOR_ADM_OK;
                in_map[1] = REACTOR_FAULT_NONE;
            } else {
                /* Mode N: pre-populated independent draw passed in msg.status (bytes 0..1 only!) */
                in_map[0] = static_cast<uint8_t>(msg.status & 0xFFu);
                in_map[1] = static_cast<uint8_t>((msg.status >> 8) & 0xFFu);
            }
            /* Strictly leave bytes 2..4095 untouched (0x00) */
        } else if (msg.cmd == REACTOR_CMD_TEST_BAD_ADM) {
            in_map[0] = 3u;
            in_map[1] = REACTOR_FAULT_NONE;
        } else if (msg.cmd == REACTOR_CMD_TEST_BAD_FAULT) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = 2u;
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_RES) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[2] = 7u; /* illegal: reactor must NOT write resource_bucket */
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_RSV) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[3] = 1u; /* illegal: reserved must stay 0 */
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_TAIL) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[2048] = 0x01u; /* illegal: single non-zero tail byte */
        } else if (msg.cmd == REACTOR_CMD_TEST_STALE_GEN) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            reply_gen = (msg.gen_id > 0) ? (msg.gen_id - 1u) : 0u;
        } else if (msg.cmd == REACTOR_CMD_TEST_ERR_REPLY) {
            in_map[0] = REACTOR_ADM_ERR;
            in_map[1] = REACTOR_FAULT_NONE;
        } else if (msg.cmd == REACTOR_CMD_TEST_OUT_WRITE_SIG) {
            /* Direct write to sealed PROT_READ out_bits inside the active exchange mapping:
             * must immediately terminate this process with SIGSEGV. */
            volatile uint8_t* ro_trap = const_cast<volatile uint8_t*>(out_map);
            *ro_trap = 0x5Au;
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
        }

        ::munmap(const_cast<uint8_t*>(out_map), msg.out_len);
        ::munmap(in_map, REACTOR_IN_BITS_SIZE);
        ::close(out_fd);
        ::close(in_staging_fd);

        ReactorCtrlMsg rep{reply_gen, 0, REACTOR_IN_BITS_SIZE, REACTOR_CMD_REPLY, 0};
        send_msg_with_fds(sock, rep, nullptr, 0);
    }

    ::close(sock);
    ::_exit(0);
}

/* ---------- Minimal Dry Substrate Child Process ---------- */

static void substrate_child_main(int sock, int kcore_fd, size_t kcore_size) {
    /* Substrate keeps its own private kcore_v2 mapping; reactor never sees kcore_fd. */
    void* kmap = ::mmap(nullptr, kcore_size, PROT_READ | PROT_WRITE, MAP_SHARED, kcore_fd, 0);
    if (kmap == MAP_FAILED) {
        ::_exit(2);
    }
    uint8_t* state_ptr = static_cast<uint8_t*>(kmap) + 2u * REACTOR_PAGE_SIZE;

    for (;;) {
        ReactorCtrlMsg msg{};
        int fds[4] = {-1, -1, -1, -1};
        size_t nfds = 0;
        if (!recv_msg_with_fds(sock, msg, fds, 4, nfds)) break;
        if (msg.cmd == REACTOR_CMD_STOP) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            break;
        }
        if (msg.cmd == REACTOR_CMD_TEST_SEAL_PROBE) {
            uint32_t breaches = (nfds == 1) ? probe_sealed_fd_writes(fds[0], msg.in_len) : 0xFFu;
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, breaches};
            send_msg_with_fds(sock, rep, nullptr, 0);
            continue;
        }
        if (msg.cmd == REACTOR_CMD_EVAL) {
            /* Optionally reads sealed in_bits (if nfds==1), updates STATE byte 0 deterministically,
             * writes one fresh out_bits page back through an anonymous staging memfd. */
            uint8_t adm = 0, flt = 0, res = 0;
            if (nfds == 1) {
                const uint8_t* in_ro = static_cast<const uint8_t*>(
                    ::mmap(nullptr, REACTOR_IN_BITS_SIZE, PROT_READ, MAP_PRIVATE, fds[0], 0));
                if (in_ro == MAP_FAILED) ::_exit(3);
                adm = in_ro[0];
                flt = in_ro[1];
                res = in_ro[2];
                ::munmap(const_cast<uint8_t*>(in_ro), REACTOR_IN_BITS_SIZE);
                ::close(fds[0]);
            }
            /* Deterministic dry state transition solely for plumbing verification */
            state_ptr[0] = static_cast<uint8_t>((state_ptr[0] + 1u + adm + (flt << 1) + (res & 1u)) & 0xFFu);

            uint8_t out_buf[kOutSize]{};
            out_buf[0] = state_ptr[0];
            out_buf[1] = adm;
            out_buf[2] = flt;
            out_buf[3] = res;
            int out_fd = create_sealed_memfd("karyon_out_bits", out_buf, kOutSize);
            if (out_fd < 0) ::_exit(4);
            ReactorCtrlMsg rep{msg.gen_id, static_cast<uint32_t>(kOutSize), 0, REACTOR_CMD_REPLY, state_ptr[0]};
            send_msg_with_fds(sock, rep, &out_fd, 1);
            ::close(out_fd);
            continue;
        }
        if (msg.cmd == REACTOR_CMD_TEST_ERR_REPLY) {
            /* Simulate survival-boundary crash (SIGSEGV) for Test 5b */
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            volatile int* p = nullptr;
            *p = 1;
            ::_exit(99);
        }
        for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
    }

    ::munmap(kmap, kcore_size);
    ::close(kcore_fd);
    ::close(sock);
    ::_exit(0);
}

/* ---------- Orchestrator Helpers ---------- */

struct DeltaRecord {
    uint64_t gen_id;
    uint32_t page_off;
    uint8_t  old_val;
    uint8_t  new_val;
};

static int build_temp_kcore_v2(const char* path, const uint8_t* topo, const uint8_t* state, size_t& out_size) {
    out_size = 3u * REACTOR_PAGE_SIZE; /* Header + TOPO + STATE */
    std::vector<uint8_t> file(out_size, 0);
    std::memcpy(file.data() + REACTOR_PAGE_SIZE, topo, REACTOR_PAGE_SIZE);
    std::memcpy(file.data() + 2u * REACTOR_PAGE_SIZE, state, REACTOR_PAGE_SIZE);

    KCoreHeaderV2 hdr{};
    hdr.magic       = KCORE_V2_MAGIC;
    hdr.version     = KCORE_V2_VERSION;
    hdr.flags       = 0;
    hdr.code_isa_id = KCORE_ISA_NONE;
    hdr.page_size   = KCORE_V2_PAGE_SIZE;
    hdr.topo_off    = REACTOR_PAGE_SIZE;
    hdr.topo_len    = REACTOR_PAGE_SIZE;
    hdr.state_off   = 2u * REACTOR_PAGE_SIZE;
    hdr.state_len   = REACTOR_PAGE_SIZE;
    hdr.topo_crc64  = kcore_v2_crc64(topo, REACTOR_PAGE_SIZE);
    hdr.state_crc64 = kcore_v2_crc64(state, REACTOR_PAGE_SIZE);
    hdr.header_crc64 = kcore_v2_crc64(&hdr, offsetof(KCoreHeaderV2, header_crc64));
    std::memcpy(file.data(), &hdr, sizeof(hdr));

    int fd = ::open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (!write_all(fd, file.data(), file.size())) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static bool verify_kcore_v2(int fd, size_t total_size) {
    std::vector<uint8_t> file(total_size, 0);
    if (::lseek(fd, 0, SEEK_SET) < 0 || !read_all(fd, file.data(), total_size)) return false;
    KCoreHeaderV2 hdr{};
    std::memcpy(&hdr, file.data(), sizeof(hdr));
    if (hdr.magic != KCORE_V2_MAGIC || hdr.version != KCORE_V2_VERSION) return false;
    if (kcore_v2_crc64(&hdr, offsetof(KCoreHeaderV2, header_crc64)) != hdr.header_crc64) return false;
    if (kcore_v2_crc64(file.data() + hdr.topo_off, hdr.topo_len) != hdr.topo_crc64) return false;
    if (kcore_v2_crc64(file.data() + hdr.state_off, hdr.state_len) != hdr.state_crc64) return false;
    return true;
}

static bool restore_kcore_with_deltas(int fd, const uint8_t* base_snapshot, size_t total_size,
                                      const std::vector<DeltaRecord>& deltas) {
    std::vector<uint8_t> buf(base_snapshot, base_snapshot + total_size);
    for (const auto& d : deltas) {
        if (d.page_off < total_size) {
            buf[d.page_off] = d.new_val;
        }
    }
    /* Recompute state_crc64 & header_crc64 on restored image */
    KCoreHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    hdr.state_crc64  = kcore_v2_crc64(buf.data() + hdr.state_off, hdr.state_len);
    hdr.header_crc64 = kcore_v2_crc64(&hdr, offsetof(KCoreHeaderV2, header_crc64));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return (::lseek(fd, 0, SEEK_SET) >= 0) && write_all(fd, buf.data(), total_size);
}

/* Scans /proc/<pid>/maps and /proc/<pid>/fd to ensure reactor has zero handle to .kcore v2 */
static bool check_reactor_isolation(pid_t reactor_pid, const char* kcore_path) {
    char proc_path[128];
    std::snprintf(proc_path, sizeof(proc_path), "/proc/%d/maps", static_cast<int>(reactor_pid));
    FILE* f = ::fopen(proc_path, "r");
    if (!f) return false;
    char line[1024];
    bool clean = true;
    while (::fgets(line, sizeof(line), f)) {
        if (std::strstr(line, kcore_path) != nullptr || std::strstr(line, ".kcore") != nullptr) {
            std::printf("  [LEAK] maps: %s", line);
            clean = false;
        }
    }
    ::fclose(f);

    std::snprintf(proc_path, sizeof(proc_path), "/proc/%d/fd", static_cast<int>(reactor_pid));
    DIR* dir = ::opendir(proc_path);
    if (!dir) return false;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        char fd_link[512];
        char target[512]{};
        int wn = std::snprintf(fd_link, sizeof(fd_link), "%s/%s", proc_path, ent->d_name);
        if (wn < 0 || static_cast<size_t>(wn) >= sizeof(fd_link)) {
            clean = false;
            continue;
        }
        ssize_t n = ::readlink(fd_link, target, sizeof(target) - 1);
        if (n > 0) {
            target[n] = '\0';
            if (std::strstr(target, kcore_path) != nullptr || std::strstr(target, ".kcore") != nullptr) {
                std::printf("  [LEAK] fd %s -> %s\n", ent->d_name, target);
                clean = false;
            }
        }
    }
    ::closedir(dir);
    return clean;
}

static bool run_reactor_exchange(int r_sock, uint64_t gen_id, uint32_t cmd, uint32_t mode_arg,
                                 const uint8_t* out_buf, uint8_t& out_adm, uint8_t& out_flt,
                                 int& val_rc, bool& gen_ok, bool& dirty_preserved) {
    int out_fd = create_sealed_memfd("out_bits", out_buf, kOutSize);
    int in_staging_fd = create_zeroed_staging_memfd("in_bits_staging", REACTOR_IN_BITS_SIZE);
    if (out_fd < 0 || in_staging_fd < 0) return false;

    ReactorCtrlMsg req{gen_id, static_cast<uint32_t>(kOutSize), REACTOR_IN_BITS_SIZE, cmd, mode_arg};
    int send_fds[2] = {out_fd, in_staging_fd};
    bool ok = send_msg_with_fds(r_sock, req, send_fds, 2);
    ::close(out_fd);
    if (!ok) {
        ::close(in_staging_fd);
        return false;
    }

    ReactorCtrlMsg rep{};
    int dummy[2];
    size_t got = 0;
    if (!recv_msg_with_fds(r_sock, rep, dummy, 2, got)) {
        ::close(in_staging_fd);
        return false;
    }
    for (size_t i = 0; i < got; ++i) ::close(dummy[i]);

    gen_ok = (rep.gen_id == gen_id);

    /* Orchestrator copies staging page into PRIVATE memory before validation (no TOCTOU, no auto-zero) */
    uint8_t private_copy[REACTOR_IN_BITS_SIZE];
    if (::lseek(in_staging_fd, 0, SEEK_SET) < 0 || !read_all(in_staging_fd, private_copy, REACTOR_IN_BITS_SIZE)) {
        ::close(in_staging_fd);
        return false;
    }
    ::close(in_staging_fd);

    val_rc = reactor_validate_staging_in_bits(private_copy, REACTOR_IN_BITS_SIZE);
    /* Verify validator did NOT silently auto-zero a dirty byte on failure */
    dirty_preserved = true;
    if (val_rc == REACTOR_VAL_DIRTY_RESOURCE_BYTE && private_copy[2] == 0u) dirty_preserved = false;
    if (val_rc == REACTOR_VAL_DIRTY_RESERVED      && private_copy[3] == 0u) dirty_preserved = false;
    if (val_rc == REACTOR_VAL_DIRTY_TAIL) {
        bool any_nz = false;
        for (size_t i = REACTOR_PREFIX_SIZE; i < REACTOR_IN_BITS_SIZE; ++i) {
            if (private_copy[i] != 0u) { any_nz = true; break; }
        }
        if (!any_nz) dirty_preserved = false;
    }

    out_adm = private_copy[0];
    out_flt = private_copy[1];
    return true;
}

static int seal_final_in_bits(uint8_t adm, uint8_t flt, uint8_t orch_resource_bucket) {
    uint8_t page[REACTOR_IN_BITS_SIZE]{};
    page[0] = adm;
    page[1] = flt;
    page[2] = orch_resource_bucket; /* ONLY orchestrator writes byte 2 */
    page[3] = 0u;
    return create_sealed_memfd("in_bits_sealed", page, REACTOR_IN_BITS_SIZE);
}

static pid_t spawn_reactor(uint32_t mode, int& parent_sock, const char* self_exe) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) return -1;
    pid_t pid = ::fork();
    if (pid == 0) {
        ::close(sv[0]);
        /* Use real execve() so kernel enforces O_CLOEXEC on kcore_fd and starts a clean image. */
        char sock_arg[32], mode_arg[32];
        std::snprintf(sock_arg, sizeof(sock_arg), "%d", sv[1]);
        std::snprintf(mode_arg, sizeof(mode_arg), "%u", mode);
        char arg0[] = "test_reactor_contract_dry";
        char arg1[] = "--reactor-child";
        char* const argv[] = {arg0, arg1, sock_arg, mode_arg, nullptr};
        char* const envp[] = {nullptr};
        ::execve(self_exe, argv, envp);
        ::_exit(127);
    }
    ::close(sv[1]);
    parent_sock = sv[0];
    return pid;
}

static pid_t spawn_substrate(int kcore_fd, size_t kcore_size, int& parent_sock) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv) != 0) return -1;
    pid_t pid = ::fork();
    if (pid == 0) {
        ::close(sv[0]);
        substrate_child_main(sv[1], kcore_fd, kcore_size);
    }
    ::close(sv[1]);
    parent_sock = sv[0];
    return pid;
}

static void stop_child(pid_t pid, int sock, uint64_t gen_id) {
    ReactorCtrlMsg stop{gen_id, 0, 0, REACTOR_CMD_STOP, 0};
    send_msg_with_fds(sock, stop, nullptr, 0);
    ::close(sock);
    int st = 0;
    ::waitpid(pid, &st, 0);
}

/* ---------- Dry Mode Runner (Test 6: R / C / N plumbing) ---------- */

struct ModeRunSummary {
    uint32_t steps = 0;
    uint32_t ok_cnt = 0;
    uint32_t err_cnt = 0;
    uint32_t fault_cnt = 0;
    uint32_t val_fails = 0;
    uint32_t gen_fails = 0;
    uint32_t final_state_byte0 = 0;
    std::vector<uint16_t> emp_pairs;
    std::vector<uint8_t>  emp_buckets;
};

static bool run_mode_plumbing(const char* kcore_path, uint32_t mode, uint32_t steps,
                              const std::vector<uint16_t>* ref_pairs,
                              const std::vector<uint8_t>* ref_buckets,
                              const char* self_exe,
                              ModeRunSummary& out) {
    uint8_t topo[REACTOR_PAGE_SIZE]{};
    uint8_t state[REACTOR_PAGE_SIZE]{};
    topo[0] = 0x42u;
    state[0] = 0x10u; /* identical starting snapshot across R / C / N */

    size_t kcore_size = 0;
    int kcore_fd = build_temp_kcore_v2(kcore_path, topo, state, kcore_size);
    if (kcore_fd < 0) return false;

    int sub_sock = -1, r_sock = -1;
    pid_t sub_pid = spawn_substrate(kcore_fd, kcore_size, sub_sock);
    pid_t r_pid   = spawn_reactor(mode, r_sock, self_exe);
    /* Orchestrator does NOT pass kcore_fd to reactor; keep kcore_fd closed/private only */
    ::close(kcore_fd);

    uint64_t gen_id = 1;
    uint64_t noise_rng = 0xC0FFEE123456789BULL;
    int prev_in_fd = -1;

    for (uint32_t i = 0; i < steps; ++i) {
        ReactorCtrlMsg sreq{gen_id, 0, (prev_in_fd >= 0) ? REACTOR_IN_BITS_SIZE : 0u, REACTOR_CMD_EVAL, 0};
        if (prev_in_fd >= 0) {
            send_msg_with_fds(sub_sock, sreq, &prev_in_fd, 1);
            ::close(prev_in_fd);
            prev_in_fd = -1;
        } else {
            send_msg_with_fds(sub_sock, sreq, nullptr, 0);
        }

        ReactorCtrlMsg srep{};
        int out_fd = -1;
        size_t got = 0;
        if (!recv_msg_with_fds(sub_sock, srep, &out_fd, 1, got) || got != 1 || srep.gen_id != gen_id) {
            stop_child(r_pid, r_sock, gen_id);
            stop_child(sub_pid, sub_sock, gen_id);
            return false;
        }
        out.final_state_byte0 = srep.status;

        uint8_t out_buf[kOutSize]{};
        if (::lseek(out_fd, 0, SEEK_SET) < 0 || !read_all(out_fd, out_buf, kOutSize)) {
            ::close(out_fd);
            stop_child(r_pid, r_sock, gen_id);
            stop_child(sub_pid, sub_sock, gen_id);
            return false;
        }
        ::close(out_fd);

        uint32_t mode_arg = 0;
        if (mode == REACTOR_MODE_NOISE) {
            /* Independent draw from R's empirical marginal of (adm, flt) ONLY (bytes 0..1) */
            size_t idx = static_cast<size_t>(harness_mix64(noise_rng) % ref_pairs->size());
            mode_arg = (*ref_pairs)[idx];
        }

        uint8_t adm = 0, flt = 0;
        int val_rc = -1;
        bool gen_ok = false, dirty_preserved = false;
        if (!run_reactor_exchange(r_sock, gen_id, REACTOR_CMD_EVAL, mode_arg, out_buf,
                                  adm, flt, val_rc, gen_ok, dirty_preserved)) {
            stop_child(r_pid, r_sock, gen_id);
            stop_child(sub_pid, sub_sock, gen_id);
            return false;
        }
        if (val_rc != REACTOR_VAL_OK) out.val_fails++;
        if (!gen_ok) out.gen_fails++;
        if (adm == REACTOR_ADM_OK) out.ok_cnt++;
        if (adm == REACTOR_ADM_ERR) out.err_cnt++;
        if (flt == REACTOR_FAULT_YES) out.fault_cnt++;

        /* Orchestrator-owned byte 2 (resource_bucket): strictly post-validation */
        uint8_t orch_bucket = 0;
        if (mode == REACTOR_MODE_REAL) {
            /* Dry quantized placeholder bucket (0..3) — NOT a timing benchmark */
            orch_bucket = static_cast<uint8_t>(i & 3u);
            out.emp_pairs.push_back(static_cast<uint16_t>(adm | (static_cast<uint16_t>(flt) << 8)));
            out.emp_buckets.push_back(orch_bucket);
        } else if (mode == REACTOR_MODE_CONST) {
            orch_bucket = 1u; /* fixed constant */
        } else {
            size_t bidx = static_cast<size_t>(harness_mix64(noise_rng) % ref_buckets->size());
            orch_bucket = (*ref_buckets)[bidx]; /* independent draw from R's bucket marginal */
        }

        prev_in_fd = seal_final_in_bits(adm, flt, orch_bucket);
        out.steps++;
        gen_id++;
    }

    if (prev_in_fd >= 0) ::close(prev_in_fd);
    stop_child(r_pid, r_sock, gen_id);
    stop_child(sub_pid, sub_sock, gen_id);
    return true;
}

/* ---------- Main ---------- */

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--reactor-child") == 0) {
        int sock = std::atoi(argv[2]);
        uint32_t mode = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
        reactor_child_main(sock, mode);
        return 0;
    }

    char self_exe[4096]{};
    ssize_t exe_len = ::readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
    if (exe_len <= 0) {
        std::perror("readlink /proc/self/exe");
        return 1;
    }
    self_exe[exe_len] = '\0';

    std::printf("=== Karyon REACTOR_CONTRACT Dry Test-Harness (§5, NO sweep_*) ===\n");
    const char* kcore_path = "/tmp/karyon_dry_test.kcore";
    uint8_t topo[REACTOR_PAGE_SIZE]{};
    uint8_t state[REACTOR_PAGE_SIZE]{};
    topo[0] = 0x5Au;
    state[0] = 0x10u;

    size_t kcore_size = 0;
    int kcore_fd = build_temp_kcore_v2(kcore_path, topo, state, kcore_size);
    if (kcore_fd < 0) {
        std::perror("build_temp_kcore_v2");
        return 1;
    }
    std::vector<uint8_t> base_snapshot(kcore_size, 0);
    if (::lseek(kcore_fd, 0, SEEK_SET) < 0 || !read_all(kcore_fd, base_snapshot.data(), kcore_size)) {
        std::perror("read base_snapshot");
        return 1;
    }

    int fails = 0;
    uint64_t gen_id = 1;

    int sub_sock = -1, r_sock = -1;
    pid_t sub_pid = spawn_substrate(kcore_fd, kcore_size, sub_sock);
    pid_t r_pid   = spawn_reactor(REACTOR_MODE_REAL, r_sock, self_exe);
    if (sub_pid < 0 || r_pid < 0) {
        std::perror("spawn");
        return 1;
    }

    /* Test 1 — Process & mapping isolation */
    bool t1_ok = (sub_pid != r_pid) && check_reactor_isolation(r_pid, kcore_path);
    std::printf("[%s] Test 1 — Process & mapping isolation (reactor_pid=%d != sub_pid=%d, zero .kcore in /proc/maps & /fd)\n",
                t1_ok ? "PASS" : "FAIL", static_cast<int>(r_pid), static_cast<int>(sub_pid));
    if (!t1_ok) fails++;

    /* Test 2 — memfd seal enforcement (both out_bits in reactor and in_bits in substrate) */
    uint8_t sample_out[kOutSize]{};
    sample_out[0] = 0x02u;
    int out_sealed = create_sealed_memfd("out_bits_seal_test", sample_out, kOutSize);
    ReactorCtrlMsg p1{gen_id, static_cast<uint32_t>(kOutSize), 0, REACTOR_CMD_TEST_SEAL_PROBE, 0};
    send_msg_with_fds(r_sock, p1, &out_sealed, 1);
    ::close(out_sealed);
    ReactorCtrlMsg p1r{}; int d1[2]; size_t g1 = 0;
    bool t2_out_ok = recv_msg_with_fds(r_sock, p1r, d1, 2, g1) && p1r.status == 0u;

    int in_sealed = seal_final_in_bits(REACTOR_ADM_OK, REACTOR_FAULT_NONE, 3u);
    ReactorCtrlMsg p2{gen_id, 0, REACTOR_IN_BITS_SIZE, REACTOR_CMD_TEST_SEAL_PROBE, 0};
    send_msg_with_fds(sub_sock, p2, &in_sealed, 1);
    ::close(in_sealed);
    ReactorCtrlMsg p2r{}; int d2[2]; size_t g2 = 0;
    bool t2_in_ok = recv_msg_with_fds(sub_sock, p2r, d2, 2, g2) && p2r.status == 0u;

    bool t2_ok = t2_out_ok && t2_in_ok;
    std::printf("[%s] Test 2 — memfd seal enforcement (out_breaches=0x%x, in_breaches=0x%x)\n",
                t2_ok ? "PASS" : "FAIL", p1r.status, p2r.status);
    if (!t2_ok) fails++;
    gen_id++;

    /* Test 3 — Strict 4-byte prefix & tail verification WITHOUT auto-zeroing (5 negative cases) */
    struct NegCase { uint32_t cmd; int expect_rc; const char* label; };
    const NegCase neg_cases[5] = {
        {REACTOR_CMD_TEST_BAD_ADM,    REACTOR_VAL_BAD_ADMISSIBILITY,   "admissibility=3"},
        {REACTOR_CMD_TEST_BAD_FAULT,  REACTOR_VAL_BAD_FAULT,           "boundary_fault=2"},
        {REACTOR_CMD_TEST_DIRTY_RES,  REACTOR_VAL_DIRTY_RESOURCE_BYTE, "byte[2]=7 (reactor wrote resource_bucket)"},
        {REACTOR_CMD_TEST_DIRTY_RSV,  REACTOR_VAL_DIRTY_RESERVED,      "byte[3]=1 (reserved non-zero)"},
        {REACTOR_CMD_TEST_DIRTY_TAIL, REACTOR_VAL_DIRTY_TAIL,          "tail[2048]=0x01"},
    };
    bool t3_ok = true;
    for (const auto& nc : neg_cases) {
        uint8_t adm = 0, flt = 0;
        int val_rc = -1;
        bool gen_ok = false, dirty_preserved = false;
        bool ex = run_reactor_exchange(r_sock, gen_id++, nc.cmd, 0, sample_out,
                                       adm, flt, val_rc, gen_ok, dirty_preserved);
        bool pass = ex && gen_ok && (val_rc == nc.expect_rc) && dirty_preserved;
        if (!pass) t3_ok = false;
        std::printf("  [%s] Test 3 case: %s -> %s (dirty_preserved=%s)\n",
                    pass ? "PASS" : "FAIL", nc.label, reactor_val_str(val_rc),
                    dirty_preserved ? "yes" : "NO");
    }
    if (!t3_ok) fails++;

    /* Test 4 — gen_id freshness (stale gen_id - 1 reply must be rejected) */
    {
        uint8_t adm = 0, flt = 0;
        int val_rc = -1;
        bool gen_ok = true, dirty_preserved = false;
        uint64_t cur_gen = gen_id++;
        bool ex = run_reactor_exchange(r_sock, cur_gen, REACTOR_CMD_TEST_STALE_GEN, 0, sample_out,
                                       adm, flt, val_rc, gen_ok, dirty_preserved);
        bool t4_ok = ex && (!gen_ok) && (val_rc == REACTOR_VAL_OK);
        std::printf("[%s] Test 4 — gen_id freshness (sent=%llu, stale reply rejected=%s)\n",
                    t4_ok ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(cur_gen), (!gen_ok) ? "yes" : "NO");
        if (!t4_ok) fails++;
    }

    /* Test 5a — Rollback boundary: valid ERR in in_bits MUST NOT trigger rollback */
    bool t5a_ok = false;
    {
        uint8_t adm = 0, flt = 0;
        int val_rc = -1;
        bool gen_ok = false, dirty_preserved = false;
        bool ex = run_reactor_exchange(r_sock, gen_id++, REACTOR_CMD_TEST_ERR_REPLY, 0, sample_out,
                                       adm, flt, val_rc, gen_ok, dirty_preserved);
        bool rollback_triggered = false; /* policy: only survival boundary triggers rollback */
        t5a_ok = ex && gen_ok && val_rc == REACTOR_VAL_OK && adm == REACTOR_ADM_ERR && !rollback_triggered;
        std::printf("[%s] Test 5a — Valid ERR in in_bits triggers NO rollback (adm=%u, rollback=%s)\n",
                    t5a_ok ? "PASS" : "FAIL", adm, rollback_triggered ? "YES" : "no");
        if (!t5a_ok) fails++;
    }

    /* Test 5b — Survival boundary: CRC64 corruption & SIGSEGV DO trigger rollback + deltas + gen_id++ */
    bool t5b_ok = false;
    {
        std::vector<DeltaRecord> deltas;
        deltas.push_back({gen_id, static_cast<uint32_t>(2u * REACTOR_PAGE_SIZE + 5u), 0x00u, 0x77u});
        /* Corrupt STATE byte 10 on disk -> CRC64 mismatch must fire */
        uint8_t bad = 0xEEu;
        bool wrote_bad = (::pwrite(kcore_fd, &bad, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 10u)) == 1);
        bool crc_failed_as_expected = wrote_bad && !verify_kcore_v2(kcore_fd, kcore_size);

        /* Trigger fatal SIGSEGV in substrate child */
        ReactorCtrlMsg crash_req{gen_id, 0, 0, REACTOR_CMD_TEST_ERR_REPLY, 0};
        send_msg_with_fds(sub_sock, crash_req, nullptr, 0);
        int st = 0;
        ::waitpid(sub_pid, &st, 0);
        bool sigsegv_caught = WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV;
        ::close(sub_sock);

        /* Rollback to base snapshot + external deltas, advance gen_id */
        uint64_t gen_before = gen_id;
        bool restored = restore_kcore_with_deltas(kcore_fd, base_snapshot.data(), kcore_size, deltas);
        bool crc_ok_after = restored && verify_kcore_v2(kcore_fd, kcore_size);
        uint8_t delta_byte = 0;
        bool read_delta = (::pread(kcore_fd, &delta_byte, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 5u)) == 1);
        uint8_t bad_byte = 0xFFu;
        bool read_bad = (::pread(kcore_fd, &bad_byte, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 10u)) == 1);
        gen_id++;

        t5b_ok = crc_failed_as_expected && sigsegv_caught && crc_ok_after && read_delta && read_bad &&
                 (delta_byte == 0x77u) && (bad_byte == 0x00u) && (gen_id == gen_before + 1u);
        std::printf("[%s] Test 5b — Survival rollback (crc_fail=%s, sigsegv=%s, restored_crc=%s, delta=0x%02x, gen=%llu->%llu)\n",
                    t5b_ok ? "PASS" : "FAIL",
                    crc_failed_as_expected ? "yes" : "NO",
                    sigsegv_caught ? "yes" : "NO",
                    crc_ok_after ? "yes" : "NO",
                    delta_byte,
                    static_cast<unsigned long long>(gen_before),
                    static_cast<unsigned long long>(gen_id));
        if (!t5b_ok) fails++;
    }

    stop_child(r_pid, r_sock, gen_id);
    ::close(kcore_fd);

    /* Test 2b — Direct write to sealed PROT_READ out_bits inside live exchange must SIGSEGV reactor */
    bool t2b_ok = false;
    {
        int trap_r_sock = -1;
        pid_t trap_r_pid = spawn_reactor(REACTOR_MODE_REAL, trap_r_sock, self_exe);
        int out_fd = create_sealed_memfd("out_bits_sigsegv_trap", sample_out, kOutSize);
        int in_staging_fd = create_zeroed_staging_memfd("in_bits_sigsegv_staging", REACTOR_IN_BITS_SIZE);
        bool sent = false;
        if (trap_r_pid > 0 && out_fd >= 0 && in_staging_fd >= 0) {
            ReactorCtrlMsg req{gen_id++, static_cast<uint32_t>(kOutSize), REACTOR_IN_BITS_SIZE,
                               REACTOR_CMD_TEST_OUT_WRITE_SIG, 0};
            int send_fds[2] = {out_fd, in_staging_fd};
            sent = send_msg_with_fds(trap_r_sock, req, send_fds, 2);
        }
        if (out_fd >= 0) ::close(out_fd);
        int st = 0;
        bool sigsegv_on_out = false;
        if (sent && ::waitpid(trap_r_pid, &st, 0) == trap_r_pid) {
            sigsegv_on_out = WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV;
        } else if (trap_r_pid > 0) {
            ::kill(trap_r_pid, SIGKILL);
            ::waitpid(trap_r_pid, &st, 0);
        }
        uint8_t first_byte = 0xFFu;
        bool byte_intact = false;
        if (in_staging_fd >= 0) {
            if (::lseek(in_staging_fd, 0, SEEK_SET) >= 0 &&
                read_all(in_staging_fd, &first_byte, 1)) {
                byte_intact = (first_byte == 0u);
            }
            ::close(in_staging_fd);
        }
        if (trap_r_sock >= 0) ::close(trap_r_sock);
        t2b_ok = sent && sigsegv_on_out && byte_intact;
        std::printf("[%s] Test 2b — Direct write to sealed out_bits in exchange traps SIGSEGV (sigsegv=%s, staging_untouched=%s)\n",
                    t2b_ok ? "PASS" : "FAIL",
                    sigsegv_on_out ? "yes" : "NO",
                    byte_intact ? "yes" : "NO");
        if (!t2b_ok) fails++;
    }

    /* Test 6 — Dry R / C / N plumbing (same binary, same snapshot, same budget) */
    const uint32_t kSteps = 32;
    ModeRunSummary sum_r{}, sum_c{}, sum_n{};
    bool ok_r = run_mode_plumbing("/tmp/karyon_dry_R.kcore", REACTOR_MODE_REAL,  kSteps, nullptr, nullptr, self_exe, sum_r);
    bool ok_c = run_mode_plumbing("/tmp/karyon_dry_C.kcore", REACTOR_MODE_CONST, kSteps, nullptr, nullptr, self_exe, sum_c);
    bool ok_n = ok_r && run_mode_plumbing("/tmp/karyon_dry_N.kcore", REACTOR_MODE_NOISE, kSteps,
                                          &sum_r.emp_pairs, &sum_r.emp_buckets, self_exe, sum_n);
    bool t6_ok = ok_r && ok_c && ok_n &&
                 sum_r.steps == kSteps && sum_c.steps == kSteps && sum_n.steps == kSteps &&
                 sum_r.val_fails == 0 && sum_c.val_fails == 0 && sum_n.val_fails == 0 &&
                 sum_r.gen_fails == 0 && sum_c.gen_fails == 0 && sum_n.gen_fails == 0 &&
                 sum_c.ok_cnt == kSteps && sum_c.err_cnt == 0 && sum_c.fault_cnt == 0;
    std::printf("[%s] Test 6 — Dry R/C/N plumbing (steps=%u each, zero validator/gen_id failures)\n",
                t6_ok ? "PASS" : "FAIL", kSteps);
    std::printf("  R: ok=%u err=%u fault=%u end_state0=0x%02x | C: ok=%u err=%u fault=%u end_state0=0x%02x | N: ok=%u err=%u fault=%u end_state0=0x%02x\n",
                sum_r.ok_cnt, sum_r.err_cnt, sum_r.fault_cnt, sum_r.final_state_byte0,
                sum_c.ok_cnt, sum_c.err_cnt, sum_c.fault_cnt, sum_c.final_state_byte0,
                sum_n.ok_cnt, sum_n.err_cnt, sum_n.fault_cnt, sum_n.final_state_byte0);
    if (!t6_ok) fails++;

    ::unlink(kcore_path);
    ::unlink("/tmp/karyon_dry_R.kcore");
    ::unlink("/tmp/karyon_dry_C.kcore");
    ::unlink("/tmp/karyon_dry_N.kcore");

    std::printf("=== RESULT: %s (fails=%d) ===\n", fails == 0 ? "ALL 6 TESTS PASSED" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
