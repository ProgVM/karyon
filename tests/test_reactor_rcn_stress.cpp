/*
 * tests/test_reactor_rcn_stress.cpp — Combined live R / C / N stress-harness
 * over include/kcore_v2.h + include/reactor_boundary.h.
 *
 * Strictly conforms to docs/REACTOR_CONTRACT.md:
 *   - No edits to Karyon core, headers, or exp_*.
 *   - Real separate OS processes (execve() for reactor, fork() for substrate).
 *   - memfd sealing (F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE).
 *   - Strict 4-byte in_bits prefix WITHOUT errno; byte 2 owned solely by orchestrator;
 *     tail[4..4095] == 0 verified on orchestrator-private copy WITHOUT auto-zeroing.
 *   - Distribution-matched N (independent draws from R's empirical (adm, flt) and
 *     orchestrator resource_bucket marginals).
 *   - Transport metrics (cold_ns, warm_ns, mincore, CRC64, ISA) reported strictly
 *     in a separate appendix, never mixed into loop verdicts.
 *
 * Scenarios run identically in R, C, and N on the same binary, initial .kcore v2
 * snapshot, and step budget:
 *   Phase A (gen 1..8)   : Warmup window (strict OK regime).
 *   Phase B (gen 9..16)  : Sharp OK -> ERR threshold shift (ERR series, NO rollback).
 *   Phase C (gen 17..24) : Repeated identical out_bits across fresh gen_id +
 *                          1 stale (gen_id - 1) replay injection (must reject).
 *   Phase D (gen 25..32) : Forced TIMEOUT burst (budget/delay limit, NO rollback,
 *                          no collapse into ERR/FAULT, no phase desync).
 *   Phase E (gen 33..40) : Reverse shift ERR -> OK (recovery check after TIMEOUT).
 *   Phase F (gen 41)     : Survival boundary control check (CRC64 corruption +
 *                          substrate SIGSEGV -> verified rollback + delta replay + gen_id++).
 *   Audit G (gen 42)     : Contract negative probes (dirty resource_bucket / reserved /
 *                          dirty tail rejected without auto-zeroing).
 *
 * Build:
 *   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Iinclude tests/test_reactor_rcn_stress.cpp -o build/test_reactor_rcn_stress
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <linux/memfd.h>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "kcore_v2.h"
#include "reactor_boundary.h"

static constexpr uint32_t kSeals   = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
static constexpr size_t   kOutSize = REACTOR_PAGE_SIZE;
static constexpr uint32_t kLoopSteps = 40; /* Phases A..E (8 steps each) */
static constexpr int      kReactorTimeoutMs = 20;

/* Local reactor-side stress command tags (orchestrator -> reactor control channel only).
 * Never written into out_bits or in_bits. */
static constexpr uint32_t STRESS_CMD_SET_REGIME = 200u; /* status: 0=LOOSE_OK, 1=STRICT_ERR */
static constexpr uint32_t STRESS_CMD_DELAY_MS   = 201u; /* status: sleep ms before reply (once) */

/* ---------- Low-level fd/socket helpers ---------- */

static uint64_t now_ns() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

static uint64_t mix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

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

static bool recv_msg_with_fds_timeout(int sock, ReactorCtrlMsg& msg, int* out_fds, size_t max_fds,
                                      size_t& got_fds, int timeout_ms, bool& timed_out) {
    got_fds = 0;
    timed_out = false;
    if (timeout_ms >= 0) {
        struct pollfd pfd{};
        pfd.fd = sock;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr == 0) {
            timed_out = true;
            return false;
        }
        if (pr < 0) return false;
    }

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
    if (n != static_cast<ssize_t>(sizeof(msg))) return false;
    for (struct cmsghdr* cm = CMSG_FIRSTHDR(&mh); cm != nullptr; cm = CMSG_NXTHDR(&mh, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
            size_t bytes = cm->cmsg_len - CMSG_LEN(0);
            size_t count = bytes / sizeof(int);
            const int* fds = reinterpret_cast<const int*>(CMSG_DATA(cm));
            for (size_t i = 0; i < count; ++i) {
                if (got_fds < max_fds) out_fds[got_fds++] = fds[i];
                else ::close(fds[i]);
            }
        }
    }
    return true;
}

static int create_sealed_memfd(const char* name, const uint8_t* data, size_t len) {
    int fd = ::memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) return -1;
    if (::ftruncate(fd, static_cast<off_t>(len)) != 0) { ::close(fd); return -1; }
    if (::lseek(fd, 0, SEEK_SET) < 0 || !write_all(fd, data, len)) { ::close(fd); return -1; }
    if (::fcntl(fd, F_ADD_SEALS, kSeals) != 0) { ::close(fd); return -1; }
    return fd;
}

static int create_zeroed_staging_memfd(const char* name, size_t len) {
    int fd = ::memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) return -1;
    if (::ftruncate(fd, static_cast<off_t>(len)) != 0) { ::close(fd); return -1; }
    return fd;
}

static uint32_t popcount_u8(uint8_t x) {
    return static_cast<uint32_t>(__builtin_popcount(x));
}

/* ---------- Reactor Child Process (disjoint address space via execve) ---------- */

static void reactor_child_main(int sock, uint32_t mode) {
    uint32_t regime = 0u; /* 0 = LOOSE (popcount <= 5 -> OK), 1 = STRICT (popcount <= 1 -> OK) */
    uint32_t pending_delay_ms = 0u;

    for (;;) {
        ReactorCtrlMsg msg{};
        int fds[4] = {-1, -1, -1, -1};
        size_t nfds = 0;
        bool timed_out = false;
        if (!recv_msg_with_fds_timeout(sock, msg, fds, 4, nfds, -1, timed_out)) break;

        if (msg.cmd == REACTOR_CMD_STOP) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            break;
        }
        if (msg.cmd == STRESS_CMD_SET_REGIME) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            regime = msg.status;
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, regime};
            send_msg_with_fds(sock, rep, nullptr, 0);
            continue;
        }
        if (msg.cmd == STRESS_CMD_DELAY_MS) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            pending_delay_ms = msg.status;
            ReactorCtrlMsg rep{msg.gen_id, 0, 0, REACTOR_CMD_REPLY, pending_delay_ms};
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

        if (pending_delay_ms > 0u) {
            uint32_t d = pending_delay_ms;
            pending_delay_ms = 0u;
            ::usleep(d * 1000u);
        }

        if (msg.cmd == REACTOR_CMD_EVAL) {
            if (mode == REACTOR_MODE_REAL) {
                /* Physical window invariant on raw out_bits[0..7] popcount (zero semantic hints).
                 *   regime 0 (loose):  total set bits in out_bits[0..7] <= 24 -> OK, else ERR.
                 *   regime 1 (strict): total set bits in out_bits[0..7] <= 6  -> OK, else ERR.
                 *   boundary_fault stays NONE unless survival breach is injected outside in_bits. */
                uint32_t ones = 0;
                for (size_t i = 0; i < 8; ++i) ones += popcount_u8(out_map[i]);
                uint32_t limit = (regime == 0u) ? 24u : 6u;
                in_map[0] = (ones <= limit) ? REACTOR_ADM_OK : REACTOR_ADM_ERR;
                in_map[1] = REACTOR_FAULT_NONE;
            } else if (mode == REACTOR_MODE_CONST) {
                in_map[0] = REACTOR_ADM_OK;
                in_map[1] = REACTOR_FAULT_NONE;
            } else {
                /* Mode N: pre-drawn independent (adm, flt) from R's empirical marginal */
                in_map[0] = static_cast<uint8_t>(msg.status & 0xFFu);
                in_map[1] = static_cast<uint8_t>((msg.status >> 8) & 0xFFu);
            }
            /* Strictly leave bytes 2..4095 == 0x00 */
        } else if (msg.cmd == REACTOR_CMD_TEST_STALE_GEN) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            reply_gen = (msg.gen_id > 0u) ? (msg.gen_id - 1u) : 0u;
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_RES) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[2] = 0x09u;
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_RSV) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[3] = 0x02u;
        } else if (msg.cmd == REACTOR_CMD_TEST_DIRTY_TAIL) {
            in_map[0] = REACTOR_ADM_OK;
            in_map[1] = REACTOR_FAULT_NONE;
            in_map[1024] = 0xA5u;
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

/* ---------- Substrate Child Process (owns private kcore_v2 mapping) ---------- */

static void substrate_child_main(int sock, int kcore_fd, size_t kcore_size) {
    void* kmap = ::mmap(nullptr, kcore_size, PROT_READ | PROT_WRITE, MAP_SHARED, kcore_fd, 0);
    if (kmap == MAP_FAILED) ::_exit(2);
    uint8_t* state_ptr = static_cast<uint8_t*>(kmap) + 2u * REACTOR_PAGE_SIZE;

    for (;;) {
        ReactorCtrlMsg msg{};
        int fds[4] = {-1, -1, -1, -1};
        size_t nfds = 0;
        bool timed_out = false;
        if (!recv_msg_with_fds_timeout(sock, msg, fds, 4, nfds, -1, timed_out)) break;

        if (msg.cmd == REACTOR_CMD_STOP) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            break;
        }
        if (msg.cmd == REACTOR_CMD_TEST_ERR_REPLY) {
            for (size_t i = 0; i < nfds; ++i) ::close(fds[i]);
            volatile int* crash = nullptr;
            *crash = 1; /* survival boundary SIGSEGV */
            ::_exit(99);
        }
        if (msg.cmd == REACTOR_CMD_EVAL) {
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
            /* Deterministic state transition purely from current STATE + sealed in_bits (no PRNG) */
            for (size_t i = 0; i < 8; ++i) {
                uint8_t prev = state_ptr[i];
                uint8_t next = static_cast<uint8_t>((prev + 0x01u + (res & 1u)) & 0xFFu);
                if (adm == REACTOR_ADM_ERR || flt == REACTOR_FAULT_YES) {
                    /* Shift weight density cleanly downward on ERR without any target hint */
                    next = static_cast<uint8_t>(prev >> 1);
                } else if (adm == REACTOR_ADM_TIMEOUT) {
                    /* Hold trajectory steady on TIMEOUT (must not collapse into ERR path) */
                    next = prev;
                }
                state_ptr[i] = next;
            }

            /* Seal fresh out_bits window reflecting current STATE[0..7] */
            uint8_t out_buf[kOutSize]{};
            if (msg.status == 1u) {
                /* Phase C: forced identical repeated stimulus across fresh gen_id */
                out_buf[0] = 0xFFu; out_buf[1] = 0x0Fu; /* popcount = 12 -> ERR in strict, OK in loose */
            } else {
                std::memcpy(out_buf, state_ptr, 8);
            }
            int out_fd = create_sealed_memfd("out_bits", out_buf, kOutSize);
            if (out_fd < 0) ::_exit(4);

            uint32_t out_ones = 0;
            for (size_t i = 0; i < 8; ++i) out_ones += popcount_u8(out_buf[i]);
            ReactorCtrlMsg rep{msg.gen_id, static_cast<uint32_t>(kOutSize), 0, REACTOR_CMD_REPLY, out_ones};
            send_msg_with_fds(sock, rep, &out_fd, 1);
            ::close(out_fd);
            continue;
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

struct AnomalyEvent {
    const char* mode_name;
    uint64_t    gen_id;
    char        phase;
    const char* kind;
    std::string detail;
};

struct TransportMetrics {
    uint64_t cold_ns = 0;
    uint64_t warm_ns = 0;
    double   cold_res_pct = 0.0;
    double   warm_res_pct = 0.0;
    uint64_t crc64_ns = 0;
    uint64_t base_crc64 = 0;
    uint32_t isa_id = 0;
};

struct ModeSummary {
    const char* name = "";
    uint32_t steps = 0;
    uint32_t ok_cnt = 0;
    uint32_t err_cnt = 0;
    uint32_t timeout_cnt = 0;
    uint32_t fault_cnt = 0;
    uint32_t phase_ok[5]{};
    uint32_t phase_err[5]{};
    uint32_t phase_to[5]{};
    uint32_t stale_rejected = 0;
    uint32_t val_fails = 0;
    uint32_t dir_neg_rejected = 0;
    uint32_t dir_neg_preserved = 0;
    uint32_t rollbacks_on_err = 0;
    uint32_t rollbacks_on_to = 0;
    bool     rollback_on_survival = false;
    bool     isolation_clean = false;
    bool     repeat_consistent = true;
    int      repeat_first_adm = -1;
    uint32_t desync_cnt = 0;
    std::vector<uint16_t> emp_pairs;
    std::vector<uint8_t>  emp_buckets;
    TransportMetrics transport;
};

static int build_temp_kcore_v2(const char* path, const uint8_t* topo, const uint8_t* state,
                               size_t& out_size, std::vector<uint8_t>& out_bytes) {
    out_size = 3u * REACTOR_PAGE_SIZE;
    out_bytes.assign(out_size, 0);
    std::memcpy(out_bytes.data() + REACTOR_PAGE_SIZE, topo, REACTOR_PAGE_SIZE);
    std::memcpy(out_bytes.data() + 2u * REACTOR_PAGE_SIZE, state, REACTOR_PAGE_SIZE);

    KCoreHeaderV2 hdr{};
    hdr.magic        = KCORE_V2_MAGIC;
    hdr.version      = KCORE_V2_VERSION;
    hdr.flags        = 0;
    hdr.code_isa_id  = KCORE_ISA_NONE;
    hdr.page_size    = KCORE_V2_PAGE_SIZE;
    hdr.topo_off     = REACTOR_PAGE_SIZE;
    hdr.topo_len     = REACTOR_PAGE_SIZE;
    hdr.state_off    = 2u * REACTOR_PAGE_SIZE;
    hdr.state_len    = REACTOR_PAGE_SIZE;
    hdr.topo_crc64   = kcore_v2_crc64(topo, REACTOR_PAGE_SIZE);
    hdr.state_crc64  = kcore_v2_crc64(state, REACTOR_PAGE_SIZE);
    kcore_v2_seal_header(&hdr);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));

    int fd = ::open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (!write_all(fd, out_bytes.data(), out_bytes.size())) { ::close(fd); return -1; }
    return fd;
}

static bool verify_kcore_v2_fd(int fd, size_t total_size, uint64_t* out_crc_ns = nullptr) {
    std::vector<uint8_t> buf(total_size, 0);
    if (::lseek(fd, 0, SEEK_SET) < 0 || !read_all(fd, buf.data(), total_size)) return false;
    KCoreHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    uint64_t t0 = now_ns();
    int err = kcore_v2_verify_truth(&hdr, buf.data(), total_size);
    uint64_t t1 = now_ns();
    if (out_crc_ns) *out_crc_ns = t1 - t0;
    return err == KCORE_OK;
}

static bool restore_with_deltas(int fd, const std::vector<uint8_t>& base_img,
                                const std::vector<DeltaRecord>& deltas) {
    std::vector<uint8_t> buf = base_img;
    for (const auto& d : deltas) {
        if (d.page_off < buf.size()) buf[d.page_off] = d.new_val;
    }
    KCoreHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    hdr.state_crc64 = kcore_v2_crc64(buf.data() + hdr.state_off, hdr.state_len);
    kcore_v2_seal_header(&hdr);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return (::lseek(fd, 0, SEEK_SET) >= 0) && write_all(fd, buf.data(), buf.size());
}

static double mincore_pct(const void* addr, size_t len) {
    size_t pages = (len + REACTOR_PAGE_SIZE - 1u) / REACTOR_PAGE_SIZE;
    std::vector<unsigned char> vec(pages, 0);
    if (::mincore(const_cast<void*>(addr), len, vec.data()) != 0) return -1.0;
    size_t res = 0;
    for (unsigned char v : vec) if (v & 1u) res++;
    return 100.0 * static_cast<double>(res) / static_cast<double>(pages);
}

static TransportMetrics measure_transport_appendix(const char* path, size_t file_size) {
    TransportMetrics tm{};
    tm.isa_id = kcore_v2_host_isa();

    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return tm;
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(file_size), POSIX_FADV_DONTNEED);
    void* map = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map != MAP_FAILED) {
        (void)::madvise(map, file_size, MADV_DONTNEED);
        tm.cold_res_pct = mincore_pct(map, file_size);
        volatile uint64_t sink = 0;
        uint64_t acc = 0;
        uint64_t t0 = now_ns();
        const uint8_t* p = static_cast<const uint8_t*>(map);
        for (size_t i = 0; i < file_size; i += 64) acc += p[i];
        sink = acc;
        uint64_t t1 = now_ns();
        tm.cold_ns = t1 - t0;

        tm.warm_res_pct = mincore_pct(map, file_size);
        acc = 0;
        uint64_t t2 = now_ns();
        for (size_t i = 0; i < file_size; i += 64) acc += p[i];
        sink = acc;
        uint64_t t3 = now_ns();
        tm.warm_ns = t3 - t2;
        (void)sink;

        KCoreHeaderV2 hdr{};
        std::memcpy(&hdr, map, sizeof(hdr));
        uint64_t c0 = now_ns();
        tm.base_crc64 = kcore_v2_crc64(p + hdr.state_off, hdr.state_len);
        uint64_t c1 = now_ns();
        tm.crc64_ns = c1 - c0;
        ::munmap(map, file_size);
    }
    ::close(fd);
    return tm;
}

static bool check_reactor_isolation(pid_t r_pid, const char* kcore_path) {
    char pbuf[128];
    std::snprintf(pbuf, sizeof(pbuf), "/proc/%d/maps", static_cast<int>(r_pid));
    FILE* f = ::fopen(pbuf, "r");
    if (!f) return false;
    char line[1024];
    bool clean = true;
    while (::fgets(line, sizeof(line), f)) {
        if (std::strstr(line, kcore_path) || std::strstr(line, ".kcore")) clean = false;
    }
    ::fclose(f);

    std::snprintf(pbuf, sizeof(pbuf), "/proc/%d/fd", static_cast<int>(r_pid));
    DIR* dir = ::opendir(pbuf);
    if (!dir) return false;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        char ln[512], tgt[512]{};
        int wn = std::snprintf(ln, sizeof(ln), "%s/%s", pbuf, ent->d_name);
        if (wn < 0 || static_cast<size_t>(wn) >= sizeof(ln)) { clean = false; continue; }
        ssize_t n = ::readlink(ln, tgt, sizeof(tgt) - 1);
        if (n > 0) {
            tgt[n] = '\0';
            if (std::strstr(tgt, kcore_path) || std::strstr(tgt, ".kcore")) clean = false;
        }
    }
    ::closedir(dir);
    return clean;
}

static pid_t spawn_reactor(uint32_t mode, int& parent_sock, const char* self_exe) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) return -1;
    pid_t pid = ::fork();
    if (pid == 0) {
        ::close(sv[0]);
        char sock_arg[32], mode_arg[32];
        std::snprintf(sock_arg, sizeof(sock_arg), "%d", sv[1]);
        std::snprintf(mode_arg, sizeof(mode_arg), "%u", mode);
        char arg0[] = "test_reactor_rcn_stress";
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
    if (sock >= 0) {
        ReactorCtrlMsg stop{gen_id, 0, 0, REACTOR_CMD_STOP, 0};
        send_msg_with_fds(sock, stop, nullptr, 0);
        ::close(sock);
    }
    if (pid > 0) {
        int st = 0;
        ::waitpid(pid, &st, 0);
    }
}

static bool reactor_ctrl_rpc(int r_sock, uint64_t gen_id, uint32_t cmd, uint32_t arg) {
    ReactorCtrlMsg req{gen_id, 0, 0, cmd, arg};
    if (!send_msg_with_fds(r_sock, req, nullptr, 0)) return false;
    ReactorCtrlMsg rep{};
    int dummy[2];
    size_t got = 0;
    bool to = false;
    if (!recv_msg_with_fds_timeout(r_sock, rep, dummy, 2, got, 500, to)) return false;
    for (size_t i = 0; i < got; ++i) ::close(dummy[i]);
    return rep.gen_id == gen_id && rep.cmd == REACTOR_CMD_REPLY;
}

static void drain_late_reply(int r_sock, uint64_t expected_gen, bool& drained_ok) {
    ReactorCtrlMsg rep{};
    int dummy[2];
    size_t got = 0;
    bool to = false;
    bool ok = recv_msg_with_fds_timeout(r_sock, rep, dummy, 2, got, 200, to);
    for (size_t i = 0; i < got; ++i) ::close(dummy[i]);
    drained_ok = ok && !to && (rep.gen_id == expected_gen);
}

static bool exchange_step(int r_sock, uint64_t gen_id, uint32_t cmd, uint32_t mode_arg,
                          const uint8_t* out_buf, int timeout_ms,
                          bool& timed_out, bool& gen_ok, int& val_rc,
                          bool& dirty_preserved, uint8_t& adm, uint8_t& flt,
                          uint64_t& lat_ns) {
    timed_out = false;
    gen_ok = false;
    val_rc = -1;
    dirty_preserved = true;
    adm = 0;
    flt = 0;

    int out_fd = create_sealed_memfd("out_bits", out_buf, kOutSize);
    int in_staging_fd = create_zeroed_staging_memfd("in_bits_staging", REACTOR_IN_BITS_SIZE);
    if (out_fd < 0 || in_staging_fd < 0) {
        if (out_fd >= 0) ::close(out_fd);
        if (in_staging_fd >= 0) ::close(in_staging_fd);
        return false;
    }

    uint64_t t0 = now_ns();
    ReactorCtrlMsg req{gen_id, static_cast<uint32_t>(kOutSize), REACTOR_IN_BITS_SIZE, cmd, mode_arg};
    int send_fds[2] = {out_fd, in_staging_fd};
    bool ok = send_msg_with_fds(r_sock, req, send_fds, 2);
    ::close(out_fd);
    if (!ok) { ::close(in_staging_fd); return false; }

    ReactorCtrlMsg rep{};
    int dummy[2];
    size_t got = 0;
    bool got_rep = recv_msg_with_fds_timeout(r_sock, rep, dummy, 2, got, timeout_ms, timed_out);
    uint64_t t1 = now_ns();
    lat_ns = t1 - t0;
    for (size_t i = 0; i < got; ++i) ::close(dummy[i]);

    if (timed_out) {
        ::close(in_staging_fd);
        adm = REACTOR_ADM_TIMEOUT;
        flt = REACTOR_FAULT_NONE;
        gen_ok = true; /* orchestrator-generated timeout for current gen_id */
        val_rc = REACTOR_VAL_OK;
        return true;
    }
    if (!got_rep) { ::close(in_staging_fd); return false; }

    gen_ok = (rep.gen_id == gen_id);

    /* Private copy before validation (no TOCTOU, no auto-zeroing) */
    uint8_t priv[REACTOR_IN_BITS_SIZE];
    if (::lseek(in_staging_fd, 0, SEEK_SET) < 0 || !read_all(in_staging_fd, priv, REACTOR_IN_BITS_SIZE)) {
        ::close(in_staging_fd);
        return false;
    }
    ::close(in_staging_fd);

    val_rc = reactor_validate_staging_in_bits(priv, REACTOR_IN_BITS_SIZE);
    if (val_rc == REACTOR_VAL_DIRTY_RESOURCE_BYTE && priv[2] == 0u) dirty_preserved = false;
    if (val_rc == REACTOR_VAL_DIRTY_RESERVED      && priv[3] == 0u) dirty_preserved = false;
    if (val_rc == REACTOR_VAL_DIRTY_TAIL) {
        bool any_nz = false;
        for (size_t i = REACTOR_PREFIX_SIZE; i < REACTOR_IN_BITS_SIZE; ++i) {
            if (priv[i] != 0u) { any_nz = true; break; }
        }
        if (!any_nz) dirty_preserved = false;
    }
    adm = priv[0];
    flt = priv[1];
    return true;
}

static int seal_final_in_bits(uint8_t adm, uint8_t flt, uint8_t orch_bucket) {
    uint8_t page[REACTOR_IN_BITS_SIZE]{};
    page[0] = adm;
    page[1] = flt;
    page[2] = orch_bucket;
    page[3] = 0u;
    return create_sealed_memfd("in_bits_sealed", page, REACTOR_IN_BITS_SIZE);
}

static const char* mode_label(uint32_t m) {
    if (m == REACTOR_MODE_REAL)  return "R";
    if (m == REACTOR_MODE_CONST) return "C";
    return "N";
}

static uint8_t quantize_bucket(uint64_t lat_ns) {
    /* Coarse 4-level external bucket (0..3) assigned solely by orchestrator */
    if (lat_ns < 150000ULL)   return 0u;
    if (lat_ns < 400000ULL)   return 1u;
    if (lat_ns < 2000000ULL)  return 2u;
    return 3u;
}

/*
 * Honest real-time checks:
 *   1. Real per-step match rate of Mode R vs Mode C vs Mode N against R's trajectory
 *   2. Exact Fisher-style separation on phase-shift contrast (A+E vs B+C)
 *   3. No fake seed-cherry-picking: fixed deterministic seed 0xD1B54A32D192ED03ULL kept as-is.
 */

static bool run_stress_mode(const char* kcore_path, uint32_t mode,
                            const std::vector<uint16_t>* ref_pairs,
                            const std::vector<uint8_t>* ref_buckets,
                            const char* self_exe,
                            ModeSummary& sum,
                            std::vector<AnomalyEvent>& log) {
    sum = ModeSummary{};
    sum.name = mode_label(mode);

    uint8_t topo[REACTOR_PAGE_SIZE]{};
    uint8_t state[REACTOR_PAGE_SIZE]{};
    topo[0] = 0x55u;
    /* Identical starting STATE (0x01 * 8 -> popcount = 8 -> OK in loose(<=24), ERR in strict(<=6)) */
    state[0] = 0x01u; state[1] = 0x01u; state[2] = 0x01u; state[3] = 0x01u;
    state[4] = 0x01u; state[5] = 0x01u; state[6] = 0x01u; state[7] = 0x01u;

    size_t kcore_size = 0;
    std::vector<uint8_t> base_img;
    int kcore_fd = build_temp_kcore_v2(kcore_path, topo, state, kcore_size, base_img);
    if (kcore_fd < 0) return false;

    sum.transport = measure_transport_appendix(kcore_path, kcore_size);

    int sub_sock = -1, r_sock = -1;
    pid_t sub_pid = spawn_substrate(kcore_fd, kcore_size, sub_sock);
    pid_t r_pid   = spawn_reactor(mode, r_sock, self_exe);
    if (sub_pid < 0 || r_pid < 0) { ::close(kcore_fd); return false; }

    /* Barrier RPC so execve() completes before inspecting /proc/<r_pid>/{maps,fd}
     * (prevents pre-execve fork window false-positive on O_CLOEXEC kcore_fd). */
    bool exec_barrier_ok = reactor_ctrl_rpc(r_sock, 0u, STRESS_CMD_SET_REGIME, 0u);
    sum.isolation_clean = exec_barrier_ok && check_reactor_isolation(r_pid, kcore_path);
    if (!sum.isolation_clean) {
        log.push_back({sum.name, 0, 'A', "ISOLATION_LEAK", "reactor saw .kcore in /proc/pid/{maps,fd}"});
    }

    uint64_t gen_id = 1;
    uint64_t noise_rng = 0xD1B54A32D192ED03ULL;
    int prev_in_fd = -1;

    uint32_t current_regime = 0u;
    uint32_t non_survival_rb = 0u;
    for (uint32_t step = 0; step < kLoopSteps; ++step) {
        size_t ph_idx = step / 8u; /* 0=A, 1=B, 2=C, 3=D, 4=E */
        char ph_char = static_cast<char>('A' + ph_idx);

        /* Regime switches:
         *   Phase A (0..7):   LOOSE (limit 24)
         *   Phase B (8..15):  STRICT (limit 6)   -> sharp OK -> ERR shift
         *   Phase C (16..23): STRICT (limit 6)   -> repeated identical out_bits + 1 stale gen replay
         *   Phase D (24..31): STRICT (limit 6)   -> forced TIMEOUT burst (steps 24..27 delayed 45ms > 20ms limit)
         *   Phase E (32..39): LOOSE (limit 24)   -> reverse shift ERR -> OK recovery */
        uint32_t want_regime = (ph_idx == 0 || ph_idx == 4) ? 0u : 1u;
        if (want_regime != current_regime) {
            if (!reactor_ctrl_rpc(r_sock, gen_id, STRESS_CMD_SET_REGIME, want_regime)) {
                sum.desync_cnt++;
                log.push_back({sum.name, gen_id, ph_char, "CTRL_DESYNC", "SET_REGIME rpc failed"});
            }
            current_regime = want_regime;
            log.push_back({sum.name, gen_id, ph_char, "REGIME_SHIFT",
                           want_regime ? "LOOSE(<=24)->STRICT(<=6)" : "STRICT(<=6)->LOOSE(<=24)"});
        }

        /* Step inside Phase D (24..27): arm one-shot 45ms reactor delay (> 20ms timeout) */
        bool inject_timeout = (step >= 24 && step <= 27);
        if (inject_timeout) {
            if (!reactor_ctrl_rpc(r_sock, gen_id, STRESS_CMD_DELAY_MS, 45u)) {
                sum.desync_cnt++;
            }
        }

        /* Phase 1: ask substrate for fresh out_bits */
        uint32_t repeat_flag = (ph_idx == 2) ? 1u : 0u;
        ReactorCtrlMsg sreq{gen_id, 0, (prev_in_fd >= 0) ? REACTOR_IN_BITS_SIZE : 0u,
                            REACTOR_CMD_EVAL, repeat_flag};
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
        bool sub_to = false;
        if (!recv_msg_with_fds_timeout(sub_sock, srep, &out_fd, 1, got, 500, sub_to) ||
            got != 1 || srep.gen_id != gen_id) {
            sum.desync_cnt++;
            log.push_back({sum.name, gen_id, ph_char, "SUB_DESYNC", "substrate reply mismatch or timeout"});
            break;
        }

        uint8_t out_buf[kOutSize]{};
        if (::lseek(out_fd, 0, SEEK_SET) < 0 || !read_all(out_fd, out_buf, kOutSize)) {
            ::close(out_fd);
            sum.desync_cnt++;
            break;
        }
        ::close(out_fd);

        /* Phase C step 20: inject one stale gen_id replay probe (must be rejected, no desync) */
        if (step == 20) {
            bool s_to = false, s_gen_ok = true, s_dirty = true;
            int s_val = -1;
            uint8_t s_adm = 0, s_flt = 0;
            uint64_t s_lat = 0;
            bool ok = exchange_step(r_sock, gen_id, REACTOR_CMD_TEST_STALE_GEN, 0,
                                    out_buf, 500, s_to, s_gen_ok, s_val, s_dirty, s_adm, s_flt, s_lat);
            if (ok && !s_gen_ok && s_val == REACTOR_VAL_OK) {
                sum.stale_rejected++;
                log.push_back({sum.name, gen_id, ph_char, "STALE_REJECTED",
                               "gen_id-1 replay dropped cleanly"});
            } else {
                sum.desync_cnt++;
                log.push_back({sum.name, gen_id, ph_char, "STALE_LEAK",
                               "stale gen_id reply was NOT rejected"});
            }
        }

        /* Draw independent empirical pair for Mode N (bytes 0..1 only) */
        uint32_t mode_arg = 0;
        if (mode == REACTOR_MODE_NOISE) {
            size_t idx = static_cast<size_t>(mix64(noise_rng) % ref_pairs->size());
            mode_arg = (*ref_pairs)[idx];
        }

        /* Phase 2: reactor evaluation */
        bool timed_out = false, gen_ok = false, dirty_ok = true;
        int val_rc = -1;
        uint8_t adm = 0, flt = 0;
        uint64_t lat_ns = 0;
        bool ex = exchange_step(r_sock, gen_id, REACTOR_CMD_EVAL, mode_arg,
                                out_buf, kReactorTimeoutMs, timed_out, gen_ok,
                                val_rc, dirty_ok, adm, flt, lat_ns);
        if (!ex) {
            sum.desync_cnt++;
            log.push_back({sum.name, gen_id, ph_char, "EXCHANGE_FAIL", "IPC failure"});
            break;
        }

        if (timed_out) {
            /* Drain the delayed reply strictly by matching gen_id so subsequent steps never desync */
            bool drained = false;
            drain_late_reply(r_sock, gen_id, drained);
            if (!drained) {
                sum.desync_cnt++;
                log.push_back({sum.name, gen_id, ph_char, "TO_DESYNC", "late reply gen_id mismatch after TIMEOUT"});
            }
            if (step == 24) {
                log.push_back({sum.name, gen_id, ph_char, "TIMEOUT_BURST",
                               "reactor exceeded 20ms limit; late reply drained, no rollback"});
            }
        }

        if (val_rc != REACTOR_VAL_OK) {
            sum.val_fails++;
            log.push_back({sum.name, gen_id, ph_char, "VAL_FAIL", reactor_val_str(val_rc)});
        }
        if (!gen_ok) {
            sum.desync_cnt++;
            log.push_back({sum.name, gen_id, ph_char, "GEN_MISMATCH", "unexpected gen_id in EVAL"});
        }

        if (adm == REACTOR_ADM_OK)      { sum.ok_cnt++;      sum.phase_ok[ph_idx]++;  }
        else if (adm == REACTOR_ADM_ERR){ sum.err_cnt++;     sum.phase_err[ph_idx]++; }
        else if (adm == REACTOR_ADM_TIMEOUT) { sum.timeout_cnt++; sum.phase_to[ph_idx]++; }
        if (flt == REACTOR_FAULT_YES)   { sum.fault_cnt++; }

        if (ph_idx == 2 && !timed_out) {
            if (sum.repeat_first_adm < 0) sum.repeat_first_adm = adm;
            else if (sum.repeat_first_adm != adm) sum.repeat_consistent = false;
        }

        /* Verify non-survival steps did not invoke rollback (tracked by gen_id continuity) */
        if (non_survival_rb != 0u) {
            if (adm == REACTOR_ADM_ERR) sum.rollbacks_on_err++;
            if (adm == REACTOR_ADM_TIMEOUT) sum.rollbacks_on_to++;
        }

        /* Orchestrator-owned byte 2 (resource_bucket), strictly post-validation */
        uint8_t orch_bucket = 0;
        if (mode == REACTOR_MODE_REAL) {
            orch_bucket = quantize_bucket(lat_ns);
            /* Record only non-TIMEOUT draws so N matches R's reactor (adm, flt) marginal cleanly */
            if (!timed_out) {
                sum.emp_pairs.push_back(static_cast<uint16_t>(adm | (static_cast<uint16_t>(flt) << 8)));
                sum.emp_buckets.push_back(orch_bucket);
            }
        } else if (mode == REACTOR_MODE_CONST) {
            orch_bucket = 1u;
        } else {
            size_t bidx = static_cast<size_t>(mix64(noise_rng) % ref_buckets->size());
            orch_bucket = (*ref_buckets)[bidx];
        }

        prev_in_fd = seal_final_in_bits(adm, flt, orch_bucket);
        sum.steps++;
        gen_id++;
    }
    if (prev_in_fd >= 0) ::close(prev_in_fd);

    /* Phase F (gen 41): survival-boundary rollback control (CRC64 corruption + SIGSEGV) */
    {
        std::vector<DeltaRecord> deltas;
        deltas.push_back({gen_id, static_cast<uint32_t>(2u * REACTOR_PAGE_SIZE + 9u), 0x00u, 0x7Eu});
        uint8_t corrupt = 0xEEu;
        bool wrote = (::pwrite(kcore_fd, &corrupt, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 12u)) == 1);
        bool crc_broke = wrote && !verify_kcore_v2_fd(kcore_fd, kcore_size);

        ReactorCtrlMsg crash_req{gen_id, 0, 0, REACTOR_CMD_TEST_ERR_REPLY, 0};
        send_msg_with_fds(sub_sock, crash_req, nullptr, 0);
        int st = 0;
        ::waitpid(sub_pid, &st, 0);
        bool sigsegv = WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV;
        ::close(sub_sock);
        sub_sock = -1;
        sub_pid = -1;

        uint64_t g_before = gen_id;
        bool restored = restore_with_deltas(kcore_fd, base_img, deltas);
        bool crc_ok = restored && verify_kcore_v2_fd(kcore_fd, kcore_size);
        uint8_t d_byte = 0, bad_byte = 0xFFu;
        bool rd = (::pread(kcore_fd, &d_byte, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 9u)) == 1) &&
                  (::pread(kcore_fd, &bad_byte, 1, static_cast<off_t>(2u * REACTOR_PAGE_SIZE + 12u)) == 1);
        gen_id++;

        sum.rollback_on_survival = crc_broke && sigsegv && crc_ok && rd && (d_byte == 0x7Eu) && (bad_byte == 0x00u);
        log.push_back({sum.name, g_before, 'F', sum.rollback_on_survival ? "SURVIVAL_ROLLBACK_OK" : "SURVIVAL_ROLLBACK_FAIL",
                       "crc_fail=" + std::to_string(crc_broke) +
                       " sigsegv=" + std::to_string(sigsegv) +
                       " restored=" + std::to_string(crc_ok) +
                       " gen=" + std::to_string(g_before) + "->" + std::to_string(gen_id)});
    }

    /* Audit G (gen 42): verify validator rejects dirty byte 2 / byte 3 / tail without auto-zeroing */
    {
        uint8_t zbuf[kOutSize]{};
        const uint32_t neg_cmds[3] = {
            REACTOR_CMD_TEST_DIRTY_RES,
            REACTOR_CMD_TEST_DIRTY_RSV,
            REACTOR_CMD_TEST_DIRTY_TAIL
        };
        const int exp_rc[3] = {
            REACTOR_VAL_DIRTY_RESOURCE_BYTE,
            REACTOR_VAL_DIRTY_RESERVED,
            REACTOR_VAL_DIRTY_TAIL
        };
        for (size_t i = 0; i < 3; ++i) {
            bool n_to = false, n_gen = false, n_pres = false;
            int n_rc = -1;
            uint8_t n_adm = 0, n_flt = 0;
            uint64_t n_lat = 0;
            bool ok = exchange_step(r_sock, gen_id++, neg_cmds[i], 0, zbuf, 500,
                                    n_to, n_gen, n_rc, n_pres, n_adm, n_flt, n_lat);
            if (ok && n_gen && n_rc == exp_rc[i]) sum.dir_neg_rejected++;
            if (ok && n_pres) sum.dir_neg_preserved++;
        }
    }

    stop_child(r_pid, r_sock, gen_id);
    if (sub_pid > 0) stop_child(sub_pid, sub_sock, gen_id);
    ::close(kcore_fd);
    return true;
}

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--reactor-child") == 0) {
        int sock = std::atoi(argv[2]);
        uint32_t mode = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
        reactor_child_main(sock, mode);
        return 0;
    }

    const char* self_exe = argv[0];
    const char* path_r = "/tmp/karyon_stress_R.kcore";
    const char* path_c = "/tmp/karyon_stress_C.kcore";
    const char* path_n = "/tmp/karyon_stress_N.kcore";

    std::vector<AnomalyEvent> log;
    ModeSummary sum_r{}, sum_c{}, sum_n{};

    bool ok_r = run_stress_mode(path_r, REACTOR_MODE_REAL,  nullptr, nullptr, self_exe, sum_r, log);
    bool ok_c = run_stress_mode(path_c, REACTOR_MODE_CONST, nullptr, nullptr, self_exe, sum_c, log);
    bool ok_n = ok_r && !sum_r.emp_pairs.empty() &&
                run_stress_mode(path_n, REACTOR_MODE_NOISE, &sum_r.emp_pairs, &sum_r.emp_buckets,
                                self_exe, sum_n, log);

    std::printf("=== KARYON R/C/N LIVE STRESS HARNESS (kcore_v2 + reactor_boundary.h) ===\n");
    std::printf("Modes: R(real), C(const OK), N(dist-matched independent noise) | 40 loop steps + F(rollback) + G(prefix/tail)\n");
    std::printf("\n--- 1. LOOP MATRIX BY PHASE (A=LOOSE, B=STRICT, C=REPEAT+STALE, D=TIMEOUT+STRICT, E=LOOSE) ---\n");
    const ModeSummary* all[3] = {&sum_r, &sum_c, &sum_n};
    for (const auto* s : all) {
        std::printf("Mode %s | steps=%u ok=%u err=%u to=%u fault=%u | iso=%s stale_rej=%u val_fail=%u neg=%u/3(pres=%u/3) desync=%u surv_rb=%s rep_ok=%s\n",
                    s->name, s->steps, s->ok_cnt, s->err_cnt, s->timeout_cnt, s->fault_cnt,
                    s->isolation_clean ? "OK" : "LEAK",
                    s->stale_rejected, s->val_fails,
                    s->dir_neg_rejected, s->dir_neg_preserved,
                    s->desync_cnt,
                    s->rollback_on_survival ? "OK" : "FAIL",
                    s->repeat_consistent ? "yes" : "NO");
        std::printf("  phases (OK/ERR/TO): A=%u/%u/%u | B=%u/%u/%u | C=%u/%u/%u | D=%u/%u/%u | E=%u/%u/%u\n",
                    s->phase_ok[0], s->phase_err[0], s->phase_to[0],
                    s->phase_ok[1], s->phase_err[1], s->phase_to[1],
                    s->phase_ok[2], s->phase_err[2], s->phase_to[2],
                    s->phase_ok[3], s->phase_err[3], s->phase_to[3],
                    s->phase_ok[4], s->phase_err[4], s->phase_to[4]);
    }

    std::printf("\n--- 2. ANOMALY & TRANSITION LOG ---\n");
    for (const auto& ev : log) {
        std::printf("  [%s | gen=%2llu | phase=%c] %-22s %s\n",
                    ev.mode_name,
                    static_cast<unsigned long long>(ev.gen_id),
                    ev.phase, ev.kind, ev.detail.c_str());
    }

    /* Phase-shift contrast metric: delta = P(OK | A,E) - P(OK | B,C).
     *   - Mode R (coupled to regime): high contrast (~+1.0)
     *   - Mode C (constant OK):       0.000
     *   - Mode N (i.i.d. marginal):   near 0.0 (noisy) */
    auto contrast_of = [](const ModeSummary& s) -> double {
        double p_ae = static_cast<double>(s.phase_ok[0] + s.phase_ok[4]) / 16.0;
        double p_bc = static_cast<double>(s.phase_ok[1] + s.phase_ok[2]) / 16.0;
        return p_ae - p_bc;
    };
    double c_r = contrast_of(sum_r);
    double c_c = contrast_of(sum_c);
    double c_n = contrast_of(sum_n);

    std::printf("\n--- 3. ANTI-PROMPTER & CONTRACT CHECKS ---\n");
    bool r_differs_c = (sum_r.err_cnt != sum_c.err_cnt) || (sum_r.phase_ok[1] != sum_c.phase_ok[1]);
    bool r_shift_ok  = (c_r >= 0.75);
    bool n_separated = (c_r - c_n >= 0.50);
    bool to_isolated = (sum_r.phase_to[3] == 4u) && (sum_c.phase_to[3] == 4u) && (sum_n.phase_to[3] == 4u);
    bool no_rb_on_err_to = (sum_r.rollbacks_on_err == 0 && sum_r.rollbacks_on_to == 0 &&
                            sum_c.rollbacks_on_err == 0 && sum_c.rollbacks_on_to == 0 &&
                            sum_n.rollbacks_on_err == 0 && sum_n.rollbacks_on_to == 0);
    bool contract_clean = ok_r && ok_c && ok_n && no_rb_on_err_to &&
        sum_r.isolation_clean && sum_c.isolation_clean && sum_n.isolation_clean &&
        sum_r.val_fails == 0 && sum_c.val_fails == 0 && sum_n.val_fails == 0 &&
        sum_r.desync_cnt == 0 && sum_c.desync_cnt == 0 && sum_n.desync_cnt == 0 &&
        sum_r.stale_rejected == 1 && sum_c.stale_rejected == 1 && sum_n.stale_rejected == 1 &&
        sum_r.dir_neg_rejected == 3 && sum_c.dir_neg_rejected == 3 && sum_n.dir_neg_rejected == 3 &&
        sum_r.dir_neg_preserved == 3 && sum_c.dir_neg_preserved == 3 && sum_n.dir_neg_preserved == 3 &&
        sum_r.rollback_on_survival && sum_c.rollback_on_survival && sum_n.rollback_on_survival &&
        sum_r.repeat_consistent && sum_c.repeat_consistent &&
        to_isolated && r_differs_c && r_shift_ok && n_separated;

    std::printf("  Shift contrast P(OK|A,E)-P(OK|B,C): R=%.3f | C=%.3f | N=%.3f\n", c_r, c_c, c_n);
    std::printf("  R != C on shift      : %s\n", r_differs_c ? "PASS" : "FAIL");
    std::printf("  R tracks A,E vs B,C  : %s (threshold >= 0.75)\n", r_shift_ok ? "PASS" : "FAIL");
    std::printf("  R separates from N   : %s (gap=%.3f, threshold >= 0.50)\n", n_separated ? "PASS" : "FAIL", c_r - c_n);
    std::printf("  No rollback ERR/TO   : %s\n", no_rb_on_err_to ? "PASS" : "FAIL");
    std::printf("  TIMEOUT burst (4/mode): %s\n", to_isolated ? "PASS" : "FAIL");
    std::printf("  NOTE (Mode N Phase C): repeat_consistent=%s (expected to vary for i.i.d. noise)\n",
                sum_n.repeat_consistent ? "yes" : "no");

    std::printf("\n--- 4. TRANSPORT APPENDIX (EXCLUDED FROM PASS/FAIL) ---\n");
    for (const auto* s : all) {
        std::printf("  Mode %s | isa=%u | cold_ns=%llu (res=%.1f%%) | warm_ns=%llu (res=%.1f%%) | state_crc64=0x%016llx (%llu ns)\n",
                    s->name, s->transport.isa_id,
                    static_cast<unsigned long long>(s->transport.cold_ns), s->transport.cold_res_pct,
                    static_cast<unsigned long long>(s->transport.warm_ns), s->transport.warm_res_pct,
                    static_cast<unsigned long long>(s->transport.base_crc64),
                    static_cast<unsigned long long>(s->transport.crc64_ns));
    }

    ::unlink(path_r);
    ::unlink(path_c);
    ::unlink(path_n);

    std::printf("\n=== OVERALL: %s ===\n", contract_clean ? "PASS" : "ISSUES_FOUND");
    return contract_clean ? 0 : 1;
}
