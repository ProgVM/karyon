#ifndef KCORE_V2_H
#define KCORE_V2_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * kcore_v2.h — Minimal page-aligned binary container for Karyon-CoRE.
 *
 * Design constraints (zero parser / zero VM / single source of truth):
 *   - Fixed 128-byte binary header (2 cache lines), zero-padded to 4096 B.
 *   - Every present section offset is strictly 4096-byte aligned for direct mmap(off_t).
 *   - TOPO + STATE are the single source of truth.
 *   - CODE is strictly an optional, rebuildable cache bound to (code_isa_id, code_topo_crc64).
 *     Any change to TOPO invalidates CODE until explicitly rebound against the new topo_crc64.
 *   - META is an opaque trailing byte range (never parsed by the core).
 */

#define KCORE_V2_MAGIC          0x00325645524F434BULL /* "KCOREV2\0" (LE) */
#define KCORE_V2_VERSION        2u
#define KCORE_V2_PAGE_SIZE      4096u
#define KCORE_V2_HEADER_SIZE    128u

#define KCORE_FLAG_CODE_VALID   (1u << 0)

/* ISA identifiers for CODE cache gating */
#define KCORE_ISA_NONE          0u
#define KCORE_ISA_X86_64        1u
#define KCORE_ISA_ARM64         2u
#define KCORE_ISA_RISCV64       3u

static inline uint32_t kcore_v2_host_isa(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return KCORE_ISA_X86_64;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return KCORE_ISA_ARM64;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return KCORE_ISA_RISCV64;
#else
    return KCORE_ISA_NONE;
#endif
}

typedef struct KCoreHeaderV2 {
    /* Cache line 0: identity and mmap-aligned offsets */
    uint64_t magic;            /*   0: KCORE_V2_MAGIC */
    uint32_t version;          /*   8: KCORE_V2_VERSION */
    uint32_t flags;            /*  12: KCORE_FLAG_* */
    uint32_t code_isa_id;      /*  16: KCORE_ISA_* for CODE cache */
    uint32_t page_size;        /*  20: KCORE_V2_PAGE_SIZE (4096) */
    uint64_t topo_off;         /*  24: >= 4096, % 4096 == 0 */
    uint64_t topo_len;         /*  32: TOPO byte length */
    uint64_t state_off;        /*  40: >= 4096, % 4096 == 0 */
    uint64_t state_len;        /*  48: STATE byte length */
    uint64_t code_off;         /*  56: 0 if absent, else >= 4096 & % 4096 == 0 */

    /* Cache line 1: remaining bounds and integrity checksums */
    uint64_t code_len;         /*  64: 0 if absent */
    uint64_t meta_off;         /*  72: 0 if absent, else >= 4096 & % 4096 == 0 */
    uint64_t meta_len;         /*  80: 0 if absent */
    uint64_t topo_crc64;       /*  88: CRC64-ECMA of TOPO[0..topo_len) */
    uint64_t state_crc64;      /*  96: CRC64-ECMA of STATE[0..state_len) */
    uint64_t code_crc64;       /* 104: CRC64-ECMA of CODE[0..code_len) */
    uint64_t code_topo_crc64;  /* 112: topo_crc64 that CODE was built against */
    uint64_t header_crc64;     /* 120: CRC64-ECMA of bytes [0..120) */
} KCoreHeaderV2;

#ifdef __cplusplus
static_assert(sizeof(KCoreHeaderV2) == KCORE_V2_HEADER_SIZE, "KCoreHeaderV2 must be 128 bytes");
#else
_Static_assert(sizeof(KCoreHeaderV2) == KCORE_V2_HEADER_SIZE, "KCoreHeaderV2 must be 128 bytes");
#endif

static inline uint64_t kcore_v2_align_up(uint64_t n) {
    const uint64_t mask = (uint64_t)KCORE_V2_PAGE_SIZE - 1u;
    if (n > UINT64_MAX - mask) return 0u; /* overflow sentinel */
    return (n + mask) & ~mask;
}

static inline int kcore_v2_is_page_aligned(uint64_t off) {
    return (off & ((uint64_t)KCORE_V2_PAGE_SIZE - 1u)) == 0u;
}

/* Reflected CRC64-ECMA-182 (poly 0xC96C5795D7870F42), 256-entry LUT (2 KiB, zero init) */
static inline uint64_t kcore_v2_crc64(const void* data, size_t len) {
    static const uint64_t k_tab[256] = {
        0x0000000000000000ULL, 0xb32e4cbe03a75f6fULL, 0xf4843657a840a05bULL, 0x47aa7ae9abe7ff34ULL,
        0x7bd0c384ff8f5e33ULL, 0xc8fe8f3afc28015cULL, 0x8f54f5d357cffe68ULL, 0x3c7ab96d5468a107ULL,
        0xf7a18709ff1ebc66ULL, 0x448fcbb7fcb9e309ULL, 0x0325b15e575e1c3dULL, 0xb00bfde054f94352ULL,
        0x8c71448d0091e255ULL, 0x3f5f08330336bd3aULL, 0x78f572daa8d1420eULL, 0xcbdb3e64ab761d61ULL,
        0x7d9ba13851336649ULL, 0xceb5ed8652943926ULL, 0x891f976ff973c612ULL, 0x3a31dbd1fad4997dULL,
        0x064b62bcaebc387aULL, 0xb5652e02ad1b6715ULL, 0xf2cf54eb06fc9821ULL, 0x41e11855055bc74eULL,
        0x8a3a2631ae2dda2fULL, 0x39146a8fad8a8540ULL, 0x7ebe1066066d7a74ULL, 0xcd905cd805ca251bULL,
        0xf1eae5b551a2841cULL, 0x42c4a90b5205db73ULL, 0x056ed3e2f9e22447ULL, 0xb6409f5cfa457b28ULL,
        0xfb374270a266cc92ULL, 0x48190ecea1c193fdULL, 0x0fb374270a266cc9ULL, 0xbc9d3899098133a6ULL,
        0x80e781f45de992a1ULL, 0x33c9cd4a5e4ecdceULL, 0x7463b7a3f5a932faULL, 0xc74dfb1df60e6d95ULL,
        0x0c96c5795d7870f4ULL, 0xbfb889c75edf2f9bULL, 0xf812f32ef538d0afULL, 0x4b3cbf90f69f8fc0ULL,
        0x774606fda2f72ec7ULL, 0xc4684a43a15071a8ULL, 0x83c230aa0ab78e9cULL, 0x30ec7c140910d1f3ULL,
        0x86ace348f355aadbULL, 0x3582aff6f0f2f5b4ULL, 0x7228d51f5b150a80ULL, 0xc10699a158b255efULL,
        0xfd7c20cc0cdaf4e8ULL, 0x4e526c720f7dab87ULL, 0x09f8169ba49a54b3ULL, 0xbad65a25a73d0bdcULL,
        0x710d64410c4b16bdULL, 0xc22328ff0fec49d2ULL, 0x85895216a40bb6e6ULL, 0x36a71ea8a7ace989ULL,
        0x0adda7c5f3c4488eULL, 0xb9f3eb7bf06317e1ULL, 0xfe5991925b84e8d5ULL, 0x4d77dd2c5823b7baULL,
        0x64b62bcaebc387a1ULL, 0xd7986774e864d8ceULL, 0x90321d9d438327faULL, 0x231c512340247895ULL,
        0x1f66e84e144cd992ULL, 0xac48a4f017eb86fdULL, 0xebe2de19bc0c79c9ULL, 0x58cc92a7bfab26a6ULL,
        0x9317acc314dd3bc7ULL, 0x2039e07d177a64a8ULL, 0x67939a94bc9d9b9cULL, 0xd4bdd62abf3ac4f3ULL,
        0xe8c76f47eb5265f4ULL, 0x5be923f9e8f53a9bULL, 0x1c4359104312c5afULL, 0xaf6d15ae40b59ac0ULL,
        0x192d8af2baf0e1e8ULL, 0xaa03c64cb957be87ULL, 0xeda9bca512b041b3ULL, 0x5e87f01b11171edcULL,
        0x62fd4976457fbfdbULL, 0xd1d305c846d8e0b4ULL, 0x96797f21ed3f1f80ULL, 0x2557339fee9840efULL,
        0xee8c0dfb45ee5d8eULL, 0x5da24145464902e1ULL, 0x1a083bacedaefdd5ULL, 0xa9267712ee09a2baULL,
        0x955cce7fba6103bdULL, 0x267282c1b9c65cd2ULL, 0x61d8f8281221a3e6ULL, 0xd2f6b4961186fc89ULL,
        0x9f8169ba49a54b33ULL, 0x2caf25044a02145cULL, 0x6b055fede1e5eb68ULL, 0xd82b1353e242b407ULL,
        0xe451aa3eb62a1500ULL, 0x577fe680b58d4a6fULL, 0x10d59c691e6ab55bULL, 0xa3fbd0d71dcdea34ULL,
        0x6820eeb3b6bbf755ULL, 0xdb0ea20db51ca83aULL, 0x9ca4d8e41efb570eULL, 0x2f8a945a1d5c0861ULL,
        0x13f02d374934a966ULL, 0xa0de61894a93f609ULL, 0xe7741b60e174093dULL, 0x545a57dee2d35652ULL,
        0xe21ac88218962d7aULL, 0x5134843c1b317215ULL, 0x169efed5b0d68d21ULL, 0xa5b0b26bb371d24eULL,
        0x99ca0b06e7197349ULL, 0x2ae447b8e4be2c26ULL, 0x6d4e3d514f59d312ULL, 0xde6071ef4cfe8c7dULL,
        0x15bb4f8be788911cULL, 0xa6950335e42fce73ULL, 0xe13f79dc4fc83147ULL, 0x521135624c6f6e28ULL,
        0x6e6b8c0f1807cf2fULL, 0xdd45c0b11ba09040ULL, 0x9aefba58b0476f74ULL, 0x29c1f6e6b3e0301bULL,
        0xc96c5795d7870f42ULL, 0x7a421b2bd420502dULL, 0x3de861c27fc7af19ULL, 0x8ec62d7c7c60f076ULL,
        0xb2bc941128085171ULL, 0x0192d8af2baf0e1eULL, 0x4638a2468048f12aULL, 0xf516eef883efae45ULL,
        0x3ecdd09c2899b324ULL, 0x8de39c222b3eec4bULL, 0xca49e6cb80d9137fULL, 0x7967aa75837e4c10ULL,
        0x451d1318d716ed17ULL, 0xf6335fa6d4b1b278ULL, 0xb199254f7f564d4cULL, 0x02b769f17cf11223ULL,
        0xb4f7f6ad86b4690bULL, 0x07d9ba1385133664ULL, 0x4073c0fa2ef4c950ULL, 0xf35d8c442d53963fULL,
        0xcf273529793b3738ULL, 0x7c0979977a9c6857ULL, 0x3ba3037ed17b9763ULL, 0x888d4fc0d2dcc80cULL,
        0x435671a479aad56dULL, 0xf0783d1a7a0d8a02ULL, 0xb7d247f3d1ea7536ULL, 0x04fc0b4dd24d2a59ULL,
        0x3886b22086258b5eULL, 0x8ba8fe9e8582d431ULL, 0xcc0284772e652b05ULL, 0x7f2cc8c92dc2746aULL,
        0x325b15e575e1c3d0ULL, 0x8175595b76469cbfULL, 0xc6df23b2dda1638bULL, 0x75f16f0cde063ce4ULL,
        0x498bd6618a6e9de3ULL, 0xfaa59adf89c9c28cULL, 0xbd0fe036222e3db8ULL, 0x0e21ac88218962d7ULL,
        0xc5fa92ec8aff7fb6ULL, 0x76d4de52895820d9ULL, 0x317ea4bb22bfdfedULL, 0x8250e80521188082ULL,
        0xbe2a516875702185ULL, 0x0d041dd676d77eeaULL, 0x4aae673fdd3081deULL, 0xf9802b81de97deb1ULL,
        0x4fc0b4dd24d2a599ULL, 0xfceef8632775faf6ULL, 0xbb44828a8c9205c2ULL, 0x086ace348f355aadULL,
        0x34107759db5dfbaaULL, 0x873e3be7d8faa4c5ULL, 0xc094410e731d5bf1ULL, 0x73ba0db070ba049eULL,
        0xb86133d4dbcc19ffULL, 0x0b4f7f6ad86b4690ULL, 0x4ce50583738cb9a4ULL, 0xffcb493d702be6cbULL,
        0xc3b1f050244347ccULL, 0x709fbcee27e418a3ULL, 0x3735c6078c03e797ULL, 0x841b8ab98fa4b8f8ULL,
        0xadda7c5f3c4488e3ULL, 0x1ef430e13fe3d78cULL, 0x595e4a08940428b8ULL, 0xea7006b697a377d7ULL,
        0xd60abfdbc3cbd6d0ULL, 0x6524f365c06c89bfULL, 0x228e898c6b8b768bULL, 0x91a0c532682c29e4ULL,
        0x5a7bfb56c35a3485ULL, 0xe955b7e8c0fd6beaULL, 0xaeffcd016b1a94deULL, 0x1dd181bf68bdcbb1ULL,
        0x21ab38d23cd56ab6ULL, 0x9285746c3f7235d9ULL, 0xd52f0e859495caedULL, 0x6601423b97329582ULL,
        0xd041dd676d77eeaaULL, 0x636f91d96ed0b1c5ULL, 0x24c5eb30c5374ef1ULL, 0x97eba78ec690119eULL,
        0xab911ee392f8b099ULL, 0x18bf525d915feff6ULL, 0x5f1528b43ab810c2ULL, 0xec3b640a391f4fadULL,
        0x27e05a6e926952ccULL, 0x94ce16d091ce0da3ULL, 0xd3646c393a29f297ULL, 0x604a2087398eadf8ULL,
        0x5c3099ea6de60cffULL, 0xef1ed5546e415390ULL, 0xa8b4afbdc5a6aca4ULL, 0x1b9ae303c601f3cbULL,
        0x56ed3e2f9e224471ULL, 0xe5c372919d851b1eULL, 0xa26908783662e42aULL, 0x114744c635c5bb45ULL,
        0x2d3dfdab61ad1a42ULL, 0x9e13b115620a452dULL, 0xd9b9cbfcc9edba19ULL, 0x6a978742ca4ae576ULL,
        0xa14cb926613cf817ULL, 0x1262f598629ba778ULL, 0x55c88f71c97c584cULL, 0xe6e6c3cfcadb0723ULL,
        0xda9c7aa29eb3a624ULL, 0x69b2361c9d14f94bULL, 0x2e184cf536f3067fULL, 0x9d36004b35545910ULL,
        0x2b769f17cf112238ULL, 0x9858d3a9ccb67d57ULL, 0xdff2a94067518263ULL, 0x6cdce5fe64f6dd0cULL,
        0x50a65c93309e7c0bULL, 0xe388102d33392364ULL, 0xa4226ac498dedc50ULL, 0x170c267a9b79833fULL,
        0xdcd7181e300f9e5eULL, 0x6ff954a033a8c131ULL, 0x28532e49984f3e05ULL, 0x9b7d62f79be8616aULL,
        0xa707db9acf80c06dULL, 0x14299724cc279f02ULL, 0x5383edcd67c06036ULL, 0xe0ada17364673f59ULL,
    };
    const uint8_t* p = (const uint8_t*)data;
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL;
    size_t i;
    for (i = 0; i < len; i++) {
        crc = k_tab[(crc ^ (uint64_t)p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

static inline uint64_t kcore_v2_compute_header_crc64(const KCoreHeaderV2* h) {
    return kcore_v2_crc64(h, offsetof(KCoreHeaderV2, header_crc64));
}

static inline void kcore_v2_seal_header(KCoreHeaderV2* h) {
    h->header_crc64 = kcore_v2_compute_header_crc64(h);
}

/* Returns 1 if [off, off+len) is valid, page-aligned, >= 4096, and within file_size */
static inline int kcore_v2_range_ok(uint64_t off, uint64_t len, uint64_t file_size) {
    if (off < (uint64_t)KCORE_V2_PAGE_SIZE) return 0;
    if (!kcore_v2_is_page_aligned(off)) return 0;
    if (off > file_size) return 0;
    if (len > file_size - off) return 0;
    return 1;
}

/* Returns 1 if two non-empty byte ranges [a_off, a_off+a_len) and [b_off, b_off+b_len) overlap */
static inline int kcore_v2_ranges_overlap(uint64_t a_off, uint64_t a_len,
                                          uint64_t b_off, uint64_t b_len) {
    uint64_t a_end, b_end;
    if (a_len == 0 || b_len == 0) return 0;
    a_end = a_off + a_len;
    b_end = b_off + b_len;
    return (a_off < b_end) && (b_off < a_end);
}

enum KCoreV2Err {
    KCORE_OK                  = 0,
    KCORE_ERR_NULL            = 1,
    KCORE_ERR_FILE_TOO_SMALL  = 2,
    KCORE_ERR_MAGIC           = 3,
    KCORE_ERR_VERSION         = 4,
    KCORE_ERR_PAGE_SIZE       = 5,
    KCORE_ERR_HEADER_CRC      = 6,
    KCORE_ERR_TOPO_BOUNDS     = 7,
    KCORE_ERR_STATE_BOUNDS    = 8,
    KCORE_ERR_CODE_BOUNDS     = 9,
    KCORE_ERR_META_BOUNDS     = 10,
    KCORE_ERR_OVERLAP         = 11,
    KCORE_ERR_TOPO_CRC        = 12,
    KCORE_ERR_STATE_CRC       = 13,
    KCORE_ERR_CODE_INVALID    = 14,
    KCORE_ERR_CODE_ISA        = 15,
    KCORE_ERR_CODE_STALE_TOPO = 16,
    KCORE_ERR_CODE_CRC        = 17
};

/* Structural + page-alignment + overlap + header CRC64 validation */
static inline int kcore_v2_validate_header(const KCoreHeaderV2* h, uint64_t file_size) {
    uint64_t offs[4];
    uint64_t lens[4];
    int i, j;

    if (!h) return KCORE_ERR_NULL;
    if (file_size < (uint64_t)KCORE_V2_PAGE_SIZE) return KCORE_ERR_FILE_TOO_SMALL;
    if (h->magic != KCORE_V2_MAGIC) return KCORE_ERR_MAGIC;
    if (h->version != KCORE_V2_VERSION) return KCORE_ERR_VERSION;
    if (h->page_size != KCORE_V2_PAGE_SIZE) return KCORE_ERR_PAGE_SIZE;
    if (kcore_v2_compute_header_crc64(h) != h->header_crc64) return KCORE_ERR_HEADER_CRC;

    if (h->topo_len == 0 || !kcore_v2_range_ok(h->topo_off, h->topo_len, file_size)) {
        return KCORE_ERR_TOPO_BOUNDS;
    }
    if (h->state_len == 0 || !kcore_v2_range_ok(h->state_off, h->state_len, file_size)) {
        return KCORE_ERR_STATE_BOUNDS;
    }
    if (h->code_len > 0) {
        if (!kcore_v2_range_ok(h->code_off, h->code_len, file_size)) {
            return KCORE_ERR_CODE_BOUNDS;
        }
    } else if (h->code_off != 0 && !kcore_v2_is_page_aligned(h->code_off)) {
        return KCORE_ERR_CODE_BOUNDS;
    }
    if (h->meta_len > 0) {
        if (!kcore_v2_range_ok(h->meta_off, h->meta_len, file_size)) {
            return KCORE_ERR_META_BOUNDS;
        }
    } else if (h->meta_off != 0 && !kcore_v2_is_page_aligned(h->meta_off)) {
        return KCORE_ERR_META_BOUNDS;
    }

    offs[0] = h->topo_off;  lens[0] = h->topo_len;
    offs[1] = h->state_off; lens[1] = h->state_len;
    offs[2] = h->code_off;  lens[2] = h->code_len;
    offs[3] = h->meta_off;  lens[3] = h->meta_len;
    for (i = 0; i < 4; i++) {
        for (j = i + 1; j < 4; j++) {
            if (kcore_v2_ranges_overlap(offs[i], lens[i], offs[j], lens[j])) {
                return KCORE_ERR_OVERLAP;
            }
        }
    }
    return KCORE_OK;
}

/* Verify source-of-truth sections (TOPO and STATE) CRC64 */
static inline int kcore_v2_verify_truth(const KCoreHeaderV2* h,
                                        const uint8_t* file_base,
                                        uint64_t file_size) {
    int err = kcore_v2_validate_header(h, file_size);
    if (err != KCORE_OK) return err;
    if (kcore_v2_crc64(file_base + h->topo_off, (size_t)h->topo_len) != h->topo_crc64) {
        return KCORE_ERR_TOPO_CRC;
    }
    if (kcore_v2_crc64(file_base + h->state_off, (size_t)h->state_len) != h->state_crc64) {
        return KCORE_ERR_STATE_CRC;
    }
    return KCORE_OK;
}

/*
 * Check whether the optional CODE cache section can be safely used on host_isa_id.
 * Enforces:
 *   1. KCORE_FLAG_CODE_VALID set and code_len > 0
 *   2. code_isa_id == host_isa_id (and != KCORE_ISA_NONE)
 *   3. code_topo_crc64 == topo_crc64 AND live TOPO bytes match topo_crc64
 *   4. live CODE bytes match code_crc64
 */
static inline int kcore_v2_verify_code(const KCoreHeaderV2* h,
                                       const uint8_t* file_base,
                                       uint64_t file_size,
                                       uint32_t host_isa_id) {
    int err = kcore_v2_verify_truth(h, file_base, file_size);
    if (err != KCORE_OK) return err;
    if ((h->flags & KCORE_FLAG_CODE_VALID) == 0u || h->code_len == 0 || h->code_off == 0) {
        return KCORE_ERR_CODE_INVALID;
    }
    if (host_isa_id == KCORE_ISA_NONE || h->code_isa_id != host_isa_id) {
        return KCORE_ERR_CODE_ISA;
    }
    if (h->code_topo_crc64 != h->topo_crc64) {
        return KCORE_ERR_CODE_STALE_TOPO;
    }
    if (kcore_v2_crc64(file_base + h->code_off, (size_t)h->code_len) != h->code_crc64) {
        return KCORE_ERR_CODE_CRC;
    }
    return KCORE_OK;
}

/* Invalidate CODE cache explicitly */
static inline void kcore_v2_invalidate_code(KCoreHeaderV2* h) {
    h->flags &= ~KCORE_FLAG_CODE_VALID;
    h->code_isa_id = KCORE_ISA_NONE;
    h->code_crc64 = 0u;
    h->code_topo_crc64 = 0u;
    kcore_v2_seal_header(h);
}

/*
 * Mandatory hook after any TOPO modification:
 * updates topo_crc64 and unconditionally invalidates CODE cache.
 */
static inline void kcore_v2_on_topo_changed(KCoreHeaderV2* h,
                                            const void* new_topo,
                                            size_t new_topo_len) {
    h->topo_len = (uint64_t)new_topo_len;
    h->topo_crc64 = kcore_v2_crc64(new_topo, new_topo_len);
    kcore_v2_invalidate_code(h);
}

/* Bind newly emitted CODE bytes to current header topo_crc64 and isa_id */
static inline void kcore_v2_bind_code(KCoreHeaderV2* h,
                                      uint32_t isa_id,
                                      const void* code_bytes,
                                      size_t code_len) {
    h->code_isa_id = isa_id;
    h->code_len = (uint64_t)code_len;
    h->code_crc64 = kcore_v2_crc64(code_bytes, code_len);
    h->code_topo_crc64 = h->topo_crc64;
    h->flags |= KCORE_FLAG_CODE_VALID;
    kcore_v2_seal_header(h);
}

#ifdef __cplusplus
}
#endif

#endif /* KCORE_V2_H */
