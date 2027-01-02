#ifndef KARYON_REACTOR_BOUNDARY_H
#define KARYON_REACTOR_BOUNDARY_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * reactor_boundary.h — Minimal wire layout, control message, and strict validator
 * conforming strictly to docs/REACTOR_CONTRACT.md (§1, §2, §4).
 *
 * No substrate abstractions, no errno field, no debug metadata, no auto-zeroing.
 */

#define REACTOR_PAGE_SIZE        4096u
#define REACTOR_IN_BITS_SIZE     4096u
#define REACTOR_PREFIX_SIZE      4u

/* Byte 0: admissibility (written by reactor) */
#define REACTOR_ADM_OK           0u
#define REACTOR_ADM_ERR          1u
#define REACTOR_ADM_TIMEOUT      2u

/* Byte 1: boundary_fault (written by reactor / orchestrator) */
#define REACTOR_FAULT_NONE       0u
#define REACTOR_FAULT_YES        1u

/* Validation status codes (orchestrator-internal only; never placed in in_bits) */
#define REACTOR_VAL_OK                  0
#define REACTOR_VAL_BAD_SIZE            1
#define REACTOR_VAL_BAD_ADMISSIBILITY   2
#define REACTOR_VAL_BAD_FAULT           3
#define REACTOR_VAL_DIRTY_RESOURCE_BYTE 4
#define REACTOR_VAL_DIRTY_RESERVED      5
#define REACTOR_VAL_DIRTY_TAIL          6

/* Reactor mode selector (orchestrator-side control only; never exposed to substrate) */
#define REACTOR_MODE_REAL        0u
#define REACTOR_MODE_CONST       1u
#define REACTOR_MODE_NOISE       2u

/* External control message carried over socketpair (never inside out_bits/in_bits) */
typedef struct ReactorCtrlMsg {
    uint64_t gen_id;
    uint32_t out_len;
    uint32_t in_len;
    uint32_t cmd;
    uint32_t status;
} ReactorCtrlMsg;

#define REACTOR_CMD_EVAL         1u
#define REACTOR_CMD_REPLY        2u
#define REACTOR_CMD_STOP         3u
/* Fault injection cmds exist ONLY for dry test-harness verification (§5 Tests 2–4) */
#define REACTOR_CMD_TEST_BAD_ADM       101u
#define REACTOR_CMD_TEST_BAD_FAULT     102u
#define REACTOR_CMD_TEST_DIRTY_RES     103u
#define REACTOR_CMD_TEST_DIRTY_RSV     104u
#define REACTOR_CMD_TEST_DIRTY_TAIL    105u
#define REACTOR_CMD_TEST_STALE_GEN     106u
#define REACTOR_CMD_TEST_SEAL_PROBE    107u
#define REACTOR_CMD_TEST_MAP_AUDIT     108u
#define REACTOR_CMD_TEST_ERR_REPLY     109u
#define REACTOR_CMD_TEST_OUT_WRITE_SIG 110u

/*
 * Strict §1.3 validator over an orchestrator-private copy of the reactor's
 * 4096-byte staging page. NEVER modifies or auto-zeros any byte of `buf`.
 */
static inline int reactor_validate_staging_in_bits(const uint8_t* buf, size_t len) {
    if (buf == NULL || len != REACTOR_IN_BITS_SIZE) {
        return REACTOR_VAL_BAD_SIZE;
    }
    if (buf[0] > REACTOR_ADM_TIMEOUT) {
        return REACTOR_VAL_BAD_ADMISSIBILITY;
    }
    if (buf[1] > REACTOR_FAULT_YES) {
        return REACTOR_VAL_BAD_FAULT;
    }
    if (buf[2] != 0u) {
        return REACTOR_VAL_DIRTY_RESOURCE_BYTE;
    }
    if (buf[3] != 0u) {
        return REACTOR_VAL_DIRTY_RESERVED;
    }
    for (size_t i = REACTOR_PREFIX_SIZE; i < REACTOR_IN_BITS_SIZE; ++i) {
        if (buf[i] != 0u) {
            return REACTOR_VAL_DIRTY_TAIL;
        }
    }
    return REACTOR_VAL_OK;
}

static inline const char* reactor_val_str(int rc) {
    switch (rc) {
        case REACTOR_VAL_OK:                  return "OK";
        case REACTOR_VAL_BAD_SIZE:            return "BAD_SIZE";
        case REACTOR_VAL_BAD_ADMISSIBILITY:   return "BAD_ADMISSIBILITY";
        case REACTOR_VAL_BAD_FAULT:           return "BAD_FAULT";
        case REACTOR_VAL_DIRTY_RESOURCE_BYTE: return "DIRTY_RESOURCE_BYTE";
        case REACTOR_VAL_DIRTY_RESERVED:      return "DIRTY_RESERVED";
        case REACTOR_VAL_DIRTY_TAIL:          return "DIRTY_TAIL";
        default:                              return "UNKNOWN";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* KARYON_REACTOR_BOUNDARY_H */
