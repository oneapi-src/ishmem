/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_IBGDA_H
#define ISHMEM_IBGDA_H

#include "ibgda_types.h"

#include <cstddef>
#include <cstdint>

/* Decide whether IBGDA can be used at all, before the symmetric heap is created.
 * The runtime's heap_create() has to know the answer (the MPI window layout
 * depends on it) but runs long before ishmemi_ibgda_init(), so this clears
 * ishmemi_params.IB_ENABLE_IBGDA when the prerequisites are missing and every
 * later consumer of that setting then agrees that IBGDA is off. */
int ishmemi_ibgda_preinit(bool gpu_enabled);
int ishmemi_ibgda_init(bool gpu_enabled);
void ishmemi_ibgda_fini(void);
bool ishmemi_ibgda_is_enabled(void);
bool ishmemi_ibgda_direct_doorbell_is_enabled(void);
size_t ishmemi_ibgda_proxy_batch_size(void);
ishmemi_ibgda_device_context_t *ishmemi_ibgda_device_context(void);
ishmemi_ibgda_device_context_t *ishmemi_ibgda_publish_device_context(void);
bool ishmemi_ibgda_provision_qps(void);

/* Register IBGDA AMO proxy functions (overrides MPI fallback when native QPs are available) */
void ishmemi_ibgda_register_amo_upcalls(void);
/* The proxy's AMO upcalls run own-PE AMOs through the NIC (over the host loopback QP) */
bool ishmemi_ibgda_own_pe_amo_via_nic(void);

/* Statistics interface */
struct ishmemi_ibgda_stats_t {
    uint64_t fast_path_hit;
    uint64_t queue_full_fallback;
    uint64_t proxy_staged_processed;
};

void ishmemi_ibgda_get_stats(ishmemi_ibgda_stats_t *stats);
void ishmemi_ibgda_record_proxy_staged_processed(uint64_t count = 1);
void ishmemi_ibgda_drain_direct_cq(void);

/* Native RDMA path (proxy-assisted ibverbs bypass) */
bool ishmemi_ibgda_has_native_qps(void);
int ishmemi_ibgda_native_post_rdma(int pe, uint32_t opcode, const void *local_addr,
                                   void *remote_addr, size_t nbytes);
int ishmemi_ibgda_native_post_rdma_batch(int pe, const ishmemi_ibgda_wqe_t *wqes, size_t count);
int ishmemi_ibgda_native_post_atomic64(int pe, uint32_t opcode, uint64_t remote_addr, uint64_t val);
int ishmemi_ibgda_native_poll_cq_all(void);
int ishmemi_ibgda_native_flush(void);

/* Host-initiated RMA over host-owned QPs (the MPI window does not cover the heap
 * when IBGDA is on).  remote_sym is a local symmetric heap address; local_buf may
 * be any host or device buffer.  With wait, returns after local completion;
 * otherwise completion is left to ishmemi_ibgda_host_rma_quiet(). */
bool ishmemi_ibgda_host_rma_is_ready(void);
int ishmemi_ibgda_host_rma(int pe, bool is_put, void *local_buf, void *remote_sym, size_t nbytes,
                           bool wait);
int ishmemi_ibgda_host_rma_quiet(void);

/* Blocking 8-byte remote atomic on the host QPs: CAS when cas is set, otherwise a
 * read.  remote_sym is an 8-byte-aligned local symmetric heap address; old_val
 * receives the word's previous value. */
int ishmemi_ibgda_host_atomic64(int pe, void *remote_sym, bool cas, uint64_t compare, uint64_t swap,
                                uint64_t *old_val);

/* Whether the host QPs include a loopback to the own PE, so own-PE atomics can go
 * through the NIC like everyone else's */
bool ishmemi_ibgda_host_has_loopback(void);

/* Route host-initiated RMA through the host QPs; call after provision_qps */
void ishmemi_ibgda_host_rma_install(void);
void ishmemi_ibgda_host_rma_uninstall(void);

/* Check if any IBGDA doorbell records indicate pending WQEs not yet consumed */
bool ishmemi_ibgda_has_pending_doorbells(void);

/* Return GPU PCI BDF string (e.g. "0000:9a:00.0"), or nullptr if unknown */
const char *ishmemi_ibgda_gpu_bdf(void);

#endif /* ISHMEM_IBGDA_H */
