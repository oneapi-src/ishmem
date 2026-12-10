/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_IBGDA_DEVICE_IMPL_H
#define ISHMEM_IBGDA_DEVICE_IMPL_H

#include "ibgda_types.h"
#include "ishmem/util.h"
#include "ishmem/types.h"
#include "proxy_types.h"
#include "intrinsic.h"
#include <type_traits>

/*
 * Device-side entry points for GPU direct NIC doorbell support.
 *
 * Current status:
 * - Hook points are wired into RMA paths.
 * - NBI put/get operations can emit software WQEs into GPU-visible staging memory.
 * - Host proxy consumes staged WQEs and executes runtime upcalls.
 *
 * Expected future behavior:
 * - Build provider-native NIC WQEs on GPU-visible memory.
 * - Ring NIC doorbell directly from GPU without host proxy assist.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_device_context_t *ishmemi_ibgda_device_get_context()
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = global_info->ibgda_device_ctx;

    if ((ctx == nullptr) || (ctx->peers == nullptr)) {
        return nullptr;
    }

    if ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY) == 0) {
        return nullptr;
    }

    if (ctx->tx_wq_stride_bytes < sizeof(ishmemi_ibgda_wqe_t)) {
        return nullptr;
    }

    return ctx;
#else
    return nullptr;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_peer_context_t *ishmemi_ibgda_device_peer_context(
    ishmemi_ibgda_device_context_t *ctx, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx == nullptr) {
        return nullptr;
    }

    if ((pe < 0) || (static_cast<uint32_t>(pe) >= ctx->n_pes)) {
        return nullptr;
    }

    /* Multi-QP: slot 0 for this PE (default, single-thread path) */
    return &ctx->peers[static_cast<uint32_t>(pe) * ctx->num_qps_per_pe];
#else
    (void) pe;
    return nullptr;
#endif
}

/* Multi-QP: select specific QP slot for a PE */
ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_peer_context_t *ishmemi_ibgda_device_peer_context_qp(
    ishmemi_ibgda_device_context_t *ctx, int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx == nullptr) {
        return nullptr;
    }

    if ((pe < 0) || (static_cast<uint32_t>(pe) >= ctx->n_pes)) {
        return nullptr;
    }

    return &ctx->peers[static_cast<uint32_t>(pe) * ctx->num_qps_per_pe +
                       (qp_idx & (ctx->num_qps_per_pe - 1u))];
#else
    (void) pe;
    (void) qp_idx;
    return nullptr;
#endif
}

/* SQ counter width.  We would like 64-bit SQ counters, so that they never wrap.  But on BMG and
 * CRI GPUs 64-bit integer operations are not native: each 64-bit compare or add is emulated with
 * several 32-bit instructions (split the halves, compare both, combine), and 64-bit counters cost
 * about 2% on one work-item's NBI puts and gets.  So ready, commit and done stay 32-bit, and every
 * ordering comparison between them goes through these wrap-safe helpers.  claimed is 64-bit only so
 * that a post can tell the first pass through the SQ from a wrapped index; it is read through its
 * 32-bit halves (ishmemi_ibgda_device_sq_lapped), with no 64-bit arithmetic on the hot path.
 *
 * Order of two 32-bit SQ counters (ready, commit, done, and the low 32 bits of claimed), safe
 * across the 2^32 wrap: a is behind b when (int32_t)(a - b) < 0.  Valid while the two are
 * within 2^31 of each other, which the SQ depth guarantees. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_seq_lt(uint32_t a, uint32_t b)
{
    return static_cast<int32_t>(a - b) < 0;
}
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_seq_le(uint32_t a, uint32_t b)
{
    return static_cast<int32_t>(a - b) <= 0;
}
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_seq_gt(uint32_t a, uint32_t b)
{
    return static_cast<int32_t>(a - b) > 0;
}
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_seq_ge(uint32_t a, uint32_t b)
{
    return static_cast<int32_t>(a - b) >= 0;
}

/* Whether the SQ slot of the claimed index claim already had an occupant, which the post must
 * wait for.  The 32-bit index cannot tell the first pass through the SQ from a wrapped index,
 * so claimed is 64-bit; this reads its two halves (two 32-bit compares, no 64-bit math). */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_sq_lapped(uint64_t claim,
                                                                    uint32_t num_wqebb)
{
    return static_cast<uint32_t>(claim >> 32) != 0u || static_cast<uint32_t>(claim) >= num_wqebb;
}

/* Whether nothing was ever claimed on the QP (claimed64 still at its initial value). */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_sq_nothing_posted(
    const ishmemi_ibgda_device_context_t *ctx, uint64_t claimed64)
{
    return claimed64 == ctx->sq_counter_start;
}

/* Whether the 32-bit counter value v (ready, commit, or a target derived from them) is still at
 * its initial value, i.e. nothing was ever published on the QP.  After 2^32 posts v can take
 * that value again, so claimed64 (which does not wrap) tells the two apart: v cannot lag
 * claimed by 2^32.  Cold paths only (quiet, rare rings): this is 64-bit arithmetic. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_sq_initial(
    const ishmemi_ibgda_device_context_t *ctx, uint32_t v, uint64_t claimed64)
{
    const uint64_t start = ctx->sq_counter_start;
    return v == static_cast<uint32_t>(start) && ((claimed64 - start) >> 32) == 0u;
}

/* Error-checking builds (ENABLE_ERROR_CHECKING): report a 32-bit SQ counter that lags claimed by
 * 2^30 or more.  The wrap-safe comparisons reverse at 2^31, and every ring and the SQ
 * backpressure wait keep the lag within a few SQ depths, so this means a path forgot to record
 * its progress (see ishmemi_ibgda_device_raise_commit and ishmemi_ibgda_device_refresh_done).
 * The callers read claimed before v, so v can be slightly ahead of it: only a lag is reported. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_check_sq_lag(uint32_t claimed, uint32_t v)
{
    if constexpr (enable_error_checking) {
        if (static_cast<int32_t>(claimed - v) >= (1 << 30))
            RAISE_ERROR_MSG("IBGDA: an SQ counter lags claimed by 2^30 or more\n");
    } else {
        (void) claimed;
        (void) v;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Per-QP slot state (VRAM-only)
 *
 * ctx->peers lives in host USM, so reading even one field of a peer context
 * costs a PCIe round-trip.  quiet() walks every QP slot, which made its cost
 * grow linearly with num_qps_per_pe (~9 us per extra QP) even when only one QP
 * had traffic.  nic_wq_cnt_array / nic_wq_done_array are contiguous VRAM copies
 * of the claimed and quiesced producer indices, so the walk can skip idle QPs
 * without ever touching host memory.
 *
 * Returns 0 when the QP was never used, 1 when a previous quiet already covered
 * every claimed WQE, and 2 when the slot still needs draining.
 * ═══════════════════════════════════════════════════════════════════════════════ */
#define ISHMEMI_IBGDA_SLOT_UNUSED   0u
#define ISHMEMI_IBGDA_SLOT_QUIESCED 1u
#define ISHMEMI_IBGDA_SLOT_PENDING  2u

ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_device_slot_state(
    ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx->qp_ctrl_base == 0) return ISHMEMI_IBGDA_SLOT_PENDING;

    auto *cnt = reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base);
    auto *done = reinterpret_cast<uint32_t *>(cnt + (ctx->n_pes * ctx->num_qps_per_pe));
    /* Relaxed: this is only a filter.  Slots it lets through are re-read with
     * acquire semantics before any WQE or CQ state is acted on. */
    const uint64_t claimed64 =
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(cnt[slot])
            .load(sycl::memory_order::relaxed);
    if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64)) return ISHMEMI_IBGDA_SLOT_UNUSED;
    const uint32_t claimed = static_cast<uint32_t>(claimed64);

    uint32_t quiesced =
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(done[slot])
            .load(sycl::memory_order::relaxed);
    ishmemi_ibgda_device_check_sq_lag(claimed, quiesced);
    return ishmemi_ibgda_device_seq_lt(quiesced, claimed) ? ISHMEMI_IBGDA_SLOT_PENDING
                                                          : ISHMEMI_IBGDA_SLOT_QUIESCED;
#else
    (void) ctx;
    (void) slot;
    return ISHMEMI_IBGDA_SLOT_PENDING;
#endif
}

/* Per-QP addresses quiet()/fence() need, mirrored in VRAM.  Reads of peers[]
 * (host USM) cost a PCIe transaction each, and quiet touches every QP. */
ISHMEM_DEVICE_ATTRIBUTES inline const ishmemi_ibgda_qp_desc_t *ishmemi_ibgda_device_qp_desc(
    ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
    return reinterpret_cast<const ishmemi_ibgda_qp_desc_t *>(ctx->qp_desc_base) + slot;
}

/* Claimed SQ producer index for a slot, straight from the VRAM counter block. */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t *ishmemi_ibgda_device_claimed_ptr(
    ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
    return reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base) + slot;
}

/* Defined with the other uncached-access helpers below */
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_l3_load32(const volatile void *ptr);

/* Publish SQ slots [idx, idx + n) in ready, in slot order: wait until every
 * earlier slot is published (ready == idx), then move ready to idx + n.  ready is the written
 * prefix of the SQ: a single-shot CAS that fails when an earlier slot is still being written
 * leaves ready behind this slot until a quiet scan, and its WQEs unrung.
 *
 * The caller has written its WQEs and made them visible.  Only the owner of slot idx moves
 * ready from idx, so the wait ends once the earlier posters, all running work-items past their
 * claim, publish.  In one sub-group all lanes run the same loop each pass and the lane with
 * the earliest slot leaves first, so lanes of one sub-group do not wait for each other in a
 * divergent branch.  Every claimed slot must be published, or later posts on the QP wait forever.
 */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_publish_ready(uint32_t *ready_ptr,
                                                                        uint32_t idx, uint32_t n)
{
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ready_ref(*ready_ptr);
    /* How this waits is specific to how CRI behaves:
     * - CAS first: without contention ready == idx and one atomic publishes, as cheap as the
     *   former single-shot CAS (an extra load first cost about 8% on one work-item's NBI puts).
     * - then poll with ishmemi_ibgda_l3_load32, not a CAS loop: hundreds of work-items retrying a
     *   CAS on one address flooded the GPU memory system, so the NIC's DMA reads of VRAM timed out
     *   (PCIe completion timeouts) and the GPU hung.
     * - not atomic_ref::load(): on CRI it compiles to an atomic read-modify-write (atomic_or 0);
     *   not a plain cached load: L1 is not coherent between Xe-cores, so it could spin forever. */
    uint32_t expected = idx;
    if (ready_ref.compare_exchange_strong(expected, idx + n, sycl::memory_order::relaxed,
                                          sycl::memory_order::relaxed))
        return;
    while (true) {
        /* Nobody else moves ready past an unpublished slot; do not spin if it happened */
        if (ishmemi_ibgda_device_seq_gt(expected, idx)) return;
        if (expected == idx) {
            if (ready_ref.compare_exchange_strong(expected, idx + n, sycl::memory_order::relaxed,
                                                  sycl::memory_order::relaxed))
                return;
            continue;
        }
        expected = ishmemi_ibgda_l3_load32(ready_ptr);
    }
}

/* The commit word of a QP (8 bytes at nic_wq_commit_addr): commit, the highest value rung, in
 * the low 32 bits, where every reader of commit reads it; the QP's doorbell lock in the high 32
 * bits (0 free, 1 held).  One word so that one CAS takes the lock and reads commit, and one CAS
 * raises commit and releases the lock: each device atomic is a round trip to L3, and on CRI a
 * separate lock word cost about 400 ns per ring on one work-item's NBI puts. */
constexpr uint64_t ISHMEMI_IBGDA_COMMIT_LOCKED = 1ull << 32;

/* Raise commit at addr to target, never lowering it and keeping the lock half; no-op when the QP
 * has no commit word.  The 32-bit comparisons are right only while ready, commit and done stay
 * within 2^31 of claimed.  The SQ backpressure wait keeps claimed within the SQ depth of the
 * NIC's completions, and ishmemi_ibgda_device_refresh_done raises done and commit from those
 * completions once every half SQ (every ring also raises commit, see
 * ishmemi_ibgda_device_ring_monotonic). */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_raise_commit(uintptr_t addr,
                                                                       uint32_t target)
{
    if (addr == 0) return;
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ref(*reinterpret_cast<uint64_t *>(addr));
    uint64_t cur = ref.load(sycl::memory_order::relaxed);
    while (ishmemi_ibgda_device_seq_lt(static_cast<uint32_t>(cur), target)) {
        if (ref.compare_exchange_weak(cur, (cur & ~0xFFFFFFFFull) | target,
                                      sycl::memory_order::release, sycl::memory_order::relaxed))
            break;
    }
}

ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_advance_done_pi(
    ishmemi_ibgda_device_context_t *ctx, uint32_t slot, uint32_t target_pi)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx->qp_ctrl_base == 0) return;
    auto *done = reinterpret_cast<uint32_t *>(reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base) +
                                              (ctx->n_pes * ctx->num_qps_per_pe));
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        done_ref(done[slot]);
    uint32_t expected = done_ref.load(sycl::memory_order::relaxed);
    while (ishmemi_ibgda_device_seq_lt(expected, target_pi)) {
        if (done_ref.compare_exchange_weak(expected, target_pi, sycl::memory_order::release,
                                           sycl::memory_order::relaxed))
            break;
    }
#else
    (void) ctx;
    (void) slot;
    (void) target_pi;
#endif
}

/* Same, for call sites that only hold the peer context.  peers[] is a single
 * contiguous array, so the slot index is recoverable by pointer arithmetic. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_advance_done_peer(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t target_pi)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx == nullptr || ctx->peers == nullptr) return;
    ishmemi_ibgda_device_advance_done_pi(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers),
                                         target_pi);
#else
    (void) ctx;
    (void) peer_ctx;
    (void) target_pi;
#endif
}

/* Multi-QP round-robin: select next QP for a PE using a rotating counter.
 * This is the default RC QP rotation, used by all non-_qp data paths
 * (PUT/GET/NBI/AMO) when num_qps_per_pe > 1.  Callers that need ordering
 * between data and signal must use quiet() between them or explicit _qp APIs. */
ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_peer_context_t *ishmemi_ibgda_device_peer_context_rr(
    ishmemi_ibgda_device_context_t *ctx, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx->num_qps_per_pe <= 1) {
        return ishmemi_ibgda_device_peer_context(ctx, pe);
    }
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return nullptr;

    /* Counter lives in VRAM: peers[] is host USM, so incrementing a counter
     * inside a peer context would cost a PCIe atomic on every RMA op. */
    uint32_t rr;
    if (ctx->qp_ctrl_base != 0) {
        /* After the 64-bit claimed array and the 32-bit done array */
        const uint32_t slots = ctx->n_pes * ctx->num_qps_per_pe;
        auto *rr_array =
            reinterpret_cast<uint32_t *>(reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base) + slots) +
            slots;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            rr_ref(rr_array[pe]);
        rr = rr_ref.fetch_add(1u);
    } else {
        ishmemi_ibgda_peer_context_t *slot0 = ishmemi_ibgda_device_peer_context(ctx, pe);
        if (slot0 == nullptr) return nullptr;
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            rr_ref(slot0->qp_rr_cnt);
        rr = rr_ref.fetch_add(1u);
    }
    return ishmemi_ibgda_device_peer_context_qp(ctx, pe, rr);
#else
    (void) pe;
    return nullptr;
#endif
}

/* Fixed base QP for call sites that need same-QP ordering guarantees
 * (e.g., blocking signal_set_inline that must follow prior data on the same QP
 * without an intervening quiet).  Most non-_qp paths now use peer_context_rr. */
ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_peer_context_t *
ishmemi_ibgda_device_peer_context_stable(ishmemi_ibgda_device_context_t *ctx, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    return ishmemi_ibgda_device_peer_context(ctx, pe);
#else
    (void) ctx;
    (void) pe;
    return nullptr;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_staged_wqe(uint32_t opcode,
                                                                          const void *local_addr,
                                                                          const void *remote_addr,
                                                                          size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) {
        return false;
    }

    if ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE) == 0) {
        return false;
    }

    const ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context(ctx, pe);
    if (peer_ctx == nullptr) {
        return false;
    }

    if ((peer_ctx->tx_wq_slots == 0) || (peer_ctx->tx_wq_base_addr == 0) ||
        (peer_ctx->tx_wq_head_addr == 0) || (peer_ctx->tx_wq_tail_addr == 0) ||
        (peer_ctx->doorbell_record_addr == 0)) {
        return false;
    }

    auto *tx_wq_head = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_head_addr);
    auto *tx_wq_tail = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_tail_addr);
    auto *doorbell_record = reinterpret_cast<uint64_t *>(peer_ctx->doorbell_record_addr);
    auto *tx_wq_base = reinterpret_cast<uint8_t *>(peer_ctx->tx_wq_base_addr);

    /* Relaxed: this counter only allocates staging slots.  Ordering of the WQE
     * body against its publish comes from the explicit system release fence
     * below, so an acq_rel CAS here would flush L3 on every retry and collapse
     * once several work-groups post concurrently. */
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_tx_wq_tail(*tx_wq_tail);

    constexpr uint32_t HEAD_CHECK_INTERVAL = 256u;
    static_assert((HEAD_CHECK_INTERVAL & (HEAD_CHECK_INTERVAL - 1u)) == 0,
                  "HEAD_CHECK_INTERVAL must be a power of two");
    const uint32_t head_check_interval =
        (peer_ctx->tx_wq_slots > HEAD_CHECK_INTERVAL) ? HEAD_CHECK_INTERVAL : 1u;

    /* Wait-free claim.  A CAS retry loop here collapses once more than ~8
     * work-groups post concurrently (~10 ms per kernel at 32 work-groups),
     * the same failure mode as the old commit CAS-max livelock. */
    uint32_t producer = atomic_tx_wq_tail.fetch_add(1u, sycl::memory_order::relaxed);

    if (__builtin_expect((producer & (head_check_interval - 1u)) == 0, 0)) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            atomic_tx_wq_head(*tx_wq_head);
        const uint32_t usable_slots = peer_ctx->tx_wq_slots - head_check_interval;
        /* The slot is already owned, so wait for the proxy instead of failing. */
        while ((producer - atomic_tx_wq_head.load()) >= usable_slots) {
        }
    }

    uint32_t slot = producer % peer_ctx->tx_wq_slots;

    uint8_t *slot_base = tx_wq_base + (static_cast<size_t>(slot) * ctx->tx_wq_stride_bytes);
    ishmemi_ibgda_wqe_t *wqe = reinterpret_cast<ishmemi_ibgda_wqe_t *>(slot_base);

    wqe->flags = 0;
    wqe->remote_pe = pe;
    wqe->reserved0 = 0;
    wqe->local_addr = reinterpret_cast<uintptr_t>(local_addr);
    wqe->remote_addr = reinterpret_cast<uintptr_t>(remote_addr);
    wqe->nbytes = static_cast<uint64_t>(nbytes);
    wqe->atomic_val = 0;
    wqe->reserved2 = 0;
    wqe->opcode = opcode;

    /* Publish the WQE. The low bits of producer_idx carry the 1-based producer
     * sequence (0 means unpublished); the high byte carries the opcode. The
     * encoded opcode is used by the proxy because the standalone opcode field
     * can lag behind producer_idx in host-visible memory under concurrent GPU
     * producers. doorbell_record is a monotonic published-WQE count via
     * fetch_add(1); tx_wq_head is the matching consumed-WQE count. */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    wqe->producer_idx =
        (static_cast<uint64_t>(opcode) << 56) | (static_cast<uint64_t>(producer) + 1);

    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_doorbell_record(*doorbell_record);
    /* Relaxed: only a "work exists" hint.  The proxy validates each slot with
     * an acquire load of producer_idx before consuming it. */
    atomic_doorbell_record.fetch_add(1u, sycl::memory_order::relaxed);

    return true;
#else
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

/* Emit a staged QUIET WQE and return its producer index.
 * Separate function to avoid default-parameter codegen issues with DPC++. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_staged_quiet(int pe,
                                                                            uint32_t &out_producer)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE) == 0) return false;

    const ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context(ctx, pe);
    if (peer_ctx == nullptr) return false;

    if ((peer_ctx->tx_wq_slots == 0) || (peer_ctx->tx_wq_base_addr == 0) ||
        (peer_ctx->tx_wq_head_addr == 0) || (peer_ctx->tx_wq_tail_addr == 0) ||
        (peer_ctx->doorbell_record_addr == 0)) {
        return false;
    }

    auto *tx_wq_tail = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_tail_addr);
    auto *doorbell_record = reinterpret_cast<uint64_t *>(peer_ctx->doorbell_record_addr);
    auto *tx_wq_base = reinterpret_cast<uint8_t *>(peer_ctx->tx_wq_base_addr);

    /* Relaxed: this counter only allocates staging slots.  Ordering of the WQE
     * body against its publish comes from the explicit system release fence
     * below, so an acq_rel CAS here would flush L3 on every retry and collapse
     * once several work-groups post concurrently. */
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_tx_wq_tail(*tx_wq_tail);

    /* Wait-free claim: see emit_staged_wqe. */
    uint32_t producer = atomic_tx_wq_tail.fetch_add(1u, sycl::memory_order::relaxed);

    uint32_t slot = producer % peer_ctx->tx_wq_slots;
    uint8_t *slot_base = tx_wq_base + (static_cast<size_t>(slot) * ctx->tx_wq_stride_bytes);
    ishmemi_ibgda_wqe_t *wqe = reinterpret_cast<ishmemi_ibgda_wqe_t *>(slot_base);

    wqe->flags = 0;
    wqe->remote_pe = pe;
    wqe->reserved0 = 0;
    wqe->local_addr = 0;
    wqe->remote_addr = 0;
    wqe->nbytes = 0;
    wqe->atomic_val = 0;
    wqe->reserved2 = 0;
    wqe->opcode = ISHMEMI_IBGDA_WQE_OP_QUIET;

    /* Publish via a plain producer_idx store (see emit_staged_wqe). 1-based. */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    wqe->producer_idx = (static_cast<uint64_t>(ISHMEMI_IBGDA_WQE_OP_QUIET) << 56) |
                        (static_cast<uint64_t>(producer) + 1);

    /* Monotonic published-WQE count (see emit_staged_wqe). */
    /* Relaxed: only a "work exists" hint.  The proxy validates every slot with
     * an acquire load of producer_idx before consuming it. */
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_doorbell_record(*doorbell_record);
    atomic_doorbell_record.fetch_add(1u, sycl::memory_order::relaxed);

    out_producer = producer;
    return true;
#else
    (void) pe;
    out_producer = 0;
    return false;
#endif
}

/* Emit a staged ATOMIC WQE (ADD or SET) targeting a remote 64-bit address.
 * opcode must be ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD or _ATOMIC_SET.
 * remote_addr is the rebased RDMA address of the signal variable.
 * val is the 64-bit operand (add value or set value).
 * out_producer receives the producer index for wait_staged_head. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_staged_atomic(
    uint32_t opcode, const void *remote_addr, uint64_t val, int pe, uint32_t &out_producer)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE) == 0) return false;

    const ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context(ctx, pe);
    if (peer_ctx == nullptr) return false;

    if ((peer_ctx->tx_wq_slots == 0) || (peer_ctx->tx_wq_base_addr == 0) ||
        (peer_ctx->tx_wq_head_addr == 0) || (peer_ctx->tx_wq_tail_addr == 0) ||
        (peer_ctx->doorbell_record_addr == 0)) {
        return false;
    }

    auto *tx_wq_tail = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_tail_addr);
    auto *doorbell_record = reinterpret_cast<uint64_t *>(peer_ctx->doorbell_record_addr);
    auto *tx_wq_base = reinterpret_cast<uint8_t *>(peer_ctx->tx_wq_base_addr);

    /* Relaxed: this counter only allocates staging slots.  Ordering of the WQE
     * body against its publish comes from the explicit system release fence
     * below, so an acq_rel CAS here would flush L3 on every retry and collapse
     * once several work-groups post concurrently. */
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_tx_wq_tail(*tx_wq_tail);

    /* Wait-free claim: see emit_staged_wqe. */
    uint32_t producer = atomic_tx_wq_tail.fetch_add(1u, sycl::memory_order::relaxed);

    uint32_t slot = producer % peer_ctx->tx_wq_slots;
    uint8_t *slot_base = tx_wq_base + (static_cast<size_t>(slot) * ctx->tx_wq_stride_bytes);
    ishmemi_ibgda_wqe_t *wqe = reinterpret_cast<ishmemi_ibgda_wqe_t *>(slot_base);

    wqe->flags = 0;
    wqe->remote_pe = pe;
    wqe->reserved0 = 0;
    wqe->local_addr = 0;
    wqe->remote_addr = reinterpret_cast<uintptr_t>(remote_addr);
    wqe->nbytes = sizeof(uint64_t);
    wqe->atomic_val = val;
    wqe->reserved2 = 0;
    wqe->opcode = opcode;

    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    wqe->producer_idx =
        (static_cast<uint64_t>(opcode) << 56) | (static_cast<uint64_t>(producer) + 1);

    /* Relaxed: only a "work exists" hint.  The proxy validates every slot with
     * an acquire load of producer_idx before consuming it. */
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_doorbell_record(*doorbell_record);
    atomic_doorbell_record.fetch_add(1u, sycl::memory_order::relaxed);

    out_producer = producer;
    return true;
#else
    (void) opcode;
    (void) remote_addr;
    (void) val;
    (void) pe;
    out_producer = 0;
    return false;
#endif
}

/* Wait for the proxy to advance tx_wq_head past `target_producer`.
 * Used after emitting a QUIET WQE so the GPU blocks until the proxy has
 * processed all preceding staged WQEs (including the QUIET). */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_wait_staged_head(int pe,
                                                                           uint32_t target_producer)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    const ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context(ctx, pe);
    auto *tx_wq_head = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_head_addr);

    /* Spin until host head > target_producer (i.e. proxy consumed the QUIET slot).
     * Use system-scope load to bypass GPU caches and see the proxy's store. */
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_head(*tx_wq_head);
    while (true) {
        uint32_t head = atomic_head.load(sycl::memory_order::acquire);
        /* Unsigned wraparound-safe comparison: head has passed target if
         * (head - target_producer - 1) < INT32_MAX  (i.e., head > target). */
        int32_t diff = static_cast<int32_t>(head - target_producer - 1u);
        if (diff >= 0) break;
    }
#else
    (void) pe;
    (void) target_producer;
#endif
}

/*
 * Byte-swap helpers for filling mlx5 WQE fields in NIC (big-endian) byte order.
 * Intel GPU is little-endian; these swap to big-endian unconditionally.
 */
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_htobe32(uint32_t x)
{
    return ((x & 0xFFu) << 24u) | (((x >> 8u) & 0xFFu) << 16u) | (((x >> 16u) & 0xFFu) << 8u) |
           ((x >> 24u) & 0xFFu);
}

ISHMEM_DEVICE_ATTRIBUTES inline uint64_t ishmemi_ibgda_htobe64(uint64_t x)
{
    return (static_cast<uint64_t>(ishmemi_ibgda_htobe32(static_cast<uint32_t>(x & 0xFFFFFFFFu)))
            << 32u) |
           static_cast<uint64_t>(ishmemi_ibgda_htobe32(static_cast<uint32_t>(x >> 32u)));
}

/*
 * 16-bit big-endian to host byte-swap (for reading NIC-written CQE wqe_counter).
 */
ISHMEM_DEVICE_ATTRIBUTES inline uint16_t ishmemi_ibgda_bswap16(uint16_t x)
{
    return static_cast<uint16_t>((x >> 8u) | (x << 8u));
}

/*
 * Uncacheable (UC) 16-bit load from VRAM — bypasses GPU L1/L2/L3 caches.
 * Used to read NIC-written CQE wqe_counter in VRAM without stale cache data.
 *
 * NIC DMA writes CQEs to VRAM, but GPU caches are NOT coherent with external
 * PCIe DMA writes.  Without UC load, the GPU sees stale cached data.
 *
 * Uses the IGC LSC builtins to guarantee the load bypasses all GPU caches
 * (L1/L3) at the ISA level, regardless of PTE/MOCS.  The
 * __builtin_intel_sycl_ptr_annotation intrinsic is NOT reliable — the
 * compiler may ignore the hint or fail to lower it into an uncached load.
 *
 * The builtins are used rather than inline VISA asm because asm has to spell
 * out an execution size and any fixed choice is wrong: "(M1, 16)" executes
 * only lanes 0-15, so on a SIMD32 sub-group the upper half of the lanes does
 * nothing at all.  IGC emits these builtins at the width the kernel was
 * actually compiled for.  See the same note on ishmemi_uc_load in intrinsic.h.
 *
 * Implementation: loads 32 bits (d32) and returns lower 16 bits.  CQE fields
 * we read are always at 4-byte aligned offsets within 64-byte CQEs, so the
 * d32 load is alignment-safe.
 */
/* Compiler-only barrier.  The builtins below are ordinary calls, so unlike the
 * __volatile__ asm they replaced they do not by themselves stop the optimizer
 * from hoisting a load out of a poll loop — several callers here spin on a
 * value another agent writes, and a hoisted load spins forever.  The empty asm
 * names no execution size, so it is safe at any SIMD width. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_compiler_barrier()
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    __asm__ __volatile__("" : : : "memory");
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline uint16_t ishmemi_ibgda_uc_load16(const volatile void *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    const uint32_t *addr = const_cast<const uint32_t *>((const volatile uint32_t *) ptr);
    ishmemi_ibgda_compiler_barrier();
    return static_cast<uint16_t>(__builtin_IB_lsc_load_global_uint(addr, 0, LSC_LDCC_L1UC_L3UC));
#else
    return *(const volatile uint16_t *) ptr;
#endif
}

/* Kept as a distinct entry point for the CQ polling spin loops, which read one
 * uniform address from every lane.  It is now the same lane-correct load as
 * ishmemi_ibgda_uc_load16: the previous SIMD1 form avoided redundant reads but
 * left every lane except lane 0 holding an undefined value. */
ISHMEM_DEVICE_ATTRIBUTES inline uint16_t ishmemi_ibgda_uc_load16_scalar(const volatile void *ptr)
{
    return ishmemi_ibgda_uc_load16(ptr);
}

/* Uncacheable (UC) 32-bit load from VRAM — bypasses GPU L1/L2/L3 caches.
 * Uses the IGC LSC builtins for guaranteed uncached, lane-correct semantics. */
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_uc_load32(const volatile void *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    const uint32_t *addr = const_cast<const uint32_t *>((const volatile uint32_t *) ptr);
    ishmemi_ibgda_compiler_barrier();
    return __builtin_IB_lsc_load_global_uint(addr, 0, LSC_LDCC_L1UC_L3UC);
#else
    return *(const volatile uint32_t *) ptr;
#endif
}

/* 32-bit load that skips L1 (not coherent between Xe-cores) but reads L3, where device-scope
 * atomics on this memory are performed (our understanding of CRI; not confirmed): sees other
 * work-items' atomic updates without the read-modify-write that sycl::atomic_ref::load()
 * compiles to on CRI.  For polling (see ishmemi_ibgda_device_publish_ready). */
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_l3_load32(const volatile void *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    const uint32_t *addr = const_cast<const uint32_t *>((const volatile uint32_t *) ptr);
    ishmemi_ibgda_compiler_barrier();
    return __builtin_IB_lsc_load_global_uint(addr, 0, LSC_LDCC_L1UC_L3C);
#else
    return *(const volatile uint32_t *) ptr;
#endif
}

/* Uncacheable (UC) 64-bit load from VRAM — bypasses GPU L1/L2/L3 caches.
 * Used to read NIC-written atomic results from ibuf and WQE ctrl segments.
 * Uses the IGC LSC builtins for guaranteed uncached, lane-correct semantics. */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t ishmemi_ibgda_uc_load64(const volatile void *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    const uint64_t *addr = const_cast<const uint64_t *>((const volatile uint64_t *) ptr);
    ishmemi_ibgda_compiler_barrier();
    return __builtin_IB_lsc_load_global_ulong(addr, 0, LSC_LDCC_L1UC_L3UC);
#else
    return *(const volatile uint64_t *) ptr;
#endif
}

/* 64-bit form of ishmemi_ibgda_l3_load32 (aligned 8-byte load, read whole) */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t ishmemi_ibgda_l3_load64(const volatile void *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    const uint64_t *addr = const_cast<const uint64_t *>((const volatile uint64_t *) ptr);
    ishmemi_ibgda_compiler_barrier();
    return __builtin_IB_lsc_load_global_ulong(addr, 0, LSC_LDCC_L1UC_L3C);
#else
    return *(const volatile uint64_t *) ptr;
#endif
}

/*
 * Uncacheable (UC) 32-bit store to VRAM — bypasses GPU L1/L2/L3 caches.
 * Used to write WQE data directly to LMEM so that NIC PCIe DMA reads see the
 * data immediately without requiring an L3 flush.
 *
 * Without UC store, GPU writes go through L3 (WB) and the NIC may DMA-read
 * stale zeros from LMEM before L3 writeback completes, causing device_quiet()
 * to spin for MAX_QUIET_ITERS (~600ms timeout).
 *
 * Uses the IGC LSC store builtin for guaranteed uncached semantics at the ISA
 * level, consistent with the UC load implementation.
 *
 * The builtin, not inline VISA asm: asm must name an execution size, and the
 * "(M1, 16)" this used to carry executes lanes 0-15 only.  Every lane of a
 * SIMD32 sub-group builds its own WQE here, so the upper 16 lanes stored
 * nothing — they left WQE fields (including the control word) unwritten in the
 * send queue, and the NIC then consumed malformed WQEs and put the QP into an
 * error state.  IGC emits this builtin at the kernel's actual SIMD width.
 */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_uc_store32(volatile void *ptr, uint32_t val)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    uint32_t *addr = const_cast<uint32_t *>((volatile uint32_t *) ptr);
    __builtin_IB_lsc_store_global_uint(addr, 0, val, LSC_STCC_L1UC_L3UC);
#else
    *(volatile uint32_t *) ptr = val;
#endif
}

/* Per-QP GET tracking for the PCIe flush (ishmemi_ibgda_device_pcie_flush), at the end of the QP
 * control block: get_head[slot] is the 64-bit SQ index past the last GET WQE posted on the QP,
 * get_tail[slot] the index up to which a flush covers its completed WQEs.  A quiet flushes when
 * get_tail is behind get_head, then raises get_tail to what had completed; neither is ever
 * lowered.  A single flag cleared by a quiet could cancel the flush that another work-item's GET
 * still needs, once a quiet waits only for published WQEs (I8).  64-bit, from the 64-bit claim:
 * the two move only at a GET and at a flushing quiet, so between them any number of other WQEs
 * can pass, and a 32-bit comparison would reverse after 2^31 of them. */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t *ishmemi_ibgda_device_get_head_ptr(
    const ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
    const uint32_t slots = ctx->n_pes * ctx->num_qps_per_pe;
    return reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base +
                                        ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET(slots, ctx->n_pes)) +
           slot;
}

ISHMEM_DEVICE_ATTRIBUTES inline uint64_t *ishmemi_ibgda_device_get_tail_ptr(
    const ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
    return ishmemi_ibgda_device_get_head_ptr(ctx, slot) + ctx->n_pes * ctx->num_qps_per_pe;
}

/* Raise the 64-bit counter at p to target, never lowering it.  Relaxed: get_head and get_tail
 * only decide whether a quiet flushes; the GET's owner sees its own raise in program order, and a
 * release CAS here cost a GET 1.4 us at doorbell batch 16 (likely waiting for the WQE stores to
 * drain). */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_raise64(uint64_t *p, uint64_t target)
{
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ref(*p);
    uint64_t cur = ishmemi_ibgda_l3_load64(p);
    while (cur < target) {
        if (ref.compare_exchange_weak(cur, target, sycl::memory_order::relaxed,
                                      sycl::memory_order::relaxed))
            break;
    }
}

/* Whether a GET posted on slot may not be flushed yet */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_get_unflushed(
    const ishmemi_ibgda_device_context_t *ctx, uint32_t slot)
{
    return ctx->qp_ctrl_base != 0 &&
           ishmemi_ibgda_l3_load64(ishmemi_ibgda_device_get_tail_ptr(ctx, slot)) <
               ishmemi_ibgda_l3_load64(ishmemi_ibgda_device_get_head_ptr(ctx, slot));
}

/* A GET WQE ending at end (its 64-bit claim + 1) was posted on slot */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_note_get(
    const ishmemi_ibgda_device_context_t *ctx, uint32_t slot, uint64_t end)
{
    if (ctx->qp_ctrl_base != 0)
        ishmemi_ibgda_device_raise64(ishmemi_ibgda_device_get_head_ptr(ctx, slot), end);
}

ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_uc_store_wqe_raddr_seg(volatile uint32_t *wqe,
                                                                          uint32_t raddr_hi,
                                                                          uint32_t raddr_lo,
                                                                          uint32_t rkey_be)
{
    ishmemi_ibgda_uc_store32(&wqe[4], ishmemi_ibgda_htobe32(raddr_hi));
    ishmemi_ibgda_uc_store32(&wqe[5], ishmemi_ibgda_htobe32(raddr_lo));
    ishmemi_ibgda_uc_store32(&wqe[6], rkey_be);
    ishmemi_ibgda_uc_store32(&wqe[7], 0);
}

ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_uc_store_wqe_inline_u64(volatile uint32_t *wqe,
                                                                           uint32_t byte_count,
                                                                           uint64_t value)
{
    ishmemi_ibgda_uc_store32(&wqe[8], ishmemi_ibgda_htobe32(0x80000000u | byte_count));
    ishmemi_ibgda_uc_store32(&wqe[9], static_cast<uint32_t>(value & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[10], static_cast<uint32_t>(value >> 32u));
    ishmemi_ibgda_uc_store32(&wqe[11], 0);
}

ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_uc_store_wqe_tail_zero(volatile uint32_t *wqe)
{
    ishmemi_ibgda_uc_store32(&wqe[12], 0);
    ishmemi_ibgda_uc_store32(&wqe[13], 0);
    ishmemi_ibgda_uc_store32(&wqe[14], 0);
    ishmemi_ibgda_uc_store32(&wqe[15], 0);
}

/* The NIC treats the control word as the WQE's validity marker, so it must be
 * stored after every other field.  The barrier keeps the optimizer from moving
 * this store ahead of them.
 *
 * Every UC emitter makes its final wqe[0] write through here, so the invariant
 * lives in one place.  The cached-store paths keep ctrl-last too, but with plain
 * volatile stores, which the compiler already may not reorder among
 * themselves. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_uc_store_wqe_ctrl_last(volatile uint32_t *wqe,
                                                                          uint32_t wqe_ctr16,
                                                                          uint32_t nic_opcode)
{
    ishmemi_ibgda_compiler_barrier();
    ishmemi_ibgda_uc_store32(&wqe[0], ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | nic_opcode));
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_can_direct_doorbell(
    const ishmemi_ibgda_device_context_t *ctx)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx == nullptr) {
        return false;
    }

    constexpr uint32_t required_flags =
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY | ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE |
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_MLX5DV_READY | ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID |
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED |
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED;

    return (ctx->flags & required_flags) == required_flags;
#else
    (void) ctx;
    return false;
#endif
}

/*
 * UAR doorbell write helper: write 64 bits to NIC UAR MMIO.
 *
 * The UAR region is mapped via DMA-BUF (igub_vmem) into GPU VA space.
 * The xe driver typically assigns WC (Write-Combining) PAT for imported
 * MMIO DMA-BUFs.  With WC, stores bypass L1/L3 caches but may linger in
 * the GPU's internal WC buffer.
 *
 * Uses the IGC LSC store builtin to guarantee the 64-bit doorbell write
 * bypasses all GPU caches (L1/L3) at the instruction level, regardless of
 * PTE/MOCS settings.  This ensures the write propagates to the NIC BAR
 * immediately without WC coalescing.
 *
 * The store fires for every active lane, not just lane 0, which is critical
 * when caller control flow deactivates lane 0 (e.g., early return from a
 * divergent branch).  In device_quiet() all active lanes hold the same
 * (uniform) address and value, so redundant writes to the same UAR are
 * harmless — the NIC doorbell is idempotent for the same QPN+wqe_counter
 * value.  The builtin replaces inline asm whose hardcoded "(M1, 16)" would
 * skip the doorbell entirely if only lanes 16-31 of a SIMD32 sub-group were
 * active.
 */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_uc_uar_write(uintptr_t uar_addr,
                                                                       uint64_t db_val)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    uint64_t *uar_mmio = reinterpret_cast<uint64_t *>(uar_addr);
    __builtin_IB_lsc_store_global_ulong(uar_mmio, 0, db_val, LSC_STCC_L1UC_L3UC);
    /* Fence after UAR write: ensures the doorbell store drains from GPU's
     * internal write path to PCIe before any subsequent operation.
     * Without this, the NIC may not see the doorbell in time when quiet()
     * immediately starts polling the CQ. */
    // sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    (void) uar_addr;
    (void) db_val;
#endif
}

/* Ring desc's QP up to new_prod, under the QP's doorbell lock and only if that is past what was
 * rung before (commit): the doorbell record then never goes backwards (I4).  Without the lock,
 * two posts that ring with their own snapshots of ready can write it out of order, a lower value
 * after a higher one, and the NIC then loses WQEs (seen with ordered publishing).
 *
 * The lock and commit share the commit word (ISHMEMI_IBGDA_COMMIT_LOCKED).  The first CAS guesses
 * commit == new_prod - 1, true when one work-item posts and rings one WQE at a time, so without
 * contention a ring costs two atomics: take the lock, release it with commit = new_prod.  A failed
 * CAS returns the word: commit at or past new_prod means another ring covers this WQE (return);
 * locked means poll with L3 loads until it is free, then CAS: thousands of work-items retrying
 * a CAS flood the memory system (on CRI the NIC's DMA reads then time out), and a growing pause
 * between tries left a few contending work-groups idle long after the lock was free.
 *
 * Written for Intel GPU sub-groups, whose lanes run in lockstep: the lock is taken, used and
 * released in one pass of one loop, so a lane never waits after the loop for a lane still inside
 * it.
 * db_val() gives the 64-bit doorbell value; fence_between orders the doorbell-record store before
 * the UAR write, as the callers did before. */
template <typename DbVal>
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_ring_monotonic(
    const ishmemi_ibgda_qp_desc_t *desc, uint32_t new_prod, DbVal db_val, bool fence_between)
{
#ifdef __SYCL_DEVICE_ONLY__
    auto ring = [&]() {
        volatile uint32_t *snd_dbr =
            reinterpret_cast<volatile uint32_t *>(desc->nic_db_record_addr);
        ishmemi_ibgda_uc_store32(&snd_dbr[1], ishmemi_ibgda_htobe32(new_prod & 0xFFFFu));
        if (fence_between)
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        ishmemi_ibgda_device_uc_uar_write(desc->nic_uar_addr, db_val());
    };
    /* Every QP set up for direct doorbells has a commit word */
    if (desc->nic_wq_commit_addr == 0) {
        ring();
        return;
    }
    uint64_t *word = reinterpret_cast<uint64_t *>(desc->nic_wq_commit_addr);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        word_ref(*word);
    uint64_t expected = static_cast<uint32_t>(new_prod - 1u);
    bool done = false;
    while (!done) {
        if (expected & ISHMEMI_IBGDA_COMMIT_LOCKED) {
            /* Locked when last seen: look again with an L3 load, and CAS only once it is free.
             * One look per pass, not a wait loop: the holder may be a lane of this sub-group
             * that releases later in the same pass. */
            const uint64_t hi =
                ishmemi_ibgda_l3_load32(reinterpret_cast<const volatile uint32_t *>(word) + 1);
            const uint64_t lo =
                ishmemi_ibgda_l3_load32(reinterpret_cast<const volatile uint32_t *>(word));
            expected = lo | (hi << 32);
            if (!ishmemi_ibgda_device_seq_gt(new_prod, static_cast<uint32_t>(lo)))
                done = true; /* covered: another ring reached new_prod */
            continue;
        }
        if (word_ref.compare_exchange_strong(expected, expected | ISHMEMI_IBGDA_COMMIT_LOCKED,
                                             sycl::memory_order::acquire,
                                             sycl::memory_order::relaxed)) {
            ring();
            /* Release with commit = new_prod; only lock holders raise commit past what has
             * completed, so new_prod is the maximum unless a completion raise got there first */
            uint64_t held = expected | ISHMEMI_IBGDA_COMMIT_LOCKED;
            while (!word_ref.compare_exchange_strong(
                held,
                ishmemi_ibgda_device_seq_gt(new_prod, static_cast<uint32_t>(held))
                    ? static_cast<uint64_t>(new_prod)
                    : (held & 0xFFFFFFFFull),
                sycl::memory_order::release, sycl::memory_order::relaxed)) {
            }
            done = true;
        } else if (!ishmemi_ibgda_device_seq_gt(new_prod, static_cast<uint32_t>(expected))) {
            done = true; /* covered: another ring reached new_prod */
        }
        /* else: the CAS returned the word: locked (look again next pass) or free with commit
         * below new_prod (CAS again with that value) */
    }
#else
    (void) desc;
    (void) new_prod;
    (void) db_val;
    (void) fence_between;
#endif
}

/* VRAM-desc overload: reads db_record and uar from VRAM instead of host USM */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_ring_doorbell(
    const ishmemi_ibgda_qp_desc_t *desc, volatile uint32_t *wqe, uint32_t new_prod)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_ring_monotonic(
        desc, new_prod,
        [&]() { return ishmemi_ibgda_uc_load64(reinterpret_cast<const volatile void *>(wqe)); },
        false);
#else
    (void) desc;
    (void) wqe;
    (void) new_prod;
#endif
}

/* Compose the 64-bit BlueFlame doorbell value from the WQE ctrl segment. */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t ishmemi_ibgda_device_make_db_val(uint32_t wqe_ctr16,
                                                                          uint32_t nic_opcode,
                                                                          uint32_t sq_num,
                                                                          uint32_t ds)
{
    uint32_t dw0 = ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | nic_opcode);
    uint32_t dw1 = ishmemi_ibgda_htobe32(((sq_num & 0xFFFFFFu) << 8u) | ds);
    return static_cast<uint64_t>(dw0) | (static_cast<uint64_t>(dw1) << 32u);
}

/* VRAM-desc overload for ring_doorbell_val */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_ring_doorbell_val(
    const ishmemi_ibgda_qp_desc_t *desc, uint64_t db_val, uint32_t new_prod)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_ring_monotonic(desc, new_prod, [&]() { return db_val; }, true);
#else
    (void) desc;
    (void) db_val;
    (void) new_prod;
#endif
}

/* Defined below; pcie_flush rings through it (only the written prefix), and posts call it while
 * they wait for commit or for a free SQ slot (see ishmemi_ibgda_device_wait_commit and
 * ishmemi_ibgda_device_wait_sq_slot). */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_fence_ready_wqes(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx);

/* SQ backpressure: wait until the NIC has completed WQE index target (16-bit), the previous
 * occupant of the SQ slot the caller is about to overwrite.  That WQE may never be rung by its
 * poster (an NBI post with ISHMEM_IBGDA_DB_BATCH_SIZE 0 or > 1, or ready stalled below it), and
 * then it never completes; so after ISHMEMI_IBGDA_WAIT_RING_SPINS spins ring the QP's written
 * WQEs here.  The caller has not written its own WQE yet, so the scan stops before it.
 * desc must be peer_ctx's QP descriptor. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_wait_sq_slot(
    const ishmemi_ibgda_qp_desc_t *desc, uint16_t target, ishmemi_ibgda_device_context_t *ctx,
    ishmemi_ibgda_peer_context_t *peer_ctx)
{
    const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
    uint32_t spins = 0;
    while (true) {
        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
        if (static_cast<int16_t>(completed - target) >= 0) break;
        if (++spins >= ISHMEMI_IBGDA_WAIT_RING_SPINS) {
            ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
            spins = 0;
        }
    }
}

/* Called once the SQ backpressure check has confirmed that the NIC completed WQE idx - num_wqebb
 * (the previous occupant of idx's slot), so every earlier WQE on this in-order QP is complete,
 * and therefore was rung, too.  Once every num_wqebb / 2 posts, raise done and commit to
 * idx - num_wqebb + 1.  Otherwise only quiet and blocking posts move done, and not every ring
 * moves commit (put_nbi_batch's does not, to keep an atomic off its ring), so a long run of NBI
 * posts without a quiet would let them fall 2^31 behind claimed, where the 32-bit comparisons
 * reverse.  With this both stay within about 1.5 SQ depths of claimed, at two CAS per
 * num_wqebb / 2 posts. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_refresh_done(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t idx,
    uint32_t num_wqebb)
{
    if ((idx & ((num_wqebb >> 1) - 1u)) != 0u) return;
    const uint32_t completed = idx - num_wqebb + 1u;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    ishmemi_ibgda_device_advance_done_pi(ctx, slot, completed);
    ishmemi_ibgda_device_raise_commit(ishmemi_ibgda_device_qp_desc(ctx, slot)->nic_wq_commit_addr,
                                      completed);
}

/*
 * PCIe posted-write flush via MLX5 DUMP WQE (opcode 0x23).
 *
 * Problem: When the NIC writes data to GPU VRAM via PCIe DMA (e.g., incoming
 * RDMA WRITE payload, CQE), the data may still be in PCIe switch/root-complex
 * buffers and not yet committed to GPU VRAM.  CQ completion only means the NIC
 * finished sending, not that data is visible to GPU EUs.
 *
 * Solution: Post a DUMP WQE that causes the NIC to issue a PCIe READ from GPU
 * VRAM.  PCIe Transaction Ordering rules guarantee that a Read Completion from
 * an endpoint is only returned after all prior Posted Writes to that endpoint
 * have been committed.  When the DUMP CQE arrives, all prior NIC→VRAM DMA
 * writes are guaranteed visible to GPU loads (including UC loads).
 *
 * This replaces the non-deterministic busy-loop workaround with a hardware-
 * guaranteed PCIe ordering barrier.
 *
 * peer_ctx: any QP with valid SQ, CQ, and lkey (used to post the DUMP WQE).
 * Returns true if flush completed, false on error/timeout.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_pcie_flush(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    if (desc->nic_wq_base_addr == 0 || desc->nic_db_record_addr == 0 || desc->nic_uar_addr == 0 ||
        desc->nic_wq_slots == 0 || desc->nic_cq_buf == 0) {
        return false;
    }

    /* Step 1: Claim SQ slot */
    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);
    const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* CQ backpressure: wait for NIC to consume prior occupant of this SQ slot */
    if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    /* Step 2: Build DUMP WQE (MLX5 opcode 0x23). */
    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    constexpr uint32_t MLX5_OPCODE_DUMP = 0x23u;
    constexpr uint32_t ds = 2u;
    uint32_t wqe_ctr16 = wqe_idx & 0xFFFFu;

    /* Ctrl segment */
    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
    ishmemi_ibgda_uc_store32(&wqe[3], 0);

    /* Data segment: read 1 byte from symmetric heap base */
    uintptr_t laddr = ctx->heap_base;
    uint32_t la_lo = static_cast<uint32_t>(laddr & 0xFFFFFFFFu);
    uint32_t la_hi = static_cast<uint32_t>(laddr >> 32u);

    ishmemi_ibgda_uc_store32(&wqe[4], ishmemi_ibgda_htobe32(1u));
    ishmemi_ibgda_uc_store32(&wqe[5], desc->lkey_be);
    ishmemi_ibgda_uc_store32(&wqe[6], ishmemi_ibgda_htobe32(la_hi));
    ishmemi_ibgda_uc_store32(&wqe[7], ishmemi_ibgda_htobe32(la_lo));

    /* Pad remaining 32B */
    ishmemi_ibgda_uc_store32(&wqe[8], 0);
    ishmemi_ibgda_uc_store32(&wqe[9], 0);
    ishmemi_ibgda_uc_store32(&wqe[10], 0);
    ishmemi_ibgda_uc_store32(&wqe[11], 0);
    ishmemi_ibgda_uc_store32(&wqe[12], 0);
    ishmemi_ibgda_uc_store32(&wqe[13], 0);
    ishmemi_ibgda_uc_store32(&wqe[14], 0);
    ishmemi_ibgda_uc_store32(&wqe[15], 0);

    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, MLX5_OPCODE_DUMP);

    /* Step 4: Publish the DUMP slot in ready, in slot order: this waits until
     * every earlier slot is written, so ringing to wqe_idx + 1 rings only written WQEs.  Then
     * raise commit.  This wait has no bound on purpose: giving up would leave the DUMP slot
     * unpublished, and then every later post on the QP waits for it forever.  An earlier slot that
     * is never published is a bug in its poster. */
    if (desc->nic_wq_ready_addr != 0) {
        ishmemi_ibgda_device_publish_ready(reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr),
                                           wqe_idx, 1u);
    }
    ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);

    /* Step 5: Poll CQ until DUMP WQE completes (bounded: returns false after MAX_FLUSH_ITERS) */
    constexpr uint32_t MAX_FLUSH_ITERS = 10000000u;
    const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
    uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);

    uint32_t iters = 0;
    while (true) {
        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
        if (static_cast<int16_t>(completed - target_wc) >= 0) break;
        if (++iters >= MAX_FLUSH_ITERS) return false;
    }

    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    return false;
#endif
}

/* End of a quiet over slots [first, first + n): if a GET posted on one of them may not be flushed
 * yet, flush once through the QP flush_peer() returns and record it.  A flush covers the WQEs
 * that completed before it was posted, so each slot's get_tail is raised to its done index read
 * before the flush.  The caller's own GETs are published, so the quiet waited for them or done
 * already covers them.  flush_peer() is called only when a flush is needed: finding a QP reads
 * the host-USM peer contexts.  A failed flush is not recorded, so the next quiet tries again. */
template <typename FlushPeer>
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_flush_gets(
    ishmemi_ibgda_device_context_t *ctx, uint32_t first, uint32_t n, FlushPeer flush_peer)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx->qp_ctrl_base == 0) return;
    const uint32_t *done = reinterpret_cast<uint32_t *>(
        reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base) + (ctx->n_pes * ctx->num_qps_per_pe));
    constexpr uint32_t CHUNK = 64u;
    uint64_t bound[CHUNK];
    bool need[CHUNK];
    for (uint32_t base = 0; base < n; base += CHUNK) {
        const uint32_t m = (n - base < CHUNK) ? (n - base) : CHUNK;
        bool any = false;
        for (uint32_t i = 0; i < m; i++) {
            const uint32_t slot = first + base + i;
            need[i] = ishmemi_ibgda_device_get_unflushed(ctx, slot);
            if (need[i]) {
                /* done in 64 bits: it never lags claimed by 2^32.  done first, so the claimed read
                 * after it is at least as far */
                const uint32_t done32 = ishmemi_ibgda_l3_load32(&done[slot]);
                const uint64_t claimed =
                    ishmemi_ibgda_l3_load64(ishmemi_ibgda_device_claimed_ptr(ctx, slot));
                bound[i] = claimed - static_cast<uint32_t>(static_cast<uint32_t>(claimed) - done32);
                any = true;
            }
        }
        if (!any) continue;
        ishmemi_ibgda_peer_context_t *peer = flush_peer();
        if (peer == nullptr || !ishmemi_ibgda_device_pcie_flush(ctx, peer)) return;
        for (uint32_t i = 0; i < m; i++)
            if (need[i])
                ishmemi_ibgda_device_raise64(
                    ishmemi_ibgda_device_get_tail_ptr(ctx, first + base + i), bound[i]);
    }
#else
    (void) ctx;
    (void) first;
    (void) n;
    (void) flush_peer;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_rdma_wqe(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t opcode,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Resolve VRAM-resident descriptor to avoid PCIe reads of host-USM peer_ctx */
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    /* Minimal guard */
    if (desc->nic_wq_base_addr == 0 || desc->nic_db_record_addr == 0 || desc->nic_uar_addr == 0 ||
        desc->nic_wq_slots == 0) {
        return false;
    }

    /* Step 1: Atomically claim SQ slot (counter in VRAM via qp_ctrl_base). */
    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);
    const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* GPU-side CQ backpressure: wait for NIC to consume prior occupant. */
    if (ctx->vram_cq && desc->nic_cq_buf != 0 && ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
        const uint16_t target = static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu);

        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
        int16_t diff = static_cast<int16_t>(completed - target);
        if (diff < 0) {
            uint32_t flush_pi = 0;
            if (desc->nic_wq_ready_addr != 0) {
                flush_pi = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                            sycl::memory_scope::device,
                                            sycl::access::address_space::global_space>(
                               *reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr))
                               .load(sycl::memory_order::acquire);
            }
            /* Ring only the published prefix: past ready, slots may be claimed but unwritten
             * (the poster of an earlier slot may still be writing it).  Before the first publish
             * there is nothing to ring. */
            if (!ishmemi_ibgda_device_sq_initial(ctx, flush_pi, claim)) {
                const volatile void *old_wqe = reinterpret_cast<const volatile void *>(
                    desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));
                ishmemi_ibgda_device_ring_monotonic(
                    desc, flush_pi, [&]() { return ishmemi_ibgda_uc_load64(old_wqe); }, true);
            }

            /* The ring above covers only [0, ready); keep ringing written WQEs while waiting */
            ishmemi_ibgda_device_wait_sq_slot(desc, target, ctx, peer_ctx);
        }
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    /* Step 2: Build mlx5 WQE — all metadata from VRAM desc (no PCIe read) */
    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    const uint32_t nic_opcode = (opcode == ISHMEMI_IBGDA_WQE_OP_PUT) ? 0x8u : 0x10u;
    constexpr uint32_t ds = 3u;

    uint64_t raddr =
        desc->remote_vaddr + (reinterpret_cast<uintptr_t>(remote_addr) - ctx->heap_base);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
    uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

    uint32_t la_lo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) & 0xFFFFFFFFu);
    uint32_t la_hi = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) >> 32u);

    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);
    if (nic_opcode == 0x10u) {
        /* GET → UC stores for NIC descriptor visibility */
        ishmemi_ibgda_uc_store32(&wqe[1],
                                 ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
        ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
        ishmemi_ibgda_uc_store32(&wqe[3], 0);
        ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);
        ishmemi_ibgda_uc_store32(&wqe[8], ishmemi_ibgda_htobe32(static_cast<uint32_t>(nbytes)));
        ishmemi_ibgda_uc_store32(&wqe[9], desc->lkey_be);
        ishmemi_ibgda_uc_store32(&wqe[10], ishmemi_ibgda_htobe32(la_hi));
        ishmemi_ibgda_uc_store32(&wqe[11], ishmemi_ibgda_htobe32(la_lo));
        ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);
        ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);
    } else {
        /* PUT → cached volatile stores for throughput */
        wqe[1] = ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds);
        wqe[2] = ishmemi_ibgda_htobe32(0x08u);
        wqe[3] = 0;
        wqe[4] = ishmemi_ibgda_htobe32(raddr_hi);
        wqe[5] = ishmemi_ibgda_htobe32(raddr_lo);
        wqe[6] = desc->rkey_be;
        wqe[7] = 0;
        wqe[8] = ishmemi_ibgda_htobe32(static_cast<uint32_t>(nbytes));
        wqe[9] = desc->lkey_be;
        wqe[10] = ishmemi_ibgda_htobe32(la_hi);
        wqe[11] = ishmemi_ibgda_htobe32(la_lo);
        wqe[12] = 0;
        wqe[13] = 0;
        wqe[14] = 0;
        wqe[15] = 0;
        wqe[0] = ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | nic_opcode);
        /* Flush the cached WQE stores, and the caller's earlier stores to the source, to VRAM
         * before ready covers this slot: any work-item may ring a doorbell up to ready, and its
         * own fence does not publish these stores.  Otherwise the NIC can read the slot's
         * previous WQE and run it instead, or read old source data. */
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    }

    /* A GET's data needs a PCIe flush at the quiet (ishmemi_ibgda_device_flush_gets) */
    if (nic_opcode == 0x10u) ishmemi_ibgda_device_note_get(ctx, slot, claim + 1u);

    /* Advance ready producer index (contiguous prefix protocol). */
    if (desc->nic_wq_ready_addr != 0) {
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
    }

    /* Step 3: Conditional inline doorbell (pipeline optimization). */
    {
        const uint32_t batch = ctx->db_batch_size;
        if (batch > 0u && (wqe_idx & (batch - 1u)) == (batch - 1u) &&
            desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            uint32_t ready_pi =
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*ready_ptr)
                    .load(sycl::memory_order::acquire);

            uint32_t last_db = 0;
            if (desc->nic_wq_commit_addr != 0) {
                auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
                last_db = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                           sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>(*commit_ptr)
                              .load(sycl::memory_order::acquire);
            }

            if (ishmemi_ibgda_device_seq_gt(ready_pi, last_db)) {
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                const volatile void *last_wqe = reinterpret_cast<const volatile void *>(
                    desc->nic_wq_base_addr +
                    (static_cast<size_t>((ready_pi - 1u) & (num_wqebb - 1u)) << 6));
                ishmemi_ibgda_device_ring_monotonic(
                    desc, ready_pi, [&]() { return ishmemi_ibgda_uc_load64(last_wqe); }, false);
            }
        }
    }

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

/* Run a blocking ordered-commit post one lane at a time.  Each post spins until every
 * earlier WQE on its QP is committed; lanes of one sub-group run in lockstep, so a lane
 * holding an earlier WQE could not commit while its siblings spin with it. */
template <typename Fn>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_by_lane(Fn post)
{
#ifdef __SYCL_DEVICE_ONLY__
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const uint32_t n_lanes = static_cast<uint32_t>(sg.get_local_linear_range());
    const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
    bool posted = false;
    for (uint32_t l = 0; l < n_lanes; ++l) {
        if (l == lane) posted = post();
    }
    return posted;
#else
    return post();
#endif
}

/* Wait until commit reaches slot idx and return it.  An earlier WQE on the QP may never be
 * rung by its poster (an NBI post with ISHMEM_IBGDA_DB_BATCH_SIZE 0 or > 1), and then commit
 * would not move; so after ISHMEMI_IBGDA_WAIT_RING_SPINS spins ring the QP's written WQEs
 * here, which raises commit.  Spinning first keeps SQ scans out of the common case, where
 * the earlier posts ring soon. */
template <typename CommitRef>
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_device_wait_commit(
    CommitRef &commit_ref, uint32_t idx, ishmemi_ibgda_device_context_t *ctx,
    ishmemi_ibgda_peer_context_t *peer_ctx)
{
    uint32_t cur;
    uint32_t spins = 0;
    while (ishmemi_ibgda_device_seq_lt(cur = commit_ref.load(sycl::memory_order::acquire), idx)) {
        if (++spins >= ISHMEMI_IBGDA_WAIT_RING_SPINS) {
            ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
            spins = 0;
        }
    }
    return cur;
}

/*
 * Blocking variant of emit_direct_wqe_skeleton: posts WQE via doorbell, then
 * polls the collapsed CQ until THIS specific WQE completes.
 * Used by blocking PUT/GET (ishmem_put / ishmem_get) which must guarantee
 * data visibility on return.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_wqe_blocking_one(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t opcode,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    if (desc->nic_wq_base_addr == 0 || desc->nic_db_record_addr == 0 || desc->nic_uar_addr == 0 ||
        desc->nic_wq_slots == 0) {
        return false;
    }
    if (!ctx->vram_cq || desc->nic_cq_buf == 0) {
        return false;
    }

    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);
    const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    /* Flush the caller's stores to the source buffer before this WQE can be rung: a fence or
     * quiet elsewhere rings past it as soon as it sees the ctrl word (or ready covers it), and
     * its own fence does not publish these stores, so the NIC could read old data. */
    if (opcode == ISHMEMI_IBGDA_WQE_OP_PUT)
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    const uint32_t nic_opcode = (opcode == ISHMEMI_IBGDA_WQE_OP_PUT) ? 0x8u : 0x10u;
    constexpr uint32_t ds = 3u;
    uint64_t raddr =
        desc->remote_vaddr + (reinterpret_cast<uintptr_t>(remote_addr) - ctx->heap_base);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
    uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);
    uint32_t la_lo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) & 0xFFFFFFFFu);
    uint32_t la_hi = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) >> 32u);
    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);

    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
    ishmemi_ibgda_uc_store32(&wqe[3], 0);
    ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);
    ishmemi_ibgda_uc_store32(&wqe[8], ishmemi_ibgda_htobe32(static_cast<uint32_t>(nbytes)));
    ishmemi_ibgda_uc_store32(&wqe[9], desc->lkey_be);
    ishmemi_ibgda_uc_store32(&wqe[10], ishmemi_ibgda_htobe32(la_hi));
    ishmemi_ibgda_uc_store32(&wqe[11], ishmemi_ibgda_htobe32(la_lo));
    ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);
    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);

    if (desc->nic_wq_ready_addr != 0) {
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
    }

    {
        bool need_doorbell = true;
        if (desc->nic_wq_commit_addr != 0) {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            uint32_t cur = ishmemi_ibgda_device_wait_commit(commit_ref, wqe_idx, ctx, peer_ctx);
            need_doorbell = (cur == wqe_idx);
        }
        if (need_doorbell) {
            ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
        }
    }

    const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
    uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);
    while (true) {
        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
        int16_t diff = static_cast<int16_t>(completed - target_wc);
        if (diff >= 0) break;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    ishmemi_ibgda_device_advance_done_pi(ctx, slot, wqe_idx + 1u);

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_wqe_blocking(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t opcode,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
    return ishmemi_ibgda_device_post_by_lane([&]() {
        return ishmemi_ibgda_device_emit_direct_wqe_blocking_one(ctx, peer_ctx, opcode, local_addr,
                                                                 remote_addr, nbytes, pe);
    });
}

/*
 * Chunked blocking PUT: split a large RDMA WRITE into multiple WQEs and poll
 * the last completion on every QP used.  This preserves blocking PUT completion
 * while allowing enough outstanding work to fill the NIC pipeline.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_put_blocking_chunked_one(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t base_slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *base_desc = ishmemi_ibgda_device_qp_desc(ctx, base_slot);
    if (base_desc->nic_wq_base_addr == 0 || base_desc->nic_db_record_addr == 0 ||
        base_desc->nic_uar_addr == 0 || base_desc->nic_wq_slots == 0) {
        return false;
    }
    if (!ctx->vram_cq || base_desc->nic_cq_buf == 0) {
        return false;
    }

    constexpr size_t chunk_size = ISHMEMI_IBGDA_BLOCKING_PUT_CHUNK_SIZE;
    constexpr uint32_t max_qps_per_pe = ISHMEMI_IBGDA_MAX_CHUNK_QPS;
    uint32_t qps = ctx->num_qps_per_pe;
    if (qps == 0) qps = 1;
    if (qps > max_qps_per_pe) qps = max_qps_per_pe;

    uint32_t last_wqe_idx[max_qps_per_pe] = {};
    uint32_t used_qp[max_qps_per_pe] = {};
    uint32_t chunk_slot[max_qps_per_pe] = {};

    /* Flush the caller's stores to the source buffer before any chunk WQE can be rung (see
     * emit_direct_wqe_blocking_one); once covers all chunks. */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    size_t offset = 0;
    uint32_t chunk_idx = 0;
    while (offset < nbytes) {
        size_t this_chunk = nbytes - offset;
        if (this_chunk > chunk_size) this_chunk = chunk_size;

        uint32_t qpi = (qps > 1) ? (chunk_idx % qps) : 0u;
        ishmemi_ibgda_peer_context_t *chunk_peer =
            (qps > 1) ? ishmemi_ibgda_device_peer_context_qp(ctx, pe, qpi) : peer_ctx;
        if (chunk_peer == nullptr) return false;
        uint32_t cslot = static_cast<uint32_t>(chunk_peer - ctx->peers);
        chunk_slot[qpi] = cslot;
        const ishmemi_ibgda_qp_desc_t *cdesc = ishmemi_ibgda_device_qp_desc(ctx, cslot);
        if (cdesc->nic_wq_base_addr == 0 || cdesc->nic_db_record_addr == 0 ||
            cdesc->nic_uar_addr == 0 || cdesc->nic_wq_slots == 0 || cdesc->nic_cq_buf == 0) {
            return false;
        }

        auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, cslot);
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_nic_cnt(*nic_wqe_cnt_ptr);
        const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
        uint32_t wqe_idx = static_cast<uint32_t>(claim);
        last_wqe_idx[qpi] = wqe_idx;
        used_qp[qpi] = 1u;

        const uint32_t num_wqebb = cdesc->nic_wq_slots;
        if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
            ishmemi_ibgda_device_wait_sq_slot(
                cdesc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, chunk_peer);
            ishmemi_ibgda_device_refresh_done(ctx, chunk_peer, wqe_idx, num_wqebb);
        }

        volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
            cdesc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

        constexpr uint32_t nic_opcode = 0x8u; /* RDMA WRITE */
        constexpr uint32_t ds = 3u;
        uint64_t raddr = cdesc->remote_vaddr +
                         (reinterpret_cast<uintptr_t>(remote_addr) + offset - ctx->heap_base);
        uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
        uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

        uint64_t la = reinterpret_cast<uintptr_t>(local_addr) + offset;
        uint32_t la_lo = static_cast<uint32_t>(la & 0xFFFFFFFFu);
        uint32_t la_hi = static_cast<uint32_t>(la >> 32u);
        uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);

        ishmemi_ibgda_uc_store32(&wqe[1],
                                 ishmemi_ibgda_htobe32(((cdesc->sq_num & 0xFFFFFFu) << 8u) | ds));
        ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
        ishmemi_ibgda_uc_store32(&wqe[3], 0);

        ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, cdesc->rkey_be);

        ishmemi_ibgda_uc_store32(&wqe[8], ishmemi_ibgda_htobe32(static_cast<uint32_t>(this_chunk)));
        ishmemi_ibgda_uc_store32(&wqe[9], cdesc->lkey_be);
        ishmemi_ibgda_uc_store32(&wqe[10], ishmemi_ibgda_htobe32(la_hi));
        ishmemi_ibgda_uc_store32(&wqe[11], ishmemi_ibgda_htobe32(la_lo));
        ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);
        ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);

        /* Publish this slot in ready, in slot order */
        if (cdesc->nic_wq_ready_addr != 0) {
            ishmemi_ibgda_device_publish_ready(
                reinterpret_cast<uint32_t *>(cdesc->nic_wq_ready_addr), wqe_idx, 1u);
        }

        {
            bool need_doorbell = true;
            if (cdesc->nic_wq_commit_addr != 0) {
                auto *commit_ptr = reinterpret_cast<uint32_t *>(cdesc->nic_wq_commit_addr);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    commit_ref(*commit_ptr);
                uint32_t cur =
                    ishmemi_ibgda_device_wait_commit(commit_ref, wqe_idx, ctx, chunk_peer);
                need_doorbell = (cur == wqe_idx);
            }
            if (need_doorbell) {
                ishmemi_ibgda_device_ring_doorbell(cdesc, wqe, wqe_idx + 1u);
            }
        }

        offset += this_chunk;
        chunk_idx += 1u;
    }

    for (uint32_t qpi = 0; qpi < qps; qpi++) {
        if (used_qp[qpi] == 0) continue;
        const ishmemi_ibgda_qp_desc_t *cdesc = ishmemi_ibgda_device_qp_desc(ctx, chunk_slot[qpi]);
        if (cdesc->nic_cq_buf == 0) return false;

        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(cdesc->nic_cq_buf + 0x3Cu);
        uint16_t target_wc = static_cast<uint16_t>(last_wqe_idx[qpi] & 0xFFFFu);
        while (true) {
            uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
            if (static_cast<int16_t>(completed - target_wc) >= 0) break;
        }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_put_blocking_chunked(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
    return ishmemi_ibgda_device_post_by_lane([&]() {
        return ishmemi_ibgda_device_emit_direct_put_blocking_chunked_one(ctx, peer_ctx, local_addr,
                                                                         remote_addr, nbytes, pe);
    });
}

/*
 * Chunked blocking GET: split a large RDMA READ into multiple WQEs for pipeline.
 *
 * Problem: a single large RDMA READ WQE (e.g., 1MB) gives only 1 outstanding
 * READ request.  The NIC's max_rd_atomic pipeline (typically 16) is wasted,
 * capping bandwidth at ~50% link rate above 128KB.
 *
 * Solution: chunk the message into N smaller WQEs (each CHUNK_SIZE bytes).
 * Post all N WQEs through the normal commit protocol (ensuring NIC never sees
 * garbage), then poll CQ only for the LAST chunk's completion.  Because the
 * collapsed CQ wqe_counter advances in SQ order, when the last chunk reports
 * complete, all prior chunks have also completed.
 *
 * This gives N outstanding RDMA READs for a single blocking GET call,
 * achieving 80-90% link utilization on large messages even with a single QP.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_get_blocking_chunked_one(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t get_slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, get_slot);
    if (desc->nic_wq_base_addr == 0 || desc->nic_db_record_addr == 0 || desc->nic_uar_addr == 0 ||
        desc->nic_wq_slots == 0) {
        return false;
    }
    if (!ctx->vram_cq || desc->nic_cq_buf == 0) {
        return false;
    }

    const uint32_t num_wqebb = desc->nic_wq_slots;
    constexpr size_t chunk_size = ISHMEMI_IBGDA_BLOCKING_GET_CHUNK_SIZE;
    uint32_t last_wqe_idx = 0;

    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, get_slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);

    size_t offset = 0;
    while (offset < nbytes) {
        size_t this_chunk = nbytes - offset;
        if (this_chunk > chunk_size) this_chunk = chunk_size;

        /* Claim SQ slot */
        const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
        uint32_t wqe_idx = static_cast<uint32_t>(claim);
        last_wqe_idx = wqe_idx;

        /* CQ backpressure */
        if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
            ishmemi_ibgda_device_wait_sq_slot(
                desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
            ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
        }

        /* Build WQE */
        volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
            desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

        constexpr uint32_t nic_opcode = 0x10u; /* RDMA READ */
        constexpr uint32_t ds = 3u;
        uint32_t roff = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(remote_addr) + offset -
                                              ctx->heap_base);
        uint32_t rv_lo = static_cast<uint32_t>(desc->remote_vaddr & 0xFFFFFFFFu);
        uint32_t rv_hi = static_cast<uint32_t>(desc->remote_vaddr >> 32u);
        uint32_t raddr_lo = rv_lo + roff;
        uint32_t raddr_hi = rv_hi + ((raddr_lo < rv_lo) ? 1u : 0u);
        uint32_t la_full =
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) & 0xFFFFFFFFu) +
            static_cast<uint32_t>(offset);
        uint32_t la_hi = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) >> 32u) +
                         ((la_full < static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) &
                                                           0xFFFFFFFFu))
                              ? 1u
                              : 0u);
        uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);

        ishmemi_ibgda_uc_store32(&wqe[1],
                                 ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
        ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
        ishmemi_ibgda_uc_store32(&wqe[3], 0);

        ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);

        ishmemi_ibgda_uc_store32(&wqe[8], ishmemi_ibgda_htobe32(static_cast<uint32_t>(this_chunk)));
        ishmemi_ibgda_uc_store32(&wqe[9], desc->lkey_be);
        ishmemi_ibgda_uc_store32(&wqe[10], ishmemi_ibgda_htobe32(la_hi));
        ishmemi_ibgda_uc_store32(&wqe[11], ishmemi_ibgda_htobe32(la_full));
        ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);
        ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);

        /* Publish this slot in ready, in slot order */
        if (desc->nic_wq_ready_addr != 0) {
            ishmemi_ibgda_device_publish_ready(
                reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr), wqe_idx, 1u);
        }

        /* Ordered commit */
        {
            bool need_doorbell = true;
            if (desc->nic_wq_commit_addr != 0) {
                auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    commit_ref(*commit_ptr);
                uint32_t cur = ishmemi_ibgda_device_wait_commit(commit_ref, wqe_idx, ctx, peer_ctx);
                need_doorbell = (cur == wqe_idx);
            }
            if (need_doorbell) {
                ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
            }
        }

        offset += this_chunk;
    }

    /* Poll CQ until the LAST chunk completes */
    const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
    uint16_t target_wc = static_cast<uint16_t>(last_wqe_idx & 0xFFFFu);
    while (true) {
        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
        if (static_cast<int16_t>(completed - target_wc) >= 0) break;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_get_blocking_chunked(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
    return ishmemi_ibgda_device_post_by_lane([&]() {
        return ishmemi_ibgda_device_emit_direct_get_blocking_chunked_one(ctx, peer_ctx, local_addr,
                                                                         remote_addr, nbytes, pe);
    });
}

/*
 * Chunked NBI GET: split a large RDMA READ into multiple WQEs distributed
 * across QPs for maximum pipeline utilization.
 *
 * Each chunk is posted via emit_direct_wqe_skeleton (fire-and-forget with
 * doorbell batching).  When num_qps_per_pe > 1, chunks are distributed
 * round-robin across QPs, multiplying the effective pipeline depth to
 * num_qps × max_rd_atomic.
 *
 * Completion is deferred to ishmem_quiet() / ishmem_quiet_pe() as per
 * SHMEM NBI semantics.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_emit_direct_get_nbi_chunked(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    const void *local_addr, const void *remote_addr, size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    constexpr size_t chunk_size = ISHMEMI_IBGDA_NBI_GET_CHUNK_SIZE;
    size_t offset = 0;

    while (offset < nbytes) {
        size_t this_chunk = nbytes - offset;
        if (this_chunk > chunk_size) this_chunk = chunk_size;

        /* Multi-QP: distribute chunks across QPs for maximum pipeline depth */
        ishmemi_ibgda_peer_context_t *chunk_peer =
            (ctx->num_qps_per_pe > 1) ? ishmemi_ibgda_device_peer_context_rr(ctx, pe) : peer_ctx;

        const void *chunk_remote =
            reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(remote_addr) + offset);
        void *chunk_local =
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(local_addr) + offset);

        /* Every chunk must request a CQE.  quiet() detects completion by
         * comparing the collapsed CQ's wqe_counter against the last claimed SQ
         * index; when concurrent work-groups interleave chunks, that last index
         * belongs to an arbitrary chunk, so an unsignaled one would stall the
         * poll until quiet() gives up and reports the GET as incomplete. */
        if (!ishmemi_ibgda_device_emit_direct_rdma_wqe(ctx, chunk_peer, ISHMEMI_IBGDA_WQE_OP_GET,
                                                       chunk_local, chunk_remote, this_chunk, pe)) {
            return false;
        }
        offset += this_chunk;
    }

    /* Doorbell: use ready_pi (contiguous prefix of fully-written WQEs) to
     * avoid doorbelling slots that other WGs may not have finished writing.
     * When multiple WGs share a QP, the global nic_wq_cnt includes slots
     * claimed but not yet written by other WGs — doorbelling with that PI
     * causes the NIC to read partially-written WQEs (garbage).
     *
     * ready_pi is safe: it only advances when WQEs are written in sequence
     * (CAS succeeds only for contiguous prefix).  If some earlier WGs are
     * still writing, ready_pi stays at the last known good boundary.
     * quiet() will doorbell the remaining WQEs after all WGs finish. */
    if (ctx->db_batch_size == 0u) {
        const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
        const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
        if (desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            uint32_t ready_pi =
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*ready_ptr)
                    .load(sycl::memory_order::acquire);
            const uint64_t claimed64 =
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(
                    *ishmemi_ibgda_device_claimed_ptr(ctx, slot))
                    .load(sycl::memory_order::relaxed);
            if (ishmemi_ibgda_device_sq_initial(ctx, ready_pi, claimed64)) goto skip_doorbell;

            /* Only doorbell if there are new WQEs beyond what NIC has seen */
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

            const volatile void *last_wqe = reinterpret_cast<const volatile void *>(
                desc->nic_wq_base_addr +
                (static_cast<size_t>((ready_pi - 1u) & (desc->nic_wq_slots - 1u)) << 6));
            ishmemi_ibgda_device_ring_monotonic(
                desc, ready_pi, [&]() { return ishmemi_ibgda_uc_load64(last_wqe); }, false);
        }
    }
skip_doorbell:

    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * ishmemi_ibgda_device_fence_ready_wqes() — ring one QP's published WQEs
 *
 * Doorbells the published prefix (ready) when it is past commit, and raises commit.
 *
 * Returns true if IBGDA handled it (direct doorbell WQEs exist).
 * Returns false if no direct WQEs → caller should fall through to proxy fence.
 * ═══════════════════════════════════════════════════════════════════════════════ */

/* VRAM-desc overload: uses ctx + peer_ctx to resolve desc, avoids host USM reads */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_fence_ready_wqes(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    if (desc->nic_wq_base_addr == 0 || desc->nic_cq_buf == 0) return false;

    auto *sq_pi_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    const uint64_t claimed64 =
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(*sq_pi_ptr)
            .load(sycl::memory_order::acquire);
    uint32_t claimed_pi = static_cast<uint32_t>(claimed64);

    if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64)) return true;

    uint32_t committed_pi = 0;
    if (desc->nic_wq_commit_addr != 0) {
        committed_pi =
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(
                *reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr))
                .load(sycl::memory_order::acquire);
    } else {
        committed_pi = claimed_pi;
    }

    if (ishmemi_ibgda_device_seq_ge(committed_pi, claimed_pi)) return true;

    /* Ring up to ready, the written prefix: posts publish their own slots in slot order
     * (ishmemi_ibgda_device_publish_ready), so ready covers every written WQE that no post is
     * still publishing.  Slots past ready are claimed but not published yet; their posters
     * publish and ring them. */
    uint32_t target_pi = committed_pi;
    if (desc->nic_wq_ready_addr != 0) {
        uint32_t ready_pi =
            ishmemi_ibgda_l3_load32(reinterpret_cast<volatile uint32_t *>(desc->nic_wq_ready_addr));
        if (ishmemi_ibgda_device_seq_gt(ready_pi, target_pi)) target_pi = ready_pi;
    }
    const uint32_t num_wqebb = desc->nic_wq_slots;

    if (ishmemi_ibgda_device_seq_gt(target_pi, committed_pi)) {
        uint16_t target_pi16 = static_cast<uint16_t>(target_pi & 0xFFFFu);
        const volatile void *db_wqe_ptr = reinterpret_cast<const volatile void *>(
            desc->nic_wq_base_addr +
            (static_cast<size_t>((target_pi16 - 1u) & (num_wqebb - 1u)) << 6));
        /* commit records the ring; ready is not touched: only the poster of a slot publishes it */
        ishmemi_ibgda_device_ring_monotonic(
            desc, target_pi, [&]() { return ishmemi_ibgda_uc_load64(db_wqe_ptr); }, true);
    }
    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_fence()
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if (ctx->vram_cq == 0) return false;

    bool had_direct = false;
    uint32_t total_slots = ctx->n_pes * ctx->num_qps_per_pe;

    for (uint32_t slot = 0; slot < total_slots; slot++) {
        const ishmemi_ibgda_qp_desc_t *peer_ctx = ishmemi_ibgda_device_qp_desc(ctx, slot);
        if (peer_ctx->nic_wq_base_addr == 0 || peer_ctx->nic_cq_buf == 0) continue;

        auto *sq_pi_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
        const uint64_t claimed64 =
            sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*sq_pi_ptr)
                .load(sycl::memory_order::acquire);
        uint32_t claimed_pi = static_cast<uint32_t>(claimed64);

        if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64)) continue;

        /* Read commit counter for safe boundary */
        uint32_t committed_pi = 0;
        if (peer_ctx->nic_wq_commit_addr != 0) {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(peer_ctx->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            committed_pi = commit_ref.load(sycl::memory_order::acquire);
        } else {
            committed_pi = claimed_pi;
        }

        /* If all WQEs are already committed (doorbell'd), nothing to do for this QP */
        if (ishmemi_ibgda_device_seq_ge(committed_pi, claimed_pi)) {
            had_direct = true;
            continue;
        }

        /* Ring up to ready, the written prefix (see ishmemi_ibgda_device_fence_ready_wqes): slots
         * past it are claimed but not published, and their posters ring them. */
        uint32_t target_pi = committed_pi;
        if (peer_ctx->nic_wq_ready_addr != 0) {
            uint32_t ready_pi = ishmemi_ibgda_l3_load32(
                reinterpret_cast<volatile uint32_t *>(peer_ctx->nic_wq_ready_addr));
            if (ishmemi_ibgda_device_seq_gt(ready_pi, target_pi)) target_pi = ready_pi;
        }
        const uint32_t num_wqebb = peer_ctx->nic_wq_slots;

        if (ishmemi_ibgda_device_seq_gt(target_pi, committed_pi)) {
            /* Doorbell the newly-found ready WQEs */
            uint16_t target_pi16 = static_cast<uint16_t>(target_pi & 0xFFFFu);
            const volatile void *db_wqe_ptr = reinterpret_cast<const volatile void *>(
                peer_ctx->nic_wq_base_addr +
                (static_cast<size_t>((target_pi16 - 1u) & (num_wqebb - 1u)) << 6));
            /* commit records the ring; ready is not touched: only the poster of a slot publishes
             * it */
            ishmemi_ibgda_device_ring_monotonic(
                peer_ctx, target_pi, [&]() { return ishmemi_ibgda_uc_load64(db_wqe_ptr); }, true);
        }

        had_direct = true;
    }

    if (!had_direct) return false;

    /* Memory fence: ensure all prior GPU stores (WQE writes, data buffer fills)
     * are globally visible before any subsequent RDMA operations. */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    return true;
#else
    return false;
#endif
}

/* Per-QP fence: doorbell only the specified QP's pending WQEs. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_fence_qp(int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if (ctx->vram_cq == 0) return false;
    if (pe < 0) return ishmemi_ibgda_device_fence();
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return false;

    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr) return false;
    /* fence_ready_wqes() already issues its own release fence when it rings
     * a doorbell; nothing new is stored afterward, so no fence needed here. */
    return ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
#else
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_quiet()
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if (ctx->vram_cq == 0) return false;

    /* Two-pass quiet: ring ALL doorbells first, THEN poll ALL CQs.
     * This exploits NIC parallelism — with multiple QPs the NIC can process
     * WQEs from different QPs concurrently while we wait.
     *
     * Collapsed CQ (cc=1, oi=1): NIC overwrites a single CQE slot.
     * CQE offset 0x3C contains wqe_counter (big-endian uint16) = index of
     * last completed WQE. Completion: bswap16(wqe_counter) >= sq_pi - 1. */
    bool had_direct = false;
    uint32_t total_slots = ctx->n_pes * ctx->num_qps_per_pe;

    /* Local arrays for two-pass: store per-slot target_pi computed in pass 1.
     * Process large topologies in fixed-size chunks to avoid stack growth and
     * keep a non-recursive SYCL call graph. */
    constexpr uint32_t MAX_QUIET_SLOTS = 64u;
    uint16_t slot_target[MAX_QUIET_SLOTS];
    uint32_t slot_target_full[MAX_QUIET_SLOTS];
    /* Whether the slot has a target this pass.  Kept apart from slot_target_full: a 32-bit target
     * can be 0 after 2^32 posts. */
    bool slot_active[MAX_QUIET_SLOTS];

    for (uint32_t base_slot = 0; base_slot < total_slots; base_slot += MAX_QUIET_SLOTS) {
        const uint32_t chunk_slots = ((total_slots - base_slot) < MAX_QUIET_SLOTS)
                                         ? (total_slots - base_slot)
                                         : MAX_QUIET_SLOTS;

        /* ── Pass 1: Compute target_pi and ring doorbells for current chunk ── */
        for (uint32_t slot_idx = 0; slot_idx < chunk_slots; slot_idx++) {
            const uint32_t slot = base_slot + slot_idx;
            slot_target[slot_idx] = 0;
            slot_target_full[slot_idx] = 0;
            slot_active[slot_idx] = false;
            /* VRAM-only check first — avoids a PCIe read of the host-USM peer
             * context for QPs with nothing outstanding. */
            uint32_t slot_state = ishmemi_ibgda_device_slot_state(ctx, slot);
            if (slot_state != ISHMEMI_IBGDA_SLOT_PENDING) {
                if (slot_state == ISHMEMI_IBGDA_SLOT_QUIESCED) had_direct = true;
                continue;
            }
            const ishmemi_ibgda_qp_desc_t *peer_ctx = ishmemi_ibgda_device_qp_desc(ctx, slot);
            if (peer_ctx->nic_wq_base_addr == 0 || peer_ctx->nic_cq_buf == 0) continue;

            auto *sq_pi_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
            const uint64_t claimed64 =
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*sq_pi_ptr)
                    .load(sycl::memory_order::acquire);
            uint32_t claimed_pi = static_cast<uint32_t>(claimed64);

            if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64)) continue;

            uint32_t committed_pi = 0;
            if (peer_ctx->nic_wq_commit_addr != 0) {
                auto *commit_ptr = reinterpret_cast<uint32_t *>(peer_ctx->nic_wq_commit_addr);
                committed_pi =
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(*commit_ptr)
                        .load(sycl::memory_order::acquire);
            } else {
                committed_pi = claimed_pi;
            }

            uint32_t target_pi = committed_pi;
            ishmemi_ibgda_device_check_sq_lag(claimed_pi, committed_pi);
            /* Wait for the published prefix (ready) only: every post that returned has published
             * its slots, and slots past ready belong to posts still in progress, which a quiet does
             * not cover (I8).  Their posters publish and ring them. */
            if (peer_ctx->nic_wq_ready_addr != 0) {
                uint32_t ready_pi = ishmemi_ibgda_l3_load32(
                    reinterpret_cast<volatile uint32_t *>(peer_ctx->nic_wq_ready_addr));
                ishmemi_ibgda_device_check_sq_lag(claimed_pi, ready_pi);
                if (ishmemi_ibgda_device_seq_gt(ready_pi, target_pi)) target_pi = ready_pi;
            }

            if (ishmemi_ibgda_device_sq_initial(ctx, target_pi, claimed64)) continue;

            had_direct = true;
            uint16_t target_pi16 = static_cast<uint16_t>(target_pi & 0xFFFFu);
            slot_target[slot_idx] = target_pi16;
            slot_target_full[slot_idx] = target_pi;
            slot_active[slot_idx] = true;

            /* Ring only what is not rung yet (commit is the highest value rung), under the QP's
             * doorbell lock.  With doorbell batch 1 the posts have rung everything, so this
             * rings (and fences) nothing. */
            if (ishmemi_ibgda_device_seq_gt(target_pi, committed_pi)) {
                const volatile void *db_wqe_ptr = reinterpret_cast<const volatile void *>(
                    peer_ctx->nic_wq_base_addr +
                    (static_cast<size_t>((target_pi16 - 1u) & (peer_ctx->nic_wq_slots - 1u)) << 6));
                ishmemi_ibgda_device_ring_monotonic(
                    peer_ctx, target_pi, [&]() { return ishmemi_ibgda_uc_load64(db_wqe_ptr); },
                    true);
            }
        }

        /* ── Pass 2: Poll CQs until each QP's target completes in this chunk ── */
        for (uint32_t slot_idx = 0; slot_idx < chunk_slots; slot_idx++) {
            if (!slot_active[slot_idx]) continue;

            const uint32_t slot = base_slot + slot_idx;
            const ishmemi_ibgda_qp_desc_t *peer_ctx = ishmemi_ibgda_device_qp_desc(ctx, slot);
            uint16_t target_wc = static_cast<uint16_t>((slot_target[slot_idx] - 1u) & 0xFFFFu);
            const volatile void *wc_ptr =
                reinterpret_cast<const volatile void *>(peer_ctx->nic_cq_buf + 0x3Cu);
            uint32_t iters = 0;
            while (true) {
                uint16_t wc_be = ishmemi_ibgda_uc_load16(wc_ptr);
                uint16_t completed = ishmemi_ibgda_bswap16(wc_be);
                int16_t diff = static_cast<int16_t>(completed - target_wc);
                if (diff >= 0) break;
                if (++iters >= 10000000u) return false;
            }

            /* Advance commit counter */
            uint32_t target_pi = slot_target_full[slot_idx];
            ishmemi_ibgda_device_advance_done_pi(ctx, slot, target_pi);
            ishmemi_ibgda_device_raise_commit(peer_ctx->nic_wq_commit_addr, target_pi);
        }
    }

    if (!had_direct) return false;

    /* PCIe posted-write flush: only needed when GET WQEs were posted.
     * For PUT-only workloads (allgather, broadcast), CQE confirmation is
     * sufficient — data is already at remote VRAM (IB ACK semantics).
     * Skipping DUMP saves ~7 µs per quiet() call. */
    ishmemi_ibgda_device_flush_gets(ctx, 0u, total_slots, [&]() {
        for (uint32_t slot = 0; slot < total_slots; slot++) {
            ishmemi_ibgda_peer_context_t *peer = &ctx->peers[slot];
            if (peer->nic_wq_base_addr != 0 && peer->nic_cq_buf != 0 && peer->lkey_be != 0)
                return peer;
        }
        return static_cast<ishmemi_ibgda_peer_context_t *>(nullptr);
    });

    return true;
#else
    return false;
#endif
}

#if ISHMEMI_IBGDA_NIC_BNXT
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE void ishmemi_ibgda_bnxt_poll_cq_until(
    ishmemi_ibgda_peer_context_t *peer, uint32_t target_abs_idx);
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

/*
 * GPU-side per-PE quiet — poll only the target PE's CQs until its submitted WQEs complete.
 * This avoids scanning all PEs' CQs, giving O(num_qps_per_pe) cost instead of O(n_pes).
 *
 * pe < 0 (e.g. ISHMEMX_PE_ALL = -1) falls back to global quiet.
 *
 * Returns true if all direct-doorbell WQEs for the target PE completed;
 * false → caller should fall back to proxy quiet.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_quiet_pe(int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if (ctx->vram_cq == 0) return false;

    /* Negative pe means "all PEs" → fall back to existing global quiet */
    if (pe < 0) return ishmemi_ibgda_device_quiet();

    bool had_direct = false;
    uint32_t start_slot = static_cast<uint32_t>(pe) * ctx->num_qps_per_pe;
    uint32_t end_slot = start_slot + ctx->num_qps_per_pe;
    /* Bounds check */
    if (end_slot > ctx->n_pes * ctx->num_qps_per_pe) return false;

    /* ── bnxt_re path: use existing per-PE poll function ── */
#if ISHMEMI_IBGDA_NIC_BNXT
    if (ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT) {
        for (uint32_t slot = start_slot; slot < end_slot; slot++) {
            ishmemi_ibgda_peer_context_t *peer = &ctx->peers[slot];
            if (peer->nic_wq_base_addr == 0 || peer->bnxt_posted == 0) continue;
            had_direct = true;
            ishmemi_ibgda_bnxt_poll_cq_until(peer, peer->bnxt_sq_tail - 1u);
        }
        if (had_direct) {
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        }
        return had_direct;
    }
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

    /* ── mlx5 path: poll per-PE collapsed CQ ── */
    for (uint32_t slot = start_slot; slot < end_slot; slot++) {
        uint32_t slot_state = ishmemi_ibgda_device_slot_state(ctx, slot);
        if (slot_state != ISHMEMI_IBGDA_SLOT_PENDING) {
            if (slot_state == ISHMEMI_IBGDA_SLOT_QUIESCED) had_direct = true;
            continue;
        }
        const ishmemi_ibgda_qp_desc_t *peer_ctx = ishmemi_ibgda_device_qp_desc(ctx, slot);
        if (peer_ctx->nic_wq_base_addr == 0 || peer_ctx->nic_cq_buf == 0) continue;

        auto *sq_pi_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
        const uint64_t claimed64 =
            sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*sq_pi_ptr)
                .load(sycl::memory_order::acquire);
        uint32_t claimed_pi = static_cast<uint32_t>(claimed64);

        if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64)) continue;

        /* Read commit counter for safe boundary */
        uint32_t committed_pi = 0;
        if (peer_ctx->nic_wq_commit_addr != 0) {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(peer_ctx->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            committed_pi = commit_ref.load(sycl::memory_order::acquire);
        } else {
            committed_pi = claimed_pi;
        }

        /* Wait for the published prefix (ready) only, as in ishmemi_ibgda_device_quiet (I8) */
        uint32_t target_pi = committed_pi;
        if (peer_ctx->nic_wq_ready_addr != 0) {
            uint32_t ready_pi = ishmemi_ibgda_l3_load32(
                reinterpret_cast<volatile uint32_t *>(peer_ctx->nic_wq_ready_addr));
            if (ishmemi_ibgda_device_seq_gt(ready_pi, target_pi)) target_pi = ready_pi;
        }

        if (ishmemi_ibgda_device_sq_initial(ctx, target_pi, claimed64)) continue;

        had_direct = true;
        uint16_t target_pi16 = static_cast<uint16_t>(target_pi & 0xFFFFu);
        const uint32_t num_wqebb = peer_ctx->nic_wq_slots;

        /* Doorbell: only what is not rung yet, under the QP's doorbell lock */
        if (ishmemi_ibgda_device_seq_gt(target_pi, committed_pi)) {
            const volatile void *db_wqe_ptr = reinterpret_cast<const volatile void *>(
                peer_ctx->nic_wq_base_addr +
                (static_cast<size_t>((target_pi16 - 1u) & (num_wqebb - 1u)) << 6));
            ishmemi_ibgda_device_ring_monotonic(
                peer_ctx, target_pi, [&]() { return ishmemi_ibgda_uc_load64(db_wqe_ptr); }, true);
        }

        /* CQ poll */
        uint16_t target_wc = static_cast<uint16_t>((target_pi16 - 1u) & 0xFFFFu);
        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(peer_ctx->nic_cq_buf + 0x3Cu);
        uint32_t iters = 0;
        while (true) {
            uint16_t wc_be = ishmemi_ibgda_uc_load16(wc_ptr);
            uint16_t completed = ishmemi_ibgda_bswap16(wc_be);
            int16_t diff = static_cast<int16_t>(completed - target_wc);
            if (diff >= 0) break;
            if (++iters >= 10000000u) return false;
        }

        /* Advance commit counter (CAS-max: never regress) */
        ishmemi_ibgda_device_advance_done_pi(ctx, slot, target_pi);
        ishmemi_ibgda_device_raise_commit(peer_ctx->nic_wq_commit_addr, target_pi);
    }

    if (!had_direct) return false;

    /* PCIe posted-write flush: only when GET WQEs were posted (same as global quiet) */
    {
        const uint32_t base = static_cast<uint32_t>(pe) * ctx->num_qps_per_pe;
        ishmemi_ibgda_device_flush_gets(ctx, base, ctx->num_qps_per_pe, [&]() {
            for (uint32_t qi = 0; qi < ctx->num_qps_per_pe; qi++) {
                ishmemi_ibgda_peer_context_t *peer = &ctx->peers[base + qi];
                if (peer->nic_wq_base_addr != 0 && peer->nic_cq_buf != 0 && peer->lkey_be != 0)
                    return peer;
            }
            return static_cast<ishmemi_ibgda_peer_context_t *>(nullptr);
        });
    }

    return true;
#else
    (void) pe;
    return false;
#endif
}

/* Forward declarations for bnxt_re GPU-side WQE emission (defined below).
 * Marked __attribute__((noinline)) to prevent the compiler from inlining bnxt
 * code into the mlx5 hot path, which would bloat GPU instruction cache and
 * cause ~3μs latency regression even though the bnxt branch is never taken. */
#if ISHMEMI_IBGDA_NIC_BNXT
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE bool
ishmemi_ibgda_device_emit_bnxt_wqe_nbi(ishmemi_ibgda_device_context_t *ctx,
                                       ishmemi_ibgda_peer_context_t *peer, uint32_t opcode,
                                       const void *local_addr, const void *remote_addr,
                                       size_t nbytes, int pe);
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE bool
ishmemi_ibgda_device_emit_bnxt_wqe_blocking(ishmemi_ibgda_device_context_t *ctx,
                                            ishmemi_ibgda_peer_context_t *peer, uint32_t opcode,
                                            const void *local_addr, const void *remote_addr,
                                            size_t nbytes, int pe);
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_can_bnxt_direct(
    const ishmemi_ibgda_device_context_t *ctx);

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put(const void *src, void *dst,
                                                                   size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx != nullptr) {
        const bool can_direct = ishmemi_ibgda_device_can_direct_doorbell(ctx) ||
                                ishmemi_ibgda_device_can_bnxt_direct(ctx);
        ishmemi_ibgda_peer_context_t *peer_ctx = can_direct
                                                     ? ishmemi_ibgda_device_peer_context_rr(ctx, pe)
                                                     : ishmemi_ibgda_device_peer_context(ctx, pe);
        if (peer_ctx != nullptr &&
            ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                    ->nic_wq_base_addr != 0) {
            /*
             * Blocking RDMA Write: post WQE and poll CQ until the NIC confirms
             * the write has been ACK'd by the remote side.  This guarantees
             * data visibility at the remote PE on return.
             */
#if ISHMEMI_IBGDA_NIC_BNXT
            if (__builtin_expect(ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT, 0)) {
                if (ishmemi_ibgda_device_emit_bnxt_wqe_blocking(
                        ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src, dst, nbytes, pe))
                    return true;
            } else
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
            {
                if (nbytes >= ISHMEMI_IBGDA_BLOCKING_PUT_CHUNK_THRESHOLD) {
                    if (ishmemi_ibgda_device_emit_direct_put_blocking_chunked(ctx, peer_ctx, src,
                                                                              dst, nbytes, pe))
                        return true;
                } else {
                    if (ishmemi_ibgda_device_emit_direct_wqe_blocking(
                            ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src, dst, nbytes, pe))
                        return true;
                }
            }
        }
    }
    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dst, nbytes, pe);
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_get(void *dst, const void *src,
                                                                   size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx != nullptr) {
        const bool can_direct = ishmemi_ibgda_device_can_direct_doorbell(ctx) ||
                                ishmemi_ibgda_device_can_bnxt_direct(ctx);
        ishmemi_ibgda_peer_context_t *peer_ctx = can_direct
                                                     ? ishmemi_ibgda_device_peer_context_rr(ctx, pe)
                                                     : ishmemi_ibgda_device_peer_context(ctx, pe);
        if (peer_ctx != nullptr &&
            ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                    ->nic_wq_base_addr != 0) {
            /*
             * RDMA Read must wait for data arrival before returning.
             * Use CQ-polling blocking path (emit WQE + poll until complete).
             */
#if ISHMEMI_IBGDA_NIC_BNXT
            if (__builtin_expect(ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT, 0)) {
                if (ishmemi_ibgda_device_emit_bnxt_wqe_blocking(
                        ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe))
                    return true;
            } else
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
            {
                /* Large blocking GET: chunk into multiple WQEs for pipeline */
                if (nbytes >= ISHMEMI_IBGDA_BLOCKING_GET_CHUNK_THRESHOLD) {
                    if (ishmemi_ibgda_device_emit_direct_get_blocking_chunked(ctx, peer_ctx, dst,
                                                                              src, nbytes, pe))
                        return true;
                } else {
                    if (ishmemi_ibgda_device_emit_direct_wqe_blocking(
                            ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe))
                        return true;
                }
            }
        }
    }
    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe);
#else
    (void) dst;
    (void) src;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_nbi(const void *src, void *dst,
                                                                       size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;

    const bool can_direct =
        ishmemi_ibgda_device_can_direct_doorbell(ctx) || ishmemi_ibgda_device_can_bnxt_direct(ctx);
    ishmemi_ibgda_peer_context_t *peer_ctx = can_direct
                                                 ? ishmemi_ibgda_device_peer_context_rr(ctx, pe)
                                                 : ishmemi_ibgda_device_peer_context(ctx, pe);
    if (peer_ctx == nullptr) return false;

    /* Only attempt direct doorbell on validated direct-capable paths.
     * For DD=0 (staged/proxy mode), skip direct emit entirely and use staged WQ. */
    if (can_direct) {
        /* Vendor dispatch: bnxt_re vs mlx5 */
#if ISHMEMI_IBGDA_NIC_BNXT
        if (__builtin_expect(ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT, 0)) {
            if (ishmemi_ibgda_device_emit_bnxt_wqe_nbi(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                       dst, nbytes, pe))
                return true;
        } else
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
        {
            if (ishmemi_ibgda_device_emit_direct_rdma_wqe(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT,
                                                          src, dst, nbytes, pe))
                return true;
        }
    }

    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dst, nbytes, pe);
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_get_nbi(void *dst, const void *src,
                                                                       size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;

    const bool can_direct =
        ishmemi_ibgda_device_can_direct_doorbell(ctx) || ishmemi_ibgda_device_can_bnxt_direct(ctx);
    ishmemi_ibgda_peer_context_t *peer_ctx = can_direct
                                                 ? ishmemi_ibgda_device_peer_context_rr(ctx, pe)
                                                 : ishmemi_ibgda_device_peer_context(ctx, pe);
    if (peer_ctx == nullptr) return false;

    if (can_direct) {
#if ISHMEMI_IBGDA_NIC_BNXT
        if (__builtin_expect(ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT, 0)) {
            if (ishmemi_ibgda_device_emit_bnxt_wqe_nbi(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET, dst,
                                                       src, nbytes, pe))
                return true;
        } else
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
        {
            /* Large GET NBI: chunk into multiple WQEs for pipeline depth */
            if (nbytes >= ISHMEMI_IBGDA_NBI_GET_CHUNK_THRESHOLD) {
                if (ishmemi_ibgda_device_emit_direct_get_nbi_chunked(ctx, peer_ctx, dst, src,
                                                                     nbytes, pe))
                    return true;
            } else {
                if (ishmemi_ibgda_device_emit_direct_rdma_wqe(
                        ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe))
                    return true;
            }
        }
    }

    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe);
#else
    (void) dst;
    (void) src;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

/* ====================================================================
 * GPU-direct RDMA Atomic Operations (Pure IBGDA)
 *
 * The GPU directly constructs mlx5 atomic WQEs and posts them to the NIC
 * via MMIO doorbell.  NIC writes the old value to the GPU-accessible ibuf.
 * GPU polls the per-PE collapsed CQ for completion, then reads the result.
 *
 * Atomic operations use multi-slot ibuf for concurrency — each AMO claims
 * an ibuf slot via bitmap CAS, then posts its WQE independently.
 *
 * MLX5 Atomic WQE layout (64B = 4 DS, one WQEBB):
 *   ctrl_seg (16B) + rdma_seg (16B) + atomic_seg (16B) + data_seg (16B)
 *
 * Opcodes:
 *   0x12 = FETCH_AND_ADD (FADD) — adds swap_add to remote, returns old
 *   0x14 = COMPARE_AND_SWAP (CAS) — if remote==compare, write swap_add; returns old
 *
 * Endianness: WQE operands are big-endian.  8-byte atomic results are returned
 * in host byte order when hardware atomic_req_8B_endianness_mode is active
 * (ConnectX-5+).
 * ==================================================================== */

/* Claim one AMO ibuf slot from a per-PE bitmap array (4×64 = 256 slots).
 * Linear scan + CAS per word; retries on contention. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_claim_ibuf_slot(
    ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t *slot_idx_out, uint64_t *slot_addr_out)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t num_slots = peer_ctx->ibuf_num_slots;
    const uintptr_t base_addr = peer_ctx->ibuf_base_addr;
    /* Slot 0 is reserved as the write-only result sink for NBI AMOs. */
    if (num_slots < 2u || num_slots > 256u || base_addr == 0) return false;

    constexpr uint32_t WORDS = 4u;
    for (uint32_t round = 0; round < 100000u; round++) {
        for (uint32_t w = 0; w < WORDS; w++) {
            uint32_t word_base = w * 64u;
            if (word_base >= num_slots) break;
            uint32_t word_slots = (num_slots - word_base < 64u) ? (num_slots - word_base) : 64u;
            uint32_t i_start = (word_base == 0u) ? 1u : 0u;

            sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                bitmap(peer_ctx->ibuf_slot_bitmap[w]);
            uint64_t old_bits = bitmap.load(sycl::memory_order::acquire);

            for (uint32_t i = i_start; i < word_slots; i++) {
                const uint64_t bit = (1ULL << i);
                if ((old_bits & bit) == 0ULL) {
                    uint64_t expected = old_bits;
                    if (bitmap.compare_exchange_weak(expected, old_bits | bit,
                                                     sycl::memory_order::acq_rel,
                                                     sycl::memory_order::acquire)) {
                        uint32_t global_slot = word_base + i;
                        *slot_idx_out = global_slot;
                        *slot_addr_out = static_cast<uint64_t>(
                            base_addr + static_cast<uintptr_t>(global_slot) * 8u);
                        return true;
                    }
                    break;
                }
            }
        }
    }
    return false;
#else
    (void) peer_ctx;
    (void) slot_idx_out;
    (void) slot_addr_out;
    return false;
#endif
}

/* Release a previously claimed AMO ibuf slot. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_release_ibuf_slot(
    ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t slot_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (slot_idx == 0u || slot_idx >= 256u) return;
    uint32_t w = slot_idx / 64u;
    uint32_t bit_idx = slot_idx % 64u;
    const uint64_t bit = (1ULL << bit_idx);
    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        bitmap(peer_ctx->ibuf_slot_bitmap[w]);
    bitmap.fetch_and(~bit, sycl::memory_order::release);
#else
    (void) peer_ctx;
    (void) slot_idx;
#endif
}

/*
 * Core GPU-direct RDMA atomic operation (64-bit).
 * Posts an atomic WQE, waits for NIC completion via CQ poll, returns old value.
 *
 * nic_opcode: ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA (0x12) or _CS (0x14)
 * rdma_raddr: 8-byte-aligned remote RDMA address (already translated to remote VA)
 * swap_add:   add value (FADD) or new/swap value (CAS) — in HOST byte order
 * compare:    compare value (CAS only, 0 for FADD) — in HOST byte order
 *
 * Returns the previous 64-bit value at the remote address (HOST byte order).
 * ibuf_slot_addr: per-operation claimed ibuf slot for NIC result DMA.
 */
ISHMEM_DEVICE_ATTRIBUTES inline uint64_t ishmemi_ibgda_device_rdma_atomic64(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    uint32_t nic_opcode, uint64_t rdma_raddr, uint64_t swap_add, uint64_t compare,
    uint64_t ibuf_slot_addr, bool ordered_commit = false)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);
    const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    if (ctx->vram_cq && desc->nic_cq_buf != 0 && ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    constexpr uint32_t ds = 4u;
    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);

    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
    ishmemi_ibgda_uc_store32(&wqe[3], 0);

    uint64_t raddr_be = ishmemi_ibgda_htobe64(rdma_raddr);
    ishmemi_ibgda_uc_store32(&wqe[4], static_cast<uint32_t>(raddr_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[5], static_cast<uint32_t>(raddr_be >> 32u));
    ishmemi_ibgda_uc_store32(&wqe[6], desc->rkey_be);
    ishmemi_ibgda_uc_store32(&wqe[7], 0);

    uint64_t swap_add_be = ishmemi_ibgda_htobe64(swap_add);
    ishmemi_ibgda_uc_store32(&wqe[8], static_cast<uint32_t>(swap_add_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[9], static_cast<uint32_t>(swap_add_be >> 32u));
    uint64_t compare_be = ishmemi_ibgda_htobe64(compare);
    ishmemi_ibgda_uc_store32(&wqe[10], static_cast<uint32_t>(compare_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[11], static_cast<uint32_t>(compare_be >> 32u));

    ishmemi_ibgda_uc_store32(&wqe[12], ishmemi_ibgda_htobe32(8u));
    ishmemi_ibgda_uc_store32(&wqe[13], desc->ibuf_lkey_be);
    uint64_t ibuf_be = ishmemi_ibgda_htobe64(ibuf_slot_addr);
    ishmemi_ibgda_uc_store32(&wqe[14], static_cast<uint32_t>(ibuf_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[15], static_cast<uint32_t>(ibuf_be >> 32u));

    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);

    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    /* Publish the slot in both modes: only its poster moves ready, so an unpublished slot would
     * stall every later post on the QP */
    if (desc->nic_wq_commit_addr != 0 && desc->nic_wq_ready_addr != 0) {
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
    }
    if (ordered_commit && desc->nic_wq_commit_addr != 0) {
        /* Same order as the blocking put: publish, wait for earlier slots to be rung, ring (unless
         * a later ring already covers this slot) */
        auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            commit_ref(*commit_ptr);
        if (ishmemi_ibgda_device_wait_commit(commit_ref, wqe_idx, ctx, peer_ctx) == wqe_idx)
            ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
    } else if (desc->nic_wq_commit_addr != 0) {
        {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            while (ishmemi_ibgda_device_seq_le(commit_ref.load(sycl::memory_order::acquire),
                                               wqe_idx)) {
                ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
            }
        }
    } else {
        ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
    }

    {
        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
        uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);
        while (true) {
            uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
            if (static_cast<int16_t>(completed - target_wc) >= 0) break;
        }
        ishmemi_ibgda_device_advance_done_pi(ctx, slot, wqe_idx + 1u);
    }

    /* Step 5: Read result from ibuf.
     * With atomic_req_8B_endianness_mode (ConnectX-5+), the NIC returns the
     * 8-byte result already converted to host byte order — no bswap needed.
     * The convention is HTOBE64 on write, no swap on read. */
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    uint64_t result =
        ishmemi_ibgda_uc_load64(reinterpret_cast<const volatile void *>(ibuf_slot_addr));

    return result;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) nic_opcode;
    (void) rdma_raddr;
    (void) swap_add;
    (void) compare;
    (void) ibuf_slot_addr;
    (void) ordered_commit;
    return 0;
#endif
}

/* Post a 64-bit RDMA atomic WQE and return without CQ polling or result readback. */
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_device_rdma_atomic64_nbi(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx,
    uint32_t nic_opcode, uint64_t rdma_raddr, uint64_t swap_add, uint64_t compare,
    uint64_t ibuf_slot_addr)
{
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);

    auto *nic_wqe_cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_nic_cnt(*nic_wqe_cnt_ptr);
    const uint64_t claim = atomic_nic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;
    if (ctx->vram_cq && desc->nic_cq_buf != 0 && ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    constexpr uint32_t ds = 4u;
    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);

    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
    ishmemi_ibgda_uc_store32(&wqe[3], 0);

    uint64_t raddr_be = ishmemi_ibgda_htobe64(rdma_raddr);
    ishmemi_ibgda_uc_store32(&wqe[4], static_cast<uint32_t>(raddr_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[5], static_cast<uint32_t>(raddr_be >> 32u));
    ishmemi_ibgda_uc_store32(&wqe[6], desc->rkey_be);
    ishmemi_ibgda_uc_store32(&wqe[7], 0);

    uint64_t swap_add_be = ishmemi_ibgda_htobe64(swap_add);
    ishmemi_ibgda_uc_store32(&wqe[8], static_cast<uint32_t>(swap_add_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[9], static_cast<uint32_t>(swap_add_be >> 32u));
    uint64_t compare_be = ishmemi_ibgda_htobe64(compare);
    ishmemi_ibgda_uc_store32(&wqe[10], static_cast<uint32_t>(compare_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[11], static_cast<uint32_t>(compare_be >> 32u));

    ishmemi_ibgda_uc_store32(&wqe[12], ishmemi_ibgda_htobe32(8u));
    ishmemi_ibgda_uc_store32(&wqe[13], desc->ibuf_lkey_be);
    uint64_t ibuf_be = ishmemi_ibgda_htobe64(ibuf_slot_addr);
    ishmemi_ibgda_uc_store32(&wqe[14], static_cast<uint32_t>(ibuf_be & 0xFFFFFFFFu));
    ishmemi_ibgda_uc_store32(&wqe[15], static_cast<uint32_t>(ibuf_be >> 32u));

    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, nic_opcode);
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    if (desc->nic_wq_commit_addr != 0) {
        if (desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
        }
        ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
    } else {
        ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
    }

    return wqe_idx;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) nic_opcode;
    (void) rdma_raddr;
    (void) swap_add;
    (void) compare;
    (void) ibuf_slot_addr;
    return 0;
#endif
}

template <typename T>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_add_nbi_qp(T *dest, T val, int pe,
                                                                         uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    static_assert(sizeof(T) == 8, "NBI AMO ADD currently supports 64-bit types only");

    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return false;

    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr || peer_ctx->ibuf_base_addr == 0 || peer_ctx->ibuf_num_slots == 0)
        return false;

    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0 || desc->nic_cq_buf == 0) return false;

    uint64_t dest_addr = reinterpret_cast<uint64_t>(dest);
    uint64_t rdma_raddr = desc->remote_vaddr + (dest_addr - ctx->heap_base);
    uint64_t val64;
    __builtin_memcpy(&val64, &val, 8);

    ishmemi_ibgda_device_rdma_atomic64_nbi(ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA,
                                           rdma_raddr, val64, 0,
                                           static_cast<uint64_t>(peer_ctx->ibuf_base_addr));
    return true;
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/*
 * GPU-direct AMO: returns old value for fetch-type operations.
 * Handles all AMO types via RDMA FADD/CAS + CAS loops for complex ops.
 *
 * For 64-bit integer types: uses RDMA FADD (add/inc/fetch) or CAS directly.
 * For 32-bit types: operates on 64-bit aligned container with subword extraction.
 * For float/double: reinterprets as uint32/uint64 and uses CAS loops.
 *
 * Returns true if the operation was handled; false means fall through to proxy.
 */

/* Internal AMO implementation that operates on a pre-selected peer_ctx.
 * Both amo_fetch (round-robin) and amo_fetch_qp (pinned) delegate here. */
template <typename T, ishmemi_op_t OP>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_fetch_impl(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, T *dest, T cond,
    T val, T *out_result, bool ordered_commit = false)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Claim an ibuf slot for this operation — enables concurrent AMOs per PE */
    uint32_t ibuf_slot_idx = 0;
    uint64_t ibuf_slot_addr = 0;
    if (!ishmemi_ibgda_device_claim_ibuf_slot(peer_ctx, &ibuf_slot_idx, &ibuf_slot_addr))
        return false; /* all slots busy; fall back to proxy */

    uint64_t dest_addr = reinterpret_cast<uint64_t>(dest);
    const uint32_t amo_slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *amo_desc = ishmemi_ibgda_device_qp_desc(ctx, amo_slot);

    if constexpr (sizeof(T) == 8) {
        /* 64-bit types: direct RDMA atomic */
        uint64_t rdma_raddr = amo_desc->remote_vaddr + (dest_addr - ctx->heap_base);
        uint64_t result = 0;

        if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
            result = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 0, 0,
                ibuf_slot_addr, ordered_commit);
        } else if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI) {
            uint64_t val64;
            __builtin_memcpy(&val64, &val, 8);
            result = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, val64, 0,
                ibuf_slot_addr, ordered_commit);
        } else if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
            result = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 1, 0,
                ibuf_slot_addr, ordered_commit);
        } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
            uint64_t cond64, val64;
            __builtin_memcpy(&cond64, &cond, 8);
            __builtin_memcpy(&val64, &val, 8);
            result = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, val64, cond64,
                ibuf_slot_addr, ordered_commit);
        } else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
            uint64_t val64;
            __builtin_memcpy(&val64, &val, 8);
            uint64_t old_val = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 0, 0,
                ibuf_slot_addr, ordered_commit);
            while (true) {
                uint64_t ret = ishmemi_ibgda_device_rdma_atomic64(
                    ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, val64, old_val,
                    ibuf_slot_addr, ordered_commit);
                if (ret == old_val) {
                    result = old_val;
                    break;
                }
                old_val = ret;
            }
        } else if constexpr (OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI) {
            uint64_t val64;
            __builtin_memcpy(&val64, &val, 8);
            uint64_t old_val = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 0, 0,
                ibuf_slot_addr, ordered_commit);
            while (true) {
                uint64_t new_val = old_val & val64;
                uint64_t ret = ishmemi_ibgda_device_rdma_atomic64(
                    ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, new_val,
                    old_val, ibuf_slot_addr, ordered_commit);
                if (ret == old_val) {
                    result = old_val;
                    break;
                }
                old_val = ret;
            }
        } else if constexpr (OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI) {
            uint64_t val64;
            __builtin_memcpy(&val64, &val, 8);
            uint64_t old_val = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 0, 0,
                ibuf_slot_addr, ordered_commit);
            while (true) {
                uint64_t new_val = old_val | val64;
                uint64_t ret = ishmemi_ibgda_device_rdma_atomic64(
                    ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, new_val,
                    old_val, ibuf_slot_addr, ordered_commit);
                if (ret == old_val) {
                    result = old_val;
                    break;
                }
                old_val = ret;
            }
        } else if constexpr (OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI) {
            uint64_t val64;
            __builtin_memcpy(&val64, &val, 8);
            uint64_t old_val = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA, rdma_raddr, 0, 0,
                ibuf_slot_addr, ordered_commit);
            while (true) {
                uint64_t new_val = old_val ^ val64;
                uint64_t ret = ishmemi_ibgda_device_rdma_atomic64(
                    ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, new_val,
                    old_val, ibuf_slot_addr, ordered_commit);
                if (ret == old_val) {
                    result = old_val;
                    break;
                }
                old_val = ret;
            }
        } else {
            ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
            return false;
        }

        T ret_val;
        __builtin_memcpy(&ret_val, &result, sizeof(T));
        *out_result = ret_val;
        ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
        return true;

    } else if constexpr (sizeof(T) == 4) {
        /* 32-bit types: operate on 8-byte aligned container via 64-bit CAS.
         * Align dest to 8 bytes, extract/modify 4-byte subfield, CAS back. */
        uint64_t aligned_addr = dest_addr & ~7ULL;
        uint32_t byte_offset = static_cast<uint32_t>(dest_addr & 7u); /* 0 or 4 */
        uint64_t rdma_raddr = amo_desc->remote_vaddr + (aligned_addr - ctx->heap_base);

        /* Read current 8-byte word via FADD(0) */
        uint64_t old_word =
            ishmemi_ibgda_device_rdma_atomic64(ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA,
                                               rdma_raddr, 0, 0, ibuf_slot_addr, ordered_commit);

        if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
            /* Just extract the 4-byte subfield */
            uint32_t old32;
            __builtin_memcpy(&old32, reinterpret_cast<uint8_t *>(&old_word) + byte_offset, 4);
            T ret_val;
            __builtin_memcpy(&ret_val, &old32, sizeof(T));
            *out_result = ret_val;
            ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
            return true;
        }

        /* CAS loop for all other 32-bit operations */
        while (true) {
            uint32_t old32;
            __builtin_memcpy(&old32, reinterpret_cast<uint8_t *>(&old_word) + byte_offset, 4);
            uint32_t new32 = old32;

            if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI) {
                uint32_t v;
                __builtin_memcpy(&v, &val, 4);
                new32 = old32 + v;
            } else if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
                new32 = old32 + 1u;
            } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
                uint32_t c, v;
                __builtin_memcpy(&c, &cond, 4);
                __builtin_memcpy(&v, &val, 4);
                if (old32 != c) {
                    /* CAS failed — return current value without modifying */
                    T ret_val;
                    __builtin_memcpy(&ret_val, &old32, sizeof(T));
                    *out_result = ret_val;
                    ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
                    return true;
                }
                new32 = v;
            } else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
                uint32_t v;
                __builtin_memcpy(&v, &val, 4);
                new32 = v;
            } else if constexpr (OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI) {
                uint32_t v;
                __builtin_memcpy(&v, &val, 4);
                new32 = old32 & v;
            } else if constexpr (OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI) {
                uint32_t v;
                __builtin_memcpy(&v, &val, 4);
                new32 = old32 | v;
            } else if constexpr (OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI) {
                uint32_t v;
                __builtin_memcpy(&v, &val, 4);
                new32 = old32 ^ v;
            } else {
                ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
                return false;
            }

            /* Pack new 4-byte value into the 8-byte word */
            uint64_t new_word = old_word;
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&new_word) + byte_offset, &new32, 4);

            uint64_t ret = ishmemi_ibgda_device_rdma_atomic64(
                ctx, peer_ctx, ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS, rdma_raddr, new_word, old_word,
                ibuf_slot_addr, ordered_commit);
            if (ret == old_word) {
                T ret_val;
                __builtin_memcpy(&ret_val, &old32, sizeof(T));
                *out_result = ret_val;
                ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
                return true;
            }
            old_word = ret;
        }
    } else {
        ishmemi_ibgda_device_release_ibuf_slot(peer_ctx, ibuf_slot_idx);
        return false;
    }
#else
    (void) ctx;
    (void) peer_ctx;
    (void) dest;
    (void) cond;
    (void) val;
    (void) out_result;
    (void) ordered_commit;
    return false;
#endif
}

/* QP-pinned AMO: caller specifies which QP to use.
 * qp_idx is masked to [0, num_qps_per_pe). */
template <typename T, ishmemi_op_t OP>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_fetch_qp(T *dest, T cond, T val,
                                                                       int pe, T *out_result,
                                                                       uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr || peer_ctx->ibuf_base_addr == 0 || peer_ctx->ibuf_num_slots == 0)
        return false;
    {
        const ishmemi_ibgda_qp_desc_t *amo_desc =
            ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers));
        if (amo_desc->nic_wq_base_addr == 0 || amo_desc->nic_cq_buf == 0) return false;
    }
    return ishmemi_ibgda_device_amo_fetch_impl<T, OP>(ctx, peer_ctx, dest, cond, val, out_result);
#else
    (void) dest;
    (void) cond;
    (void) val;
    (void) pe;
    (void) out_result;
    (void) qp_idx;
    return false;
#endif
}

/* Public amo_fetch: round-robin QP selection */
template <typename T, ishmemi_op_t OP>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_fetch(T *dest, T cond, T val, int pe,
                                                                    T *out_result,
                                                                    bool ordered_commit = false)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return false;

    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_rr(ctx, pe);
    if (peer_ctx == nullptr || peer_ctx->ibuf_base_addr == 0 || peer_ctx->ibuf_num_slots == 0)
        return false;
    {
        const ishmemi_ibgda_qp_desc_t *amo_desc =
            ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers));
        if (amo_desc->nic_wq_base_addr == 0 || amo_desc->nic_cq_buf == 0) return false;
    }

    return ishmemi_ibgda_device_amo_fetch_impl<T, OP>(ctx, peer_ctx, dest, cond, val, out_result,
                                                      ordered_commit);
#else
    (void) dest;
    (void) cond;
    (void) val;
    (void) pe;
    (void) out_result;
    (void) ordered_commit;
    return false;
#endif
}

/*
 * GPU-direct AMO: non-fetching operations (SET, ADD, INC, AND, OR, XOR).
 * Same as fetch variant but discards the old value.
 */
template <typename T, ishmemi_op_t OP>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_nonfetch(T *dest, T val, int pe,
                                                                       bool ordered_commit = false)
{
#ifdef __SYCL_DEVICE_ONLY__
    T dummy;
    /* Map non-fetch ops to their fetch equivalents */
    if constexpr (OP == AMO_SET) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_SWAP>(dest, T{}, val, pe, &dummy,
                                                           ordered_commit);
    } else if constexpr (OP == AMO_ADD) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_FETCH_ADD>(dest, T{}, val, pe, &dummy,
                                                                ordered_commit);
    } else if constexpr (OP == AMO_INC) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_FETCH_INC>(dest, T{}, T{}, pe, &dummy,
                                                                ordered_commit);
    } else if constexpr (OP == AMO_AND) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_FETCH_AND>(dest, T{}, val, pe, &dummy,
                                                                ordered_commit);
    } else if constexpr (OP == AMO_OR) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_FETCH_OR>(dest, T{}, val, pe, &dummy,
                                                               ordered_commit);
    } else if constexpr (OP == AMO_XOR) {
        return ishmemi_ibgda_device_amo_fetch<T, AMO_FETCH_XOR>(dest, T{}, val, pe, &dummy,
                                                                ordered_commit);
    } else {
        return false;
    }
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) ordered_commit;
    return false;
#endif
}

/*
 * QP-pinned non-fetching AMO: same as amo_nonfetch but targets a specific QP
 * identified by qp_idx (masked to [0, num_qps_per_pe)).
 * Posts the atomic WQE on the SAME QP as the matching warp put so RC in-order
 * delivery guarantees flag-after-payload ordering.
 */
template <typename T, ishmemi_op_t OP>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_amo_nonfetch(T *dest, T val, int pe,
                                                                       uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    T dummy;
    if constexpr (OP == AMO_SET) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_SWAP>(dest, T{}, val, pe, &dummy, qp_idx);
    } else if constexpr (OP == AMO_ADD) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_FETCH_ADD>(dest, T{}, val, pe, &dummy,
                                                                   qp_idx);
    } else if constexpr (OP == AMO_INC) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_FETCH_INC>(dest, T{}, T{}, pe, &dummy,
                                                                   qp_idx);
    } else if constexpr (OP == AMO_AND) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_FETCH_AND>(dest, T{}, val, pe, &dummy,
                                                                   qp_idx);
    } else if constexpr (OP == AMO_OR) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_FETCH_OR>(dest, T{}, val, pe, &dummy,
                                                                  qp_idx);
    } else if constexpr (OP == AMO_XOR) {
        return ishmemi_ibgda_device_amo_fetch_qp<T, AMO_FETCH_XOR>(dest, T{}, val, pe, &dummy,
                                                                   qp_idx);
    } else {
        return false;
    }
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* ====================================================================
 * Per-QP quiet — drain a SINGLE QP.
 *
 * Drains ONLY the single QP peer_context_qp(ctx, pe, qp_idx).  This is the
 * cheap primitive DeepEP-LL needs to order "payload delivered before flag
 * posted" for a specific QP without draining every QP of a PE (as
 * ishmemi_ibgda_device_quiet_pe does) or all PEs.
 *
 * Returns true if the target QP was drained to completion; false → caller
 * should fall back to a coarser (per-PE / proxy) quiet.
 */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_quiet_qp(int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    if (ctx->vram_cq == 0) return false;
    if (pe < 0) return ishmemi_ibgda_device_quiet_pe(pe);
    if (static_cast<uint32_t>(pe) >= ctx->n_pes) return false;

    const uint32_t slot =
        static_cast<uint32_t>(pe) * ctx->num_qps_per_pe + (qp_idx & (ctx->num_qps_per_pe - 1u));
    if (ishmemi_ibgda_device_slot_state(ctx, slot) != ISHMEMI_IBGDA_SLOT_PENDING) {
        /* Nothing to wait for, but a GET that another quiet saw complete may need a flush */
        if (!ishmemi_ibgda_device_get_unflushed(ctx, slot)) return true;
        ishmemi_ibgda_device_flush_gets(
            ctx, slot, 1u, [&]() { return ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx); });
        return true;
    }

    ishmemi_ibgda_peer_context_t *bnxt_peer = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (bnxt_peer == nullptr) return false;

    /* ── bnxt_re path: use existing per-QP poll ── */
#if ISHMEMI_IBGDA_NIC_BNXT
    if (ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT) {
        if (bnxt_peer->nic_wq_base_addr == 0 || bnxt_peer->bnxt_posted == 0) return false;
        ishmemi_ibgda_bnxt_poll_cq_until(bnxt_peer, bnxt_peer->bnxt_sq_tail - 1u);
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        return true;
    }
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

    const ishmemi_ibgda_qp_desc_t *peer_ctx = ishmemi_ibgda_device_qp_desc(ctx, slot);

    /* ── mlx5 path: drain this one QP's collapsed CQ ── */
    if (peer_ctx->nic_wq_base_addr == 0 || peer_ctx->nic_cq_buf == 0) return false;

    constexpr uint32_t MAX_QUIET_ITERS = 10000000u;

    /* Snapshot the FULL claim count (nic_wq_cnt). */
    auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    const uint64_t claimed64 =
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(*cnt_ptr)
            .load(sycl::memory_order::acquire);
    uint32_t claimed_pi = static_cast<uint32_t>(claimed64);

    if (ishmemi_ibgda_device_sq_nothing_posted(ctx, claimed64))
        return true; /* nothing outstanding on this QP */

    /* Wait for the published prefix (ready) only, as in ishmemi_ibgda_device_quiet (I8): other
     * work-groups' posts still in progress on this QP are not this quiet's.
     * Do NOT block on nic_wq_commit — NBI + deferred doorbell keeps commit=0. */
    uint32_t committed_pi = 0;
    if (peer_ctx->nic_wq_commit_addr != 0) {
        auto *commit_ptr = reinterpret_cast<uint32_t *>(peer_ctx->nic_wq_commit_addr);
        committed_pi =
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*commit_ptr)
                .load(sycl::memory_order::acquire);
    } else {
        committed_pi = claimed_pi;
    }

    uint32_t target_pi = committed_pi;
    if (peer_ctx->nic_wq_ready_addr != 0) {
        uint32_t ready_pi = ishmemi_ibgda_l3_load32(
            reinterpret_cast<volatile uint32_t *>(peer_ctx->nic_wq_ready_addr));
        if (ishmemi_ibgda_device_seq_gt(ready_pi, target_pi)) target_pi = ready_pi;
    }

    if (ishmemi_ibgda_device_sq_initial(ctx, target_pi, claimed64)) return true;

    /* Pair with producers' system-release fence */
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

    uint16_t target_pi16 = static_cast<uint16_t>(target_pi & 0xFFFFu);

    /* Ring what is not rung yet (commit is the highest value rung), under the QP's doorbell lock */
    if (ishmemi_ibgda_device_seq_gt(target_pi, committed_pi)) {
        ishmemi_ibgda_device_ring_monotonic(
            peer_ctx, target_pi,
            [&]() {
                uint32_t wqe_ctr16 = static_cast<uint32_t>((target_pi16 - 1u) & 0xFFFFu);
                uint32_t dw0 = ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | 0x00u);
                uint32_t dw1 = ishmemi_ibgda_htobe32(((peer_ctx->sq_num & 0xFFFFFFu) << 8u) | 3u);
                return static_cast<uint64_t>(dw0) | (static_cast<uint64_t>(dw1) << 32u);
            },
            true);
    }

    /* Poll CQE wqe_counter until the last claimed WQE completes */
    uint16_t target_wc = static_cast<uint16_t>((target_pi16 - 1u) & 0xFFFFu);
    const volatile void *wc_ptr =
        reinterpret_cast<const volatile void *>(peer_ctx->nic_cq_buf + 0x3Cu);
    uint32_t iters = 0;
    while (true) {
        uint16_t wc_be = ishmemi_ibgda_uc_load16(wc_ptr);
        uint16_t completed = ishmemi_ibgda_bswap16(wc_be);
        const volatile uint8_t *op_own_ptr =
            reinterpret_cast<const volatile uint8_t *>(peer_ctx->nic_cq_buf + 0x3Fu);
        uint8_t cqe_opcode = static_cast<uint8_t>((*op_own_ptr >> 4) & 0x0Fu);
        if (cqe_opcode == 0x0Du) return false; /* MLX5_CQE_REQ_ERR */
        int16_t diff = static_cast<int16_t>(completed - target_wc);
        if (diff >= 0) break;
        if (++iters >= MAX_QUIET_ITERS) return false; /* timeout → coarser quiet */
    }

    /* Raise commit and ready to target_pi: rung, completed, and so written.  Not to the claimed
     * count: other work-items may have claimed slots past target_pi and not written them yet,
     * and publishing those would let the next doorbell make the NIC execute them. */
    {
        ishmemi_ibgda_device_advance_done_pi(ctx, slot, target_pi);
        ishmemi_ibgda_device_raise_commit(peer_ctx->nic_wq_commit_addr, target_pi);
    }

    /* PCIe flush: only when a GET on this QP may not be flushed yet; for PUT/AMO-only
     * workloads, CQE confirmation is sufficient. */
    ishmemi_ibgda_device_flush_gets(ctx, slot, 1u, [&]() { return bnxt_peer; });

    return true;
#else
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* ====================================================================
 * QP-pinned variants of data transfer and AMO operations.
 *
 * These accept an explicit qp_idx parameter for flow isolation:
 * different operations (e.g., dispatch vs combine) can use separate
 * QPs to avoid SQ contention.  qp_idx is masked to [0, num_qps_per_pe).
 *
 * Every transfer and AMO API accepts an optional QP index.
 * ==================================================================== */

/* Blocking PUT on specific QP */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_qp(const void *src, void *dst,
                                                                      size_t nbytes, int pe,
                                                                      uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Self-PE: no loopback QP exists, do local memcpy */
    if (pe == global_info->my_pe) {
        __builtin_memcpy(dst, src, nbytes);
        return true;
    }
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr ||
        ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                ->nic_wq_base_addr == 0)
        return false;
    return ishmemi_ibgda_device_emit_direct_wqe_blocking(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT,
                                                         src, dst, nbytes, pe);
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* Blocking GET on specific QP */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_get_qp(void *dst, const void *src,
                                                                      size_t nbytes, int pe,
                                                                      uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr ||
        ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                ->nic_wq_base_addr == 0)
        return false;
    return ishmemi_ibgda_device_emit_direct_wqe_blocking(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET,
                                                         dst, src, nbytes, pe);
#else
    (void) dst;
    (void) src;
    (void) nbytes;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* NBI PUT on specific QP */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_nbi_qp(const void *src,
                                                                          void *dst, size_t nbytes,
                                                                          int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Self-PE: no loopback QP exists, do local memcpy */
    if (pe == global_info->my_pe) {
        __builtin_memcpy(dst, src, nbytes);
        return true;
    }
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx != nullptr &&
        ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                ->nic_wq_base_addr != 0) {
        if (ishmemi_ibgda_device_emit_direct_rdma_wqe(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                      dst, nbytes, pe))
            return true;
    }
    /* Fallback to staged/proxy path (IBRC mode or direct emit failure) */
    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dst, nbytes, pe);
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* NBI GET on specific QP */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_get_nbi_qp(void *dst,
                                                                          const void *src,
                                                                          size_t nbytes, int pe,
                                                                          uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Self-PE: no loopback QP exists, do local memcpy */
    if (pe == global_info->my_pe) {
        __builtin_memcpy(dst, src, nbytes);
        return true;
    }
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx != nullptr &&
        ishmemi_ibgda_device_qp_desc(ctx, static_cast<uint32_t>(peer_ctx - ctx->peers))
                ->nic_wq_base_addr != 0) {
        if (ishmemi_ibgda_device_emit_direct_rdma_wqe(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_GET, dst,
                                                      src, nbytes, pe))
            return true;
    }
    /* Fallback to staged/proxy path (IBRC mode or direct emit failure) */
    return ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_GET, dst, src, nbytes, pe);
#else
    (void) dst;
    (void) src;
    (void) nbytes;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* Blocking inline RDMA WRITE for scalar put (ishmem_p).
 * Embeds up to 8 bytes directly in the WQE via MLX5 inline data mode
 * (bit 31 of byte_count), avoiding the need for an MR-registered source
 * buffer.  This enables ishmem_p to use the IBGDA direct path instead of
 * falling through to the proxy.
 *
 * Template parameter T: scalar type (1-8 bytes).
 * Uses ordered commit + CQ poll for multi-WG safety. */
template <typename T>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_p_inline_one(T *dest, T val, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    static_assert(sizeof(T) <= 8, "inline p only supports up to 8 bytes");

    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_rr(ctx, pe);
    if (peer_ctx == nullptr) return false;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0) return false;
    if (!ctx->vram_cq || desc->nic_cq_buf == 0) return false;

    /* Claim SQ slot */
    auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_cnt(*cnt_ptr);
    const uint64_t claim = atomic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* SQ backpressure */
    if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    /* Remote address of dest on target PE (full 64-bit to support heaps > 4GiB) */
    uint64_t dest_offset =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dest) - ctx->heap_base);
    uint64_t raddr64 = desc->remote_vaddr + dest_offset;
    uint32_t raddr_lo = static_cast<uint32_t>(raddr64 & 0xFFFFFFFFu);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr64 >> 32u);

    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);
    constexpr uint32_t ds = 3u; /* ctrl + raddr + inline_data = 48B = 1 WQEBB */

    /* Build WQE using UC stores to bypass L3 cache.
     * Ctrl word (wqe[0]) written LAST as ready indicator for fence scan. */

    /* Ctrl segment minus ctrl word */
    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u)); /* CQE on completion */
    ishmemi_ibgda_uc_store32(&wqe[3], 0);

    /* RDMA segment (16B) */
    ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);

    /* Inline data segment (16B): bit 31 of byte_count = inline flag.
     * Value in host byte order (little-endian on Intel).
     * NIC sends these bytes as-is to remote VRAM. */
    uint64_t raw = 0;
    __builtin_memcpy(&raw, &val, sizeof(T));
    ishmemi_ibgda_uc_store_wqe_inline_u64(wqe, static_cast<uint32_t>(sizeof(T)), raw);

    /* Pad (16B) */
    ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);

    /* Ctrl word LAST */
    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, 0x08u); /* RDMA_WRITE */

    /* Ensure all UC stores to WQE are visible to NIC DMA before doorbell */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    /* Publish this slot in ready, in slot order */
    if (desc->nic_wq_ready_addr != 0) {
        ishmemi_ibgda_device_publish_ready(reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr),
                                           wqe_idx, 1u);
    }

    /* Ordered commit: serialize doorbell rings for multi-WG safety. */
    bool committed = true;
    bool need_doorbell = true;
    if (desc->nic_wq_commit_addr != 0) {
        auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            commit_ref(*commit_ptr);
        uint32_t spin = 0;
        uint32_t cur;
        while (ishmemi_ibgda_device_seq_lt(cur = commit_ref.load(sycl::memory_order::acquire),
                                           wqe_idx)) {
            if (++spin >= 100000000u) {
                committed = false;
                break;
            }
            /* Ring WQEs an NBI post left unrung (see ishmemi_ibgda_device_wait_commit) */
            if (spin % ISHMEMI_IBGDA_WAIT_RING_SPINS == 0)
                ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
        }
        if (committed) need_doorbell = (cur == wqe_idx);
    }

    if (committed) {
        if (need_doorbell) {
            ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
        }

        /* Poll CQ for completion (bounded to detect NIC/SQ errors) */
        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
        uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);
        uint32_t cq_spin = 0;
        while (true) {
            uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
            if (static_cast<int16_t>(completed - target_wc) >= 0) break;
            if (++cq_spin >= 100000000u) return false;
        }
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        ishmemi_ibgda_device_advance_done_pi(ctx, slot, wqe_idx + 1u);
    } else {
        return false;
    }

    return true;
#else
    (void) dest;
    (void) val;
    (void) pe;
    return false;
#endif
}

template <typename T>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_p_inline(T *dest, T val, int pe)
{
    return ishmemi_ibgda_device_post_by_lane(
        [&]() { return ishmemi_ibgda_device_post_p_inline_one<T>(dest, val, pe); });
}

/* Blocking inline RDMA WRITE for 8-byte signal (SIGNAL_SET only).
 * Embeds the signal value directly in the WQE via MLX5 inline data mode
 * (bit 31 of byte_count), avoiding the need for an MR-registered source
 * buffer.  Uses ordered commit + CQ poll for multi-WG safety.
 *
 * Performance: ~5 us (single 8-byte RDMA Write + CQE poll)
 *           vs ~47 us (AMO_SWAP via FA + CAS, two round-trips).
 *
 * Use this instead of amo_nonfetch<AMO_SET> for SIGNAL_SET operations. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_signal_set_inline_one(
    uint64_t *sig_addr, uint64_t signal, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_rr(ctx, pe);
    if (peer_ctx == nullptr) return false;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0) return false;
    if (!ctx->vram_cq || desc->nic_cq_buf == 0) return false;

    /* Claim SQ slot */
    auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_cnt(*cnt_ptr);
    const uint64_t claim = atomic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* SQ backpressure */
    if (ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    /* Remote address — full 64-bit (scalar path, no SIMD16 concern) */
    uint64_t raddr = desc->remote_vaddr + (reinterpret_cast<uintptr_t>(sig_addr) - ctx->heap_base);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
    uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);
    constexpr uint32_t ds = 3u; /* ctrl + raddr + inline_data = 48B = 1 WQEBB */

    /* Build WQE body FIRST (wqe[1..15]), ctrl word (wqe[0]) written LAST.
     * This ensures that if another WG's fence/quiet scans this SQ slot and
     * reads wqe[0], all other WQE fields are already in NIC memory.
     * The ctrl word counter serves as a "WQE fully written" indicator.
     *
     * Cached volatile stores (same as write_wqe_body): one L3 line instead of
     * 16 uncached LMEM transactions.  The release fence below flushes L3 to
     * VRAM before the doorbell, and NIC DMA reads snoop L3. */

    /* Ctrl segment minus ctrl word */
    wqe[1] = ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds);
    wqe[2] = ishmemi_ibgda_htobe32(0x08u); /* CQE on completion */
    wqe[3] = 0;

    /* RDMA segment (16B) */
    wqe[4] = ishmemi_ibgda_htobe32(raddr_hi);
    wqe[5] = ishmemi_ibgda_htobe32(raddr_lo);
    wqe[6] = desc->rkey_be;
    wqe[7] = 0;

    /* Inline data segment (16B): bit 31 of byte_count = inline flag.
     * Signal value in host byte order (little-endian on Intel).
     * NIC sends these bytes as-is to remote VRAM. */
    wqe[8] = ishmemi_ibgda_htobe32(0x80000000u | 8u);
    wqe[9] = static_cast<uint32_t>(signal & 0xFFFFFFFFu);
    wqe[10] = static_cast<uint32_t>(signal >> 32u);
    wqe[11] = 0;

    /* Pad (16B) */
    wqe[12] = 0;
    wqe[13] = 0;
    wqe[14] = 0;
    wqe[15] = 0;

    /* Ctrl word LAST — completion marker for fence/quiet scan */
    wqe[0] = ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | 0x08u); /* RDMA_WRITE */

    /* Flush cached stores from L3 to VRAM before the doorbell */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    /* Advance ready producer index (contiguous prefix protocol) */
    if (desc->nic_wq_ready_addr != 0) {
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
    }

    /* Ordered commit (fence/quiet-safe: use < not ==) */
    {
        bool need_doorbell = true;
        if (desc->nic_wq_commit_addr != 0) {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            uint32_t cur = ishmemi_ibgda_device_wait_commit(commit_ref, wqe_idx, ctx, peer_ctx);
            need_doorbell = (cur == wqe_idx);
        }
        if (need_doorbell) {
            /* ring_doorbell_val() fences again internally; kept intentionally
             * as a defensive default for its other (future) callers that may
             * not already fence before calling it — not a bug. */
            ishmemi_ibgda_device_ring_doorbell_val(
                desc, ishmemi_ibgda_device_make_db_val(wqe_ctr16, 0x08u, desc->sq_num, ds),
                wqe_idx + 1u);
        }
    }

    /* Poll CQ for signal WQE completion */
    const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
    uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);
    while (true) {
        uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16_scalar(wc_ptr));
        if (static_cast<int16_t>(completed - target_wc) >= 0) break;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    /* This QP is drained up to wqe_idx — let quiet() and QP selection skip it. */
    ishmemi_ibgda_device_advance_done_pi(ctx, slot, wqe_idx + 1u);

    return true;
#else
    (void) sig_addr;
    (void) signal;
    (void) pe;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_signal_set_inline(uint64_t *sig_addr,
                                                                                 uint64_t signal,
                                                                                 int pe)
{
    return ishmemi_ibgda_device_post_by_lane(
        [&]() { return ishmemi_ibgda_device_post_signal_set_inline_one(sig_addr, signal, pe); });
}

/* Blocking inline RDMA Write of a uint64 on a specific QP.
 * Posts a flag/signal on the SAME QP as preceding NBI data puts, leveraging
 * RC in-order delivery.  Unlike the NBI variant, this function:
 *   - Spins calling fence_slot to advance commit past NBI data WQEs
 *   - Doorbells once commit reaches our slot
 *   - Polls CQ for completion
 * This is safe with shared QPs: fence_slot scans for ready WQEs from ALL
 * WGs and advances commit/doorbell progressively.  No deadlock because
 * gap-filling WGs' NBI writes are fire-and-forget (no blocking). */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_signal_set_inline_qp(
    uint64_t *sig_addr, uint64_t signal, int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr) return false;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0) return false;

    /* Claim SQ slot */
    auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        atomic_cnt(*cnt_ptr);
    const uint64_t claim = atomic_cnt.fetch_add(1u);
    uint32_t wqe_idx = static_cast<uint32_t>(claim);

    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* SQ backpressure */
    if (desc->nic_cq_buf != 0 && ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
        ishmemi_ibgda_device_wait_sq_slot(
            desc, static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
        ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, wqe_idx, num_wqebb);
    }

    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    /* Remote address — full 64-bit (scalar path, no SIMD16 concern) */
    uint64_t raddr = desc->remote_vaddr + (reinterpret_cast<uintptr_t>(sig_addr) - ctx->heap_base);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
    uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);
    constexpr uint32_t ds = 3u;

    /* Build WQE body FIRST, ctrl word LAST.
     * UC stores: NIC reads from VRAM; system fence below flushes WCB so
     * other subgroups' fence_slot (UC load) can see the ctrl word. */
    ishmemi_ibgda_uc_store32(&wqe[1],
                             ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
    ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
    ishmemi_ibgda_uc_store32(&wqe[3], 0);

    ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);

    /* Inline data: 8 bytes of signal value */
    ishmemi_ibgda_uc_store_wqe_inline_u64(wqe, 8u, signal);
    ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);

    /* Ctrl word LAST — RDMA_WRITE opcode */
    ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, 0x08u);

    /* Flush WCB to VRAM so other subgroups' fence_slot can see this WQE */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    /* CAS-once ready_pi advancement */
    if (desc->nic_wq_ready_addr != 0) {
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, wqe_idx, 1u);
    }

    /* Spin calling fence_slot until commit >= wqe_idx.
     * fence_slot scans the SQ for contiguous ready WQEs (including NBI data
     * WQEs from other WGs on this shared QP), doorbells them, and CAS-max
     * advances the commit counter.  This progressively drains the SQ as
     * other WGs finish writing their WQEs. */
    {
        bool need_doorbell = true;
        if (desc->nic_wq_commit_addr != 0) {
            auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                commit_ref(*commit_ptr);
            uint32_t cur;
            while (ishmemi_ibgda_device_seq_lt(cur = commit_ref.load(sycl::memory_order::acquire),
                                               wqe_idx)) {
                ishmemi_ibgda_device_fence_ready_wqes(ctx, peer_ctx);
            }
            need_doorbell = (cur == wqe_idx);
        }
        if (need_doorbell) {
            ishmemi_ibgda_device_ring_doorbell(desc, wqe, wqe_idx + 1u);
        }
    }

    /* Poll CQ for this WQE's completion */
    if (desc->nic_cq_buf != 0) {
        const volatile void *wc_ptr =
            reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
        uint16_t target_wc = static_cast<uint16_t>(wqe_idx & 0xFFFFu);
        while (true) {
            uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
            if (static_cast<int16_t>(completed - target_wc) >= 0) break;
        }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

    return true;
#else
    (void) sig_addr;
    (void) signal;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* Blocking PUT + SIGNAL on specific QP.
 * Combines data put and signal atomic on the SAME QP to maintain ordering
 * (RC QP in-order guarantee: signal arrives after data).
 * sig_op: ISHMEM_SIGNAL_SET (0) or ISHMEM_SIGNAL_ADD (1). */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_signal_qp_one(
    const void *src, void *dst, size_t nbytes, uint64_t *sig_addr, uint64_t signal, int sig_op,
    int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr) return false;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0) return false;

    /* Step 1: Data put — blocking wait for completion on this QP.
     * This ensures data is ACK'd before signal is sent. */
    if (!ishmemi_ibgda_device_emit_direct_wqe_blocking(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                       dst, nbytes, pe))
        return false;

    /* Step 2: Signal — 8-byte RDMA WRITE with INLINE DATA on same QP.
     * Same QP guarantees: signal WQE is processed AFTER data WQE.
     *
     * CRITICAL: Cannot use scatter/gather (laddr+lkey) for the signal value
     * because &sig_val is on GPU stack/registers — NOT in any MR.  The NIC
     * cannot DMA-read stack memory.
     *
     * Solution: MLX5 inline data mode.  Set bit 31 of byte_count in the data
     * segment, then embed the 8-byte signal value directly in the WQE.  The
     * NIC reads the data from the WQE itself (already in NIC via SQ DMA-read),
     * no separate DMA-read of source buffer needed.
     *
     * For ADD mode, use RDMA atomic FADD on the same QP. */
    if (sig_op == 0 /* ISHMEM_SIGNAL_SET */) {
        /* Build inline RDMA WRITE WQE for 8-byte signal */
        auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
        sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_cnt(*cnt_ptr);
        const uint64_t claim = atomic_cnt.fetch_add(1u);
        uint32_t sig_wqe_idx = static_cast<uint32_t>(claim);

        const uint32_t num_wqebb = desc->nic_wq_slots;
        /* SQ backpressure */
        if (ctx->vram_cq && desc->nic_cq_buf != 0 &&
            ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
            ishmemi_ibgda_device_wait_sq_slot(
                desc, static_cast<uint16_t>((sig_wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
            ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, sig_wqe_idx, num_wqebb);
        }

        volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
            desc->nic_wq_base_addr + (static_cast<size_t>(sig_wqe_idx & (num_wqebb - 1)) << 6));

        uint64_t raddr =
            desc->remote_vaddr + (reinterpret_cast<uintptr_t>(sig_addr) - ctx->heap_base);
        uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
        uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

        uint32_t wqe_ctr16 = (sig_wqe_idx & 0xFFFFu);
        constexpr uint32_t ds = 3u; /* ctrl + raddr + inline_data = 48B */

        /* Build WQE body FIRST, ctrl word LAST (fence/quiet scan safety) */
        ishmemi_ibgda_uc_store32(&wqe[1],
                                 ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
        ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u)); /* CQE on completion */
        ishmemi_ibgda_uc_store32(&wqe[3], 0);

        /* RDMA segment (16B) */
        ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);

        /* Inline data segment (16B): bit 31 of byte_count = inline flag */
        ishmemi_ibgda_uc_store_wqe_inline_u64(wqe, 8u, signal);

        /* Pad (16B) */
        ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);

        /* Ctrl word LAST */
        ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, 0x08u); /* RDMA_WRITE */

        if (desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            ishmemi_ibgda_device_publish_ready(ready_ptr, sig_wqe_idx, 1u);
        }

        /* Ordered commit + doorbell + CQ poll, as in emit_direct_wqe_blocking_one.  Wait
         * with <, not !=: a fence or quiet elsewhere may ring past this WQE and raise
         * commit beyond it, and then it is already rung. */
        {
            bool need_doorbell = true;
            if (desc->nic_wq_commit_addr != 0) {
                auto *commit_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    commit_ref(*commit_ptr);
                uint32_t cur =
                    ishmemi_ibgda_device_wait_commit(commit_ref, sig_wqe_idx, ctx, peer_ctx);
                need_doorbell = (cur == sig_wqe_idx);
            }
            if (need_doorbell) {
                ishmemi_ibgda_device_ring_doorbell(desc, wqe, sig_wqe_idx + 1u);
            }
        }

        /* Poll CQ for signal WQE completion */
        {
            const volatile void *wc_ptr =
                reinterpret_cast<const volatile void *>(desc->nic_cq_buf + 0x3Cu);
            uint16_t target_wc = static_cast<uint16_t>(sig_wqe_idx & 0xFFFFu);
            while (true) {
                uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
                if (static_cast<int16_t>(completed - target_wc) >= 0) break;
            }
        }
    } else /* ISHMEM_SIGNAL_ADD */ {
        /* Signal ADD: atomic fetch_add on same QP via amo_fetch_impl */
        int64_t dummy;
        if (!ishmemi_ibgda_device_amo_fetch_impl<int64_t, AMO_FETCH_ADD>(
                ctx, peer_ctx, reinterpret_cast<int64_t *>(sig_addr), (int64_t) 0,
                static_cast<int64_t>(signal), &dummy))
            return false;
    }
    return true;
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) sig_addr;
    (void) signal;
    (void) sig_op;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_signal_qp(
    const void *src, void *dst, size_t nbytes, uint64_t *sig_addr, uint64_t signal, int sig_op,
    int pe, uint32_t qp_idx)
{
    return ishmemi_ibgda_device_post_by_lane([&]() {
        return ishmemi_ibgda_device_post_put_signal_qp_one(src, dst, nbytes, sig_addr, signal,
                                                           sig_op, pe, qp_idx);
    });
}

/* NBI PUT + SIGNAL on specific QP.
 * Non-blocking: posts data WQE + signal WQE, returns immediately.
 * Caller must call quiet to ensure completion. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_post_put_signal_nbi_qp(
    const void *src, void *dst, size_t nbytes, uint64_t *sig_addr, uint64_t signal, int sig_op,
    int pe, uint32_t qp_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr || !ishmemi_ibgda_device_can_direct_doorbell(ctx)) return false;
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr) return false;
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    if (desc->nic_wq_base_addr == 0) return false;

    /* Post data WQE (NBI — no CQ poll) */
    if (!ishmemi_ibgda_device_emit_direct_rdma_wqe(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                   dst, nbytes, pe))
        return false;

    /* Post signal WQE on SAME QP (NBI) with INLINE DATA.
     * RC QP ordering: signal WQE is after data WQE in SQ → arrives after data.
     *
     * Uses inline data mode (bit 31 of byte_count) to embed the 8-byte signal
     * value directly in the WQE, avoiding the &sig_val stack variable issue
     * (stack memory is not in MR, NIC can't DMA-read it). */
    {
        auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            atomic_cnt(*cnt_ptr);
        const uint64_t claim = atomic_cnt.fetch_add(1u);
        uint32_t sig_wqe_idx = static_cast<uint32_t>(claim);
        const uint32_t num_wqebb = desc->nic_wq_slots;

        /* SQ backpressure */
        if (ctx->vram_cq && desc->nic_cq_buf != 0 &&
            ishmemi_ibgda_device_sq_lapped(claim, num_wqebb)) {
            ishmemi_ibgda_device_wait_sq_slot(
                desc, static_cast<uint16_t>((sig_wqe_idx - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
            ishmemi_ibgda_device_refresh_done(ctx, peer_ctx, sig_wqe_idx, num_wqebb);
        }

        volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
            desc->nic_wq_base_addr + (static_cast<size_t>(sig_wqe_idx & (num_wqebb - 1)) << 6));

        uint64_t raddr =
            desc->remote_vaddr + (reinterpret_cast<uintptr_t>(sig_addr) - ctx->heap_base);
        uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
        uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

        uint32_t wqe_ctr16 = (sig_wqe_idx & 0xFFFFu);
        constexpr uint32_t ds = 3u;

        /* Build WQE body FIRST, ctrl word LAST (fence/quiet scan safety) */
        ishmemi_ibgda_uc_store32(&wqe[1],
                                 ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds));
        ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
        ishmemi_ibgda_uc_store32(&wqe[3], 0);

        /* RDMA segment */
        ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, raddr_hi, raddr_lo, desc->rkey_be);

        /* Inline data segment: 8 bytes of signal value */
        ishmemi_ibgda_uc_store_wqe_inline_u64(wqe, 8u, signal);

        /* Pad */
        ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);

        /* Ctrl word LAST */
        ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, wqe_ctr16, 0x08u);

        /* Advance ready_pi (CAS-once, same as emit_direct_wqe_skeleton) */
        if (desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            ishmemi_ibgda_device_publish_ready(ready_ptr, sig_wqe_idx, 1u);
        }

        /* Conditional doorbell via ready_pi (safe: only verified-ready WQEs) */
        const uint32_t batch = ctx->db_batch_size;
        if (batch > 0u && (sig_wqe_idx & (batch - 1u)) == (batch - 1u) &&
            desc->nic_wq_ready_addr != 0) {
            auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
            uint32_t ready_pi =
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*ready_ptr)
                    .load(sycl::memory_order::acquire);
            uint32_t last_db = 0;
            if (desc->nic_wq_commit_addr != 0) {
                last_db = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                           sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>(
                              *reinterpret_cast<uint32_t *>(desc->nic_wq_commit_addr))
                              .load(sycl::memory_order::acquire);
            }
            if (ishmemi_ibgda_device_seq_gt(ready_pi, last_db)) {
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                volatile uint32_t *last_wqe_ptr = reinterpret_cast<volatile uint32_t *>(
                    desc->nic_wq_base_addr +
                    (static_cast<size_t>((ready_pi - 1u) & (desc->nic_wq_slots - 1u)) << 6));
                ishmemi_ibgda_device_ring_doorbell(desc, last_wqe_ptr, ready_pi);
            }
        }
    }

    return true;
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) sig_addr;
    (void) signal;
    (void) sig_op;
    (void) pe;
    (void) qp_idx;
    return false;
#endif
}

/* ====================================================================
 * bnxt_re GPU-direct WQE emission (Broadcom Thor2/BCM57xxx)
 *
 * Unlike mlx5 (big-endian WQEs + BAR0 MMIO UAR), bnxt_re uses:
 * - Little-endian WQE fields (host byte order on Intel GPU)
 * - Host-registered doorbell page (64-bit atomic store, not MMIO)
 * - MSN table for PSN tracking (at end of SQ buffer)
 * - CQE compression (ncqe=1, single CQE with con_indx)
 *
 * References: rocSHMEM queue_pair_bnxt.cpp
 * ==================================================================== */

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_can_bnxt_direct(
    const ishmemi_ibgda_device_context_t *ctx)
{
#if ISHMEMI_IBGDA_NIC_BNXT
#ifdef __SYCL_DEVICE_ONLY__
    if (ctx == nullptr) return false;
    constexpr uint32_t required =
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY | ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE |
        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_BNXT_DV_READY | ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED;
    return (ctx->flags & required) == required && ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT;
#else
    (void) ctx;
    return false;
#endif
#else  /* !ISHMEMI_IBGDA_NIC_BNXT */
    (void) ctx;
    return false;
#endif /* ISHMEMI_IBGDA_NIC_BNXT */
}

/*
 * bnxt_re SQ tail management with epoch tracking.
 * SQ is a circular buffer of `depth` 64B WQE slots.
 * epoch toggles on each wrap → doorbell encodes epoch for ordering.
 *
 * Returns the slot index to fill and updates tail/epoch atomically.
 */
#if ISHMEMI_IBGDA_NIC_BNXT
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE uint32_t
ishmemi_ibgda_bnxt_claim_sq_slot(ishmemi_ibgda_peer_context_t *peer)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Lock-based serialization (same as rocSHMEM) */
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        lock(peer->bnxt_lock);
    while (lock.exchange(1u) != 0u) { /* spin */
    }

    /* Advance the slot by one and wrap it at the depth, toggling the epoch there (as tail % depth
     * did before the 32-bit tail wraps); bnxt_sq_tail keeps counting all posts. */
    const uint32_t slot = peer->bnxt_sq_slot;
    uint32_t next = slot + 1u;
    if (next == peer->bnxt_sq_depth) {
        next = 0;
        peer->bnxt_sq_epoch ^= 1u;
    }
    peer->bnxt_sq_slot = next;
    peer->bnxt_sq_tail = peer->bnxt_sq_tail + 1u;
    peer->bnxt_posted = 1u;

    return slot;
#else
    (void) peer;
    return 0;
#endif
}

ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE void ishmemi_ibgda_bnxt_release_sq_lock(
    ishmemi_ibgda_peer_context_t *peer)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        lock(peer->bnxt_lock);
    lock.store(0u, sycl::memory_order::release);
#else
    (void) peer;
#endif
}

/*
 * Fill MSN table entry for the current message.
 * PSN tracks per-packet sequencing for multi-packet messages.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE void ishmemi_ibgda_bnxt_fill_msn(
    ishmemi_ibgda_peer_context_t *peer, uint32_t wqe_idx, uint32_t nbytes)
{
#ifdef __SYCL_DEVICE_ONLY__
    uint32_t mtu = peer->bnxt_mtu;
    if (mtu == 0) mtu = 4096;
    uint32_t npkts = (nbytes + mtu - 1) / mtu;
    if (npkts == 0) npkts = 1;

    uint32_t msn = peer->bnxt_msn;
    uint32_t psn = peer->bnxt_psn;
    uint32_t nxt_psn = psn + npkts;

    /* MSN table entry: encodes start_idx + PSN for completion tracking */
    if (peer->bnxt_msntbl_addr != 0 && peer->bnxt_msn_tbl_sz > 0) {
        volatile ishmemi_ibgda_bnxt_msns_t *tbl =
            reinterpret_cast<volatile ishmemi_ibgda_bnxt_msns_t *>(peer->bnxt_msntbl_addr);
        uint32_t msn_idx = msn & (peer->bnxt_msn_tbl_sz - 1u);

        uint32_t idx_lo = (wqe_idx & 0xFFu);
        uint32_t idx_hi = ((wqe_idx >> 8) & 0xFFu);

        tbl[msn_idx].start_idx_next_psn = (idx_lo << 24u) | (nxt_psn & 0x00FFFFFFu);
        tbl[msn_idx].start_idx_psn = (idx_hi << 24u) | (psn & 0x00FFFFFFu);
    }

    peer->bnxt_psn = nxt_psn;
    peer->bnxt_msn = msn + 1;
#else
    (void) peer;
    (void) wqe_idx;
    (void) nbytes;
#endif
}

/*
 * Ring bnxt_re doorbell: 64-bit atomic store to host-registered DBR page.
 * This is fundamentally different from mlx5's BAR0 MMIO write.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE void ishmemi_ibgda_bnxt_ring_doorbell(
    ishmemi_ibgda_peer_context_t *peer)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (peer->bnxt_dbr_addr == 0) return;

    uint32_t tail = peer->bnxt_sq_tail;
    uint32_t index = tail & 0x00FFFFFFu;
    uint32_t epoch = peer->bnxt_sq_epoch & 0x03u;
    uint32_t qpid = peer->sq_num & 0x000FFFFFu;

    uint64_t db = 0;
    db |= static_cast<uint64_t>(index);
    db |= static_cast<uint64_t>(epoch) << 24u;
    db |= static_cast<uint64_t>(qpid) << 25u;
    db |= static_cast<uint64_t>(ISHMEMI_IBGDA_BNXT_DB_TYPE_SQ) << 60u;
    db |= (1ULL << 62u); /* valid bit */

    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    volatile uint64_t *dbr = reinterpret_cast<volatile uint64_t *>(peer->bnxt_dbr_addr);
    /* 64-bit atomic store — bnxt_re reads this via DMA, not MMIO */
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        atomic_dbr(*const_cast<uint64_t *>(dbr));
    atomic_dbr.store(db);
#else
    (void) peer;
#endif
}

/*
 * Poll bnxt_re CQ until a specific WQE completes.
 * bnxt CQ uses ncqe=1 (CQE compression): a single CQE entry is overwritten.
 * con_indx field (bits[15:0] of req_cqe.con_indx) = last completed WQE index.
 *
 * Unlike mlx5 where wqe_counter is at CQE offset 0x3C (big-endian),
 * bnxt con_indx is at CQE offset 0x08 (little-endian), low 16 bits.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE void ishmemi_ibgda_bnxt_poll_cq_until(
    ishmemi_ibgda_peer_context_t *peer, uint32_t target_idx)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (peer->nic_cq_buf == 0) return;

    /* con_indx is at offset 8 in the CQE (bnxt_re_req_cqe.con_indx) */
    const volatile uint32_t *con_ptr =
        reinterpret_cast<const volatile uint32_t *>(peer->nic_cq_buf + 8u);
    uint16_t target = static_cast<uint16_t>(target_idx & 0xFFFFu);

    while (true) {
        /* UC load to bypass GPU cache (NIC DMA writes CQE to host memory) */
        uint32_t raw = ishmemi_ibgda_uc_load32(con_ptr);
        uint16_t completed = static_cast<uint16_t>(raw & 0xFFFFu);
        int16_t diff = static_cast<int16_t>(completed - target);
        if (diff >= 0) break;
    }

    /* Update head for backpressure tracking */
    peer->bnxt_sq_head = target_idx + 1u;

    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#else
    (void) peer;
    (void) target_idx;
#endif
}

/*
 * Emit a bnxt_re RDMA WRITE/READ WQE directly from GPU.
 * Non-blocking (NBI) variant — does not wait for completion.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE bool
ishmemi_ibgda_device_emit_bnxt_wqe_nbi(ishmemi_ibgda_device_context_t *ctx,
                                       ishmemi_ibgda_peer_context_t *peer, uint32_t opcode,
                                       const void *local_addr, const void *remote_addr,
                                       size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (peer->nic_wq_base_addr == 0 || peer->bnxt_dbr_addr == 0 || peer->bnxt_sq_depth == 0) {
        return false;
    }

    /* Claim SQ slot (lock-based) */
    uint32_t slot = ishmemi_ibgda_bnxt_claim_sq_slot(peer);
    [[maybe_unused]] uint32_t abs_idx = peer->bnxt_sq_tail - 1u; /* just incremented by claim */

    /* Build bnxt WQE (little-endian, 64B) */
    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        peer->nic_wq_base_addr + (static_cast<size_t>(slot) << 6));

    uint8_t bnxt_opcode = (opcode == ISHMEMI_IBGDA_WQE_OP_PUT)
                              ? ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_WRITE
                              : ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_READ;

    /* Remote address translation */
    uint64_t rdma_raddr =
        peer->remote_vaddr + (reinterpret_cast<uintptr_t>(remote_addr) - ctx->heap_base);

    /* Slot 0: bsqe header (16B) */
    wqe[0] = static_cast<uint32_t>(bnxt_opcode) |
             (static_cast<uint32_t>(0x01u /* SIGNALED */) << 8u) |
             (4u << 16u); /* wqe_size = 4 slots */
    wqe[1] = 0;
    wqe[2] = 0; /* key_immd */
    wqe[3] = 0;

    /* Slot 1: rdma segment (16B) — length, rkey, remote_va (LE) */
    wqe[4] = static_cast<uint32_t>(nbytes); /* length */
    wqe[5] = peer->rkey;                    /* rkey (LE, no swap needed) */
    uint64_t rva = rdma_raddr;
    wqe[6] = static_cast<uint32_t>(rva & 0xFFFFFFFFu);
    wqe[7] = static_cast<uint32_t>(rva >> 32u);

    /* Slot 2: sge (16B) — local_va, lkey, length (LE) */
    uint64_t lva = reinterpret_cast<uint64_t>(local_addr);
    wqe[8] = static_cast<uint32_t>(lva & 0xFFFFFFFFu);
    wqe[9] = static_cast<uint32_t>(lva >> 32u);
    wqe[10] = peer->lkey; /* lkey (LE) */
    wqe[11] = static_cast<uint32_t>(nbytes);

    /* Slot 3: padding */
    wqe[12] = 0;
    wqe[13] = 0;
    wqe[14] = 0;
    wqe[15] = 0;

    /* Fill MSN table */
    ishmemi_ibgda_bnxt_fill_msn(peer, slot, static_cast<uint32_t>(nbytes));

    /* Ring doorbell */
    ishmemi_ibgda_bnxt_ring_doorbell(peer);

    /* Release SQ lock */
    ishmemi_ibgda_bnxt_release_sq_lock(peer);

    return true;
#else
    (void) ctx;
    (void) peer;
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}

/*
 * Blocking variant: posts WQE, waits for CQ completion.
 */
ISHMEM_DEVICE_ATTRIBUTES inline ISHMEMI_IBGDA_BNXT_NOINLINE bool
ishmemi_ibgda_device_emit_bnxt_wqe_blocking(ishmemi_ibgda_device_context_t *ctx,
                                            ishmemi_ibgda_peer_context_t *peer, uint32_t opcode,
                                            const void *local_addr, const void *remote_addr,
                                            size_t nbytes, int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (peer->nic_wq_base_addr == 0 || peer->bnxt_dbr_addr == 0 || peer->bnxt_sq_depth == 0 ||
        peer->nic_cq_buf == 0) {
        return false;
    }

    uint32_t slot = ishmemi_ibgda_bnxt_claim_sq_slot(peer);
    [[maybe_unused]] uint32_t abs_idx = peer->bnxt_sq_tail - 1u;

    /* Build WQE (same as NBI) */
    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        peer->nic_wq_base_addr + (static_cast<size_t>(slot) << 6));

    uint8_t bnxt_opcode = (opcode == ISHMEMI_IBGDA_WQE_OP_PUT)
                              ? ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_WRITE
                              : ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_READ;

    uint64_t rdma_raddr =
        peer->remote_vaddr + (reinterpret_cast<uintptr_t>(remote_addr) - ctx->heap_base);

    wqe[0] = static_cast<uint32_t>(bnxt_opcode) |
             (static_cast<uint32_t>(0x01u /* SIGNALED */) << 8u) | (4u << 16u);
    wqe[1] = 0;
    wqe[2] = 0;
    wqe[3] = 0;

    wqe[4] = static_cast<uint32_t>(nbytes);
    wqe[5] = peer->rkey;
    uint64_t rva = rdma_raddr;
    wqe[6] = static_cast<uint32_t>(rva & 0xFFFFFFFFu);
    wqe[7] = static_cast<uint32_t>(rva >> 32u);

    uint64_t lva = reinterpret_cast<uint64_t>(local_addr);
    wqe[8] = static_cast<uint32_t>(lva & 0xFFFFFFFFu);
    wqe[9] = static_cast<uint32_t>(lva >> 32u);
    wqe[10] = peer->lkey;
    wqe[11] = static_cast<uint32_t>(nbytes);

    wqe[12] = 0;
    wqe[13] = 0;
    wqe[14] = 0;
    wqe[15] = 0;

    ishmemi_ibgda_bnxt_fill_msn(peer, slot, static_cast<uint32_t>(nbytes));
    ishmemi_ibgda_bnxt_ring_doorbell(peer);
    ishmemi_ibgda_bnxt_release_sq_lock(peer);

    /* Poll CQ until this WQE completes */
    ishmemi_ibgda_bnxt_poll_cq_until(peer, slot);

    return true;
#else
    (void) ctx;
    (void) peer;
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    (void) pe;
    return false;
#endif
}
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

/* ================================================================
 * Sub-group cooperative NBI put.
 *
 * The WHOLE sub-group cooperates on ONE message: the leader reserves the slot
 * range with one fetch_add, every lane writes one WQE body in parallel, and
 * the leader publishes SND_DBR ONCE gated by nic_wq_commit so the doorbell
 * stays MONOTONIC across sub-groups sharing the QP.
 * ================================================================ */

/* Write a single mlx5 RDMA WQE body at a given SQ slot.  Does NOT fetch_add
 * and does NOT touch the doorbell — publish is the caller's (leader's) job. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_device_write_wqe_body(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, uint32_t opcode,
    uint32_t wqe_idx, const void *local_addr, const void *remote_addr, size_t nbytes)
{
#ifdef __SYCL_DEVICE_ONLY__
    /* Use VRAM descriptor to avoid PCIe reads */
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    const uint32_t num_wqebb = desc->nic_wq_slots;
    volatile uint32_t *wqe = reinterpret_cast<volatile uint32_t *>(
        desc->nic_wq_base_addr + (static_cast<size_t>(wqe_idx & (num_wqebb - 1)) << 6));

    const uint32_t nic_opcode = (opcode == ISHMEMI_IBGDA_WQE_OP_PUT) ? 0x8u : 0x10u;
    constexpr uint32_t ds = 3u;

    uint64_t raddr =
        desc->remote_vaddr + (reinterpret_cast<uintptr_t>(remote_addr) - ctx->heap_base);
    uint32_t raddr_hi = static_cast<uint32_t>(raddr >> 32u);
    uint32_t raddr_lo = static_cast<uint32_t>(raddr & 0xFFFFFFFFu);

    uint32_t la_lo = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) & 0xFFFFFFFFu);
    uint32_t la_hi = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_addr) >> 32u);

    uint32_t wqe_ctr16 = (wqe_idx & 0xFFFFu);
    wqe[1] = ishmemi_ibgda_htobe32(((desc->sq_num & 0xFFFFFFu) << 8u) | ds);
    wqe[2] = ishmemi_ibgda_htobe32(0x08u);
    wqe[3] = 0;
    wqe[4] = ishmemi_ibgda_htobe32(raddr_hi);
    wqe[5] = ishmemi_ibgda_htobe32(raddr_lo);
    wqe[6] = desc->rkey_be;
    wqe[7] = 0;
    wqe[8] = ishmemi_ibgda_htobe32(static_cast<uint32_t>(nbytes));
    wqe[9] = desc->lkey_be;
    wqe[10] = ishmemi_ibgda_htobe32(la_hi);
    wqe[11] = ishmemi_ibgda_htobe32(la_lo);
    wqe[12] = 0;
    wqe[13] = 0;
    wqe[14] = 0;
    wqe[15] = 0;
    /* Ctrl word LAST */
    wqe[0] = ishmemi_ibgda_htobe32((wqe_ctr16 << 8u) | nic_opcode);
#else
    (void) ctx;
    (void) peer_ctx;
    (void) opcode;
    (void) wqe_idx;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
#endif
}

/* ---- Generic group helpers for cooperative WQE construction ---- */

/* Get the linear lane index within any group type (sub_group or group<N>). */
template <typename Group>
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_group_lane_id(const Group &grp)
{
    if constexpr (std::is_same_v<std::decay_t<Group>, sycl::sub_group>) {
        return static_cast<uint32_t>(grp.get_local_id()[0]);
    } else {
        return static_cast<uint32_t>(grp.get_local_linear_id());
    }
}

/* Get the number of lanes (work-items) in any group type. */
template <typename Group>
ISHMEM_DEVICE_ATTRIBUTES inline uint32_t ishmemi_ibgda_group_size(const Group &grp)
{
    if constexpr (std::is_same_v<std::decay_t<Group>, sycl::sub_group>) {
        return static_cast<uint32_t>(grp.get_local_range()[0]);
    } else {
        return static_cast<uint32_t>(grp.get_local_range().size());
    }
}

/* Generic group-cooperative batch WQE construction for NBI put.
 * All items in `grp` must call this.  `peer_ctx` must already be resolved.
 * Splits the transfer into ISHMEMI_IBGDA_NBI_PUT_CHUNK_SIZE chunks, reserves
 * WQE slots in batch, each lane writes its own WQE bodies, and lane 0
 * commits + rings doorbell.  Returns true on success. */
template <typename Group>
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_put_nbi_batch(
    ishmemi_ibgda_device_context_t *ctx, ishmemi_ibgda_peer_context_t *peer_ctx, const void *src,
    void *dst, size_t nbytes, const Group &grp, bool force_db)
{
#ifdef __SYCL_DEVICE_ONLY__
    constexpr size_t chunk_size = ISHMEMI_IBGDA_NBI_PUT_CHUNK_SIZE;
    const uint32_t lane = ishmemi_ibgda_group_lane_id(grp);
    const uint32_t sz = ishmemi_ibgda_group_size(grp);
    const uint32_t num_wqes = static_cast<uint32_t>((nbytes + chunk_size - 1) / chunk_size);

    /* Use VRAM descriptor to avoid PCIe reads of host-USM peer_ctx */
    const uint32_t slot = static_cast<uint32_t>(peer_ctx - ctx->peers);
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    const uint32_t num_wqebb = desc->nic_wq_slots;

    /* Leader reserves the whole [base, base+num_wqes) slot range. */
    uint64_t claim = 0u;
    if (lane == 0u) {
        auto *cnt_ptr = ishmemi_ibgda_device_claimed_ptr(ctx, slot);
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            a(*cnt_ptr);
        claim = a.fetch_add(num_wqes);
    }

    sycl::group_barrier(grp);
    claim = sycl::group_broadcast(grp, claim, 0);
    const uint32_t base = static_cast<uint32_t>(claim);

    /* CQ backpressure: leader waits until ALL slots we will overwrite
     * have been consumed by the NIC, then broadcasts go-ahead. */
    if (ctx->vram_cq && desc->nic_cq_buf != 0 &&
        ishmemi_ibgda_device_sq_lapped(claim + num_wqes - 1u, num_wqebb)) {
        if (lane == 0u) {
            const uint32_t last = base + num_wqes - 1u;
            ishmemi_ibgda_device_wait_sq_slot(
                desc, static_cast<uint16_t>((last - num_wqebb) & 0xFFFFu), ctx, peer_ctx);
            /* As ishmemi_ibgda_device_refresh_done, for a range: refresh when it covers a
             * multiple of num_wqebb / 2. */
            const uint32_t half_mask = ~((num_wqebb >> 1) - 1u);
            if ((last & half_mask) != ((base - 1u) & half_mask)) {
                ishmemi_ibgda_device_advance_done_pi(ctx, slot, last - num_wqebb + 1u);
                ishmemi_ibgda_device_raise_commit(desc->nic_wq_commit_addr, last - num_wqebb + 1u);
            }
        }
        sycl::group_barrier(grp);
    }

    /* Each lane writes its own chunks' WQE bodies (lane-strided loop). */
    for (uint32_t w = lane; w < num_wqes; w += sz) {
        const size_t offset = static_cast<size_t>(w) * chunk_size;
        size_t this_chunk = nbytes - offset;
        if (this_chunk > chunk_size) this_chunk = chunk_size;
        const void *cl = reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(src) + offset);
        void *cr = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(dst) + offset);
        ishmemi_ibgda_device_write_wqe_body(ctx, peer_ctx, ISHMEMI_IBGDA_WQE_OP_PUT, base + w, cl,
                                            cr, this_chunk);
    }

    sycl::group_barrier(grp); /* all WQE bodies written before publish */

    /* Flush the cached WQE stores (write_wqe_body) and the source to VRAM before ready covers
     * these slots. */
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

    (void) force_db; /* the leader always rings its own WQEs once they are published */
    if (lane == 0u) {
        const uint32_t new_prod = base + num_wqes;

        /* Publish [base, new_prod) in slot order: this waits for the other
         * work-groups that claimed earlier slots, so the prefix up to new_prod is written, and
         * this leader rings it.  Before, the leader scanned ctrl words past ready and published
         * slots of other posters, whose source it could not know was visible. */
        auto *ready_ptr = reinterpret_cast<uint32_t *>(desc->nic_wq_ready_addr);
        ishmemi_ibgda_device_publish_ready(ready_ptr, base, num_wqes);

        volatile uint32_t *last_wqe = reinterpret_cast<volatile uint32_t *>(
            desc->nic_wq_base_addr + (static_cast<size_t>((new_prod - 1u) & (num_wqebb - 1)) << 6));
        ishmemi_ibgda_device_ring_doorbell(desc, last_wqe, new_prod);
    }
    /* Every work-item returns after the leader published the batch: a quiet that one of them calls
     * next waits only for published WQEs, and it must cover this call */
    sycl::group_barrier(grp);
    return true;
#else
    (void) ctx;
    (void) peer_ctx;
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) grp;
    (void) force_db;
    return false;
#endif
}

/* Sub-group cooperative single-message NBI put.
 * All lanes of the sub-group must call this with the same arguments; `active` must have the
 * same value in every lane (lanes that skip return before the sub-group barriers).  qp_id
 * selects the QP, except on bnxt and without direct doorbell, where lane 0 posts on a QP chosen
 * round-robin. */
ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_put_nbi_subgroup(
    const void *src, void *dst, size_t nbytes, int pe, uint32_t qp_id, bool active,
    const sycl::sub_group &sg, bool force_db)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (!active || nbytes == 0) return true;

    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    if (ctx == nullptr) return false;

    const bool can_direct = ishmemi_ibgda_device_can_direct_doorbell(ctx);
    if (!can_direct || ctx->nic_vendor == ISHMEMI_IBGDA_NIC_VENDOR_BNXT) {
        /* Fallback: only lane 0 submits to avoid duplicate WQEs. */
        const uint32_t fb_lane = static_cast<uint32_t>(sg.get_local_id()[0]);
        bool ok = true;
        if (fb_lane == 0u) ok = ishmemi_ibgda_device_post_put_nbi(src, dst, nbytes, pe);
        sycl::group_barrier(sg);
        return sycl::group_broadcast(sg, ok, 0);
    }

    const uint32_t nqp = ctx->num_qps_per_pe;
    const uint32_t qp_idx = (nqp <= 1u) ? 0u : (qp_id & (nqp - 1u));
    ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context_qp(ctx, pe, qp_idx);
    if (peer_ctx == nullptr) return false;

    return ishmemi_ibgda_device_put_nbi_batch(ctx, peer_ctx, src, dst, nbytes, sg, force_db);
#else
    (void) src;
    (void) dst;
    (void) nbytes;
    (void) pe;
    (void) qp_id;
    (void) active;
    (void) sg;
    (void) force_db;
    return false;
#endif
}

#endif /* ISHMEM_IBGDA_DEVICE_IMPL_H */
