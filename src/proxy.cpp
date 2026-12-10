/* Copyright (C) 2023-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "proxy.h"
#include "ishmem/err.h"
#include "runtime.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda.h"
#include <algorithm>
#endif
#include <thread>
#include <immintrin.h>
#include <accelerator.h>
#include <stdio.h>
#include <sched.h>
#include <pthread.h>
#include "proxy_func.h"

static std::thread proxy_thread;

ishmemi_cpu_info_t *ishmemi_cpu_info;

/*  the host has to be able to write the completion array and the peer_receive cell
 *  so those things must be 64 byte aligned and mapped to host memory
 *  They must be in device memory so they can be cached
 *
 *  The setup work happens in proxy_init
 *      allocation of completion array
 *      zeroing it
 *      copying pointer to ishmemi_mmap_gpu_info->ring.completions
 *      mmap the device pointer and store in global here ishmemi_ring_host_completions;
 *
 */
ishmemi_request_t *ishmemi_ring_host_sendbuf;            /* host map of send buffer */
ishmemi_ringcompletion_t *ishmemi_ring_host_completions; /* host map of completions */
ishmemi_message_t *ishmemi_msg_queue;                    /* messages to print from gpu */

#define USE_POLL_AVX 0

#if ISHMEM_ENABLE_IBGDA_BUILD

static constexpr uint64_t ISHMEMI_IBGDA_WQE_PRODUCER_SEQ_MASK = 0x00ffffffffffffffull;

/* Host-side copy of ishmemi_mmap_gpu_info->ibgda_enabled, set by
 * ishmemi_proxy_init() once ishmem_init() has resolved whether IBGDA is really
 * running.  Kept here so the poll loop does not read device-mapped memory on
 * every iteration. */
static bool ishmemi_proxy_ibgda_active = false;

/* Debug: track ATOMIC handler invocations */
static std::atomic<uint64_t> g_atomic_add_count{0};
static std::atomic<uint64_t> g_atomic_set_count{0};

static inline bool ishmemi_ibgda_wqe_sequence_matches(uint64_t producer_idx, uint32_t head)
{
    return (producer_idx & ISHMEMI_IBGDA_WQE_PRODUCER_SEQ_MASK) ==
           (static_cast<uint64_t>(head) + 1);
}

static inline uint32_t ishmemi_ibgda_wqe_opcode_from_producer(uint64_t producer_idx,
                                                              uint32_t fallback_opcode)
{
    uint32_t encoded_opcode = static_cast<uint32_t>(producer_idx >> 56);
    return encoded_opcode != ISHMEMI_IBGDA_WQE_OP_INVALID ? encoded_opcode : fallback_opcode;
}

static size_t ishmemi_ibgda_progress_staged_wq(size_t max_batch)
{
    if ((max_batch == 0) || (ishmemi_mmap_gpu_info == nullptr) ||
        !ishmemi_mmap_gpu_info->ibgda_enabled) {
        return 0;
    }

    /* The host's copy: the one in gpu_info is the device's, in VRAM */
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_context();
    if ((ctx == nullptr) || (ctx->peers == nullptr) ||
        ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY) == 0) ||
        ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE) == 0) ||
        (ctx->tx_wq_stride_bytes < sizeof(ishmemi_ibgda_wqe_t))) {
        return 0;
    }

    size_t processed = 0;
    constexpr size_t MAX_NATIVE_CHAIN = 64;
    const bool use_native = ishmemi_ibgda_has_native_qps();

    /* Track last consumed producer sequence per PE to skip re-execution of
     * non-idempotent ATOMIC_ADD operations. Re-execution of PUT/SET is
     * harmless (idempotent), but we NEED re-execution to happen because
     * the ibv_post_send doorbell MMIO write forces prior stores (tx_wq_head)
     * to become globally visible to the GPU. */
    static uint64_t last_atomic_seq[256] = {};

    for (uint32_t pe = 0; (pe < ctx->n_pes) && (processed < max_batch); ++pe) {
        ishmemi_ibgda_peer_context_t *peer_ctx = &ctx->peers[pe * ctx->num_qps_per_pe];
        if ((peer_ctx->tx_wq_slots == 0) || (peer_ctx->tx_wq_base_addr == 0) ||
            (peer_ctx->tx_wq_head_addr == 0) || (peer_ctx->tx_wq_tail_addr == 0)) {
            continue;
        }

        auto *tx_wq_head = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_head_addr);
        auto *tx_wq_base = reinterpret_cast<uint8_t *>(peer_ctx->tx_wq_base_addr);

        uint32_t local_head = __atomic_load_n(tx_wq_head, __ATOMIC_ACQUIRE);
        while (processed < max_batch) {
            uint32_t head = local_head;
            /*
             * Per-slot readiness via acquire-load of producer_idx. The low bits
             * carry the 1-based producer sequence; the high byte carries the
             * opcode. The encoded opcode is used because the standalone opcode
             * field can lag behind producer_idx in host-visible memory under
             * concurrent GPU producers.
             */
            uint32_t head_slot = head % peer_ctx->tx_wq_slots;
            uint8_t *head_base =
                tx_wq_base + (static_cast<size_t>(head_slot) * ctx->tx_wq_stride_bytes);
            auto *head_ptr = reinterpret_cast<ishmemi_ibgda_wqe_t *>(head_base);
            uint64_t head_producer_idx = __atomic_load_n(&head_ptr->producer_idx, __ATOMIC_ACQUIRE);
            if (!ishmemi_ibgda_wqe_sequence_matches(head_producer_idx, head)) {
                break; /* slot at head not yet published by the GPU */
            }

            if (use_native) {
                const size_t remaining = max_batch - processed;
                const size_t chain_cap = std::min(MAX_NATIVE_CHAIN, remaining);

                ishmemi_ibgda_wqe_t chain[MAX_NATIVE_CHAIN] = {};
                size_t chain_count = 0;

                for (; chain_count < chain_cap; ++chain_count) {
                    const uint32_t cur_head = head + static_cast<uint32_t>(chain_count);
                    const uint32_t cur_slot = cur_head % peer_ctx->tx_wq_slots;
                    uint8_t *cur_base =
                        tx_wq_base + (static_cast<size_t>(cur_slot) * ctx->tx_wq_stride_bytes);
                    auto *cur_ptr = reinterpret_cast<ishmemi_ibgda_wqe_t *>(cur_base);

                    /* Acquire-load producer_idx FIRST; only read the rest of the
                     * WQE once this slot is confirmed published (1-based). */
                    uint64_t cur_producer_idx =
                        __atomic_load_n(&cur_ptr->producer_idx, __ATOMIC_ACQUIRE);
                    if (!ishmemi_ibgda_wqe_sequence_matches(cur_producer_idx, cur_head)) {
                        break;
                    }
                    ishmemi_ibgda_wqe_t wqe = *cur_ptr;
                    wqe.opcode =
                        ishmemi_ibgda_wqe_opcode_from_producer(cur_producer_idx, wqe.opcode);

                    if ((wqe.remote_pe < 0) || (wqe.remote_pe >= ishmemi_n_pes) ||
                        (wqe.remote_pe != static_cast<int>(pe))) {
                        break;
                    }
                    if ((wqe.opcode != ISHMEMI_IBGDA_WQE_OP_PUT) &&
                        (wqe.opcode != ISHMEMI_IBGDA_WQE_OP_GET)) {
                        break;
                    }

                    chain[chain_count] = wqe;
                }

                if (chain_count > 0) {
                    int ret = ishmemi_ibgda_native_post_rdma_batch(static_cast<int>(pe), chain,
                                                                   chain_count);
                    if (ret != 0) {
                        ishmemi_cpu_info->proxy_state = EXIT;
                        ISHMEM_ERROR_MSG(
                            "ibgda staged WQE native batch post failed pe=%u count=%zu ret=%d\n",
                            pe, chain_count, ret);
                        ishmemi_runtime->abort(ret, "Exiting application");
                        return processed;
                    }

                    for (size_t i = 0; i < chain_count; ++i) {
                        uint32_t done_head = head + static_cast<uint32_t>(i);
                        uint32_t done_slot = done_head % peer_ctx->tx_wq_slots;
                        uint8_t *done_base =
                            tx_wq_base + (static_cast<size_t>(done_slot) * ctx->tx_wq_stride_bytes);
                        auto *done_ptr = reinterpret_cast<ishmemi_ibgda_wqe_t *>(done_base);
                        done_ptr->opcode = ISHMEMI_IBGDA_WQE_OP_INVALID;
                    }

                    __atomic_store_n(tx_wq_head, head + static_cast<uint32_t>(chain_count),
                                     __ATOMIC_RELEASE);
                    local_head = head + static_cast<uint32_t>(chain_count);
                    ishmemi_ibgda_record_proxy_staged_processed(chain_count);
                    processed += chain_count;
                    continue;
                }
            }

            uint32_t slot = head % peer_ctx->tx_wq_slots;
            uint8_t *slot_base = tx_wq_base + (static_cast<size_t>(slot) * ctx->tx_wq_stride_bytes);
            auto *wqe_ptr = reinterpret_cast<ishmemi_ibgda_wqe_t *>(slot_base);
            ishmemi_ibgda_wqe_t wqe = *wqe_ptr;

            uint64_t producer_idx = __atomic_load_n(&wqe_ptr->producer_idx, __ATOMIC_ACQUIRE);
            if (!ishmemi_ibgda_wqe_sequence_matches(producer_idx, head)) {
                break;
            }
            wqe.opcode = ishmemi_ibgda_wqe_opcode_from_producer(producer_idx, wqe.opcode);

            ishmemi_request_t req = {};
            req.dest_pe = wqe.remote_pe;
            req.type = UINT8;
            req.nelems = static_cast<size_t>(wqe.nbytes);

            if ((wqe.remote_pe < 0) || (wqe.remote_pe >= ishmemi_n_pes)) {
                /* The sequence is published but remote_pe is not yet plausible:
                 * retry instead of advancing head and silently dropping the slot. */
                break;
            }

            if (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_PUT) {
                req.op = PUT_NBI;
                req.src = reinterpret_cast<const void *>(wqe.local_addr);
                req.dst = reinterpret_cast<void *>(wqe.remote_addr);
            } else if (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_GET) {
                req.op = GET_NBI;
                req.src = reinterpret_cast<const void *>(wqe.remote_addr);
                req.dst = reinterpret_cast<void *>(wqe.local_addr);
            } else if (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_QUIET) {
                /* Staged quiet: flush all outstanding RDMA ops so the data is
                 * visible at the remote side, then advance head. The GPU is
                 * spinning on tx_wq_head passing this slot. */
                if (use_native) {
                    if (ishmemi_ibgda_native_flush() != 0) {
                        fprintf(stderr, "[PROXY ERROR] native_flush failed in staged QUIET\n");
                        ishmemi_cpu_info->proxy_state = EXIT;
                        ISHMEM_ERROR_MSG("ibgda staged QUIET native_flush failed\n");
                        ishmemi_runtime->abort(-1, "Exiting application");
                        return processed;
                    }
                }
                wqe_ptr->opcode = ISHMEMI_IBGDA_WQE_OP_INVALID;
                __atomic_store_n(tx_wq_head, head + 1, __ATOMIC_RELEASE);
                local_head = head + 1;
                ishmemi_ibgda_record_proxy_staged_processed();
                processed += 1;
                continue;
            } else if (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD ||
                       wqe.opcode == ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET) {
                /* Staged atomic: flush pending RDMA WRITEs first (ordering
                 * guarantee — data must land before signal), then execute
                 * the atomic via the native QP.
                 *
                 * Re-execution guard: use producer_idx sequence as unique ID.
                 * If we already executed this atomic (same sequence), skip the
                 * RDMA operation but still advance head to maintain traffic. */
                uint64_t seq = (producer_idx & 0x00ffffffffffffffULL);
                bool already_executed = (seq <= last_atomic_seq[pe]);
                if (!already_executed) {
                    if (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD)
                        g_atomic_add_count.fetch_add(1, std::memory_order_relaxed);
                    else g_atomic_set_count.fetch_add(1, std::memory_order_relaxed);
                    if (use_native) {
                        if (ishmemi_ibgda_native_flush() != 0) {
                            fprintf(stderr,
                                    "[PROXY ERROR] native_flush failed before staged ATOMIC\n");
                            ishmemi_cpu_info->proxy_state = EXIT;
                            ISHMEM_ERROR_MSG("ibgda staged ATOMIC flush failed\n");
                            ishmemi_runtime->abort(-1, "Exiting application");
                            return processed;
                        }
                        int ret = ishmemi_ibgda_native_post_atomic64(
                            wqe.remote_pe, wqe.opcode, static_cast<uint64_t>(wqe.remote_addr),
                            wqe.atomic_val);
                        if (ret != 0) {
                            fprintf(stderr,
                                    "[PROXY ERROR] native_post_atomic64 failed pe=%d op=%u\n",
                                    wqe.remote_pe, wqe.opcode);
                            ishmemi_cpu_info->proxy_state = EXIT;
                            ISHMEM_ERROR_MSG("ibgda staged ATOMIC post failed\n");
                            ishmemi_runtime->abort(ret, "Exiting application");
                            return processed;
                        }
                    }
                    last_atomic_seq[pe] = seq;
                }
                wqe_ptr->opcode = ISHMEMI_IBGDA_WQE_OP_INVALID;
                __atomic_store_n(tx_wq_head, head + 1, __ATOMIC_RELEASE);
                local_head = head + 1;
                ishmemi_ibgda_record_proxy_staged_processed();
                processed += 1;
                continue;
            } else {
                /* Unknown opcode: retry rather than dropping the slot. */
                break;
            }

            int ret = 0;
            if (use_native) {
                ret = ishmemi_ibgda_native_post_rdma(
                    wqe.remote_pe, wqe.opcode, reinterpret_cast<const void *>(wqe.local_addr),
                    reinterpret_cast<void *>(wqe.remote_addr), static_cast<size_t>(wqe.nbytes));
            } else {
                ret = ishmemi_upcall_funcs[req.op][req.type](&req, nullptr);
            }
            if (ret != 0) {
                ishmemi_cpu_info->proxy_state = EXIT;
                ISHMEM_ERROR_MSG("ibgda staged WQE upcall failed for op=%u type=%u\n",
                                 static_cast<unsigned>(req.op), static_cast<unsigned>(req.type));
                ishmemi_runtime->abort(ret, "Exiting application");
                return processed;
            }

            wqe_ptr->opcode = ISHMEMI_IBGDA_WQE_OP_INVALID;
            __atomic_store_n(tx_wq_head, head + 1, __ATOMIC_RELEASE);
            local_head = head + 1;
            ishmemi_ibgda_record_proxy_staged_processed();
            processed += 1;
        }
    }

    if (ishmemi_ibgda_has_native_qps()) {
        /* Always poll CQ: the MMIO read generates a PCIe transaction that
         * forces prior stores (including tx_wq_head) to become globally
         * visible. Without this, the GPU may spin on a stale head. */
        ishmemi_ibgda_native_poll_cq_all();
    }

    return processed;
}

void ishmemi_ibgda_dump_atomic_counts(void)
{
    fprintf(stderr, "[ATOMIC COUNTS] ADD=%lu SET=%lu\n", (unsigned long) g_atomic_add_count.load(),
            (unsigned long) g_atomic_set_count.load());
}

/* Host-side quiet for DD=0: acquires the proxy lock, drains ALL staged WQEs,
 * then calls native_flush to wait for all CQ completions.
 * This is a fallback for when the GPU proxy ring is unreliable (L3/LMEM
 * coherence issue on Intel Xe2 dGPU prevents reliable sendwait). */
int ishmemi_ibgda_host_quiet(void)
{
    /* Acquire the proxy poll lock to prevent the proxy thread from racing.  The proxy thread
     * retakes the lock right after releasing it, so a plain spin here can lose every time:
     * announce the wait so that its poll steps aside until we hold the lock. */
    ishmemi_cpu_info->ring.host_waiting.fetch_add(1);
    while (ishmemi_cpu_info->ring.atomic_lock.exchange(1) != 0) {
        _mm_pause();
    }
    ishmemi_cpu_info->ring.host_waiting.fetch_sub(1);

    /* Drain all staged WQEs */
    size_t d;
    do {
        d = ishmemi_ibgda_progress_staged_wq(SIZE_MAX);
    } while (d > 0);

    /* Wait for all RDMA to complete */
    int ret = ishmemi_ibgda_native_flush();

    /* Release lock */
    ishmemi_cpu_info->ring.atomic_lock.store(0);

    return ret;
}

void ishmemi_cpu_ring::poll(size_t mwait_burst)
{
    int ret = 0;
    [[maybe_unused]] static uint64_t poll_miss_count = 0;
    /* A host thread waits for the lock in ishmemi_ibgda_host_quiet: let it have it */
    if (host_waiting.load(std::memory_order_relaxed) != 0) {
        _mm_pause();
        return;
    }
    int lockwasbusy = atomic_lock.exchange(1);

    if (lockwasbusy == 0) {
        const size_t max_batch = ishmemi_ibgda_proxy_batch_size();
        size_t processed = ishmemi_ibgda_progress_staged_wq(max_batch);
        ishmemi_request_t *wait_mp = &recvbuf[next_receive % RING_SIZE];

        while (processed < max_batch) {
            ishmemi_request_t *mp = &recvbuf[next_receive % RING_SIZE];  // msg
            ishmemi_request_t msg __attribute__((aligned(64)));
            ishmemi_ringcompletion_t comp;
            unsigned completion_index;
            uint16_t matchvalue = (uint16_t) next_receive;
#if USE_POLL_AVX == 1
            __m512i req = _mm512_load_epi64((uint64_t *) mp);
            _mm512_store_epi64((uint64_t *) &msg, req);
            if ((uint16_t) msg.sequence == matchvalue) {
#else
            if ((uint16_t) mp->sequence == matchvalue) {
                _mm_mfence();
                msg = *mp;
#endif
                completion_index = next_receive & (RING_SIZE - 1);
                comp.completion.sequence = next_receive & 0xffff;
                mp->op = UNDEFINED;        // These put the message into exclusive state
                mp->type = NONE;           // but doesn't seem to hurt performance
                comp.completion.lock = 1;  // it should stay locked until freed at the device
                if (msg.op > DEBUG_TEST) msg.op = DEBUG_TEST;
                if (msg.type >= ISHMEMI_TYPE_END) msg.type = NONE;
                // TODO - Enable this with a build flag
                if (0) {
                    fprintf(stderr, "[PE %d] proxy seq %d op %s type %s comp %d pe %d\n",
                            ishmemi_my_pe, msg.sequence, ishmemi_op_str[(int) msg.op],
                            ishmemi_type_str[(int) msg.type], msg.completion, msg.dest_pe);
                    fprintf(stderr, "[PE %d] target %p source %p size %ld pe %d\n", ishmemi_my_pe,
                            msg.dst, msg.src, msg.nelems, msg.dest_pe);
                    fprintf(stderr, "[PE %d] Function being called: %p\n", ishmemi_my_pe,
                            ishmemi_upcall_funcs[msg.op]);
                    fprintf(stderr, "[PE %d] Calling function [%d][%d] (%p)\n", ishmemi_my_pe,
                            msg.op, msg.type, (void *) (&ishmemi_upcall_funcs[msg.op][msg.type]));
                    fflush(stderr);
                }
                /* Before processing ordering operations (QUIET, FENCE, BARRIER),
                 * drain ALL pending IBGDA staged WQEs to ensure put_nbi/get_nbi
                 * that went through the IBGDA TX WQ are completed first.
                 * The GPU writes WQE to IBGDA TX WQ then sends QUIET via ring buffer;
                 * without this drain, the proxy may see QUIET before the WQE. */
                if (msg.op == QUIET || msg.op == QUIET_PE || msg.op == FENCE || msg.op == BARRIER ||
                    msg.op == SYNC) {
                    int spin_iters = 0;
                    bool pending;
                    do {
                        size_t drained = ishmemi_ibgda_progress_staged_wq(SIZE_MAX);
                        processed += drained;
                        pending = ishmemi_ibgda_has_pending_doorbells();
                        if (pending) {
                            _mm_pause();
                            spin_iters++;
                        }
                    } while (pending && spin_iters < 100000);

                    if (ishmemi_ibgda_has_native_qps()) {
                        ret = ishmemi_ibgda_native_flush();
                        if (ret != 0) {
                            ishmemi_cpu_info->proxy_state = EXIT;
                            ISHMEM_ERROR_MSG("ibgda native_flush failed for ordering op %s\n",
                                             ishmemi_op_str[(int) msg.op]);
                            ishmemi_runtime->abort(ret, "Exiting application");
                            break;
                        }
                        /* Fast path: when IBGDA native QPs handle all data transfers,
                         * native_flush() guarantees every outstanding RDMA is complete.
                         * Skip the runtime quiet/fence upcall (MPI_Win_flush_all /
                         * shmem_quiet + ishmemi_level_zero_sync) which adds ~1-3 us
                         * of overhead even when the runtime has no pending work.
                         * Only QUIET/QUIET_PE/FENCE benefit; BARRIER/SYNC still need
                         * the runtime for inter-PE synchronization. */
                        if (msg.op == QUIET || msg.op == QUIET_PE || msg.op == FENCE) {
                            ret = 0;
                            goto ibgda_quiet_done;
                        }
                    }
                }

                ret = ishmemi_upcall_funcs[msg.op][msg.type](&msg, &comp);
                if (ret) [[unlikely]] {
                    ishmemi_cpu_info->proxy_state = EXIT;
                    ISHMEM_ERROR_MSG("ishmemi_upcall_funcs[%s][%s] failed\n",
                                     ishmemi_op_str[(int) msg.op],
                                     ishmemi_type_str[(int) msg.type]);
                    ishmemi_runtime->abort(ret, "Exiting application");
                }
            ibgda_quiet_done:
                next_receive = next_receive + 1;
                wait_mp = &recvbuf[next_receive % RING_SIZE];
                _movdir64b((void *) &ishmemi_ring_host_completions[completion_index], &comp);
                processed += 1;
            } else {
                poll_miss_count++;
                break;
            }
        }

        /* Check host-pinned quiet request counter (DD=0 GPU quiet path).
         * GPU atomically increments quiet_request; we drain+flush and
         * update quiet_done so the GPU's spin-wait can complete. */
        {
            int *qreq = ishmemi_mmap_gpu_info->quiet_request;
            int *qdone = ishmemi_mmap_gpu_info->quiet_done;
            if (qreq != nullptr && qdone != nullptr) {
                int req = __atomic_load_n(qreq, __ATOMIC_ACQUIRE);
                int done = __atomic_load_n(qdone, __ATOMIC_RELAXED);
                if (req != done) {
                    /* Drain ALL staged WQEs, spinning on pending doorbells.
                     * Multiple GPU work-groups may publish WQEs concurrently;
                     * some producers may not have set producer_idx yet when
                     * the drain loop first scans their PE's staging queue.
                     * has_pending_doorbells() detects published-but-unconsumed
                     * entries (doorbell_record > head or head slot published),
                     * preventing premature exit that leaves orphaned WQEs. */
                    size_t d;
                    int spin_iters = 0;
                    bool pending;
                    do {
                        d = 0;
                        size_t pass;
                        do {
                            pass = ishmemi_ibgda_progress_staged_wq(SIZE_MAX);
                            d += pass;
                            processed += pass;
                        } while (pass > 0);
                        pending = ishmemi_ibgda_has_pending_doorbells();
                        if (pending && d == 0) {
                            _mm_pause();
                            spin_iters++;
                        } else {
                            spin_iters = 0;
                        }
                    } while (pending && spin_iters < 100000);
                    /* Flush native QPs — wait for all RDMA CQ completions */
                    if (ishmemi_ibgda_has_native_qps()) {
                        int fret = ishmemi_ibgda_native_flush();
                        if (fret != 0) {
                            ishmemi_cpu_info->proxy_state = EXIT;
                            ISHMEM_ERROR_MSG("native_flush failed in quiet_flag path\n");
                            ishmemi_runtime->abort(fret, "Exiting application");
                        }
                    }
                    __atomic_store_n(qdone, req, __ATOMIC_RELEASE);
                }
            }
        }

        atomic_lock.store(0);  // release lock

        if (processed == 0) {
            /*
             * With IBGDA running, do not call MPI progress from the proxy idle
             * loop: concurrent MPI_Iprobe() (proxy thread) and MPI_Barrier()
             * (application thread) can trigger MPI shm/teleport
             * assertions under heavy traffic.  Without IBGDA every transfer
             * goes through the runtime, which then has to be driven from here
             * just as the pre-IBGDA loop does.
             */
            if (!ishmemi_proxy_ibgda_active) ishmemi_runtime->progress();
            if (mwait_burst) {
                _umonitor(wait_mp);
                long unsigned when =
                    _rdtsc() +
                    2000L; /* ~1µs at 2GHz — reduced from 10000 for lower proxy latency */
                _umwait(1, when);
            }
        }
    }
}

#else /* !ISHMEM_ENABLE_IBGDA_BUILD */

/* IBGDA is not built: this is the pre-IBGDA proxy poll loop, unchanged.  It
 * handles one ring message per call, releases the ring lock before the upcall,
 * and drives runtime progress from the idle path. */
void ishmemi_cpu_ring::poll(size_t mwait_burst)
{
    int ret = 0;
    int lockwasbusy = atomic_lock.exchange(1);

    ishmemi_ringcompletion_t comp;
    unsigned completion_index;
    if (lockwasbusy == 0) {
        ishmemi_request_t *mp = &recvbuf[next_receive % RING_SIZE];  // msg
        ishmemi_request_t msg __attribute__((aligned(64)));
        uint16_t matchvalue = (uint16_t) next_receive;
#if USE_POLL_AVX == 1
        __m512i req = _mm512_load_epi64((uint64_t *) mp);
        _mm512_store_epi64((uint64_t *) &msg, req);
        if ((uint16_t) msg.sequence == matchvalue) {
#else
        if ((uint16_t) mp->sequence == matchvalue) {
            _mm_mfence();
            msg = *mp;
#endif
            completion_index = next_receive & (RING_SIZE - 1);
            comp.completion.sequence = next_receive & 0xffff;
            mp->op = UNDEFINED;        // These put the message into exclusive state
            mp->type = NONE;           // but doesn't seem to hurt performance
            atomic_lock.store(0);      // release lock
            comp.completion.lock = 1;  // it should stay locked until freed at the device
            if (msg.op > DEBUG_TEST) msg.op = DEBUG_TEST;
            if (msg.type >= ISHMEMI_TYPE_END) msg.type = NONE;
            // TODO - Enable this with a build flag
            if (0) {
                fprintf(stderr, "[PE %d] proxy seq %d op %s type %s comp %d pe %d\n", ishmemi_my_pe,
                        msg.sequence, ishmemi_op_str[(int) msg.op],
                        ishmemi_type_str[(int) msg.type], msg.completion, msg.dest_pe);
                fprintf(stderr, "[PE %d] target %p source %p size %ld pe %d\n", ishmemi_my_pe,
                        msg.dst, msg.src, msg.nelems, msg.dest_pe);
                fprintf(stderr, "[PE %d] Function being called: %p\n", ishmemi_my_pe,
                        ishmemi_upcall_funcs[msg.op]);
                fprintf(stderr, "[PE %d] Calling function [%d][%d] (%p)\n", ishmemi_my_pe, msg.op,
                        msg.type, (void *) (&ishmemi_upcall_funcs[msg.op][msg.type]));
                fflush(stderr);
            }
            ret = ishmemi_upcall_funcs[msg.op][msg.type](&msg, &comp);
            if (ret) [[unlikely]] {
                ishmemi_cpu_info->proxy_state = EXIT;
                ISHMEM_ERROR_MSG("ishmemi_upcall_funcs[%s][%s] failed\n",
                                 ishmemi_op_str[(int) msg.op], ishmemi_type_str[(int) msg.type]);
                ishmemi_runtime->abort(ret, "Exiting application");
            }
            next_receive = next_receive + 1;
            _movdir64b((void *) &ishmemi_ring_host_completions[completion_index], &comp);
        } else {
            atomic_lock.store(0);  // release lock
            ishmemi_runtime->progress();
            if (mwait_burst) {
                _umonitor(mp);
                long unsigned when = _rdtsc() + 10000L;
                _umwait(1, when);
            }
        }
    }
}

#endif /* ISHMEM_ENABLE_IBGDA_BUILD */

void host_proxy_thread(void *arg)
{
    size_t mwait_burst = ishmemi_params.MWAIT_BURST;
    while (ishmemi_cpu_info->proxy_state != EXIT) {
        ishmemi_cpu_info->ring.poll(mwait_burst);
    }

    ISHMEM_DEBUG_MSG("[proxy_thread] exiting\n");
}

int ishmemi_proxy_init()
{
    /* Type size check for local_pes (defined as uint8_t) */
    static_assert(MAX_LOCAL_PES < 0x100, "ISHMEM max local pe index cannot exceed 255");

    ishmemi_ringcompletion_t device_peer = {};
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* IBGDA can be compiled in but disabled at runtime (no NIC, no ibverbs, or
     * ISHMEM_IB_ENABLE_IBGDA=0).  In that case the GPU keeps using the plain
     * proxy ring, and everything below that is specific to IBGDA has to be
     * skipped so the run behaves exactly like a non-IBGDA build. */
    const bool ibgda_active = ishmemi_mmap_gpu_info->ibgda_enabled;
    ishmemi_proxy_ibgda_active = ibgda_active;
#endif
    ishmemi_cpu_info->proxy_state = READY;
    /*
     *      allocation of completion array
     *      allocation of sendbuf array
     *      zeroing them
     *      copying pointer to ishmemi_mmap_gpu_info->completions
     *      mmap the device pointer and store in global here ishmemi_ring_host_completions;
     */
    constexpr int CPU_STR_LEN = 4096;
    char str[CPU_STR_LEN];
    int off;

    int ret;
    ret = ishmemi_usm_alloc_host((void **) &ishmemi_ring_host_sendbuf,
                                 RING_SIZE * sizeof(ishmemi_request_t));
    ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

    ret = ishmemi_usm_alloc_host((void **) &ishmemi_msg_queue,
                                 NUM_MESSAGES * sizeof(ishmemi_message_t));
    ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

    ishmemi_mmap_gpu_info->messages = ishmemi_msg_queue;

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Allocate host-pinned quiet signaling counters for DD=0.
     * GPU accesses these via PCIe (no L3 caching) → always coherent.
     * Left unset when IBGDA is inactive: the device-side quiet then falls back
     * to the proxy ring, which is the only path that works without IBGDA (a
     * system-scope atomic RMW on host USM is not universally supported). */
    if (ibgda_active) {
        int *quiet_counters = nullptr;
        ret = ishmemi_usm_alloc_host((void **) &quiet_counters, 2 * sizeof(int));
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);
        quiet_counters[0] = 0; /* quiet_request */
        quiet_counters[1] = 0; /* quiet_done */
        ishmemi_mmap_gpu_info->quiet_request = &quiet_counters[0];
        ishmemi_mmap_gpu_info->quiet_done = &quiet_counters[1];
    }
#endif /* ISHMEM_ENABLE_IBGDA_BUILD */

    ::memset(ishmemi_ring_host_sendbuf, 0, RING_SIZE * sizeof(ishmemi_request_t));
    for (int i = 0; i < RING_SIZE; i += 1) {
        ishmemi_ring_host_sendbuf[i].op = G;
    }
    ishmemi_ring_host_completions = &ishmemi_mmap_gpu_info->completions[0];
    ::memset(ishmemi_ring_host_completions, 0, (RING_SIZE * 2) * sizeof(ishmemi_ringcompletion_t));

    /* Initialize the gpu ring object.  This is a weird operation, calling the ring constructor on
     * the host with a host mmapped pointer, for an object in device memory that will be used only
     * in SYCL code.
     */
    ishmemi_mmap_gpu_info->ring.init(ishmemi_ring_host_sendbuf, RING_SIZE,
                                     &ishmemi_gpu_info->completions[0].completion);

    /* Initialize the gpu completion object */
    ishmemi_mmap_gpu_info->completion.completions = &ishmemi_gpu_info->completions[0];
    ishmemi_mmap_gpu_info->completion.next_completion = 0;

    /* Initialize built-in completions in device memory, through the BAR only.
     *
     * Do NOT pre-seed these slots from a SYCL kernel.  The proxy signals
     * completion by writing through the BAR, which reaches LMEM but does not
     * snoop or invalidate GPU L3.  The device-side waits read them with
     * system-scope atomic loads, which bypass L3 and go to LMEM -- but only
     * while the cache line is cold.  A kernel store first pins a value in L3,
     * and from then on the device never observes the proxy's BAR writes and
     * spins forever.  BAR-only init leaves L3 cold and preserves the bypass.
     *
     * The sequence value matters as much as the path.  next_send starts at
     * RING_SIZE, so the first request to land in slot i carries sequence
     * (RING_SIZE + i) & 0xffff.  Seeding slot i with i therefore satisfies the
     * flow-control wait, which expects (my_send_index - RING_SIZE) & 0xffff,
     * on first use -- correct, since no prior occupant exists -- while still
     * mismatching the completion wait, which expects my_send_index & 0xffff.
     * One value gets both predicates right, so no first-use special case is
     * needed in the send paths. */
    for (unsigned completion_index = 0; completion_index < RING_SIZE; completion_index += 1) {
        device_peer.completion.sequence = completion_index;
        _movdir64b((void *) &ishmemi_ring_host_completions[completion_index], &device_peer);
    }
    /* Initialize allocated completions in device memory, also through the BAR only for the same
     * L3 reason as the built-in slots above. */
    for (unsigned completion_index = 0; completion_index < RING_SIZE; completion_index += 1) {
        device_peer.completion.sequence = 0x10000;
        device_peer.completion.lock = 0;
        _movdir64b((void *) &ishmemi_ring_host_completions[RING_SIZE + completion_index],
                   &device_peer);
    }
    _mm_sfence(); /* Flush WC buffers to PCIe */
    {
        /* PCIe barrier: a read from the BAR forces all prior posted writes to
         * complete, so the init values have arrived at LMEM before any GPU
         * kernel reads them. */
        volatile unsigned int pcie_barrier = ishmemi_ring_host_completions[1].completion.sequence;
        (void) pcie_barrier;
    }

    /* Initialized the cpu ring object */
    ishmemi_cpu_info->ring.init(ishmemi_ring_host_sendbuf, RING_SIZE);

    /* Initialize the upcall table.  This is a version of ishmemi_runtime->proxy_funcs
     * that has cutover functions replaced by new implementations
     * and also upcall functions that are not implemented by the runtime at all
     */
    ret = ishmemi_proxy_func_init();
    ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

    /* Spawn the proxy thread */
    /* TODO figure out what the proxy_thread affinity should be according to topology
     * the thread should be on the same socket as the PCIe to the device
     */
    /* If we want multiple proxy threads, create them here */
    proxy_thread = std::thread(host_proxy_thread, (void *) NULL);
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Auto-detect GPU's NUMA node via BDF from Level-Zero and pin proxy thread.
     * This reduces cross-NUMA memory access latency when the proxy
     * reads GPU-published WQEs from host-pinned staging buffers. */
    {
        int numa_node = -1;
        const char *gpu_bdf = ishmemi_ibgda_gpu_bdf();
        if (gpu_bdf != nullptr) {
            char numa_path[256];
            snprintf(numa_path, sizeof(numa_path), "/sys/bus/pci/devices/%s/numa_node", gpu_bdf);
            FILE *f = fopen(numa_path, "r");
            if (f) {
                if (fscanf(f, "%d", &numa_node) != 1) numa_node = -1;
                fclose(f);
            }
            if (numa_node < 0) {
                ISHMEM_DEBUG_MSG("proxy thread: could not read NUMA for GPU BDF %s\n", gpu_bdf);
            }
        }
        if (numa_node >= 0) {
            /* Parse cpulist for this NUMA node and pick one dedicated core */
            cpu_set_t numa_cpus;
            CPU_ZERO(&numa_cpus);
            char path[256];
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", numa_node);
            FILE *f = fopen(path, "r");
            if (f) {
                char buf[1024];
                if (fgets(buf, sizeof(buf), f)) {
                    char *saveptr = nullptr;
                    char *tok = strtok_r(buf, ",\n", &saveptr);
                    while (tok) {
                        int lo, hi;
                        if (sscanf(tok, "%d-%d", &lo, &hi) == 2) {
                            for (int c = lo; c <= hi; c++)
                                CPU_SET(c, &numa_cpus);
                        } else if (sscanf(tok, "%d", &lo) == 1) {
                            CPU_SET(lo, &numa_cpus);
                        }
                        tok = strtok_r(nullptr, ",\n", &saveptr);
                    }
                }
                fclose(f);

                /* Select a per-PE dedicated physical core on this NUMA node.
                 * Prefer physical cores (lower half of cpulist) over HT siblings
                 * to avoid sharing execution resources and OS scheduling noise. */
                int proxy_cpu = -1;
                int numa_cpu_count = CPU_COUNT(&numa_cpus);
                if (numa_cpu_count > 0) {
                    /* Collect physical cores: those whose HT sibling is also in
                     * this NUMA set.  On x86 with SMT, sibling pairs are
                     * typically (c, c + total_physical_cores).  Heuristic: the
                     * lower half of the sorted cpulist contains physical cores. */
                    int phys_cores[CPU_SETSIZE];
                    int n_phys = 0;
                    int half = numa_cpu_count / 2;
                    int idx = 0;
                    for (int c = 0; c < CPU_SETSIZE && idx < numa_cpu_count; c++) {
                        if (CPU_ISSET(c, &numa_cpus)) {
                            if (idx < half) phys_cores[n_phys++] = c;
                            idx++;
                        }
                    }
                    if (n_phys == 0) n_phys = numa_cpu_count; /* fallback */

                    /* Pick from the END of physical cores, offset by PE rank */
                    int offset = ishmemi_my_pe % n_phys;
                    proxy_cpu = phys_cores[n_phys - 1 - offset];
                }
                if (proxy_cpu >= 0) {
                    cpu_set_t single;
                    CPU_ZERO(&single);
                    CPU_SET(proxy_cpu, &single);
                    ret = pthread_setaffinity_np(proxy_thread.native_handle(), sizeof(cpu_set_t),
                                                 &single);
                } else {
                    ret = pthread_setaffinity_np(proxy_thread.native_handle(), sizeof(cpu_set_t),
                                                 &numa_cpus);
                }
                if (ret == 0) {
                    ISHMEM_DEBUG_MSG("proxy thread pinned to NUMA %d cpu %d (GPU BDF %s)\n",
                                     numa_node, proxy_cpu, gpu_bdf);
                    struct sched_param sp = {};
                    sp.sched_priority = 1;
                    int sret = pthread_setschedparam(proxy_thread.native_handle(), SCHED_FIFO, &sp);
                    if (sret == 0) {
                        ISHMEM_DEBUG_MSG("proxy thread elevated to SCHED_FIFO\n");
                    } else {
                        ISHMEM_DEBUG_MSG("proxy SCHED_FIFO failed (errno %d)\n", sret);
                    }
                } else {
                    ISHMEM_DEBUG_MSG("proxy thread NUMA pinning failed (errno %d)\n", ret);
                }
            }
        }
    }
#endif /* ISHMEM_ENABLE_IBGDA_BUILD */

    ret = pthread_getaffinity_np(proxy_thread.native_handle(), sizeof(cpu_set_t), &cpuset);
    if (ret != 0) {
        ISHMEM_DEBUG_MSG("can't get proxy thread affinity\n");
    } else {
        off = snprintf(str, sizeof(str), "proxy thread affinity: ");
        for (size_t i = 0; i < sizeof(cpu_set_t) * 8; i += 1) {
            if (CPU_ISSET(i, &cpuset))
                off += snprintf(str + off, sizeof(str) - static_cast<size_t>(off), "%ld, ", i);
        }
        ISHMEM_DEBUG_MSG("%s\n", str);
    }
    return 0;
fn_fail:
    return -1;
}

int ishmemi_proxy_fini()
{
    if (ishmemi_cpu_info->proxy_state == READY) {
        ishmemi_cpu_info->proxy_state = EXIT;
        proxy_thread.join();
    }
    /* Smash device's pointer to sendbuf, so we can free it
     * this will prevent any more proxy calls and cause segvs in device code if
     * any kernels are still running
     */
    if (ishmemi_mmap_gpu_info != nullptr) {
        ishmemi_mmap_gpu_info->ring.cleanup();
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ring_host_sendbuf);

#if ISHMEM_ENABLE_IBGDA_BUILD
        if (ishmemi_mmap_gpu_info->quiet_request != nullptr) {
            ISHMEMI_FREE(ishmemi_usm_free, ishmemi_mmap_gpu_info->quiet_request);
            ishmemi_mmap_gpu_info->quiet_request = nullptr;
            ishmemi_mmap_gpu_info->quiet_done = nullptr;
        }
#endif

        if (ishmemi_mmap_gpu_info->messages != nullptr) {
            ISHMEMI_FREE(ishmemi_usm_free, ishmemi_msg_queue);
            ishmemi_mmap_gpu_info->messages = nullptr;
        }
    }
    ishmemi_proxy_func_fini();
    return 0;
}
