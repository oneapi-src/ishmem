/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Host-initiated RMA when IBGDA is on.
 *
 * Host APIs reach remote PEs through ishmemi_runtime->proxy_funcs, filled in by
 * the host runtime (MPI or OpenSHMEM).  With IBGDA on, the symmetric heap is
 * registered with the NIC by IBGDA, and the MPI window covers only a 1-byte
 * dummy.  This file replaces the runtime's RMA and AMO entries with versions that
 * post RDMA and RDMA atomics to that registration on dedicated host QPs.
 *
 * The proxy thread's table (ishmemi_upcall_funcs) was copied from the runtime
 * before this runs.  Its p/g and strided entries are still the runtime ones and
 * get the same replacement; its put/get/quiet entries are the proxy's own and stay.
 * Its AMO, signal and put-with-signal entries are left alone: device requests
 * reaching the proxy for those have their own native path.
 *
 * Point-to-point synchronization (test, wait_until, signal_wait_until) reads the
 * own PE's heap through its host mapping, in both tables.
 *
 * ISHMEM_IBGDA_HOST_RMA=0 skips the host QPs, so nothing here is installed.
 */

#include "accelerator.h"
#include "ibgda.h"
#include "ishmem/err.h"
#include "ishmem/util.h"
#include "memory.h"
#include "proxy_func.h"
#include "proxy_impl.h"
#include "runtime.h"

#include <cstring>
#include <immintrin.h>
#include <type_traits>
#include <vector>

namespace {
    template <typename T, ishmemi_op_t OP, bool WAIT>
    int host_put(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if constexpr (OP == P) {
            return ishmemi_ibgda_host_rma(pe, true, &val, dest, sizeof(T), true);
        } else {
            return ishmemi_ibgda_host_rma(pe, true, const_cast<T *>(src), dest, nelems * sizeof(T),
                                          WAIT);
        }
    }

    template <typename T, ishmemi_op_t OP, bool WAIT>
    int host_get(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if constexpr (OP == G) {
            T result = {};
            int ret =
                ishmemi_ibgda_host_rma(pe, false, &result, const_cast<T *>(src), sizeof(T), true);
            ishmemi_union_set_field_value<T, G>(comp->completion.ret, result);
            return ret;
        } else {
            return ishmemi_ibgda_host_rma(pe, false, dest, const_cast<T *>(src), nelems * sizeof(T),
                                          WAIT);
        }
    }

    /* IPUT/IGET/IBPUT/IBGET: one RDMA per block, then wait for all of them */
    template <typename T, ishmemi_op_t OP>
    int host_strided(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        constexpr bool is_put = (OP == IPUT || OP == IBPUT);
        if constexpr (OP == IPUT || OP == IGET) {
            bsize = 1;
        }

        T *local = is_put ? const_cast<T *>(src) : dest;
        T *remote = is_put ? dest : const_cast<T *>(src);
        const ptrdiff_t local_stride = is_put ? sst : dst;
        const ptrdiff_t remote_stride = is_put ? dst : sst;

        int ret = 0;
        for (size_t i = 0; i < nelems && ret == 0; ++i) {
            const ptrdiff_t n = static_cast<ptrdiff_t>(i);
            ret = ishmemi_ibgda_host_rma(pe, is_put, local + n * local_stride,
                                         remote + n * remote_stride, bsize * sizeof(T), false);
        }
        if (ret == 0) ret = ishmemi_ibgda_host_rma_quiet();
        return ret;
    }

    template <ishmemi_op_t OP>
    constexpr bool amo_is_nbi =
        OP == AMO_FETCH_NBI || OP == AMO_COMPARE_SWAP_NBI || OP == AMO_SWAP_NBI ||
        OP == AMO_FETCH_INC_NBI || OP == AMO_FETCH_ADD_NBI || OP == AMO_FETCH_AND_NBI ||
        OP == AMO_FETCH_OR_NBI || OP == AMO_FETCH_XOR_NBI;

    /* New value of the target given its current one */
    template <typename T, ishmemi_op_t OP>
    T amo_apply(T cur, T val, T cond)
    {
        if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
            return cur;
        } else if constexpr (OP == AMO_SET || OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
            return val;
        } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
            return (cur == cond) ? val : cur;
        } else if constexpr (OP == AMO_INC || OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
            return static_cast<T>(cur + 1);
        } else if constexpr (OP == AMO_ADD || OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI) {
            return static_cast<T>(cur + val);
        } else if constexpr (OP == AMO_AND || OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI) {
            return static_cast<T>(cur & val);
        } else if constexpr (OP == AMO_OR || OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI) {
            return static_cast<T>(cur | val);
        } else {
            static_assert(OP == AMO_XOR || OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI,
                          "Unsupported AMO");
            return static_cast<T>(cur ^ val);
        }
    }

    /* Own PE without a loopback QP: CPU atomics on the host mapping of the heap.  These
     * are not atomic with the NIC's atomics from the peers on the same word. */
    template <typename T, ishmemi_op_t OP>
    T amo_local(T *target, T val, T cond)
    {
        using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
        U *word = reinterpret_cast<U *>(ISHMEMI_DEVICE_TO_MMAP_ADDR(T, target));
        U cur = __atomic_load_n(word, __ATOMIC_SEQ_CST);
        T old;
        for (;;) {
            ::memcpy(&old, &cur, sizeof(T));
            if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) break;
            const T next = amo_apply<T, OP>(old, val, cond);
            U next_word;
            ::memcpy(&next_word, &next, sizeof(T));
            if (__atomic_compare_exchange_n(word, &cur, next_word, false, __ATOMIC_SEQ_CST,
                                            __ATOMIC_SEQ_CST))
                break;
        }
        return old;
    }

    /* Through the NIC: CAS loop on the 8-byte word holding the target, so 4-byte types
     * and every operation only need the read and compare-and-swap verbs */
    template <typename T, ishmemi_op_t OP>
    int amo_remote(int pe, T *target, T val, T cond, T *old)
    {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(target);
        void *word = reinterpret_cast<void *>(addr & ~uintptr_t(7));
        const size_t offset = addr & 7;

        uint64_t cur = 0;
        int ret = ishmemi_ibgda_host_atomic64(pe, word, false, 0, 0, &cur);
        while (ret == 0) {
            ::memcpy(old, reinterpret_cast<uint8_t *>(&cur) + offset, sizeof(T));
            const T next = amo_apply<T, OP>(*old, val, cond);
            uint64_t next_word = cur;
            ::memcpy(reinterpret_cast<uint8_t *>(&next_word) + offset, &next, sizeof(T));
            /* Unchanged word (a fetch, a failed compare): the read is the result */
            if (next_word == cur) break;

            uint64_t prev = 0;
            ret = ishmemi_ibgda_host_atomic64(pe, word, true, cur, next_word, &prev);
            if (ret == 0 && prev == cur) break;
            cur = prev;
        }
        return ret;
    }

    /* Set at install: the own PE's AMOs go over the host loopback QP */
    bool own_pe_loopback = false;

    /* Every PE's AMOs on a word, the own PE's included, go through the target's NIC
     * so they stay atomic with each other */
    template <typename T, ishmemi_op_t OP>
    int amo_any(int pe, T *target, T val, T cond, T *old)
    {
        if (pe == ishmemi_my_pe && !own_pe_loopback) {
            *old = amo_local<T, OP>(target, val, cond);
            return 0;
        }
        return amo_remote<T, OP>(pe, target, val, cond, old);
    }

    template <typename T, ishmemi_op_t OP>
    int host_amo(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        /* AMO_FETCH passes its target as src; every other AMO, AMO_FETCH_NBI included, as dst */
        T *target = (OP == AMO_FETCH) ? const_cast<T *>(src) : dest;
        if ((reinterpret_cast<uintptr_t>(target) % sizeof(T)) != 0) {
            ISHMEM_WARN_MSG("IBGDA host AMO: target %p is not naturally aligned\n", target);
            return -1;
        }

        T old = {};
        int ret = amo_any<T, OP>(pe, target, val, cond, &old);
        if (ret != 0) return ret;

        if constexpr (amo_is_nbi<OP>) {
            /* fetch may be device memory */
            ze_memory_type_t type = ZE_MEMORY_TYPE_UNKNOWN;
            if ((ishmemi_get_memory_type(fetch, &type) == 0) && (type == ZE_MEMORY_TYPE_DEVICE)) {
                return (ishmemi_copy(fetch, &old, sizeof(T)) == nullptr) ? -1 : 0;
            }
            *fetch = old;
        } else if (comp != nullptr) {
            /* Non-fetching AMOs pass no completion */
            ishmemi_union_set_field_value<T, OP>(comp->completion.ret, old);
        }
        return 0;
    }

    /* Put-with-signal: the signal is posted only once the data put has completed,
     * as on the proxy's native path.  The nbi form returns complete, which its
     * semantics allow. */
    int host_put_signal(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(uint8_t, PUT_SIGNAL);
        if (sig_op != ISHMEM_SIGNAL_SET && sig_op != ISHMEM_SIGNAL_ADD) {
            ISHMEM_WARN_MSG("IBGDA host put-with-signal: invalid sig_op %d\n", sig_op);
            return -1;
        }
        if ((reinterpret_cast<uintptr_t>(sig_addr) % sizeof(uint64_t)) != 0) {
            ISHMEM_WARN_MSG("IBGDA host put-with-signal: sig_addr %p is not aligned\n", sig_addr);
            return -1;
        }

        int ret = ishmemi_ibgda_host_rma(pe, true, const_cast<uint8_t *>(src), dest, nelems, true);
        if (ret != 0) return ret;

        uint64_t old = 0;
        if (sig_op == ISHMEM_SIGNAL_SET) {
            return amo_any<uint64_t, AMO_SET>(pe, sig_addr, signal, 0, &old);
        }
        return amo_any<uint64_t, AMO_ADD>(pe, sig_addr, signal, 0, &old);
    }

    /* Point-to-point synchronization: the ivars are on the own PE, so these are
     * CPU loads on the host mapping of the heap.  Remote updates need no local
     * progress to land there. */

    /* 1 if the ivar satisfies cmp, 0 if not, -1 for an invalid cmp */
    template <typename T>
    int sync_check(const T *ivar, int cmp, T cmp_value)
    {
        const T cur = __atomic_load_n(ISHMEMI_DEVICE_TO_MMAP_ADDR(const T, ivar), __ATOMIC_ACQUIRE);
        return ishmemi_comparison<T>(cur, cmp_value, cmp);
    }

    template <typename T>
    bool sync_in_heap(const T *ivars, size_t nelems)
    {
        if (nelems == 0 ||
            (ISHMEMI_HOST_IN_HEAP(ivars) && ISHMEMI_HOST_IN_HEAP(ivars + nelems - 1)))
            return true;
        ISHMEM_WARN_MSG("IBGDA host sync: ivars %p is not on the symmetric heap\n", ivars);
        return false;
    }

    /* Host-accessible view of a status, cmp_values or indices array: heap
     * pointers use the heap's host mapping, other device memory is staged */
    template <typename T>
    struct host_array {
        T *user = nullptr;
        T *ptr = nullptr;
        std::vector<std::remove_const_t<T>> staging;

        int init(T *p, size_t nelems, bool copy_in)
        {
            user = ptr = p;
            if (p == nullptr || nelems == 0) return 0;
            if (ISHMEMI_HOST_IN_HEAP(p)) {
                ptr = ISHMEMI_DEVICE_TO_MMAP_ADDR(T, p);
                return 0;
            }
            ze_memory_type_t type = ZE_MEMORY_TYPE_UNKNOWN;
            if (ishmemi_get_memory_type(p, &type) != 0 || type != ZE_MEMORY_TYPE_DEVICE) return 0;
            staging.resize(nelems);
            ptr = staging.data();
            if (copy_in && ishmemi_copy(staging.data(), p, nelems * sizeof(T)) == nullptr)
                return -1;
            return 0;
        }

        /* Write the first count staged entries back */
        int copy_out(size_t count)
        {
            if (staging.empty() || count == 0) return 0;
            return (ishmemi_copy(user, staging.data(), count * sizeof(T)) == nullptr) ? -1 : 0;
        }
    };

    /* TEST, WAIT */
    template <typename T, ishmemi_op_t OP>
    int host_test(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if (!sync_in_heap<T>(dest, 1)) return -1;

        int ok;
        while ((ok = sync_check<T>(dest, cmp, cmp_value)) == 0) {
            if constexpr (OP == TEST) break;
            _mm_pause();
        }
        if (ok < 0) return -1;
        if (comp != nullptr) comp->completion.ret.i = ok;
        return 0;
    }

    /* TEST_ALL, WAIT_ALL and their vector forms */
    template <typename T, ishmemi_op_t OP, bool VECTOR, bool WAIT>
    int host_test_all(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if (!sync_in_heap<T>(dest, nelems)) return -1;
        host_array<const int> st;
        host_array<const T> cv;
        if (st.init(status, nelems, true) != 0) return -1;
        if (VECTOR && cv.init(cmp_values, nelems, true) != 0) return -1;

        int all = 1;
        for (size_t i = 0; i < nelems && all == 1; ++i) {
            if (st.ptr != nullptr && st.ptr[i]) continue;
            const T value = VECTOR ? cv.ptr[i] : cmp_value;
            while ((all = sync_check<T>(&dest[i], cmp, value)) == 0) {
                if constexpr (!WAIT) break;
                _mm_pause();
            }
        }
        if (all < 0) return -1;
        if (comp != nullptr) comp->completion.ret.i = all;
        return 0;
    }

    /* TEST_ANY, WAIT_ANY and their vector forms: index of a satisfied ivar, or
     * SIZE_MAX when none is (a wait returns that only if every ivar is excluded) */
    template <typename T, ishmemi_op_t OP, bool VECTOR, bool WAIT>
    int host_test_any(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if (!sync_in_heap<T>(dest, nelems)) return -1;
        host_array<const int> st;
        host_array<const T> cv;
        if (st.init(status, nelems, true) != 0) return -1;
        if (VECTOR && cv.init(cmp_values, nelems, true) != 0) return -1;

        size_t found = SIZE_MAX;
        for (;;) {
            bool active = false;
            for (size_t i = 0; i < nelems && found == SIZE_MAX; ++i) {
                if (st.ptr != nullptr && st.ptr[i]) continue;
                active = true;
                const int ok = sync_check<T>(&dest[i], cmp, VECTOR ? cv.ptr[i] : cmp_value);
                if (ok < 0) return -1;
                if (ok) found = i;
            }
            if (!WAIT || found != SIZE_MAX || !active) break;
            _mm_pause();
        }
        if (comp != nullptr) comp->completion.ret.szt = found;
        return 0;
    }

    /* TEST_SOME, WAIT_SOME and their vector forms: number of satisfied ivars,
     * whose indices go to indices (a wait returns 0 only if every ivar is excluded) */
    template <typename T, ishmemi_op_t OP, bool VECTOR, bool WAIT>
    int host_test_some(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(T, OP);
        if (!sync_in_heap<T>(dest, nelems)) return -1;
        host_array<const int> st;
        host_array<const T> cv;
        host_array<size_t> idx;
        if (st.init(status, nelems, true) != 0) return -1;
        if (VECTOR && cv.init(cmp_values, nelems, true) != 0) return -1;
        if (idx.init(indices, nelems, false) != 0) return -1;

        size_t count = 0;
        for (;;) {
            bool active = false;
            for (size_t i = 0; i < nelems; ++i) {
                if (st.ptr != nullptr && st.ptr[i]) continue;
                active = true;
                const int ok = sync_check<T>(&dest[i], cmp, VECTOR ? cv.ptr[i] : cmp_value);
                if (ok < 0) return -1;
                if (ok) idx.ptr[count++] = i;
            }
            if (!WAIT || count != 0 || !active) break;
            _mm_pause();
        }
        if (idx.copy_out(count) != 0) return -1;
        if (comp != nullptr) comp->completion.ret.szt = count;
        return 0;
    }

    int host_signal_wait_until(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        ISHMEMI_RUNTIME_REQUEST_HELPER(uint64_t, SIGNAL_WAIT_UNTIL);
        if (!sync_in_heap<uint64_t>(sig_addr, 1)) return -1;

        const uint64_t *sig = ISHMEMI_DEVICE_TO_MMAP_ADDR(const uint64_t, sig_addr);
        uint64_t cur;
        int ok;
        while ((ok = ishmemi_comparison<uint64_t>(cur = __atomic_load_n(sig, __ATOMIC_ACQUIRE),
                                                  cmp_value, cmp)) == 0) {
            _mm_pause();
        }
        if (ok < 0) return -1;
        if (comp != nullptr) comp->completion.ret.ui64 = cur;
        return 0;
    }

    ishmemi_runtime_proxy_func_t runtime_quiet = nullptr;
    ishmemi_runtime_proxy_func_t runtime_quiet_pe = nullptr;
    ishmemi_runtime_proxy_func_t runtime_fence = nullptr;
    ishmemi_runtime_proxy_func_t runtime_barrier = nullptr;

    int host_quiet(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int ret = ishmemi_ibgda_host_rma_quiet();
        int runtime_ret = runtime_quiet(msg, comp);
        return (ret != 0) ? ret : runtime_ret;
    }

    /* The host QPs are drained as a whole: completing every PE's operations covers the one */
    int host_quiet_pe(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int ret = ishmemi_ibgda_host_rma_quiet();
        int runtime_ret = runtime_quiet_pe(msg, comp);
        return (ret != 0) ? ret : runtime_ret;
    }

    /* Host RMA and the ops still on the runtime use different channels, so a
     * fence has to complete the host QPs to keep them ordered */
    int host_fence(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int ret = ishmemi_ibgda_host_rma_quiet();
        int runtime_ret = runtime_fence(msg, comp);
        return (ret != 0) ? ret : runtime_ret;
    }

    /* Barrier = quiet + sync, and the runtime's barrier does not see the host QPs */
    int host_barrier(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int ret = ishmemi_ibgda_host_rma_quiet();
        int runtime_ret = runtime_barrier(msg, comp);
        return (ret != 0) ? ret : runtime_ret;
    }

    struct saved_entry_t {
        ishmemi_runtime_proxy_func_t **table;
        int op;
        int type;
        ishmemi_runtime_proxy_func_t fn;
    };
    std::vector<saved_entry_t> saved_entries;

    void replace_in(ishmemi_runtime_proxy_func_t **table, int op, int type,
                    ishmemi_runtime_proxy_func_t fn)
    {
        saved_entries.push_back({table, op, type, table[op][type]});
        table[op][type] = fn;
    }

    /* Runtime table only: host-initiated calls */
    void replace(int op, int type, ishmemi_runtime_proxy_func_t fn)
    {
        replace_in(ishmemi_runtime->proxy_funcs, op, type, fn);
    }

    /* Both tables: device requests that reach the proxy thread take the same path */
    void replace_both(int op, int type, ishmemi_runtime_proxy_func_t fn)
    {
        replace(op, type, fn);
        if (ishmemi_upcall_funcs != nullptr) replace_in(ishmemi_upcall_funcs, op, type, fn);
    }

    template <typename T, int TYPE>
    void replace_scalar()
    {
        replace_both(P, TYPE, host_put<T, P, true>);
        replace_both(G, TYPE, host_get<T, G, true>);
    }

    template <typename T, int TYPE, bool BLOCKED>
    void replace_strided()
    {
        replace_both(IPUT, TYPE, host_strided<T, IPUT>);
        replace_both(IGET, TYPE, host_strided<T, IGET>);
        if constexpr (BLOCKED) {
            replace_both(IBPUT, TYPE, host_strided<T, IBPUT>);
            replace_both(IBGET, TYPE, host_strided<T, IBGET>);
        }
    }

    /* Ops valid for every AMO type, floating point included */
    template <typename T, int TYPE>
    void replace_amo_std()
    {
        replace(AMO_FETCH, TYPE, host_amo<T, AMO_FETCH>);
        replace(AMO_SET, TYPE, host_amo<T, AMO_SET>);
        replace(AMO_SWAP, TYPE, host_amo<T, AMO_SWAP>);
        replace(AMO_FETCH_NBI, TYPE, host_amo<T, AMO_FETCH_NBI>);
        replace(AMO_SWAP_NBI, TYPE, host_amo<T, AMO_SWAP_NBI>);
    }

    template <typename T, int TYPE>
    void replace_amo_int()
    {
        replace_amo_std<T, TYPE>();
        replace(AMO_COMPARE_SWAP, TYPE, host_amo<T, AMO_COMPARE_SWAP>);
        replace(AMO_FETCH_INC, TYPE, host_amo<T, AMO_FETCH_INC>);
        replace(AMO_INC, TYPE, host_amo<T, AMO_INC>);
        replace(AMO_FETCH_ADD, TYPE, host_amo<T, AMO_FETCH_ADD>);
        replace(AMO_ADD, TYPE, host_amo<T, AMO_ADD>);
        replace(AMO_COMPARE_SWAP_NBI, TYPE, host_amo<T, AMO_COMPARE_SWAP_NBI>);
        replace(AMO_FETCH_INC_NBI, TYPE, host_amo<T, AMO_FETCH_INC_NBI>);
        replace(AMO_FETCH_ADD_NBI, TYPE, host_amo<T, AMO_FETCH_ADD_NBI>);
    }

    template <typename T, int TYPE>
    void replace_amo_bitwise()
    {
        replace_amo_int<T, TYPE>();
        replace(AMO_FETCH_AND, TYPE, host_amo<T, AMO_FETCH_AND>);
        replace(AMO_AND, TYPE, host_amo<T, AMO_AND>);
        replace(AMO_FETCH_OR, TYPE, host_amo<T, AMO_FETCH_OR>);
        replace(AMO_OR, TYPE, host_amo<T, AMO_OR>);
        replace(AMO_FETCH_XOR, TYPE, host_amo<T, AMO_FETCH_XOR>);
        replace(AMO_XOR, TYPE, host_amo<T, AMO_XOR>);
        replace(AMO_FETCH_AND_NBI, TYPE, host_amo<T, AMO_FETCH_AND_NBI>);
        replace(AMO_FETCH_OR_NBI, TYPE, host_amo<T, AMO_FETCH_OR_NBI>);
        replace(AMO_FETCH_XOR_NBI, TYPE, host_amo<T, AMO_FETCH_XOR_NBI>);
    }

    template <typename T, int TYPE>
    void replace_sync()
    {
        replace_both(TEST, TYPE, host_test<T, TEST>);
        replace_both(TEST_ALL, TYPE, host_test_all<T, TEST_ALL, false, false>);
        replace_both(TEST_ALL_VECTOR, TYPE, host_test_all<T, TEST_ALL_VECTOR, true, false>);
        replace_both(TEST_ANY, TYPE, host_test_any<T, TEST_ANY, false, false>);
        replace_both(TEST_ANY_VECTOR, TYPE, host_test_any<T, TEST_ANY_VECTOR, true, false>);
        replace_both(TEST_SOME, TYPE, host_test_some<T, TEST_SOME, false, false>);
        replace_both(TEST_SOME_VECTOR, TYPE, host_test_some<T, TEST_SOME_VECTOR, true, false>);
        replace_both(WAIT, TYPE, host_test<T, WAIT>);
        replace_both(WAIT_ALL, TYPE, host_test_all<T, WAIT_ALL, false, true>);
        replace_both(WAIT_ALL_VECTOR, TYPE, host_test_all<T, WAIT_ALL_VECTOR, true, true>);
        replace_both(WAIT_ANY, TYPE, host_test_any<T, WAIT_ANY, false, true>);
        replace_both(WAIT_ANY_VECTOR, TYPE, host_test_any<T, WAIT_ANY_VECTOR, true, true>);
        replace_both(WAIT_SOME, TYPE, host_test_some<T, WAIT_SOME, false, true>);
        replace_both(WAIT_SOME_VECTOR, TYPE, host_test_some<T, WAIT_SOME_VECTOR, true, true>);
    }
}  // namespace

void ishmemi_ibgda_host_rma_install(void)
{
    /* Not ready when ISHMEM_IBGDA_HOST_RMA=0 or the host QPs failed to connect */
    if (!saved_entries.empty() || !ishmemi_ibgda_host_rma_is_ready()) return;

    own_pe_loopback = ishmemi_ibgda_host_has_loopback();

    runtime_quiet = ishmemi_runtime->proxy_funcs[QUIET][NONE];
    runtime_quiet_pe = ishmemi_runtime->proxy_funcs[QUIET_PE][NONE];
    runtime_fence = ishmemi_runtime->proxy_funcs[FENCE][NONE];
    runtime_barrier = ishmemi_runtime->proxy_funcs[BARRIER][NONE];
    replace(QUIET, NONE, host_quiet);
    replace(QUIET_PE, NONE, host_quiet_pe);
    replace(FENCE, NONE, host_fence);
    replace(BARRIER, NONE, host_barrier);

    replace(PUT, UINT8, host_put<uint8_t, PUT, true>);
    replace(PUT_NBI, UINT8, host_put<uint8_t, PUT, false>);
    replace(GET, UINT8, host_get<uint8_t, GET, true>);
    replace(GET_NBI, UINT8, host_get<uint8_t, GET, false>);

    /* Same type coverage as the MPI runtime */
    replace_scalar<uint8_t, UINT8>();
    replace_scalar<uint16_t, UINT16>();
    replace_scalar<uint32_t, UINT32>();
    replace_scalar<uint64_t, UINT64>();
    replace_scalar<unsigned long long, ULONGLONG>();
    replace_scalar<float, FLOAT>();
    replace_scalar<double, DOUBLE>();

    replace_strided<uint8_t, UINT8, true>();
    replace_strided<uint16_t, UINT16, true>();
    replace_strided<uint32_t, UINT32, true>();
    replace_strided<uint64_t, UINT64, true>();
    replace_strided<unsigned long long, ULONGLONG, false>();

    replace_amo_bitwise<uint32_t, UINT32>();
    replace_amo_bitwise<uint64_t, UINT64>();
    replace_amo_bitwise<unsigned long long, ULONGLONG>();
    replace_amo_bitwise<int32_t, INT32>();
    replace_amo_bitwise<int64_t, INT64>();
    replace_amo_int<long long, LONGLONG>();
    replace_amo_std<float, FLOAT>();
    replace_amo_std<double, DOUBLE>();

    /* Signal ops map onto AMOs as in the runtimes */
    replace(SIGNAL_SET, UINT64, host_amo<uint64_t, AMO_SET>);
    replace(SIGNAL_ADD, UINT64, host_amo<uint64_t, AMO_ADD>);
    replace(PUT_SIGNAL, UINT8, host_put_signal);
    replace(PUT_SIGNAL_NBI, UINT8, host_put_signal);

    replace_sync<int32_t, INT32>();
    replace_sync<int64_t, INT64>();
    replace_sync<long long, LONGLONG>();
    replace_sync<uint32_t, UINT32>();
    replace_sync<uint64_t, UINT64>();
    replace_sync<unsigned long long, ULONGLONG>();
    replace_both(SIGNAL_WAIT_UNTIL, UINT64, host_signal_wait_until);

    ISHMEM_DEBUG_MSG("IBGDA: host-initiated RMA routed through the host QPs\n");
}

void ishmemi_ibgda_host_rma_uninstall(void)
{
    own_pe_loopback = false;
    /* The upcall table is freed by ishmemi_proxy_fini(), which runs first */
    for (auto it = saved_entries.rbegin(); it != saved_entries.rend(); ++it) {
        if (it->table == ishmemi_runtime->proxy_funcs) it->table[it->op][it->type] = it->fn;
    }
    saved_entries.clear();
}
