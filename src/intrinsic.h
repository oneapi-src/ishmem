/* Copyright (C) 2024-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_INTRINSIC_H
#define ISHMEM_INTRINSIC_H

/* This block of code enables the Intel(R) Graphics Compiler
 * intrinsic instruction for an uncached store
 *
 * if USE_BUILTIN==1, then the intrinsic is used
 * if USE_BUILTIN==0, then the intrinsic is not used
 */

/* This enables use of the graphics compiler intrinsic for Send */
/* TODO figure out whether this is needed */
#define USE_BUILTIN 2

///////////////////////////////////////////////////////////////////////
// LSC Fence support
///////////////////////////////////////////////////////////////////////

// FS - Fence Scope
enum LSC_FS {
    LSC_FS_THREAD_GROUP,
    LSC_FS_LOCAL,
    LSC_FS_TILE,
    LSC_FS_GPU,
    LSC_FS_GPUs,
    LSC_FS_SYSTEM_RELEASE,
    LSC_FS_SYSTEM_ACQUIRE
};

// FT - Fence Type
enum LSC_FT {
    LSC_FT_DEFAULT,
    LSC_FT_EVICT,
    LSC_FT_INVALIDATE,
    LSC_FT_DISCARD,
    LSC_FT_CLEAN,
    LSC_FT_L3
};

SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_fence_global_untyped(
    enum LSC_FS scope, enum LSC_FT flushType);  // Mem Port - UGM
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_fence_global_untyped_cross_tile(
    enum LSC_FS scope, enum LSC_FT flushType);  // Mem Port - UGML
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_fence_global_typed(
    enum LSC_FS scope, enum LSC_FT flushType);                           // Mem Port - TGM
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_fence_local();            // Mem Port - SLM
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_fence_evict_to_memory();  // Mem Port - UGM

enum LSC_STCC {
    LSC_STCC_DEFAULT = 0,
    LSC_STCC_L1UC_L3UC = 1,  // Override to L1 uncached and L3 uncached
    LSC_STCC_L1UC_L3WB = 2,  // Override to L1 uncached and L3 written back
    LSC_STCC_L1WT_L3UC = 3,  // Override to L1 written through and L3 uncached
    LSC_STCC_L1WT_L3WB = 4,  // Override to L1 written through and L3 written back
    LSC_STCC_L1S_L3UC = 5,   // Override to L1 streaming and L3 uncached
    LSC_STCC_L1S_L3WB = 6,   // Override to L1 streaming and L3 written back
    LSC_STCC_L1WB_L3WB = 7,  // Override to L1 written through and L3 written back
};

enum LSC_LDCC {
    LSC_LDCC_DEFAULT = 0,
    LSC_LDCC_L1UC_L3UC = 1,  // Override to L1 uncached and L3 uncached
    LSC_LDCC_L1UC_L3C = 2,   // Override to L1 uncached and L3 cached
    LSC_LDCC_L1C_L3UC = 3,   // Override to L1 cached and L3 uncached
    LSC_LDCC_L1C_L3C = 4,    // Override to L1 cached and L3 cached
    LSC_LDCC_L1S_L3UC = 5,   // Override to L1 streaming and L3 uncached
    LSC_LDCC_L1S_L3C = 6,    // Override to L1 streaming and L3 cached
    LSC_LDCC_L1IAR_L3C = 7,  // Override to L1 invalidate-after-read and L3 cached
};

#ifdef __SYCL_DEVICE_ONLY__
#define __global
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_ulong8(
    __global ulong8 *base, int immElemOff, ulong8 val, enum LSC_STCC cacheOpt);  // D64V8

SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint(__global uint32_t *base,
                                                                 int immElemOff, uint32_t val,
                                                                 enum LSC_STCC cacheOpt);  // D32
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_ulong(__global uint64_t *base,
                                                                  int immElemOff, uint64_t val,
                                                                  enum LSC_STCC cacheOpt);  // D64

/* Note there is deliberately no ushort form: IGC rejects one with "8b and 16b
 * not supported".  ishmemi_uc_load synthesizes 2-byte loads from the D32 form. */
SYCL_EXTERNAL extern "C" uint32_t __builtin_IB_lsc_load_global_uint(const __global uint32_t *base,
                                                                    int immElemOff,
                                                                    enum LSC_LDCC cacheOpt);  // D32
SYCL_EXTERNAL extern "C" uint64_t __builtin_IB_lsc_load_global_ulong(
    const __global uint64_t *base, int immElemOff, enum LSC_LDCC cacheOpt);  // D64

#endif  // end __SYCL_DEVICE_ONLY__

static inline void ucs_ulong8(ulong8 *base, ulong8 val)
{
#ifdef __SYCL_DEVICE_ONLY__
#if USE_BUILTIN == 1
    __builtin_IB_lsc_store_global_ulong8(base, 0, val, LSC_STCC_DEFAULT);
#elif USE_BUILTIN == 2  // end USE_BUILTIN start !USE_BUILTIN
    base[0][0] = val[0];
    base[0][1] = val[1];
    base[0][2] = val[2];
    base[0][3] = val[3];
    base[0][4] = val[4];
    base[0][5] = val[5];
    base[0][6] = val[6];
    __builtin_IB_lsc_fence_global_untyped(LSC_FS_SYSTEM_RELEASE, LSC_FT_EVICT);
    //    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
    base[0][7] = val[7];
    __builtin_IB_lsc_fence_global_untyped(LSC_FS_SYSTEM_RELEASE, LSC_FT_EVICT);
#else
    *base = val;
    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#endif  // end !USE_BUILTIN
#else   // end __SYCL_DEVICE_ONLY__ start !__SYCL_DEVICE_ONLY__
    *base = val;
#endif  // end !__SYCL_DEVICE_ONLY__
}

/* UC (uncached) load — bypasses GPU L1/L3 caches.
 *
 * Required wherever a poll loop observes memory that another agent wrote behind
 * this GPU's caches: a NIC doing inbound DMA under IBGDA, or a peer GPU writing
 * over IPC on a part that does not snoop L3 for such writes.  Either way the data
 * lands in LMEM without invalidating L3, so a cached read spins on a stale line
 * forever.  Which parts are affected is decided at run time and recorded in
 * info->use_uc_sync; see ishmemi_gpu_requires_uc_sync().
 *
 * Compiled unconditionally: whether the workaround is needed depends on the GPU,
 * not on whether IBGDA was built.  The body is only the LSC instruction when
 * compiling for an Intel GPU target, and a volatile load otherwise.
 *
 * This uses the IGC builtins rather than inline VISA asm on purpose.  Inline asm
 * has to spell out an execution size, and any fixed choice is wrong: written
 * "(M1, 16)" it fills only lanes 0-15, so on a SIMD32 sub-group lanes 16-31 keep
 * whatever the destination register held.  A single-lane or leader-lane caller
 * never notices, but every lane of a work_group wait/test loop calls this, and
 * the upper half then compares garbage.  The builtins are lane-correct: IGC emits
 * the load at the sub-group width the kernel was actually compiled for.
 *
 * The builtins are plain calls, so — unlike a __volatile__ asm — they do not on
 * their own keep the optimizer from hoisting the load out of a wait loop, which
 * would spin forever on a stale value.  The empty asm below is a compiler-only
 * barrier; it names no execution size and so is safe at any SIMD width. */
template <typename T>
static inline T ishmemi_uc_load(const T *ptr)
{
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    __asm__ __volatile__("" : : : "memory");
    if constexpr (sizeof(T) == 8) {
        uint64_t val = __builtin_IB_lsc_load_global_ulong(reinterpret_cast<const uint64_t *>(ptr),
                                                          0, LSC_LDCC_L1UC_L3UC);
        T result;
        __builtin_memcpy(&result, &val, sizeof(T));
        return result;
    } else if constexpr (sizeof(T) == 4) {
        uint32_t val = __builtin_IB_lsc_load_global_uint(reinterpret_cast<const uint32_t *>(ptr), 0,
                                                         LSC_LDCC_L1UC_L3UC);
        T result;
        __builtin_memcpy(&result, &val, sizeof(T));
        return result;
    } else if constexpr (sizeof(T) == 2) {
        /* No 16-bit LSC load exists, so read the naturally aligned 32-bit word
         * that contains the value and extract the half.  Reading 4 bytes from a
         * 4-byte aligned address cannot cross a page, so this cannot fault where
         * a 2-byte load would not. */
        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        uint32_t word = __builtin_IB_lsc_load_global_uint(
            reinterpret_cast<const uint32_t *>(addr & ~static_cast<uintptr_t>(3)), 0,
            LSC_LDCC_L1UC_L3UC);
        uint16_t val = static_cast<uint16_t>((addr & 2) ? (word >> 16) : (word & 0xffffu));
        T result;
        __builtin_memcpy(&result, &val, sizeof(T));
        return result;
    } else {
        /* Fallback for other sizes — use volatile load */
        return *reinterpret_cast<const volatile T *>(ptr);
    }
#else
    return *reinterpret_cast<const volatile T *>(ptr);
#endif
}

#endif
