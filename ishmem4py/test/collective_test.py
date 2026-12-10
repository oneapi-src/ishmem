# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import sys

from utils import expect_equal, pack_int32, unpack_int32, unpack_int32_list

import ishmem4py as ishmem


def check_team_barrier() -> None:
    team = ishmem.TEAM_SHARED
    rank = ishmem.team_my_pe(team)
    size = ishmem.team_n_pes(team)
    next_pe = ishmem.team_translate_pe(team, (rank + 1) % size, ishmem.TEAM_WORLD)
    prev_pe = ishmem.team_translate_pe(team, (rank - 1) % size, ishmem.TEAM_WORLD)
    dest = ishmem.buffer(4, zero=True)
    try:
        ishmem.barrier(team)
        for iteration, handle in enumerate((team, team.handle), start=1):
            ishmem.put(dest, pack_int32(iteration * 1000 + ishmem.my_pe()), pe=next_pe)
            # The team barrier must make the previous PE's write visible without
            # an explicit quiet or world barrier completing it for us.
            ishmem.barrier(handle)
            expect_equal(
                "team barrier completes RMA",
                unpack_int32(dest.read()),
                iteration * 1000 + prev_pe,
            )
            ishmem.sync(team)
    finally:
        ishmem.free(dest)


def check_unequal_collect() -> None:
    """A destination sized for the sum need not fit the largest count on every PE."""
    rank = ishmem.my_pe()
    npes = ishmem.n_pes()
    total = npes * (npes + 1) // 2
    src = ishmem.buffer(npes)
    dest = ishmem.buffer(total + 2, zero=True)
    try:
        src.write(bytes([rank + 1]) * npes)
        ishmem.barrier_all()
        count = ishmem.collect(dest[:-1], src, size=rank + 1, dest_offset=1)
        expect_equal("unequal collect contribution", count, rank + 1)
        expected = b"\x00" + b"".join(bytes([pe + 1]) * (pe + 1) for pe in range(npes)) + b"\x00"
        expect_equal("unequal collect result and guards", dest.read(), expected)
    finally:
        ishmem.free(dest)
        ishmem.free(src)


def main() -> int:
    ishmem.init()
    try:
        my_pe = ishmem.my_pe()
        npes = ishmem.n_pes()
        if npes < 2:
            raise RuntimeError("collective_test.py requires at least 2 PEs")

        check_team_barrier()
        check_unequal_collect()

        broadcast_src = ishmem.buffer(4)
        broadcast_dst = ishmem.buffer(4, zero=True)
        collect_src = ishmem.buffer(4)
        collect_dst = ishmem.buffer(npes * 4, zero=True)
        fcollect_dst = ishmem.buffer(npes * 4, zero=True)
        alltoall_src = ishmem.buffer(npes * 4)
        alltoall_dst = ishmem.buffer(npes * 4, zero=True)
        reduce_src = ishmem.buffer(4)
        reduce_sum_dst = ishmem.buffer(4, zero=True)
        reduce_max_dst = ishmem.buffer(4, zero=True)
        reducescatter_src = ishmem.buffer(npes * 4)
        reducescatter_dst = ishmem.buffer(4, zero=True)
        try:
            broadcast_src.write(pack_int32(1000 + my_pe))
            collect_src.write(pack_int32(my_pe))
            alltoall_src.write(pack_int32(*[(my_pe * 100) + peer for peer in range(npes)]))
            reduce_src.write(pack_int32(my_pe + 1))
            reducescatter_src.write(pack_int32(*[(my_pe + 1) * (peer + 1) for peer in range(npes)]))

            ishmem.barrier_all()
            ishmem.sync_all()

            ishmem.broadcast(broadcast_dst, broadcast_src, root=0)
            ishmem.collect(collect_dst, collect_src)
            ishmem.fcollect(fcollect_dst, collect_src)
            ishmem.alltoall(alltoall_dst, alltoall_src)
            ishmem.reduce("sum", reduce_sum_dst, reduce_src, dtype="int32")
            ishmem.reduce("max", reduce_max_dst, reduce_src, dtype="int32")
            ishmem.reducescatter(
                "sum", reducescatter_dst, reducescatter_src, dtype="int32", count=1
            )

            ishmem.barrier_all()

            expect_equal("broadcast result", unpack_int32(broadcast_dst.read(4)), 1000)
            expect_equal(
                "collect result", unpack_int32_list(collect_dst.read(npes * 4)), list(range(npes))
            )
            expect_equal(
                "fcollect result", unpack_int32_list(fcollect_dst.read(npes * 4)), list(range(npes))
            )
            expect_equal(
                "alltoall result",
                unpack_int32_list(alltoall_dst.read(npes * 4)),
                [(peer * 100) + my_pe for peer in range(npes)],
            )
            expect_equal(
                "sum reduce result", unpack_int32(reduce_sum_dst.read(4)), npes * (npes + 1) // 2
            )
            expect_equal("max reduce result", unpack_int32(reduce_max_dst.read(4)), npes)
            expect_equal(
                "reducescatter result",
                unpack_int32(reducescatter_dst.read(4)),
                (my_pe + 1) * (npes * (npes + 1) // 2),
            )
        finally:
            ishmem.free(reducescatter_dst)
            ishmem.free(reducescatter_src)
            ishmem.free(reduce_max_dst)
            ishmem.free(reduce_sum_dst)
            ishmem.free(reduce_src)
            ishmem.free(alltoall_dst)
            ishmem.free(alltoall_src)
            ishmem.free(fcollect_dst)
            ishmem.free(collect_dst)
            ishmem.free(collect_src)
            ishmem.free(broadcast_dst)
            ishmem.free(broadcast_src)
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
