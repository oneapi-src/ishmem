# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import sys

from utils import (
    expect_equal,
    expect_raises,
    expect_true,
    pack_int32,
    unpack_int32,
    unpack_int32_list,
)

import ishmem4py as ishmem


def main() -> int:
    version = ishmem.get_version()
    expect_true("version vendor string is populated", version.vendor_name.startswith("Intel"))
    expect_true("Intel SHMEM version is populated", bool(version.libishmem_version))
    expect_true("ishmem4py version is populated", bool(ishmem.__version__))
    expect_equal("pre-init status", ishmem.init_status(), ishmem.InitStatus.UNINITIALIZED)

    ishmem.init()
    try:
        expect_equal("post-init status", ishmem.init_status(), ishmem.InitStatus.INITIALIZED)
        expect_equal("n_pes", ishmem.n_pes(), 1)
        expect_equal("my_pe", ishmem.my_pe(), 0)

        expect_true("library name", ishmem.info_get_name().startswith("Intel"))

        buf = ishmem.buffer(16)
        zeroed = ishmem.buffer(16, zero=True)
        alias = ishmem.buffer(8, zero=True)
        try:
            buf.write(pack_int32(1, 2, 3, 4))
            expect_equal("local put/get", unpack_int32_list(buf.read(16)), [1, 2, 3, 4])
            expect_equal("buffer(zero=True) is zeroed", zeroed.read(16), b"\x00" * 16)
            expect_equal("buffer(zero=True)", alias.read(8), b"\x00" * 8)

            host_value = bytearray(4)
            ishmem.get(host_value, buf, pe=0, size=4, src_offset=8)
            expect_equal("get into host buffer", unpack_int32(host_value), 3)

            ishmem.put(buf, pack_int32(9), pe=0, dest_offset=4)
            expect_equal("put alias", unpack_int32(buf.read(4, offset=4)), 9)

            # The same transfer addressed with a slice rather than an offset.
            ishmem.put(buf[8:12], pack_int32(11), pe=0)
            expect_equal("put into a slice", unpack_int32(buf[8:12].read()), 11)

            window = ishmem.get_peer_buffer(buf, pe=0)
            expect_true("peer buffer type", window is None or window.size == buf.size)
            if window is not None:
                expect_equal("peer buffer kind", window.kind, ishmem.BufferKind.PEER)
                expect_true("peer buffer address", int(window) != 0)
                expect_equal("peer buffer contents", buf.read(4, offset=8, pe=0), pack_int32(11))
                expect_raises("host read of a peer window", ValueError, lambda: window.read(4))

            ishmem.barrier_all()
        finally:
            ishmem.free(alias)
            ishmem.free(zeroed)
            ishmem.free(buf)
    finally:
        ishmem.finalize()

    expect_equal("post-finalize status", ishmem.init_status(), ishmem.InitStatus.FINALIZED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
