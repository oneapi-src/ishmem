# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

import ishmem4py as ishmem


def main() -> None:
    ishmem.init()
    try:
        version = ishmem.get_version()
        print(
            f"PE {ishmem.my_pe()} / {ishmem.n_pes()} using Intel SHMEM {version.libishmem_version}"
        )
    finally:
        ishmem.finalize()


if __name__ == "__main__":
    main()
