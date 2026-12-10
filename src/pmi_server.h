/* Copyright (C) 2024 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_PMI_SERVER_H
#define ISHMEM_PMI_SERVER_H

#include <string>

namespace ishmemi_pmi_server {

    /* Start PMI server on rank 0
     * Returns 0 on success, -1 on failure
     *
     * Parameters:
     *   hostname - Hostname or IP address to bind to (MASTER_ADDR)
     *   port     - Port number to bind to (MASTER_PORT, default 35555)
     *   world_size - Total number of ranks in the job
     */
    int start_server(const std::string &hostname, int port, int world_size);

    /* Stop PMI server
     * Should only be called on rank 0
     */
    void stop_server();

}  // namespace ishmemi_pmi_server

#endif /* ISHMEM_PMI_SERVER_H */
