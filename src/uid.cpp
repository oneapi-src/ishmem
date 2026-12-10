/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "ishmemx.h"
#include "ishmem/err.h"
#include "runtime.h"
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <exception>
#include <algorithm>
#include <string>
#include <thread>
#include <chrono>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>

namespace {
    constexpr const char *ISHMEMI_DEFAULT_MPCP_SERVER_PORT = "35555";
    constexpr const char *ISHMEMI_DEFAULT_PMI_SERVER_NAME = "127.0.0.1";
    constexpr const char *ISHMEMI_DEFAULT_PMI_SERVER_PORT = "35555";

    const std::string getenv_nonempty(const char *name, const std::string &default_val = "")
    {
        const char *value = std::getenv(name);
        if (value == nullptr || value[0] == '\0') {
            return default_val;
        } else {
            return std::string(value);
        }
    }

    // MPCP implementation (for MPI backend)
    int get_uniqueid_mpcp(ishmemx_uniqueid_t *uid)
    {
        const char *rank_str = getenv("I_MPI_MPCP_SERVER_NAME");
        if (rank_str == nullptr || rank_str[0] == '\0') {
            // Try to get MASTER_ADDR as fallback
            rank_str = getenv("MASTER_ADDR");
            if (rank_str == nullptr || rank_str[0] == '\0') {
                ISHMEM_ERROR_MSG(
                    "I_MPI_MPCP_SERVER_NAME or MASTER_ADDR environment variable not set for MPCP "
                    "initialization\n");
                return -1;
            }
        }

        // Server name is expected as host only; port is appended explicitly below.
        if (strchr(rank_str, ':') != nullptr) {
            ISHMEM_ERROR_MSG(
                "I_MPI_MPCP_SERVER_NAME (or MASTER_ADDR fallback) must be host only, without "
                "port\n");
            return -1;
        }

        const char *master_port = getenv("MASTER_PORT");
        const char *mpcp_port = getenv("I_MPI_MPCP_SERVER_PORT");
        if (mpcp_port == nullptr || mpcp_port[0] == '\0') {
            mpcp_port = ISHMEMI_DEFAULT_MPCP_SERVER_PORT;
        }
        // MPCP needs a different port than MASTER_PORT.
        if (master_port != nullptr && master_port[0] != '\0' &&
            strcmp(mpcp_port, master_port) == 0) {
            ISHMEM_ERROR_MSG("I_MPI_MPCP_SERVER_PORT and MASTER_PORT cannot use the same port\n");
            return -1;
        }

        // Compose MPCP uid in host:port format for runtime consumption.
        std::string uid_str(rank_str);
        uid_str += ":";
        uid_str += mpcp_port;

        if (uid_str.size() >= sizeof(uid->uniqueid)) {
            ISHMEM_ERROR_MSG("MPCP UID is too long after formatting as host:port\n");
            return -1;
        }
        std::memcpy(uid->uniqueid, uid_str.c_str(), uid_str.size() + 1);

        return 0;
    }

    // PMI implementation (for OpenSHMEM backend)
    int get_uniqueid_pmi(ishmemx_uniqueid_t *uid)
    {
        // Explicit control for our server
        const std::string shmem_name_env = getenv_nonempty("I_SHMEM_PMI_SERVER_NAME");
        const std::string shmem_port_env = getenv_nonempty("I_SHMEM_PMI_SERVER_PORT");

        // Standard way to control PMI server address is via PMI_PORT, which is in
        // host:port format
        const std::string pmi_port_env = getenv_nonempty("PMI_PORT");

        // Torchrun sets MASTER_ADDR and MASTER_PORT for a server it runs on rank
        // 0. Use MASTER_ADDR and then either I_SHMEM_PMI_SERVER_PORT or default
        // port so we run on rank 0, but do not conflict with torchrun server.
        const std::string master_addr_env = getenv_nonempty("MASTER_ADDR");
        const std::string master_port_env = getenv_nonempty("MASTER_PORT");

        // Determine host and port
        std::string host = ISHMEMI_DEFAULT_PMI_SERVER_NAME;
        std::string port = ISHMEMI_DEFAULT_PMI_SERVER_PORT;
        if (!shmem_name_env.empty() && !shmem_port_env.empty()) {
            // Priority 1: I_SHMEM_PMI_SERVER_NAME and I_SHMEM_PMI_SERVER_PORT
            host = shmem_name_env;
            port = shmem_port_env;
        } else if (!pmi_port_env.empty()) {
            // Priority 2: PMI_PORT provides both host and port
            std::string pmi_port_full(pmi_port_env);
            size_t colon_pos = pmi_port_full.find(':');
            if (colon_pos == std::string::npos) {
                ISHMEM_ERROR_MSG("PMI_PORT must be in 'host:port' format, got: %s\n",
                                 pmi_port_env.c_str());
                return -1;
            }
            host = pmi_port_full.substr(0, colon_pos);
            port = pmi_port_full.substr(colon_pos + 1);
        } else if (!master_addr_env.empty()) {
            if (!shmem_port_env.empty()) {
                // Priority 3: MASTER_ADDR and I_SHMEM_SERVER_PORT
                host = master_addr_env;
                port = shmem_port_env;
            } else {
                // Priority 4: MASTER_ADDR and default port
                host = master_addr_env;
                port = ISHMEMI_DEFAULT_PMI_SERVER_PORT;
            }
        }

        // Validate host and port
        int port_num;
        if (host.empty()) {
            ISHMEM_ERROR_MSG("Host name for PMI server is empty\n");
            return -1;
        }
        // host name should not contain port
        if (host.find(':') != std::string::npos) {
            ISHMEM_ERROR_MSG("Host name for PMI server should not contain port, got: %s\n",
                             host.c_str());
            return -1;
        }
        try {
            port_num = std::stoi(port);
            if (port_num <= 0 || port_num > 65535) {
                ISHMEM_ERROR_MSG("Invalid port number: %d\n", port_num);
                return -1;
            }
        } catch (const std::exception &e) {
            ISHMEM_ERROR_MSG("Port must be a valid integer, got: %s\n", port.c_str());
            return -1;
        }
        // host:port cannot be the same as torchrun host:port
        if (!master_addr_env.empty() && !master_port_env.empty()) {
            if (host == master_addr_env && port == master_port_env) {
                ISHMEM_ERROR_MSG(
                    "PMI server host:port cannot be the same as torchrun MASTER_ADDR:MASTER_PORT "
                    "(%s:%s)\n",
                    master_addr_env.c_str(), master_port_env.c_str());
                return -1;
            }
        }

        // Compose PMI uid in host:port format
        std::string uid_str = host + ":" + port;

        // Check if it fits
        if (uid_str.size() >= sizeof(uid->uniqueid)) {
            ISHMEM_ERROR_MSG("PMI server address '%s' is too long (max %zu chars)\n",
                             uid_str.c_str(), sizeof(uid->uniqueid) - 1);
            return -1;
        }

        // Copy to uid
        std::memcpy(uid->uniqueid, uid_str.c_str(), uid_str.size() + 1);

        return 0;
    }
}  // namespace

// Determine the host name and port for the server (auto-detects MPI or OpenSHMEM backend)
int ishmemx_get_uniqueid(ishmemx_uniqueid_t *uid)
{
    if (uid == nullptr) {
        ISHMEM_ERROR_MSG("Error! uid is nullptr!\n");
        return -1;
    }

    // Check ISHMEM_RUNTIME to determine which backend; default to the library's compiled default.
    std::string runtime = getenv_nonempty("ISHMEM_RUNTIME", ISHMEM_DEFAULT_RUNTIME_STR);
    std::transform(runtime.begin(), runtime.end(), runtime.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    if (runtime == "OPENSHMEM") {
        return get_uniqueid_pmi(uid);
    } else if (runtime == "MPI") {
        return get_uniqueid_mpcp(uid);
    } else {
        ISHMEM_ERROR_MSG("Unknown ISHMEM_RUNTIME '%s', expected 'MPI' or 'OPENSHMEM'\n",
                         runtime.c_str());
        return -1;
    }
}
