/* Copyright (C) 2024 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "pmi_server.h"
#include "ishmem/err.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <netdb.h>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace ishmemi_pmi_server {

    /* PMI-1 protocol constants */
    static constexpr int PMI_MAXLINE = 1024;
    static constexpr int PMI_KEYLEN_MAX = 64;
    static constexpr int PMI_VALLEN_MAX = 1024;
    static constexpr const char *PMI_KVSNAME = "kvs_0";

    /* Server state */
    static std::thread server_thread;
    static std::atomic<bool> server_running{false};
    static int server_socket = -1;

    /* KVS storage */
    static std::mutex kvs_mutex;
    static std::map<std::string, std::string> kvs_store;

    /* Barrier synchronization */
    static std::barrier<> *pmi_barrier = nullptr;
    static int expected_ranks = 0;

    /* Client connections */
    static std::vector<int> client_fds;
    static std::mutex clients_mutex;
    static std::atomic<int> active_clients{0};

    /* Helper: Read a line from socket (PMI protocol uses newline-terminated commands) */
    static int readline(int fd, char *buf, int maxlen)
    {
        int n = 0;
        char c;

        while (n < maxlen - 1) {
            ssize_t rc = read(fd, &c, 1);
            if (rc <= 0) {
                if (rc == 0) break; /* EOF */
                if (errno == EINTR) continue;
                return -1;
            }
            buf[n++] = c;
            if (c == '\n') break;
        }
        buf[n] = '\0';
        return n;
    }

    static int writeline(int fd, const char *buf)
    {
        size_t len = strlen(buf);
        size_t off = 0;
        while (off < len) {
            ssize_t n = write(fd, buf + off, len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            off += static_cast<size_t>(n);
        }
        return 0;
    }

    /* Helper: Send response with debug logging */
    static void send_response(int client_fd, const char *response)
    {
        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Sending response: %s", client_fd, response);
        writeline(client_fd, response);
    }

    /* Helper: Parse key=value from PMI command */
    static bool parse_keyval(const char *str, const char *key, char *val, int vallen)
    {
        const char *pos = strstr(str, key);
        if (!pos) return false;

        pos += strlen(key);
        if (*pos != '=') return false;
        pos++;

        /* Find end of value (space or newline) */
        const char *end = pos;
        while (*end && *end != ' ' && *end != '\n')
            end++;

        size_t len = std::min(static_cast<size_t>(end - pos), static_cast<size_t>(vallen - 1));
        strncpy(val, pos, len);
        val[len] = '\0';

        return true;
    }

    /* Handle PMI_Init */
    static void handle_init(int client_fd)
    {
        char response[PMI_MAXLINE];
        snprintf(response, sizeof(response),
                 "cmd=response_to_init pmi_version=1 pmi_subversion=1 rc=0\n");
        send_response(client_fd, response);
    }

    /* Handle PMI_Get_maxes */
    static void handle_get_maxes(int client_fd)
    {
        char response[PMI_MAXLINE];
        snprintf(response, sizeof(response),
                 "cmd=maxes kvsname_max=%d keylen_max=%d vallen_max=%d rc=0\n",
                 (int) strlen(PMI_KVSNAME) + 1, PMI_KEYLEN_MAX, PMI_VALLEN_MAX);
        send_response(client_fd, response);
    }

    /* Handle PMI_Get_universe_size */
    static void handle_get_universe_size(int client_fd)
    {
        char response[PMI_MAXLINE];
        snprintf(response, sizeof(response), "cmd=universe_size size=%d rc=0\n", expected_ranks);
        send_response(client_fd, response);
    }

    /* Handle PMI_Get_appnum */
    static void handle_get_appnum(int client_fd)
    {
        char response[PMI_MAXLINE];
        snprintf(response, sizeof(response), "cmd=appnum appnum=0 rc=0\n");
        send_response(client_fd, response);
    }

    /* Handle PMI_KVS_Get_my_name */
    static void handle_kvs_get_my_name(int client_fd)
    {
        char response[PMI_MAXLINE];
        snprintf(response, sizeof(response), "cmd=my_kvsname kvsname=%s rc=0\n", PMI_KVSNAME);
        send_response(client_fd, response);
    }

    /* Handle PMI_KVS_Put */
    static void handle_kvs_put(int client_fd, const char *cmd)
    {
        char key[PMI_KEYLEN_MAX];
        char value[PMI_VALLEN_MAX];

        if (!parse_keyval(cmd, "key", key, sizeof(key)) ||
            !parse_keyval(cmd, "value", value, sizeof(value))) {
            ISHMEM_DEBUG_MSG("[PMI Server fd=%d] KVS Put failed - parse error\n", client_fd);
            writeline(client_fd, "cmd=put_result rc=-1\n");
            return;
        }

        {
            std::lock_guard<std::mutex> lock(kvs_mutex);
            kvs_store[key] = value;
        }

        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] KVS Put: %s = %s\n", client_fd, key, value);
        send_response(client_fd, "cmd=put_result rc=0\n");
    }

    /* Handle PMI_KVS_Get */
    static void handle_kvs_get(int client_fd, const char *cmd)
    {
        char key[PMI_KEYLEN_MAX];
        char response[PMI_MAXLINE];

        if (!parse_keyval(cmd, "key", key, sizeof(key))) {
            ISHMEM_DEBUG_MSG("[PMI Server fd=%d] KVS Get failed - parse error\n", client_fd);
            writeline(client_fd, "cmd=get_ack rc=-1\n");
            return;
        }

        std::string value;
        {
            std::lock_guard<std::mutex> lock(kvs_mutex);
            auto it = kvs_store.find(key);
            if (it == kvs_store.end()) {
                ISHMEM_DEBUG_MSG("[PMI Server fd=%d] KVS Get: %s = NOT FOUND\n", client_fd, key);
                writeline(client_fd, "cmd=get_result rc=-1\n");
                return;
            }
            value = it->second;
        }

        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] KVS Get: %s = %s\n", client_fd, key, value.c_str());
        snprintf(response, sizeof(response), "cmd=get_result value=%s rc=0\n", value.c_str());
        send_response(client_fd, response);
    }

    /* Handle PMI_KVS_Commit */
    static void handle_kvs_commit(int client_fd)
    {
        send_response(client_fd, "cmd=commit_result rc=0\n");
    }

    /* Handle PMI_Barrier */
    static void handle_barrier(int client_fd)
    {
        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Barrier: entering\n", client_fd);

        /* Wait at barrier for all threads */
        pmi_barrier->arrive_and_wait();

        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Barrier: released, sending ack\n", client_fd);
        send_response(client_fd, "cmd=barrier_out rc=0\n");
    }

    /* Handle PMI_Finalize */
    static void handle_finalize(int client_fd)
    {
        send_response(client_fd, "cmd=finalize_ack rc=0\n");
    }

    /* Handle a single client connection */
    static void handle_client(int client_fd)
    {
        char cmd[PMI_MAXLINE];
        active_clients++;
        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Client connected (active=%d)\n", client_fd,
                         active_clients.load());

        while (server_running.load()) {
            int n = readline(client_fd, cmd, sizeof(cmd));
            if (n <= 0) break;

            ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Received: %s", client_fd, cmd);

            /* Parse and dispatch PMI commands */
            if (strncmp(cmd, "cmd=init", 8) == 0) {
                handle_init(client_fd);
            } else if (strncmp(cmd, "cmd=get_maxes", 13) == 0) {
                handle_get_maxes(client_fd);
            } else if (strncmp(cmd, "cmd=get_universe_size", 21) == 0) {
                handle_get_universe_size(client_fd);
            } else if (strncmp(cmd, "cmd=get_appnum", 14) == 0) {
                handle_get_appnum(client_fd);
            } else if (strncmp(cmd, "cmd=get_my_kvsname", 18) == 0) {
                handle_kvs_get_my_name(client_fd);
            } else if (strncmp(cmd, "cmd=put", 7) == 0) {
                handle_kvs_put(client_fd, cmd);
            } else if (strncmp(cmd, "cmd=get", 7) == 0) {
                handle_kvs_get(client_fd, cmd);
            } else if (strncmp(cmd, "cmd=commit", 10) == 0) {
                handle_kvs_commit(client_fd);
            } else if (strncmp(cmd, "cmd=barrier_in", 14) == 0) {
                handle_barrier(client_fd);
            } else if (strncmp(cmd, "cmd=finalize", 12) == 0) {
                handle_finalize(client_fd);
                break; /* Client disconnecting */
            } else {
                ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Unknown PMI command: %s", client_fd, cmd);
            }
        }

        active_clients--;
        ISHMEM_DEBUG_MSG("[PMI Server fd=%d] Client disconnected (active=%d)\n", client_fd,
                         active_clients.load());
        close(client_fd);
    }

    /* Server thread function */
    static void server_loop()
    {
        ISHMEM_DEBUG_MSG("[PMI Server] Server loop started, waiting for connections...\n");

        while (server_running.load()) {
            struct sockaddr_in client_addr;
            socklen_t client_len = sizeof(client_addr);

            ISHMEM_DEBUG_MSG("[PMI Server] Calling accept()...\n");

            int client_fd = accept(server_socket, (struct sockaddr *) &client_addr, &client_len);
            if (client_fd < 0) {
                if (errno == EINTR || !server_running.load()) break;
                ISHMEM_DEBUG_MSG("[PMI Server] Accept failed: %s\n", strerror(errno));
                continue;
            }

            ISHMEM_DEBUG_MSG("[PMI Server] Accepted connection from client (fd=%d)\n", client_fd);

            /* Store client FD */
            {
                std::lock_guard<std::mutex> lock(clients_mutex);
                client_fds.push_back(client_fd);
            }

            /* Handle client in a new thread */
            std::thread(handle_client, client_fd).detach();
        }
    }

    /* Start the PMI server */
    int start_server(const std::string &hostname, int port, int world_size)
    {
        if (server_running.load()) {
            ISHMEM_ERROR_MSG("PMI server already running\n");
            return -1;
        }
        if (world_size <= 0) {
            ISHMEM_ERROR_MSG("Invalid PMI world_size: %d\n", world_size);
            return -1;
        }
        if (port <= 0 || port > 65535) {
            ISHMEM_ERROR_MSG("Invalid PMI port: %d\n", port);
            return -1;
        }

        expected_ranks = world_size;

        /* Initialize barrier for world_size threads */
        pmi_barrier = new std::barrier<>(world_size);
        /* Create server socket */
        server_socket = socket(AF_INET, SOCK_STREAM, 0);
        if (server_socket < 0) {
            ISHMEM_ERROR_MSG("Failed to create PMI server socket: %s\n", strerror(errno));
            return -1;
        }

        /* Set SO_REUSEADDR to allow quick restart */
        int optval = 1;
        if (setsockopt(server_socket, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval)) != 0) {
            ISHMEM_WARN_MSG("Failed to set SO_REUSEADDR on the PMI server socket: %s\n",
                            strerror(errno));
        }

        /* Bind to address */
        struct sockaddr_in server_addr;
        memset(&server_addr, 0, sizeof(server_addr));
        server_addr.sin_family = AF_INET;
        server_addr.sin_port = htons(static_cast<uint16_t>(port));

        /* Resolve hostname */
        if (hostname == "localhost" || hostname == "127.0.0.1") {
            server_addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else {
            struct hostent *he = gethostbyname(hostname.c_str());
            if (he == nullptr || he->h_addr_list == nullptr || he->h_addr_list[0] == nullptr) {
                ISHMEM_ERROR_MSG("Failed to resolve hostname %s\n", hostname.c_str());
                close(server_socket);
                return -1;
            }
            memcpy(&server_addr.sin_addr, he->h_addr_list[0], static_cast<size_t>(he->h_length));
        }

        if (bind(server_socket, (struct sockaddr *) &server_addr, sizeof(server_addr)) < 0) {
            ISHMEM_ERROR_MSG("Failed to bind PMI server to %s:%d: %s\n", hostname.c_str(), port,
                             strerror(errno));
            close(server_socket);
            return -1;
        }

        /* Listen for connections */
        if (listen(server_socket, world_size) < 0) {
            ISHMEM_ERROR_MSG("Failed to listen on PMI server socket: %s\n", strerror(errno));
            close(server_socket);
            return -1;
        }

        /* Start server thread */
        server_running.store(true);
        server_thread = std::thread(server_loop);

        ISHMEM_DEBUG_MSG("[PMI Server] *** PMI server started on %s:%d for %d ranks ***\n",
                         hostname.c_str(), port, world_size);

        return 0;
    }

    /* Stop the PMI server */
    void stop_server()
    {
        if (!server_running.load()) return;

        ISHMEM_DEBUG_MSG("PMI server stopping, waiting for %d active clients to disconnect\n",
                         active_clients.load());

        /* Wait for all clients to disconnect gracefully */
        while (active_clients.load() > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        server_running.store(false);

        /* Close server socket to unblock accept() */
        if (server_socket >= 0) {
            shutdown(server_socket, SHUT_RDWR);
            close(server_socket);
            server_socket = -1;
        }

        /* Wait for server thread to finish */
        if (server_thread.joinable()) {
            server_thread.join();
        }

        /* Clean up state */
        {
            std::lock_guard<std::mutex> lock(kvs_mutex);
            kvs_store.clear();
        }

        /* Delete barrier */
        if (pmi_barrier != nullptr) {
            delete pmi_barrier;
            pmi_barrier = nullptr;
        }

        ISHMEM_DEBUG_MSG("PMI server stopped\n");
    }

}  // namespace ishmemi_pmi_server
