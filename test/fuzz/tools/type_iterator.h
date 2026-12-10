/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FUZZ_TYPE_ITERATOR_H
#define FUZZ_TYPE_ITERATOR_H

#include <utility>
#include <tuple>

/* for_each_type and for_each_type_tuple are inspired by https://stackoverflow.com/a/67013189 */

/**
 * Helper struct for invoking a template function with a set of arguments against a typelist
 *
 *  Example:
 *    auto func = []<typename T>(void *i) {
 *        T *ptr = (T *) i;
 *        std::cout << "Pointer: " << ptr << " Type: " << typeid(T).name() << std::endl;
 *    }
 *
 *    int main(int argc, char** argv) {
 *        void *p = malloc(64);
 *        for_each_type<int, char, float, double>::run<func>(p);
 *        free(p);
 *    }
 *
 *  This example will run func(p) against each of the types int, char, float, and double.
 */
template <typename... Ts>
struct for_each_type {
    template <auto FUNC, typename... ARGS>
    static constexpr void run(ARGS &&...args)
    {
        (FUNC.template operator()<Ts>(std::forward<ARGS>(args)...), ...);
    }
};

/**
 * Helper struct for invoking a template function with a set of arguments against types in a tuple
 *
 *  Example:
 *    auto func = []<typename T>(void *i) {
 *        T *ptr = (T *) i;
 *        std::cout << "Pointer: " << ptr << " Type: " << typeid(T).name() << std::endl;
 *    }
 *
 *    typedef std::tuple<int, char, float, double> custom_types
 *
 *    int main(int argc, char** argv) {
 *        void *p = malloc(64);
 *        for_each_type_tuple<custom_types>::run<func>(p);
 *        free(p);
 *    }
 *
 *  This example will run func(p) against each of the types int, char, float, and double.
 */
template <typename TUPLE, std::size_t I = 0>
struct for_each_type_tuple {
    template <auto FUNC, typename... ARGS>
    static constexpr int run(ARGS &&...args)
    {
        int ret = 0;
        /* Apply for_each_type to each type in the tuple */
        if constexpr (I < std::tuple_size_v<TUPLE>) {
            /* Invoke for index I */
            ret = (FUNC.template operator()<std::tuple_element_t<I, TUPLE>>(
                std::forward<ARGS>(args)...));
            if (ret == -1) {
                /* End early due to skipping an input */
                return -1;
            }
            /* Continue with index I+1 */
            ret =
                for_each_type_tuple<TUPLE, I + 1>::template run<FUNC>(std::forward<ARGS>(args)...);
        }

        return ret;
    }
};

/* Common type definitions */
typedef std::tuple<uint8_t, uint16_t, uint32_t, uint64_t, unsigned long long, int8_t, int16_t,
                   int32_t, int64_t, long long, float, double>
    base_types;

#endif
