// Minimal dependency-free test helpers (no gtest; works offline).
#pragma once

#include <cstdio>

inline int& testFailures()
{
    static int failures = 0;
    return failures;
}

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n",                \
                         __FILE__, __LINE__, #cond);                         \
            ++testFailures();                                                \
        }                                                                    \
    } while (0)

#define TEST_RESULT()                                                        \
    (testFailures() == 0                                                     \
         ? (std::printf("all checks passed\n"), 0)                           \
         : (std::fprintf(stderr, "%d check(s) failed\n", testFailures()), 1))
