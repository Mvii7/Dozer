# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# Dynarmic against ScarletNX, built by .github/workflows/jit-bench.yml only (DOZER_JIT_BENCH).
add_executable(jit_bench bench.cpp "${JIT_BENCH_HOST_OBJECT}")
target_include_directories(jit_bench PRIVATE ${JIT_BENCH_SCARLETNX_INCLUDE_DIRS})
target_link_libraries(jit_bench PRIVATE common dynarmic::dynarmic "${JIT_BENCH_SCARLETNX_LIBRARY}"
    Threads::Threads ${CMAKE_DL_LIBS} m)
target_compile_options(jit_bench PRIVATE -w)
