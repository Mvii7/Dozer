#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
# build_guest.sh LLVM_BIN OUT_DIR: kernels.c as a flat AArch64 image, its symbols, and a host object.
set -eu
here=$(dirname "$0")
"$1/clang" --target=aarch64-linux-gnu -mcpu=cortex-a78c -O2 -ffreestanding -fno-pic -fno-math-errno \
    -fno-stack-protector -fno-asynchronous-unwind-tables -c "$here/kernels.c" -o "$2/guest.o"
"$1/ld.lld" -T "$here/guest.ld" "$2/guest.o" -o "$2/guest.elf"
"$1/llvm-objcopy" -O binary "$2/guest.elf" "$2/guest.bin"
"$1/llvm-nm" "$2/guest.elf" | awk '$3 ~ /^k_/ { print $3, $1 }' > "$2/guest.sym"
"$1/clang" -O2 -march=native -ffreestanding -fno-math-errno -c "$here/kernels.c" -o "$2/host.o"
