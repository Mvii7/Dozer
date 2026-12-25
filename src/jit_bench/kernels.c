// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Guest programs for jit_bench: built for AArch64 (run by the JITs) and for the host (reference).
// Each takes a repeat count and scratch memory and returns a value that depends on all its work.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long u64;

#ifdef __aarch64__
#define VEC(t) "+w"(t)
#else
#define VEC(t) "+x"(t)
#endif
#define NOINLINE __attribute__((noinline))

u64 k_int(u64 n, void* m) {
    u64 a = 1, b = 2, *p = m;
    for (u64 i = 0; i < 64; i++) p[i] = i;
    for (u64 i = 0; i < n; i++) {
        a += b;
        b ^= a << 3;
        a = (a >> 7) * 31 + b;
        if (a & 32) b -= 3;
        p[i & 63] = a;
        b += p[(i * 7) & 63];
    }
    return a ^ b;
}

// Data-dependent branches the host cannot predict well.
u64 k_branch(u64 n, void* m) {
    u32 x = 12345, a = 0, b = 0, c = 0;
    for (u64 i = 0; i < n; i++) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        switch (x & 7) {
        case 0: a += x; break;
        case 1: b ^= a + 5; break;
        case 2: c += b >> 3; break;
        case 3: if (a > b) a -= c; else b += 7; break;
        case 4: c ^= x * 3; break;
        case 5: a = (a << 5) | (a >> 27); break;
        default: b += c & 0xff; break;
        }
    }
    return a ^ ((u64)b << 20) ^ ((u64)c << 32);
}

typedef struct Node { struct Node* next; u64 value; } Node;
u64 k_list(u64 n, void* m) {
    Node* a = m;
    for (int i = 0; i < 512; i++) a[i].next = &a[(i * 167 + 13) & 511], a[i].value = i;
    Node* p = a;
    u64 s = 0;
    for (u64 i = 0; i < n; i++) {
        s += p->value;
        if (s & 1) p->value++;
        p = p->next;
    }
    return s;
}

static NOINLINE u64 leaf(u64 x) { __asm__(""); return x * 3 + 1; }
static NOINLINE u64 middle(u64 x) { return leaf(x ^ 5) + leaf(x + 2); }
u64 k_call(u64 n, void* m) {
    u64 a = 1;
    for (u64 i = 0; i < n; i++) a ^= middle(a + i);
    return a;
}

static NOINLINE u64 f0(u64 x) { __asm__(""); return x + 1; }
static NOINLINE u64 f1(u64 x) { __asm__(""); return x ^ 5; }
static NOINLINE u64 f2(u64 x) { __asm__(""); return x * 3; }
static NOINLINE u64 f3(u64 x) { __asm__(""); return x - 7; }
u64 k_vcall(u64 n, void* m) {
    typedef u64 (*Fn)(u64);
    volatile Fn* t = (volatile Fn*)m;
    t[0] = f0, t[1] = f1, t[2] = f2, t[3] = f3;
    u64 a = 1;
    for (u64 i = 0; i < n; i++) a = t[i & 3](a);
    return a;
}

static u32 bits(float f) { u32 u; __builtin_memcpy(&u, &f, 4); return u; }

u64 k_sfloat(u64 n, void* m) {
    float x = 1.f, y = .5f, z = .25f;
    for (u64 i = 0; i < n; i++) {
        float l = 1.f / __builtin_sqrtf(x * x + y * y + z * z + 1.f);
        x = x * l + .3f, y = y * l - .1f, z = z * l + .2f;
        if (x > y) z = -z;
    }
    return bits(x) ^ bits(z);
}

typedef float f4 __attribute__((vector_size(16)));
// 4x4 matrix product as SDK maths code does it, with FMLA by element.
u64 k_matneon(u64 n, void* mm) {
    f4* a = mm;
    for (int i = 0; i < 8; i++) for (int j = 0; j < 4; j++) a[i][j] = (float)((i * 4 + j) % 7) * .1f + .05f;
    for (u64 i = 0; i < n; i++) {
        f4 r[4];
        for (int c = 0; c < 4; c++) {
            f4 v = a[4 + c];
            r[c] = a[0] * v[0] + a[1] * v[1] + a[2] * v[2] + a[3] * v[3];
        }
        for (int c = 0; c < 4; c++) a[4 + c] = r[c] * .5f + .01f;
    }
    return bits(a[5][2]) ^ bits(a[7][1]);
}

// The same with scalar FMADDs.
u64 k_matscalar(u64 n, void* mm) {
    float* a = mm;
    for (int i = 0; i < 32; i++) a[i] = (float)(i % 7) * .1f + .05f;
#pragma clang loop vectorize(disable) unroll(disable)
    for (u64 i = 0; i < n; i++) {
        float r[4];
        const float* v = a + 16 + (i & 3) * 4;
#pragma clang loop vectorize(disable) unroll(full)
        for (int c = 0; c < 4; c++) {
            float s = a[c] * v[0];
            s = __builtin_fmaf(a[4 + c], v[1], s);
            s = __builtin_fmaf(a[8 + c], v[2], s);
            r[c] = __builtin_fmaf(a[12 + c], v[3], s);
            __asm__("" : : : "memory");
        }
        a[16 + ((i + 1) & 3) * 4 + (i & 3)] = (r[0] + r[1] + r[2] + r[3]) * .2f;
    }
    return bits(a[21]);
}

// 128-bit copies and integer NEON: a memcpy-like loop, then byte density fields as voxel code has.
u64 k_copy(u64 n, void* m) {
    typedef u64 v2 __attribute__((vector_size(16)));
    v2 *a = m, *b = a + 256;
    for (int i = 0; i < 256; i++) a[i] = (v2){i, i * 3};
    for (u64 i = 0; i < n; i++) {
#pragma clang loop vectorize(disable) unroll_count(2)
        for (int j = 0; j < 256; j++) { v2 t = a[j]; __asm__("" : VEC(t)); b[j] = t; }
        v2* t = a; a = b, b = t;
    }
    return a[77][1];
}
u64 k_voxel(u64 n, void* m) {
    u8 *a = m, *b = a + 4096;
    for (int i = 0; i < 4096; i++) a[i] = (u8)(i * 37 >> 3);
    for (u64 i = 0; i < n; i++) {
        for (int j = 0; j < 4000; j++) {
            u8 x = a[j], y = a[j + 64], d = x > y ? x - y : y - x;
            b[j] = d > 16 ? y : (u8)((x + y + 1) >> 1);
        }
        a[i & 4095] ^= b[(i * 13) % 4000];
    }
    u64 s = 0;
    for (int j = 0; j < 4000; j++) s = s * 31 + b[j];
    return s;
}

// Uncontended locks: LSE atomics and exclusives.
u64 k_lse(u64 n, void* m) {
    u64* p = m;
    *p = 0;
    for (u64 i = 0; i < n; i++) {
        u64 e = __atomic_fetch_add(p, 3, __ATOMIC_ACQ_REL) + 3;
        __atomic_compare_exchange_n(p, &e, e ^ 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
    }
    return *p;
}
u64 k_excl(u64 n, void* m) {
    u32* p = m;
    *p = 0;
    for (u64 i = 0; i < n; i++) {
#ifdef __aarch64__
        u32 v, f;
        __asm__ volatile("1: ldaxr %w0, [%2]\n add %w0, %w0, #3\n stlxr %w1, %w0, [%2]\n cbnz %w1, 1b"
                         : "=&r"(v), "=&r"(f) : "r"(p) : "memory");
#else
        __atomic_fetch_add(p, 3, __ATOMIC_ACQ_REL);
#endif
    }
    return *p;
}

// 256 different functions through a table: cold start (the first pass compiles all) and a flat,
// indirect-call-heavy profile once warm.
#define C1(i) static NOINLINE u64 c##i(u64 x, u64* p) {                                            \
        u64 k = 0x##i##5 + x;                                                                      \
        for (int j = 0; j < 3; j++) { k = k * 0x1##i##1 + p[(k >> 9) & 63]; if (k & 0x##i) k ^= x >> 3; \
            else p[k & 63] += 0x##i; }                                                             \
        if (k % 0x1##i > 9) k += p[1] << 2;                                                        \
        return k; }
#define C16(h) C1(h##0) C1(h##1) C1(h##2) C1(h##3) C1(h##4) C1(h##5) C1(h##6) C1(h##7)             \
    C1(h##8) C1(h##9) C1(h##a) C1(h##b) C1(h##c) C1(h##d) C1(h##e) C1(h##f)
#define ALL(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(a) X(b) X(c) X(d) X(e) X(f)
ALL(C16)
#define T16(h) c##h##0, c##h##1, c##h##2, c##h##3, c##h##4, c##h##5, c##h##6, c##h##7,             \
    c##h##8, c##h##9, c##h##a, c##h##b, c##h##c, c##h##d, c##h##e, c##h##f,
static u64 (*const table[256])(u64, u64*) = {ALL(T16)};
u64 k_many(u64 n, void* m) {
    u64 a = 1, *p = m;
    for (int i = 0; i < 64; i++) p[i] = i * 77;
    for (u64 i = 0; i < n; i++) a = table[(i * 97) & 255](a, p);
    return a;
}
