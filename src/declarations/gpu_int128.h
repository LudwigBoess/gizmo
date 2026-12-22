/* declarations/gpu_int128.h -- a signed 128-bit integer for code that runs on the device.
 *
 * gizmo_int128 is __int128 where the device compiler supports it and, on Intel GPUs (SYCL), whose device code has no
 * 128-bit integers, a two-word struct with the same layout (little-endian two's complement, 16-byte aligned), so data
 * holding it passes unchanged between the host and device passes and through MPI as bytes. The struct offers what
 * fixed-point accumulators need: addition, comparison, left shifts below 64 bits, products of two operands that fit in
 * 64 bits, the floor quotient of a non-negative value by a positive one when the quotient fits in 63 bits
 * (gizmo_int128_div_small), and exact conversions from 64-bit integers and integral doubles. Conversion to double rounds
 * correctly, as the __int128 conversion does, so both types give the same doubles.
 */
#ifndef GIZMO_GPU_INT128_H
#define GIZMO_GPU_INT128_H

#include <stdint.h>
#include <math.h>
#include <Kokkos_Core.hpp>

#if defined(SYCL_LANGUAGE_VERSION)

struct alignas(16) gizmo_int128
{
    uint64_t lo;
    uint64_t hi;   /* two's complement high word */

    gizmo_int128() = default;
    KOKKOS_INLINE_FUNCTION gizmo_int128(long long v) : lo((uint64_t) v), hi(v < 0 ? ~(uint64_t) 0 : 0) {}
    KOKKOS_INLINE_FUNCTION gizmo_int128(int v) : gizmo_int128((long long) v) {}
    /* an integral double, |x| < 2^127 */
    KOKKOS_INLINE_FUNCTION explicit gizmo_int128(double x) {
        const bool neg = (x < 0); const double m = neg ? -x : x;
        if(m < 9223372036854775808.0) {lo = (uint64_t) m; hi = 0;}
        else {const double h = floor(ldexp(m, -64)); hi = (uint64_t) h; lo = (uint64_t) (m - ldexp(h, 64));}
        if(neg) {*this = -*this;}
    }
    KOKKOS_INLINE_FUNCTION static gizmo_int128 from_words(uint64_t low, uint64_t high) {gizmo_int128 r; r.lo = low; r.hi = high; return r;}
    KOKKOS_INLINE_FUNCTION bool negative() const {return (hi >> 63) != 0;}

    KOKKOS_INLINE_FUNCTION gizmo_int128 operator-() const {
        const uint64_t l = ~lo + 1; return from_words(l, ~hi + (l == 0 ? 1 : 0));
    }
    KOKKOS_INLINE_FUNCTION gizmo_int128 operator+(const gizmo_int128 &o) const {
        const uint64_t l = lo + o.lo; return from_words(l, hi + o.hi + (l < lo ? 1 : 0));
    }
    KOKKOS_INLINE_FUNCTION gizmo_int128 operator-(const gizmo_int128 &o) const {return *this + (-o);}
    KOKKOS_INLINE_FUNCTION gizmo_int128 &operator+=(const gizmo_int128 &o) {*this = *this + o; return *this;}
    KOKKOS_INLINE_FUNCTION gizmo_int128 &operator-=(const gizmo_int128 &o) {*this = *this - o; return *this;}
    /* 0 < s < 64 */
    KOKKOS_INLINE_FUNCTION gizmo_int128 operator<<(int s) const {return from_words(lo << s, (hi << s) | (lo >> (64 - s)));}

    KOKKOS_INLINE_FUNCTION bool operator<(const gizmo_int128 &o) const {
        const int64_t a = (int64_t) hi, b = (int64_t) o.hi; return (a != b) ? (a < b) : (lo < o.lo);
    }
    KOKKOS_INLINE_FUNCTION bool operator>(const gizmo_int128 &o) const {return o < *this;}
    KOKKOS_INLINE_FUNCTION bool operator<=(const gizmo_int128 &o) const {return !(o < *this);}
    KOKKOS_INLINE_FUNCTION bool operator>=(const gizmo_int128 &o) const {return !(*this < o);}
    KOKKOS_INLINE_FUNCTION bool operator==(const gizmo_int128 &o) const {return lo == o.lo && hi == o.hi;}
    KOKKOS_INLINE_FUNCTION bool operator!=(const gizmo_int128 &o) const {return !(*this == o);}

    /* both operands fit in 64 bits */
    KOKKOS_INLINE_FUNCTION gizmo_int128 operator*(const gizmo_int128 &o) const {
        const bool neg = negative() != o.negative();
        const uint64_t a = negative() ? (uint64_t) 0 - lo : lo, b = o.negative() ? (uint64_t) 0 - o.lo : o.lo;
        const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
        const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
        const gizmo_int128 r = from_words((mid << 32) | (p00 & 0xffffffffu), p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32));
        return neg ? -r : r;
    }

    /* correctly rounded, as the conversion of __int128 */
    KOKKOS_INLINE_FUNCTION explicit operator double() const {
        const bool neg = negative(); const gizmo_int128 m = neg ? -*this : *this;
        double v;
        if(m.hi == 0) {v = (double) m.lo;}
        else {
            int s = 64; while(s > 0 && ((m.hi >> (s - 1)) & 1) == 0) {s--;}   /* bit length of the high word */
            const uint64_t sticky = (m.lo & ((s < 64) ? (((uint64_t) 1 << s) - 1) : ~(uint64_t) 0)) ? 1 : 0;
            const uint64_t t = (s < 64) ? ((m.hi << (64 - s)) | (m.lo >> s)) : m.hi;
            v = ldexp((double) (t | sticky), s);
        }
        return neg ? -v : v;
    }
    KOKKOS_INLINE_FUNCTION explicit operator long long() const {return (long long) lo;}
};

/* floor(n / d) for n >= 0, d > 0 and a quotient below 2^63 */
KOKKOS_INLINE_FUNCTION long long gizmo_int128_div_small(const gizmo_int128 &n, const gizmo_int128 &d)
{
    long long q = (long long) ((double) n / (double) d);
    gizmo_int128 rem = n - gizmo_int128(q) * d;
    while(rem.negative()) {q--; rem += d;}
    while(rem >= d) {q++; rem -= d;}
    return q;
}

#else

typedef __int128 gizmo_int128;

/* floor(n / d) for n >= 0, d > 0 and a quotient below 2^63 */
KOKKOS_INLINE_FUNCTION long long gizmo_int128_div_small(const gizmo_int128 &n, const gizmo_int128 &d) {return (long long) (n / d);}

#endif

#endif /* GIZMO_GPU_INT128_H */
