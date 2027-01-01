#pragma once
// Objective-C++ uses Apple's SIMD library. Clang supplies the same
// swizzles and aggregate arithmetic in its native vector extension.
#include <cmath>
using simd_float2 = float __attribute__((ext_vector_type(2)));
using simd_float3 = float __attribute__((ext_vector_type(3)));
using simd_float4 = float __attribute__((ext_vector_type(4)));
using simd_double3 = double __attribute__((ext_vector_type(3)));
inline float simd_dot(simd_float4 a, simd_float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}
inline double simd_dot(simd_double3 a, simd_double3 b) {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}
inline simd_double3 simd_cross(simd_double3 a, simd_double3 b) {
    return a.yzx * b.zxy - a.zxy * b.yzx;
}
template <typename T> inline auto simd_length_squared(T v) {
    return simd_dot(v, v);
}
template <typename T> inline auto simd_length(T v) {
    return std::sqrt(simd_length_squared(v));
}
