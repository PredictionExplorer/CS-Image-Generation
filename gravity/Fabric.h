#pragma once
#include "Scene.h"

// CPU and Metal share this surface evaluator. Each moving anchor inserts a
// row and column. Only tessellation changes: grid lines are in material space.
#ifdef __METAL_VERSION__
#define SETTINGS constant Scene&
#else
#include <cmath>
using float2 = simd_float2;
using float3 = simd_float3;
#define SETTINGS const Scene&
#endif
namespace fabric {
inline int divisions(SETTINGS s) {
    return s.material.wire.x > 0 ? int(weave::Divisions) : int(GRID);
}
inline float regularKnot(int i, int axis, SETTINGS s) {
    float x = float(i) * (2.f / float(divisions(s) - 3)) - 1.f;
    // Keep the outer boundary fixed. At high zoom, concentrate knots
    // smoothly around the point of focus without sliding the wire UVs.
    const float close = s.insert.w;
    if (close > 0.f) {
        const float x4 = x * x * x * x;
        const float slope = 2.88f * (1.f - .974f * close);
        return close * s.insert[axis] * (1.f - x4) + x * (slope + (7.38f - slope) * x4);
    }
    return x * (2.88f + 4.50f * x * x * x * x);
}
inline float coordinate(int i, int axis, SETTINGS s) {
    int base = i;
    for (int k = 0; k < 3; k++) {
        int inserted = int(s.knots[k][axis]);
        if (i == inserted)
            return s.contact[k][axis];
        if (i > inserted)
            --base;
    }
    return regularKnot(base, axis, s);
}
#ifndef __METAL_VERSION__
inline void insertKnots(Scene& s) {
    for (int axis = 0; axis < 2; axis++) {
        for (int k = 0; k < 3; k++) {
            float value = s.contact[k][axis];
            int lo = 0, hi = divisions(s) - 2;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (regularKnot(mid, axis, s) < value)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            for (int j = 0; j < 3; j++) {
                float other = s.contact[j][axis];
                if (other < value || (other == value && j < k))
                    lo++;
            }
            s.knots[k][axis] = float(lo);
        }
    }
}
#endif
struct SurfaceSample {
    float z;
    float2 light;
};
// At each anchor the inverse-square weighted average tends to the specified
// height with zero gradient. The broad shoulder carries vertical motion into
// neighbouring material. A wave affects only the unpinned surface.
inline SurfaceSample sample(float2 xy, SETTINGS s) {
    float sum = 1.f, height = 0.f, broadSum = .62f, broadHeight = 0.f;
    float2 light = {0.f, 0.f};
    for (int k = 0; k < 3; k++) {
        float4 anchor = s.contact[k];
        float2 delta = xy - anchor.xy;
        float d2 = delta.x * delta.x + delta.y * delta.y;
        if (d2 < 1.e-14f)
            return {anchor.z, light};
        float pull = (s.surface.w * s.surface.w) * sqrt(anchor.w) / d2;
        sum += pull;
        height += pull * anchor.z;
        float shoulder = exp(-d2 * 6.0f);
        broadHeight += shoulder * anchor.z;
        broadSum += shoulder;
    }
    float rest = s.surface.y + broadHeight / broadSum;
    for (int k = 0; k < 2; k++) {
        float4 wave = s.waves[k];
        if (wave.w <= 0.f)
            continue;
        float2 delta = xy - wave.xy;
        float r = sqrt(delta.x * delta.x + delta.y * delta.y + .0001f);
        float x = r - 1.20f * wave.z;
        float amp = wave.w * exp(-x * x * 18.f);
        float phase = cos(29.f * x);
        rest += s.surface.z * amp * phase;
        light[k] = amp * (.5f + .5f * phase);
    }
    return {(height + rest) / sum, light};
}
} // namespace fabric
#undef SETTINGS
