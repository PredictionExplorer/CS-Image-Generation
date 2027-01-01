#pragma once
#include "../Fabric.h"

namespace weave {
// |Phi| / (GM/L), evaluated on the bodies' plane. Lengths in the display
// frame are measured in L/2 and stored masses are 3 m_i / M. Clip only at
// the unresolved centre of a marker. This function only affects radiance.
inline float joinLevel() {
    return 5.55f;
}
#ifdef __METAL_VERSION__
inline float potential(float2 p, constant Scene& s) {
#else
inline float potential(float2 p, const Scene& s) {
    using std::sqrt;
#endif
    float sum = 0;
    for (int i = 0; i < 3; i++) {
        float2 r = p - s.contact[i].xy;
        float r2 = r.x * r.x + r.y * r.y;
        sum += s.contact[i].w / sqrt(r2 < 1.e-8f ? 1.e-8f : r2);
    }
    return (2.f / 3.f) * sum;
}
} // namespace weave
