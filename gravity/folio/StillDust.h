#pragma once
#include "../Scene.h"
#include "../atelier/Dust.h"
#include <algorithm>
#include <vector>

// A film needs the full tracer recording. An instantaneous exposure reads
// exactly two sets of bases and two particle snapshots. Copy those samples
// verbatim, retaining the original fractional interpolation in the shader.
namespace photography {
inline std::vector<float4> stillDust(const float4* data, const std::vector<Scene>& scenes) {
    using namespace debris;
    if (scenes.empty() || scenes.front().stellar.y == 0.f)
        return {};
    std::vector<float4> result;
    result.reserve(scenes.size() * ExposureWords);
    for (const auto& s : scenes) {
        const int step = std::clamp(int(s.plate.w - s.clock.y), 0, int(OrbitSamples) - 1);
        const int first = 3 * std::min(step, int(OrbitSamples) - 2);
        const int frame = std::min(step / Stride, int(Snapshots) - 2);
        const int snapshot = ParticleOffset + Number * frame;
        result.insert(result.end(), data + first, data + first + 6);
        result.insert(result.end(), data + snapshot, data + snapshot + 2 * Number);
    }
    return result;
}
} // namespace photography
