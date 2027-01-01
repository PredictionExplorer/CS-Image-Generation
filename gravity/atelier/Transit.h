#pragma once
#include "../Shots.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

// The yellow disc is drawn last. In the two-star tracking shots choose the
// lens so it really is closer to the viewer throughout the visible overlap.
// This checks the actual camera positions, independently of the shader.
namespace atelier {
inline void auditTransit(FILE* output, const Shot& shot, const std::vector<float4>& source) {
    if (!twoBody(shot.look))
        return;
    constexpr int shutter = 32;
    int samples = 0, covered = 0;
    double minimumDepth = 1.e8, maximum = 0., start = -1., end = -1., nearest = 0.;
    for (int i = 0; i < Shot::N; ++i)
        for (int n = 0; n < shutter; ++n) {
            double t = Shot::shutterTime(Shot::seconds(i), n, shutter);
            Scene scene = shot.evaluate(t);
            const auto radius = [&](int k, Shot::Sample p) {
                return Shot::radius(scene, shot.at(scene.plate.w, k).w) * p.inv;
            };
            const auto gold = shot.project(scene, 2);
            const auto copper = shot.project(scene, 0);
            const double r = radius(2, gold), R = radius(0, copper);
            const double d = std::hypot(copper.x - gold.x, copper.y - gold.y);
            const bool onScreen = std::abs(gold.x) < 1 + r && std::abs(gold.y) < 1117. / 1728. + r;
            if (!onScreen || d >= r + R)
                continue;
            if (gold.inv <= copper.inv)
                throw std::runtime_error("Foreground changed during transit");
            const double fraction = occultation(d, R, r);
            if (vesper(shot.look) && std::abs(scene.transit.x - fraction) > 2.e-5)
                throw std::runtime_error("Uncoupled eclipse exposure");
            minimumDepth = std::min(minimumDepth, double(gold.inv - copper.inv));
            if (!samples++)
                start = t;
            end = t;
            if (fraction > maximum) {
                nearest = t;
                maximum = fraction;
            }
            if (fraction > .8)
                covered++;
        }
    if (shot.number == 47 && (!samples || maximum < .52))
        throw std::runtime_error("No resolved transit");
    // The Orrery markers use constant display radii. Check every recorded
    // three-dimensional separation before expressing it in the moving frame.
    double gap = 1.e8;
    if (shot.look == Orrery) {
        const auto scene = shot.evaluate(0.);
        for (int frame = int(shot.start); frame <= int(shot.last); frame++)
            for (int a = 0; a < 2; ++a)
                for (int b = a + 1; b < 3; ++b) {
                    const auto v = source[frame * 3 + a] - source[frame * 3 + b];
                    const double centre =
                        std::sqrt(double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z);
                    gap = std::min(gap, centre - scene.knots[a].z - scene.knots[b].z);
                }
        if (!(gap > 0))
            throw std::runtime_error("Orrery radii exceed the recorded clearance");
    }
    if (std::fprintf(
            output,
            "{\"id\":%d,\"look\":\"%s\",\"samples\":%d,\"overlapSamples\":%d,\"maximumFraction\":%.8f,"
            "\"start\":%.6f,\"maximumAt\":%.6f,\"end\":%.6f,\"visibleSeconds\":%.6f,\"above80Seconds\":%."
            "6f,"
            "\"minimumInverseDepthDifference\":%.8g,\"minimumClearance\":",
            shot.number, names[shot.look].data(), Shot::N * shutter, samples, maximum, start, nearest, end,
            samples / (60. * shutter), covered / (60. * shutter), samples ? minimumDepth : 0.) < 0)
        throw std::runtime_error("Cannot write projection report");
    if (shot.look == Orrery)
        std::fprintf(output, "%.9g", gap);
    else
        std::fputs("null", output);
    std::fputs("}\n", output);
}
} // namespace atelier
