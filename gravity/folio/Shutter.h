#pragma once
#include "../Scene.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace movement {
// Predict travel over the open shutter from the actual lens and recording.
// This adjusts quadrature density only. Every exposure still spans 42% of a
// 60 Hz interval, with the same optical energy and presentation timestamps.
struct Shutter {
    static constexpr int maximum = 32, minimum = 12;
    static constexpr double fraction = .42;
    std::vector<int> density;
    bool active() const { return !density.empty(); }
    // Dust endpoints cover 63/64 of the shutter. The vertex shader
    // integrates the remaining travel within each quadrature interval.
    float interval(int count) const { return active() ? 64.f / (63.f * count) : 0.f; }
    int samples(double t, int limit) const {
        if (!active())
            return limit;
        int frame = std::clamp(int(std::round(t * 60.)), 0, int(density.size()) - 1);
        return std::min(density[frame], limit);
    }

    template <class Rig> static double speed(const Rig& rig, const Scene& a, const Scene& b) {
        // Measure in delivery pixels, even on a supersampled surface. Include
        // changing disc radii and a camera moving over an older stroke.
        constexpr double halfWidth = 1728.;
        double motion = 0.;
        for (int k = 0; k < 3; k++) {
            auto p = rig.project(a, k), q = rig.project(b, k);
            double r0 = Rig::radius(a, rig.at(a.plate.w, k).w) * p.inv;
            double r1 = Rig::radius(b, rig.at(b.plate.w, k).w) * q.inv;
            auto visible = [](const auto& point, double radius) {
                return point.inv > 0. && std::abs(point.x) < 1.04 + radius &&
                       std::abs(point.y) < 1117. / 1728. + .04 + radius;
            };
            auto shift = [](const auto& l, const auto& r) {
                return std::hypot(double(l.x - r.x), double(l.y - r.y));
            };
            if (visible(p, 1.35 * r0) || visible(q, 1.35 * r1))
                motion = std::max(motion, shift(p, q) + std::abs(r0 - r1));
            auto past = [&](double span, int marks) {
                Scene left = a, right = b;
                for (int j = 0; j < marks; j++) {
                    left.plate.w = right.plate.w = float(a.plate.w - span * j / double(marks));
                    const auto before = rig.project(left, k), after = rig.project(right, k);
                    if (visible(before, .01) || visible(after, .01))
                        motion = std::max(motion, shift(before, after));
                }
            };
            past(a.light.x * a.clock.z, 6);
            if (a.engraving.x > .02f || b.engraving.x > .02f)
                past((a.plate.w - a.clock.y) * a.paper.x, 15);
        }
        return motion * halfWidth;
    }

    template <class Rig> void prepare(const Rig& rig) {
        density.clear();
        const char* mode = std::getenv("GRAVITY_SHUTTER");
        if (!mode)
            return;
        if (std::string_view(mode) != "motion" || !rig.sequence.enabled())
            throw std::invalid_argument("Use the motion shutter on a long film");
        const int n = rig.frameCount();
        density.assign(n, minimum);
        Scene prior = rig.evaluate(0.);
        for (int i = 1; i < n; i++) {
            const Scene next = rig.evaluate(rig.frameTime(i));
            const double movement = speed(rig, prior, next);
            if (!std::isfinite(movement))
                throw std::runtime_error("Invalid shutter travel");
            // Aim for less than .58 pixels between temporal samples. Spread
            // the peak over neighbouring frames to keep the count stable.
            // The bright silhouette of the lattice is particularly fine
            // during the approach. Keep the first frames fully sampled
            // and follow the actual close-up weight as the camera rises.
            const double focus = rig.sequence.close(rig.frameTime(i));
            const int rim = i < 18 ? maximum : minimum + 2 * int(std::ceil(6. * focus));
            const int required = std::clamp(int(std::ceil(.5 * movement * fraction / .58)) * 2, rim, maximum);
            for (int other = std::max(0, i - 14); other < std::min(n, i + 14); ++other) {
                const int distance = std::max(0, std::abs(other - i) - 2);
                density[other] = std::max(density[other], required - 2 * distance);
            }
            prior = next;
        }
    }
};
} // namespace movement
