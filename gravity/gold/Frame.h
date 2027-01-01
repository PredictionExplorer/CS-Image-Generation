#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace gold {
// Keep the path smooth, especially through an extremely fast change in
// separation. Anticipate each obstruction with a quadratic approach and
// suppress short focal-length corrections using a symmetric convolution.
template <class Rig, class Rectangle> void frame(Rig& rig, const std::vector<Rectangle>& track) {
    const int count = Rig::N;
    const float ratio = float(rig.h) / rig.w;
    const int look = 125;
    std::vector<float> allowed(count);
    for (int i = 0; i < count; i++) {
        auto b = track[i];
        allowed[i] = std::min({rig.z[i], 1.59f / (b.r - b.l), 1.48f * ratio / (b.t - b.b)});
    }
    for (int i = 0; i < count; i++) {
        double t = Rig::seconds(i);
        double approach = rig.compose(t).cinema.z;
        for (int j = std::max(0, i - look); j < std::min(count, i + look); j++) {
            auto dt = float(j - i) / 60.f;
            rig.z[i] = std::min(rig.z[i], allowed[j] + float(.157 + .15 * approach) * dt * dt);
        }
    }
    rig.z = Rig::blur(rig.z, .32);
    auto targetX = Rig::blur(rig.x, .56);
    auto targetY = Rig::blur(rig.y, .56);
    for (int i = 0; i < count; i++) {
        auto s = rig.compose(Rig::seconds(i));
        rig.x[i] = targetX[i];
        rig.y[i] = targetY[i] + (.110f * s.cinema.x + .038f * s.cinema.z + .04f * s.cinema.w) / rig.z[i];
    }
    for (int pass = 0; pass < 8; pass++) {
        for (int i = 0; i < count; i++) {
            auto b = track[i];
            float z = rig.z[i];
            float x = std::max(.80f / z, .5f * (b.r - b.l));
            float y = std::max(.77f * ratio / z, .5f * (b.t - b.b));
            rig.x[i] = std::clamp(rig.x[i], std::min(b.r - x, b.l + x), std::max(b.r - x, b.l + x));
            rig.y[i] = std::clamp(rig.y[i], std::min(b.t - y, b.b + y), std::max(b.t - y, b.b + y));
        }
        rig.x = Rig::blur(rig.x, .13);
        rig.y = Rig::blur(rig.y, .13);
    }
}
} // namespace gold
