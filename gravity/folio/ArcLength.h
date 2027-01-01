#pragma once
#include "../Scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace folio {
// Store a compact ruler for each recording. Its first component is distance
// travelled in space, measured on the original 3D samples at every time step.
// The other components describe the stroke on the moving triangle. They
// never replace the centre of a star or the recorded path.
struct ArcLength {
    std::vector<float4> table;
    int last = 0;

    void measure(const float4* source, int end) {
        if (end < 1)
            throw std::invalid_argument("Missing arc samples");
        last = end;
        const int intervals = (end + ArcStride - 1) / ArcStride;
        table.assign(3 * (intervals + 1), float4{});
        std::array<double, 3> length{};
        for (int i = 1; i <= end; ++i) {
            for (int k = 0; k < 3; k++) {
                const auto a = source[i * 3 + k], b = source[(i - 1) * 3 + k];
                const double x = double(a.x) - b.x, y = double(a.y) - b.y, z = double(a.z) - b.z;
                length[k] += std::sqrt(x * x + y * y + z * z);
                if (i % ArcStride == 0 || i == end)
                    table[3 * ((i + ArcStride - 1) / ArcStride) + k].x = float(length[k]);
            }
        }
        for (double distance : length)
            if (!std::isfinite(distance) || distance < 1.e-7)
                throw std::invalid_argument("Empty or invalid orbit");
    }
    float at(float time, int k) const {
        time = std::clamp(time, 0.f, float(last));
        const int i = std::min(int(time) / ArcStride, (last - 1) / ArcStride);
        const float fraction = (time - i * ArcStride) / std::min(int(ArcStride), last - i * ArcStride);
        return std::lerp(table[3 * i + k].x, table[3 * (i + 1) + k].x, fraction);
    }

    // Differentiate after smoothing in physical arc length. Near a
    // reversal the velocity tapers to zero, so the hairs of the stroke
    // can meet before their normal changes direction.
    void orient(const float4* sheet) {
        using Position = std::complex<double>;
        const int intervals = int(table.size() / 3) - 1;
        constexpr int radius = 14;
        constexpr double pitch = .009, sigma = .038;
        std::array<double, radius> weight{};
        double normalization = 0.;
        for (int m = 0; m < radius; m++) {
            const double d = (m + 1) * pitch;
            weight[m] = d * std::exp(-.5 * d * d / (sigma * sigma));
            normalization += 2. * d * weight[m];
        }
        for (int k = 0; k < 3; k++) {
            auto knot = [&](int j) -> float4& { return table[j * 3 + k]; };
            auto position = [&](int j) {
                const auto p = sheet[3 * std::min(last, j * ArcStride) + k];
                return Position(p.x, p.y);
            };
            std::array<int, 2 * radius> next{};
            auto locate = [&](double target, int& j) {
                while (j + 1 < intervals && knot(j + 1).x < target)
                    ++j;
                const double span = double(knot(j + 1).x) - knot(j).x;
                const double amount = std::clamp((target - knot(j).x) / std::max(1.e-10, span), 0., 1.);
                return position(j) * (1. - amount) + position(j + 1) * amount;
            };
            for (int j = 0; j <= intervals; j++) {
                auto& sample = knot(j);
                const double d = sample.x;
                Position velocity{};
                for (int m = 0; m < radius; m++) {
                    const double r = (m + 1) * pitch;
                    const auto before = locate(d - r, next[2 * m]);
                    const auto after = locate(d + r, next[2 * m + 1]);
                    velocity += weight[m] * (after - before);
                }
                velocity /= normalization;
                velocity /= std::sqrt(.125 + .875 * std::norm(velocity));
                sample.y = float(velocity.real());
                sample.z = float(velocity.imag());
                int a = std::max(j - 38, 0), b = std::min(j + 38, intervals);
                const int dt = std::min(b * ArcStride, last) - a * ArcStride;
                sample.w = 10000.f * (knot(b).x - knot(a).x) / float(dt);
            }
        }
    }
    void apply(Scene& scene) const {
        const float t = scene.plate.w;
        const float start = t - scene.light.x * scene.clock.z;
        const float history = t - (t - scene.clock.y) * scene.paper.x;
        for (int k = 0; k < 3; k++) {
            const float here = at(t, k);
            scene.measure[k] = {here, 1.f / std::max(1.e-4f, here - at(start, k)),
                                1.f / std::max(1.e-4f, here - at(history, k)),
                                std::clamp(std::pow(scene.contact[k].w, .148f), .83f, 1.16f)};
        }
    }
};
} // namespace folio
