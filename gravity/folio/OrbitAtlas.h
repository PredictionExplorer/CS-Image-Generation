#pragma once
#include "../MovingFrame.h"
#include <cstdint>

// Inlay for the dark sphere. The three channels are the complete inertial
// trajectories, expressed in the system's barycentric angular-momentum
// frame. Longitude is bearing. Latitude combines elevation and log range.
// This is a fixed piece of ornament, independent of the viewing clock.
namespace photography {
struct OrbitAtlas {
    static constexpr int width = 4096, height = 2048, levels = 13;
    using Texel = std::array<std::uint8_t, 4>;
    using Vec = gravity::Vec;
    std::vector<Texel> texels;
    struct Site {
        double x, y;
        float4 direction() const {
            double theta = (x / width - .5) * 2. * M_PI, phi = (y / height - .5) * M_PI;
            return {float(std::cos(theta) * std::cos(phi)), float(std::sin(phi)),
                    float(std::sin(theta) * std::cos(phi)), 1};
        }
    };
    std::vector<std::array<float4, 3>> track;
    int count = 0;
    double tracedLength = 0.;
    float strength = 1.f;
    // Interpolate directions in Cartesian coordinates. Longitude crosses
    // the seam many times in one film and must never wrap the long way.
    void mark(Scene& scene) const {
        const double t = std::clamp(double(scene.plate.w - scene.clock.y), 0., double(count - 1));
        const int i = std::min(int(t) / 8, int(track.size()) - 2);
        const float u = float((t - 8 * i) / std::min(8, count - 1 - 8 * i));
        for (int k = 0; k < 3; ++k) {
            float4 q = track[i][k] * (1.f - u) + track[i + 1][k] * u;
            float magnitude = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
            if (magnitude > .1f) {
                q /= magnitude;
                q.w = std::clamp((magnitude - .1f) / .8f, 0.f, 1.f);
            } else
                q = {};
            scene.indices[k] = q;
        }
    }
    struct Angles {
        Vec east, pole, north;
        double scale;
        Site locate(Vec p) const {
            const double radius = std::max(1.e-12, gravity::length(p));
            const double bearing = std::atan2(gravity::dot(p, north), gravity::dot(p, east));
            const double elevation = std::asin(std::clamp(gravity::dot(p, pole) / radius, -1., 1.));
            const double heightOfOrbit = std::log(radius / scale);
            return {width * (.5 + bearing / (2. * M_PI)),
                    height * (.5 + .437 * std::tanh(.812 * elevation + .71 * heightOfOrbit))};
        }
    };

    // Keep the line continuous through the periodic edge. Use the minimum
    // distance to each segment so a long dwell does not burn a hole in gold.
    void engrave(Site a, Site b, int channel, double intensity) {
        const double dx = std::remainder(b.x - a.x, width), dy = b.y - a.y;
        const double inv = 1. / std::max(1.e-15, dx * dx + dy * dy);
        const double widen = std::clamp(1. / std::sin(M_PI * .5 * (a.y + b.y) / height), 1., 3.);
        const double r = std::sqrt(widen);
        const double weight = 1. / (r * r);
        const int x0 = int(std::floor(std::min(a.x, a.x + dx) - 9. * r));
        const int x1 = int(std::ceil(std::max(a.x, a.x + dx) + 9. * r));
        const int y0 = std::max(0, int(std::floor(std::min(a.y, b.y) - 9. * r)));
        const int y1 = std::min(height - 1, int(std::ceil(std::max(a.y, b.y) + 9. * r)));
        for (int j = y0; j <= y1; ++j) {
            const double v = j + .5 - a.y;
            for (int i = x0; i <= x1; ++i) {
                const double u = i + .5 - a.x;
                const double t = std::clamp((dx * u + dy * v) * inv, 0., 1.);
                const double x = u - dx * t, y = v - dy * t;
                const double d2 = weight * (x * x + y * y);
                if (d2 > 81.)
                    continue;
                double layer = intensity * (.813 * std::exp(-.32 * d2) + .187 * std::exp(-.033 * d2));
                auto& sample = texels[j * width + ((i + width) % width)];
                auto& pixel = sample[channel];
                // The fourth component records a narrower gold spine. A
                // separate footprint keeps it sharp without sharpening
                // the background when the camera moves in for a close-up.
                double spine = std::exp(-1.32 * d2) * (.41 + .59 * intensity);
                sample[3] = std::max(sample[3], std::uint8_t(std::lround(255. * spine)));
                pixel = std::max(pixel, std::uint8_t(std::lround(255. * layer)));
            }
        }
    }

    static gravity::Triplet relative(const float4* frame) {
        Vec centre{};
        double total = 0.;
        for (int k = 0; k < 3; ++k) {
            centre += gravity::vector(frame[k]) * double(frame[k].w);
            total += frame[k].w;
        }
        centre /= total;
        return {gravity::vector(frame[0]) - centre, gravity::vector(frame[1]) - centre,
                gravity::vector(frame[2]) - centre};
    }
    static Angles orientation(const float4* data, int count) {
        Vec spin{};
        double sum = 0.;
        int measured = 0;
        auto a = relative(data);
        for (int i = 32; i < count; i += 32) {
            auto b = relative(data + 3 * i);
            for (int k = 0; k < 3; ++k) {
                spin += gravity::cross(a[k], b[k]) * double(data[k].w);
                sum += std::log(std::max(1.e-8, gravity::length(b[k])));
                ++measured;
            }
            a = b;
        }
        const Vec pole = gravity::length(spin) > 1.e-12 ? gravity::normalized(spin) : gravity::Y;
        Vec axis = std::abs(pole.x) < .84 ? gravity::X : gravity::Z;
        Vec east = gravity::normalized(axis - pole * gravity::dot(axis, pole));
        return {east, pole, gravity::cross(east, pole), std::exp(sum / measured)};
    }
    void prepare(const float4* data, int count) {
        if (count < 64)
            throw std::invalid_argument("Incomplete orbital atlas");
        this->count = count;
        tracedLength = 0.;
        track.resize((count - 2) / 8 + 2);
        const auto coordinates = orientation(data, count);
        texels.assign(width * height, {});
        auto first = relative(data);
        std::array<Site, 3> start;
        for (int k = 0; k < 3; ++k) {
            start[k] = coordinates.locate(first[k]);
            track[0][k] = start[k].direction();
        }
        for (int i = 8; i < count + 7; i += 8) {
            const int stop = std::min(count - 1, i);
            const auto p = relative(data + 3 * stop);
            for (int k = 0; k < 3; ++k) {
                auto end = coordinates.locate(p[k]);
                track[i / 8][k] = end.direction();
                double dx = std::remainder(end.x - start[k].x, width), dy = end.y - start[k].y;
                if (dx * dx + dy * dy < 2.25 && stop != count - 1)
                    continue;
                double length = std::hypot(dx, dy);
                tracedLength += length;
                int parts = std::max(1, int(std::ceil(length / 6.)));
                const double t = stop / double(count - 1);
                const double gain = .58 + .28 * t + .138 * std::sin(t * 25.7 + 2.39 * k);
                for (int m = 0; m < parts; ++m) {
                    auto at = [&](int n) {
                        return Site{start[k].x + dx * n / parts, start[k].y + dy * n / parts};
                    };
                    engrave(at(m), at(m + 1), k, gain);
                }
                start[k] = end;
            }
        }
        strength = float(std::clamp(std::sqrt(81700. / std::max(1., tracedLength)), .58, 1.18));
    }
};
} // namespace photography
