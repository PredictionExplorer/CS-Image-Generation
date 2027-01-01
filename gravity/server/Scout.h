#pragma once
// Invert the framing problem. Try real points of view in the transported
// plane. For each pose, solve for a uniform zoom, bank and lens shift by
// least squares. The simulation and its samples are read-only.
#include "../Shots.h"
#include <array>
#include <atomic>
#include <complex>
#include <thread>

namespace scout {
using Point = std::complex<double>;
using Points = std::array<Point, 3>;
struct Target {
    const char* name;
    Points centres;
    double minimumAngle;
};
struct Lens {
    double rms = 1e6, yaw = 0, elevation = 0, bank = 0, distance = 0, zoom = 0, x = 0, y = 0;
};

inline Point centre(const Points& p) {
    return (p[0] + p[1] + p[2]) / 3.;
}

inline Lens fit(const Shot& rig, Scene s, const Target& layout, double yaw, double elevation,
                double distance) {
    s.eye.w = float(distance);
    s.plate.z = 1.f;
    gold::point(s, yaw, elevation, 0.);
    Points p;
    for (int i = 0; i < 3; ++i) {
        const auto z = rig.project(s, i);
        if (z.inv <= 0)
            return {};
        p[i] = {z.x, z.y};
    }
    const auto& goal = layout.centres;
    const Point mid = centre(p), target = centre(goal);
    Point r{};
    double scale = 0.;
    for (int i = 0; i < 3; i++) {
        r += std::conj(p[i] - mid) * (goal[i] - target);
        scale += std::norm(p[i] - mid);
    }
    if (scale < 1.e-8)
        return {};
    r /= scale;
    const Point b = target - r * mid;
    const double bank = std::arg(r) / gravity::radians;
    if (std::abs(bank) > 28. || std::abs(r) > 3.35)
        return {};
    double square = 0.;
    for (int i = 0; i < 3; i++)
        square += std::norm(r * p[i] + b - goal[i]);
    return {
        std::sqrt(square / 3.) * 1728., yaw, elevation, bank, distance, std::abs(r), b.real(), b.imag()};
}
inline void search(const Shot& rig) {
    // In sensor units the plate runs from -1 to +1, the shorter axis
    // from -1117/1728 to +1117/1728. The assignments are copper, ice, gold.
    static const Target targets[] = {
        {"Crown", {Point{.365, .301}, Point{-.365, .301}, Point{0., .301 - std::sqrt(3.) * .365}}, 15.},
        {"Dawn", {Point{.604, .049}, Point{0., .049}, Point{-.604, .049}}, 3.},
        {"Meridian", {Point{.628, -.026}, Point{0., -.026}, Point{-.628, -.026}}, 0.},
        {"Tern", {Point{.523, .245}, Point{-.029, .284}, Point{-.562, -.208}}, 19.},
        {"Bridge", {Point{.563, -.032}, Point{0., .173}, Point{-.563, -.032}}, 6.},
    };
    struct Entry {
        const Target* target;
        double time, distance;
        Lens lens;
    };
    std::vector<Entry> jobs;
    for (const auto& layout : targets)
        for (double t : {20.95, 21.35, 21.75, 22.15, 22.55, 22.95, 23.35})
            for (double d : {1.63, 2.05, 2.54, 3.1, 3.95, 5.3, 9.0})
                jobs.push_back({&layout, t, d, {}});
    std::atomic<size_t> next{};
    std::vector<std::jthread> workers;
    for (unsigned j = 0; j < std::clamp(std::thread::hardware_concurrency(), 1u, 32u); j++) {
        workers.emplace_back([&] {
            while (true) {
                const size_t i = next.fetch_add(1);
                if (i >= jobs.size())
                    break;
                auto& job = jobs[i];
                const Scene s = rig.evaluate(job.time);
                auto test = [&](double yaw, double pitch) {
                    if (pitch < job.target->minimumAngle || pitch > 78. || yaw < 53. || yaw > 189.)
                        return;
                    Lens q = fit(rig, s, *job.target, yaw, pitch, job.distance);
                    if (q.rms < job.lens.rms)
                        job.lens = q;
                };
                for (double a = 53.; a <= 189.; a += .5)
                    for (double b = job.target->minimumAngle; b <= 78.; b += .5)
                        test(a, b);
                for (double step = .125; step > 1.e-6; step *= .25) {
                    auto guess = job.lens;
                    for (int u = -3; u <= 3; u++)
                        for (int v = -3; v <= 3; v++)
                            test(guess.yaw + u * step, guess.elevation + v * step);
                }
            }
        });
    }
    workers.clear();
    std::puts("target,time,rmsPx,yaw,pitch,bank,distance,zoom,x,y");
    for (const auto& job : jobs) {
        const auto& l = job.lens;
        if (l.rms < 1.e5)
            std::printf("%s,%.2f,%.7f,%.7f,%.7f,%.7f,%.2f,%.8f,%.8f,%.8f\n", job.target->name, job.time,
                        l.rms, l.yaw, l.elevation, l.bank, l.distance, l.zoom, l.x, l.y);
    }
}
} // namespace scout
