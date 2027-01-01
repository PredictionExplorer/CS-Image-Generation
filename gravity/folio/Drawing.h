#pragma once
#include "../Shots.h"
#include <bit>

// Assess the drawing left by the actual orbits. This inexpensive proxy runs
// on every camera rehearsal before any image is selected. It measures shape,
// usable area and line crossings, never an aesthetic rating of the film.
namespace folio {
struct Drawing {
    double crown = 0., length = 0., density = 0., balance = 0., edge = 0., colourCrossing = 0., shape = 0.;
};
inline Drawing drawing(const Shot& rig, double t) {
    const auto& c = rig.collection;
    const Scene s = rig.evaluate(t);
    const auto angle = c.lens(t);
    const Point offset{s.pose.x, s.pose.y};
    const double finish = c.step(t);
    const double interval = finish - c.inkBegin;
    constexpr int nx = 112, ny = 72, samples = 1080;
    std::array<int, nx * ny> coverage{};
    double lengths[3] = {};
    Bounds box;
    Drawing result;
    for (int k = 0; k < 3; k++) {
        Point prior;
        Bounds component;
        for (int i = 0; i <= samples; i++) {
            const double age = i * .83 / samples;
            const Point p =
                offset + double(s.plate.z) * angle.project(c.path.at(finish - age * interval, k));
            box.include(p);
            component.include(p);
            if (i) {
                const double distance = std::abs(prior - p);
                lengths[k] += distance;
                const int n = std::max(1, int(distance * nx));
                for (int j = 0; j < n; j++) {
                    const auto q = blend(prior, p, (j + .5) / n);
                    int x = int(std::floor((q.real() + 1.) * .5 * nx));
                    int y = int(std::floor((q.imag() / aspect + 1.) * .5 * ny));
                    if (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2)
                        result.edge += distance / n;
                    else
                        coverage[y * nx + x] |= 1 << k;
                }
            }
            prior = p;
        }
        // Prefer a wide sweep overhead and space below for the unfolding arcs.
        double span = component.width();
        result.crown += clamp((span - .63) / .54) * clamp((.51 - component.height()) / .34) *
                        clamp(component.centre().imag() / .32, -1., 1.);
    }
    result.length = lengths[0] + lengths[1] + lengths[2];
    result.balance = 3. * std::min({lengths[0], lengths[1], lengths[2]}) / std::max(.001, result.length);
    int cells = 0, crossings = 0;
    for (int q : coverage) {
        cells += q != 0;
        crossings += std::popcount(unsigned(q)) > 1;
    }
    result.density = double(cells) / coverage.size();
    result.colourCrossing = double(crossings) / std::max(1, cells);
    result.edge /= std::max(.1, result.length);
    result.shape = clamp(box.width() / 1.36) * clamp(box.height() / .85);
    return result;
}
} // namespace folio
