#pragma once
#include "../Shots.h"
#include <array>
#include <cmath>
#include <ostream>

// Measurements of the projected recording. These never influence positions,
// emitter colours, illumination or the physics. Distances are in master pixels.
namespace movement {
struct Composition {
    double opening = 0., release = 0., separation = 0., margin = 10000., frontRadius = 0.;
    double otherEdge = 10000., pairTravel = 0., meeting = 0.;
    int contact = 0, third = 0, clipped = 0, foreground = 0;
    std::array<double, 3> travelled{};
    std::array<folio::Point, 3> previous{};
    int samples = 0, quiet = 0, quietRun = 0;
    double smallest = 100., largest = 0., triangle = 0., rest = 0.;
    static constexpr int columns = 78, rows = 50;
    int painted = 0, crossed = 0;
    double finalWidth = 0., finalHeight = 0., finalBalance = 0., finalGap = 0.;
    std::array<double, 3> figures{};

    void add(const Shot& rig, const Scene& s, int frame, const folio::Trio& p,
             const std::array<double, 3>& r) {
        const auto& c = rig.collection;
        const auto& film = rig.sequence;
        const double time = rig.frameTime(frame);
        const int a = c.front, b = c.back, k = c.hit.other();
        auto edge = [&](int j) {
            return std::min(1728. - std::abs(p[j].real()), 1117. - std::abs(p[j].imag())) - r[j];
        };
        if (time < 7.) {
            double ratio = folio::separation(p, a, b) / (r[a] + r[b]);
            margin = std::min({margin, edge(a), edge(b)});
            clipped += std::min(edge(a), edge(b)) < 0.;
            if (frame == 0)
                opening = ratio;
            if (frame == 192)
                release = ratio;
            if (frame <= 180) {
                if (frame)
                    pairTravel += std::abs((p[a] - p[b]) - (previous[a] - previous[b]));
                otherEdge = std::min(otherEdge, std::abs(edge(k) + r[k]) - r[k]);
                third += edge(k) > -2. * r[k];
            }
            if (frame == 103)
                frontRadius = r[a];
            if (ratio < 1.)
                contact++;
            if (s.transit.x > .35f) {
                const int front = int(s.order.z) == k ? int(s.order.y) : int(s.order.z);
                foreground += front != a;
            }
        }
        if (time > 6.5 && time < film.end - 8.85) {
            ++samples;
            const double span = folio::diameter(p);
            const double triangleArea = folio::area(p) / (2. * 3456. * 2234.);
            smallest = std::min(smallest, triangleArea);
            largest = std::max(largest, triangleArea);
            triangle += triangleArea;
            separation += span;
            double moved = 0.;
            for (int j = 0; j < 3; j++) {
                const auto velocity = p[j] - previous[j];
                travelled[j] += std::abs(velocity);
                moved = std::max(moved, std::abs(velocity));
            }
            quietRun = moved < 2.7 ? quietRun + 1 : 0;
            quiet = std::max(quiet, quietRun);
            rest += moved < 2.7;
            meeting += folio::minimum(p) < 415.;
        }
        previous = p;
        if (frame == film.count - 1) {
            finalGap = folio::minimum(p);
            measureInk(rig, s);
        }
    }

    void measureInk(const Shot& rig, Scene s) {
        // Estimate the occupied area and crossings of the developed
        // drawing in the final shot, excluding the imperceptible tip.
        std::array<unsigned, columns * rows> cells{};
        s.light.x = (s.plate.w - s.clock.y) * s.paper.x / s.clock.z;
        folio::Bounds b;
        for (int k = 0; k < 3; k++) {
            folio::Point previousMark{};
            for (int j = 0; j <= 1536; j++) {
                const auto mark = rig.project(s, k, .9f * j / 1536.f);
                folio::Point point(mark.x, mark.y);
                b.include(point);
                if (j)
                    figures[k] += std::abs(point - previousMark);
                previousMark = point;
                int x = int(std::floor((mark.x + 1.) * columns * .5));
                int y = int(std::floor((mark.y / folio::aspect + 1.) * rows * .5));
                if (x >= 0 && x < columns && y >= 0 && y < rows)
                    cells[y * columns + x] |= 1u << k;
            }
        }
        for (auto mask : cells) {
            if (mask)
                ++painted;
            if (mask & (mask - 1u))
                ++crossed;
        }
        finalWidth = b.width() * .5;
        finalHeight = b.height() / (2. * folio::aspect);
        auto range = std::minmax_element(figures.begin(), figures.end());
        finalBalance = *range.first / std::max(1.e-7, *range.second);
    }

    void report(std::ostream& out) const {
        if (!samples)
            throw std::logic_error("No ensemble interval");
        auto [shortest, longest] = std::minmax_element(travelled.begin(), travelled.end());
        auto meanDistance = std::accumulate(travelled.begin(), travelled.end(), 0.) / 3.;
        out << ",\"opening\":" << opening << ",\"release\":" << release << ",\"pairMargin\":" << margin
            << ",\"pairCrop\":" << clipped << ",\"radius\":" << frontRadius << ",\"crossing\":" << contact
            << ",\"slide\":" << pairTravel << ",\"visitor\":" << third << ",\"visitorEdge\":" << otherEdge
            << ",\"wrongFront\":" << foreground << ",\"active\":" << samples << ",\"quiet\":" << quiet
            << ",\"rest\":" << rest / samples << ",\"movement\":" << meanDistance / samples
            << ",\"balance\":" << *shortest / std::max(1.e-7, *longest)
            << ",\"encounterRate\":" << meeting / samples << ",\"spread\":" << separation / samples
            << ",\"area\":" << triangle / samples << ",\"range\":" << largest - smallest
            << ",\"finalWidth\":" << finalWidth << ",\"finalHeight\":" << finalHeight
            << ",\"finalBalance\":" << finalBalance << ",\"finalGap\":" << finalGap
            << ",\"painted\":" << painted << ",\"crossed\":" << crossed;
    }
};
} // namespace movement
