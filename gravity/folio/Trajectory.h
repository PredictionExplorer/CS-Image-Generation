#pragma once
#include "../MovingFrame.h"
#include <complex>
#include <limits>
#include <numeric>

// All spatial values are in the transported plane of the actual triangle.
// Only sampling times and the viewpoint change. Positions are never filtered.
namespace folio {
using Point = std::complex<double>;
using Trio = std::array<Point, 3>;
constexpr double rad = gravity::radians;
constexpr double aspect = 1117. / 1728.;
inline double clamp(double x, double low = 0., double high = 1.) {
    return std::clamp(x, low, high);
}
inline double sq(double x) {
    return x * x;
}
inline double bearing(double a, double near, double period = 360.) {
    return near + std::remainder(a - near, period);
}
inline double degrees(Point a) {
    return std::arg(a) / rad;
}
inline double separation(const Trio& p, int a, int b) {
    return std::abs(p[a] - p[b]);
}
inline double minimum(const Trio& p) {
    return std::min({separation(p, 0, 1), separation(p, 1, 2), separation(p, 2, 0)});
}
inline double diameter(const Trio& p) {
    return std::max({separation(p, 0, 1), separation(p, 1, 2), separation(p, 2, 0)});
}
inline double area(const Trio& p) {
    return std::abs(std::imag(std::conj(p[1] - p[0]) * (p[2] - p[0])));
}
inline double spread(const Trio& p) {
    return 2. * area(p) /
           (sq(separation(p, 0, 1)) + sq(separation(p, 1, 2)) + sq(separation(p, 2, 0)) + 1.e-12);
}

struct Trajectory {
    const float4* samples = nullptr;
    int first = 0;
    int count = 0;
    static constexpr int stride = 8;
    std::vector<double> arc;
    double length = 0.;
    Point atIndex(int i, int k) const {
        const auto p = samples[3 * (first + i) + k];
        return {p.x, p.y};
    }
    Point at(double sample, int k) const {
        sample = clamp(sample, -first, count - 1);
        int i = std::min(int(std::floor(sample)), count - 2);
        return atIndex(i, k) + (sample - i) * (atIndex(i + 1, k) - atIndex(i, k));
    }
    Trio points(double sample) const { return {at(sample, 0), at(sample, 1), at(sample, 2)}; }
    double mass(int k) const { return samples[3 * first + k].w; }
    // Integral of a weighted visual speed. A positive time term prevents
    // rushes through slowly moving arcs. A near miss gets more screen time.
    void prepare(const float4* data, int begin, int end) {
        samples = data;
        first = begin;
        count = end - begin + 1;
        const int intervals = (count - 2 + stride) / stride;
        arc.assign(intervals + 1, 0.);
        for (int i = 1; i <= intervals; i++) {
            const int a = (i - 1) * stride, b = std::min(count - 1, i * stride);
            double sum = 0., peak = 0.;
            for (int k = 0; k < 3; k++) {
                double distance = std::abs(atIndex(b, k) - atIndex(a, k));
                peak = std::max(peak, distance);
                sum += distance;
            }
            arc[i] = arc[i - 1] + .000007 * (b - a) + .72 * peak + .28 / 3. * sum;
        }
        // In a very sharp turn a short arc can still reverse direction
        // within a single exposure. Bound the change of tangent, then
        // brake ahead of the turn and recover gradually after it.
        std::vector<double> speed(arc.size(), 1.);
        for (int i = 6; i < intervals - 6; i++) {
            double curvature = 0.;
            const double before = arc[i] - arc[i - 5], after = arc[i + 5] - arc[i];
            for (int k = 0; k < 3; k++) {
                const Point centre = atIndex(i * stride, k);
                const Point a = (centre - atIndex((i - 5) * stride, k)) / before;
                const Point b = (atIndex((i + 5) * stride, k) - centre) / after;
                curvature = std::max(curvature, 2. * std::abs(a - b) / (before + after));
            }
            speed[i] = clamp(5.9 / (curvature + 1.e-6), .014, 1.);
        }
        for (int i = 1; i <= intervals; i++)
            speed[i] = std::min(speed[i], speed[i - 1] + 9. * (arc[i] - arc[i - 1]));
        for (int i = intervals - 1; i >= 0; i--)
            speed[i] = std::min(speed[i], speed[i + 1] + 9. * (arc[i + 1] - arc[i]));
        double distance = 0.;
        for (int i = 1; i <= intervals; i++) {
            const double next = arc[i];
            arc[i] = arc[i - 1] + 2. * (next - distance) / (std::sqrt(speed[i]) + std::sqrt(speed[i - 1]));
            distance = next;
        }
        length = arc.back();
    }
    double distanceAt(double step) const {
        step = clamp(step, 0, count - 1);
        int k = std::min<int>(int(step) / stride, int(arc.size()) - 2);
        const int delta = std::min(stride, count - 1 - k * stride);
        return std::lerp(arc[k], arc[k + 1], (step - k * stride) / delta);
    }
    double stepAt(double distance) const {
        distance = clamp(distance, 0., length);
        int k = std::clamp<int>(int(std::upper_bound(arc.begin(), arc.end(), distance) - arc.begin()) - 1,
                                0, int(arc.size()) - 2);
        const double ratio = (distance - arc[k]) / (arc[k + 1] - arc[k]);
        return k * stride + ratio * std::min(stride, count - 1 - k * stride);
    }
};

struct Encounter {
    int a = 0, b = 1, step = 0;
    double score = -1.e6, impact = 0., at = 0.;
    int other() const { return 3 - a - b; }
};
inline std::vector<Encounter> passages(const Trajectory& path) {
    std::vector<Encounter> choices;
    // Search every pair over every stored step. Suppressing pathological
    // zooms is as important as finding the closest point. Prefer a passing
    // pair with a resolved third body and a legible entrance and exit.
    for (int a = 0; a < 3; a++) {
        const int b = (a + 1) % 3;
        auto dist = [&](int i) { return std::norm(path.atIndex(i, a) - path.atIndex(i, b)); };
        double left = dist(0), mid = dist(1);
        for (int i = 1; i < path.count - 1; i++) {
            const double right = dist(i + 1);
            if (left > mid && mid <= right) {
                const double arc = path.distanceAt(i), d = std::sqrt(mid);
                if (arc > 2.1 && arc < path.length - 2.1) {
                    auto p = path.points(i);
                    const double reserve =
                        std::min(separation(p, a, 3 - a - b), separation(p, b, 3 - a - b));
                    auto earlier = path.points(path.stepAt(arc - 1.62));
                    auto later = path.points(path.stepAt(arc + 1.85));
                    auto detail = [](const Trio& pose) {
                        return .56 * clamp(minimum(pose) / .43) + .44 * clamp(spread(pose) / .48);
                    };
                    const double size = std::exp(-sq(std::log(std::max(d, .0001) / .182) / 1.28));
                    const double turn =
                        clamp((separation(earlier, a, b) + separation(later, a, b) - 2 * d) / .9);
                    const double centre = std::min(arc, path.length - arc);
                    const double quality = 1.1 * size + .75 * clamp((reserve - d) / .55) + .38 * turn +
                                           .37 * detail(earlier) + .63 * detail(later) +
                                           .53 * clamp(centre / 6.) - 1.35 * clamp((.045 - d) / .045) -
                                           .26 * sq((arc / path.length - .56) / .45);
                    choices.push_back({a, b, i, quality, d, arc});
                }
            }
            left = mid;
            mid = right;
        }
    }
    if (choices.empty())
        throw std::runtime_error("No interior approach in the source");
    std::sort(choices.begin(), choices.end(), [](const auto& a, const auto& b) {
        return a.score == b.score ? a.step < b.step : a.score > b.score;
    });
    // Float32 distance plateaus can produce many adjacent minima at the
    // same passage. Keep distinct encounters so a search spends its time
    // on genuine alternatives.
    std::vector<Encounter> distinct;
    for (const auto& q : choices) {
        if (std::none_of(distinct.begin(), distinct.end(),
                         [&](const auto& previous) { return std::abs(previous.at - q.at) < .28; }))
            distinct.push_back(q);
        if (distinct.size() == 32)
            break;
    }
    return distinct;
}

struct Clock {
    double before = 0., after = 0., apex = 0., event = 0., start = 0., end = 0., rate = 0.;
    void prepare(const Trajectory& path, const Encounter& hit, double character) {
        event = hit.at;
        apex = 14.4 + 1.53 * character;
        before = std::min(event - .015, 3.32 + .87 * character);
        after = std::min(path.length - event - .015, 3.82 - .74 * character);
        start = event - before;
        end = event + after;
        rate = .031 + .029 * clamp(hit.impact / .3);
    }
    double progress(double t) const {
        const bool left = t < apex;
        const double span = left ? before : after, side = left ? apex : 30. - apex;
        const double u = clamp(std::abs(t - apex) / side);
        const double distance = rate * side * u + (span - rate * side) * u * u * u * (3.6 - 2.6 * u);
        return event + (left ? -distance : distance);
    }
};

struct Lens {
    double yaw = 0., pitch = 45., bank = 0., eye = 4.;
    Point project(Point p) const {
        const Point a = p * std::polar(1., -yaw * rad);
        const double z = 1. + a.imag() * std::cos(pitch * rad) / eye;
        return Point{a.real(), a.imag() * std::sin(pitch * rad)} * std::polar(1. / z, bank * rad);
    }
    Trio project(const Trio& points) const {
        return {project(points[0]), project(points[1]), project(points[2])};
    }
};
struct Bounds {
    double x0 = 1.e6, x1 = -1.e6, y0 = 1.e6, y1 = -1.e6;
    void include(Point p) {
        x0 = std::min(x0, p.real());
        x1 = std::max(x1, p.real());
        y0 = std::min(y0, p.imag());
        y1 = std::max(y1, p.imag());
    }
    void include(const Trio& p) {
        for (auto q : p)
            include(q);
    }
    Point centre() const { return {(x0 + x1) * .5, (y0 + y1) * .5}; }
    double width() const { return x1 - x0; }
    double height() const { return y1 - y0; }
    double scale(Point origin, double rx = .75, double ry = .418) const {
        return std::min(rx / std::max(.02, std::max(x1 - origin.real(), origin.real() - x0)),
                        ry / std::max(.02, std::max(y1 - origin.imag(), origin.imag() - y0)));
    }
};
} // namespace folio
