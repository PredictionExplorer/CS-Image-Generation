#pragma once
#include "Scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

// The source file is in an orthonormal basis, uniformly scaled and translated.
// Undo the translation about the barycentre. The three positions retain their
// distances. No changes are written to the motion file or the original orbit.
namespace gravity {
using Vec = simd_double3;
using Triplet = std::array<Vec, 3>;
constexpr Vec X = {1, 0, 0}, Y = {0, 1, 0}, Z = {0, 0, 1};
constexpr int frames = 1800;
constexpr double duration = 30.;
constexpr double radians = M_PI / 180.;
inline Vec vector(float4 p) {
    return {p.x, p.y, p.z};
}
inline float4 pack(Vec p, float w = 0) {
    return {float(p.x), float(p.y), float(p.z), w};
}
inline double length(Vec v) {
    return simd_length(v);
}
inline double dot(Vec a, Vec b) {
    return simd_dot(a, b);
}
inline Vec cross(Vec a, Vec b) {
    return simd_cross(a, b);
}
inline Vec normalized(Vec p) {
    double l = length(p);
    if (!(l > 1e-14))
        throw std::runtime_error("Degenerate coordinate basis");
    return p / l;
}
inline double angle(Vec a, Vec b) {
    return std::atan2(length(cross(a, b)), dot(a, b));
}

struct Basis {
    Vec u = X, v = Y, n = Z;
    Vec local(Vec p) const { return {dot(p, u), dot(p, v), dot(p, n)}; }
    // Parallel transport, with no arbitrary spin about the normal. A line
    // has a family of valid normals: use the one nearest the preceding plane.
    Basis carried(Vec next) const {
        if (dot(n, next) < 0)
            next = -next;
        Vec east = normalized(u - (next + n) * (dot(next, u) / (1. + dot(n, next))));
        return {east, cross(next, east), next};
    }
    Basis through(const Triplet& ps) const {
        Vec a = ps[1] - ps[0], b = ps[2] - ps[0], c = ps[2] - ps[1];
        Vec area = cross(a, b);
        Vec longest = length(a) > length(b) ? a : b;
        if (length(c) > length(longest))
            longest = c;
        const double side = length(longest);
        if (side < 1e-12)
            return *this;
        if (length(area) > 1e-10 * side * side)
            return carried(normalized(area));
        Vec line = longest / side;
        Vec candidate = n - dot(n, line) * line;
        if (length(candidate) < 1e-9)
            candidate = cross(line, u);
        return carried(normalized(candidate));
    }
};

// Minimize normal motion over the whole take, then refine at film cadence.
// Distances and the unit-normal constraint use double precision. Two normals
// of opposite sign describe the same plane in the first (discrete) pass.
class PlaneFit {
    static constexpr double continuity = 52.;
    static constexpr double slopeWeight = .60;
    static constexpr double deadBand = 1.15;
    static constexpr double minDistance = .06;
    static constexpr double minProjected = .016;
    static constexpr int stride = 6, directions = 384;
    static_assert(frames % stride == 0);

    struct Moment {
        Vec xx{}, yy{}, zz{};
        Triplet edges{};
        explicit Moment(const Triplet& ps) {
            for (auto p : ps) {
                xx += p * p.x;
                yy += p * p.y;
                zz += p * p.z;
            }
            // The trace removes dependence on the orbit's scale.
            double trace = std::max(1.e-15, xx.x + yy.y + zz.z);
            xx /= trace;
            yy /= trace;
            zz /= trace;
            for (int j = 0; j < 3; j++) {
                auto e = ps[j] - ps[(j + 1) % 3];
                edges[j] = e / std::sqrt(dot(e, e) + minDistance * minDistance);
            }
        }
        Vec residual(Vec n) const { return {dot(xx, n), dot(yy, n), dot(zz, n)}; }
        // A pair projected onto almost the same grid coordinates, but far
        // apart in depth, would create a sharp spire. Penalize that slope.
        // The log barrier continues linearly at the soft lower limit.
        double cost(Vec n) const {
            double sum = dot(n, residual(n));
            for (Vec e : edges) {
                double d = dot(e, n), r = 1. - d * d;
                if (r >= 1. / deadBand)
                    continue;
                double q = std::max(minProjected, r);
                sum += slopeWeight *
                       (-std::log(deadBand * q) - 1. + deadBand * q + (q - r) * (1. / q - deadBand));
            }
            return sum;
        }
        Vec halfGradient(Vec n) const {
            Vec g = residual(n);
            for (Vec e : edges) {
                double d = dot(e, n);
                double r = std::max(minProjected, 1. - d * d);
                g += e * (slopeWeight * d * std::max(0., 1. / r - deadBand));
            }
            return g;
        }
    };

    // Dynamic programming over a uniform hemisphere gives the local solver
    // an untwisted starting path. Starting every sample at +Z can force a
    // spurious 180 degree sweep when the triangle passes through edge-on.
    static std::vector<Vec> seedPath(const std::vector<Moment>& moments) {
        std::array<Vec, directions> sphere;
        std::array<double, directions> prev{}, cur{};
        constexpr double goldenAngle = 2.399963229728653;
        for (int k = 0; k < directions; k++) {
            double z = (k + .5) / directions, r = std::sqrt(1. - z * z);
            sphere[k] = {r * std::cos(k * goldenAngle), r * std::sin(k * goldenAngle), z};
        }
        std::vector<double> jump(directions * directions);
        std::vector<int> link(frames / stride * directions);
        for (int i = 0; i < directions; i++) {
            for (int j = 0; j < directions; j++)
                jump[i * directions + j] =
                    2. * continuity / stride * (1. - std::abs(dot(sphere[i], sphere[j])));
        }
        for (int b = 0; b < frames; b += stride) {
            for (int k = 0; k < directions; k++) {
                double best = INFINITY;
                int prior = 0;
                for (int j = 0; j < directions; j++) {
                    double c = prev[j] + jump[k * directions + j];
                    if (c < best) {
                        best = c;
                        prior = j;
                    }
                }
                link[(b / stride) * directions + k] = prior;
                for (int j = b; j < b + stride; j++)
                    best += moments[j].cost(sphere[k]);
                cur[k] = best;
            }
            prev = cur;
        }
        std::vector<Vec> normals(frames);
        int k = std::min_element(prev.begin(), prev.end()) - prev.begin();
        for (int i = frames - stride; i >= 0; i -= stride) {
            std::fill_n(normals.begin() + i, stride, sphere[k]);
            k = link[(i / stride) * directions + k];
        }
        Vec prior = Z;
        for (auto& n : normals) {
            if (dot(n, prior) < 0)
                n = -n;
            prior = n;
        }
        return normals;
    }

  public:
    static std::vector<Basis> fit(const std::vector<Triplet>& ps) {
        if (ps.size() != frames)
            throw std::invalid_argument("Expected one triangle per video frame");
        std::vector<Moment> moments;
        moments.reserve(frames);
        for (auto& points : ps)
            moments.emplace_back(points);
        auto normals = seedPath(moments);
        // Symmetric sweeps over the full sequence. The discrete directions
        // were only a starting point; the final normal varies continuously.
        for (int pass = 0; pass < 1200; pass++) {
            double worst = 0;
            for (int j = 0; j < frames; j++) {
                int i = (pass & 1) ? frames - 1 - j : j;
                Vec here = normals[i];
                Vec pair = normals[std::max(i - 1, 0)] + normals[std::min(i + 1, frames - 1)];
                Vec next = normalized(4. * here - moments[i].halfGradient(here) + continuity * pair);
                worst = std::max(worst, simd_length_squared(here - next));
                normals[i] = next;
            }
            if (worst < 1.e-19)
                break;
        }
        Basis frame;
        std::vector<Basis> result;
        result.reserve(frames);
        for (auto n : normals) {
            frame = frame.carried(n);
            result.push_back(frame);
        }
        return result;
    }
};

struct Passage {
    int first, second;
    double t, distance;
    Vec location;
};

class MovingFrame {
    std::vector<Basis> track;
    std::vector<Vec> tilt;
    std::vector<Passage> events;
    int mode = Original;
    int begin = 0, end = 0;
    double stepRate = 0;

    static Triplet sample(const float4* motion, int i) {
        const float4* p = motion + 3 * i;
        return {vector(p[0]), vector(p[1]), vector(p[2])};
    }
    static void recenter(float4* motion, int count) {
        for (int step = 0; step < count; step++) {
            float4* p = motion + 3 * step;
            Vec center = {};
            double total = 0;
            for (int k = 0; k < 3; k++) {
                center += vector(p[k]) * double(p[k].w);
                total += p[k].w;
            }
            center /= total;
            for (int k = 0; k < 3; k++)
                p[k] = pack(vector(p[k]) - center, p[k].w);
        }
    }
    // Evaluate every integration step, including the warm-up used by the tails.
    // A rapid alignment can turn more than 90 degrees between two VIDEO frames.
    // Choosing the sign of the normal only on those frames aliases the motion.
    void developTriangle(float4* motion) {
        const Basis initial = Basis{}.through(sample(motion, begin));
        auto place = [&](int index, Basis& frame) {
            auto points = sample(motion, index);
            frame = frame.through(points);
            for (int k = 0; k < 3; k++) {
                auto& p = motion[3 * index + k];
                Vec q = frame.local(points[k]);
                if (std::abs(q.z) > 2e-5)
                    throw std::runtime_error("Triangle missed its plane");
                q.z = 0;
                p = pack(q, p.w);
            }
        };
        Basis forward = initial, backward = initial;
        for (int i = begin; i <= end; i++)
            place(i, forward);
        for (int i = begin - 1; i >= 0; i--)
            place(i, backward);
    }

    void fitSheet(const float4* motion) {
        std::vector<Triplet> poses(frames);
        for (int j = 0; j < frames; j++) {
            const double t = begin + double(j) * (end - begin) / (frames - 1);
            const int lo = std::min(int(t), end - 1);
            auto pts = sample(motion, lo);
            auto hi = sample(motion, lo + 1);
            for (int k = 0; k < 3; k++)
                pts[k] += (hi[k] - pts[k]) * (t - lo);
            poses[j] = pts;
        }
        track = PlaneFit::fit(poses);

        // A controlled fraction of the physical tilt stays visible in the lens.
        // Filter only this camera cue. Star positions never go through a filter.
        tilt.assign(frames, Vec{});
        for (int i = 0; i < frames; i++) {
            double total = 0;
            for (int j = std::max(i - 50, 0); j <= std::min(i + 50, frames - 1); j++) {
                double weight = std::exp(-.5 * std::pow((i - j) / 15., 2));
                tilt[i] += track[j].local(Z) * weight;
                total += weight;
            }
            tilt[i] /= total;
        }
    }

    void findPassages(const float4* motion) {
        // Pericentre of each pair, measured in 3D before any change of frame.
        // Suppress neighbouring candidates from the same encounter.
        std::vector<Passage> candidates;
        for (int k = 0; k < 3; k++) {
            int j = (k + 1) % 3;
            auto squared = [&](int i) {
                return simd_length_squared(vector(motion[3 * i + k]) - vector(motion[3 * i + j]));
            };
            double a = squared(0), b = squared(1);
            for (int i = 1; i < end; i++) {
                double c = squared(i + 1);
                if (b < a && b <= c && b < .58 * .58 && i >= begin - int(stepRate * 2)) {
                    const float4& p = motion[3 * i + k];
                    const float4& q = motion[3 * i + j];
                    Vec center = (vector(p) * double(p.w) + vector(q) * double(q.w)) / double(p.w + q.w);
                    candidates.push_back({k, j, (i - begin) / stepRate, std::sqrt(b), center});
                }
                a = b;
                b = c;
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](auto a, auto b) { return a.distance < b.distance; });
        for (auto hit : candidates) {
            bool distinct = std::none_of(events.begin(), events.end(),
                                         [&](auto other) { return std::abs(hit.t - other.t) < .78; });
            if (distinct)
                events.push_back(hit);
        }
        std::sort(events.begin(), events.end(), [](auto a, auto b) { return a.t < b.t; });
    }

  public:
    bool active() const { return mode != Original; }
    int kind() const { return mode; }
    const auto& passages() const { return events; }
    Basis frameAt(double t) const {
        if (track.empty())
            return {};
        const double p = std::clamp(t / duration, 0., 1.) * (frames - 1);
        int i = std::min(int(p), frames - 2);
        double f = p - i;
        Vec n = normalized(track[i].n * (1. - f) + track[i + 1].n * f);
        return track[i].carried(n);
    }
    Vec slowTilt(double t) const {
        if (tilt.empty())
            return Z;
        double f = std::clamp(t / duration, 0., 1.) * (frames - 1);
        int i = std::min(int(f), frames - 2);
        return tilt[i] + (tilt[i + 1] - tilt[i]) * (f - i);
    }
    void prepare(int kind, int first, int last, float4* motion) {
        mode = kind;
        begin = first;
        end = last;
        stepRate = (last - first) / duration;
        track.clear();
        tilt.clear();
        events.clear();
        if (!active())
            return;
        recenter(motion, last + 1);
        if (mode != Tidal)
            findPassages(motion);
        if (mode == Triangle) {
            developTriangle(motion);
            // The exact version lays its old trails down in the co-moving frame.
            for (auto& hit : events) {
                int j = int(std::round(hit.t * stepRate + begin));
                const float4& a = motion[3 * j + hit.first];
                const float4& b = motion[3 * j + hit.second];
                hit.location = (vector(a) * double(a.w) + vector(b) * double(b.w)) / double(a.w + b.w);
            }
        } else
            fitSheet(motion);
        for (auto& hit : events)
            hit.location = frameAt(hit.t).local(hit.location);
    }
};
} // namespace gravity
