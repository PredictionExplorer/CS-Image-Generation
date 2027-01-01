// A camera search over the transported three-body system. This translation
// unit has no access to the film directions, still selections or image files.
#include "../Shots.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <tuple>
#include <vector>

namespace photography {
using folio::aspect;
using folio::Bounds;
using folio::degrees;
using folio::Encounter;
using folio::rad;
using folio::separation;
using gravity::Vec;

double bell(double value, double target, double width) {
    return std::exp(-sq((value - target) / width));
}
double clearance(Point p) {
    return std::min(1. - std::abs(p.real()), aspect - std::abs(p.imag()));
}
double turn(Vec a, Vec b) {
    const double lengths = gravity::length(a) * gravity::length(b);
    return lengths > 1.e-13 ? .5 - .5 * clamp(gravity::dot(a, b) / lengths, -1., 1.) : 0.;
}

// Angles, separation, angular motion and changes of direction are measured
// on the 3D recording. A transported copy is used for the actual view search.
struct Replay {
    std::vector<float4> world, plane;
    Trajectory path;
    std::vector<Encounter> stops;
    std::array<double, 3> radius;
    int start;
    explicit Replay(int n) {
        std::ifstream file("output/work/" + std::to_string(n) + ".f32", std::ios::binary | std::ios::ate);
        const auto bytes = std::streamoff(file.tellg());
        if (!file || bytes < 48000000 || bytes > 200000000 || bytes % (3 * sizeof(float4)))
            throw std::runtime_error("Missing or invalid recording");
        world.resize(bytes / sizeof(float4));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(world.data()), bytes))
            throw std::runtime_error("Incomplete recording");
        start = int(world.size() / 3) - 1000000;
        plane = world;
        gravity::MovingFrame support;
        support.prepare(Triangle, start, start + 999999, plane.data());
        path.prepare(plane.data(), start, start + 999999);
        stops = folio::passages(path);
        for (int i = 0; i < 3; ++i)
            radius[i] = .060 * std::pow(path.mass(i), .23);
    }
    Vec at(int i, int k) const { return gravity::vector(world[3 * (start + i) + k]); }
    int when(double distance) const { return int(std::round(path.stepAt(distance))); }
    // The strongest deflection in a neighbourhood, independent of camera
    // and viewer motion. Use multiple baselines for slow and tight orbits.
    double deflection(double along, int k) const {
        int step = when(along);
        double result = 0.;
        for (double reach : {.062, .19, .53}) {
            const int a = when(along - reach), b = when(along + reach);
            const auto u = at(step, k) - at(a, k), v = at(b, k) - at(step, k);
            const double span = std::sqrt(gravity::length(u) * gravity::length(v));
            result = std::max(result, turn(u, v) * clamp(2.75 * span / reach));
        }
        return result;
    }
};

// Fast pinhole camera. Matches Lens::project without a per-point sine.
struct View {
    Point axis, roll;
    double sine, gradient;
    explicit View(const Lens& l)
        : axis(std::polar(1., -l.yaw * rad)), roll(std::polar(1., l.bank * rad)),
          sine(std::sin(l.pitch * rad)), gradient(std::cos(l.pitch * rad) / l.eye) {}
    double depth(Point p) const { return 1. / (1. + (axis * p).imag() * gradient); }
    Point operator()(Point p) const {
        const auto q = p * axis;
        return Point(q.real(), q.imag() * sine) * roll / (1. + q.imag() * gradient);
    }
    Trio operator()(const Trio& p) const { return {(*this)(p[0]), (*this)(p[1]), (*this)(p[2])}; }
};

struct Subject {
    Trio centre;
    std::array<double, 3> r, depth;
    Subject(const Replay& rec, const Negative& p, const Trio& stars, const View& view) {
        for (int k = 0; k < 3; ++k) {
            centre[k] = view(stars[k]) * p.zoom + p.offset;
            depth[k] = view.depth(stars[k]);
            r[k] = rec.radius[k] * p.size * (.55 * p.zoom + .414) * depth[k];
        }
    }
    double room(int k) const { return clearance(centre[k]) - r[k]; }
    double gap(int a, int b) const { return separation(centre, a, b) - r[a] - r[b]; }
};

struct Proposal {
    Negative camera;
    double score = 0., arc = 0., margin = 0., event = 0., flow = 0., coverage = 0.;
    int anchor = 0;
    auto key() const {
        const auto& p = camera;
        return std::tuple(-std::llround(score * 1000000.), p.step, p.from, p.front, p.back, p.lens.yaw,
                          p.lens.pitch, p.lens.bank, p.zoom, p.offset.real(), p.offset.imag());
    }
};
struct Pool {
    std::uint64_t tested = 0, valid = 0;
    std::vector<Proposal> rows;
    void sort() {
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.key() < b.key(); });
    }
    // Suppress near copies of the same view. A large stack of refinements
    // around a single apex must not consume all the proof exposures.
    std::vector<Proposal> shortlist(size_t count) const {
        std::vector<Proposal> picks;
        for (double distance : {1., .65, .36, .15, .045, .00001}) {
            for (const auto& q : rows) {
                if (picks.size() == count)
                    return picks;
                bool close = false;
                int neighbours = 0;
                for (const auto& a : picks) {
                    const auto u = a.camera.lens, v = q.camera.lens;
                    const double elapsed = std::abs(q.arc - a.arc);
                    const double width = q.camera.kind == Eclipse       ? .13
                                         : q.camera.kind == Inscription ? 1.85
                                                                        : .62;
                    neighbours += elapsed < width;
                    const double separation = sq(elapsed / width) +
                                              sq(std::remainder(u.yaw - v.yaw, 360.) / 51.) +
                                              sq((u.pitch - v.pitch) / 24.) + sq((u.bank - v.bank) / 26.) +
                                              sq((a.coverage - q.coverage) / .31) +
                                              sq(std::log(a.camera.zoom / q.camera.zoom) / .42);
                    if (separation < distance * distance) {
                        close = true;
                        break;
                    }
                }
                if (!close && (distance < .5 || neighbours < 2))
                    picks.push_back(q);
            }
        }
        return picks;
    }
};

// The orbital shape supplies an individual compositional motif. Retain a
// chord's natural inclination and opening rather than requiring every orbit
// to put the same diagonal, overlap and arc of sky in the same place.
struct Motif {
    double phase, angle, opening, span, lean;
    explicit Motif(const Replay& rec) {
        const auto& p = rec.path;
        const auto a = p.points(p.stepAt(.211 * p.length));
        const auto b = p.points(p.stepAt(.637 * p.length));
        const auto c = p.points(p.stepAt(.913 * p.length));
        phase = std::arg((a[0] - a[1]) * std::conj(b[1] - b[2]));
        const double swing = std::arg((c[2] - c[0]) * std::conj(a[0] - a[1]));
        angle = 90. + 68. * std::sin(phase);
        opening = .61 + .265 * std::cos(swing);
        span = .558 + .088 * std::sin(swing + phase);
        lean = 23. * std::sin(phase - swing);
    }
};

// Solve the perspective offset, not simply an orthographic line through
// the pair. For A in front of B, the horizontal separation numerator is
// dx - cross(A,B)*cos(pitch)/eye. The vertical one is dy*sin(pitch).
// Changing the azimuth moves the optical crescent, never the two bodies.
Pool eclipses(const Replay& rec) {
    const auto& path = rec.path;
    Pool result;
    const Motif motif(rec);
    for (const auto& meet : rec.stops) {
        for (double delta : {0., -.047, .047, -.121, .121, -.235, .235}) {
            const int step = rec.when(meet.at + delta);
            const auto sites = path.points(step);
            const double along = path.distanceAt(step);
            const double d = separation(sites, meet.a, meet.b);
            if (d < .034 || d > 1.15)
                continue;
            const int from = rec.when(along - std::max(.28, 1.63 * d));
            const double mass = rec.radius[meet.a] + rec.radius[meet.b];
            const double size = clamp(1.29 * d / mass, .21, 1.09);
            const double event = .31 * clamp(meet.score / 4.) + .32 * bell(delta, 0., .123) +
                                 .37 * bell(std::log(d / .162), 0., 1.24);
            for (int a : {meet.a, meet.b}) {
                const int b = meet.a + meet.b - a, c = meet.other();
                const Point axis = sites[b] - sites[a];
                const double det = std::imag(std::conj(sites[a]) * axis) / d;
                const double bearing = degrees(axis) - 90.;
                Proposal strongest{};
                for (double eye : {3.35, 5.7}) {
                    const double port = std::asin(clamp(det / eye, -.91, .91));
                    const Lens start{bearing + port / rad, 0., 0., eye};
                    const View first(start);
                    const double near = first.depth(sites[a]), far = first.depth(sites[b]);
                    const double sum = (rec.radius[a] * near + rec.radius[b] * far) * size;
                    for (double span : {.451, .528, .604, .666}) {
                        const double zoom = (span / sum - .414) / .55;
                        if (zoom < 2.1 || zoom > 19.4)
                            continue;
                        for (double fraction : {.126, .213, .301, .405, .535, .67}) {
                            const double gap = span * fraction / (zoom * d * near * far);
                            for (double theta : {-72., -48., -21., 0., 21., 48., 72.}) {
                                const double thetaX = gap * std::sin(theta * rad);
                                const double sine =
                                    clamp(gap * std::cos(theta * rad) / std::cos(port), .024, .57);
                                const double angle = std::asin(sine);
                                const double yaw = std::remainder(
                                    bearing +
                                        std::asin(clamp(det * std::cos(angle) / eye + thetaX, -.84, .84)) /
                                            rad,
                                    360.);
                                for (double tilt : {-31., -20., -9., 3., 15., 26., 35.}) {
                                    ++result.tested;
                                    Lens lens{yaw, angle / rad, tilt, eye};
                                    View view(lens);
                                    const Point chord = (view(sites[b]) - view(sites[a])) * zoom;
                                    const double length = std::abs(chord);
                                    const double crook = std::abs(chord.real()) / std::max(.00001, length);
                                    const Point aim =
                                        Point{.21 * std::cos(motif.phase) + .042 * std::sin(yaw * rad + 1.4),
                                              -.014 + .069 * std::sin(tilt * rad * 3.)} -
                                        .145 * chord;
                                    Negative p{
                                        Eclipse, step,
                                        from,    a,
                                        b,       lens,
                                        zoom,    size,
                                        .67,     aim - (view(sites[a]) + view(sites[b])) * (.5 * zoom)};
                                    const Subject body(rec, p, sites, view);
                                    const double room = std::min(body.room(a), body.room(b));
                                    if (room < .092 || body.depth[a] - body.depth[b] < .005)
                                        continue;
                                    const double extra = clearance(body.centre[c]) + 1.33 * body.r[c];
                                    if (extra > -.036)
                                        continue;
                                    const double cover = atelier::occultation(length, body.r[b], body.r[a]);
                                    if (cover < .135 || cover > .958)
                                        continue;
                                    const double arc = bell(cover, motif.opening, .164);
                                    const double pose =
                                        bell(std::remainder(degrees(chord) - motif.angle, 360.), 0., 26.);
                                    const double slope = bell(tilt, motif.lean, 19.);
                                    const double diameter = body.r[a] + body.r[b];
                                    const double score =
                                        23. * event + 17. * arc + 14. * pose + 11. * clamp(room / .163) +
                                        11. * bell(diameter, motif.span, .105) + 9. * clamp(-extra / .25) +
                                        7. * bell(lens.pitch, 7.3, 7.4) + 8. * slope;
                                    ++result.valid;
                                    // Keep one roll per local group, with both deep
                                    // and partial eclipses available to the light meter.
                                    if (score > strongest.score)
                                        strongest = {p, score, along, room, event, crook, cover, meet.step};
                                }
                                if (strongest.score > 0.)
                                    result.rows.push_back(strongest);
                                strongest = {};
                            }
                        }
                    }
                }
            }
        }
    }
    result.sort();
    if (result.rows.empty())
        throw std::runtime_error("No clean line of sight");
    return result;
}

// Look for a single body passing in front of the other two. Find
// the two limiting bearings, then search inside that angular interval.
// Require actual partial coverage of BOTH light sources at the same step.
struct Conjunction {
    int step;
    double along;
    double merit;
    double width;
};

std::vector<Conjunction> alignments(const Replay& rec, int a) {
    std::vector<Conjunction> moments;
    for (int i = 1; i <= 32768; ++i) {
        const double along = rec.path.length * i / 32769.;
        if (along < .32)
            continue;
        int step = rec.when(along);
        auto p = rec.path.points(step);
        const Point u = p[(a + 1) % 3] - p[a], v = p[(a + 2) % 3] - p[a];
        const double x = std::abs(u), y = std::abs(v);
        if (std::min(x, y) < .046 || std::abs(u - v) < .046 || std::real(std::conj(u) * v) <= 0.)
            continue;
        // Perpendicular miss if both stars meet the line of sight at
        // equal offsets. The ratio removes dependence on system scale.
        const double h = std::abs(std::imag(std::conj(u) * v)) / std::max(1.e-12, std::abs(u + v));
        if (h < .009 || h > .128)
            continue;
        const double ratio = std::min(x, y) / std::max(x, y);
        const double quality =
            .43 * bell(h, .044, .032) + .32 * bell(ratio, .62, .43) + .25 * bell(std::max(x, y), .68, .66);
        moments.push_back({step, along, quality, h});
    }
    std::sort(moments.begin(), moments.end(), [](const auto& a, const auto& b) {
        return std::tuple(-a.merit, a.step) < std::tuple(-b.merit, b.step);
    });
    // Give the solver a sample of the whole recording even if the highest
    // merit interval is very long in arc length.
    std::vector<Conjunction> keep;
    for (double spacing : {.18, .061, .023, .006, .0002}) {
        for (auto q : moments) {
            if (keep.size() >= 152)
                return keep;
            if (std::none_of(keep.begin(), keep.end(),
                             [&](auto other) { return std::abs(other.along - q.along) < spacing; }))
                keep.push_back(q);
        }
    }
    return keep;
}

bool containedOverlap(const Subject& star, int a, int b, int c) {
    const auto& p = star.centre;
    const Point axis = p[c] - p[b];
    double length = std::abs(axis), R = star.r[b], r = star.r[c];
    if (length > R + r + .01)
        return true;
    if (length <= std::abs(R - r))
        return false;
    // The outer intersection of the bright discs may never peek out of
    // the shadow. Otherwise it changes the two clear crescents into a blob.
    double x = (sq(length) + sq(R) - sq(r)) / (2. * length);
    double y = std::sqrt(std::max(0., sq(R) - sq(x)));
    const Point foot = p[b] + axis * x / length;
    Point tangent = axis * Point(0., y / length);
    return std::max(std::abs(foot + tangent - p[a]), std::abs(foot - tangent - p[a])) < star.r[a] - .01;
}

Pool syzygies(const Replay& rec, const Negative& cast) {
    const int a = cast.front, b = cast.back, c = cast.other();
    const Motif motif(rec);
    Pool result;
    const auto times = alignments(rec, a);
    for (auto candidate : times) {
        const auto stars = rec.path.points(candidate.step);
        const auto u = stars[b] - stars[a], v = stars[c] - stars[a];
        const auto x = std::abs(u), y = std::abs(v);
        const double span = std::max(x, y);
        const double limit =
            std::min({x / (rec.radius[a] + rec.radius[b]), y / (rec.radius[a] + rec.radius[c]),
                      std::abs(u - v) / (rec.radius[b] + rec.radius[c])});
        const int from = rec.when(std::max(0., candidate.along - .42));
        const double turn = std::max({rec.deflection(candidate.along, a), rec.deflection(candidate.along, b),
                                      rec.deflection(candidate.along, c)});
        const double event = .79 * candidate.merit + .21 * clamp(turn / .61);
        // The spread of the triangle and its actual orientation set the
        // framing. A wider separation can take a closer optical portrait.
        const double fraction = candidate.along / rec.path.length;
        const double orbitPhase = motif.phase + 2. * M_PI * fraction;
        const double footprint = .564 + .062 * std::cos(orbitPhase) + .036 * std::sin(std::arg(u + v));
        const double reach = .134 * std::cos(orbitPhase - .57);
        for (double eye : {3.16, 4.82, 8.61}) {
            auto sight = [&](Point ray) {
                const double skew = std::imag(std::conj(stars[a]) * ray) / (std::abs(ray) * eye);
                return degrees(ray) - 90. + std::asin(clamp(skew, -.86, .86)) / rad;
            };
            const double left = sight(u), right = folio::bearing(sight(v), left);
            const double ideal = y / (x + y);
            const double optimum = clamp(candidate.width / .044, .49, 1.21);
            for (double factor : {.83, 1., 1.23}) {
                const double size = std::min({1.31, 1.32 * limit, optimum * factor});
                if (size < .18)
                    continue;
                for (double weight : {-.16, -.061, 0., .065, .162}) {
                    const double bearing =
                        std::remainder(std::lerp(left, right, clamp(ideal + weight, .072, .928)), 360.);
                    for (double altitude : {.004, .012, .024, .037, .052, .065}) {
                        double pitch = std::asin(clamp(altitude * size / span, .008, .47)) / rad;
                        for (double tilt : {-43., -32., -19., -9., 0., 11., 21., 34., 43.}) {
                            ++result.tested;
                            Lens lens{bearing, pitch, tilt, eye};
                            View l(lens);
                            const auto q = l(stars);
                            const double mean = 2. * rec.radius[a] * size * l.depth(stars[a]);
                            const double zoom = (footprint / mean - .414) / .55;
                            if (zoom > 20. || zoom < 1.2)
                                continue;
                            const double inv = l.depth(stars[a]);
                            if (inv <= std::max(l.depth(stars[b]), l.depth(stars[c])) + .003)
                                continue;
                            Bounds box;
                            box.include(q);
                            const auto aim = folio::blend(box.centre(), q[a], .20);
                            Point shift{reach, -.023 + .063 * std::sin(tilt * rad * 2. + motif.phase)};
                            Negative p{Syzygy, candidate.step, from, a,   b,
                                       lens,   zoom,           size, .56, shift - aim * zoom};
                            Subject body(rec, p, stars, l);
                            const double room = std::min({body.room(a), body.room(b), body.room(c)});
                            if (room < .091 || !containedOverlap(body, a, b, c))
                                continue;
                            const Point one = body.centre[b] - body.centre[a];
                            const Point two = body.centre[c] - body.centre[a];
                            const double B = atelier::occultation(std::abs(one), body.r[b], body.r[a]);
                            const double C = atelier::occultation(std::abs(two), body.r[c], body.r[a]);
                            if (std::min(B, C) < .125 || std::max(B, C) > .887)
                                continue;
                            const double angle = std::abs(degrees(one * std::conj(two)));
                            if (angle < 82.)
                                continue;
                            const double span = box.width() * zoom + body.r[b] + body.r[c];
                            const double arc = bell(.5 * (B + C), .43 + .119 * std::cos(motif.phase), .206);
                            const double counter = bell(std::abs(B - C), .147, .206);
                            const double wings = bell(angle, 139. + 29. * std::cos(motif.phase), 33.);
                            const double diagonal =
                                bell(tilt, 1.38 * motif.lean + 7. * std::sin(orbitPhase), 19.);
                            const double score = 18. * event + 17. * arc + 9. * counter + 14. * wings +
                                                 12. * diagonal + 11. * clamp(room / .187) +
                                                 8. * bell(span, 2.17 * footprint, .38) +
                                                 6. * clamp(pitch / 3.1) + 5. * clamp(inv - .01);
                            ++result.valid;
                            result.rows.push_back({p, score, candidate.along, room, event, angle / 180.,
                                                   .5 * (B + C), candidate.step});
                        }
                    }
                }
            }
        }
    }
    result.sort();
    return result;
}

struct Moment {
    int step, anchor;
    double score, arc, action;
    int a, b;
};
std::vector<Moment> moments(const Replay& rec, int kind) {
    const auto& path = rec.path;
    const bool portrait = kind == Slingshot, ink = kind == Inscription, low = kind == Horizon;
    std::vector<Moment> list;
    auto consider = [&](double along, const Encounter* event) {
        if (along > path.length || along < (ink ? 5.35 : portrait ? .86 : 1.48))
            return;
        const int step = rec.when(along);
        auto sites = path.points(step);
        const double width = folio::diameter(sites), height = folio::spread(sites);
        const double closest = folio::minimum(sites);
        int pair = 0;
        for (int k = 1; k < 3; ++k)
            if (separation(sites, k, (k + 1) % 3) < separation(sites, pair, (pair + 1) % 3))
                pair = k;
        const int a = event ? event->a : pair, b = event ? event->b : (pair + 1) % 3;
        const double approach = event ? event->at : along - .43;
        double turn = 0.;
        for (int k = 0; k < 3; ++k)
            turn = std::max(turn, rec.deflection(approach, k));
        const double open = clamp(closest / .54);
        const double space = clamp(height / .517);
        double potential = .33 * turn + .22 * space + .30 * open + .15 * bell(width, .92, .53);
        if (portrait) {
            const double gap = separation(sites, a, b);
            const double third = std::min(separation(sites, a, 3 - a - b), separation(sites, b, 3 - a - b));
            potential = .37 * turn + .20 * bell(gap, .34, .25) + .18 * clamp(third / (gap * 2.8)) +
                        .25 * (event ? bell(along - event->at, .45, .49) : .27);
        } else if (low) {
            potential = .43 * folio::clamp(width / 1.26) + .25 * open + .16 * (1. - space) + .16 * turn;
        } else if (ink) {
            potential = .22 * space + .33 * open + .23 * clamp(along / 14.) + .22 * turn;
        }
        list.push_back({step, event ? event->step : rec.when(approach), potential, along, turn, a, b});
    };
    for (int j = 1; j <= 392; ++j)
        consider(path.length * j / 392., nullptr);
    for (const auto& e : rec.stops)
        for (double drift : {-.52, -.21, 0., .16, .28, .45, .63, .82, 1.12, 1.48, 2.01})
            consider(e.at + drift, &e);
    std::sort(list.begin(), list.end(), [](const Moment& a, const Moment& b) {
        return std::tuple(-a.score, a.step, a.anchor) < std::tuple(-b.score, b.step, b.anchor);
    });
    std::vector<Moment> keep;
    for (double gap : {.39, .18, .061, .019}) {
        for (const auto& test : list) {
            if (keep.size() >= 64)
                break;
            if (std::none_of(keep.begin(), keep.end(), [&](const Moment& m) {
                    return std::abs(test.arc - m.arc) < gap || test.step == m.step;
                }))
                keep.push_back(test);
        }
    }
    return keep;
}

// Screen-space traces are sampled in arc length as well as source time.
// This keeps a nearly instantaneous hook in a close encounter visible to
// the search even if no uniformly timed proof would hit its apex.
struct Trail {
    std::vector<Trio> samples;
    Trail(const Replay& rec, int from, int until, int marks) {
        const double a = rec.path.distanceAt(from), b = rec.path.distanceAt(until);
        samples.reserve(marks + 1);
        for (int i = 0; i <= marks; ++i)
            samples.push_back(rec.path.points(rec.path.stepAt(std::lerp(b, a, double(i) / marks))));
    }
};
struct Curve {
    Bounds box;
    std::array<double, 3> length{}, reach{}, bend{}, swept{};
    Trio head{};
    Curve(const Trail& trail, const View& l, int ignored) {
        head = l(trail.samples[0]);
        Trio prior = head, delta{};
        for (size_t i = 0; i < trail.samples.size(); ++i) {
            auto marks = l(trail.samples[i]);
            for (int k = 0; k < 3; ++k) {
                if (k == ignored)
                    continue;
                box.include(marks[k]);
                const Point v = marks[k] - prior[k];
                const double interval = std::abs(v);
                const double u = double(i) / (trail.samples.size() - 1);
                length[k] += interval * (1. - .34 * u);
                reach[k] = std::max(reach[k], std::abs(marks[k] - head[k]));
                // A hairpin can accumulate turning angle in a few pixels.
                // Measure projected area as well, to reward a visible hook.
                const auto u0 = prior[k] - head[k];
                const auto u1 = marks[k] - head[k];
                swept[k] += std::abs(std::imag(std::conj(u0) * u1)) * (1. - .53 * u);
                if (i > 1) {
                    const double weight = std::min(interval, std::abs(delta[k]));
                    const double sinAngle =
                        std::imag(std::conj(v) * delta[k]) / std::max(1.e-14, interval * std::abs(delta[k]));
                    bend[k] += std::abs(sinAngle) * clamp(weight * 1200.) * (1. - .47 * u);
                }
                delta[k] = v;
            }
            prior = marks;
        }
    }
};

Proposal compose(const Replay& rec, const Moment& m, const Trail& trail, int hidden, Negative p) {
    const bool ink = p.kind == Inscription, low = p.kind == Horizon, pair = p.kind == Slingshot;
    const auto& raw = trail.samples.front();
    const View l(p.lens);
    const Curve lines(trail, l, hidden);
    Bounds heads;
    for (int k = 0; k < 3; k++)
        if (k != hidden)
            heads.include(lines.head[k]);
    const auto aim = folio::blend(heads.centre(), lines.box.centre(),
                                  ink    ? .95
                                  : low  ? .39
                                  : pair ? .71
                                         : .64);
    double fit =
        std::min(heads.scale(aim, .803, .468), lines.box.scale(aim, ink ? .838 : .913, ink ? .506 : .561));
    if (low)
        fit = std::min(heads.scale(aim, .783, .341), lines.box.scale(aim, .951, .486));
    p.zoom = std::min(fit, pair ? 6.47 : low ? 2.99 : ink ? 2.22 : 2.91);
    p.offset = -aim * p.zoom + Point(0., low ? -.054 : 0.);
    if (p.zoom < .15 || std::abs(p.offset) > 24.)
        return {};
    // Set the scale of the illustrative discs together. It is always the
    // same monotone function of all three masses, irrespective of the lens.
    double limit = pair ? 1.08 : low ? 1.116 : ink ? 1.046 : 1.13;
    for (int k = 0; k < 3; ++k) {
        int j = (k + 1) % 3;
        if (k == hidden || j == hidden)
            continue;
        const double distance = separation(lines.head, k, j) * p.zoom;
        const double sum =
            (rec.radius[k] * l.depth(raw[k]) + rec.radius[j] * l.depth(raw[j])) * (.55 * p.zoom + .414);
        limit = std::min(limit, .71 * distance / sum);
    }
    if (limit < .54)
        return {};
    p.size = limit;
    const Subject body(rec, p, raw, l);
    double room = 1., closest = 2., height = 0., movement = 0., minimum = 10., turn = 0., total = 0.,
           minArc = 10., asym = 0.;
    int count = 0;
    for (int k = 0; k < 3; ++k) {
        if (k == hidden) {
            if (clearance(body.centre[k]) + 1.45 * body.r[k] > -.076)
                return {};
            continue;
        }
        ++count;
        room = std::min(room, body.room(k));
        const int j = (k + 1) % 3;
        if (j != hidden)
            closest = std::min(closest, body.gap(k, j));
        const double reach = lines.reach[k] * p.zoom;
        const double distance = lines.length[k] * p.zoom;
        const double lift = std::abs(body.centre[k].imag());
        height = std::max(height, lift);
        movement += clamp(reach / (ink ? .88 : low ? .31 : .48));
        minimum = std::min(minimum, reach);
        const double hook = clamp(lines.swept[k] * p.zoom * p.zoom / (ink ? 1.46 : pair ? .21 : .149));
        turn += .58 * clamp(lines.bend[k] / (ink ? 12. : 2.42)) + .42 * hook;
        total += distance;
        minArc = std::min(minArc, distance);
        asym = std::max(asym, distance);
    }
    if (room < .068 || closest < .052)
        return {};
    const double edge = std::min(
        {1. + lines.box.x0 * p.zoom + p.offset.real(), 1. - lines.box.x1 * p.zoom - p.offset.real(),
         aspect + lines.box.y0 * p.zoom + p.offset.imag(), aspect - lines.box.y1 * p.zoom - p.offset.imag()});
    if (edge < .034)
        return {};
    const double width = lines.box.width() * p.zoom, tall = lines.box.height() * p.zoom;
    const double fill = .55 * clamp(width / 1.63) + .45 * clamp(tall / 1.04);
    const double open = clamp(closest / .38);
    const double span = clamp(minimum / (ink ? .61 : low ? .16 : .31));
    const double curve = turn / count;
    const double flow =
        .28 * curve + .34 * movement / count + .19 * span + .19 * clamp(total / (ink ? 12. : 2.38));
    const double air = .65 * clamp(room / .153) + .35 * clamp(edge / .125);
    const double shape = folio::spread(body.centre);
    const double sweep = clamp(heads.width() * p.zoom / 1.29);
    const double mass = clamp(p.size);
    double score = 0.;
    if (ink) {
        const double diversity = clamp(minArc / 2.65) * clamp(1.83 * total / (3. * asym + .001));
        score = 9. * m.score + 14. * flow + 14. * air + 19. * fill + 11. * open + 11. * diversity +
                9. * bell(total, 13.6, 6.2) + 7. * clamp(shape / .44) + 6. * mass;
        // Let the viewing direction respond to the path geometry,
        // including overhead drawings and glancing passes.
        const double pitchGoal =
            67. + 16.9 * std::sin(std::arg(raw[m.b] - raw[m.a]) + 2. * m.arc / rec.path.length);
        score = .887 * score + 7.6 * bell(p.lens.pitch, pitchGoal, 16.) + 3.7 * curve;
        p.pressure = clamp(1.88 * std::sqrt(12.6 / std::max(1., total)), 1.14, 2.28);
    } else if (low) {
        const auto q = body.centre;
        const double lane = folio::lineGap(q);
        const double taper = bell(height, .18, .153);
        score = 9. * m.score + 11. * flow + 12. * air + 18. * sweep + 11. * bell(lane, .409, .141) +
                12. * open + 9. * taper + 11. * bell(shape, .052, .076) + 7. * mass;
        const double lowRoll = 9.8 * std::sin(std::arg(raw[m.b] - raw[m.a]));
        score = .932 * score + 6.8 * bell(p.lens.bank, lowRoll, 8.1);
        p.pressure = 1.03;
    } else if (pair) {
        const double gap = separation(body.centre, m.a, m.b);
        const double angle = std::abs((body.centre[m.a] - body.centre[m.b]).imag()) / std::max(.001, gap);
        score = 16. * m.score + 17. * flow + 9. * air + 13. * fill + 14. * curve +
                9. * bell(gap, .676, .376) + 9. * bell(angle, .538, .35) + 7. * clamp(p.zoom / 3.62) +
                6. * mass;
        const double accent = clamp(std::max(lines.swept[m.a], lines.swept[m.b]) * sq(p.zoom) / .42);
        score = .817 * score + 7.4 * accent + 6.1 * clamp(p.zoom / 4.9) + 4.8 * clamp(m.action / .67);
        p.pressure = clamp(1.92 - .51 * curve, 1.22, 1.85);
    } else {
        score = 9. * m.score + 18. * flow + 12. * air + 15. * fill + 11. * open + 12. * clamp(shape / .511) +
                10. * curve + 7. * clamp(heads.height() * p.zoom / .7) + 6. * mass;
        p.pressure = clamp(1.91 - .45 * curve, 1.43, 1.94);
    }
    return {p, score, m.arc, std::min(room, edge), m.score, flow, 0., m.anchor};
}

Pool ensembles(const Replay& rec, int kind, const Negative& cast) {
    const bool ink = kind == Inscription, pair = kind == Slingshot, low = kind == Horizon;
    const auto options = moments(rec, kind);
    std::vector<double> spans = ink    ? std::vector<double>{8.3, 12.05, 16.2, 21.7}
                                : pair ? std::vector<double>{.42, .69, 1.17, 1.73, 2.15}
                                : low  ? std::vector<double>{.75, 1.37}
                                       : std::vector<double>{1.12, 1.85, 2.68};
    std::vector<double> pitches = ink    ? std::vector<double>{52., 64., 76., 86.}
                                  : pair ? std::vector<double>{21., 30., 44., 57.}
                                  : low  ? std::vector<double>{2.7, 4.6, 7.2, 9.45}
                                         : std::vector<double>{27., 37., 48., 61.};
    Pool result;
    for (const auto& m : options) {
        const auto q = rec.path.points(m.step);
        const double align = degrees(q[m.b] - q[m.a]);
        int priorFrom = -1;
        for (double space : spans) {
            int from = rec.when(m.arc - space);
            if (!ink)
                from = std::max(from, m.step - 139000);
            if (from == priorFrom || m.step - from < 500)
                continue;
            priorFrom = from;
            const Trail trail(rec, from, m.step, ink ? 136 : 38);
            for (int i = 0; i < 32; ++i) {
                const double yaw = std::remainder(align + i * 11.25, 360.);
                for (auto pitch : pitches) {
                    Proposal best{};
                    for (double roll : {-1., 0., 1.}) {
                        const Lens lens{yaw, pitch,
                                        roll * (low    ? 9.
                                                : ink  ? 13.
                                                : pair ? 17.
                                                       : 11.),
                                        low    ? 3.45
                                        : pair ? 3.68
                                               : 4.47};
                        const Negative p{kind, m.step, from, cast.front, cast.back, lens};
                        for (int hidden : {-1, 3 - m.a - m.b}) {
                            if (!pair && hidden >= 0)
                                continue;
                            ++result.tested;
                            const auto trial = compose(rec, m, trail, hidden, p);
                            if (trial.score > 0.)
                                ++result.valid;
                            if (trial.score > best.score)
                                best = trial;
                        }
                    }
                    if (best.score > 0.)
                        result.rows.push_back(best);
                }
            }
        }
    }
    result.sort();
    const auto beam = result.shortlist(84);
    result.rows.clear();
    for (const auto& q : beam) {
        auto m = std::find_if(options.begin(), options.end(),
                              [&](const auto& t) { return t.step == q.camera.step; });
        if (m == options.end())
            throw std::logic_error("Missing moment");
        const auto p = q.camera;
        const Trail trail(rec, p.from, p.step, ink ? 853 : 222);
        const auto sites = rec.path.points(p.step);
        const int third = 3 - m->a - m->b;
        const Subject body(rec, p, sites, View(p.lens));
        const int hidden = pair && body.room(third) < 0. ? third : -1;
        Proposal best{};
        for (double dy : {-4., 0., 4.})
            for (double dp : {-3., 0., 3.})
                for (double dr : {-4., 0., 4.}) {
                    ++result.tested;
                    Negative r = p;
                    r.lens.yaw = std::remainder(p.lens.yaw + dy, 360.);
                    r.lens.pitch = clamp(p.lens.pitch + dp, low ? 2.3 : 12., 88.);
                    r.lens.bank += dr;
                    const auto trial = compose(rec, *m, trail, hidden, r);
                    if (trial.score > 0.)
                        ++result.valid;
                    if (trial.score > best.score)
                        best = trial;
                }
        if (best.score > 0.)
            result.rows.push_back(best);
    }
    result.sort();
    if (result.rows.empty())
        throw std::runtime_error("No safe ensemble framing");
    return result;
}

void print(const Replay& rec, const Pool& pool, size_t count) {
    auto selected = pool.shortlist(count);
    if (selected.size() < 3)
        throw std::runtime_error("Insufficient photographic diversity");
    std::cout << "{\"tested\":" << pool.tested << ",\"accepted\":" << pool.valid << ",\"shortlist\":[";
    for (size_t i = 0; i < selected.size(); ++i) {
        if (i)
            std::cout << ",";
        auto q = selected[i];
        const auto& p = q.camera;
        Subject body(rec, p, rec.path.points(p.step), View(p.lens));
        std::cout << "{";
        if (p.kind == Syzygy) {
            double B = atelier::occultation(separation(body.centre, p.front, p.back), body.r[p.back],
                                            body.r[p.front]);
            double C = atelier::occultation(separation(body.centre, p.front, p.other()), body.r[p.other()],
                                            body.r[p.front]);
            std::cout << "\"pairCover\":[" << B << "," << C << "],";
        }
        std::cout << "\"camera\":\"" << p.packet() << "\",\"geometry\":" << q.score
                  << ",\"anchor\":" << q.anchor << ",\"arc\":" << q.arc
                  << ",\"marginPx\":" << q.margin * 1728. << ",\"event\":" << q.event
                  << ",\"flow\":" << q.flow << ",\"cover\":" << q.coverage << ",\"heads\":[";
        for (int k = 0; k < 3; ++k) {
            if (k)
                std::cout << ",";
            auto c = body.centre[k];
            std::cout << "[" << c.real() << "," << c.imag() << "," << body.r[k] << "," << body.depth[k]
                      << "]";
        }
        std::cout << "]}";
    }
    std::cout << "]}";
}
} // namespace photography

int main(int argc, char** argv) try {
    using namespace photography;
    if (argc < 2 || argc > 3)
        throw std::invalid_argument("Expected an ID and optional proof count");
    const int n = std::stoi(argv[1]), count = argc == 3 ? std::stoi(argv[2]) : 16;
    if (n < 0 || count < 3 || count > 48)
        throw std::invalid_argument("Invalid survey parameters");
    const Replay rec(n);
    auto first = eclipses(rec);
    // The same foreground body must admit BOTH kinds of portrait. Try the
    // best single eclipse first. An orbit may keep that star always between
    // the other two in depth during close alignments. In that case look
    // from the other end, retaining all three identities across the set.
    Pool doubleEclipse;
    std::array<bool, 3> searched{};
    for (const auto& q : first.rows) {
        int k = q.camera.front;
        if (searched[k])
            continue;
        searched[k] = true;
        auto candidates = syzygies(rec, q.camera);
        doubleEclipse.tested += candidates.tested;
        doubleEclipse.valid += candidates.valid;
        if (candidates.shortlist(count).size() > doubleEclipse.shortlist(count).size())
            doubleEclipse.rows = std::move(candidates.rows);
        if (doubleEclipse.shortlist(count).size() == size_t(count))
            break;
    }
    if (doubleEclipse.rows.empty())
        throw std::runtime_error("No simultaneous double eclipse");
    const auto cast = doubleEclipse.rows.front().camera;
    std::erase_if(first.rows, [&](const Proposal& a) {
        return a.camera.front != cast.front || a.camera.back != cast.back;
    });
    std::cout << std::setprecision(11) << "{\"id\":" << n << ",\"steps\":" << rec.path.count
              << ",\"arc\":" << rec.path.length << ",\"approaches\":" << rec.stops.size() << ",\"roles\":{";
    for (int k = Eclipse; k <= Syzygy; ++k) {
        if (k != Eclipse)
            std::cout << ",";
        std::cout << "\"" << names[k] << "\":";
        if (k == Eclipse)
            print(rec, first, count);
        else if (k == Syzygy)
            print(rec, doubleEclipse, count);
        else
            print(rec, ensembles(rec, k, first.rows.front().camera), count);
    }
    std::cout << "}}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
