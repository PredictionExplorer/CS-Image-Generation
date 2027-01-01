#pragma once
#include "Direction.h"
#include "Plate.h"
#include "Stroke.h"
#include "../atelier/Flight.h"
#include <cstdlib>

namespace folio {
inline Point blend(Point a, Point b, double u) {
    return a + (b - a) * u;
}

// Plan the ensemble and the two-body move independently. Each advance limit
// is spread over neighbouring frames before the lens follows it.
struct Camera : Direction {
    static constexpr int N = gravity::frames;
    Plate portrait;
    Stroke stroke;
    double brushScale = 1.;
    std::array<std::vector<float>, 3> clearance;
    int framing = 0;
    Point offset, pan;
    double factor = 1.;
    std::vector<float> centreX, centreY, magnification, pairGain, tailTime;
    double read(const std::vector<float>& a, double t) const {
        const double time = clamp(t / 30.) * (N - 1);
        const int i = std::min(int(time), N - 2);
        return std::lerp(double(a[i]), double(a[i + 1]), time - i);
    }
    template <class Rig> void prepare(const Rig& rig) {
        const auto* supplied = std::getenv("GRAVITY_TAKE");
        portrait.read();
        stroke.orient(rig.motion);
        if (const char* mode = std::getenv("GRAVITY_FRAMING")) {
            if (std::string_view(mode) == "wide")
                framing = 1;
            else if (std::string_view(mode) == "follow")
                framing = 2;
            else
                throw std::invalid_argument("Invalid framing");
        }
        path.prepare(rig.motion, int(rig.start), int(rig.last));
        candidates = passages(path);
        rehearse(rig, supplied ? std::atoi(supplied) : 0);
    }
    template <class Rig> void rehearse(const Rig& rig, int take) {
        Direction::choose(take);
        centreX.resize(N);
        centreY.resize(N);
        magnification.resize(N);
        pairGain.resize(N);
        tailTime.resize(N);
        std::vector<Bounds> fields(N);
        for (int i = 0; i < N; ++i)
            tailTime[i] = float(tail(Rig::seconds(i)));
        tailTime = Rig::blur(tailTime, .355);
        for (int i = 0; i < N; ++i) {
            double t = Rig::seconds(i);
            auto lensNow = lens(t);
            const double endAt = step(t);
            const Trio p = lensNow.project(path.points(endAt));
            const double amount = write(t);
            auto& box = fields[i];
            box.include(p);
            Bounds trace = box;
            for (int k = 1; k <= 48; ++k) {
                const double sample = endAt - tailTime[i] * path.count / 30. * k / 48.;
                trace.include(lensNow.project(path.points(sample)));
            }
            double trailRoom = .61;
            if (reveal == Reveal::Horizon)
                trailRoom *= 1. - amount;
            Point mid = blend(box.centre(), trace.centre(), .44 * trailRoom);
            double scale =
                std::min(1.90, std::lerp(box.scale(mid), trace.scale(mid, .83, .481), trailRoom));
            if (amount > 0 && reveal == Reveal::Inscription) {
                Bounds record = box;
                for (int j = 0; j < 256; ++j) {
                    double time = std::lerp(inkBegin, endAt, j / 256.);
                    record.include(lensNow.project(path.points(time)));
                }
                mid = blend(mid, record.centre(), amount);
                scale = std::lerp(scale, record.scale(mid, .796, .466), amount);
            } else if (reveal == Reveal::Horizon) {
                scale = std::lerp(scale, std::min(2., .68 / std::max(.1, box.width() * .5)), amount);
                mid -= Point{0., -.021 * amount};
            }
            centreX[i] = float(mid.real());
            centreY[i] = float(mid.imag());
            magnification[i] = float(std::log(clamp(scale, .34, 2.0)));
            const auto delta = p[front] - p[back];
            double closeGain =
                std::min({5.36 / std::pow(marker, .77), 1.26 / (.134 * marker + std::abs(delta.real())),
                          .875 / (.12 * marker + std::abs(delta.imag()))});
            pairGain[i] = float(std::log(closeGain));
        }
        centreX = Rig::blur(centreX, .48);
        centreY = Rig::blur(centreY, .48);
        for (int i = 0; i < N; i++) {
            const Point c{centreX[i], centreY[i]};
            magnification[i] = std::min(magnification[i], float(std::log(fields[i].scale(c, .818, .478))));
        }
        auto soften = [](std::vector<float>& zoom, double rate) {
            auto limits = zoom;
            for (int i = 0; i < N; i++)
                for (int k = std::max(0, i - 82); k < std::min(N, i + 83); k++)
                    zoom[i] = std::min(zoom[i], float(limits[k] + rate * sq((k - i) / 60.)));
            zoom = Rig::blur(zoom, .266);
        };
        soften(magnification, .47);
        soften(pairGain, .64);
        offset = {};
        pan = {};
        factor = 1.;
        if (reveal == Reveal::Canopy && framing && !portrait.appearance)
            fitCanopy();
        if (stroke.active())
            fitBrush();
        if (stroke.active() && !portrait.appearance)
            planStrokes(rig);
    }
    // Fit the illuminated history over the entire reading interval.
    // Apply one constant scale. A slow linear pan is optional. The lens
    // never follows individual hairpins or changes focal length mid-phrase.
    void fitCanopy() {
        Bounds window;
        std::array<Bounds, 43> strip;
        for (int f = 0; f <= 42; f++) {
            const double t = 20.88 + 3.31 * f / 42.;
            const auto l = lens(t);
            const Point mid{read(centreX, t), read(centreY, t)};
            const double zoom = std::exp(read(magnification, t));
            const double end = step(t);
            for (int i = 0; i <= 384; i++) {
                const double source = std::lerp(end, inkBegin, .93 * i / 384.);
                auto p = l.project(path.points(source));
                for (auto mark : p) {
                    window.include((mark - mid) * zoom);
                    strip[f].include((mark - mid) * zoom);
                }
            }
        }
        const double w = framing == 2 ? .89 : .856, h = framing == 2 ? .543 : .506;
        if (framing == 2) {
            auto move = [&](bool x, double halfWidth) {
                double best = 1.e6, velocity = 0.;
                for (int i = -28; i <= 28; i++) {
                    const double slope = .004 * i;
                    double lo = 1.e6, hi = -1.e6;
                    for (int j = 0; j <= 42; j++) {
                        const double d = slope * (j - 21) * 3.31 / 42.;
                        lo = std::min(lo, (x ? strip[j].x0 : strip[j].y0) + d);
                        hi = std::max(hi, (x ? strip[j].x1 : strip[j].y1) + d);
                    }
                    const double cost =
                        std::max(2. * halfWidth, hi - lo) + .47 * std::abs(slope) + .16 * std::abs(lo + hi);
                    if (cost < best) {
                        best = cost;
                        velocity = slope;
                    }
                }
                return velocity;
            };
            pan = {move(true, w), move(false, h)};
            window = Bounds{};
            for (int j = 0; j <= 42; j++) {
                const Point drift = pan * ((j - 21) * 3.31 / 42.);
                window.include(Point{strip[j].x0, strip[j].y0} + drift);
                window.include(Point{strip[j].x1, strip[j].y1} + drift);
            }
        }
        factor = std::min({1., 2. * w / window.width(), 2. * h / window.height()});
        auto shift = [&](double lo, double hi, double bound) {
            const double centre = -.5 * (lo + hi) * factor;
            const double slack = std::max(0., bound - .5 * (hi - lo) * factor);
            return centre + std::clamp(-centre, -slack, slack);
        };
        offset = {shift(window.x0, window.x1, w), shift(window.y0, window.y1, h)};
        pan *= factor;
    }
    // Reduce pen width for intricate figures, using the measured length
    // in screen coordinates at the centre of the long exposure.
    void fitBrush() {
        const double t = 22.45, finish = step(t);
        const auto view = lens(t);
        auto prior = view.project(path.points(finish));
        double trace = 0.;
        for (int j = 1; j <= 704; j++) {
            auto q = view.project(path.points(std::lerp(finish, inkBegin, j * .82 / 704.)));
            for (int k = 0; k < 3; k++)
                trace += std::abs(q[k] - prior[k]);
            prior = q;
        }
        trace *= factor * std::exp(read(magnification, t));
        brushScale = clamp(std::sqrt(10.2 / std::max(1., trace)), .65, 1.17);
    }
    // Opening the second pair of hairs needs room. Measure the curves
    // through the actual lens before the take. A two-sided filter gives
    // the nib a quiet, anticipatory response to crowds and hairpin turns.
    template <class Rig> void planStrokes(const Rig& rig) {
        clearance = {};
        std::array<std::vector<float>, 3> width;
        for (int i = 0; i < N; i++) {
            const double t = Rig::seconds(i);
            auto scene = evaluate(rig, t);
            const double longArc = clamp(scene.engraving.x / .48);
            const double window = (scene.plate.w - scene.clock.y) * scene.paper.x / scene.clock.z;
            scene.light.x = float(std::lerp(double(scene.light.x), window, longArc));
            const int samples = longArc > 0. ? 120 : 44;
            std::array<double, 3> extent{}, crowded{}, bends{}, horizon{};
            std::array<Point, 3> previous{}, velocity{}, head{};
            for (int j = 0; j <= samples; j++) {
                const double u = .8 * j / samples;
                std::array<Point, 3> p;
                for (int k = 0; k < 3; k++) {
                    auto q = rig.project(scene, k, float(u));
                    p[k] = {q.x, q.y};
                }
                if (j == 0)
                    head = p;
                if (j)
                    for (int k = 0; k < 3; k++) {
                        const Point d = p[k] - previous[k];
                        const double x = 1. - std::abs(p[k].real());
                        const double y = 1117. / 1728. - std::abs(p[k].imag());
                        const double visible = gold::rise(std::min(x, y), -.016, .09);
                        const double amount = std::abs(d) * visible;
                        const int next = (k + 1) % 3, last = (k + 2) % 3;
                        const double gap =
                            std::min({std::abs(p[k] - p[next]), std::abs(p[k] - p[last]),
                                      std::abs(p[k] - head[next]), std::abs(p[k] - head[last])});
                        const double speed = std::abs(velocity[k]) * std::abs(d);
                        const double turn = std::real(velocity[k] * std::conj(d));
                        const double curvature = (speed - turn) / (speed + 1.e-7);
                        extent[k] += amount;
                        crowded[k] += amount * (1. - gold::rise(gap, .045, .255));
                        bends[k] += visible * std::sqrt(std::max(0., curvature));
                        horizon[k] = std::max(horizon[k], visible * std::abs(p[k] - head[k]));
                        velocity[k] = d;
                    }
                previous = p;
            }
            for (int k = 0; k < 3; k++) {
                const double room = 1. - clamp(crowded[k] / std::max(.04, extent[k]));
                const double scale = gold::rise(horizon[k], .03, .55);
                const double complexity = bends[k] / (.75 + extent[k]);
                const double curve = 1. - gold::rise(complexity, .63, 6.2);
                const double gain = (.60 + .62 * scale) * (.69 + .41 * room) * (.51 + .64 * curve);
                width[k].push_back(float(clamp(gain, .32, 1.45)));
            }
        }
        for (int k = 0; k < 3; k++)
            clearance[k] = Rig::blur(width[k], .51);
    }
    void paint(Scene& s) const {
        const float4 rose[] = {{2.60f, .34f, .045f, 1}, {2.67f, .098f, .102f, 1}, {2.57f, .44f, .075f, 1},
                               {2.42f, .18f, .37f, 1},  {2.57f, .24f, .066f, 1},  {2.46f, .52f, .12f, 1}};
        const float4 ice[] = {{1.51f, 1.85f, 2.17f, 1}, {.42f, 1.72f, 2.57f, 1},  {1.96f, 1.77f, 1.59f, 1},
                              {1.38f, 1.80f, 2.39f, 1}, {1.08f, 1.27f, 2.92f, 1}, {.35f, 2.22f, 1.74f, 1}};
        const float4 honey[] = {{2.44f, 1.28f, .131f, 1}, {2.52f, 1.36f, .25f, 1}, {2.27f, 1.24f, .09f, 1},
                                {2.45f, 1.29f, .15f, 1},  {2.68f, 1.54f, .28f, 1}, {2.50f, 1.21f, .15f, 1}};
        // Vary the cast within each family using the recording. The lens
        // may move, but a given star keeps its colour throughout a take.
        const bool coolEvent = std::sin(phase + 2.43 * hand + 1.06 * variant) > .01;
        const double accent = .5 + .5 * std::sin(phase * 1.41 + 3.18 * variant);
        s.color[hit.other()] = coolEvent ? ice[palette] : rose[palette];
        s.color[front] = honey[palette];
        s.color[back] = coolEvent ? rose[palette] : ice[palette];
        auto& copper = s.color[coolEvent ? back : hit.other()];
        auto& silver = s.color[coolEvent ? hit.other() : back];
        copper.y *= float(.63 + .88 * accent);
        copper.z *= float(1.81 - 1.28 * accent);
        silver.x *= float(.81 + .33 * accent);
        silver.y *= float(1.13 - .28 * accent);
        // Keep the fine gold centre readable against a colder partner.
        s.color[front].y *= float(.86 + .19 * character);
    }
    template <class Rig> Scene evaluate(const Rig& rig, double time) const {
        Scene s{};
        const bool print = portrait.appearance > 0;
        if (print)
            time = 22.45;
        const auto l = print ? portrait.lens : lens(time);
        const double cue = std::min(time, 30. - time);
        const double centre = close(time);
        const double single = solo(time);
        const double ink = write(time);
        const double plane = !print && reveal == Reveal::Horizon ? ink : 0.;
        const double lines = print                           ? (portrait.appearance == 1   ? 1.
                                                                : portrait.appearance == 2 ? .81
                                                                                           : .45)
                             : reveal == Reveal::Inscription ? ink
                                                             : (reveal == Reveal::Canopy ? .61 * ink : 0.);
        const double endAt = print ? portrait.until : step(time);
        const double simulation = endAt * 30. / (path.count - 1);
        s.clock = {float(simulation), float(rig.start), float((rig.last - rig.start) / 30.),
                   float(rig.last)};
        s.plate = {float(rig.w), float(rig.h), 1.f, float(rig.start + endAt)};
        s.axes[0] = {1, 0, 0, 0};
        s.axes[1] = {0, 1, 0, 0};
        s.axes[2] = {0, 0, 1, 0};
        s.surface = {float(Triangle), .29f, .028f, .17f};
        s.shape = {.465f, .182f, .054f, .87f};
        s.light = {float(read(tailTime, time)), 1.f, float(exposure * std::lerp(1., marker, centre)), 1.f};
        weave::dress(s, *rig.finish, rig.support, simulation);
        paint(s);
        gold::point(s, l.yaw, l.pitch, l.bank);
        s.eye = {0, 0, 0, float(l.eye)};
        s.design = {atelier::Folio, float(time), float(centre), unsigned(rig.number)};
        s.sky = {.072f * s.lens.y, float(.055 * l.pitch * rad - .02), .77f, 1.f};
        s.optics = {1.f, float(.68 + 1.12 * centre + 3.83 * single), float(phase), .38f};
        s.cinema = {float(single), float(1. - single - centre), float(centre),
                    float(plane * (.44 + .93 * character) + .45 * single)};
        const int lead = time < 15. ? entry : exit;
        const double darkness = 1. - gold::rise(cue, .042, 2.54);
        const double angle = phase + (6. * M_PI / 30.) * time * 1799. / 1800.;
        s.returnLight = {float(darkness), float(lead), float(angle), float(cue)};
        s.sky.z *= float((1. - darkness) * (1. - .26 * plane));
        s.light.w *= float((1. - darkness) * (1. - .22 * lines) * (1. - plane) * (1. - .27 * single));
        s.light.y *= float(.91 + .06 * centre - .27 * lines);
        s.shape.z = float((.050 + .009 * character) * (1. + .31 * single));
        s.material.wire.y *= float(1.098 + .13 * plane);
        s.material.response.y *= float(1.18 + .23 * std::cos(phase));
        s.surface.y *= float(.98 - .40 * single);
        s.surface.w *= float(.97 - .12 * single);
        const double limit =
            clamp((endAt - (print ? portrait.from : inkBegin)) / std::max(1., endAt), .001, 1.);
        s.engraving = {float(.83 * lines), 1.f, float(.727 * lines + .24 * plane), 1.16f};
        s.paper = {float(limit), float(ink), float(palette), float(character)};
        if (print) {
            s.light.x = float(std::min(1.2, .090 * (portrait.until - portrait.from) * 30. / path.count));
            s.light.y *= .74f;
            s.light.w *= .83f;
            s.engraving.x *= 1.24f;
            s.engraving.w = portrait.appearance == 1 ? 1.27f : 1.16f;
            s.sky.z *= .88f;
            // The engraving mode controls the treatment of the past only.
            // Each body and contact point uses the film's exact projection.
            s.engraving.y = float(portrait.printing);
            if (portrait.printing > 1) {
                s.light.w *= .027f;
                s.engraving.x *= portrait.printing == 2 ? 1.09f : .75f;
                s.engraving.w *= portrait.printing == 2 ? 1.09f : 2.1f;
                s.engraving.z *= .84f;
            }
        }
        auto project = [&](int body) { return rig.project(s, body); };
        std::array<int, 3> order = {0, 1, 2};
        std::array<Point, 3> centres;
        double inv[3];
        for (int k = 0; k < 3; ++k) {
            auto p = project(k);
            centres[k] = Point{p.x, p.y};
            inv[k] = p.inv;
            double gap = std::min(std::abs(path.at(endAt, k) - path.at(endAt, (k + 1) % 3)),
                                  std::abs(path.at(endAt, k) - path.at(endAt, (k + 2) % 3)));
            s.encounter[k] = float(.69 * std::exp(-sq(gap / .46)));
        }
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return inv[i] < inv[j]; });
        s.order = {float(order[0]), float(order[1]), float(order[2]), eclipse ? float(front) : -1.f};
        Point mid{read(centreX, time), read(centreY, time)};
        Point duo = .5 * (centres[front] + centres[back]);
        // Interpolate the tracked point on the sensor, so zooming out
        // never swings it out of frame during the handover to a wide shot.
        const Point anchor = single > 0. ? centres[lead] : duo;
        const Point wideMark = (anchor - mid) * std::exp(read(magnification, time));
        Point pairMark{.092 * std::sin(phase + time * .36), .064 * std::cos(phase)};
        if (travelling) {
            const double offset = (time - clock.apex) * .51;
            pairMark = {.167 * std::cos(offset + phase), .093 * std::sin(phase - offset)};
        }
        Point target = blend(wideMark, pairMark, centre);
        target = blend(target, iris, single);
        mid = anchor;
        const double gain = std::lerp(read(magnification, time), read(pairGain, time), centre);
        const double macro = Rig::zoomForRadius(s, path.mass(lead), irisSize / inv[lead]);
        double z = print ? portrait.zoom : std::exp(std::lerp(gain, std::log(macro), single));
        if (print) {
            target = portrait.shift;
            mid = {};
        } else if (framing && reveal == Reveal::Canopy) {
            const double ease = gold::rise(time, 18.24, 20.88) * (1. - gold::rise(time, 24.15, 26.72));
            const double framingScale = std::lerp(1., factor, ease);
            // Preserve the sphere's radius in sheet coordinates across a
            // pure lens pull. Otherwise two disjoint silhouettes can touch
            // just as their depth order reverses.
            const double radii = .55 * z + .414;
            z *= framingScale;
            s.light.z *= float(framingScale * radii / (.55 * z + .414));
            target = target * framingScale + (offset + pan * (time - 22.535)) * ease;
        }
        s.plate.z = float(z);
        s.pose.x = float(target.real() - mid.real() * z);
        s.pose.y = float(target.imag() - mid.imag() * z);
        s.insert = {0.f, 0.f, float(.88 * centre + single), 0.f};
        s.optics.x = float(1. + single * (inv[lead] - 1.) + centre * (.5 * (inv[front] + inv[back]) - 1.));
        s.light.x *= float(1. - .74 * single);
        s.light.w *= float(1. - .52 * centre);
        s.surface.y *= float((1. - .31 * centre) * (1. - .63 * centre * (1. - marker)));
        s.surface.w *= float(1. - .54 * centre * (1. - marker));
        for (int k = 0; k < 3; k++) {
            auto m = rig.rotated(s, s.plate.w, k);
            m.z -= rig.radius(s, m.w) / s.plate.z;
            s.contact[k] = m;
        }
        fabric::insertKnots(s);
        if (eclipse && inv[front] > inv[back]) {
            Point d = (centres[back] - centres[front]) * z;
            const double R = Rig::radius(s, path.mass(back)) * inv[back];
            const double r = Rig::radius(s, path.mass(front)) * inv[front];
            const double dist = std::abs(d);
            const double visible =
                gold::rise(inv[front] - inv[back], 0., .006) * gold::rise(centre, .05, .54);
            const double weight = visible * atelier::occultation(dist, R, r);
            const auto direction = d / std::hypot(dist, .12 * R);
            s.transit = {float(weight), float(direction.real()), float(direction.imag()),
                         float(visible * gold::rise((r + R - dist) / R, -.77, .56))};
            s.light.w *= float(1. - .82 * weight);
            s.sky.z *= float(1. - .59 * weight);
        }
        if (!print && stroke.active()) {
            stroke.expose(s, clock.apex, brushScale, plane, phase);
            if (!clearance[0].empty())
                for (int k = 0; k < 3; k++)
                    s.spread[k] = float(read(clearance[k], time));
            stroke.travel.apply(s);
        }
        return s;
    }
};
} // namespace folio
