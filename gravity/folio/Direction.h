#pragma once
#include "Trajectory.h"
#include "../gold/Camera.h"

namespace folio {
enum class Reveal { Inscription = 1, Horizon, Canopy };
struct Composition {
    Lens lens;
    double score = -1.e6;
    double gain = 1.;
    Point centre;
};
inline double lineGap(const Trio& p) {
    std::array<double, 3> x = {p[0].real(), p[1].real(), p[2].real()};
    std::sort(x.begin(), x.end());
    return std::min(x[1] - x[0], x[2] - x[1]) / (x[2] - x[0] + 1.e-8);
}

struct Direction {
    Trajectory path;
    Encounter hit;
    std::vector<Encounter> candidates;
    int take = 0;
    double cadence = 1., variant = 0., marker = 1.;
    Clock clock;
    Reveal reveal = Reveal::Inscription;
    Lens wide, near, finale;
    double character = 0., phase = 0., hand = 1., inkBegin = 0., exposure = 0., irisSize = .272;
    Point iris;
    int entry = 0, exit = 0, front = 0, back = 1, palette = 0;
    bool eclipse = false, travelling = false, turn = false;
    double tail(double time) const {
        const double here = clock.progress(time);
        const double span = .74 + .26 * character - .39 * gold::passage(time, 10., clock.apex, 19.3);
        return clamp((path.stepAt(here) - path.stepAt(here - span)) * 30. / (path.count - 1), .16, 3.45);
    }
    double write(double t) const {
        return gold::rise(t, 18.15, 21.45) * (1. - gold::rise(t, 24.32, 26.79));
    }
    double close(double t) const { return gold::passage(t, 9.32, clock.apex, 20.56); }
    double solo(double t) const { return 1. - gold::rise(t, .7, 6.4) + gold::rise(t, 24.10, 29.45); }
    double step(double t) const { return path.stepAt(clock.progress(t)); }
    Trio stars(double t) const { return path.points(step(t)); }
    Lens lens(double t) const {
        const double open = 1. - gold::rise(t, .1, 7.6), meet = gold::rise(t, 8.32, clock.apex + .25);
        const double lift = gold::rise(t, clock.apex + .37, 21.96), last = gold::rise(t, 23.85, 29.82);
        auto curve = [&](double a, double b, double c, double d, double e) {
            return (a - b) * open + b + (c - b) * meet + (d - c) * lift + (e - d) * last;
        };
        const double arc = hand * (1.25 + character * .62);
        double drift = arc * (t - clock.apex);
        const bool flat = reveal == Reveal::Horizon;
        const double hold = gold::passage(t, 18.7, 22.35, 26.75);
        double yaw = curve(wide.yaw - hand * 28., wide.yaw, near.yaw, finale.yaw, finale.yaw + hand * 26.) +
                     drift - arc * (22.35 - clock.apex) * lift;
        double pitch =
            curve(14. + character * 7., wide.pitch, near.pitch, finale.pitch, 12.4 + 5. * character);
        if (flat)
            pitch += hold * 1.73 * sq(t - 22.35);
        double bank = curve(-4. * hand, wide.bank, near.bank, finale.bank, hand * 2.);
        if (travelling) {
            // Pass through the rehearsed line of sight at the event. Ease out
            // before the reading light develops the final figure.
            const double dolly = close(t) * (t - clock.apex);
            yaw += hand * dolly * (3.63 + 2.17 * variant);
            pitch += dolly * (eclipse ? .82 : 1.75) * variant;
            bank -= hand * dolly * 1.83;
        }
        const double distance = curve(3.1, wide.eye, near.eye, finale.eye, 3.15);
        if (turn) {
            // A second dolly shape for a grazing pass. Sweep continuously
            // through the passage, with zero roll offset at the event.
            const double liftOff = close(t) * std::sin(.49 * (t - clock.apex));
            yaw += hand * (3.6 + 3.5 * character) * liftOff;
            bank += hand * (10.3 + 4.7 * character) * liftOff;
            pitch += (eclipse ? 1.28 : 3.63) * liftOff;
        }
        return {yaw, pitch, bank, distance};
    }
    int subject(double time) const {
        const auto p = lens(time).project(stars(time));
        int selected = 0;
        double best = -1.;
        for (int k = 0; k < 3; k++) {
            const double gap = std::min(separation(p, k, (k + 1) % 3), separation(p, k, (k + 2) % 3));
            const double score = gap * (eclipse && k == front ? .32 : 1.);
            if (score > best) {
                best = score;
                selected = k;
            }
        }
        return selected;
    }
    Lens findWide() const {
        Composition best;
        const auto p = stars(7.8);
        for (int i = 0; i < 36; i++)
            for (double elevation : {27., 35., 46., 57.}) {
                double yaw = bearing(i * 5., near.yaw, 180.);
                Lens lens{yaw, elevation, hand * (4. + 2. * character), 4.22};
                double score = 0.;
                for (double t : {6.15, 7.8, 9.36}) {
                    auto q = lens.project(t == 7.8 ? p : stars(t));
                    Bounds b;
                    b.include(q);
                    double fit = std::min(1.65, b.scale(b.centre()));
                    score += fit * (minimum(q) * .92 + .16 * b.width()) + .64 * spread(q);
                }
                score -= .0021 * std::abs(yaw - near.yaw) + .0064 * std::abs(elevation - 40.);
                if (score > best.score)
                    best = {lens, score, 1., {}};
            }
        best.lens.yaw -= hand * (1.25 + character * .62) * (7.8 - clock.apex);
        return best.lens;
    }
    Composition findReveal(Reveal mode) const {
        const double time = 22.35;
        const double stop = step(time);
        const auto p = path.points(stop);
        Composition best;
        for (int i = 0; i < 60; i++) {
            double yaw = bearing(i * 3., near.yaw, 180.);
            const bool horizon = mode == Reveal::Horizon;
            const bool arc = mode == Reveal::Inscription;
            for (int j = 0; j < (horizon ? 1 : 4); j++) {
                Lens l{yaw,
                       horizon ? .35
                       : arc   ? 46. + j * 12.
                               : 17. + j * 8.,
                       horizon ? 0. : hand * (3.1 + 3.4 * character), horizon ? 3.46 : 4.44};
                const auto bodies = l.project(p);
                Bounds b;
                b.include(bodies);
                if (arc) {
                    const double a = std::max(0., inkBegin);
                    const int samples = 242;
                    for (int m = 0; m < samples; m++) {
                        double q = std::lerp(a, stop, m / double(samples));
                        b.include(l.project(path.points(q)));
                    }
                }
                const double zoom = std::min(1.95, b.scale(b.centre(), .809, .486));
                double score = 0.;
                if (horizon) {
                    double distance = 0.;
                    for (double dt : {-1., -.5, 0., .5, 1.}) {
                        auto tilt = l;
                        tilt.yaw += hand * dt * 1.86;
                        distance += lineGap(tilt.project(stars(time + dt))) * (dt == 0. ? 1.3 : .42);
                    }
                    score = distance + .38 * std::min(b.width(), 1.5) + .6 * minimum(bodies) -
                            .0016 * std::abs(yaw - near.yaw);
                } else {
                    const double openness = clamp(minimum(bodies) * zoom / .4);
                    score = openness + .21 * spread(bodies) + .88 * zoom * b.width() +
                            .58 * zoom * b.height() - .002 * std::abs(yaw - near.yaw);
                    if (arc)
                        score += .005 * l.pitch;
                    else
                        score += .42 * lineGap(bodies) - .008 * l.pitch;
                }
                if (score > best.score)
                    best = {l, score, zoom, b.centre()};
            }
        }
        return best;
    }
    void choose(int test) {
        if (test < 0 || test > 1536)
            throw std::invalid_argument("Invalid camera take");
        take = test;
        turn = take > 768;
        travelling = (std::max(1, take) - 1) % 768 >= 384;
        const bool reverse = (std::max(1, take) - 1) % 384 >= 192;
        const int index = std::max(0, take - 1) % 192;
        const int encounter = index / 6;
        const bool intimate = index >= 96;
        const int rank = encounter % 16 + (travelling && candidates.size() > 16 ? 16 : 0);
        hit = candidates[rank % candidates.size()];
        marker = clamp(hit.impact / .128, .23, 1.);
        // One stable accent derived from masses, independent of token order.
        double code = path.mass(0) * 43.771 + path.mass(1) * 8.126 + path.mass(2) * 59.52;
        character = code - std::floor(code);
        phase = std::fmod(code * 2.358, 2. * M_PI);
        palette = int(std::floor(code * 7.)) % 6;
        hand = path.mass(hit.a) > path.mass(hit.b) ? 1. : -1.;
        variant = std::cos(phase + encounter * 1.83 + double(index % 3) * 2.21);
        if (take) {
            character = .08 + .84 * (.5 + .5 * std::sin(phase + .95 * encounter + character * 6.28));
            hand *= encounter % 2 ? -1. : 1.;
        }
        clock.prepare(path, hit, character);
        cadence = take ? 1. + .168 * variant : 1.;
        if (intimate)
            cadence *= .48 + .16 * character;
        clock.rate *= std::sqrt(marker) * (intimate ? .76 : 1.);
        if (travelling) {
            cadence *= 1.10;
            clock.rate *= 1.39;
            clock.apex += 1.23 * variant;
        }
        if (turn) {
            clock.rate *= 1.74;
            cadence *= .94;
        }
        clock.before = std::min(clock.before * cadence, hit.at - .015);
        clock.after = std::min(clock.after * cadence, path.length - hit.at - .015);
        clock.rate = std::min(
            {clock.rate, 1.45 * clock.before / clock.apex, 1.45 * clock.after / (30. - clock.apex)});
        clock.start = clock.event - clock.before;
        clock.end = clock.event + clock.after;
        eclipse =
            take ? (index / 3) % 2 == 1 : hit.impact < .092 || (hit.impact < .43 && std::sin(phase) < -.21);
        // The front star is chosen by the actual line of sight at pericentre.
        auto sites = path.points(hit.step);
        double approach = degrees(sites[hit.b] - sites[hit.a]);
        near = {approach - (eclipse ? 90. + hand * (2.4 + 1.61 * std::cos(phase)) : 8. + 47. * character),
                eclipse ? clamp(std::asin(clamp(.024 / (hit.impact + .002))) / rad, 4.2, 26.)
                        : 13. + 11. * character,
                hand * (4. + 18. * character), 3.64};
        if (take) {
            double offset = hand * (.055 + .48 * std::abs(variant));
            if (eclipse) {
                const double port = clamp(.031 * std::sqrt(marker) / (hit.impact + .001), .046, .33);
                near.yaw = approach - 90. + offset * port / rad;
                near.pitch = clamp(.78 * std::asin(port) / rad, 3.15, 27.);
            } else {
                near.yaw = approach - (24. + 31. * variant);
                near.pitch = 17. + 10. * std::sin(phase + encounter);
            }
            near.bank += hand * 12. * variant;
            near.eye = 3.35 + .47 * character;
        }
        if (travelling) {
            near.bank -= hand * (12. + 19. * variant);
            near.eye = 3.19 - .44 * character;
            if (!eclipse)
                near.pitch = 13. + 21. * character;
        }
        if (reverse)
            near.yaw += 180.;
        front = reverse ? hit.b : hit.a;
        back = reverse ? hit.a : hit.b;
        wide = findWide();
        if (travelling) {
            wide.bank = -hand * (4. + 7.5 * character);
            wide.pitch = 17. + .65 * wide.pitch;
        }
        double span = clamp(path.length * (.72 + .20 * variant), 12.4, 34.);
        if (turn)
            span = clamp((.55 + .17 * character) * path.length, 8.3, 18.8);
        inkBegin = path.stepAt(std::max(0., clock.progress(22.35) - span));
        auto horizon = findReveal(Reveal::Horizon);
        auto arc = findReveal(Reveal::Inscription);
        auto cover = findReveal(Reveal::Canopy);
        reveal = character < .52 ? Reveal::Inscription : character < .83 ? Reveal::Horizon : Reveal::Canopy;
        if (horizon.score < 1.13 && reveal == Reveal::Horizon)
            reveal = Reveal::Canopy;
        if (take)
            reveal = Reveal(1 + index % 3);
        if (reveal == Reveal::Canopy)
            inkBegin = path.stepAt(std::max(0., clock.progress(22.35) - (7.9 + 1.85 * variant)));
        finale = (reveal == Reveal::Horizon ? horizon : reveal == Reveal::Inscription ? arc : cover).lens;
        entry = subject(.15);
        exit = subject(29.85);
        if (reveal == Reveal::Horizon) {
            finale.bank = 16.4 * variant * variant * variant;
            finale.pitch += 2.82 * variant;
        }
        irisSize = .248 + .084 * character;
        iris = {.326 * std::cos(phase), .101 * std::sin(phase)};
        if (travelling) {
            irisSize = .209 + .174 * character;
            iris = {-.381 * std::sin(phase), .109 * std::cos(phase)};
        }
        if (turn) {
            irisSize = .276 + .08 * std::sin(phase);
            iris = {.34 * std::cos(1.4 * phase), -.082 * std::sin(1.4 * phase)};
        }
        exposure = clamp(.96 + hit.impact * .34, .91, 1.08);
    }
};
} // namespace folio
