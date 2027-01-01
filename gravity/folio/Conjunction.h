#pragma once
#include "Photograph.h"

// A double eclipse is a constraint on a camera, not on a trajectory.
// Pass through an independently surveyed lens at a single known sample.
// Blend the close lens into the existing continuous Transit camera.
namespace movement {
struct Conjunction {
    photography::Negative plate;
    folio::Point target{};
    double radius = 0., source = 0., swivel = 0.;
    int tracking = 0;
    bool enabled() const { return plate.kind == photography::Syzygy; }
    bool early(const folio::Camera& c) const { return c.hit.at / c.path.length <= (tracking ? .216 : .43); }
    // A later event deserves the earlier part of its orbit as well.
    // Spread the travel across both sides of the event, with enough time
    // after the encounter for the plane to open into the final drawing.
    double timeOfContact(const folio::Camera& c, double end) const {
        if (early(c))
            return 2.64;
        const double fraction = c.hit.at / c.path.length;
        const double position = tracking ? 4.1 + (end - 10.2) * fraction : end * fraction;
        return folio::clamp(position, 10.8, end - (tracking ? 14.6 : 16.3));
    }

    static folio::Point centre(const folio::Trio& q) { return (q[0] + q[1] + q[2]) / 3.; }
    void attach(folio::Camera& c, int variation, const char* input) {
        plate = photography::Negative::read(input);
        if (!enabled())
            throw std::invalid_argument("Expected a double eclipse");
        photography::pigment(c, plate);
        const auto sites = c.path.points(plate.step);
        const double arc = c.path.distanceAt(plate.step);
        const double impact = folio::separation(sites, c.front, c.back);
        if (arc < .28 || c.path.length - arc < .44)
            throw std::invalid_argument("The eclipse is too near a recording boundary");
        c.hit = {plate.front, plate.back, plate.step, 1., impact, arc};
        c.near = plate.lens;
        c.eclipse = true;
        c.marker = 1.;
        c.exposure = 1.;
        c.entry = c.front;
        c.exit = c.back;
        source = plate.step * 30. / (c.path.count - 1);
        radius = folio::diameter(sites);
        target = plate.offset + plate.zoom * centre(plate.lens.project(sites));
        // Convert desired lateral movement in fractions of a gate per
        // second to angular speed. Account for the replay's own travel.
        const double speed = variation >= 4 ? .28 : .196;
        swivel = folio::clamp(speed / (folio::rad * radius * plate.zoom), .46, 8.1);
        const auto x = plate.lens.project(c.path.points(c.path.stepAt(arc - .012)));
        const auto y = plate.lens.project(c.path.points(c.path.stepAt(arc + .012)));
        double fastest = 0.;
        for (int k = 0; k < 3; ++k) {
            const auto d = (x[k] - centre(x)) - (y[k] - centre(y));
            fastest = std::max(fastest, std::abs(d) * plate.zoom / .024);
        }
        c.clock.rate = folio::clamp((variation % 4 >= 2 ? .139 : .093) / std::max(.01, fastest), .011, .068);
    }

    folio::Lens fly(const folio::Lens& wide, double yaw, double drift, double dt, double approach) const {
        const auto& stop = plate.lens;
        const double travel = 2.96 * std::tanh(dt / 2.96);
        const double passing = yaw + drift * swivel * travel;
        const double lift = stop.pitch + (.37 + 1.11 / plate.zoom) * travel * travel;
        const double roll = stop.bank + drift * 1.29 * travel;
        // An alternative, restrained orbit of the lens for recordings
        // with a slow middle. It has zero influence near the alignment.
        const double further = tracking == 2 ? gold::rise(std::abs(dt), 3.5, 8.3) : 0.;
        const double orbit = drift * further * 18.9 * std::sin(.278 * dt);
        const double rise = further * 7.25 * std::sin(.387 * dt);
        return {std::lerp(wide.yaw + orbit, passing, approach), std::lerp(wide.pitch + rise, lift, approach),
                std::lerp(wide.bank, roll, approach), std::lerp(wide.eye, stop.eye, approach)};
    }

    template <class Plan> void fit(Plan& film, const folio::Camera& c) const {
        using Frame = typename Plan::Frame;
        // At each time constrain both edges of all three finite markers,
        // including the intercept in the renderer's radius-vs-zoom law.
        for (int i = 0; i < film.count; ++i) {
            auto& f = film.frames[i];
            const double t = film.time(i), u = film.close(t);
            const auto l = film.lens(c, t);
            const auto sites = c.path.points(f.step);
            const auto projected = l.project(sites);
            const auto aim = folio::blend(f.aim, centre(projected), u);
            const auto shift = target * u;
            const double want = std::log(plate.zoom) - .092 * folio::sq(t - film.apex);
            double scale = std::exp(std::lerp(f.zoom, want, u));
            for (int k = 0; k < 3; ++k) {
                const double v = (sites[k] * std::polar(1., -l.yaw * folio::rad)).imag();
                const double m = .060 * std::pow(c.path.mass(k), .23) * std::lerp(1., plate.size, u) /
                                 (1. + v * std::cos(l.pitch * folio::rad) / l.eye);
                auto bound = [&](double x, double offset, double extent) {
                    const double slope = .55 * m, intercept = .414 * m;
                    const double room = extent - intercept - .058;
                    return std::min((room - offset) / std::max(.0001, slope + x),
                                    (room + offset) / std::max(.0001, slope - x));
                };
                const auto delta = projected[k] - aim;
                scale = std::min({scale, bound(delta.real(), shift.real(), 1.),
                                  bound(delta.imag(), shift.imag(), folio::aspect)});
            }
            if (!(scale > .045))
                throw std::runtime_error("Unusable eclipse framing");
            f.closeZoom = std::log(scale);
        }
        std::vector<double> ceiling;
        for (const auto& f : film.frames)
            ceiling.push_back(f.closeZoom);
        const int radiusFrames = 98;
        for (int i = 0; i < film.count; ++i) {
            auto& f = film.frames[i];
            for (int j = std::max(0, i - radiusFrames); j <= std::min(film.count - 1, i + radiusFrames);
                 ++j) {
                const double safety = .76 * folio::sq((j - i) / 60.);
                f.closeZoom = std::min(f.closeZoom, ceiling[j] + safety);
            }
        }
        film.soften(&Frame::closeZoom, .191);
        // Pin the peak precisely. The taper has zero slope at the peak,
        // so it cannot introduce a hard zoom stop at the photograph.
        const int event = int(std::round(film.apex * 60.));
        const double lift = std::log(plate.zoom) - film.frames[event].closeZoom;
        for (int i = 0; i < film.count; ++i) {
            auto& f = film.frames[i];
            const double dt = film.time(i) - film.apex;
            const double close = f.closeZoom + lift * std::exp(-folio::sq(dt / .74));
            f.zoom = std::lerp(f.zoom, close, 1. - gold::rise(std::abs(dt), 5.86, 7.68));
            f.closeZoom = f.zoom;
        }
    }

    // Keep the illumination and the optical boundaries distinct. The two
    // sources can enter and leave the foreground shadow at different times.
    void light(Scene& s, const folio::Trio& p, const double* inv, const folio::Camera& c, double zoom,
               double meet) const {
        const int a = plate.front;
        const double normal = .060 * s.light.z * (.55 * zoom + .414);
        const double r = normal * std::pow(c.path.mass(a), .23) * inv[a];
        double cover = 0., contact = 0.;
        folio::Point direction{};
        for (int j : {plate.back, plate.other()}) {
            const double R = normal * std::pow(c.path.mass(j), .23) * inv[j];
            const auto delta = (p[j] - p[a]) * zoom;
            const double d = std::abs(delta);
            const double facing = gold::rise(inv[a] - inv[j], 0., .003) * gold::rise(meet, .05, .43);
            cover += .5 * facing * atelier::occultation(d, R, r);
            direction += (j == plate.back ? .60 : .40) * delta / std::hypot(d, .12 * R);
            contact = std::max(contact, facing * gold::rise((r + R - d) / R, -.49, .31));
        }
        s.optics.x = float(std::lerp(1., (inv[0] + inv[1] + inv[2]) / 3., meet));
        s.transit = {float(cover), float(direction.real()), float(direction.imag()), float(contact)};
        s.light.w *= float((1. - .83 * cover) * (1. - .72 * meet));
        s.sky.z *= float(1. - .57 * cover);
    }
};
} // namespace movement
