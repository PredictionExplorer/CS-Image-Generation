#pragma once
#include "Camera.h"
#include <iomanip>
#include <sstream>
#include <string_view>

// Photographs have no film clock, per-token direction, frozen foreground
// order or timeline. A packet identifies one source sample and a camera.
// Several packets may share one upload of the orbit and its tracer cache.
namespace photography {
using folio::clamp;
using folio::Lens;
using folio::Point;
using folio::sq;
using folio::Trajectory;
using folio::Trio;
enum Kind { Eclipse = 1, Slingshot, Horizon, Orbit, Inscription, Syzygy };
constexpr std::string_view names[] = {"",      "Eclipse",     "Slingshot", "Horizon",
                                      "Orbit", "Inscription", "Syzygy"};
inline StellarMaterial treatment() {
    const char* arg = std::getenv("GRAVITY_BODIES");
    if (!arg)
        return StarOriginal;
    constexpr std::string_view names[] = {
        "Original", "Solar",     "Strata",   "Vitreous", "Helios",  "Boreal",  "Gilded", "Atlas",
        "Radiant",  "Nightfall", "Meridian", "Solstice", "Equinox", "Aurelia", "Sable",  "Opaline"};
    static_assert(std::size(names) == StarOpaline + 1);
    for (size_t i = 0; i < std::size(names); ++i)
        if (arg == names[i])
            return StellarMaterial(i);
    throw std::invalid_argument("Unknown stellar material");
}
inline bool engraved(StellarMaterial material) {
    return material == StarAtlas || material == StarNightfall || material == StarMeridian ||
           material == StarEquinox || material == StarAurelia || material == StarOpaline;
}

// Separate the two warm inks without changing the motion or the preset
// character. Preserve pale blue and violet families as distinct colours.
inline void separateSpectra(Scene& s) {
    for (int k = 0; k < 3; ++k) {
        auto& c = s.color[k];
        if (k == int(s.order.w)) {
            c.y = std::clamp(c.y * 1.081f, 1.28f, 1.66f);
            c.z *= .92f;
        } else if (c.x > 2.3f && c.y < 1.f) {
            // The third curve should read as copper even where it crosses
            // the golden one. Keep the rose and carmine accents.
            float t = gold::rise(c.y, .198, .65);
            c.y = std::min(.339f, c.y * (1.f - .58f * t));
            c.z = std::max(c.z, .099f + .032f * t);
            c.x *= 1.029f;
        } else {
            const float ice = gold::rise(c.y - c.x, -.52, 1.05);
            c.x *= .84f - .11f * ice;
            c.z *= 1.039f;
        }
    }
}

struct Negative {
    int kind = 0, step = 0, from = 0, front = 0, back = 1;
    Lens lens;
    double zoom = 1., size = 1., pressure = 1.;
    Point offset{};
    int other() const { return 3 - front - back; }
    void check() const {
        if (!(kind >= Eclipse && kind <= Syzygy && step > from && from >= 0 && step < 1000000 && front >= 0 &&
              front < 3 && back >= 0 && back < 3 && front != back && std::abs(lens.yaw) <= 360. &&
              lens.pitch >= 0. && lens.pitch <= 90. && std::abs(lens.bank) <= 85. && lens.eye >= 2.2 &&
              lens.eye <= 12. && zoom > .05 && zoom <= 21. && size >= .1 && size <= 1.4 && pressure > .1 &&
              pressure <= 3. && std::abs(offset) <= 26.))
            throw std::invalid_argument("Invalid photograph");
    }
    std::string packet() const {
        check();
        std::ostringstream out;
        out << std::setprecision(17) << kind << " " << step << " " << from << " " << front << " " << back
            << " " << lens.yaw << " " << lens.pitch << " " << lens.bank << " " << lens.eye << " " << zoom
            << " " << size << " " << pressure << " " << offset.real() << " " << offset.imag();
        return out.str();
    }
    static Negative read(const std::string& text) {
        std::istringstream stream(text);
        Negative p;
        double x, y;
        if (!(stream >> p.kind >> p.step >> p.from >> p.front >> p.back >> p.lens.yaw >> p.lens.pitch >>
              p.lens.bank >> p.lens.eye >> p.zoom >> p.size >> p.pressure >> x >> y))
            throw std::invalid_argument("Incomplete photograph");
        stream >> std::ws;
        if (!stream.eof())
            throw std::invalid_argument("Excess camera parameters");
        p.offset = {x, y};
        p.check();
        return p;
    }
};

// Fix one identity for each of the three stars across the entire set.
// A token number is a file key only. Palette and rotation depend on mass.
inline void pigment(folio::Camera& c, const Negative& p) {
    const double hue = c.path.mass(0) * 43.771 + c.path.mass(1) * 8.126 + c.path.mass(2) * 59.52;
    c.phase = std::fmod(hue * 2.358, 2. * M_PI);
    c.palette = int(std::floor(hue * 7.)) % 6;
    c.character = hue - std::floor(hue);
    c.variant = std::cos(c.phase);
    c.hand = c.path.mass(p.front) > c.path.mass(p.back) ? 1. : -1.;
    c.front = p.front;
    c.back = p.back;
    c.hit.a = p.front;
    c.hit.b = p.back;
}

template <class Rig> Scene expose(const Rig& rig, const Negative& negative) {
    const auto& c = rig.collection;
    const auto& p = negative;
    const auto& lens = p.lens;
    const bool eclipse = p.kind == Eclipse || p.kind == Syzygy, ink = p.kind == Inscription,
               low = p.kind == Horizon;
    const double focus = eclipse ? 1. : p.kind == Slingshot ? .28 : 0.;
    const double step = p.step;
    const double source = step * 30. / (rig.last - rig.start);
    const auto raw = c.path.points(step);
    Scene s{};
    s.clock = {float(source), float(rig.start), float((rig.last - rig.start) / 30.), float(rig.last)};
    s.plate = {float(rig.w), float(rig.h), float(p.zoom), float(rig.start + step)};
    s.axes[0] = {1, 0, 0, 0};
    s.axes[1] = {0, 1, 0, 0};
    s.axes[2] = {0, 0, 1, 0};
    s.surface = {float(Triangle), .29f, .028f, .17f};
    s.shape = {.465f, .182f, .054f, .87f};
    s.light = {float((step - p.from) / s.clock.z), 1.f, float(p.size), 1.f};
    if (ink)
        s.light.x = std::min(1.f, s.light.x * .18f);
    weave::dress(s, *rig.finish, rig.support, source);
    c.paint(s);
    gold::point(s, lens.yaw, lens.pitch, lens.bank);
    s.eye = {0, 0, 0, float(lens.eye)};
    s.pose.x = float(p.offset.real());
    s.pose.y = float(p.offset.imag());
    s.design = {atelier::Folio, float(2.7 + source), float(focus), unsigned(rig.number)};
    s.sky = {.072f * s.lens.y, float(.055 * lens.pitch * folio::rad - .02), low ? .58f : .74f, 1.f};
    s.optics = {1.f, float(.69 + 1.18 * focus), float(c.phase), .38f};
    s.cinema = {0, float(1. - focus), float(focus), low ? .8f : .33f};
    s.returnLight = {0, 0, 0, 8};
    s.shape.z = float(.049 + .012 * c.character);
    s.material.wire.y *= low ? 1.16f : 1.083f;
    s.material.response.y *= float(1.27 + .25 * std::cos(c.phase));
    s.surface.y *= float((1. - .31 * focus) * (1. - .63 * focus * (1. - p.size)));
    s.surface.w *= float(1. - .54 * focus * (1. - p.size));
    s.light.w *= eclipse ? .37f : ink ? .10f : low ? .53f : 1.f;
    s.engraving = {ink ? .795f : 0.f, 1.f, ink ? .76f : low ? .24f : 0.f, 1.16f};
    s.paper = {float((step - p.from) / step), ink ? 1.f : 0.f, float(c.palette), float(c.character)};
    s.insert = {0, 0, eclipse ? .88f : 0.f, 0};
    std::array<int, 3> order{0, 1, 2};
    std::array<double, 3> depth{}, radius{};
    Trio projected;
    for (int k = 0; k < 3; ++k) {
        auto body = rig.rotated(s, s.plate.w, k);
        const auto q = rig.project(s, k);
        const float r = Rig::radius(s, body.w);
        body.z -= r / s.plate.z;
        s.contact[k] = body;
        depth[k] = q.inv;
        radius[k] = r * q.inv;
        projected[k] = {q.x, q.y};
        const double d = std::min(std::abs(raw[k] - raw[(k + 1) % 3]), std::abs(raw[k] - raw[(k + 2) % 3]));
        s.encounter[k] = float(.69 * std::exp(-sq(d / .46)));
    }
    fabric::insertKnots(s);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return depth[a] < depth[b]; });
    s.order = {float(order[0]), float(order[1]), float(order[2]), float(p.front)};
    if (eclipse) {
        if (depth[p.front] <= depth[p.back])
            throw std::runtime_error("Reversed eclipse");
        const Point difference = projected[p.back] - projected[p.front];
        const double d = std::abs(difference), r = radius[p.back];
        double cover = atelier::occultation(d, r, radius[p.front]);
        auto direction = difference / std::hypot(d, .12 * r);
        s.optics.x = float(.5 * (depth[p.front] + depth[p.back]));
        if (p.kind == Syzygy) {
            const int other = p.other();
            const Point secondary = projected[other] - projected[p.front];
            const double part = atelier::occultation(std::abs(secondary), radius[other], radius[p.front]);
            if (depth[p.front] <= depth[other] || std::min(cover, part) <= 0. || std::max(cover, part) >= 1.)
                throw std::runtime_error("Both rear stars must form visible crescents");
            cover = .5 * (cover + part);
            direction =
                .60 * direction + .40 * secondary / std::hypot(std::abs(secondary), .12 * radius[other]);
            s.optics.x = float((depth[0] + depth[1] + depth[2]) / 3.);
            s.light.w *= .24f;
        }
        s.transit = {float(cover), float(direction.real()), float(direction.imag()), 1.f};
        s.light.w *= float(1. - .83 * cover);
        s.sky.z *= float(1. - .57 * cover);
    }
    s.brush = {1, ink ? .9f : float(p.pressure), ink ? float(p.pressure) : 1.f, float(.063 * source)};
    s.spread = {1.15f, 1.15f, 1.15f, ink ? .92f : .73f};
    c.stroke.travel.apply(s);
    s.horizon = {.95f, low ? .83f : 0.f, float(.58 * std::sin(c.phase)), low ? .83f : 0.f};
    const float dim = eclipse ? .44f : ink ? .82f : 1.f;
    s.movement = {22.52f, .42f * dim, .67f * dim, 1.f};
    return s;
}

template <class Rig> std::vector<Scene> load(Rig& rig, const char* rows) {
    auto& c = rig.collection;
    if (!c.stroke.active() || std::getenv("GRAVITY_MOVEMENT") || std::getenv("GRAVITY_TAKE") ||
        std::getenv("GRAVITY_PLATE") || std::getenv("GRAVITY_SHUTTER"))
        throw std::invalid_argument("Photographs require an independent Cadence exposure");
    c.stroke.orient(rig.motion);
    c.path.prepare(rig.motion, int(rig.start), int(rig.last));
    std::vector<Scene> result;
    std::istringstream lines(rows);
    std::string line;
    while (std::getline(lines, line)) {
        auto p = Negative::read(line);
        if (result.size() >= 512)
            throw std::invalid_argument("Too many photographic exposures");
        if (result.empty())
            pigment(c, p);
        if (p.front != c.front || p.back != c.back)
            throw std::invalid_argument("Inconsistent subject identity");
        result.push_back(expose(rig, p));
        if (!std::getenv("GRAVITY_FULL_TRACERS"))
            result.back().stellar.y = float(result.size());
    }
    if (result.empty())
        throw std::invalid_argument("No photographic exposures");
    return result;
}
} // namespace photography
