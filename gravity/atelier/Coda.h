#pragma once
#include "Design.h"
#include "Flight.h"
namespace atelier {
// Optional #47 experiments. Every version uses Vesper's exposure clock,
// the same opening and eclipse, and the exact same endpoint for looping.
enum class Coda { Original, Hush, Echo, Fermata, Crown, Dawn, Tern, Bridge, Meridian, Alba };
inline constexpr std::string_view codas[] = {"",     "Hush", "Echo",   "Fermata",  "Crown",
                                             "Dawn", "Tern", "Bridge", "Meridian", "Alba"};
static_assert(std::size(codas) == size_t(Coda::Alba) + 1);

inline Coda codaFor(std::string_view name) {
    for (unsigned i = 1; i < std::size(codas); ++i)
        if (name == codas[i])
            return static_cast<Coda>(i);
    return Coda::Original;
}
inline Look baseLook(std::string_view name) {
    return codaFor(name) == Coda::Original ? select(name) : Vesper;
}

struct Framing {
    double yaw, pitch, bank, distance, zoom, x, y, trail;
};
// The geometric lens marks come from the server's perspective search
// at 22.15 s. An instant of order in a freely moving system. A mark
// directs a single camera, with no per-object shifts or scaling.
inline Framing codaLens(Coda ending, double time, double trail) {
    const double u = time - 22.15;
    const double drift = time - 22.25;
    switch (ending) {
    case Coda::Crown:
        return {86.2886028 - 1.06 * u,
                20.0176449 - 4. * u + .55 * u * u,
                -9.5734093 - .7 * u,
                3.10,
                2.23442030 + .18 * u - .073 * u * u,
                -.02247472,
                .15228380,
                .27};
    case Coda::Dawn:
        return {131.2880516 - 6.1 * u,
                3. + 1.59 * u * u,
                -2.2569362 - .48 * u,
                3.10,
                1.68027345 + .012 * u,
                .0532118,
                .05201091,
                .52};
    case Coda::Meridian:
        return {131.1162357 - 6.24 * u, 1.74 * u * u, -.81 * u, 3.10,
                1.75384526 + .02 * u,   .05526766,    -.026,    .28};
    case Coda::Alba:
        return {129.7364693 - 7.73 * u,
                -2.12 + 1.97 * u * u,
                1.9 - .72 * u,
                2.54,
                1.75912651 + .022 * u,
                .06271868,
                -.046,
                .48};
    case Coda::Tern:
        return {133.1566143 - 5.53 * u,
                27.7203865 + 1.52 * u,
                4.6839814 - 1.06 * u,
                3.10,
                1.53431373 + .034 * u,
                .02028932,
                .14880361,
                .59};
    case Coda::Bridge:
        return {125.4411869 - 3.33 * u,
                18.5722141 - .88 * u,
                -16.5037068 - 1.71 * u,
                3.10,
                1.64186497 + .029 * u,
                .05156439,
                .05469739,
                .46};
    case Coda::Fermata:
        return {
            122.8 - drift * 1.52, 58.3 + drift * .63, -19., 3.85, .941 - .017 * drift, .026, .143, trail};
    case Coda::Hush:
    case Coda::Echo:
        return {128.9 - drift * 1.52,
                42.5 + drift * .63,
                -3.45,
                3.19,
                1.031 - .017 * drift,
                -.021,
                .146,
                trail};
    default:
        throw std::invalid_argument("No additional camera for original");
    }
}
inline void quietPassage(Scene& s, Coda ending, double time) {
    if (ending == Coda::Original || time <= 18.35 || time >= 26.65)
        return;
    const double w = gold::rise(time, 18.35, 21.05) * (1. - gold::rise(time, 23.69, 26.65));
    const double light = gold::rise(time, 18.80, 21.34) * (1. - gold::rise(time, 23.41, 25.83));
    const bool high = ending == Coda::Fermata;
    // Hush and Echo deliberately share one dolly. The third take moves
    // closer to the plane normal, giving the older loops more space.
    auto ease = [&](double now, double goal) { return now + (goal - now) * w; };
    double yaw = std::atan2(s.lens.y, s.lens.x) / gravity::radians;
    double pitch = std::atan2(s.lens.w, s.lens.z) / gravity::radians;
    double bank = std::atan2(s.pose.w, s.pose.z) / gravity::radians;
    const auto f = codaLens(ending, time, s.light.x);
    // Setting the lens also clears the principal point. Retain the
    // camera's original tracking offset through both handovers.
    const auto original = s.pose;
    gold::point(s, ease(yaw, f.yaw), ease(pitch, f.pitch), ease(bank, f.bank));
    s.eye.w = float(ease(s.eye.w, f.distance));
    s.plate.z = float(ease(s.plate.z, f.zoom));
    s.pose.x = float(ease(original.x, f.x));
    s.pose.y = float(ease(original.y, f.y));
    s.light.x = float(ease(s.light.x, f.trail));
    s.sky.x = .072f * s.lens.y;
    s.sky.y = .055f * std::atan2(s.lens.w, s.lens.z) - .02f;
    if (ending >= Coda::Crown) {
        const float key = float(light);
        s.engraving.z = key * (ending == Coda::Dawn ? .26f : .43f);
        s.light.y *= 1.f - .16f * key;
        s.light.w *= 1.f - .44f * key;
        s.material.wire.y *= 1.f + .21f * key;
        s.material.response.y *= 1.f + .54f * key;
        if (ending == Coda::Dawn)
            s.cinema.w += .97f * key;
        if (ending == Coda::Meridian || ending == Coda::Alba) {
            const bool cool = ending == Coda::Alba;
            const float pause = float(gold::rise(time, 18.6, 20.68) * (1. - gold::rise(time, 23.65, 25.9)));
            s.light.w *= 1.f - pause;
            s.cinema.w += (cool ? 2.4f : .71f) * key;
            s.engraving.z = (cool ? .19f : .28f) * key;
            s.material.wire.y *= 1.f - .11f * key;
            s.sky.z *= 1.f - .51f * key;
            if (cool) {
                s.color[1].x *= 1.f - .37f * key;
                s.color[1].z *= 1.f + .35f * key;
                s.material.response.x *= 1.f + 1.33f * key;
            }
        }
        return;
    }
    const float pen = ending == Coda::Hush ? 0.f : high ? .82f : .47f;
    s.engraving = {pen * float(light), 1.f, float(light) * (high ? .82f : .66f), high ? 1.03f : .91f};
    s.light.w *= float(1. - .18 * light);
    s.light.y *= float(1. - .15 * light);
    s.material.response.y *= float(1. + (high ? 2.6 : .72) * light);
}
} // namespace atelier
