#pragma once

#include "../mesh/Presets.h"
#include <cmath>
#include <stdexcept>

namespace gold {
inline bool enabled(const weave::Preset* finish) {
    return finish && finish->finish >= weave::GoldII;
}
inline bool scored(int finish) {
    return finish == weave::Director || finish == weave::Passage;
}
inline bool feature(const weave::Preset* finish) {
    return finish && scored(finish->finish);
}

// All angles live in the transported Triangle frame. These cues are tied
// to the measured minima in this pair of recordings.
inline double encounter(int id) {
    if (id == 41)
        return 17.7121;
    if (id == 47)
        return 14.85943;
    throw std::invalid_argument("Only #41 and #47 have an authored camera path");
}
inline double rise(double time, double start, double end) {
    double a = std::clamp((time - start) / (end - start), 0., 1.);
    return a * a * a * (10. + a * (-15. + 6. * a));
}
inline double passage(double t, double first, double apex, double last) {
    return rise(t, first, apex) - rise(t, apex, last);
}

// Only the director's cut changes playback speed. Integrate a positive,
// flat-topped quintic rate curve, normalizing each side independently so
// the first, closest selected and last instants stay on their original cues.
inline double filmTime(const weave::Preset* finish, int id, double t) {
    if (!feature(finish))
        return t;
    const double event = encounter(id);
    const double u = std::abs(t - event);
    const double a = id == 41 ? .86 : .88, b = id == 41 ? 2.84 : 2.70;
    const double speed = id == 41 ? .136 : .064;
    const double extent = t < event ? event : gravity::duration - event;
    const double x = std::clamp((u - a) / (b - a), 0., 1.);
    const double integral = std::min(u, a) + (b - a) * (x - 2.5 * x * x * x * x + 3 * x * x * x * x * x -
                                                        x * x * x * x * x * x);
    const double fast = (extent - speed * (a + b) * .5) / (extent - (a + b) * .5);
    const double held = speed * integral + fast * (u - integral);
    return std::clamp(event + (t < event ? -held : held), 0., gravity::duration);
}

struct Camera {
    double yaw, pitch, bank, distance, zoom, tail;
};
// Choreograph a few accents around actual approaches. At the slow shot the
// camera and the light keep moving while orbital time advances more slowly.
inline float accents(Scene& s, int number, double t, const gravity::MovingFrame& path) {
    s.waves[0] = s.waves[1] = {};
    const double centre = encounter(number);
    const bool feature = scored(int(s.material.wire.x));
    float glint = 0.f;
    for (const auto& hit : path.passages()) {
        if (hit.t < 0.)
            continue;
        bool strongest = std::abs(hit.t - centre) < .01;
        bool secondary = number == 41
                             ? (hit.t < 1. || (hit.t > 7. && hit.t < 8.) || (hit.t > 26.5 && hit.t < 27.5))
                             : ((hit.t > 4. && hit.t < 5.) || (hit.t > 9. && hit.t < 10.) ||
                                (hit.t > 25.5 && hit.t < 26.5));
        if (!strongest && !secondary)
            continue;
        double age = feature && strongest ? (t - hit.t) * .88 : s.clock.x - hit.t;
        if (age < -.85 || age >= 1.8)
            continue;
        double power = strongest ? 1. : .48;
        double duration = feature && strongest ? .25 : .125;
        glint += float(power * std::exp(-.5 * std::pow(age / duration, 2.)));
        if (age < 0.)
            continue;
        double strength =
            (1. - std::exp(-age * 16.)) * std::exp(-1.37 * age) * std::pow(1. - std::pow(age / 1.8, 3), 2.);
        s.waves[0] = {float(hit.location.x), float(hit.location.y), float(age), float(strength * power)};
    }
    return glint;
}
inline void compose(Scene& s, int number, double t, const gravity::MovingFrame& path) {
    const bool a = number == 41;
    const double event = encounter(number);
    const double high = passage(t, 1.9, a ? 9.4 : 8.3, event);
    const double dive = passage(t, a ? 11.9 : 10.2, event, a ? 21.6 : 19.7);
    const double turn = passage(t, event + .45, a ? 24.4 : 23.4, 30.);
    const double end = rise(t, 25., 30.);
    const double opening = 1. - rise(t, .2, 6.2);
    const double hero = std::exp(-.5 * std::pow((t - event) / (a ? 1.56 : 1.30), 2.));
    const int mode = int(s.material.wire.x);
    Camera lens{};
    lens.yaw = a ? -44. + t * 3.65 + 43. * rise(t, .24, 7.14) + 33. * rise(t, 6.2, 14.4) +
                       9. * rise(t, 13.4, 18.8) + 67. * rise(t, 17.6, 27.5) - 9. * opening
                 : -62. - t * 3.48 - 21. * rise(t, 1., 9.) - 71. * rise(t, 8., 16.7) -
                       76. * rise(t, 17.5, 27.9) - 6. * opening - 12. * dive;
    lens.pitch =
        32. - (a ? 14. : 16.) * opening + 34. * high - 15.5 * dive + 24. * turn - (a ? 6. : -1.) * end;
    lens.bank = -4. * std::cos(.39 * t) + 5. * dive - 4. * turn;
    lens.distance = 2.71 - .65 * opening + 1.45 * high - .99 * dive + .61 * turn + .94 * end;
    lens.zoom = (a ? 1.15 : 1.33) * (1. + .09 * opening - .13 * high + .57 * hero - .26 * end);
    lens.tail = (a ? 2.48 : 1.95) - .72 * opening - 1.04 * hero + .36 * turn;
    if (scored(mode)) {
        // A much closer pass. The two flights approach the foreground
        // star from different azimuths and ease out through a wide orbit.
        double near = passage(t, event - 3.30, event, event + 3.2);
        double push = passage(t, event - 4.60, event, event + 4.);
        lens.yaw = a ? -53. + 79. * rise(t, 0., 10.2) - 10. * rise(t, 9.7, 17.6) +
                           158. * rise(t, 17.4, 29.8) - 21. * push
                     : -73. - 23. * rise(t, 0., 6.3) - 101. * rise(t, 4.7, 14.8) -
                           137. * rise(t, 15., 29.5) + 15. * push;
        lens.distance -= .43 * push + near * (a ? .49 : .54);
        lens.pitch += (a ? 4. : 9.6) * push + (a ? 2. : 3.) * near;
        lens.bank += 5. * push - 6. * near;
        lens.zoom += (a ? 1.45 : 1.36) * push + .65 * near;
        lens.tail = (a ? 2.55 : 2.10) - .66 * opening - (a ? 1.93 : 1.82) * push + .17 * turn -
                    (a ? .32 : .098) * near;
    }
    // The wide shots in Close Passage climb to a nearly perpendicular
    // view, then end low enough to put the horizon back in the picture.
    if (mode == weave::Passage) {
        lens.pitch += 18.6 * high + 12.4 * turn - (a ? 13.3 : 20.3) * end;
        lens.bank *= 1. - .89 * end;
        lens.yaw -= (a ? 5. : 28.) * rise(t, 23.6, 29.85);
        lens.distance += 2.45 * high + .55 * turn - 1.14 * end;
        lens.zoom *= 1. - .088 * end;
        lens.tail -= .63 * end;
    }
    double yaw = lens.yaw * gravity::radians, pitch = lens.pitch * gravity::radians,
           bank = lens.bank * gravity::radians;
    s.lens = {float(cos(yaw)), float(sin(yaw)), float(cos(pitch)), float(sin(pitch))};
    s.eye = {0, 0, 0, float(lens.distance)};
    s.pose = {0, 0, float(cos(bank)), float(sin(bank))};
    s.plate.z = float(lens.zoom);
    s.light.x = float(lens.tail);
    s.light.z = a ? .83f : .77f;
    s.sky.x = float(.072 * sin(yaw));
    s.sky.y = float(.055 * pitch - .02);
    s.sky.z = .87f;
    s.cinema = {float(opening), float(high), float(hero), float(end)};
    s.optics = {1.f, float(.82 + opening * 1.36 + hero * 1.65 - high * .43), a ? .37f : 1.72f, .86f};

    // An individual balance of rose gold, platinum and deep yellow gold.
    // In Aurora the same three bodies retain their warm/cool identities.
    if (mode == weave::AuroraII) {
        s.color[0] = {1.63f, .102f, 1.05f, 1};
        s.color[1] = {.042f, 1.47f, 2.37f, 1};
        s.color[2] = {.27f, 1.94f, .56f, 1};
    } else {
        s.color[0] = {2.45f, a ? .39f : .30f, .05f, 1};
        s.color[1] = {2.22f, 1.83f, a ? 1.32f : 1.60f, 1};
        s.color[2] = {2.43f, a ? 1.14f : 1.22f, .11f, 1};
    }
    s.surface.y = s.surface.y + .008f - .059f * float(opening) + .014f * float(high);
    s.surface.w += .003f;
    s.surface.z = .034f;
    s.optics.w = accents(s, number, t, path);
    s.light.y *= 1.f + .15f * float(hero);
    if (mode == weave::Passage) {
        s.color[0] = {2.45f, a ? .57f : .30f, .05f, 1};
        s.color[1] = {1.81f, 1.94f, a ? 1.96f : 2.18f, 1};
        s.surface.y -= .101f * float(end);
        s.optics.y += 1.23f * float(end);
    }
}
} // namespace gold
