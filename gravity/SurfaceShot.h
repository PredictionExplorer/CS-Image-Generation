#pragma once
#include "MovingFrame.h"
#include "Fabric.h"

namespace gravity {
// The Tidal overview inherits Elastic's viewpoint and trail duration.
// Only the moving surfaces use the wave and contact data.
inline void compose(Scene& s, const MovingFrame& path, int id, double time) {
    if (!path.active())
        return;
    Basis frame = path.frameAt(time);
    s.axes[0] = pack(frame.u);
    s.axes[1] = pack(frame.v);
    s.axes[2] = pack(frame.n);
    s.surface = {float(path.kind()), .342f, .037f, .174f};
    s.eye.z = 0.f;
    s.light.y = 1.16f;
    s.light.z = id == 47 ? .88f : .998f;
    s.light.w = 1.23f;
    s.shape.z = .047f;
    s.shape.w = .87f;

    // Follow the mean tilt of the orbit. A low-pass residual, resolved along
    // the lens axes, leaves part of the sheet's pitch and roll visible. The
    // exact plane has a fully transported camera and zero residual tilt.
    const Vec lean = path.slowTilt(time);
    double yaw = std::atan2(s.lens.y, s.lens.x);
    const bool exact = path.kind() == Triangle;
    // Azimuth offsets for the landscape studies. The two coordinate systems
    // can give the same encounter quite different silhouettes.
    const auto focus = [time](double at, double width) {
        return std::exp(-.5 * std::pow((time - at) / width, 2.));
    };
    // Per-study art direction: camera bearing, elevation trim, trail
    // duration and a gentle descent timed to a particular passage.
    double offset = 0., lift = 0., dip = 0., low = 19.;
    switch (id) {
    case 41:
        offset = exact ? -41. : -44.;
        lift = exact ? 5. : 3.;
        s.light.x = 3.f;
        dip = focus(2.05, 1.35) + .93 * focus(15.6, 1.75);
        low = 16.;
        break;
    case 44:
        offset = exact ? -105. : 39.;
        dip = focus(8.8, 1.8);
        break;
    case 47:
        offset = -80.;
        dip = focus(14.7, 1.82);
        break;
    case 35:
        offset = exact ? -83. : 16.;
        lift = exact ? 5. : 4.;
        dip = focus(21.6, 1.6);
        break;
    }
    yaw += radians * offset;
    s.lens.x = std::cos(yaw);
    s.lens.y = std::sin(yaw);
    const double run = lean.y * std::cos(yaw) - lean.x * std::sin(yaw);
    const double across = lean.x * std::cos(yaw) + lean.y * std::sin(yaw);
    double pitch = std::atan2(s.lens.w, s.lens.z) + .36 * run;
    double bank = std::atan2(s.pose.w, s.pose.z) + .39 * across;
    pitch = 40. * radians + 23. * radians * std::tanh((pitch - 40. * radians) / (23. * radians));
    pitch += (low * radians - pitch) * dip + lift * radians;
    s.eye.w = float(3.56 - .81 * dip + .19 * std::cos(time * .5));
    bank = (23. * radians) * std::tanh(bank / (23. * radians));
    s.lens.z = std::cos(pitch);
    s.lens.w = std::sin(pitch);
    s.pose.z = std::cos(bank);
    s.pose.w = std::sin(bank);
    s.sky.x = .082f * std::tanh((s.sky.x + .021 * across) / .082);
    s.sky.y = float(.065 * pitch - .027 * run);
    s.sky.z = 1.22f;

    if (path.kind() == Tidal)
        return;

    // Two material-space wavefronts at most. The pericentre record holds the
    // pair centre at emission; a pulse does not chase the stars afterwards.
    int i = 0;
    for (const auto& event : path.passages()) {
        double age = time - event.t;
        if (age < 0. || age >= 1.55)
            continue;
        double envelope =
            (1. - std::exp(-age * 18.)) * std::exp(-age * 1.47) * std::pow(1. - std::pow(age / 1.55, 3), 2);
        double strength = 1. / (1. + std::pow(event.distance / .42, 3));
        s.waves[i] = {float(event.location.x), float(event.location.y), float(age),
                      float(envelope * strength)};
        s.tints[i] = (s.color[event.first] + s.color[event.second]) * .5f;
        if (++i == 2)
            break;
    }
}
} // namespace gravity
