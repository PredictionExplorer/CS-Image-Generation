#pragma once
#include "../gold/Detail.h"
#include "Types.h"
namespace atelier {
// The slow study explores an interval of the same replay, either side
// of the measured local minimum. Its derivative is positive on both sides.
inline double score(Look look, const weave::Preset* preset, int number, double t) {
    if (look != Adagio && !closeStudy(look))
        return gold::filmTime(preset, number, t);
    const bool a = number == 41;
    const double event = gold::encounter(number);
    if (vesper(look)) {
        // Slow only the centre of the turn. The map has a strictly
        // positive derivative and rejoins the excerpt at the edges.
        const double u = (t - event) / 3.6;
        const double inner = std::max(0., 1. - u * u);
        t = event + (t - event) * (1. - (a ? .47 : .925) * std::pow(inner, 4));
    }
    double side = t < event ? event : gravity::duration - event;
    double span = a ? (t < event ? 3.62 : 2.72) : (t < event ? 2.13 : 1.92);
    double slow = look == Orrery ? (a ? .036 : .00225) : (a ? .057 : .031);
    double x = std::abs(t - event) / side;
    return event + (t - event) * (slow + (span / side - slow) * x * x * (2. - x));
}

inline void flightLens(Scene& s, Look look, int number, double t) {
    if (!singleTake(look))
        return;
    const bool a = number == 41;
    const double event = gold::encounter(number);
    double far = gold::passage(t, 2., a ? 9.4 : 8.3, event);
    double out = gold::rise(t, 24., 30.);
    double altitude = std::atan2(s.lens.w, s.lens.z) / gravity::radians;
    double yaw = std::atan2(s.lens.y, s.lens.x) / gravity::radians;
    double roll = std::atan2(s.pose.w, s.pose.z) / gravity::radians;
    if (look == Flight) {
        double start = 1. - gold::rise(t, .23, 4.95);
        double push = gold::passage(t, event - 4.6, event, event + 3.75);
        yaw += start * (a ? 17. : 11.) + push * (a ? 64. : -26.);
        altitude += start * (a ? -12.5 : 11.) - 16. * far;
        altitude += push * (a ? 3.5 : 1.9);
        roll += start * (a ? 7. : -2.) - push * 4.7;
        s.eye.w += 1.4f * push;
        s.surface.y -= float((a ? .16 : .079) * start + .107 * push);
    } else if (look == Procession || allTime(look)) {
        double early = gold::rise(t, .0, 6.45);
        double arc = gold::passage(t, 15.2, 22.2, 30.);
        double near = gold::passage(t, event - 5.8, event, event + 4.7);
        altitude =
            (a ? 18. : 12.) + (a ? 6. : 12.) * early + 13.1 * far - 11.5 * near + 14.2 * arc - 11.4 * out;
        yaw = a ? -46. + .94 * t + 28. * gold::rise(t, 2., 13.6) + 108. * gold::rise(t, 15.3, 29.2)
                : -64. - 1.42 * t - 90. * gold::rise(t, 2.2, 16.5) - 77. * gold::rise(t, 15.4, 29.6);
        roll = 4.3 * cos(.38 * t + .2) - 3.1 * near;
        s.eye.w = float(2.39 + .83 * far - .91 * near + .39 * arc);
        s.light.x = float(1.98 - .71 * near + .31 * far);
        s.plate.z = float((a ? 1.17 : 1.32) * (1. + .51 * near - .17 * out));
        s.surface.y = float(.233 + .035 * far - .044 * near);
    } else if (look == Adagio || closeStudy(look)) {
        double high = gold::passage(t, 1., a ? 8.2 : 6.6, event);
        double close = gold::passage(t, a ? 9.2 : 8., event, a ? 24.8 : 22.8);
        double release = gold::passage(t, event, 24.3, 30.);
        yaw = a ? -72. + 2.1 * t + 29. * gold::rise(t, 1., 12.5) + 62. * gold::rise(t, 17., 29.7)
                : -112. - 2.45 * t - 44. * gold::rise(t, 0., 15.6) - 36. * gold::rise(t, 16., 29.4);
        altitude = 13. + 39. * high + (a ? 8.2 : 14.6) * close + 31. * release;
        roll = -5.1 * cos(.29 * t) + 2.4 * close;
        s.eye.w = float(2.07 + 1.15 * high - .88 * close + 1.18 * release);
        s.light.x = float(1.71 - .98 * close + .31 * release);
        s.plate.z = float((a ? 1.23 : 1.52) * (1. + 1.03 * close - .38 * out));
        s.surface.y = float(.196 + .071 * high + .031 * close + .05 * release);
        if (closeStudy(look)) {
            double opening = 1. - gold::rise(t, .3, 6.2);
            double focus = gold::passage(t, event - 6.8, event, event + 6.6);
            yaw += opening * (a ? 27. : 25.) + focus * (a ? 72. : -9.);
            altitude += opening * (a ? -8. : 8.) + focus * (a ? 1.8 : -1.);
            s.eye.w += float(.68 * opening + 1.1 * focus);
            s.surface.y -= float(.112 * opening + .055 * focus);
        }
    }
    if (engraving(look) && !paired(look)) {
        const double up = gold::rise(t, a ? 20.4 : 18.4, 27.85);
        // Rotate onto the measured long axis of the complete developed path.
        if (a)
            yaw += up * (12. - yaw);
        else
            yaw += up * (-320. - yaw);
        roll *= 1. - up;
        double top = look == Gilt ? (a ? 72. : 61.) : 90.;
        altitude += (top - altitude) * up;
        s.eye.w += float(1.9 * up);
        s.light.x += float((.76 - s.light.x) * up);
    }
    if (returning(look)) {
        double reverse = gold::rise(t, 24.13, 29.99);
        altitude += reverse * ((a ? 8.5 : 15.) - altitude);
        s.eye.w += .87f * float(reverse);
        s.surface.y -= .103f * float(reverse);
    }
    if (twoBody(look)) {
        const double low = gold::passage(t, a ? 9.1 : 7.8, event, a ? 24.7 : 23.1);
        if (a) {
            // The platinum body passes above the nearer yellow one.
            yaw += low * (-4.1 - 6.4 * (t - event) - yaw);
            altitude += low * (10.35 - altitude);
            roll += low * (4.8 - roll);
        } else {
            altitude += low * (15.1 - altitude);
            // In the approach the smaller body lies on the camera side
            // of the copper body for the whole apparent overlap.
            yaw -= low * 91.6;
            roll += low * 6.4;
            if (vesper(look))
                altitude += low * 5.8;
        }
    }
    if (look == Chiaroscuro) {
        // The first wide pass follows the lip of a well. Let the
        // horizon fall away as the other two bodies separate.
        double graze = gold::passage(t, 2., a ? 7.55 : 6.87, a ? 15.7 : 12.4);
        double onReturn = gold::passage(t, event, 23.65, 28.4);
        altitude -= 23.6 * graze + 11.8 * onReturn;
        yaw += (a ? 20. : -15.) * graze + (a ? -7.8 : 10.) * onReturn;
        roll += (a ? 6.8 : -4.1) * graze;
        s.eye.w -= float(.65 * graze);
        s.surface.y -= float(.039 * graze);
    }
    if (vesper(look)) {
        double sweep = gold::passage(t, 2.2, a ? 7.6 : 6.72, a ? 14.3 : 11.76);
        altitude -= (a ? 17.2 : 12.1) * sweep;
        yaw += (a ? 15.2 : -11.8) * sweep;
        roll += (a ? 3.3 : -3.32) * sweep;
    }
    if (look == Palimpsest || (vesper(look) && a)) {
        // Ease towards the normal of the orbit at the end of the
        // encounter, then sink back into the closing close-up.
        double lift = gold::passage(t, event + .36, a ? 23.12 : 21.51, 28.27);
        altitude += lift * ((a ? 72. : 67.) - altitude);
        roll *= 1. - lift;
        s.eye.w += float(1.14 * lift);
    }
    if (look == Relief) {
        double lean = gold::passage(t, 6., event, 25.2);
        altitude -= 7.7 * far + 6.8 * lean;
        s.surface.y -= float(.055 * lean);
    }
    gold::point(s, yaw, altitude, roll);
    s.sky.x = .072f * s.lens.y;
    s.sky.y = float(.055 * altitude * gravity::radians - .02);
}

// Fraction of the rear disc covered in the image plane. This drives
// the light on the wires. The radii measure the displayed artwork.
inline double occultation(double d, double R, double r) {
    if (d >= R + r)
        return 0.;
    if (d <= std::abs(R - r))
        return std::min(1., r * r / (R * R));
    auto segment = [](double x) {
        double a = std::acos(std::clamp(x, -1., 1.));
        return a - .5 * std::sin(2. * a);
    };
    double near = segment((d * d + r * r - R * R) / (2. * d * r));
    double far = segment((d * d + R * R - r * r) / (2. * d * R));
    return std::clamp((far + (r * r / (R * R)) * near) / M_PI, 0., 1.);
}
template <class Rig> void approach(const Rig& rig, Scene& s, double t) {
    const bool a = rig.number == 41;
    const double event = gold::encounter(rig.number);
    bool measured = closeStudy(rig.look);
    const float first = measured ? float(1. - gold::rise(t, .54, 6.04))
                                 : float(1. - gold::rise(t, a ? 1.7 : .7, a ? 3.9 : 3.7));
    const float second =
        measured ? float(gold::passage(t, event - 5.94, event, event + 5.91))
                 : float(gold::passage(t, event - (a ? 3.8 : 3.02), event, event + (a ? 3.72 : 3.13)));
    const float home = returning(rig.look) ? float(gold::rise(t, 24.08, 29.93)) : 0.f;
    const float w = first + second + home;
    // Keep a constant radius in the moving plane throughout the take.
    // The two independent recordings have different spatial scales.
    const bool fixed = rig.look == Orrery;
    if (fixed)
        s.light.z *= a ? .717f : .090f;
    if (w == 0.f)
        return;
    const bool opening = first > 0 || home > 0;
    const int k = opening ? (a ? 0 : 1) : 2;
    const bool duet = !opening && twoBody(rig.look);
    const bool both = !opening && (!a || duet);
    const int companion = a ? 1 : 0;
    // Change focal length on a log scale while holding a target on
    // the sensor. The lens still travels through the real orbit in 3D.
    auto origin = rig.rotated(s, s.plate.w, k);
    auto focus = rig.project(s, k);
    auto centres = [&]() {
        auto p = rig.project(s, k);
        if (both) {
            auto other = rig.project(s, companion);
            p.x = .5f * (p.x + other.x);
            p.y = .5f * (p.y + other.y);
        }
        return p;
    };
    auto old = centres();
    if (both)
        origin = .5f * (origin + rig.rotated(s, s.plate.w, companion));
    float r = measured ? (opening ? .323f : a ? .282f : .231f) : (opening ? .285f : a ? .258f : .169f);
    if (rig.look == Relief && !opening)
        r *= .911f;
    float zoom = Rig::zoomForRadius(s, origin.w, r / focus.inv);
    float targetX = opening ? (a ? -.15f : .25f) : a ? .104f : -.046f;
    float targetY = opening ? (a ? -.25f : -.11f) : a ? -.119f : -.063f;
    if (measured) {
        targetX = opening ? (a ? -.34f : .32f) : (a ? .126f : -.044f);
        targetY = opening ? -.094f : (a ? -.118f : -.058f);
    }
    if (fixed)
        zoom = .323f / (Rig::baseRadius(s, origin.w) * focus.inv);
    if (duet) {
        targetX = a ? -.026f : -.043f;
        targetY = a ? .012f : .024f;
        zoom = Rig::zoomForRadius(s, rig.rotated(s, s.plate.w, k).w, (a ? .222f : .313f) / focus.inv);
        if (fixed) {
            const auto body = rig.rotated(s, s.plate.w, k);
            zoom = (a ? .234f : .307f) / (Rig::baseRadius(s, body.w) * focus.inv);
        }
        const float dx = std::abs(focus.x - old.x) * zoom / s.plate.z;
        const float dy = std::abs(focus.y - old.y) * zoom / s.plate.z;
        // Soft limiting leaves both bodies on the sensor while the
        // apparent separation changes quickly during a close pass.
        const float horizontal = (dx + (a ? .23f : .328f)) / .84f;
        const float vertical = (dy + (a ? .23f : .328f)) / .57f;
        zoom /= std::pow(1.f + std::pow(horizontal, 8.f) + std::pow(vertical, 8.f), 1.f / 8.f);
    }
    // At the end of the diptych's first half aim for the second
    // opening, and conversely. Each half uses only its own three stars.
    if (home > 0 && paired(rig.look))
        targetX = a ? .32f : -.34f;
    s.plate.z *= expf(w * logf(zoom / s.plate.z));
    auto framed = centres();
    s.pose.x += old.x + w * (targetX - old.x) - framed.x;
    s.pose.y += old.y + w * (targetY - old.y) - framed.y;
    s.insert = {w * origin.x, w * origin.y, w, 0.f};
    s.optics.x += w * (focus.inv - 1.f);
    s.optics.y += w * (opening ? 14.5f : 10.5f);
    s.material.wire.y *= 1.f + .43f * w;
    s.light.x += w * ((opening ? (measured ? .12f : .29f) : measured ? .37f : .58f) - s.light.x);
    if (fixed) {
        const float lock = gold::rise(w, 0., .54);
        s.insert.x = lock * origin.x;
        s.insert.y = lock * origin.y;
        if (!a) {
            const float close = gold::rise(std::log(s.plate.z), .38, 3.92);
            s.insert.w = close;
            s.surface.w *= 1.f - .898f * close;
            s.surface.y *= 1.f - .896f * close;
            s.surface.z *= 1.f - .957f * close;
            s.light.x *= 1.f - .987f * close;
            s.light.y *= .29f + .71f * close;
            s.light.w *= .50f + .50f * close;
        }
    }
    if (vesper(rig.look) && !a && !opening) {
        const auto copper = rig.project(s, 0), dark = rig.project(s, 2);
        const float dx = copper.x - dark.x, dy = copper.y - dark.y;
        const float D = std::hypot(dx, dy);
        const float R = Rig::radius(s, rig.rotated(s, s.plate.w, 0).w) * copper.inv;
        const float r = Rig::radius(s, rig.rotated(s, s.plate.w, 2).w) * dark.inv;
        const float cover = occultation(D, R, r);
        const float k = 1.f / std::hypot(D, .12f * R);
        s.transit = {cover, dx * k, dy * k, float(gold::rise((r + R - D) / R, -.77, .56))};
    }
    if (measured && opening)
        s.light.w *= 1.f - .91f * w;
}
inline void revealHistory(Scene& s, Look look, int id, double time) {
    const bool a = id == 41;
    if (vesper(look) && !a) {
        if (look == Verdigris) {
            float field = gold::passage(time, 17.82, 21.86, 25.79);
            s.engraving = {.47f * field, 1.f, .29f * field, .84f};
        }
        return;
    }
    if (look == Palimpsest || vesper(look)) {
        const float first = gold::rise(time, a ? 18.21 : 16.89, a ? 22.64 : 21.11);
        const float last = 1. - gold::rise(time, a ? 24.08 : 23.41, 26.69);
        const float wash = first * last * (vesper(look) ? .875f : 1.f);
        s.engraving = {.83f * wash, 1.f, .81f * wash, 1.07f};
        s.light.w *= 1.f - .24f * wash;
        s.light.y *= 1.f - .33f * wash;
        return;
    }
    if (look == Reverie) {
        float emergence = gold::rise(time, a ? 20.6 : 18.6, 23.12);
        float fall = 1. - gold::rise(time, 24.15, 26.65);
        s.engraving = {.52f * emergence * fall, 1.f, .39f * emergence * fall, .91f};
        return;
    }
    const bool longMemory = look == Quill;
    const float move = gold::rise(time, a ? 21.2 : 19.2, 27.57);
    const float reveal = gold::rise(time, a ? 22.5 : 21.63, 28.1);
    const float hold = gold::rise(time, 27.25, 30.);
    // This lens is fit to the complete path, independently of the
    // shorter trails the normal look-ahead camera has to accommodate.
    float farZoom = (a ? .623f : .783f) * (1.f + .027f * hold);
    if (look == Gilt)
        farZoom = a ? .666f : 1.087f;
    s.plate.z += (farZoom - s.plate.z) * move;
    s.pose.x += ((a ? -.053f : -.188f) - s.pose.x) * move;
    s.pose.y += ((a ? -.124f : look == Gilt ? .013f : -.015f) - s.pose.y) * move;
    float memory = longMemory ? .44f + .56f * reveal : reveal;
    float fraction = longMemory ? 1.f : reveal;
    s.engraving = {memory, fraction, move, look == Inscription ? .89f : 1.f};
    if (look == Gilt) {
        const float age = gold::rise(time, a ? 21.85 : 20.7, 28.94);
        s.engraving = {age, 1.f, .88f * move, 1.15f};
    }
    s.light.w *= 1.f - .45f * move;
    s.light.y *= 1.f - .48f * move;
    s.sky.z *= 1.f - .66f * move;
}
} // namespace atelier
