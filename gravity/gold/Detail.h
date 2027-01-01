#pragma once
#include "Camera.h"

namespace gold {
// Inclusive start and exclusive end in the 1,800-frame master. Cut on
// half-frame boundaries so no shutter ever integrates two different shots.
struct CloseShot {
    int first, end, subject;
    bool pair;
    bool includes(int k) const { return k == subject || (pair && k == 0); }
};
struct Edit {
    CloseShot opening, encounter;
    const CloseShot* active(double frame) const {
        if (frame < opening.end - .5)
            return &opening;
        if (frame >= encounter.first - .5 && frame < encounter.end - .5)
            return &encounter;
        return nullptr;
    }
};
inline Edit edit(int number) {
    if (number == 41)
        return {{0, 158, 0, false}, {975, 1155, 2, false}};
    if (number == 47)
        return {{0, 145, 1, false}, {826, 956, 2, true}};
    throw std::invalid_argument("No close-up edit for this Signature");
}

inline void point(Scene& s, double bearing, double elevation, double bank) {
    const double yaw = bearing * gravity::radians, pitch = elevation * gravity::radians,
                 roll = bank * gravity::radians;
    s.lens = {float(cos(yaw)), float(sin(yaw)), float(cos(pitch)), float(sin(pitch))};
    s.pose = {0, 0, float(cos(roll)), float(sin(roll))};
}

// Keep the same orbital clock as the director's cut. Each close-up is
// projected again from the trajectory, including the entire mesh and trail.
// x, y and radius below are targets on the sensor in half-width units.
template <class Rig> void detail(const Rig& shot, Scene& s, double t) {
    const double frame = t * (gravity::frames - 1) / gravity::duration;
    const auto plan = edit(shot.number);
    const auto* view = plan.active(frame);
    if (!view)
        return;
    const bool opening = view->first == 0;
    const int subject = view->subject;
    const float f = float((frame - view->first) / (view->end - view->first));
    const float strength = std::sin(M_PI * f);
    float x, y, radius;
    s.eye.w = 2.35f;
    s.light.z = 1.f;
    if (opening && shot.number == 41) {
        point(s, -37. - 27. * f, 2.8f + 7.f * f * f, 1.8f + 3.3f * f);
        radius = .353f - .134f * f;
        x = -.33f + .22f * f;
        y = -.085f + .254f * f;
        s.surface.y = .060f + .025f * f;
        s.shape.z = .068f;
        s.optics.y = 27.f;
    } else if (opening) {
        point(s, 123. - 28. * f, 36.f - 23.f * f, -9.f + 5.f * f);
        radius = .341f - .121f * f;
        x = .21f + .25f * f;
        y = .086f - .13f * f;
        s.surface.y = .17f - .055f * f;
        s.shape.z = .048f;
        s.optics.y = 17.f;
    } else if (!view->pair) {
        point(s, 98. - 34. * f, 14.5f + 17.3f * f, -7.f + 11.f * f);
        radius = .235f + .082f * strength;
        x = .177f - .302f * f;
        y = -.198f + .088f * f;
        s.surface.y = .186f;
        s.shape.z = .029f;
        s.optics.y = 17.f;
    } else {
        point(s, 142. + 36. * f, 23.8f + 5.8f * f, 5.f - 6.f * f);
        x = -.086f + .163f * f;
        y = -.064f + .034f * f;
        radius = .183f + .047f * strength;
        s.surface.y = .162f;
        s.shape.z = .026f;
        s.optics.y = 17.f;
    }
    s.material.wire.y *= 1.49f;
    s.material.wire.z *= 1.08f;
    s.light.x = opening ? .16f : .43f;
    s.light.w = .89f;
    auto origin = shot.rotated(s, s.plate.w, subject);
    const auto anchor = shot.project(s, subject);
    s.plate.z = Rig::zoomForRadius(s, origin.w, radius / anchor.inv);
    auto centre = shot.project(s, subject);
    s.optics.x = centre.inv;
    // At this magnification a fixed pattern would race under the camera.
    // The coordinate origin follows the subject. Only the paint translates.
    // The three contact points still come from the unmodified 3D positions.
    if (view->pair) {
        const auto companion = shot.project(s, 0);
        centre.x = .5f * (companion.x + centre.x);
        centre.y = .5f * (companion.y + centre.y);
        origin = .5f * (origin + shot.rotated(s, s.plate.w, 0));
    }
    s.insert = {origin.x, origin.y, 1.f, 0.f};
    s.pose.x = x - centre.x;
    s.pose.y = y - centre.y;
    for (auto& c : s.color)
        c *= .85f;
}
} // namespace gold
