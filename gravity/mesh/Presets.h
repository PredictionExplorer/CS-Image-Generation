#pragma once
#include "../MovingFrame.h"
#include <string_view>

namespace weave {
struct Preset {
    std::string_view name;
    Finish finish;
    float pitch, width, reflectance, specular, glint;
    float height, radius, potential, memory, lifetime, impulse;
    float trailWidth, trailLight;
};

inline constexpr Preset studies[] = {
    {"Platinum", Platinum, .056f, 1.46f, .79f, 1.21f, 1.62f, .330f, .197f, 0, 0, 0, .73f, 1.09f, 1.36f},
    {"Living", Living, .053f, 1.42f, .68f, .88f, 1.00f, .308f, .184f, 1.34f, 1.28f, 1.88f, 1.08f, .91f,
     .94f},
    {"Eclipse", Eclipse, .056f, 1.46f, .80f, 1.32f, 1.36f, .328f, .198f, .32f, 0, 0, .78f, .79f, 1.06f},
    {"Obsidian", Obsidian, .057f, 1.39f, .78f, 1.49f, .87f, .310f, .190f, .44f, 0, 0, 1.f, 1.07f, 1.25f},
    {"Aurora", Aurora, .054f, 1.42f, .76f, 1.16f, .88f, .305f, .187f, .65f, .48f, 1.68f, 1.f, .95f, 1.13f},
    {"Porcelain", Porcelain, .057f, 1.42f, 1.f, .90f, .91f, .286f, .186f, .32f, 0, 0, .48f, 1.22f, 1.31f},
    {"LiquidGold", LiquidGold, .056f, 1.47f, .70f, 1.38f, .93f, .324f, .187f, .66f, .38f, 1.6f, .94f, .97f,
     1.18f},
    {"Afterglow", Afterglow, .046f, 1.55f, .68f, .74f, .77f, .308f, .193f, .38f, 3.4f, 2.82f, 1.08f, 0, 0}};
inline constexpr Preset editions[] = {
    {"GoldII", GoldII, .055f, 1.34f, .68f, 1.2f, .95f, .29f, .185f, .80f, .24f, 1.72f, .84f, .90f, 1.15f},
    {"AuroraII", AuroraII, .055f, 1.35f, .68f, 1.14f, .91f, .29f, .185f, .84f, .34f, 1.74f, .97f, .92f,
     1.13f},
    {"Celestial", Celestial, .055f, 1.35f, .68f, 1.14f, .91f, .29f, .185f, .84f, .30f, 1.74f, .97f, .92f,
     1.13f},
    {"EclipseGold", EclipseGold, .055f, 1.35f, .68f, 1.14f, .91f, .29f, .185f, .84f, .33f, 1.74f, .97f,
     .92f, 1.13f},
    {"Director", Director, .054f, 1.31f, .68f, 1.17f, .95f, .29f, .185f, .89f, .28f, 1.55f, .94f, .96f,
     1.17f},
    {"Passage", Passage, .054f, 1.31f, .68f, 1.17f, .95f, .29f, .185f, .89f, .28f, 1.55f, .94f, .96f,
     1.17f}};
inline const Preset* select(std::string_view name) {
    if (name.empty())
        return nullptr;
    for (const auto& p : studies)
        if (name == p.name)
            return &p;
    for (const auto& p : editions)
        if (name == p.name)
            return &p;
    throw std::invalid_argument("Unknown mesh finish");
}

// A wave originates at the measured pericentre and then stays in sheet
// coordinates. Two strong passages can overlap. We leave most of the take calm.
inline void lighting(Scene& s, const Preset& p, const gravity::MovingFrame& path, double t) {
    for (int k = 0; k < 2; k++) {
        s.waves[k] = {};
        s.tints[k] = {};
    }
    int slot = 0;
    for (const auto& hit : path.passages()) {
        double age = t - hit.t;
        if (age < 0. || age >= 1.55)
            continue;
        int stronger = 0;
        for (const auto& other : path.passages())
            if (other.t >= 0 && other.distance < hit.distance)
                ++stronger;
        if (stronger >= 3 || hit.t < 0)
            continue;
        double a =
            (1. - std::exp(-age * 17.)) * std::exp(-1.41 * age) * std::pow(1. - std::pow(age / 1.55, 3), 2);
        s.waves[slot] = {float(hit.location.x), float(hit.location.y), float(age),
                         float(a * (1. - .17 * stronger) * p.impulse)};
        s.tints[slot] = (s.color[hit.first] + s.color[hit.second]) * .5f;
        if (++slot == 2)
            break;
    }
}
inline void dress(Scene& s, const Preset& p, const gravity::MovingFrame& path, double t) {
    s.material = {{float(p.finish), p.width, p.reflectance, p.specular},
                  {p.potential, p.memory, p.lifetime, p.glint}};
    s.shape.z = p.pitch;
    s.surface.y = p.height;
    s.surface.w = p.radius;
    s.sky.z = .38f;
    s.light.y = p.trailWidth;
    s.light.w = p.trailLight;
    // These two longer horizon moves are applied before fitting the lens,
    // so the same look-ahead constraints still protect all three bodies.
    if (p.finish == Obsidian || p.finish == Afterglow) {
        double pitch = std::atan2(s.lens.w, s.lens.z);
        double amount = p.finish == Obsidian ? .68 : .48;
        double aim = (21. + 6. * std::sin(.40 * t - .65)) * gravity::radians;
        pitch += amount * (aim - pitch);
        s.lens.z = float(std::cos(pitch));
        s.lens.w = float(std::sin(pitch));
    }
    if (p.finish == Porcelain) {
        double pitch = .49 * std::atan2(s.lens.w, s.lens.z) + .51 * 1.20;
        s.lens.z = std::cos(pitch);
        s.lens.w = std::sin(pitch);
    }
    if (p.finish == Aurora) {
        s.color[0] = {1.25f, .115f, 1.13f, 1};
        s.color[1] = {.032f, 1.45f, 1.9f, 1};
        s.color[2] = {.48f, 1.80f, .50f, 1};
    } else if (p.finish == LiquidGold || p.finish >= GoldII) {
        s.color[0] = {1.92f, .46f, .086f, 1};
        s.color[1] = {1.95f, 1.49f, .78f, 1};
        s.color[2] = {2.1f, 1.01f, .093f, 1};
    } else if (p.finish == Porcelain) {
        s.sky.z = 0;
        s.color[0] = {1.3f, .225f, .07f, 1};
        s.color[1] = {.05f, .45f, .86f, 1};
        s.color[2] = {1.5f, .79f, .08f, 1};
    } else if (p.finish == Eclipse) {
        s.sky.z = .18f;
        s.color[0] = {1.93f, .21f, .045f, 1};
        s.color[1] = {.25f, .98f, 2.12f, 1};
        s.color[2] = {2.18f, 1.25f, .3f, 1};
    } else if (p.finish == Obsidian) {
        s.sky.z = .12f;
        s.color[0] = {1.58f, .090f, .105f, 1};
        s.color[1] = {.05f, .63f, 1.73f, 1};
        s.color[2] = {1.98f, .84f, .17f, 1};
    }
    lighting(s, p, path, t);
}
} // namespace weave
