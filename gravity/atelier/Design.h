#pragma once
#include "Types.h"
#include "../gold/Camera.h"
#include <string_view>

namespace atelier {
inline constexpr std::string_view names[] = {
    "",         "Filigree", "Lacquer",    "Opal",        "Calligraphy", "Corona",      "Nocturne",
    "Solstice", "Flight",   "Procession", "Adagio",      "Daybreak",    "GoldDust",    "Stardust",
    "Aureole",  "Umbra",    "Kindling",   "Inscription", "Atlas",       "Quill",       "Halo",
    "Gilt",     "Relief",   "Diptych",    "Reverie",     "Prominence",  "Chiaroscuro", "Palimpsest",
    "Duet",     "Orrery",   "Vesper",     "Verdigris",   "Tenebrae"};
static_assert(std::size(names) == LookCount);

inline std::string_view timing(Look look) {
    if (vesper(look))
        return "vesper";
    if (look == Orrery)
        return "orrery";
    return (look == Adagio || closeStudy(look)) ? "adagio" : "director";
}
inline Look select(std::string_view name) {
    if (name == "Folio")
        return Folio;
    for (unsigned i = 0; i < LookCount; i++)
        if (names[i] == name)
            return static_cast<Look>(i);
    throw std::invalid_argument("Unknown lighting study");
}

inline std::string_view nameOf(Look look) {
    return look == Folio ? "Folio" : names[look];
}
inline void light(Scene& s, Look look, int id, double t) {
    if (look == Untreated)
        return;
    if (look == Flight || look == Procession || look == Adagio)
        look = Solstice;
    const float proximity = std::exp(-.5 * std::pow((t - gold::encounter(id)) / .96, 2.));
    s.design = {look, float(t), proximity, static_cast<unsigned>(id)};
    // The same orbital event, shutter, camera, framing and body sizes
    // apply to each lighting experiment.
    auto& m = s.material;
    if (look == Filigree) {
        m.wire.y *= .87f;
        m.wire.z *= .84f;
        m.response.y *= 1.7f;
        s.light.y *= .78f;
        s.color[1] = {1.86f, 1.56f, 1.10f, 1};
    } else if (look == Lacquer) {
        s.light.y *= .85f;
        s.light.w *= .94f;
        m.response.y *= .64f;
        m.wire.y *= 1.12f;
        s.color[0] = {2.30f, .49f, .095f, 1};
        s.color[1] = {1.66f, 1.61f, 1.46f, 1};
        s.color[2] = {2.4f, 1.28f, .19f, 1};
    } else if (look == Opal) {
        s.color[0] = {2.55f, .23f, .22f, 1};
        s.color[1] = {.48f, 1.83f, 2.67f, 1};
        s.color[2] = {2.58f, 1.42f, .17f, 1};
        m.wire.y *= .91f;
        s.light.y *= .81f;
        m.response.y *= 1.5f;
    } else if (look == Calligraphy) {
        s.color[0] = {2.54f, .38f, .08f, 1};
        s.color[1] = {2.17f, 2.14f, 1.87f, 1};
        s.color[2] = {2.51f, 1.49f, .24f, 1};
        s.light.y *= 3.6f;
        s.light.w *= 1.46f;
        m.response.y *= .13f;
        m.wire.z *= .64f;
        m.wire.y *= .79f;
    } else {
        s.color[0] = {2.43f, .41f, .07f, 1};
        s.color[1] = look == Solstice ? float4{.82f, 1.89f, 2.4f, 1} : float4{1.79f, 1.79f, 1.63f, 1};
        s.color[2] = {2.52f, 1.22f, .132f, 1};
        s.light.y *= .82f;
        s.light.w *= 1.07f;
        m.response.y *= 1.08f;
        m.wire.y *= .96f;
        if (designed(look)) {
            // The shutter keeps moving forward at both ends of the film.
            // An amber rim crosses the join with the same angular speed.
            const float phase = t * (6. * M_PI / 30.) * 1799. / 1800.;
            const float cue = returning(look) ? std::min(t, 30. - t) : t;
            float dark = returning(look) ? float(1. - gold::rise(cue, .036, 2.24)) : 0.f;
            s.returnLight = {dark, id == 41 ? 0.f : 1.f, phase, cue};
            s.light.w *= 1.f - dark;
            s.sky.z *= 1.f - dark;
        }
        if (closeStudy(look) || engraving(look)) {
            s.color[0] = {2.44f, .482f, .071f, 1.f};
            s.color[1] = {1.31f, 1.87f, 2.18f, 1.f};
            s.color[2] = {2.68f, 1.32f, .14f, 1.f};
            s.light.y *= .89f;
            s.light.w *= 1.11f;
            if (attenuateDust(look)) {
                s.color[0] = {2.51f, .33f, .046f, 1.f};
                s.color[1] = {1.38f, 1.81f, 2.29f, 1.f};
                s.color[2] = {2.48f, 1.33f, .14f, 1.f};
            }
        }
        if (paired(look)) {
            s.color[1] = {1.52f, 1.85f, 2.17f, 1.f};
            m.wire.y *= .98f;
            s.light.w *= .95f;
            if (twoBody(look)) {
                // Hold the reflection over the near pass. The age and
                // centre describe a cue in the material, not a fourth body.
                auto& wave = s.waves[0];
                if (wave.w > 0.f) {
                    float progress = s.design.filmTime - float(gold::encounter(id));
                    if (progress >= 0.f && progress < 2.04f) {
                        wave.z *= look == Orrery && id == 47 ? .015f : .248f;
                        wave.w = .51f * float(gold::passage(progress, 0., .59, 1.99));
                    }
                }
                s.optics.w *= .67f;
            }
            if (vesper(look)) {
                m.wire.y *= 1.095f;
                s.light.y *= .90f;
                s.light.w *= .95f - .71f * s.transit.x;
                s.color[1] = {1.41f, 1.84f, 2.13f, 1.f};
                s.color[2] = {2.43f, 1.26f, .131f, 1.f};
                s.sky.z *= 1.f - .56f * s.transit.x;
            }
            if (look == Tenebrae) {
                m.wire.y *= .82f;
                s.color[0] = {2.72f, .209f, .035f, 1.f};
                s.color[1] = {1.99f, 1.85f, 1.72f, 1.f};
                s.color[2] = {2.26f, 1.47f, .34f, 1.f};
                s.sky.z *= .21f;
                s.light.y *= .8f;
                s.light.w *= .85f;
                m.response.y *= .47f;
            } else if (look == Verdigris) {
                s.color[0] = {2.85f, .36f, .067f, 1.f};
                s.color[1] = {.78f, 1.78f, 2.43f, 1.f};
                s.color[2] = {2.68f, 1.45f, .175f, 1.f};
                s.light.y *= .93f;
            }
            if (look == Chiaroscuro) {
                m.wire.y *= 1.16f;
                s.light.y *= .92f;
                s.light.w *= .82f;
            }
        }
    }
}
} // namespace atelier
