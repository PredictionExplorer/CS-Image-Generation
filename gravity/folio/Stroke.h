#pragma once
#include "ArcLength.h"
#include "../gold/Camera.h"
#include <cstdlib>
#include <string_view>

namespace folio {
// Independent controls for the film's pressure curve and the age of
// individual marks. The original Aurum camera remains the default.
struct Stroke {
    enum class Score { Cadence, Constant, Crescendo, Encounter, Release, Counterpoint };
    Score score = Score::Cadence;
    ArcLength travel;
    bool active() const { return !travel.table.empty(); }

    void prepare(const float4* recording, int last) {
        const auto* key = std::getenv("GRAVITY_INK");
        const auto* profile = std::getenv("GRAVITY_PRESSURE");
        std::string_view ink = key ? key : "Aurum";
        score = Score::Cadence;
        travel = {};
        if (ink == "Aurum" && !profile)
            return;
        if (ink != "Cadence")
            throw std::invalid_argument("A pressure profile requires the Cadence brush");
        if (profile) {
            constexpr std::array<std::string_view, 6> names = {"Cadence",   "Constant", "Crescendo",
                                                               "Encounter", "Release",  "Counterpoint"};
            auto entry = std::find(names.begin(), names.end(), profile);
            if (entry == names.end())
                throw std::invalid_argument("Invalid stroke pressure profile");
            score = Score(entry - names.begin());
        }
        travel.measure(recording, last);
    }
    void orient(const float4* sheet) {
        if (active())
            travel.orient(sheet);
    }

    // The first swell recedes at closest approach. The second opens with
    // the returning ensemble. Dampen the stroke as the sheet goes edge-on.
    void expose(Scene& s, double apex, double detail, double horizon, double phase) const {
        const double t = s.design.filmTime;
        const double opening = gold::passage(t, 1.8, 8.99, apex + .15);
        const double meet = gold::passage(t, 8.1, apex, 19.41);
        const double lift = gold::passage(t, apex - 1.8, 19., 24.21);
        const double bloom = gold::passage(t, 17.8, 22.95, 26.61);
        const double fade = gold::passage(t, 23.78, 25.80, 29.8);
        const double light = gold::rise(t, 1.54, 6.) * (1. - gold::rise(t, 24.37, 28.36));
        const double glance = 1. - gold::rise(std::abs(s.lens.w), .08, .42);
        const double oblique = glance * gold::passage(t, 11.8, 17.97, 21.);
        const double sheen = .83 * gold::rise(t, 2.12, 13.6) + 1.18 * gold::rise(t, 14., 25.2);
        const double air = .15 + .54 * opening + .14 * meet + .59 * lift + .68 * bloom + .28 * fade;
        double pressure = 1., history = 1.;
        switch (score) {
        case Score::Cadence:
            pressure = std::max(.29, .32 + .28 * light + 1.13 * opening + 1.10 * lift + .47 * fade -
                                         .062 * meet - .44 * oblique);
            history = .37 + .31 * lift + 1.34 * bloom;
            break;
        case Score::Constant:
            break;
        case Score::Crescendo:
            pressure = history = .33 + 1.89 * gold::rise(t, .86, 23.1) - 1.79 * gold::rise(t, 23.15, 29.84);
            break;
        case Score::Encounter:
            pressure = history =
                .37 + .32 * opening + 1.59 * gold::passage(t, 6.11, apex, 23.38) + .57 * bloom;
            break;
        case Score::Release:
            pressure = history =
                .31 + .56 * opening + .23 * meet + 2.16 * gold::passage(t, apex - .42, 21.92, 27.13);
            break;
        case Score::Counterpoint:
            pressure = history = .31 + 1.18 * opening + .10 * meet + .96 * lift + 1.19 * bloom + .34 * fade;
            break;
        }
        s.brush = {1, float(pressure), float(history * detail), float(sheen)};
        s.spread = {1, 1, 1, float(air)};
        const double length =
            (.87 * opening + .50 * meet + .69 * lift + .19 * fade) * (1. - .90 * s.paper.y);
        s.light.x *= float((1. + length) * (1. - .32 * oblique));
        s.light.w *= float((1.07 + .23 * opening + .22 * lift - .71 * s.paper.y) * (1. - .49 * oblique));
        s.engraving.x *= .90f;
        s.material.response.y *= float(1. + .66 * opening + .55 * lift + .63 * bloom);
        if (horizon > 0.) {
            const double glancing = gold::passage(t, 18.42, 22.57, 26.22);
            const double pan = std::lerp(-1.26, 1.26, gold::rise(t, 19.02, 25.72));
            s.horizon = {.92f, float(horizon), float(std::cos(phase) < 0 ? -pan : pan), float(glancing)};
        }
    }
};
} // namespace folio
