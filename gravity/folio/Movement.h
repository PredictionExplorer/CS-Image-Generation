#pragma once
#include "Camera.h"
#include "Conjunction.h"
#include <charconv>
#include <string_view>

// Long-form films use their own clock. Source time always advances through
// one recording. Only the lens, light, time scale and optical exposure change.
namespace movement {
using folio::Bounds;
using folio::Camera;
using folio::clamp;
using folio::Lens;
using folio::Point;
using folio::sq;
using folio::Trio;
using gold::passage;
using gold::rise;
enum class Cut { None, Flight, Voyage, Transit };

inline int parameter(const char* key, int fallback, int lo, int hi) {
    const char* supplied = std::getenv(key);
    if (!supplied)
        return fallback;
    const std::string_view text(supplied);
    int value;
    auto [last, status] = std::from_chars(text.begin(), text.end(), value);
    if (status != std::errc{} || last != text.end() || value < lo || value > hi)
        throw std::invalid_argument(key);
    return value;
}

struct Plan {
    Cut cut = Cut::None;
    int count = 0, take = 0, halo = 0, variation = 0;
    double end = 0., apex = 0., second = -1., nearTime = 0., beginInk = 0.;
    double angle = 0., openYaw = 0., finalYaw = 0., elevation = 0., bank = 0.;
    double registerSize = 1.;
    bool transit = false;
    Conjunction conjunction;
    struct Frame {
        double arc = 0., step = 0., tail = 0., zoom = 0., closeZoom = 0.;
        Point aim{};
        std::array<double, 3> spread{};
    };
    std::vector<Frame> frames;
    bool enabled() const { return cut != Cut::None; }
    double time(int i) const { return i / 60.; }

    template <class Value> void soften(Value Frame::* member, double sigma) {
        const int r = int(std::ceil(3. * sigma * 60));
        std::vector<double> weights(r + 1);
        for (int i = 0; i <= r; i++)
            weights[i] = std::exp(-.5 * sq(i / (60. * sigma)));
        std::vector<Value> result(count);
        for (int j = 0; j < count; j++) {
            Value total{};
            double w = 0.;
            for (int k = -r; k <= r; k++) {
                const double f = weights[std::abs(k)];
                total += frames[std::clamp(j + k, 0, count - 1)].*member * f;
                w += f;
            }
            result[j] = total / w;
        }
        for (int j = 0; j < count; j++)
            frames[j].*member = result[j];
    }

    // Fit the original pericentre exactly on one film frame. The positive
    // variable-rate clock spends more time around the eclipse and still
    // has room to let the three stars orbit before and after it.
    void clock(const Camera& c) {
        const double length = c.path.length, focus = c.hit.at;
        const bool travel = cut == Cut::Voyage, start = cut == Cut::Transit;
        double seconds = travel  ? clamp(42. + .54 * length + 3. * c.character, 54., 69.)
                         : start ? clamp(38. + .59 * length + 2. * c.character, 48., 63.)
                                 : clamp(33. + .51 * length + 3. * c.character, 44., 55.);
        count = 60 * parameter("GRAVITY_SECONDS", int(std::round(seconds)), 36, 96);
        end = time(count - 1);
        double centre = std::lerp(.48, focus / length, .77);
        apex = start ? 1.72 : clamp(centre * end, 7.25, end - 11.8);
        if (conjunction.enabled())
            apex = conjunction.timeOfContact(c, end);
        const int pivot = int(std::round(60. * apex));
        apex = time(pivot);
        frames.assign(count, {});
        const double pace = conjunction.tracking == 2 ? .721 : travel ? .737 : start ? .634 : .573;
        std::vector<double> travelTime(count), approachTime(count);
        for (int i = 1; i < count; i++) {
            const double t = time(i) - 1. / 120.;
            const double u = std::abs(t - apex);
            double approach = 1. - rise(u, 1.00, 4.18);
            const double run =
                1. + .158 * std::sin(.361 * t + c.phase) + .103 * std::sin(.75 * t - c.phase * .5);
            const double land = 1. - .931 * rise(t, end - 8.31, end - .63);
            travelTime[i] = travelTime[i - 1] + (1. - approach) * land * run / 60.;
            approachTime[i] = approachTime[i - 1] + approach / 60.;
        }
        nearTime = conjunction.enabled() ? c.clock.rate : clamp(c.clock.rate, .032, .114);
        // An opening can start inside the overlap on slow passages. Adjust
        // the speed through this event, keeping the same pericentre and
        // matching the source clock continuously on both sides.
        if (start)
            nearTime *= .01 * parameter("GRAVITY_PASS_RATE", 100, 65, 190);
        double early = clamp(
            (focus - .037 - nearTime * approachTime[pivot]) / std::max(.001, travelTime[pivot]), .02, pace);
        double late = clamp((length - .046 - focus - nearTime * (approachTime.back() - approachTime[pivot])) /
                                (travelTime.back() - travelTime[pivot]),
                            .02, pace);
        if (start) {
            // The last frame is a picture in its own right. If two stars
            // end in contact, try stopping a little earlier in this same
            // recording. Scale the travel continuously instead of cutting.
            late *= 1. - .001 * parameter("GRAVITY_END_TRIM", 0, 0, 95);
            if (!conjunction.enabled() || conjunction.early(c))
                early = late;
        }
        for (int i = 0; i < count; i++) {
            const double arc = focus + (i < pivot ? early : late) * (travelTime[i] - travelTime[pivot]) +
                               nearTime * (approachTime[i] - approachTime[pivot]);
            if (arc < 0. || arc > length || (i && arc <= frames[i - 1].arc))
                throw std::runtime_error("Invalid recording interval");
            frames[i].arc = arc;
            frames[i].step = c.path.stepAt(arc);
        }
        double merit = -1.e6;
        for (const auto& event : c.candidates) {
            auto point = std::lower_bound(frames.begin(), frames.end(), event.at,
                                          [](const Frame& f, double wanted) { return f.arc < wanted; });
            if (point == frames.end())
                continue;
            double t = time(int(point - frames.begin()));
            if (t < 4. || t > end - 8. || std::abs(t - apex) < 8.)
                continue;
            const double score = event.score + .66 * (event.other() != c.hit.other()) + .38 * (t > apex) +
                                 .38 * std::min(1., std::abs(t - apex) / 18.);
            if (score > merit) {
                second = t;
                merit = score;
            }
        }
    }

    double close(double t) const {
        if (conjunction.enabled())
            return 1. - rise(std::abs(t - apex), .79, 5.78);
        return 1. - rise(std::abs(t - apex), .48, 5.18);
    }
    double visit(double t) const { return second < 0 ? 0. : 1. - rise(std::abs(t - second), .08, 4.15); }
    double drawing(double t) const {
        if (cut == Cut::Voyage)
            return rise(t, end - 15.4, end - 10.9) * (1. - rise(t, end - 8.6, end - 5.35));
        return rise(t, end - 8.85, end - 4.64);
    }
    double horizon(double t) const { return cut == Cut::Voyage ? rise(t, end - 6.25, end - .88) : 0.; }

    Lens lens(const Camera& c, double t) const {
        const double finale = rise(t, end - 12., end - 4.61);
        const double coast = 1. - rise(t, 0., 6.27);
        const double meet = close(t), other = visit(t) * (1. - meet) * (1. - finale);
        const double low = horizon(t);
        const double drift = c.hand * (variation % 2 == 1 ? -1. : 1.);
        const double yaw =
            openYaw + drift * (.97 * t + 14. * std::sin(t * .162 + c.phase)) + 19. * other * c.hand;
        const double sweep = angle + drift * (t - apex) * (transit ? 3.7 : 5.18);
        const double pitch = 47.8 + 12.7 * std::sin(t * .211 + 1.2 * c.phase) - 19.5 * other;
        const double start = (cut == Cut::Voyage ? 8. : 29.) + c.character * 7.;
        const double dip = transit ? elevation : std::max(14., c.near.pitch);
        const double tilt = std::lerp(std::lerp(pitch, start, coast), dip, meet);
        double roll = c.hand * (6. * std::sin(.29 * t + c.phase) + 3.8 * other);
        double slant = std::lerp(roll, c.near.bank + .74 * (t - apex) * c.hand, meet);
        const double exit = finalYaw + drift * .74 * (t - end + 2.4);
        if (conjunction.enabled()) {
            const auto wide =
                Lens{std::lerp(yaw, exit, finale), std::lerp(std::lerp(pitch, start, coast), bank, finale),
                     std::lerp(roll, 2.71 * c.hand, finale), 4.42 - .41 * other - .22 * coast};
            auto moving = conjunction.fly(wide, angle, drift, t - apex, meet);
            if (conjunction.tracking == 2) {
                moving.yaw = std::lerp(moving.yaw, wide.yaw, finale);
                moving.pitch = std::lerp(moving.pitch, wide.pitch, finale);
            }
            return moving;
        }
        return {std::lerp(std::lerp(yaw, sweep, meet), exit, finale),
                std::lerp(std::lerp(tilt, bank, finale), 1.55 + 1.12 * c.variant, low),
                std::lerp(slant, 2.71 * c.hand + low * 6. * c.variant, finale),
                4.42 - .96 * meet - .41 * other - .22 * coast - .52 * low};
    }

    void angles(const Camera& c) {
        transit = c.eclipse || cut == Cut::Transit || cut == Cut::Voyage;
        const auto p = c.path.points(c.hit.step);
        const double sign = c.hand * (variation % 2 == 1 ? -1. : 1.);
        angle = transit ? folio::degrees(p[c.front] - p[c.back]) + 90. + sign * (1.5 + .65 * c.character)
                        : c.near.yaw;
        elevation =
            std::asin(clamp(.0207 * c.marker / std::max(.001, c.hit.impact), .040, .412)) / folio::rad;
        if (c.eclipse && cut != Cut::Transit) {
            angle = c.near.yaw;
            elevation = c.near.pitch;
        }
        openYaw = angle - sign * (.97 * apex + 15. - variation * 6.5);
        if (conjunction.enabled()) {
            angle = c.near.yaw;
            openYaw = angle - sign * (.97 * apex + 14. * std::sin(apex * .162 + c.phase)) +
                      sign * (variation % 4 >= 2 ? 8. : -6.);
        }
        const double target = openYaw + sign * .97 * (end - 4.);
        double duration = std::min(18.4, 11.6 + .141 * c.path.length + 2.66 * c.character);
        const double last = frames.back().arc;
        beginInk = std::max(frames.front().step, c.path.stepAt(std::max(.0, last - duration)));
        // Choose the final view by the whole history and the terminal pose.
        double best = -1.e6;
        for (int k = -20; k <= 20; k++)
            for (double pitch : {39., 51., 63., 75.}) {
                const double yaw = target + 3.5 * k;
                const Lens proposal{yaw, pitch, 2.71 * c.hand, 4.42};
                const auto heads = proposal.project(c.path.points(frames.back().step));
                Bounds b;
                for (int j = 0; j <= 144; j++) {
                    double step = std::lerp(beginInk, frames.back().step, j / 144.);
                    b.include(proposal.project(c.path.points(step)));
                }
                double size = std::min(1.65, b.scale(b.centre(), .847, .511));
                const double gap = clamp(folio::minimum(heads) * size / .32);
                double score = gap + .8 * folio::spread(heads) + size * (.81 * b.width() + .30 * b.height()) +
                               .21 * size - .0024 * std::abs(yaw - target);
                if (cut == Cut::Voyage) {
                    for (double dt : {0., 1., 2., 3.}) {
                        auto side = proposal;
                        side.pitch = 1.;
                        auto sites = c.path.points(frames[count - 1 - int(dt * 60)].step);
                        score += 1.05 * folio::lineGap(side.project(sites));
                    }
                }
                if (score > best) {
                    best = score;
                    bank = pitch;
                    finalYaw = yaw;
                }
            }
    }

    void fit(const Camera& c) {
        std::vector<Bounds> heads(count), strokes(count), histories(count);
        std::vector<std::array<double, 3>> clearance(count);
        for (int i = 0; i < count; i++) {
            Frame& f = frames[i];
            const double t = time(i), meet = close(t), ink = drawing(t);
            Lens l = lens(c, t);
            auto p = l.project(c.path.points(f.step));
            heads[i].include(p);
            double arc = 1.12 + .43 * std::sin(.481 * t + c.phase) + .48 * visit(t) + .23 * c.character;
            arc = std::lerp(arc, .47, meet);
            double first = c.path.stepAt(std::max(0., f.arc - arc));
            double tail = clamp(f.step - first, 1500., 139000.);
            f.tail = tail;
            std::array<double, 3> spans{}, distances{}, bends{};
            Trio last = p, velocity{};
            for (int j = 0; j <= 62; j++) {
                const double u = j / 62.;
                auto marks = l.project(c.path.points(f.step - tail * u));
                strokes[i].include(marks);
                if (ink > .0) {
                    const double earlier = std::min(beginInk, f.step - .001);
                    auto history = l.project(c.path.points(std::lerp(f.step, earlier, u)));
                    histories[i].include(history);
                    if (ink > .48)
                        marks = history;
                }
                for (int k = 0; k < 3; k++) {
                    const auto v = marks[k] - last[k];
                    spans[k] = std::max(spans[k], std::abs(marks[k] - p[k]));
                    distances[k] += std::abs(v);
                    if (j > 1)
                        bends[k] += std::abs(v - velocity[k]);
                    velocity[k] = v;
                }
                last = marks;
            }
            for (int k = 0; k < 3; k++) {
                const double openness = rise(spans[k], .041, .71);
                const double room = rise(folio::minimum(p), .035, .45);
                const double fold = bends[k] / (.12 + distances[k]);
                clearance[i][k] =
                    clamp((.66 + .63 * openness) * (.86 + .21 * room) * (1. - .42 * rise(fold, .1, .83)), .44,
                          1.39);
            }
            const Point field = folio::blend(heads[i].centre(), strokes[i].centre(), .30);
            f.aim = ink > 0. ? folio::blend(field, histories[i].centre(), ink) : field;
            Point cross = p[c.front] - p[c.back];
            const double gain =
                std::min({5.04 / std::pow(c.marker, .74), 1.28 / (.135 * c.marker + std::abs(cross.real())),
                          .891 / (.127 * c.marker + std::abs(cross.imag()))});
            f.closeZoom = std::log(gain);
        }
        soften(&Frame::tail, .18);
        soften(&Frame::aim, .85);
        for (int i = 0; i < count; i++) {
            auto& f = frames[i];
            const double t = time(i), ink = drawing(t), low = horizon(t);
            const double room = std::min(1.86, heads[i].scale(f.aim, .796, .465));
            const double stride = std::min(room, strokes[i].scale(f.aim, .95, .585));
            double z = std::lerp(room, stride, .61 - .38 * low);
            if (ink > 0.)
                z = std::lerp(z,
                              std::min(z, conjunction.enabled() ? histories[i].scale(f.aim, .832, .502)
                                                                : histories[i].scale(f.aim, .845, .512)),
                              ink);
            f.zoom = std::log(clamp(z, .235, 2.10));
            std::array<double, 3> profile{};
            double total = 0.;
            for (int j = -66; j <= 66; j++) {
                const double weight = std::exp(-.5 * sq(j / 23.));
                for (int k = 0; k < 3; k++)
                    profile[k] += weight * clearance[std::clamp(i + j, 0, count - 1)][k];
                total += weight;
            }
            for (int k = 0; k < 3; k++)
                f.spread[k] = profile[k] / total;
        }
        auto anticipate = [&](double Frame::* member, double strength, double blur) {
            std::vector<double> bound(count);
            for (int i = 0; i < count; i++)
                bound[i] = frames[i].*member;
            for (int i = 0; i < count; i++)
                for (int k = std::max(i - 115, 0); k < std::min(count, i + 116); k++)
                    frames[i].*member = std::min(frames[i].*member, bound[k] + strength * sq((k - i) / 60.));
            soften(member, blur);
        };
        anticipate(&Frame::zoom, .365, .335);
        anticipate(&Frame::closeZoom, .54, .285);
        if (conjunction.enabled())
            conjunction.fit(*this, c);
        // Compute one width allowance for the whole historical figure.
        Lens view = lens(c, end - 3.5);
        const double finish = frames[count - 1 - 210].step;
        auto old = view.project(c.path.points(finish));
        double length = 0.;
        for (int i = 1; i <= 600; i++) {
            auto next = view.project(c.path.points(std::lerp(finish, beginInk, i / 600.)));
            for (int k = 0; k < 3; k++)
                length += std::abs(next[k] - old[k]);
            old = next;
        }
        registerSize =
            clamp(std::sqrt(11. / std::max(1., length * std::exp(frames[count - 1 - 210].zoom))), .62, 1.16);
    }

    // The recording consists of points. Finite illustrative discs can
    // overlap while those points exchange depth. Pick the least discrepant
    // layer order over the whole contact and change layers only in clear air.
    std::vector<std::array<int, 3>> order;
    template <class Rig> void holdLayers(const Rig& rig) {
        if (!enabled() || !parameter("GRAVITY_HOLD", 0, 0, 1))
            return;
        constexpr int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        int ranks[6][3]{};
        for (int p = 0; p < 6; p++)
            for (int i = 0; i < 3; i++)
                ranks[p][perms[p][i]] = i;
        std::vector<std::array<int, 6>> parent(count);
        std::array<double, 6> score{};
        std::array<double, 3> previous{};
        order.clear();
        for (int i = 0; i < count; i++) {
            const auto s = evaluate(rig, time(i));
            std::array<Point, 3> pos;
            std::array<double, 3> z, radius, gap;
            for (int k = 0; k < 3; k++) {
                auto q = rig.project(s, k);
                z[k] = q.inv;
                pos[k] = {q.x, q.y};
                radius[k] = Rig::radius(s, rig.at(s.plate.w, k).w) * q.inv;
            }
            for (int k = 0; k < 3; k++) {
                int j = (k + 1) % 3;
                gap[k] = std::abs(pos[k] - pos[j]) / (radius[k] + radius[j]);
            }
            std::array<double, 6> next{};
            for (int p = 0; p < 6; p++) {
                double cost = 0.;
                for (int k = 0; k < 3; k++) {
                    int j = (k + 1) % 3;
                    if ((ranks[p][k] - ranks[p][j]) * (z[k] - z[j]) < 0.)
                        cost += .004 + (1. - rise(gap[k], .74, 1.30)) * (.1 + std::abs(z[k] - z[j]) * 55.) *
                                           (1. + 2400. * close(time(i)));
                }
                double best = 1.e24;
                for (int q = 0; q < 6; q++) {
                    double candidate = score[q];
                    if (i && q != p)
                        for (int k = 0; k < 3; k++) {
                            int j = (k + 1) % 3;
                            if ((ranks[p][k] - ranks[p][j]) * (ranks[q][k] - ranks[q][j]) >= 0)
                                continue;
                            double distance = std::min(previous[k], gap[k]);
                            if (distance < 1.24) {
                                candidate = 1.e25;
                                break;
                            }
                            candidate += .050 + .75 * (1. - rise(distance, 1.24, 2.35));
                        }
                    if (candidate < best) {
                        best = candidate;
                        parent[i][p] = q;
                    }
                }
                next[p] = best + cost;
            }
            score = next;
            previous = gap;
        }
        int winner = int(std::min_element(score.begin(), score.end()) - score.begin());
        order.resize(count);
        for (int i = count - 1; i >= 0; --i) {
            for (int k = 0; k < 3; k++)
                order[i][k] = perms[winner][k];
            winner = parent[i][winner];
        }
    }

    void prepare(Camera& c) {
        const char* name = std::getenv("GRAVITY_MOVEMENT");
        if (!name)
            return;
        std::string_view key(name);
        if (key == "Flight")
            cut = Cut::Flight;
        else if (key == "Voyage")
            cut = Cut::Voyage;
        else if (key == "Transit")
            cut = Cut::Transit;
        else
            throw std::invalid_argument("Unknown film direction");
        if (!c.stroke.active() || c.portrait.appearance)
            throw std::invalid_argument("Long films require a moving Cadence brush");
        halo = parameter("GRAVITY_HALO", 2, 0, 4);
        variation = parameter("GRAVITY_ANGLE", 0, 0, 7);
        take = c.take;
        if (const char* plate = std::getenv("GRAVITY_SYZYGY")) {
            if (cut != Cut::Transit || take != 0)
                throw std::invalid_argument("The double eclipse has its own Transit lens");
            conjunction.tracking = parameter("GRAVITY_TRACKING", 0, 0, 2);
            conjunction.attach(c, variation, plate);
        }
        clock(c);
        angles(c);
        fit(c);
    }

    template <class Rig> Scene evaluate(const Rig& rig, double time) const {
        const Camera& c = rig.collection;
        double t = clamp(time, 0., end);
        const int i = std::min(count - 2, int(t * 60));
        const double u = t * 60 - i;
        const Frame& prev = frames[i];
        const Frame& next = frames[i + 1];
        auto read = [&](double Frame::* member) { return std::lerp(prev.*member, next.*member, u); };
        const Lens l = lens(c, t);
        const double meet = close(t), extra = visit(t), low = horizon(t), ink = drawing(t);
        const double high = 1. - rise(std::abs(t - apex), .12, 3.25);
        const double step = read(&Frame::step);
        const double zoom = std::exp(std::lerp(read(&Frame::zoom), read(&Frame::closeZoom), meet));
        const double source = step * 30. / (c.path.count - 1);
        const auto raw = c.path.points(step);
        const auto p = l.project(raw);
        const Point centre = folio::blend(prev.aim, next.aim, u);
        const Point duo = conjunction.enabled() ? Conjunction::centre(p) : .5 * (p[c.front] + p[c.back]);
        const Point target = conjunction.enabled() ? conjunction.target
                                                   : Point(.112 * std::sin(c.phase + .39 * (t - apex)),
                                                           .06 * std::cos(c.phase + .42 * (t - apex)));
        const Point aim = folio::blend(centre, duo, meet);
        Scene s{};
        s.clock = {float(source), float(rig.start), float((rig.last - rig.start) / 30.), float(rig.last)};
        s.plate = {float(rig.w), float(rig.h), float(zoom), float(rig.start + step)};
        s.axes[0] = {1, 0, 0, 0};
        s.axes[1] = {0, 1, 0, 0};
        s.axes[2] = {0, 0, 1, 0};
        s.surface = {float(Triangle), .29f, .028f, .17f};
        s.shape = {.465f, .182f, .054f, .87f};
        s.light = {float(read(&Frame::tail) / s.clock.z), 1.f,
                   float(c.exposure * std::lerp(1., c.marker, meet)), 1.f};
        if (conjunction.enabled())
            s.light.z = float(std::lerp(1., conjunction.plate.size, meet));
        weave::dress(s, *rig.finish, rig.support, source);
        c.paint(s);
        gold::point(s, l.yaw, l.pitch, l.bank);
        s.eye = {0, 0, 0, float(l.eye)};
        s.pose.x = float(target.real() * meet - aim.real() * zoom);
        s.pose.y = float(target.imag() * meet - aim.imag() * zoom);
        s.design = {atelier::Folio, float(2.7 + t), float(meet), unsigned(rig.number)};
        if (conjunction.enabled())
            s.design.filmTime =
                float(2.7 + conjunction.source + (t - apex) * std::min(1., (conjunction.source + 1.) / apex));
        s.sky = {.072f * s.lens.y, float(.055 * l.pitch * folio::rad - .02), float(.74 - .18 * low), 1.f};
        s.optics = {1.f, float(.71 + 1.16 * meet), float(c.phase), .38f};
        s.cinema = {0.f, float(1. - meet), float(meet), float(.19 + .61 * low + .24 * extra)};
        s.returnLight = {0.f, float(c.entry), 0.f, 8.f};
        s.shape.z = float(.049 + .012 * c.character);
        s.material.wire.y *= float(1.083 + .097 * low);
        s.material.response.y *= float(1.27 + .25 * std::cos(c.phase));
        s.surface.y *= float((1. - .31 * meet) * (1. - .63 * meet * (1. - c.marker)));
        s.surface.w *= float(1. - .54 * meet * (1. - c.marker));
        s.light.w *= float((1. - .40 * meet) * (1. - .90 * ink) * (1. - .79 * low));
        const double late = cut == Cut::Voyage ? t - (end - 15.4) : t - (end - 8.85);
        const double lit = clamp(late / 7.);
        double visible = clamp((step - beginInk) / std::max(1., step), .0002, 1.);
        s.engraving = {float(.795 * ink), 1.f, float(.76 * ink + .225 * low), 1.16f};
        s.paper = {float(visible), float(ink), float(c.palette), float(c.character)};
        s.insert = {0, 0, float(.88 * meet), 0};
        std::array<int, 3> sorted = {0, 1, 2};
        double inv[3]{};
        for (int k = 0; k < 3; k++) {
            auto q = rig.rotated(s, s.plate.w, k);
            q.z -= rig.radius(s, q.w) / s.plate.z;
            s.contact[k] = q;
            inv[k] = rig.project(s, k).inv;

            double separation =
                std::min(std::abs(raw[k] - raw[(k + 1) % 3]), std::abs(raw[k] - raw[(k + 2) % 3]));
            s.encounter[k] = float(.69 * std::exp(-sq(separation / .46)));
        }
        fabric::insertKnots(s);
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) { return inv[a] < inv[b]; });
        if (!order.empty())
            sorted = order[std::min(count - 1, int(std::round(t * 60.)))];
        s.order = {float(sorted[0]), float(sorted[1]), float(sorted[2]), transit ? float(c.front) : -1.f};
        s.optics.x = float(1. + meet * (.5 * (inv[c.front] + inv[c.back]) - 1.));
        if (conjunction.enabled()) {
            conjunction.light(s, p, inv, c, zoom, meet);
        } else if (transit && inv[c.front] > inv[c.back]) {
            const Point d = (p[c.back] - p[c.front]) * zoom;
            const double R = Rig::radius(s, c.path.mass(c.back)) * inv[c.back];
            const double r = Rig::radius(s, c.path.mass(c.front)) * inv[c.front];
            const double distance = std::abs(d);
            double edge = rise(inv[c.front] - inv[c.back], .0, .006) * rise(meet, .05, .43);
            double cover = edge * atelier::occultation(distance, R, r);
            Point v = d / std::hypot(distance, .12 * R);
            s.transit = {float(cover), float(v.real()), float(v.imag()),
                         float(edge * rise((r + R - distance) / R, -.77, .56))};
            s.light.w *= float(1. - .83 * cover);
            s.sky.z *= float(1. - .57 * cover);
        }
        // Two independent clocks. Pull the old stroke into view gradually
        // and keep a narrower moving line during a close pass.
        const double rhythm =
            .51 + .32 * std::cos(t * .635 + c.phase) + .17 * std::sin(t * 1.032 + .8 * c.phase);
        const double envelope = clamp(.78 + 1.01 * rhythm + .42 * extra - .64 * high, .32, 2.04);
        const double history = registerSize * (.77 + 1.23 * passage(lit, .0, .65, 1.24));
        s.brush = {1, float(envelope), float(history), float(.063 * t)};
        s.spread = {1, 1, 1, float(.43 + .41 * rhythm + .31 * ink)};
        for (int k = 0; k < 3; k++)
            s.spread[k] = float(std::lerp(prev.spread[k], next.spread[k], u));
        c.stroke.travel.apply(s);
        const double strength = low * passage(t, end - 5.6, end - 2.3, end + .98);
        s.horizon = {.95f, float(low), float(-1.24 + 2.48 * rise(t, end - 5.12, end + .19)), float(strength)};
        constexpr double core[5] = {0., .70, .42, .49, .87};
        constexpr double veil[5] = {0., .12, .67, 1.34, .96};
        const double dim = (1. - .56 * high) * (1. - .18 * ink);
        s.movement = {float(18.48 + 5.04 * lit), float(core[halo] * dim), float(veil[halo] * dim), 1.f};
        return s;
    }
};
} // namespace movement
