#pragma once
#include "Scene.h"
#include "SurfaceShot.h"
#include "mesh/Presets.h"
#include "gold/Camera.h"
#include "gold/Frame.h"
#include "gold/Detail.h"
#include "atelier/Design.h"
#include "atelier/Flight.h"
#include "atelier/Coda.h"
#include "folio/Camera.h"
#include "folio/Movement.h"
#include "folio/Shutter.h"
#include "folio/Photograph.h"
#include "folio/OrbitAtlas.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <vector>

// A continuous lens move in real seconds, prior to the look-ahead framing.
// The star identity stays fixed throughout a film. RGB values are radiances.
static Scene shot(int number, double time, double start, double last, int w, int h) {
    Scene u{};
    double t = time;
    const double rad = M_PI / 180.;
    // Azimuth and elevation in degrees. Larger elevation looks more directly
    // down on the plane. The camera never spins with an instantaneous triangle.
    double yaw = 30.0 + t * 5.25 - 6.0 * sin(t * .48);
    double elevation = 43.0 - 12.5 * cos(t * .425) + 4.0 * sin(t * .207);
    double roll = 5. * sin(t * .395 - .2);
    double zoom = .89 + .028 * cos(t * .748);
    double dist = 3.22 + .23 * cos(t * .343);
    double tail = 1.93, size = 1.21;
    if (number == 44) {
        yaw = -42. + t * 4.18 + 9. * sin(t * .34);
        elevation = 46. + 13.5 * cos(t * .486 - .76) - 4.5 * sin(t * .275);
        roll = 6. * cos(t * .29 - 1.2);
        zoom = .93 + .049 * sin(t * .60);
        tail = 2.39;
    } else if (number == 47) {
        yaw = -69.0 - t * 5.23 + 5.5 * sin(.39 * t);
        elevation = 49.0 - 13. * cos(t * .476 + .72) + 3.8 * sin(t * .72);
        roll = 6. * sin(.43 * t);
        zoom = 1.21 + .10 * cos(t * .47);
        dist = 3.72;
        tail = 2.24;
        size = 1.08;
    } else if (number == 35) {
        yaw = 74. - t * 5.36 - 8. * sin(.496 * t);
        elevation = 43. + 11. * cos(t * .52) + 7. * sin(t * .28);
        roll = 4. * cos(.34 * t);
        zoom = 1.12 + .11 * cos(t * .65);
        dist = 3.75;
        tail = 3.36;
        size = 1.13;
    }
    // A second exposure for No. 41. The true warm-up tail enters from
    // beyond the frame, so let the extra history emerge over the opening.
    static const bool longExposure = std::getenv("GRAVITY_LONG") != nullptr;
    if (number == 41 && longExposure) {
        double p = std::clamp(t / 3.8, 0., 1.);
        tail = 1.36 + 1.64 * p * p * (3. - 2. * p);
    }
    // Compose for the short axis of a landscape plate. Lower the view to
    // emphasize the wells, retaining enough elevation to read the braids.
    const bool gallery = w > h;
    if (gallery) {
        elevation = 7. + .67 * elevation;
        size *= .76;
        // Keep the outer excursions of these deeper orbits on the long
        // side of the frame, without changing the chosen projection plane.
        if (number == 47)
            yaw += 41. - 3.50 * t + 8.0 * std::sin(.32 * t);
        if (number == 35)
            yaw += 24. - 23. * std::exp(-std::pow((t - 5.) / 5., 2)) + .62 * t;
    }
    yaw *= rad;
    elevation *= rad;
    roll *= rad;
    u.clock = {(float)t, (float)start, (float)((last - start) / 30.), (float)last};
    u.lens = {(float)cos(yaw), (float)sin(yaw), (float)cos(elevation), (float)sin(elevation)};
    u.eye = {0.f, 0.f, -.32f, (float)dist};
    u.plate = {(float)w, (float)h, (float)zoom, (float)(start + (last - start) * t / 30.)};
    u.pose = {0.f, 0.f, (float)cos(roll), (float)sin(roll)};
    // In the two deep orbits, a slow change of viewing plane keeps unrelated
    // bodies from appearing to merge. The old tail uses the SAME current view.
    // Two angles in degrees at five-second intervals, chosen for separation.
    constexpr int braid[7][2] = {{2, -35}, {6, 3}, {-25, -53}, {-42, -2}, {-10, 6}, {-35, 42}, {-4, 48}};
    constexpr int plunge[7][2] = {{8, 18}, {2, 13}, {1, 7}, {24, 5}, {17, -4}, {-3, 4}, {-21, 5}};
    auto turn = [&](int axis) {
        if (number != 47 && number != 35)
            return 0.;
        const auto& keys = number == 47 ? braid : plunge;
        int j = std::min(5, int(t / 5));
        double f = t / 5 - j;
        return rad * (keys[j][axis] + f * f * (3. - 2. * f) * (keys[j + 1][axis] - keys[j][axis]));
    };
    double a = turn(0), b = turn(1);
    u.basis = {(float)cos(a), (float)sin(a), (float)cos(b), (float)sin(b)};
    u.shape = {.465f, .182f, .046f, 1.f};
    u.light = {(float)tail, gallery ? 1.08f : 1.33f, (float)size, 1.13f};
    // Stay within the parallax texture's overscan during No. 47's wider sweep.
    const double skyPan = gallery && number == 47 ? .014 : .030;
    u.sky = {(float)(skyPan * yaw), (float)(.04 * elevation), 1.f, 1.f};
    u.color[0] = {1.8f, .215f, .123f, 1.f};
    u.color[1] = {.073f, .676f, 1.84f, 1.f};
    u.color[2] = {1.94f, 1.01f, .095f, 1.f};
    u.limb[0] = {2.4f, .37f, .222f, 1.f};
    u.limb[1] = {.49f, 1.17f, 2.90f, 1.f};
    u.limb[2] = {2.47f, 1.27f, .28f, 1.f};
    return u;
}

struct Shot {
    // Precompute on the film clock, then interpolate between frames at shutter times.
    // Project the same centres as the GPU. Only Original substitutes a
    // display height. Tidal uses all three transformed coordinates.
    static constexpr int N = gravity::frames;
    struct Sample {
        float x, y, inv;
    };
    struct Bounds {
        float l = 10, r = -10, b = 10, t = -10;
        void add(Sample p) {
            l = std::min(l, p.x);
            r = std::max(r, p.x);
            t = std::max(t, p.y);
            b = std::min(b, p.y);
        }
    };
    int number, w, h;
    double start, last;
    const float4* motion;
    gravity::MovingFrame support;
    const weave::Preset* finish = nullptr;
    atelier::Look look = atelier::Untreated;
    atelier::Coda coda = atelier::Coda::Original;
    folio::Camera collection;
    movement::Plan sequence;
    movement::Shutter sampling;
    std::vector<Scene> photographs;
    StellarMaterial bodyFinish = StarOriginal;
    photography::OrbitAtlas chart;
    int frameCount() const {
        if (!photographs.empty())
            return int(photographs.size());
        return sequence.enabled() ? sequence.count : N;
    }
    double frameTime(int frame) const {
        if (!photographs.empty())
            return frame;
        return sequence.enabled() ? sequence.time(frame) : seconds(frame);
    }
    double lastTime() const {
        if (!photographs.empty())
            return frameCount() - 1;
        return sequence.enabled() ? sequence.end : gravity::duration;
    }
    double exposeTime(double t, int j, int count) const {
        if (!photographs.empty())
            return t;
        if (!sequence.enabled())
            return shutterTime(t, j, count);
        return std::clamp(t + ((j + .5) / count - .5) * movement::Shutter::fraction / 60., 0., sequence.end);
    }
    int sampleCount(int limit) const {
        if (!sampling.active())
            return limit * frameCount();
        int n = 0;
        for (int d : sampling.density)
            n += std::min(d, limit);
        return n;
    }
    // The GPU diagnostic visits exactly the samples used for exposure.
    void auditScenes(Scene* out, int limit) const {
        for (int i = 0; i < frameCount(); ++i) {
            const double t = frameTime(i);
            const int count = sampling.samples(t, limit);
            for (int j = 0; j < count; ++j)
                *out++ = evaluate(exposeTime(t, j, count));
        }
    }
    // A close-up has a fixed lens and an independent, shorter clock.
    std::optional<Scene> fixed;
    Scene compose(double time) const {
        const double story = atelier::score(look, finish, number, time);
        Scene s = shot(number, story, start, last, w, h);
        gravity::compose(s, support, number, story);
        if (finish)
            weave::dress(s, *finish, support, story);
        if (gold::enabled(finish))
            gold::compose(s, number, time, support);
        atelier::flightLens(s, look, number, time);
        return s;
    }
    std::vector<float> x, y, z, nearby[3];
    static double seconds(int i) { return gravity::duration * i / (N - 1); }
    static double shutterTime(double t, int index, int count) {
        const double dt = ((index + .5) / count - .5) * .42 / 60.;
        return std::clamp(t + dt, 0., gravity::duration);
    }
    float4 at(double step, int k) const {
        step = std::clamp(step, 0., last);
        int i = int(step);
        auto a = motion[3 * i + k], b = motion[3 * std::min(i + 1, int(last)) + k];
        return a + (b - a) * float(step - i);
    }
    float4 rotated(const Scene& s, double step, int k) const {
        auto p = at(step, k);
        if (support.active()) {
            float4 q = p;
            q.w = 0;
            return {simd_dot(q, s.axes[0]), simd_dot(q, s.axes[1]), simd_dot(q, s.axes[2]), p.w};
        }
        auto a = s.basis;
        float q = p.z * a.x - p.x * a.y;
        return {p.x * a.x + p.z * a.y, p.y * a.z + q * a.w, q * a.z - p.y * a.w, p.w};
    }
    static float square(float x) { return x * x; }
    Sample project(const Scene& s, int k, float age = 0.f) const {
        double step = s.plate.w - age * s.light.x * s.clock.z;
        float4 p = rotated(s, step, k);
        float H = p.z - s.eye.z;
        if (!support.active()) {
            float field = 0;
            for (int j = 0; j < 3; ++j) {
                float4 b = rotated(s, step, j);
                float m = sqrtf(b.w);
                float d = (square(p.x - b.x) + square(p.y - b.y)) / (square(s.shape.y) * m);
                field += m * powf(1.f + d, -.80f);
            }
            float t = std::clamp(age / .56f, 0.f, 1.f);
            H = -.68f * tanhf(field * s.shape.x / .68f) + .060f * powf(p.w, .23f) * .47f * s.light.z +
                .13f * t * t * (3.f - 2.f * t) - s.eye.z;
        }
        float u = p.x * s.lens.x + p.y * s.lens.y, v = p.y * s.lens.x - p.x * s.lens.y;
        float q = v * s.lens.w + H * s.lens.z;
        float inv = 1.f / (1.f + (v * s.lens.z - H * s.lens.w) / s.eye.w);
        float px = (u * s.pose.z - q * s.pose.w) * inv * s.plate.z + s.pose.x;
        float py = (u * s.pose.w + q * s.pose.z) * inv * s.plate.z + s.pose.y;
        return {px, py, inv};
    }
    static std::vector<float> blur(const std::vector<float>& a, double sigma) {
        int span = int(3.5 * sigma * 60);
        std::vector<double> weights(span + 1);
        for (int i = 0; i <= span; i++)
            weights[i] = exp(-.5 * pow(i / (60. * sigma), 2));
        std::vector<float> result(N);
        for (int i = 0; i < N; i++) {
            double sum = 0, total = 0;
            for (int j = -span; j <= span; j++) {
                double weight = weights[abs(j)];
                sum += weight * a[std::clamp(i + j, 0, N - 1)];
                total += weight;
            }
            result[i] = float(sum / total);
        }
        return result;
    }
    void prepare(int idNumber, double begin, double end, int width, int height, float4* data,
                 int mode = Original, const weave::Preset* material = nullptr) {
        if (material && mode != Triangle)
            throw std::invalid_argument("A mesh finish requires Triangle");
        if (look != atelier::Untreated && (!material || material->finish != weave::Passage))
            throw std::invalid_argument("Lighting studies require Close Passage");
        finish = material;
        fixed.reset();
        sequence = {};
        sampling = {};
        photographs.clear();
        bodyFinish = photography::treatment();
        const char* photos = std::getenv("GRAVITY_PHOTOS");
        if ((photos || bodyFinish != StarOriginal) && look != atelier::Folio)
            throw std::invalid_argument("Photographs and stellar materials require Folio");
        number = idNumber;
        start = begin;
        last = end;
        w = width;
        h = height;
        motion = data;
        // Measure travel in the original inertial recording. Triangle
        // then changes coordinates in place for all subsequent projection.
        if (look == atelier::Folio)
            collection.stroke.prepare(data, int(last));
        chart = {};
        if (photography::engraved(bodyFinish))
            chart.prepare(data + 3 * int(start), int(last - start) + 1);
        support.prepare(mode, int(start), int(last), data);
        if (look == atelier::Folio) {
            if (photos) {
                photographs = photography::load(*this, photos);
                return;
            }
            if (bodyFinish != StarOriginal && !std::getenv("GRAVITY_MOVEMENT"))
                throw std::invalid_argument("Use a film or a photographic exposure");
            collection.prepare(*this);
            sequence.prepare(collection);
            sequence.holdLayers(*this);
            sampling.prepare(*this);
            return;
        }
        std::vector<Bounds> bounds(N);
        x.resize(N);
        y.resize(N);
        z.resize(N);
        for (auto& v : nearby)
            v.resize(N);
        for (int i = 0; i < N; i++) {
            Scene s = compose(seconds(i));
            // Broad shoulder and a compact centre, driven by physical
            // distance. Exposure is smoothed to avoid single-frame flashes.
            for (int k = 0; k < 3; k++) {
                float closest = 100;
                for (int j = 0; j < 3; j++)
                    if (j != k) {
                        float4 d = at(s.plate.w, k) - at(s.plate.w, j);
                        closest = std::min(closest, d.x * d.x + d.y * d.y + d.z * d.z);
                    }
                nearby[k][i] = .47f * expf(-closest / .18f) + .66f * expf(-closest / .032f);
            }
            z[i] = s.plate.z;
            s.plate.z = 1.f;
            auto& b = bounds[i];
            for (int j = 0; j < 3; j++)
                b.add(project(s, j));
            float cx = (b.l + b.r) / 2, cy = (b.t + b.b) / 2;
            const int tailSamples = support.active() ? 90 : 30;
            for (int j = 0; j < 3; j++) {
                for (int a = 1; a <= tailSamples; a++) {
                    float age = support.active() ? float(a) / tailSamples : a * (w > h ? .033f : .029f);
                    b.add(project(s, j, age));
                }
            }
            x[i] = .4f * cx + .18f * (b.l + b.r);
            y[i] = .4f * cy + .18f * (b.t + b.b);
        }
        if (gold::enabled(finish)) {
            for (auto& v : nearby)
                v = blur(v, .094);
            gold::frame(*this, bounds);
            return;
        }
        x = blur(x, .79);
        y = blur(y, 1.04);
        for (auto& v : nearby)
            v = blur(v, .094);
        std::vector<float> ceiling(N);
        for (int i = 0; i < N; i++) {
            auto& b = bounds[i];
            // project() uses half-width units on both axes. For a gallery
            // frame, height is usually the binding constraint.
            const float vertical = w > h ? float(w) / h : .79f;
            float extent =
                std::max({b.r - x[i], x[i] - b.l, (b.t - y[i]) * vertical, (y[i] - b.b) * vertical});
            ceiling[i] = std::min(z[i], (w > h ? .803f : .822f) / extent);
        }
        // A future wide turn starts the pull-back early. The quadratic envelope
        // avoids hard cuts. Convolution removes changes of slope between constraints.
        for (int i = 0; i < N; i++)
            for (int j = std::max(0, i - 230); j < std::min(N, i + 231); j++)
                z[i] = std::min(z[i], ceiling[j] + .080f * square((i - j) / 60.f));
        z = blur(z, .375);
    }
    Scene evaluate(double time) const {
        if (!photographs.empty() || sequence.enabled()) {
            if (!photographs.empty() && !(time >= 0. && time <= lastTime() && std::trunc(time) == time))
                throw std::invalid_argument("Expected an exposure index");
            Scene s = photographs.empty() ? sequence.evaluate(*this, time) : photographs.at(size_t(time));
            s.stellar.x = float(bodyFinish);
            if (bodyFinish >= StarAurelia) {
                photography::separateSpectra(s);
                s.stellar.z = chart.strength;
            }
            if (!chart.track.empty())
                chart.mark(s);
            return s;
        }
        if (look == atelier::Folio)
            return collection.evaluate(*this, time);
        if (fixed) {
            Scene s = *fixed;
            s.clock.x = float(time);
            s.plate.w = float(start + (last - start) * time / gravity::duration);
            return s;
        }
        double frame = (N - 1) * time / gravity::duration;
        int i = std::clamp(int(frame), 0, N - 2);
        auto read = [&](const std::vector<float>& a) {
            return a[i] + (a[i + 1] - a[i]) * float(frame - i);
        };
        Scene s = compose(time);
        for (int k = 0; k < 3; k++)
            s.encounter[k] = read(nearby[k]);
        s.plate.z = read(z);
        s.pose.x = -read(x) * s.plate.z;
        s.pose.y = -read(y) * s.plate.z;
        if (finish && finish->finish == weave::Passage) {
            if (look == atelier::Flight || atelier::closeStudy(look))
                atelier::approach(*this, s, time);
            else if (!atelier::singleTake(look))
                gold::detail(*this, s, time);
        }
        atelier::light(s, look, number, time);
        if (atelier::engraving(look))
            atelier::revealHistory(s, look, number, time);
        atelier::quietPassage(s,coda,time);
        if (support.kind() == Tidal) {
            // Only the camera of the Elastic view is shared. No displaced
            // mesh, surface anchors or pericentre flashes in this mode.
            s.encounter = {};
            s.light.y *= .81f;
            s.light.w *= .87f;
        } else if (support.active()) {
            for (int k = 0; k < 3; k++) {
                auto p = rotated(s, s.plate.w, k);
                if (look == atelier::Orrery) {
                    // A single physical size for the CPU and GPU. An
                    // independent powr would incur an extra rounding at
                    // the highest magnification.
                    s.knots[k].z = baseRadius(s, p.w);
                    p.z -= s.knots[k].z;
                } else
                    p.z -= radius(s, p.w) / s.plate.z;
                s.contact[k] = p;
            }
            fabric::insertKnots(s);
            if (gold::feature(finish) && s.insert.z == 0 && look != atelier::Flight &&
                !atelier::closeStudy(look)) {
                float weight = s.cinema.z * s.cinema.z;
                s.optics.x += weight * .77f * (project(s, 2).inv - 1.f);
                s.optics.y *= 1.f - .32f * weight;
            }
        }
        return s;
    }
    static float baseRadius(const Scene& s, float mass) { return .060f * powf(mass, .23f) * s.light.z; }
    static float radius(const Scene& s, float mass) {
        return baseRadius(s, mass) *
               (s.design.look == atelier::Orrery ? s.plate.z : (.55f * s.plate.z + .45f * .92f));
    }
    static float zoomForRadius(const Scene& s, float mass, float target) {
        return (target / baseRadius(s, mass) - .45f * .92f) / .55f;
    }
    void report(FILE* f, int outputWidth, int outputHeight) const {
        const double halfWidth = .5 * outputWidth;
        fprintf(f, "frame,seconds,zoom,body,x,y,radius,speedInFrame,trailMargin\n");
        for (int i = 0; i < frameCount(); i++) {
            auto s = evaluate(frameTime(i));
            for (int k = 0; k < 3; k++) {
                auto p = project(s, k);
                float m = at(s.plate.w, k).w;
                float r = radius(s, m) * p.inv;
                float4 v = at(s.plate.w + 1, k) - at(s.plate.w - 1, k);
                double margin = halfWidth;
                for (int a = 0; a <= 100; a++) {
                    auto t = project(s, k, float(a) / 100.f);
                    margin = std::min({margin, halfWidth * (1. - std::abs(t.x)),
                                       .5 * outputHeight - halfWidth * std::abs(t.y)});
                }
                fprintf(f, "%d,%.6f,%.6f,%d,%.3f,%.3f,%.3f,%.5f,%.3f\n", i, frameTime(i), s.plate.z, k,
                        (1 + p.x) * halfWidth, .5 * outputHeight - p.y * halfWidth, r * halfWidth,
                        simd_length(v) * s.clock.z * .5f, margin);
            }
        }
    }
};
