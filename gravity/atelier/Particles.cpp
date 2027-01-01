// Bake passive tracers in the inertial frame. Their forces come from
// the three recorded masses only. Retire particles inside a small radius
// before a point-mass singularity, or when they leave the photographed volume.
#include "../MovingFrame.h"
#include "Dust.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {
using gravity::Basis;
using gravity::dot;
using gravity::length;
using gravity::normalized;
using gravity::Triplet;
using gravity::Vec;

constexpr int integrationStep = 25;
constexpr int lead = 110000;
static_assert(debris::Stride % integrationStep == 0 && lead % integrationStep == 0);
constexpr double retirement = .044;

struct State {
    Triplet p, speed;
    Basis basis;
};
struct Force {
    Vec value;
    double distance;
};
struct Particle {
    Vec p, v, a;
    double distance = 0;
    int age = 0, life = 0;
    bool valid = false;
};

struct Random {
    uint32_t x;
    double unit() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return double(x) / 4294967296.;
    }
    double balanced() { return unit() * 2. - 1.; }
};
double fade(double x) {
    x = std::clamp(x, 0., 1.);
    return x * x * (3. - 2. * x);
}
Force gravityAt(Vec q, const Triplet& stars, const std::array<double, 3>& mu) {
    Vec force{};
    double r2 = 1.e9;
    for (int k = 0; k < 3; ++k) {
        const Vec d = stars[k] - q;
        const double square = dot(d, d);
        if (square < retirement * retirement)
            return {{}, 0};
        r2 = std::min(r2, square);
        force += d * (mu[k] / (square * std::sqrt(square)));
    }
    return {force, std::sqrt(r2)};
}
void advance(Particle& a, const Triplet& newStars, const std::array<double, 3>& mu, double step) {
    a.v += a.a * (step * .5);
    a.p += a.v * step;
    Force next = gravityAt(a.p, newStars, mu);
    a.a = next.value;
    a.v += a.a * (step * .5);
    a.distance = next.distance;
    a.valid = a.distance >= retirement && dot(a.p, a.p) < 16.;
}
void release(Particle& a, int index, const State& field, const std::array<double, 3>& mu, Random& r) {
    const bool disc = index % 5 < 3;
    int k = index % 3;
    double angle = 2. * M_PI * r.unit();
    double inclination = (disc ? .37 : .72) * r.balanced();
    const auto& b = field.basis;
    Vec tangent = b.v * cos(inclination) + b.n * sin(inclination);
    Vec radial = b.u * cos(angle) + tangent * sin(angle);
    Vec flight = tangent * cos(angle) - b.u * sin(angle);
    double radius = disc ? .092 + .29 * std::pow(r.unit(), 1.7) : .35 + 1.65 * r.unit();
    Vec center = disc ? field.p[k] : Vec{};
    Vec speed = disc ? field.speed[k] : Vec{};
    double strength = disc ? mu[k] : mu[0] + mu[1] + mu[2];
    double orbit = std::sqrt(strength / radius);
    double spin = (index % 7 == 0 ? -1. : 1.) * (.82 + .26 * r.unit());
    a.p = center + radial * radius + b.n * (.014 * r.balanced());
    a.v = speed + (flight * spin + radial * (.08 * r.balanced())) * orbit;
    const auto force = gravityAt(a.p, field.p, mu);
    a.a = force.value;
    a.distance = force.distance;
    a.valid = a.distance >= retirement;
    a.age = 0;
    a.life = 2000 + int(1900 * r.unit());
}
void require(bool condition, const char* text) {
    if (!condition)
        throw std::runtime_error(text);
}
double circularOrbit(double step, int periods) {
    // A circular two-dimensional solution embedded in 3D. Same stepping
    // function as the bake, with only the central mass enabled.
    Triplet stars = {Vec{}, Vec{10., 0., 0.}, Vec{0., 10., 0.}};
    std::array<double, 3> mu = {.001, 0, 0};
    double radius = .1;
    double speed = std::sqrt(mu[0] / radius);
    double period = 2. * M_PI * radius / speed;
    Particle a;
    a.p = {radius, 0, 0};
    a.v = {0, speed, 0};
    a.a = gravityAt(a.p, stars, mu).value;
    int count = int(period * periods / step);
    double error = 0;
    for (int i = 0; i < count; i++) {
        advance(a, stars, mu, step);
        error = std::max(error, std::abs(length(a.p) - radius) / radius);
        require(a.valid, "Circular tracer lost");
    }
    return error;
}

void bake(const std::string& id, int first, double dt, const std::array<double, 3>& mu) {
    const auto base = "output/work/" + id;
    const auto out = "output/work/atelier/" + id + "-dust.part";
    int last = first + debris::OrbitSamples - 1;
    std::ifstream input(base + ".f32", std::ios::binary | std::ios::ate);
    std::vector<float4> recording(3 * (last + 1));
    require(first >= lead && input && input.tellg() == std::streamoff(recording.size() * sizeof(float4)),
            "Invalid range for tracer recording");
    input.seekg(0);
    input.read(reinterpret_cast<char*>(recording.data()), recording.size() * sizeof(float4));
    require(input.good(), "Incomplete motion file");
    // Recenter as in MovingFrame, before any time-dependent rotation.
    for (int i = 0; i <= last; i++) {
        float4* p = &recording[3 * i];
        Vec c{};
        double total = 0;
        for (int k = 0; k < 3; k++) {
            c += gravity::vector(p[k]) * double(p[k].w);
            total += p[k].w;
        }
        for (int k = 0; k < 3; k++)
            p[k] = gravity::pack(gravity::vector(p[k]) - c / total, p[k].w);
    }
    auto motion = [&](int step, int k) { return gravity::vector(recording[3 * step + k]); };
    auto sample = [&](int i) { return Triplet{motion(i, 0), motion(i, 1), motion(i, 2)}; };
    auto state = [&](int i, Basis b) {
        int lo = std::max(i - 4, 0), hi = std::min(i + 4, last);
        Triplet speeds{};
        for (int k = 0; k < 3; k++)
            speeds[k] = (motion(hi, k) - motion(lo, k)) / (dt * (hi - lo));
        return State{sample(i), speeds, b};
    };
    std::ofstream cache(out, std::ios::binary);
    require(cache.good(), "Cannot write tracer output");
    std::vector<State> source(1 + (lead + debris::OrbitSamples) / integrationStep);
    const Basis start = Basis{}.through(sample(first));
    Basis b = start;
    double planeError = 0;
    for (int i = first; i <= last; i++) {
        b = b.through(sample(i));
        if ((i - first) % integrationStep == 0)
            source[(i - first + lead) / integrationStep] = state(i, b);
        float4 basis[] = {gravity::pack(b.u), gravity::pack(b.v), gravity::pack(b.n)};
        cache.write(reinterpret_cast<const char*>(basis), sizeof(basis));
        for (int k = 0; k < 3; k++)
            planeError = std::max(planeError, std::abs(dot(b.n, motion(i, k))));
    }
    require(planeError < 2e-5, "Incorrect transported basis");
    source.back() = state(last, b);
    b = start;
    for (int i = first - 1; i >= first - lead; i--) {
        b = b.through(sample(i));
        if ((i - first) % integrationStep == 0)
            source[(i - first + lead) / integrationStep] = state(i, b);
    }
    std::vector<Particle> tracers(debris::Number);
    std::vector<float4> snapshot(debris::Number);
    Random random{19021u + uint32_t(std::stoul(id)) * 49321u};
    int visibleMin = debris::Number, visibleMax = 0;
    int64_t updates = 0;
    int snapshots = 0;
    for (int index = 0; index < int(source.size()); index++) {
        bool save =
            index >= lead / integrationStep && (index * integrationStep - lead) % debris::Stride == 0;
        const auto& field = source[index];
        int count = 0;
        for (int k = 0; k < debris::Number; k++) {
            auto& a = tracers[k];
            if (a.age >= a.life) {
                release(a, k, field, mu, random);
                if (index == 0)
                    a.life = 20 + int(3920 * random.unit());
            } else if (a.valid) {
                double step =
                    dt * (index + 1 == int(source.size()) ? integrationStep - 1 : integrationStep);
                advance(a, field.p, mu, step);
                updates++;
            }
            if (save) {
                double weight =
                    a.valid ? fade((a.distance - retirement) / .046) * fade((a.age - 12) / 168.) *
                                  fade((a.life - a.age - 12) / 178.) * fade((3.5 - length(a.p)) / 1.25)
                            : 0.;
                require(std::isfinite(weight) && std::isfinite(dot(a.p, a.p)), "Invalid tracer state");
                snapshot[k] = gravity::pack(a.p, float(weight));
                count += weight > .15;
            }
            ++a.age;
        }
        if (save) {
            visibleMin = std::min(visibleMin, count);
            visibleMax = std::max(visibleMax, count);
            cache.write(reinterpret_cast<const char*>(snapshot.data()), snapshot.size() * sizeof(float4));
            snapshots++;
        }
    }
    require(snapshots == debris::Snapshots &&
                cache.tellp() == std::streamoff(debris::Words * sizeof(float4)),
            "Missing tracer samples");
    cache.close();
    require(cache.good(), "Tracer output failed");
    printf("{\"id\":%s,\"particles\":%d,\"samples\":%d,\"timeStep\":%.7g,\"updates\":%lld,\"minActive\":%d,"
           "\"maxActive\":%d,\"maxPlaneError\":%.9g}\n",
           id.c_str(), debris::Number, snapshots, dt * integrationStep, (long long)updates, visibleMin,
           visibleMax, planeError);
}
} // namespace
int main(int argc, char** argv) try {
    const double coarse = circularOrbit(.025, 6), fine = circularOrbit(.0125, 6);
    require(coarse < .0004 && fine < .26 * coarse, "Tracer refinement test failed");
    if (argc == 1) {
        printf("Six revolutions, radial error %.5g / %.5g\n", coarse, fine);
        return 0;
    }
    require(argc == 7, "Expected id, pre-roll, time step and three gravitational parameters");
    std::string id = argv[1];
    require(!id.empty() && id.size() <= 8 && id.find_first_not_of("0123456789") == std::string::npos,
            "Expected a numeric Signature ID");
    bake(id, std::stoi(argv[2]), std::stod(argv[3]),
         {std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6])});
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "Dust: %s\n", e.what());
    return 1;
}
