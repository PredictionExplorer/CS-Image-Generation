#include "../Shots.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void rulerTests() {
    // Exercise the partial interval at the end, accumulated vertical travel,
    // clamped endpoints, and a cusp in the co-moving sheet.
    for (int end : {1, 15, 16, 17, 32, 33, 251}) {
        std::vector<float4> source(3 * (end + 1));
        for (int j = 0; j <= end; j++) {
            source[j * 3] = {float(j * 3), 0, float(j * 4), 1.f};
            source[j * 3 + 1] = {0, float(j), 0, 1.f};
            source[j * 3 + 2] = {float(std::abs(j - end / 2)), 0, 0, 1.f};
        }
        auto previous = source;
        folio::ArcLength arc;
        arc.measure(source.data(), end);
        arc.orient(source.data());
        check(!std::memcmp(source.data(), previous.data(), source.size() * sizeof(float4)),
              "Measurement mutated the replay");
        for (int i = 0; i <= 4 * end; i++) {
            float t = i * .25f;
            check(std::abs(arc.at(t, 0) - 5 * t) < .0001f, "3D arc length");
            check(std::abs(arc.at(t, 1) - t) < .0001f, "Constant speed");
            check(std::abs(arc.at(t, 2) - t) < .0001f, "Direction reversal");
        }
        check(arc.at(-100, 0) == 0.f && arc.at(end + 100.f, 0) == end * 5.f, "Clamped endpoints");
        for (auto mark : arc.table)
            check(std::isfinite(mark.x + mark.y + mark.z + mark.w), "Non-finite arc data");
    }
}
void ranges() {
    Scene s{};
    s.clock = {0, 133334, 0, 1133333};
    check(strandInstances(s) == 3, "Aurum strand count");
    check(EngravedRange(s).count == 6 * atelier::InkSegments, "Original engraving changed");
    s.brush.x = 1.f;
    check(strandInstances(s) == 3 * StrokeThreads, "Cadence strand count");
    for (int j = 0; j <= 100; j++) {
        s.paper.x = j * .01f;
        for (int m = 0; m <= 100; m++) {
            s.plate.w = s.clock.y + m * 9999.99f;
            EngravedRange range(s);
            const double end =
                (s.plate.w - s.clock.y) / (s.clock.w - s.clock.y) * double(atelier::InkSegments);
            check(range.first >= 0 && range.count >= 0 &&
                      range.first + range.count <= 6 * atelier::InkSegments,
                  "Range outside recording");
            check(range.first / 6 <= int(end * (1. - s.paper.x)) &&
                      (range.first + range.count) / 6 >= std::ceil(end),
                  "Clipped visible segments");
        }
    }
}
void pressure() {
    std::array<float4, 6> sample{};
    for (int k = 3; k < 6; k++)
        sample[k].x = 1.f;
    setenv("GRAVITY_INK", "Cadence", 1);
    for (const char* profile :
         {"Cadence", "Constant", "Crescendo", "Encounter", "Release", "Counterpoint"}) {
        setenv("GRAVITY_PRESSURE", profile, 1);
        folio::Stroke stroke;
        stroke.prepare(sample.data(), 1);
        for (double apex : {13.3, 15., 16.6}) {
            float previous = 0.;
            for (int j = 0; j < Shot::N; j++) {
                Scene scene{};
                scene.design.filmTime = float(Shot::seconds(j));
                stroke.expose(scene, apex, 1., 0., 0.);
                check(scene.brush.y > 0 && scene.brush.y < 2.65 && scene.brush.z > 0 &&
                          scene.brush.z < 2.65,
                      "Unbounded pressure");
                if (j)
                    check(std::abs(scene.brush.y - previous) < .030f, "Stepped pressure");
                previous = scene.brush.y;
            }
        }
    }
    unsetenv("GRAVITY_PRESSURE");
    unsetenv("GRAVITY_INK");
}

void compare(int id) {
    std::ifstream file("output/work/" + std::to_string(id) + ".f32", std::ios::binary | std::ios::ate);
    const auto bytes = std::streamoff(file.tellg());
    check(file && bytes >= 48000000 && bytes % 48 == 0, "Invalid source replay");
    std::vector<float4> raw(bytes / sizeof(float4));
    file.seekg(0);
    check(bool(file.read(reinterpret_cast<char*>(raw.data()), bytes)), "Short replay");
    auto copy = raw;
    int last = int(raw.size() / 3) - 1;
    Shot a, b;
    a.look = b.look = atelier::Folio;
    unsetenv("GRAVITY_PLATE");
    unsetenv("GRAVITY_PRESSURE");
    unsetenv("GRAVITY_INK");
    a.prepare(id, last - 999999, last, 3456, 2234, raw.data(), Triangle, weave::select("Passage"));
    setenv("GRAVITY_INK", "Cadence", 1);
    b.prepare(id, last - 999999, last, 3456, 2234, copy.data(), Triangle, weave::select("Passage"));
    check(!std::memcmp(raw.data(), copy.data(), bytes), "Changed co-moving orbit");
    const auto& arc = b.collection.stroke.travel;
    float jump = 0.f;
    Scene prior{};
    for (int i = 0; i < Shot::N; i++) {
        double t = Shot::seconds(i);
        Scene orig = a.evaluate(t), current = b.evaluate(t);
        for (int k = 0; k < 3; k++) {
            const auto m = current.measure[k];
            check(std::isfinite(m.x + m.y + m.z + m.w) && m.y > 0 && m.z > 0 && m.w > 0,
                  "Invalid travel window");
            check(std::abs(m.x - arc.at(current.plate.w, k)) < 1.e-6, "Stale travel");
            check(current.spread[k] > .30 && current.spread[k] < 1.46, "Invalid filament spread");
            if (i)
                jump = std::max(jump, std::abs(current.spread[k] - prior.spread[k]));
        }
        check(current.brush.y > 0 && current.brush.z > 0 && current.light.x > 0, "Invalid stroke");
        prior = current;
        // Exclude only the presentation parameters. In particular keep
        // apparent radii, contact points, mesh shape, time and lens identical.
        current.light.x = orig.light.x;
        current.light.w = orig.light.w;
        current.engraving.x = orig.engraving.x;
        current.material.response.y = orig.material.response.y;
        current.brush = current.spread = current.horizon = float4{};
        for (auto& value : current.measure)
            value = float4{};
        check(!std::memcmp(&orig, &current, sizeof(Scene)), "Changed framing, simulation or contact");
    }
    check(jump < .025f, "Abrupt change of filament spread");
    std::cout << "{\"id\":" << id << ",\"take\":" << b.collection.take << ",\"frames\":" << Shot::N
              << ",\"maxChange\":" << jump << "}\n";
}
} // namespace
int main(int argc, char** argv) try {
    if (argc == 1) {
        rulerTests();
        ranges();
        pressure();
        std::puts("Stroke invariants passed");
    } else if (argc == 2)
        compare(std::stoi(argv[1]));
    else
        throw std::invalid_argument("Specify at most one Signature");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
