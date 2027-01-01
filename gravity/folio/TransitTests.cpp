#include "../Shots.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value, const char* why) {
    if (!value)
        throw std::runtime_error(why);
}

std::vector<float4> replay(int number) {
    std::ifstream file("output/work/" + std::to_string(number) + ".f32", std::ios::ate | std::ios::binary);
    const auto size = std::streamoff(file.tellg());
    require(file && size >= 48000000 && size % (3 * sizeof(float4)) == 0, "Need a complete replay");
    std::vector<float4> values(size / sizeof(float4));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(values.data()), size)), "Truncated recording");
    return values;
}

void test(int id, const char* take, const char* angle, int expectedFrames, int eclipse, double first,
          double lastStep) {
    auto data = replay(id);
    auto legacy = data;
    const auto last = int(data.size() / 3) - 1;
    Shot old, film;
    old.look = film.look = atelier::Folio;
    for (auto key :
         {"GRAVITY_PLATE", "GRAVITY_MOVEMENT", "GRAVITY_SECONDS", "GRAVITY_HOLD", "GRAVITY_HALO",
          "GRAVITY_FRAMING", "GRAVITY_PRESSURE", "GRAVITY_PASS_RATE", "GRAVITY_END_TRIM", "GRAVITY_SHUTTER"})
        unsetenv(key);
    setenv("GRAVITY_TAKE", take, 1);
    setenv("GRAVITY_INK", "Cadence", 1);
    setenv("GRAVITY_ANGLE", angle, 1);
    const auto* finish = weave::select("Passage");
    old.prepare(id, last - 999999, last, 3456, 2234, legacy.data(), Triangle, finish);
    setenv("GRAVITY_MOVEMENT", "Transit", 1);
    film.prepare(id, last - 999999, last, 3456, 2234, data.data(), Triangle, finish);
    require(!std::memcmp(data.data(), legacy.data(), data.size() * sizeof(float4)),
            "The film changed the orbit");
    require(!old.sequence.enabled() && old.frameCount() == 1800 && old.frameTime(1799) == 30.,
            "Legacy time base changed");
    require(old.evaluate(1.).movement.w == 0.f, "Legacy emission changed");
    require(film.sequence.enabled() && film.frameCount() == expectedFrames &&
                film.lastTime() == double(expectedFrames - 1) / 60.,
            "Transit timing changed");
    require(film.sequence.halo == 2 && film.sequence.order.empty(), "The reference lens changed");
    const auto& camera = film.collection;
    require(std::abs(double(film.evaluate(0.).plate.w) - film.start - first) < 1., "Wrong entrance");
    require(std::abs(double(film.evaluate(film.lastTime()).plate.w) - film.start - lastStep) < 1.,
            "Wrong ending");
    int peakFrame = 0;
    double peak = 0., previous = -1.;
    for (int f = 0; f < film.frameCount(); ++f) {
        const double t = film.frameTime(f);
        require(t == f / 60., "Presentation drift");
        auto s = film.evaluate(t);
        require(s.plate.w > previous && s.plate.w >= film.start && s.plate.w <= film.last,
                "Playback must advance in chronological order");
        previous = s.plate.w;
        if (s.transit.x > peak) {
            peak = s.transit.x;
            peakFrame = f;
        }
        require(s.movement.w > 0.f && s.movement.y > 0.f && s.movement.z > 0.f, "Missing isolated emission");
        require(s.order.w == camera.front, "Shadow role changed");
        require((f != 0 || s.engraving.x == 0.f) && (f != expectedFrames - 1 || s.engraving.x > .75f),
                "Inscription did not develop");
        const double a = film.exposeTime(t, 0, 32), b = film.exposeTime(t, 31, 32);
        require(0. <= a && a <= t && t <= b && b <= film.lastTime() && b - a <= .42 / 60. + 1.e-10,
                "Shutter outside recording");
        for (int k = 0; k < 3; ++k) {
            auto p = film.project(s, k);
            require(std::isfinite(p.x + p.y) && p.inv > 0.f, "Lens crossed the recording");
            require(std::abs(s.measure[k].x - camera.stroke.travel.at(s.plate.w, k)) < 1.e-6,
                    "The stroke is detached from the source");
        }
    }
    require(peakFrame == eclipse && peak > .6, "Eclipse shifted");
    require(film.sampleCount(8) == 8 * expectedFrames, "Fixed sample count changed");
    auto baseline = film.evaluate(1.5);
    setenv("GRAVITY_SHUTTER", "motion", 1);
    film.sampling.prepare(film);
    unsetenv("GRAVITY_SHUTTER");
    auto sampled = film.evaluate(1.5);
    require(!std::memcmp(&baseline, &sampled, sizeof(Scene)), "Sampling altered the scene");
    require(film.sampleCount(8) == 8 * expectedFrames, "Ignored the shutter limit");
    int total = 0, priorSamples = 0;
    const auto samples = film.sampleCount(32);
    std::vector<Scene> schedule(samples);
    film.auditScenes(schedule.data(), 32);
    for (int i = 0; i < expectedFrames; ++i) {
        const double t = film.frameTime(i);
        const int count = film.sampling.samples(t, 32);
        require(count >= 10 && count <= 32 && count % 2 == 0, "Invalid exposure density");
        if (i)
            require(std::abs(count - priorSamples) <= 2, "Sampling changed abruptly");
        for (int j = 0; j < count; ++j) {
            const auto expected = film.evaluate(film.exposeTime(t, j, count));
            require(!std::memcmp(&expected, &schedule.at(total++), sizeof(Scene)),
                    "An exposure escaped audit");
        }
        priorSamples = count;
    }
    require(total == samples, "Exposure audit length differs");
    std::printf("Transit #%d · %d frames · peak at %d\n", id, expectedFrames, peakFrame);
}
} // namespace
int main() try {
    test(47, "49", "6", 3540, 118, 228744.125, 997775.25);
    test(41, "215", "0", 3780, 89, 250492.84375, 999058.25);
    for (const char* invalid : {"-1", "8", "1x", "", " 3"}) {
        setenv("GRAVITY_ANGLE", invalid, 1);
        try {
            (void)movement::parameter("GRAVITY_ANGLE", 0, 0, 7);
            throw std::runtime_error("Accepted invalid angle");
        } catch (const std::invalid_argument&) {
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
