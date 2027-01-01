#include "../Shots.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using photography::Negative;
using photography::OrbitAtlas;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void packets() {
    const Negative q{photography::Syzygy,      917211, 98370, 2,   0,
                     {-163., 11.5, -8., 3.72}, 7.93,   1.12,  .71, {.11, -.17}};
    check(Negative::read(q.packet()).packet() == q.packet(), "Camera round trip");
    for (const auto& bad : std::vector<std::string>{
             "", q.packet() + " 4", "1 0 0 0 1 0 30 0 4 1 1 1 0 0", "6 2 1 1 1 0 40 0 4 1 1 1 0 0",
             "7 2 1 0 2 0 15 0 4 1 1 1 0 0", "1 3 1 1 2 0 15 0 0 1 1 1 0 0",
             "4 1000000 1 1 2 0 15 0 4 1 1 1 0 0", "3 250 1 1 0 0 90 0 4 nan 1 1 0 0"}) {
        bool rejected = false;
        try {
            (void)Negative::read(bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Malformed negative was accepted");
    }
    unsetenv("GRAVITY_BODIES");
    check(photography::treatment() == StarOriginal, "Changed original treatment");
    setenv("GRAVITY_BODIES", "Aurelia", 1);
    check(photography::treatment() == StarAurelia, "Stellar treatment mapping");
    unsetenv("GRAVITY_BODIES");
}
void seam() {
    OrbitAtlas atlas;
    atlas.texels.resize(OrbitAtlas::height * OrbitAtlas::width);
    double y = OrbitAtlas::height * .5 + .5;
    atlas.engrave({OrbitAtlas::width - 2.5, y}, {2.5, y}, 1, 1.);
    auto texel = [&](int x) { return atlas.texels[(OrbitAtlas::height / 2) * OrbitAtlas::width + x]; };
    check(texel(0)[3] == 255 && texel(OrbitAtlas::width - 1)[1] == 255, "Longitude seam");
    check(texel(2048)[1] == 0 && texel(2048)[3] == 0, "Panorama took the long way");
    check(texel(0)[0] == 0 && texel(0)[2] == 0, "Channels exchanged");
}
void compass(int length) {
    std::vector<float4> points;
    for (int i = 0; i < length; ++i)
        for (int k = 0; k < 3; k++) {
            const double phase = 2. * M_PI * (double(i) / length + k / 3.);
            points.push_back(
                float4{float(3. + std::cos(phase)), float(-.11 + .51 * std::sin(phase)), .75f, 1.f});
        }
    auto basis = OrbitAtlas::orientation(points.data(), length);
    check(basis.pole.z > .999999, "The pole must follow the angular momentum");
    OrbitAtlas atlas;
    atlas.prepare(points.data(), length);
    Scene scene{};
    scene.clock.y = 37.f;
    for (int i = 0; i < length; ++i) {
        scene.plate.w = float(i + 37);
        atlas.mark(scene);
        for (int k = 0; k < 3; ++k) {
            auto v = scene.indices[k];
            double size = v.x * v.x + v.y * v.y + v.z * v.z;
            check(std::abs(size - 1.) < 1.e-5 && v.w > .9f, "Invalid glint direction");
            if (i % 8 && i != length - 1)
                continue;
            auto source = basis.locate(OrbitAtlas::relative(points.data() + 3 * i)[k]).direction();
            check(simd_length(v - source) < .000002f, "Displaced bearing at recorded step");
        }
    }
}
} // namespace
int main() try {
    packets();
    seam();
    compass(1024);
    compass(1025);
    compass(1026);
    std::puts("Camera packets, spherical seam and terminal bearings verified");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
