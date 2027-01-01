// Photometry of actual proof pixels, after the film's bloom and shoulder.
// Input: one projected three-disc layout per line, followed by the raw
// RGBA16LE frames on stdin in the same order. No image-recognition model.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using Pixel = std::array<std::uint16_t, 4>;
struct Disc {
    double x, y, r, depth;
};
using Layout = std::array<Disc, 3>;
struct Moment {
    double volume = 0., total = 0., second = 0.;
    void add(double x, double w = 1.) {
        volume += w;
        total += x * w;
        second += x * x * w;
    }
    double mean() const { return total / std::max(1.e-12, volume); }
    double deviation() const {
        return std::sqrt(std::max(0., second / std::max(1.e-12, volume) - mean() * mean()));
    }
};
double sq(double x) {
    return x * x;
}
double luma(const Pixel& p) {
    return (54. * p[0] + 183. * p[1] + 19. * p[2]) / (256. * 65535.);
}
double chroma(const Pixel& p) {
    return (double(std::max({p[0], p[1], p[2]})) - std::min({p[0], p[1], p[2]})) / 65535.;
}
struct Meter {
    int w, h;
    std::vector<Pixel> pixels;
    Meter(int width, int height) : w(width), h(height), pixels(size_t(w) * h) {}
    // Coordinates match the projection. Account for the origin at top left.
    Layout layout(std::string text) const {
        Layout discs;
        std::istringstream row(text);
        for (auto& d : discs) {
            if (!(row >> d.x >> d.y >> d.r >> d.depth) ||
                !(std::abs(d.x) < 50. && std::abs(d.y) < 50. && d.r > .001 && d.r < 1. && d.depth > 0. &&
                  d.depth < 8.))
                throw std::runtime_error("Invalid subject");
            d.x = (1. + d.x) * w * .5;
            d.y = (h - d.y * w) * .5;
            d.r *= w * .5;
        }
        row >> std::ws;
        if (!row.eof())
            throw std::runtime_error("Trailing data in field diagram");
        return discs;
    }
    int visible(double x, double y, const Layout& discs) const {
        int best = -1;
        for (int k = 0; k < 3; ++k) {
            const auto& d = discs[k];
            if (sq(x - d.x) + sq(y - d.y) < sq(d.r) && (best < 0 || d.depth > discs[best].depth))
                best = k;
        }
        return best;
    }
    double sample(double x, double y) const {
        const int i = std::clamp(int(x), 0, w - 1), j = std::clamp(int(y), 0, h - 1);
        return luma(pixels[j * w + i]);
    }
    double rim(const Layout& discs, int k) const {
        auto p = discs[k];
        Moment sectors;
        for (int j = 0; j < 120; ++j) {
            double a = j * (2. * M_PI / 120.), x = std::cos(a) * p.r, y = std::sin(a) * p.r;
            if (visible(p.x + .977 * x, p.y + .977 * y, discs) != k)
                continue;
            auto light = [&](double t) { return sample(p.x + x * t, p.y + y * t); };
            const double surface = (light(.72) + light(.81) + light(.91)) / 3.;
            const double edge = std::max({light(.984), light(1.), light(1.019)});
            const double air = (light(1.16) + light(1.23) + light(1.32)) / 3.;
            sectors.add(
                std::clamp(std::max(std::abs(surface - air), edge - .5 * (air + surface)) / .48, 0., 1.));
        }
        return sectors.mean();
    }
    void measure(const Layout& discs) {
        const auto bytes = std::streamsize(pixels.size() * sizeof(Pixel));
        if (!std::cin.read(reinterpret_cast<char*>(pixels.data()), bytes))
            throw std::runtime_error("Missing exposure");
        Moment body[3], horizontal, vertical, field, whites, detail, outer, brilliance, quiet, vivid, colour,
            hot, bright;
        constexpr int columns = 18, rows = 12;
        std::array<Moment, columns * rows> regions{};
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                const auto& p = pixels[j * w + i];
                if (p[3] != 65535)
                    throw std::runtime_error("Non-opaque exposure");
                const int k = visible(i + .5, j + .5, discs);
                const double y = luma(p), ch = chroma(p), weight = sq(std::max(0., y - .118)) + .18 * sq(ch);
                horizontal.add((2. * i + 1.) / w - 1., weight);
                vertical.add((2. * j + 1.) / h - 1., weight);
                regions[(j * rows / h) * columns + (i * columns / w)].add(weight);
                whites.add(std::min({p[0], p[1], p[2]}) >= 64486);
                brilliance.add(y);
                bright.add(y > .64);
                if (k >= 0) {
                    if (sq(i + .5 - discs[k].x) + sq(j + .5 - discs[k].y) < .89 * sq(discs[k].r))
                        body[k].add(y);
                    hot.add(y > .965);
                    continue;
                }
                field.add(y);
                colour.add(ch, y);
                quiet.add(y < .175);
                vivid.add(y > .59);
                double sx = std::min(i, w - 1 - i) / double(w), sy = std::min(j, h - 1 - j) / double(h);
                if (std::min(sx, sy) < .038)
                    outer.add(weight);
                if (i && j) {
                    const double gx = std::abs(y - luma(pixels[j * w + i - 1]));
                    const double gy = std::abs(y - luma(pixels[(j - 1) * w + i]));
                    detail.add(std::max(gx, gy) > .077);
                }
            }
        }
        if (!(field.volume && horizontal.volume > 0. && brilliance.mean() > .003))
            throw std::runtime_error("Unexposed field");
        double mass = 0., squared = 0.;
        for (const auto& cell : regions) {
            const double x = std::sqrt(cell.mean());
            mass += x;
            squared += x * x;
        }
        double area = sq(mass) / (columns * rows * std::max(1.e-16, squared));
        std::cout << "{\"mean\":" << brilliance.mean() << ",\"white\":" << whites.mean()
                  << ",\"hot\":" << hot.mean() << ",\"bright\":" << bright.mean()
                  << ",\"chroma\":" << colour.mean() << ",\"occupancy\":" << area
                  << ",\"marginLight\":" << outer.mean() << ",\"field\":" << field.mean()
                  << ",\"wires\":" << detail.mean() << ",\"quiet\":" << quiet.mean()
                  << ",\"glints\":" << vivid.mean() << ",\"balance\":[" << horizontal.mean() << ","
                  << vertical.mean() << "],\"extent\":[" << horizontal.deviation() << ","
                  << vertical.deviation() << "],\"discs\":[";
        for (int i = 0; i < 3; ++i) {
            if (i)
                std::cout << ",";
            if (body[i].volume == 0.)
                std::cout << "null";
            else
                std::cout << "{\"light\":" << body[i].mean() << ",\"contrast\":" << body[i].deviation()
                          << ",\"rim\":" << rim(discs, i) << "}";
        }
        std::cout << "]}\n";
    }
};
} // namespace
int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little);
    if (argc != 4)
        throw std::invalid_argument("Expected width, height, field diagrams");
    const int w = std::stoi(argv[1]), h = std::stoi(argv[2]);
    if (w < 64 || h < 32 || w > 8192 || h > 8192)
        throw std::invalid_argument("Invalid exposure size");
    std::ifstream layout(argv[3]);
    if (!layout)
        throw std::runtime_error("Missing field diagrams");
    Meter meter(w, h);
    std::cout << std::setprecision(7);
    std::string line;
    int count = 0;
    while (std::getline(layout, line)) {
        meter.measure(meter.layout(line));
        ++count;
    }
    if (!count || std::cin.peek() != EOF)
        throw std::runtime_error("Inconsistent exposure count");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
