// The decoder supplies one unlabelled RGB frame per timestamp. An independent
// replay supplies the expected disc locations. Measure both and save a filmstrip
// of sixty evenly spaced samples for visual inspection.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int width = 432, height = 280, pixels = width * height, channels = 3;
using Frame = std::array<uint8_t, channels * pixels>;
struct Star {
    double x, y, r;
};
struct Projected {
    int n;
    double time, step, zoom, cover;
    Star stars[3];
};
Projected row(std::istream& input, int index) {
    std::string line;
    std::getline(input, line);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream words(line);
    Projected p{};
    words >> p.n >> p.time >> p.step >> p.zoom >> p.cover;
    for (auto& s : p.stars)
        words >> s.x >> s.y >> s.r;
    if (!words || p.n != index)
        throw std::runtime_error("Missing projected frame");
    return p;
}
int signal(const Frame& picture, const Star& source) {
    const double x = source.x * width / 3456., y = source.y * height / 2234.;
    const double radius = source.r * width / 3456.;
    double bound = radius * 1.23 + 1.5;
    int peak = 0;
    for (int j = std::max(0, int(y - bound)); j < height && j <= y + bound; j++) {
        for (int i = std::max(0, int(x - bound)); i < width && i <= x + bound; i++) {
            double dx = i + .5 - x, dy = j + .5 - y;
            if (dx * dx + dy * dy > bound * bound)
                continue;
            auto pos = (j * width + i) * 3;
            int value = std::max({picture[pos], picture[pos + 1], picture[pos + 2]});
            peak = std::max(peak, value);
        }
    }
    return peak;
}
double difference(const Frame& a, const Frame& b) {
    int64_t delta = 0;
    for (size_t i = 0; i < a.size(); i++)
        delta += std::abs(int(a[i]) - int(b[i]));
    return double(delta) / a.size();
}
} // namespace
int main(int argc, char** argv) try {
    if (argc != 5)
        throw std::invalid_argument("Expected projection CSV, output CSV and proof stream");
    const int frames = std::stoi(argv[4]);
    if (frames < 60 || frames > 96 * 60)
        throw std::runtime_error("Invalid film length");
    int sample = 0;
    std::ifstream projection(argv[1]);
    std::ofstream report(argv[2]);
    std::ofstream proof(argv[3], std::ios::binary);
    if (!projection || !report || !proof)
        throw std::runtime_error("Missing QA input or output");
    report << "frame,mean,peak,white,contrast,change,drift,signals,minimum\n";
    Frame first{}, previous{}, current{};
    double previousMean = 0.;
    for (int n = 0; n < frames; n++) {
        if (std::fread(current.data(), 1, current.size(), stdin) != current.size())
            throw std::runtime_error("Short frame");
        const auto projected = row(projection, n);
        if (!n)
            first = current;
        int64_t sum = 0, white = 0, edges = 0;
        int peak = 0;
        for (int i = 0; i < pixels; ++i) {
            int j = 3 * i;
            const int v = int(current[j]) + 2 * int(current[j + 1]) + int(current[j + 2]);
            sum += v;
            white += (v >= 1000);
            peak = std::max(peak, v);
            if (i % width)
                edges += std::abs(int(current[j + 1]) - int(current[j - 2]));
        }
        double mean = double(sum) / (4 * pixels);
        int checks = 0, minimum = 255;
        for (auto body : projected.stars) {
            double distance = std::min({body.x, 3456. - body.x, body.y, 2234. - body.y});
            if (distance < body.r)
                continue;
            minimum = std::min(minimum, signal(current, body));
            ++checks;
        }
        if (!checks)
            throw std::runtime_error("No complete body in frame " + std::to_string(n));
        const double change = n ? difference(previous, current) : 0.;
        report << n << "," << mean << "," << peak * .25 << "," << double(white) / pixels << ","
               << double(edges) / pixels << "," << change << "," << (n ? mean - previousMean : 0.) << ","
               << checks << "," << minimum << "\n";
        if (n == int(std::round((frames - 1) * (sample / 59.)))) {
            proof.write(reinterpret_cast<const char*>(current.data()), current.size());
            ++sample;
        }
        previousMean = mean;
        previous.swap(current);
    }
    if (std::fgetc(stdin) != EOF || std::ferror(stdin))
        throw std::runtime_error("Extra frames");
    report.flush();
    proof.flush();
    if (sample != 60 || !report.good() || !proof.good())
        throw std::runtime_error("QA write error");
    std::printf("%.11f\n", difference(previous, first));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
