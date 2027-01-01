#include "Composition.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <sstream>

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3)
        throw std::invalid_argument("Expected id and optional frame report");
    int n = std::stoi(argv[1]);
    std::ifstream file("output/work/" + std::to_string(n) + ".f32", std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < 48000000 || std::streamoff(file.tellg()) % (3 * sizeof(float4)) != 0)
        throw std::runtime_error("No complete recording");
    std::vector<float4> raw(size_t(file.tellg()) / sizeof(float4));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float4)))
        throw std::runtime_error("Short recording");
    const int last = int(raw.size() / 3) - 1;
    Shot shot;
    shot.look = atelier::Folio;
    shot.prepare(n, last - 999999, last, 3456, 2234, raw.data(), Triangle, weave::select("Passage"));
    const auto& plan = shot.sequence;
    movement::Composition composition;
    if (!plan.enabled())
        throw std::invalid_argument("Set GRAVITY_MOVEMENT");
    double previous = -1., first = 0., risk = 0., speed = 0., accel = 0., margin = 5000., ink = 5000.,
           swing = 0.;
    int peak = 0, worst = 0, empty = 0, wide = 0, flips = 0, fray = 0, cut = 0, grazes = 0, near = 0;
    std::array<double, 3> depth{}, size{};
    std::array<int, 3> beforeOrder{};
    int opticalSwaps = 0, layerCorrection = 0;
    int doubleFrames = 0, simultaneous = 0, doubleRun = 0;
    double appointment = 0., nearest = 1.e6, twinCover[2]{}, peakTravel = 0.;
    using folio::Point;
    std::array<Point, 3> before{}, motion{};
    std::vector<double> rates;
    std::ofstream data;
    if (argc == 3) {
        data.open(argv[2]);
        if (!data)
            throw std::runtime_error("No frame report");
        data << std::setprecision(11);
    }
    for (int f = 0; f < plan.count; f++) {
        const double t = shot.frameTime(f);
        auto s = shot.evaluate(t);
        if (!f)
            first = s.plate.w - shot.start;
        if (!(s.plate.w > previous && s.plate.w >= shot.start && s.plate.w <= shot.last))
            throw std::runtime_error("Clock invalid");
        previous = s.plate.w;
        if (s.transit.x > risk) {
            peak = f;
            risk = s.transit.x;
        }
        const bool all = plan.close(t) < .025;
        if (all)
            wide++;
        int visible = 0;
        std::array<Point, 3> heads{};
        std::array<double, 3> radius{}, inv{};
        double movement = 0.;
        if (argc == 3)
            data << f << "," << t << "," << s.plate.w << "," << s.plate.z << "," << s.transit.x;
        for (int k = 0; k < 3; k++) {
            auto q = shot.project(s, k);
            heads[k] = Point(q.x * 1728., q.y * 1728.);
            radius[k] = Shot::radius(s, shot.at(s.plate.w, k).w) * q.inv * 1728.;
            inv[k] = q.inv;
            if (!(q.inv > 0 && radius[k] > 0. && std::isfinite(std::abs(heads[k]))))
                throw std::runtime_error("Projection invalid");
            if (argc == 3)
                data << "," << 1728. + heads[k].real() << "," << 1117. - heads[k].imag() << "," << radius[k];
            double box = std::min(1728. - std::abs(heads[k].real()), 1117. - std::abs(heads[k].imag()));
            if (box > radius[k])
                visible++;
            if (all) {
                margin = std::min(margin, box - radius[k]);
                cut += box < radius[k];
            }
            if (plan.close(t) > .88 && std::abs(box) < radius[k])
                grazes++;
            if (f) {
                auto v = heads[k] - before[k];
                if (box > -1.2 * radius[k]) {
                    if (std::abs(v) > speed) {
                        speed = std::abs(v);
                        worst = f;
                    }
                    if (f > 1)
                        accel = std::max(accel, std::abs(v - motion[k]));
                    movement = std::max(movement, std::abs(v));
                }
                motion[k] = v;
            }
            if (s.engraving.x > .56f) {
                auto view = s;
                view.light.x = (s.plate.w - s.clock.y) * s.paper.x / s.clock.z;
                for (int j = 0; j <= 96; j++) {
                    auto p = shot.project(view, k, .88f * j / 96.f);
                    ink =
                        std::min(ink, std::min(1728. - std::abs(p.x) * 1728., 1117. - std::abs(p.y) * 1728.));
                }
            }
        }
        if (plan.conjunction.enabled()) {
            const auto& plate = plan.conjunction.plate;
            const int a = plate.front;
            double dim[2]{};
            for (int j = 0; j < 2; ++j) {
                const int k = j ? plate.other() : plate.back;
                if (inv[a] > inv[k])
                    dim[j] = atelier::occultation(std::abs(heads[k] - heads[a]), radius[k], radius[a]);
            }
            for (int k = 0; k < 3; ++k) {
                const double distance =
                    std::min(1728. - std::abs(heads[k].real()), 1117. - std::abs(heads[k].imag())) -
                    radius[k];
                nearest = std::min(nearest, distance);
            }
            const double delta = std::abs(t - plan.apex);
            const bool both =
                delta <= 3.65 && dim[0] > .065 && dim[1] > .065 && dim[0] < .953 && dim[1] < .953;
            if (both)
                ++doubleFrames;
            simultaneous = both ? simultaneous + 1 : 0;
            doubleRun = std::max(doubleRun, simultaneous);
            if (delta < .0001) {
                const auto stars = plate.lens.project(shot.collection.path.points(plate.step));
                for (int k = 0; k < 3; ++k)
                    appointment = std::max(
                        appointment, std::abs(heads[k] - 1728. * (stars[k] * plate.zoom + plate.offset)));
                for (int j = 0; j < 2; ++j)
                    twinCover[j] = dim[j];
            }
            if (delta < 1.11)
                peakTravel += movement;
        }
        if (argc == 3)
            data << "\n";
        composition.add(shot, s, f, heads, radius);
        if (!visible)
            empty++;
        if (all && movement > 0.)
            rates.push_back(movement);
        if (plan.close(t) > .72)
            near++;
        std::array<int, 3> ranks{};
        for (int k = 0; k < 3; k++)
            ranks[int(s.order[k])] = k;
        for (int k = 0; k < 3; k++) {
            int j = (k + 1) % 3;
            auto gap = std::abs(heads[k] - heads[j]) / (radius[k] + radius[j]);
            if (f && (inv[k] - inv[j]) * (depth[k] - depth[j]) <= 0 && gap < 1. && heads[k].real() < 1760 &&
                std::abs(heads[k].imag()) < 1150 && std::abs(heads[k].real()) < 1760 &&
                (inv[k] != inv[j] || depth[k] != depth[j]))
                flips++;
            if (gap < 1.1 && (ranks[k] - ranks[j]) * (inv[k] - inv[j]) < 0)
                layerCorrection++;
            if (f && gap < 1.15 && (ranks[k] - ranks[j]) * (beforeOrder[k] - beforeOrder[j]) < 0)
                opticalSwaps++;
            if (f && gap < .65 && all)
                fray++;
            if (f)
                swing = std::max(swing, std::abs(radius[k] - size[k]));
        }
        size = radius;
        depth = inv;
        before = heads;
        beforeOrder = ranks;
    }
    if (argc == 3 && !data.flush())
        throw std::runtime_error("Could not save camera report");
    std::sort(rates.begin(), rates.end());
    int encounters = 0;
    for (const auto& item : shot.collection.candidates)
        if (item.step >= first && item.step <= previous - shot.start)
            encounters++;
    std::cout << std::setprecision(10) << "{\"id\":" << n << ",\"take\":" << plan.take
              << ",\"frames\":" << plan.count << ",\"apex\":" << plan.apex << ",\"second\":" << plan.second
              << ",\"first\":" << first << ",\"last\":" << previous - shot.start << ",\"near\":" << near
              << ",\"events\":" << encounters << ",\"aperture\":" << risk << ",\"eclipse\":" << peak
              << ",\"empty\":" << empty << ",\"all\":" << wide << ",\"cropped\":" << cut
              << ",\"grazes\":" << grazes << ",\"overlap\":" << fray << ",\"depthChanges\":" << flips
              << ",\"held\":" << layerCorrection << ",\"flips\":" << opticalSwaps << ",\"margin\":" << margin
              << ",\"tip\":" << ink << ",\"speed\":" << speed << ",\"median\":" << rates.at(rates.size() / 2)
              << ",\"worst\":" << worst << ",\"accel\":" << accel << ",\"radial\":" << swing;
    composition.report(std::cout);
    if (plan.conjunction.enabled()) {
        std::cout << ",\"alignment\":{\"doubleFrames\":" << doubleFrames << ",\"longest\":" << doubleRun
                  << ",\"errorPx\":" << appointment << ",\"coverage\":[" << twinCover[0] << ","
                  << twinCover[1] << "],\"marginPx\":" << nearest << ",\"eventTravel\":" << peakTravel << "}";
    }
    if (shot.sampling.active()) {
        std::cout << ",\"shutter\":[";
        for (int i = 0; i < plan.count; ++i)
            std::cout << (i ? "," : "") << shot.sampling.density[i];
        std::cout << "]";
    }
    std::cout << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
