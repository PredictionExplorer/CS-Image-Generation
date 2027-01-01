#pragma once
#include "Trajectory.h"
#include <sstream>
#include <cstdlib>

namespace folio {
// Independent still exposure. Both endpoints are offsets in the recording,
// and the eight lens values apply to the entire image.
struct Plate {
    Lens lens;
    Point shift;
    double from = 0., until = 0., zoom = 1.;
    int appearance = 0, printing = 1;
    void read() {
        const char* text = std::getenv("GRAVITY_PLATE");
        if (!text)
            return;
        std::istringstream packet(text);
        double x, y;
        if (!(packet >> appearance >> from >> until >> lens.yaw >> lens.pitch >> lens.bank >> lens.eye >>
              zoom >> x >> y) ||
            !(1 <= appearance && appearance <= 4 && 0. <= from && from < until && until <= 999999. &&
              lens.eye >= 2.2 && lens.eye <= 10. && zoom > 0. && zoom < 8. && std::abs(x) < 4. &&
              std::abs(y) < 4. && std::abs(lens.yaw) <= 360. && std::abs(lens.pitch) <= 90. &&
              std::abs(lens.bank) <= 90.))
            throw std::invalid_argument("Invalid photographic exposure");
        packet >> std::ws;
        if (!packet.eof()) {
            if (!(packet >> printing) || printing < 1 || printing > 4)
                throw std::invalid_argument("Unknown impression");
            packet >> std::ws;
            if (!packet.eof())
                throw std::invalid_argument("Excess lens parameters");
        }
        shift = {x, y};
    }
};
} // namespace folio
