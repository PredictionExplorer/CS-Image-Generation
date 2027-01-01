#pragma once
// A finish is an optical treatment of Triangle, not a different orbit.
// Keep the Metal and CPU layouts together.
namespace weave {
enum Finish {
    Plain = 0,
    Platinum,
    Living,
    Eclipse,
    Obsidian,
    Aurora,
    Porcelain,
    LiquidGold,
    Afterglow,
    GoldII,
    AuroraII,
    Celestial,
    EclipseGold,
    Director,
    Passage
};
struct Material {
    float4 wire;     // finish, width, reflectance, highlight gain
    float4 response; // potential gain, history gain, history duration, anisotropic glint
};
enum { Divisions = 768, HistorySize = 1024, HistorySegments = 640 };
inline float historyExtent() {
    return 1.95f;
}
} // namespace weave
