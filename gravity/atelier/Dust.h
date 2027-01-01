#pragma once
// xyz in barycentric coordinates. The fourth lane stores visibility.
// The first three million float4s are the transported bases, one per
// source sample. They are separate from the less frequent tracer samples:
// even a motionless point must follow a rapid rotation of the viewpoint.
namespace debris {
struct Exposure {
    float4 pose, lens;
    float4 data; // source step, physical lens distance, magnification, shutter subinterval
};
enum {
    Number = 8192,
    OrbitSamples = 1000000,
    Stride = 250,
    Snapshots = 4001,
    ParticleOffset = 3 * OrbitSamples,
    ExposureWords = 6 + 2 * Number,
    Words = ParticleOffset + Number * Snapshots
};
} // namespace debris
