#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <simd/simd.h>
using float4 = simd_float4;
#endif

#include "mesh/Types.h"
#include "atelier/Types.h"

enum Surface { Original = 0, Elastic = 1, Triangle = 2, Tidal = 3 };

// Shared by the photographic planner, Metal and the generated GL programs.
enum StellarMaterial {
    StarOriginal,
    StarSolar,
    StarStrata,
    StarVitreous,
    StarHelios,
    StarBoreal,
    StarGilded,
    StarAtlas,
    StarRadiant,
    StarNightfall,
    StarMeridian,
    StarSolstice,
    StarEquinox,
    StarAurelia,
    StarSable,
    StarOpaline
};

struct Scene {
    float4 clock;      // seconds, first step of the film, steps/s, last step (absolute)
    float4 lens;       // cos/sin azimuth, cos/sin elevation
    float4 eye;        // focus xyz, camera distance
    float4 plate;      // render width, render height, zoom, step as a float
    float4 basis;      // two rotations of the recorded orbit before projection
    float4 encounter;  // each star's smoothed proximity in true 3D
    float4 pose;       // shift xy and cos/sin camera roll
    float4 shape;      // well depth, well scale, grid pitch, grid brightness
    float4 light;      // trail seconds, width, star size, trail gain
    float4 sky;        // background displacement xy, field luminosity, highlight gain
    float4 color[3];   // body-specific spectral tints
    float4 limb[3];    // disc light
    float4 surface;    // mode, rest height, pulse amplitude, radial scale
    float4 axes[3];    // parallel-transported frame (world to sheet)
    float4 contact[3]; // xyz at the lower limb of the star, relative mass
    float4 knots[3];   // column, row, optional fixed radius in sheet units
    float4 waves[2];   // pericentre in material coordinates, age, strength
    float4 tints[2];   // light scattered by an encounter
    weave::Material material;
    float4 optics; // focus distance ratio, aperture, orbit phase, flare
    float4 cinema; // opening, ascent, approach, release
    atelier::Style design;
    float4 returnLight; // darkness, subject ID, lamp angle, local light cue
    float4 engraving;   // reveal time, history length, wire attenuation, trajectory width
    float4 transit;     // obscured fraction, direction to the hidden star, proximity
    float4 insert;      // xy origin of close-up grid, z enabled, w macro scale
    float4 order;       // Folio only, far-to-near body order xyz and silhouette index
    float4 brush;       // treatment, pressure on the moving line and history, light phase
    float4 spread;      // three per-star clearances, strength of outer filaments
    float4 horizon;     // reflection strength, side-on fade, lamp position, glancing intensity
    float4 measure[3];  // distance, reciprocal lengths of short and long strokes, radius scale
    float4 movement;    // phase of the final drawing, close glow, far glow, active
    float4 paper;       // exposed history fraction, reveal, colour family, orbit accent
    float4 stellar;     // material, one-based tracer window, inlay density compensation, reserved
    float4 indices[3];  // current positions on the engraved sphere, in material coordinates
};
enum { GRID = 512, PATH = 3072, STARS = 3900 };
enum { ArcStride = 16, StrokeThreads = 7 };
#ifndef __METAL_VERSION__
inline int strandInstances(const Scene& s) {
    return 3 * (s.brush.x > 0.f ? StrokeThreads : 1);
}
// The engraving uses fixed intervals in recording time. Only submit the
// intervals within its illuminated window, plus a guard against rounding.
struct EngravedRange {
    int first, count;
    explicit EngravedRange(const Scene& s) : first(0), count(atelier::InkSegments * 6) {
        if (s.brush.x <= 0.f)
            return;
        const double duration = s.clock.w - s.clock.y;
        const double end = (s.plate.w - s.clock.y) * double(atelier::InkSegments) / duration;
        int start = int(end * (1. - s.paper.x)) - 2, stop = int(end) + 3;
        if (start < 0)
            start = 0;
        if (stop > atelier::InkSegments)
            stop = atelier::InkSegments;
        first = start * 6;
        count = (stop - start) * 6;
    }
};
#endif
