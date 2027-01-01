#include "Scene.h"
#include "Fabric.h"

// The film is shaded and accumulated in linear light. Scene coordinates use
// +Y into the plane, +Z up out of it and a unit near half the orbit's span.
constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
constant float2 corners[6] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
inline float sq(float x) {
    return x * x;
}
inline float norm2(float2 x) {
    return dot(x, x);
}

inline float hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x) * (1.f / 4294967296.f);
}
inline float noise(float2 p) {
    int2 i = int2(floor(p));
    float2 f = fract(p);
    f = f * f * (3.f - 2.f * f);
    uint n = uint(i.x) + uint(i.y) * 17957u;
    return mix(mix(hash(n), hash(n + 1), f.x), mix(hash(n + 17957u), hash(n + 17958u), f.x), f.y);
}
inline float fBm(float2 p, int n) {
    float v = 0, a = .5f;
    for (int i = 0; i < n; i++) {
        v += noise(p) * a;
        p = float2(.8f * p.x - .6f * p.y, .6f * p.x + .8f * p.y) * 2.08f + 37.19f;
        a *= .5f;
    }
    return v;
}

// Low, very diffuse interstellar light. Baked once, with overscan for parallax.
kernel void dust(texture2d<half, access::write> out [[texture(0)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= out.get_width() || i.y >= out.get_height())
        return;
    float2 p = (float2(i) + .5f) / float2(out.get_width(), out.get_height()) - .5f;
    if (out.get_width() > out.get_height())
        p.x *= float(out.get_width()) / out.get_height();
    else
        p.y *= 1.77778f;
    float2 q = float2(p.x * .9f - p.y * .41f, p.x * .41f + p.y * .9f);
    float2 w = float2(fBm(q * 2.7f + 2, 6), fBm(q * 3.1f + 8, 6));
    float c = fBm((q + .37f * w) * float2(5, 3) + 13.5f, 9);
    float d = fBm((q + .23f * w) * float2(9, 3) + 82.25f, 9);
    float t = exp(-sq((q.x + w.x * .52f - .26f) * 2.2f));
    float3 tint = mix(float3(.017, .027, .068), float3(.049, .018, .066), smoothstep(.35f, .72f, w.y));
    float3 srgb =
        float3(.016, .018, .071) + t * tint * (c * .90f + d * .42f) + float3(.004, .005, .013) * d;
    srgb *= .80f + .22f * d;
    out.write(half4(half3(pow(srgb, float3(2.2f))), 1), i);
}

struct Quad {
    float4 pos [[position]];
    float2 uv;
};
vertex Quad quadVertex(uint v [[vertex_id]]) {
    return {float4(corners[v], 0, 1), .5f + .5f * corners[v] * float2(1, -1)};
}
fragment half4 skyFragment(Quad in [[stage_in]], constant Scene& s [[buffer(0)]],
                           texture2d<half> base [[texture(0)]]) {
    float2 uv = (in.uv - .5f) * .813f + .5f + s.sky.xy;
    return base.sample(linearClamp, uv);
}

struct Star {
    float4 pos [[position]];
    float2 p;
    float3 flux;
};
vertex Star starVertex(uint v [[vertex_id]], uint i [[instance_id]], constant Scene& s [[buffer(0)]]) {
    uint k = i * 9u + 472u;
    float2 r = float2(hash(k), hash(k + 1u));
    float2 uv = (r - .5f) * 2.40f - s.sky.xy * (.67f + hash(k + 2u) * .51f);
    float t = hash(k + 4u);
    float power = .012f + .142f * pow(t, 3.f) + 2.14f * pow(t, 19.f);
    float l = hash(k + 3u);
    float radius = (.25f + .38f * sq(l) + .44f * pow(t, 10.f)) * (min(s.plate.x, s.plate.y) / 1080.f);
    float2 p = corners[v] * 6.f;
    float2 xy = uv + p * 2.f * radius / s.plate.xy;
    float3 tint = mix(float3(.48, .63, 1), float3(1, .82, .68), pow(hash(k + 5u), 1.7f));
    return {float4(xy, 0, 1), p, tint * power * s.sky.z};
}
fragment half4 starFragment(Star in [[stage_in]]) {
    float d = norm2(in.p);
    float2 ray = exp(-3.9f * in.p * in.p);
    float gleam = .024f * min(1.f, in.flux.z * 2.f) * (ray.x + ray.y) * exp(-d * .08f);
    return half4(half3(in.flux * (exp(-d * .80f) + .018f * exp(-d * .18f) + gleam)), 0);
}

// Perspective in units of half the frame width. Store optical depth separately
// so the grid's texture coordinates are perspective correct.
inline float3 view(float3 p, constant Scene& s) {
    float3 q = p - s.eye.xyz;
    float x = dot(s.lens.xy, q.xy);
    float y = dot(s.lens.xy, float2(q.y, -q.x));
    float b = y * s.lens.w + q.z * s.lens.z;
    float w = 1.f + (y * s.lens.z - q.z * s.lens.w) / s.eye.w;
    float2 xy =
        float2(x * s.pose.z - b * s.pose.w, x * s.pose.w + b * s.pose.z) * s.plate.z + s.pose.xy * w;
    return float3(xy * float2(1, s.plate.x / s.plate.y), w);
}
inline float4 atStep(device const float4* motion, float time, int k, constant Scene& s) {
    time = clamp(time, 0.f, s.clock.w);
    int t = int(time);
    float4 left = motion[t * 3 + k], right = motion[min(t + 1, int(s.clock.w)) * 3 + k];
    float4 p = s.design.look == atelier::Orrery ? fma(right - left, float4(fract(time)), left)
                                                : mix(left, right, fract(time));
    if (s.surface.x > 0.f) {
        return float4(dot(p.xyz, s.axes[0].xyz), dot(p.xyz, s.axes[1].xyz), dot(p.xyz, s.axes[2].xyz), p.w);
    }
    float4 a = s.basis;
    float q = p.z * a.x - p.x * a.y;
    return float4(p.x * a.x + p.z * a.y, p.y * a.z + q * a.w, q * a.z - p.y * a.w, p.w);
}

// A softened, depth-limited height field. The fabric is illustrative. It does
// not apply a force to the orbit. All three wells add before the soft limit.
inline float sag(float2 xy, float4 b, constant Scene& s) {
    float m = sqrt(b.w);
    float d = norm2(xy - b.xy) / (sq(s.shape.y) * m);
    return m * powr(1.f + d, -.80f);
}
inline float limitDepth(float h, constant Scene& s) {
    return -.68f * tanh(h * s.shape.x / .68f);
}
inline float zUnder(float2 xy, device const float4* motion, float time, constant Scene& s) {
    float h = 0.f;
    for (int k = 0; k < 3; k++)
        h += sag(xy, atStep(motion, time, k, s), s);
    return limitDepth(h, s);
}

struct Mesh {
    float4 pos [[position]];
    float2 world;
    float3 tint;
};
vertex Mesh meshVertex(uint v [[vertex_id]], uint row [[instance_id]], constant Scene& s [[buffer(0)]],
                       device const float4* motion [[buffer(1)]]) {
    // Polynomial spacing keeps the triangles small at the wells and extends the
    // same continuous surface far into the distance.
    float2 p = float2(v / 2, row + (v & 1)) * (2.f / float(GRID)) - 1.f;
    float2 xy = p * (2.88f + 4.50f * p * p * p * p);
    if (s.surface.x > 0.f) {
        xy = float2(fabric::coordinate(v / 2, 0, s), fabric::coordinate(row + (v & 1), 1, s));
        auto sheet = fabric::sample(xy, s);
        float3 clip = view(float3(xy, sheet.z), s);
        float3 ambient = float3(.040f, .032f, .130f) * exp(-.47f * norm2(xy));
        for (int k = 0; k < 3; k++) {
            float4 anchor = s.contact[k];
            float r2 = norm2(xy - anchor.xy);
            float intensity = (2.50f * exp(-r2 * 19.f) + .14f * exp(-r2 * 3.9f)) * sqrt(anchor.w);
            intensity *= 1.f + .25f * s.encounter[k];
            ambient += intensity * mix(float3(1), s.color[k].rgb * .82f, .60f);
        }
        for (int i = 0; i < 2; i++)
            ambient += sheet.light[i] * .46f * s.tints[i].xyz;
        return {float4(clip.xy, 0, clip.z), xy, ambient * s.shape.w};
    }
    float field = 0;
    float3 tint = 0;
    for (int k = 0; k < 3; k++) {
        float4 b = atStep(motion, s.plate.w, k, s);
        float well = sag(xy, b, s);
        field += well;
        float r2 = norm2(xy - b.xy);
        float light = (2.10f * exp(-r2 * 18.5f) + .111f * exp(-r2 * 4.3f)) * sqrt(b.w);
        light *= 1.f + .28f * s.encounter[k];
        tint += mix(float3(1), s.color[k].rgb * .7f, .48f) * light;
    }
    float z = limitDepth(field, s);
    float3 clip = view(float3(xy, z), s);
    float fade = exp(-.23f * norm2(xy));
    float3 remote = float3(.037, .029, .117) * fade * fade;
    tint = (tint * .76f + remote) * s.shape.w;
    return {float4(clip.xy, 0, clip.z), xy, tint};
}

fragment half4 meshFragment(Mesh m [[stage_in]], constant Scene& s [[buffer(0)]]) {
    float2 q = m.world / s.shape.z;
    float2 dx = dfdx(q), dy = dfdy(q);
    float2 slope = max(sqrt(dx * dx + dy * dy), .00001f);
    float2 d = abs(fract(q + .5f) - .5f) / slope;
    float radius = min(s.plate.x, s.plate.y) / 1080.f;
    float sigma = sqrt(sq(.405f * radius) + .13f);
    float2 aa = (.405f * radius / sigma) * exp(-.5f * d * d / (sigma * sigma));
    // At a fold, the spacing can drop below a pixel. Transition to
    // integrated coverage instead of cutting a dark hole into the well.
    float2 packed = min(.36f, slope * radius);
    aa = mix(aa, packed, smoothstep(float2(.19f), float2(.48f), slope * radius));
    aa *= 1.f - smoothstep(float2(.19f), float2(.70f), slope * radius) * .80f;
    float coverage = aa.x + aa.y - .64f * aa.x * aa.y;
    if (s.surface.x > 0.f) {
        // The far edge resolves into a haze; the foreground keeps its fine wire.
        float2 soft = exp(-.5f * d * d / (sigma * sigma * 9.f)) * (.40f * radius / sigma);
        float scattering = (soft.x + soft.y) * .020f;
        coverage += scattering + .0014f;
    }
    return half4(half3(m.tint * coverage), 0);
}

inline float radiusOf(float mass) {
    return .060f * powr(mass, .23f);
}
inline float3 headPosition(float time, int k, device const float4* motion, constant Scene& s) {
    float4 body = atStep(motion, time, k, s);
    if (s.surface.x > 0.f)
        return body.xyz;
    float z = zUnder(body.xy, motion, time, s) + radiusOf(body.w) * .47f * s.light.z;
    return float3(body.xy, z);
}
inline float4 pathPoint(float age, int k, device const float4* motion, constant Scene& s) {
    float time = s.plate.w - age * (s.light.x * s.clock.z);
    float3 p = headPosition(time, k, motion, s);
    // Release the luminous trace from the well as it ages.
    float transmission = 1.f;
    if (s.surface.x == Elastic || s.surface.x == Triangle) {
        // No invented height for an old trail. The body leaves this sample
        // in space, and the sheet can subsequently cross over it.
        float depth = p.z - fabric::sample(p.xy, s).z;
        transmission = mix(.46f, 1.24f, smoothstep(-.33f, .14f, depth));
        transmission += .42f * exp(-sq(depth / .060f));
    } else if (s.surface.x == Original) {
        p.z += .130f * smoothstep(0.f, .56f, age);
    }
    float3 a = view(p, s);
    return float4(a.xy / a.z * float2(1, s.plate.y / s.plate.x), 1.f / a.z, transmission);
}
// Use round, analytic segments and take the maximum coverage per body. A
// hairpin must not deposit light hundreds of times in the same pixels.
struct Ribbon {
    float4 pos [[position]];
    float2 uv;
    float halfLength [[flat]];
    float width [[flat]];
    float brightness [[flat]];
    uint body [[flat]];
    float2 pen [[flat]];
};
#include "folio/Stroke.metal"
vertex Ribbon ribbonVertex(uint v [[vertex_id]], uint strand [[instance_id]],
                           constant Scene& s [[buffer(0)]], device const float4* motion [[buffer(1)]],
                           device const float4* ruler [[buffer(2)]]) {
    uint body = strand % 3;
    float t0 = float(v / 6) / float(PATH), t1 = float(v / 6 + 1) / float(PATH);
    float4 a = pathPoint(t0, body, motion, s);
    float4 b = pathPoint(t1, body, motion, s);
    if (s.brush.x >= 1.f) {
        float span = s.light.x * s.clock.z;
        float luma = s.light.w * .5f * (a.w + b.w);
        float3 head = view(headPosition(s.plate.w, body, motion, s), s);
        float2 screen = abs(head.xy / head.z);
        luma *= 1.f - smoothstep(.84f, 1.24f, max(screen.x, screen.y));
        return filamentSegment(v, strand, s.plate.w - t0 * span, s.plate.w - t1 * span, t0, t1, a.xyz,
                               b.xyz, luma, false, ruler, s);
    }
    float2 delta = b.xy - a.xy;
    float len = length(delta);
    float2 T = len < 1.e-8f ? float2(1, 0) : delta / len;
    float2 N = float2(-T.y, T.x);
    float age = (t0 + t1) * .5f;
    float fade = max(1.f - age, 1.e-6f);
    float width = .0076f * (.1f + .9f * powr(fade, .73f)) * .5f * (a.z + b.z) * s.light.y;
    float2 pen = 0;
    float reach = width * 2.55f + 1.7f / s.plate.x;
    float2 quad = corners[v % 6] * float2(reach + .5f * len, reach);
    float2 xy = .5f * (a.xy + b.xy) + quad.x * T + quad.y * N;
    xy.y *= s.plate.x / s.plate.y;
    float brightness = mix(1.f, .88f, age) * powr(fade, .85f) * s.light.w * .5f * (a.w + b.w);
    if (s.design.look >= atelier::Aureole) {
        // A clipped trail can otherwise precede its star by several seconds.
        float3 head = view(headPosition(s.plate.w, body, motion, s), s);
        float2 screen = abs(head.xy / head.z);
        brightness *= 1.f - smoothstep(.84f, 1.24f, max(screen.x, screen.y));
    }
    return {float4(xy, 0, 1), quad, len * .5f, width, brightness, body, pen};
}
fragment half4 ribbonFragment(Ribbon in [[stage_in]], constant Scene& s [[buffer(0)]]) {
    if (s.brush.x > 0.f)
        return filamentInk(in, s);
    float sigma = sqrt(sq(in.width * .52f) + sq(.74f / s.plate.x));
    float d2 = sq(max(abs(in.uv.x) - in.halfLength, 0.f)) + sq(in.uv.y);
    float core = exp(-.5f * d2 / sq(sigma)) * (in.width * .52f / sigma);
    float veil = exp(-.70f * d2 / sq(in.width));
    float filament = .23f * saturate(in.brightness * 3.f) * sq(sq(core));
    if (s.design.look == atelier::Folio) {
        // Resolve the glint and both edges separately at full resolution.
        // Integrate the finer pair away if it would be subpixel.
        float pixel = 2.f / s.plate.x;
        float shoulder = .66f * in.width;
        float softness = sqrt(sq(.103f * in.width) + sq(.41f * pixel));
        float edges =
            exp(-.5f * (sq(abs(in.uv.y) - shoulder) + sq(max(abs(in.uv.x) - in.halfLength, 0.f))) /
                sq(softness));
        float resolved = smoothstep(.94f, 3.75f, in.width / pixel);
        core = mix(core, .56f * core + .37f * edges + .46f * sq(sq(core)), resolved);
        if (s.engraving.y >= 3.f) {
            float ridge = exp(-.5f * d2 / (sq(.097f * in.width) + sq(.43f * pixel)));
            float band = exp(-.5f * d2 / (sq(.52f * in.width) + sq(.39f * pixel)));
            core = mix(core, .79f * ridge + .88f * edges + .19f * band, resolved);
            veil *= .53f;
            filament *= .4f;
        }
    }
    if (s.design.look == atelier::Calligraphy) {
        float pixel = 2.f / s.plate.x;
        float scale = max(pixel * .54f, .079f * in.width);
        float2 ink = float2(max(abs(in.uv.x) - in.halfLength, 0.f), in.uv.y);
        float f = dot(ink, ink);
        float stem = exp(-.5f * f / sq(scale));
        float2 lanes = abs(ink.y) - float2(.34f, .69f) * in.width;
        float2 edges = exp(-.5f * (lanes * lanes + ink.x * ink.x) / sq(scale));
        float visibility = smoothstep(.5f, 2.5f, in.width / pixel);
        float roundness = .131f * exp(-1.64f * f / sq(in.width));
        float bright = stem + .52f * visibility * edges.x + .26f * visibility * edges.y + roundness;
        half4 fibre = 0;
        fibre[in.body] = half(bright * in.brightness);
        return fibre;
    }
    half4 optical = 0;
    optical[in.body] = half((core + .115f * veil + filament) * in.brightness);
    return optical;
}
fragment half4 trailLight(Quad in [[stage_in]], constant Scene& s [[buffer(0)]],
                          texture2d<half, access::read> optical [[texture(1)]]) {
    half3 o = optical.read(uint2(in.pos.xy)).rgb;
    return half4(o.x * half3(s.color[0].rgb) + o.y * half3(s.color[1].rgb) + o.z * half3(s.color[2].rgb),
                 0);
}

#include "atelier/Engraving.metal"

struct Sun {
    float4 pos [[position]];
    float2 uv;
    uint body [[flat]];
    float radius;
};
vertex Sun sunVertex(uint v [[vertex_id]], uint k [[instance_id]], constant Scene& s [[buffer(0)]],
                     device const float4* motion [[buffer(1)]]) {
    if (s.design.look == atelier::Folio)
        k = uint(s.order[k]);
    float3 p = view(headPosition(s.plate.w, k, motion, s), s);
    float m = atStep(motion, s.plate.w, k, s).w;
    float radius = s.design.look == atelier::Orrery
                       ? s.knots[k].z * s.plate.z / p.z
                       : radiusOf(m) * s.light.z * mix(s.plate.z, .92f, .45f) / p.z;
    float2 uv = corners[v] * 6.3f;
    float2 xy = p.xy / p.z + uv * radius * float2(1, s.plate.x / s.plate.y);
    return {float4(xy, 0, 1), uv, k, radius * s.plate.x * .5f};
}
// Mask the grid and trails once, then add light from all three discs.
// Crossings blend continuously, regardless of their draw order.
#ifndef GRAVITY_OPENGL
#include "tidal/Markers.metal"
#endif
fragment half4 maskFragment(Sun in [[stage_in]], constant Scene& s [[buffer(0)]]) {
#ifndef GRAVITY_OPENGL
    if (s.surface.x == Tidal)
        return half4(0, 0, 0, half(photosphere(length(in.uv), in.radius)));
#endif
    float r = length(in.uv);
    return half4(0, 0, 0, half(.94f * (1.f - smoothstep(.84f, 1.10f, r))));
}
fragment half4 sunFragment(Sun in [[stage_in]], constant Scene& s [[buffer(0)]]) {
#ifndef GRAVITY_OPENGL
    if (s.surface.x == Tidal)
        return tidalMarker(in, s);
#endif
    float r = length(in.uv);
    float f = float(in.body);
    float t = s.clock.x * (.41f + .06f * f);
    float2 circle = in.uv / max(r, .0001f);
    float3 base = s.limb[in.body].rgb;
    float3 c = s.color[in.body].rgb;
    float jets = 0.f;
    if (r < 2.5f) {
        float2 plume = circle * 12.f + float2(t * .8f, f * 40.f) - r * .6f;
        jets = fBm(plume, 5) - .5f;
        jets += .24f * (noise(plume * 5.f + t) - .5f);
    }
    float w = .057f + .56f / in.radius;
    float alpha = 1.f - smoothstep(1.f - 1.1f * w, 1.f + .86f * w, r - .041f * jets);
    float3 body = 0;
    if (alpha > 0) {
        float mu = sqrt(saturate(1.f - r * r));
        float2 q = in.uv * 1.6f + float2(t * .20f, f * 9.4f);
        float g = fBm(q * 3.1f + mu * .83f, 5);
        float granules = noise(q * 17.f + g * 2.8f + mu);
        float heat = .28f + .62f * mu + .52f * (g - .46f) + .13f * (granules - .5f);
        heat += .040f * (noise(50.f * q + g * 2.f) - .5f);
        body = base * heat + float3(.49, .46, .41) * powr(mu, 4.3f);
    }
    float pull = s.encounter[in.body];
    float d = max(r - 1.f, 0.f);
    float plasma = exp(-d * 7.2f) * (.28f + .69f * jets) + .026f * exp(-d * 2.1f);
    float brush = .22f * exp(-d * 2.75f) * jets;
    float halo = (.050f + brush) * exp(-.285f * r * r) + .004f * exp(-.105f * r * r);
    float3 corona = c * (plasma * (1.f - alpha * .8f) + halo) * s.sky.w;
    // Weak diffraction from the aperture. Limit the response to true
    // encounters and leave the background stars quiet.
    float2 axis = in.uv;
    float ray = exp(-sq(axis.y * 7.f)) + .16f * exp(-sq(axis.x * 4.f));
    corona += c * ray * (.010f + .084f * pull) * exp(-r * .64f);
    corona *= 1.f + .99f * pull;
    body *= 1.f + .30f * pull;
    return half4(half3(body * alpha + corona), 0);
}

#include "mesh/History.metal"
#include "mesh/Surface.metal"
#include "mesh/Stars.metal"
#include "gold/Metal.metal"
#include "gold/Fire.metal"
#include "atelier/Dust.metal"

// HDR camera. The shutter is integrated before glow and tone mapping.
kernel void integrate(texture2d<half, access::read> image [[texture(0)]],
                      texture2d<half, access::read_write> sum [[texture(1)]],
                      constant float2& weights [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= sum.get_width() || p.y >= sum.get_height())
        return;
    half4 h = image.read(p) * half(weights.x);
    if (weights.y > 0.f)
        h += sum.read(p);
    sum.write(h, p);
}

// Four bilinear samples implement a separable [1 3 3 1] low pass before
// decimation. This avoids the flickering tiny pinpricks of a box pyramid.
kernel void soften(texture2d<half> src [[texture(0)]], texture2d<half, access::write> dst [[texture(1)]],
                   uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dst.get_width() || p.y >= dst.get_height())
        return;
    float2 center = (float2(p) + .5f) / float2(dst.get_width(), dst.get_height());
    float2 d = .75f / float2(src.get_width(), src.get_height());
    float2 e = d * float2(1, -1);
    half4 h = src.sample(linearClamp, center - d) + src.sample(linearClamp, center + d) +
              src.sample(linearClamp, center - e) + src.sample(linearClamp, center + e);
    dst.write(h * .25h, p);
}

kernel void film(texture2d<half, access::read> image [[texture(0)]], texture2d<half> b0 [[texture(1)]],
                 texture2d<half> b1 [[texture(2)]], texture2d<half> b2 [[texture(3)]],
                 texture2d<half> b3 [[texture(4)]], texture2d<half> b4 [[texture(5)]],
                 texture2d<half> b5 [[texture(6)]], texture2d<half> b6 [[texture(7)]],
                 texture2d<half> b7 [[texture(8)]], device uchar4* pixels [[buffer(0)]],
                 constant Scene& s [[buffer(1)]], constant uint4& format [[buffer(2)]],
                 device atomic_uint* invalid [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    const uint2 outputSize = format.xy;
    if (any(p >= outputSize))
        return;
    float2 uv = (float2(p) + .5f) / float2(outputSize);
    half3 a = b0.sample(linearClamp, uv).rgb;
    half3 b = b1.sample(linearClamp, uv).rgb;
    half3 c = b2.sample(linearClamp, uv).rgb;
    half3 d = b3.sample(linearClamp, uv).rgb;
    half3 e = b4.sample(linearClamp, uv).rgb;
    half3 f = b5.sample(linearClamp, uv).rgb;
    half3 g = b6.sample(linearClamp, uv).rgb;
    half3 farBloom = b7.sample(linearClamp, uv).rgb;
    // Keep the point-spread function the same size across 1x, 2x and 4x plates.
    float shortSide = min(s.plate.x, s.plate.y);
    half mixRatio = half(saturate(log2(shortSide / 1080.f)));
    half3 haze = mix(.045h * a + .04h * b + .05h * c + .066h * d + .078h * e + .085h * f,
                     .045h * b + .04h * c + .05h * d + .066h * e + .078h * f + .085h * g, mixRatio);
    half coarse = half(saturate(log2(shortSide / 2160.f)));
    haze = mix(haze, .045h * c + .04h * d + .05h * e + .066h * f + .078h * g + .085h * farBloom, coarse);
    bool porcelain = s.material.wire.x == weave::Porcelain;
    if (porcelain)
        haze *= .025h;
    bool goldView = s.material.wire.x >= weave::GoldII;
    if (goldView)
        haze = goldBloom(a, b, c, d, e, f, g, farBloom, shortSide);
    if (s.material.wire.x == weave::Passage)
        haze *= .69h;
    if (s.material.wire.x == weave::Eclipse || s.material.wire.x == weave::EclipseGold ||
        s.design.look == atelier::Lacquer || s.design.look == atelier::Nocturne)
        haze *= half(eclipseTransmission(uv, s));
    if (s.design.look == atelier::Orrery && s.design.signature == 47) {
        float gain = 1.f - smoothstep(.013f, .041f, s.knots[2].z * s.plate.z);
        if (gain > 0.f)
            haze *= half(1.f - .91f * gain * (1.f - eclipseTransmission(uv, s)));
    }
    if (s.design.look == atelier::Tenebrae)
        haze *= half(mix(.48f, 1.f, s.returnLight.x));
    const float vig = 1.f - (porcelain ? .105f : .47f) * smoothstep(.05f, .53f, norm2(uv - .5f));
    int samples = image.get_width() / outputSize.x;
    float3 sum = 0;
    for (int j = 0; j < samples; j++)
        for (int i = 0; i < samples; i++) {
            uint2 q = p * uint(samples) + uint2(i, j);
            half4 value = image.read(q);
            if (s.material.wire.x > 0.f) {
                // Test exponent bits so fast-math cannot discard a NaN check.
                ushort3 bits = as_type<ushort4>(value).rgb & ushort(0x7c00);
                if (any(bits == ushort3(0x7c00)))
                    atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            }
            float3 radiance = float3(value.rgb) + max(float3(haze) - float3(.001, .001, .004), 0.f);
            if (s.design.look == atelier::Folio) {
                // A soft shoulder retains variation in the silver cores.
                // The roll-off joins the existing curve with unit slope.
                float3 excess = max(radiance - float3(1.24f), float3(0));
                radiance += excess / (1.f + .147f * excess) - excess;
            }
            sum += 1.f - exp(-radiance * vig);
        }
    float3 rgb = powr(max(sum / float(samples * samples), 0.f), float3(1.f / 2.2f));
    // Stationary triangular dither suppresses contouring in the deep blues.
    uint h = uint(p.x) + p.y * 12451u;
    float dither = (hash(h) - hash(h + 7351u)) * .70f;
    if (porcelain)
        rgb += float3(dither * .010f);
    uint location = p.y * outputSize.x + p.x;
    if (format.z == 16u) {
        device ushort4* wide = reinterpret_cast<device ushort4*>(pixels);
        wide[location] = ushort4(ushort3(clamp(rgb * 65535.f + .5f + dither * 53.f, 0.f, 65535.f)), 65535);
    } else {
        pixels[location] = uchar4(uchar3(clamp(rgb * 255.f + .5f + dither, 0.f, 255.f)), 255);
    }
}

#ifndef GRAVITY_OPENGL
#include "tidal/Trace.metal"
#endif

// Test the two independent paths to the same contact: the CPU-provided mesh
// knots evaluated in Metal, and the GPU star vertex from the raw motion buffer.
kernel void contactCheck(constant Scene* scenes [[buffer(0)]], device const float4* motion [[buffer(1)]],
                         device float4* residual [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    constant Scene& s = scenes[index / 3];
    uint k = index % 3;
    float2 knot =
        float2(fabric::coordinate(int(s.knots[k].x), 0, s), fabric::coordinate(int(s.knots[k].y), 1, s));
    float3 mesh = float3(knot, fabric::sample(knot, s).z);
    float3 expected = headPosition(s.plate.w, k, motion, s);
    float mass = atStep(motion, s.plate.w, k, s).w;
    expected.z -= s.design.look == atelier::Orrery
                      ? s.knots[k].z
                      : radiusOf(mass) * s.light.z * mix(s.plate.z, .92f, .45f) / s.plate.z;
    float3 a = view(mesh, s), b = view(expected, s);
    residual[index] = float4(a.xy / a.z - b.xy / b.z, length(mesh - expected), 1.f);
}
