#include "Dust.h"

struct Mote {
    float4 position [[position]];
    float2 uv;
    float3 colour;
    float focus;
};

// Project at both ends of the same exposure. A rapid turn of the
// transported plane near collinearity can dominate particle speed.
inline float2 exposurePosition(constant debris::Exposure& exposure, device const float4* cache,
                               uint index, int window) {
    using namespace debris;
    float step = clamp(exposure.data.x, 0.f, float(OrbitSamples - 1));
    float tick = step / float(Stride);
    int frame = min(int(tick), int(Snapshots) - 2);
    int base = (window >= 0 ? window + 6 : ParticleOffset + Number * frame) + int(index);
    float3 p = mix(cache[base], cache[base + Number], tick - frame).xyz;
    int k = min(int(step), int(OrbitSamples) - 2);
    float3 q;
    for (int j = 0; j < 3; j++) {
        int a = (window >= 0 ? window : 3 * k) + j;
        q[j] = dot(p, mix(cache[a], cache[a + 3], step - k).xyz);
    }
    float4 lens = exposure.lens;
    float4 pose = exposure.pose;
    float u = dot(q.xy, lens.xy);
    float v = dot(q.xy, float2(-lens.y, lens.x));
    float y = v * lens.w + q.z * lens.z;
    float z = max(.03f, 1.f + (v * lens.z - q.z * lens.w) / exposure.data.y);
    return float2(u * pose.z - y * pose.w, u * pose.w + y * pose.z) * (exposure.data.z / z) + pose.xy;
}

vertex Mote moteVertex(uint v [[vertex_id]], uint i [[instance_id]], constant Scene& s [[buffer(0)]],
                       device const float4* cache [[buffer(1)]],
                       constant debris::Exposure* endpoints [[buffer(2)]]) {
    using namespace debris;
    const Mote clipped = {float4(2, 2, 0, 1), float2(0), float3(0), 0.f};
    bool refined = atelier::attenuateDust(s.design.look);
    bool full = s.design.look == atelier::Stardust || refined;
    if (!full && hash(i + 1701u) > .245f)
        return clipped;
    float step = clamp(s.plate.w - s.clock.y, 0.f, float(OrbitSamples - 1));
    float tick = step / float(Stride);
    int frame = min(int(tick), int(Snapshots) - 2);
    int window = (int(s.stellar.y) - 1) * ExposureWords;
    int base = (window >= 0 ? window + 6 : ParticleOffset + Number * frame) + int(i);
    float4 mote = mix(cache[base], cache[base + Number], tick - frame);
    if (mote.w <= 0)
        return clipped;
    int source = min(int(step), int(OrbitSamples) - 2);
    float f = step - source;
    float3 p;
    for (int k = 0; k < 3; k++) {
        int j = (window >= 0 ? window : 3 * source) + k;
        p[k] = dot(mote.xyz, mix(cache[j], cache[j + 3], f).xyz);
    }
    float3 projected = view(p, s);
    float z = projected.z;
    if (z <= .06f || z >= 3.2f)
        return clipped;
    float inv = 1.f / z;
    float2 center = projected.xy * inv;
    if (max(abs(center.x), abs(center.y)) > 1.32f)
        return clipped;
    float light = 0;
    float3 pigment = 0;
    for (int k = 0; k < 3; k++) {
        float3 delta = p - float3(s.contact[k].xy, 0);
        float energy = s.contact[k].w / (.039f + dot(delta, delta));
        light += energy;
        pigment += energy * s.color[k].rgb;
    }
    float luminosity = light / (light + 9.8f);
    float3 warm = float3(1.6f, .81f, .16f);
    float3 c = mix(warm, pigment / max(.01f, light), .52f);
    float scale = s.plate.y / 1080.f;
    float seed = hash(i + 651u);
    float jewel = powr(seed, 11.f);
    float size = (.33f + seed * .22f + jewel * .61f) * clamp(inv, .52f, 2.2f) * sqrt(s.plate.z) * scale;
    float camera = .32f + .31f * s.insert.z;
    float unsharp = abs(inv - s.optics.x) * s.optics.y * camera * scale;
    float radius = sqrt(.1444f + size * size + unsharp * unsharp);
    float lens = size * size / (radius * radius);
    float glow = (full ? .74f : .51f) * (.12f + .27f * seed + 1.91f * jewel);
    float alpha = mote.w * smoothstep(.06f, .30f, z) * (1.f - smoothstep(2.35f, 3.20f, z));
    float2 d = 3.5f * corners[v];
    float2 pixel = d;
    if (refined) {
        float2 entry = exposurePosition(endpoints[0], cache, i, window);
        float2 exit = exposurePosition(endpoints[1], cache, i, window);
        float line = 835.f * length(exit - entry);
        // Retain the full path and shutter. Reduce the brightness of a
        // tracer if it would leave a long, high-contrast streak.
        float transmission = rsqrt(1.f + sq(.34f * line));
        alpha *= transmission * (.81f + .36f * jewel);
        // A co-moving basis can turn quickly near a line-up even when
        // all three heads are slow. Integrate this part of the shutter
        // along the local travel vector. The covariance of a uniform
        // segment is L^2/12. Add it to the Gaussian and keep flux fixed.
        if (endpoints[0].data.w > 0.f) {
            float2 travel = (exit - entry) * (.5f * s.plate.x * endpoints[0].data.w / radius);
            float extent = dot(travel, travel);
            float blur = sqrt(1.f + min(63.f, (1.89f / 6.f) * max(0.f, extent - .35f)));
            pixel += travel * ((blur - 1.f) * dot(travel, d) / max(.00001f, extent));
            alpha /= blur;
        }
    }
    float3 flux = c * glow * alpha * lens * (.06f + luminosity) * (1.f - s.returnLight.x);
    return {float4(center + pixel * (2.f * radius / s.plate.xy), 0, 1), d, flux, lens};
}
fragment half4 moteFragment(Mote in [[stage_in]]) {
    float d2 = dot(in.uv, in.uv);
    float focused = exp(-d2 * 1.89f) + .033f * exp(-d2 * .32f);
    float soft = 1.f - smoothstep(.76f, 1.65f, d2);
    float light = mix(.67f * soft, focused, smoothstep(.11f, .82f, in.focus));
    return half4(half3(in.colour * light), 0);
}
