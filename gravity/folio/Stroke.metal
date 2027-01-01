// The centre of a stroke remains at the 3D sample projected by this lens.
// Only its cross section is ornamental. The transverse threads are joined
// geometrically so the filaments meet at segment boundaries.
inline float4 sampleRuler(float time, int body, device const float4* ruler, constant Scene& s) {
    time = clamp(time, 0.f, s.clock.w);
    int i = min(int(time) / ArcStride, (int(s.clock.w) - 1) / ArcStride);
    float t = float(i * ArcStride);
    float u = (time - t) / min(float(ArcStride), s.clock.w - t);
    return mix(ruler[3 * i + body], ruler[3 * (i + 1) + body], u);
}

inline float2 strokeNormal(float2 tangent, float3 p, constant Scene& s) {
    // Differentiate the perspective projection, including the change of
    // depth. A near reversal of the path reduces lateral spread gracefully.
    float x = dot(s.lens.xy, tangent);
    float y = dot(s.lens.xy, float2(tangent.y, -tangent.x));
    float2 slope = float2(x, y * s.lens.w);
    float2 r = float2(slope.x * s.pose.z - slope.y * s.pose.w, slope.y * s.pose.z + slope.x * s.pose.w);
    float2 d = r - (p.xy - s.pose.xy) * (y * s.lens.z / (s.eye.w * s.plate.z));
    float amount = dot(tangent, tangent);
    return float2(-d.y, d.x) * sqrt(amount / (.041f + dot(d, d)));
}

inline float4 filamentPoint(float stamp, float elapsed, float3 centre, uint strand, bool historical,
                            device const float4* ruler, constant Scene& s) {
    int k = int(strand % 3u);
    int lane = int(strand / 3u);
    float4 mark = sampleRuler(stamp, k, ruler, s);
    float4 limits = s.measure[k];
    float distancePast = max(0.f, limits.x - mark.x);
    float progress = distancePast * (historical ? limits.z : limits.y);
    float age = saturate(mix(elapsed, progress, .77f));
    float room = s.spread[k];
    float pressure = historical ? s.brush.z : s.brush.y;
    float depth = clamp(centre.z, .7f, 1.38f);
    float t = s.design.filmTime;
    float seed = s.optics.z + float(k) * 2.0943951f;
    float2 normal = strokeNormal(mark.yz, centre, s);
    float open = saturate(dot(normal, normal));
    float speed = smoothstep(.03f, .44f, mark.w);
    float arc = mark.x * 2.07f;
    // Keep a long wavelength attached to the source. Only the fine highlight
    // travels freely along the mark as the camera circles the group.
    float phase = seed + arc + 2.13f * age - 1.06f * s.brush.w;
    float yaw = seed * .74f + .86f + .66f * cos(phase * .77f) + .44f * sin(arc * .32f - .29f * t);
    float2 nib = float2(cos(yaw), sin(yaw));
    float2 slant = float2(-nib.y, nib.x);
    float incidence = dot(normal, nib);
    float edgeOn = abs(incidence);
    float sweep = .5f + .5f * cos(1.23f * phase + .19f * t);
    float glint = .5f + .5f * cos(phase - .62f * t + .83f * seed);
    float pinch = .55f + .45f * open;
    float force = .21f + .72f * sq(edgeOn) + .24f * speed + .22f * sweep;
    float hold = powr(max(.0001f, 1.f - age), historical ? .41f : .64f);
    float taper = hold * (1.f - .989f * smoothstep(.56f, .997f, age));
    // The central filament always lands on the orbit. Two pairs of
    // threads travel in its penumbra and a final pair carries the flecks.
    float scale = limits.w * (.78f + .22f * speed);
    float sigma = (historical ? .00183f : .00336f) * depth * (.70f + .30f * room) * taper;
    sigma *= (.41f + .59f * pressure) * (.53f + .76f * force) * pinch;
    float gain = .82f + .37f * glint + .21f * (1.f - open);
    float2 point = centre.xy;
    if (lane == 0) {
        sigma *= (.71f + .46f * force) * (.87f + .13f * open) * limits.w;
        gain *= .91f + .10f * glint;
    } else {
        // Splay, length and catchlight differ on the two sides of the pen.
        float rank = float((lane + 1) / 2);
        float signum = lane % 2 == 1 ? 1.f : -1.f;
        float side = signum * rank;
        float wave = phase + (historical ? 4.64f : 3.02f) * age - .19f * t;
        float shine = powr(.5f + .5f * cos(wave + .68f * side - .23f * t), 3.2f);
        float air = smoothstep(.31f, 1.37f, room) * s.spread.w;
        float lead = historical ? .34f + .66f * smoothstep(.0f, .122f, age)
                                : .13f + .87f * smoothstep(.01f, .18f, age);
        float reach = depth * (.36f + .64f * room) * pressure;
        float width =
            (historical ? .0168f : .0307f) * reach * lead * taper * (1.f - smoothstep(.42f, .97f, age));
        float bend = smoothstep(.045f, .94f, open);
        float2 lean = .67f * nib + .33f * normal * incidence;
        float canopy = .38f + .62f * open;
        float plume = .5f + .5f * sin(.93f * phase + (historical ? 6.13f : 3.7f) * age - .27f * t);
        float lilt = sin(wave * .86f + .31f * side);
        float2 blade = lean * (.28f + .63f * lilt) + slant * .32f * cos(.73f * wave + .34f * side);
        float turn = sin(wave * .93f + side * .64f);
        float glintSide = powr(.5f + .5f * cos(1.66f * phase + 3.47f * age - .41f * t + .77f * side), 4.3f);
        float flare = (.17f + .83f * plume) * s.spread.w;
        float freedom = .47f + .53f * saturate(air);
        float reflectance = .66f + .52f * glintSide;
        float reflection = (.63f + .37f * signum * lilt);
        float2 fan = (.66f * side + .21f) * blade + .18f * lean * turn;
        if (rank == 3.f) {
            // The finest hairs break into occasional grains of light.
            // The pattern is attached to arc length, avoiding frame noise.
            float e = mark.x * (92.f + 4.4f * side) + 5.54f * side + .78f * seed;
            float gate = .5f + .5f * sin(e * .145f + .74f * side + .3f * t);
            float grain = .5f + .5f * cos(e + .75f * sin(e * .81f + side));
            float fleck = powr(grain, 10.5f) * powr(gate, 3.83f);
            float2 scatter = .14f * float2(sin(.28f * e), cos(.41f * e));
            fan = (.51f * side + .23f) * blade + .39f * lean * cos(wave + .16f * side) + .29f * scatter;
            sigma = .00083f * (.74f + .77f * fleck);
            gain = (.064f + .14f * glintSide + 1.10f * fleck) * (.38f + .87f * flare);
        } else {
            sigma = .00091f * (1.16f - .16f * rank) * reflectance * (.85f + .49f * glintSide);
            gain = (1.04f - .19f * rank) * (.57f + .86f * shine) * (.77f + .33f * reflection);
        }
        width *= (.53f + .55f * freedom + .29f * flare) * (.41f + .59f * bend);
        gain *= (.62f + .38f * canopy);
        float fold = .13f + .87f * open;
        point += fan * width * fold * scale;
        sigma *= depth * taper * (historical ? .83f : 1.f) * (.72f + .28f * pressure);
        gain *=
            (.52f + .48f * fold) * (.67f + .33f * air) * (1.f - saturate(rank - 1.f) * (.68f - .52f * air));
    }
    return float4(point, max(.000014f, sigma), gain);
}

inline Ribbon filamentSegment(uint v, uint strand, float ta, float tb, float ua, float ub, float3 a,
                              float3 b, float luminance, bool historical, device const float4* ruler,
                              constant Scene& s) {
    uint body = strand % 3u;
    float4 p = filamentPoint(ta, ua, a, strand, historical, ruler, s);
    float4 q = filamentPoint(tb, ub, b, strand, historical, ruler, s);
    float u = saturate(.5f * (ua + ub));
    float2 d = q.xy - p.xy;
    float size = .5f * (p.z + q.z);
    float len = length(d);
    float2 along = len < 1.e-8f ? float2(1, 0) : d / len;
    float2 across = float2(-along.y, along.x);
    float reach = 3.72f * size + 3.04f / s.plate.x;
    float2 uv = corners[v % 6] * float2(.5f * len + reach, reach);
    float2 xy = .5f * (p.xy + q.xy) + along * uv.x + across * uv.y;
    xy.y *= s.plate.x / s.plate.y;
    float intensity = luminance * .5f * (p.w + q.w);
    intensity *= historical ? .931f : powr(max(.00001f, 1.f - u), .73f);
    float phase =
        (historical ? 10.6f : 6.89f) * u - .56f * s.design.filmTime + s.optics.z + 1.37f * float(strand);
    float sparkle = powr(saturate(.5f + .5f * cos(phase)), 5.f);
    float lane = float(strand / 3u);
    float mark = sampleRuler(.5f * (ta + tb), int(body), ruler, s).x;
    float offset = mark * 6.94f - s.brush.w * 3.19f + lane * 1.39f + .63f * float(body);
    float flicker = powr(.5f + .5f * sin(offset + .58f * sin(2.13f * offset)), 7.41f);
    float pearl = powr(.5f + .5f * cos(43.1f * mark + 3.86f * lane), 4.10f);
    sparkle = .71f * sparkle + flicker * (.22f + .57f * pearl);
    sparkle *= 1.f + .17f * smoothstep(4.f, 5.f, lane);
    return {
        float4(xy, 0, 1), uv, len * .5f, size, intensity, body, float2(strand < 3u ? 1.f : 0.f, sparkle)};
}

// Integrate each Gaussian against the pixel footprint, preserving energy
// as the hairs taper through one pixel and then disappear.
inline float fibre(float dx, float y, float sigma, float pixel) {
    float variance = sigma * sigma + sq(.41f * pixel);
    return sigma * rsqrt(variance) * exp(-.5f * (sq(y) + sq(dx)) / variance);
}
inline half4 filamentInk(Ribbon line, constant Scene& s) {
    float dx = max(0.f, abs(line.uv.x) - line.halfLength);
    float pixel = 2.f / s.plate.x;
    float sigma = line.width;
    float y = line.uv.y;
    float stripe = fibre(dx, y, sigma, pixel);
    float glint = line.pen.y;
    float pigment, white;
    if (line.pen.x > .5f) {
        float shine = fibre(dx, y, .36f * sigma, pixel);
        float rim = fibre(dx, abs(y) - 1.41f * sigma, .188f * sigma, pixel);
        float focus = fibre(dx, y, .132f * sigma, pixel);
        float resolved = smoothstep(1.21f, 5.2f, sigma / pixel);
        float glintEdge = (.19f + .34f * glint) * resolved * rim;
        pigment = (.62f - .20f * resolved) * stripe + .38f * shine + glintEdge + .24f * focus;
        white = (.063f + .52f * glint) * focus + .16f * ((.10f + .42f * glint) * shine + .34f * glintEdge);
    } else {
        pigment = .759f * (1.01f + .21f * glint) * stripe;
        white = (.17f + .72f * glint) * 1.14f * stripe;
    }
    half4 energy = 0;
    energy[line.body] = half(pigment * line.brightness);
    energy.w = half(white * line.brightness);
    return energy;
}
