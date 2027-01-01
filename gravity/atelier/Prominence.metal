// Luminous filaments on rotating stars. A planar arcade has two feet
// below the surface. Rays meet a family of nested half ellipses in its
// plane. The front of the sphere hides the far portion of each arch.
namespace atelier {
inline float3 starAxes(float3 local, constant Scene& s, float phase) {
    float3 v = gold::spin(local, -phase);
    float x = dot(v.xy, s.lens.xy);
    float y = dot(v.xy, float2(-s.lens.y, s.lens.x));
    float z = dot(float2(y, v.z), s.lens.wz);
    return float3(s.pose.zw * x + float2(-s.pose.w, s.pose.z) * z, v.z * s.lens.w - y * s.lens.z);
}
inline float2 arcade(float2 screen, float r, float mu, float pixels, float seconds, float seed,
                     constant Scene& s) {
    using namespace gold;
    constexpr int groups = 18;
    float phase = seed + seconds * .13f;
    float t = s.design.filmTime;
    float2 result = 0;
    float pixel = 1.f / pixels;
    // Near-uniform anchors over the photosphere. Surface and lens change
    // independently while the root positions remain fixed in the star frame.
    for (int i = 0; i < groups; i++) {
        float height = (2.f * i + 1.f) / groups - 1.f;
        float ring = sqrt(1.f - height * height);
        float a = i * 2.399963f + seed * .61f;
        float3 pole = float3(ring * cos(a), height, ring * sin(a));
        float3 outward = starAxes(pole, s, phase);
        float2 v = screen - .978f * outward.xy;
        if (dot(v, v) > .34f)
            continue;
        float3 east = float3(-sin(a), 0.f, cos(a));
        float twist = a * 2.72f + .41f;
        float3 side = starAxes(cos(twist) * east + sin(twist) * cross(east, pole), s, phase);
        float3 normal = cross(side, outward);
        float incidence = abs(normal.z);
        if (incidence < .069f)
            continue;
        float z = -dot(normal.xy, v) / normal.z;
        float3 q = float3(v, z);
        float depth = z + .978f * outward.z;
        if (r < 1.f && depth < mu - .021f)
            continue;
        float2 A = float2(dot(side, q), dot(outward, q));
        if (A.y < 0.f)
            continue;
        float activity = .5f + .5f * sin(.43f * t + 3.76f * i + seed);
        float size = .093f + .184f * activity + .026f * s.design.focus;
        const bool refined = s.stellar.x >= float(StarAurelia);
        if (refined) {
            float family = hash(uint(i) * 6247u + 91u);
            size *= .49f + .73f * family;
        }
        float2 radii = size * float2(.713f, 1.32f + .22f * sin(t * .64f + twist));
        // Tilt the arch in its own plane. This shears the analytic
        // gradient too so the filter footprint stays constant.
        float lean = .31f * sin(a * 1.96f + t * .37f) + .082f * sin(a);
        float2 unit = float2(A.x - A.y * lean, A.y) / radii;
        float d = length(unit);
        if (d < .47f || d > 1.39f)
            continue;
        float2 radial = unit / d;
        float ang = atan2(radial.y, radial.x);
        float3 grad = (side - outward * lean) * (radial.x / radii.x) + outward * (radial.y / radii.y);
        float slope = length(grad.xy - grad.z * normal.xy / normal.z);
        float aa = pixel * slope;
        float softness = sqrt(.009f * .009f + sq(aa * .87f));
        float clear = dot(screen, screen) + sq(max(0.f, depth)) - 1.f;
        float alive = smoothstep(.069f, .32f, incidence) * smoothstep(-.003f - pixel, .012f + pixel, clear);
        float sweep = .5f + .5f * cos(ang * 2.3f - t * 1.81f + seed + a);
        float curl = fBm(float2(ang * 4.9f + a, t * .33f + i), 4) - .5f;
        float crackle = fBm(float2(ang * 32.f + t * .87f + i, d * 12.8f + a + .57f * t), 3);
        float bend = .025f * sin(ang * 3.62f + twist + t * .63f) + .108f * curl;
        float strands = 0.f;
        for (int k = 0; k < 6; k++) {
            float w = float(k);
            float centre = .68f + .059f * w + .061f * sin(a + w * .64f + ang * 2.67f + t * .58f) + bend +
                           (.0017f + .0028f * w) * sin(16.f * ang + .74f * t + w);
            float glow = strip(d - centre, 1.f / softness);
            float flowing =
                power(.54f + .46f * cos(ang * (3.1f + .41f * w) - t * 1.76f + .64f * w + a + curl), 1.61f);
            strands += (.16f + .84f * flowing) * glow * .009f / softness;
        }
        if (refined) {
            float eddy = fBm(float2(ang * 17.f + a * .43f, d * 17.f + t * .43f), 3);
            float stream = smoothstep(.19f, .63f, eddy);
            strands *= .17f + 1.27f * stream;
            strands += power(eddy, 3.93f) * strip(d - .896f - 1.42f * bend, 6.63f) * .84f;
        }
        float steam = strip(d - .833f - bend, 6.6f);
        float fire = (.08f + 1.31f * activity * activity + .27f * s.design.focus) * (.19f + 1.54f * crackle);
        float corona = alive * fire * (.16f + .84f * sweep) * (.071f * steam + 1.41f * strands);
        float root = alive * fire * steam * exp(-A.y * 21.f);
        float visibility = mix(.083f, 1.f, smoothstep(.967f, 1.043f, r));
        result += float2(corona * visibility, root);
    }
    return result;
}
} // namespace atelier
