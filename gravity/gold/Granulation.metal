// Phase-stable noise in the local, rotating frame of a single star.
namespace solar {
inline float lattice(float3 p) {
    uint3 i = uint3(int3(floor(p)));
    float3 d = fract(p);
    float3 u = d * d * (3.f - 2.f * d);
    constexpr uint row = 6383u, plane = 12705199u;
    uint a = i.x + i.y * row + i.z * plane;
    uint b = a + plane;
    float4 head = float4(hash(a), hash(a + row), hash(b), hash(b + row));
    float4 last = float4(hash(a + 1u), hash(a + row + 1u), hash(b + 1u), hash(b + row + 1u));
    float4 r = mix(head, last, u.x);
    float2 f = mix(r.xz, r.yw, u.y);
    return mix(f.x, f.y, u.z);
}
inline float turbulence(float3 p, int count) {
    float sum = 0.f, gain = .58f;
    for (int i = 0; i < count; i++) {
        sum += gain * (lattice(p) - .5f);
        float3 q = float3(p.z, p.x, p.y);
        p = 2.073f * (q * .8f + cross(q, float3(.21, .49, .34))) + float3(33.9f, 1.26f, -8.8f);
        gain *= .55f;
    }
    return sum;
}
inline float3 photo(float3 v, float3 color, float seed, float seconds, constant Scene& s) {
    using namespace gold;
    float cx = dot(v.xy, s.pose.zw), cy = dot(v.xy, float2(-s.pose.w, s.pose.z));
    float dv = cy * s.lens.w - v.z * s.lens.z;
    float3 n = float3(cx * s.lens.x - dv * s.lens.y, cx * s.lens.y + dv * s.lens.x,
                      cy * s.lens.z + v.z * s.lens.w);
    n = spin(n, seed + seconds * .13f);
    float3 p = n * 3.7f + seed;
    float3 swirl = float3(turbulence(p, 4), turbulence(p.yzx + 12.7f, 4), turbulence(p.zxy - 16.3f, 4));
    float3 direction = cross(n, swirl);
    float3 q = p * 2.74f + 3.35f * swirl;
    float convection = turbulence(q + .13f * seconds, 5);
    float3 field = n + direction * .24f + .031f * convection;
    float filaments = turbulence(field * 23.f + 1.36f * swirl, 4);
    float filigree = 1.f - smoothstep(0.f, .079f, abs(convection + filaments * .45f));
    float granulation = turbulence((field + swirl * .01f) * 149.f + .72f * filaments, 3);
    float veil = turbulence(n * 8.2f + swirl * .95f, 3);
    float glow =
        .58f + .63f * swirl.z + .61f * convection + .42f * filaments + .37f * granulation + .39f * veil;
    float white = smoothstep(.30f, 1.05f, glow);
    float pearl = smoothstep(.59f, 1.12f, color.b);
    float3 warm = color * mix(float3(1.24f, .49f, .12f), float3(.38f, .68f, 1.23f), pearl);
    float3 pigment = mix(warm, color, .35f + .61f * white);
    float flux = .081f + 1.94f * powr(max(0.f, glow + .14f), 1.86f);
    float dark = .26f + .74f * smoothstep(-.34f, -.075f, veil + .3f * filaments);
    float3 body = pigment * flux * dark;
    body += mix(float3(1.2f, .91f, .51f), float3(1, .96f, .93f), pearl) *
            (2.44f * white * white + .13f * filigree);
    body += color * filigree * (.22f + .64f * white) * (.96f + granulation * 2.3f);
    float mu = saturate(v.z);
    float dim = .108f + .91f * powr(mu, 2.31f);
    return body * dim + color * float3(1.f, .63f, .27f) * (.023f + .101f * mu);
}
inline float gas(float2 dir, float h, float seed, float t) {
    float2 p = dir * 6.6f + seed;
    float curl = fBm(p - h * 1.81f + .17f * t, 4);
    float2 tangent = float2(-dir.y, dir.x);
    float2 flame = p * 3.1f + tangent * h * (curl - .54f) * 26.6f;
    float base = fBm(flame + 1.18f * curl + dir * h * 5.1f, 4);
    float flow = fBm(flame * 3.8f + 1.6f * base + tangent * (curl - .5f) * .91f - h * 6.65f + seed, 4);
    float lace = fBm(flame * 9.4f + 4.61f * flow + dir * (base * 4.1f + h * 37.1f), 3);
    float energy = saturate(.35f * curl + .23f * base + .44f * flow + .29f * lace);
    return (.16f + 2.24f * gold::power(energy, 4.3f)) * exp(-h * (39.f - 29.f * energy)) +
           .56f * gold::power(energy, 5.4f) * exp(-h * 5.44f);
}
} // namespace solar
