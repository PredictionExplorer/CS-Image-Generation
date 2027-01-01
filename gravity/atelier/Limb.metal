// A shuttered silhouette of the actual tracked body. During the
// last dolly the edge lighting approaches the same periodic function
// as the first dolly. Rotation of the light continues across the seam.
namespace atelier {
inline float3 limb(float2 p, float2 dir, float r, float k, float resolution) {
    using namespace gold;
    float angle = k - .61f;
    float2 normal = float2(cos(angle), sin(angle));
    float arc = power(.5f + .5f * dot(dir, normal), 12.f);
    float bead = power(.5f + .5f * dot(dir, normal), 108.f);
    float rim = strip(r - 1.f, 1.f / (.0047f + .98f / resolution));
    float3 metal = mix(float3(1.74f, .69f, .062f), float3(2.67f, 1.89f, .85f), arc);
    float3 light = metal * (1.52f * rim + .11f * strip(r - 1.f, 45.f));
    float3 prominence = metal * (.012f + .28f * arc + .53f * bead) * exp(-abs(r - 1.f) * 12.f);
    float outer = max(0.f, r - 1.f);
    float2 uv = dir * 14.f + outer * .58f + normal * .47f;
    float flame = power(fBm(uv, 4), 4.3f);
    float grain = power(noise(dir * 112.f + normal), 2.5f);
    float colour = flame * (.39f + 1.77f * arc) * (.22f + .79f * grain);
    float3 fire = float3(1.27, .68, .14) * colour * exp(-outer * 9.1f) * smoothstep(.988f, 1.01f, r);
    float3 diamond = float3(1.16, 1, .78) * bead * (.45f * strip(r - 1.f, 29.f) + 1.11f * rim);
    return light + prominence + fire + diamond;
}
// At the loop splice the first and last orbits need not share a phase.
// This light is periodic in k and depends only on the recording's palette
// and mass-derived phase. It never depends on which body is in the iris.
inline float3 coronaLight(float2 dir, float r, float k, constant Scene& s) {
    using namespace gold;
    if (r < .968f || r > 2.68f)
        return float3(0);
    float altitude = max(0.f, r - 1.f);
    float phase = s.optics.z;
    float2 ray = float2(cos(k - .61f), sin(k - .61f));
    float2 pole = float2(cos(phase), sin(phase));
    float axis = dot(pole, dir);
    float facing = dot(ray, dir);
    // Follow polar streamers out from the dark limb. Cartesian directions
    // make every hair continuous across the cut at +/- pi.
    float shear = altitude * (.092f * axis + .021f * dot(dir, float2(-ray.y, ray.x)));
    float2 foot = dir + float2(-dir.y, dir.x) * shear;
    float cloud = fBm(foot * 6.3f + ray * .56f + phase, 4);
    float detail = fBm(foot * 34.f + ray * .73f + altitude * 1.4f, 3);
    float strand = noise(foot * 95.f + ray * .45f + 2.8f * cloud);
    float strength = (.036f + .59f * sq(sq(axis)) + .64f * power(.5f + .5f * facing, 5.f));
    float shaft = (.009f + .22f * sq(cloud)) * (.12f + 2.f * sq(detail)) * (.23f + 1.7f * sq(strand));
    float gas = exp(-altitude * (4.9f - 1.85f * cloud)) * (1.f - smoothstep(1.10f, 1.68f, altitude));
    int family = int(s.paper.z);
    float3 tint = (family == 1 || family == 5) ? float3(.39f, 1.32f, 1.48f)
                  : family == 4                ? float3(.94f, .79f, 1.63f)
                  : family == 3                ? float3(1.68f, .44f, .32f)
                                               : float3(1.48f, .78f, .24f);
    float3 colour = mix(float3(1.35f, .83f, .40f), tint, smoothstep(.02f, .64f, altitude));
    return colour * (.71f + s.paper.w) * strength * shaft * gas * smoothstep(.976f, 1.02f, r);
}
} // namespace atelier
