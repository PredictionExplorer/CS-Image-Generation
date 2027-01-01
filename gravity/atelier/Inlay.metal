namespace atelier {
// Parallel, wound strands. The offset is measured in cells, line width in
// sensor pixels. As the cell shrinks, fade the braiding before it aliases.
inline float3 twist(constant Scene& s, float2 q, float2 slope, float2 d, float variance, float coverage,
                    float2 main, float3 shine, float glint, float2 cylinder) {
    float2 phase = q.yx * 3.14159265f;
    float2 turn = sin(phase) * float2(.095f, .091f);
    float2 pos = fract(q + .5f) - .5f;
    float2 d0 = (pos - turn) / slope;
    float2 d1 = (pos + turn) / slope;
    float2 resolvable = 1.f - smoothstep(.032f, .105f, slope * sqrt(variance));
    float2 near = exp(-1.46f * d0 * d0 / variance);
    float2 far = exp(-1.46f * d1 * d1 / variance);
    float2 bars = (.69f * near + .36f * far) * coverage * resolvable;
    float2 side = .5f + .5f * cos(phase * .37f + float2(.52f, -.39f) * s.design.filmTime);
    float2 glimmer = bars * (.12f + .77f * side * side + .34f * glint + .53f * cylinder);
    float pin = main.x * main.y;
    float diamond = exp(-.9f * sq((d.x + d.y) * rsqrt(variance) - 2.53f)) * resolvable.x * resolvable.y;
    float weight = saturate(.015f + .225f * glint + .061f * dot(cylinder, float2(1.f)));
    float radiance = glimmer.x + glimmer.y + weight * (.63f * diamond * coverage + .85f * pin);
    return shine * radiance * (.82f + .72f * s.insert.z);
}
inline float3 darkSun(Sun in, constant Scene& s, float3 star, float3 c, float2 dir, float radius, float mu,
                      float w, float bloom, float hair, float chromosphere) {
    using namespace gold;
    float angle = s.optics.z + in.body * 2.399963f + .37f * s.design.filmTime;
    float2 normal = float2(cos(angle), sin(angle));
    float2 reverse = float2(-normal.y, normal.x);
    float bright = power(.5f + .5f * dot(dir, normal), 10.f);
    float curve = power(.5f + .5f * dot(dir, -normal), 4.f);
    float flare = power(.5f + .5f * dot(dir, normal), 95.f);
    float rim = strip(radius - 1.f, 1.f / (.009f + 1.09f / in.radius));
    float arc = strip(radius - .97f, 12.f) * (.26f + 1.12f * bright);
    float seam = (.012f + bright + .14f * curve) * power(1.f - mu, 1.93f);
    float opacity = 1.f - smoothstep(1.f - w, 1.f + w, radius);
    float highlight = strip(dot(in.uv, reverse) - .145f, 8.f) * power(1.f - mu, 3.2f);
    float3 glow = mix(c, float3(2.72f, 1.8f, .63f), .19f);
    float3 body = float3(.000046, .000038, .000076) + star * (.12f * seam + .0031f * highlight);
    float3 carbon = glow * (.109f * seam + .27f * arc * bright + .036f * highlight);
    float3 limb = glow * (.56f * rim + 1.36f * curve * rim + 5.2f * bright * rim + 1.38f * flare * arc);
    float broad = strip(radius - 1.02f, 3.8f) * (.019f + bright * .27f);
    float3 haze = glow * (broad + (.13f + 1.47f * bright) * chromosphere + .44f * hair);
    float3 ember = glow * (.017f + .11f * bright) * exp(-radius * 1.07f);
    return (body + carbon) * opacity + limb + (haze + ember) * (1.f - opacity) * (1.f + .67f * bloom);
}
} // namespace atelier
