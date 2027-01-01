// Retain the dark silhouette through the bloom pass. Use the same camera
// and marker radius as the star vertex shader, including the contact offset.
inline float eclipseTransmission(float2 uv, constant Scene& s) {
    float fade = 1.f;
    float2 p = (uv - .5f) * float2(2.f, -2.f * s.plate.y / s.plate.x);
    const bool miniature = s.design.look == atelier::Orrery;
    for (int i = miniature ? 2 : 0; i < 3; i++) {
        float4 body = s.contact[i];
        float radius = miniature ? s.knots[i].z * s.plate.z
                                 : radiusOf(body.w) * s.light.z * mix(s.plate.z, .92f, .45f);
        body.z += radius / s.plate.z;
        float3 clip = view(body.xyz, s);
        float2 centre = clip.xy * float2(1, s.plate.y / s.plate.x);
        float r = length(clip.z * p - centre) / radius;
        fade *= .004f + .996f * smoothstep(.60f, 1.025f, r);
    }
    return fade;
}

// Stellar markers are shaded independently of the surface. They remain
// centred on the same samples and have the same footprint as Triangle.
namespace weave {
inline float granular(float2 p, float mu, float t) {
    float2 uv = p * 2.46f + float2(.24f * t, 3.8f * t);
    float a = fBm(uv * 1.64f + mu * .85f, 5);
    float2 warp = float2(a - .5f, fBm(uv * 3.3f + 71.f, 3) - .5f);
    float b = fBm(uv * 15.52f + warp * 3.40f + mu * .80f, 3);
    return .54f * (a - .46f) + .51f * (b - .44f);
}
inline float flames(float2 n, float h, float t) {
    float2 p = n * (9.5f + h * .85f) + float2(.5f * t, .69f * t) - h * .58f;
    float a = fBm(p, 4);
    float j = noise(n * 92.f + 2.25f * a + t);
    return saturate(a + .34f * (j - .50f));
}
inline float3 bodyColor(uint i, int mode, float3 tint) {
    if (mode == LiquidGold)
        return mix(tint, float3(2.30, 1.40, .49), .31f);
    return tint * 1.18f + float3(.042, .063, .075);
}
} // namespace weave
fragment half4 weaveStar(Sun in [[stage_in]], constant Scene& s [[buffer(0)]]) {
    using namespace weave;
    int mode = int(s.material.wire.x);
    float2 p = in.uv;
    float r = length(p), h = max(r - 1.f, 0.f), t = .30f * s.clock.x + float(in.body) * 14.27f;
    float2 n = p / max(.00001f, r);
    float mu = sqrt(saturate(1.f - r * r)), w = .014f + .85f / in.radius;
    float alpha = 1.f - smoothstep(1.f - w, 1.f + w, r);
    float3 tint = s.color[in.body].rgb;
    float3 rgb = 0;
    float active = s.encounter[in.body];
    if (mode == Porcelain) {
        float3 normal = float3(p.x, p.y, mu);
        float shade = saturate(dot(normal, normalize(float3(-.53, .56, .60))));
        float shine = powr(saturate(dot(normal, normalize(float3(-.35, .42, .84)))), 89.f);
        float horizon = smoothstep(.16f, .45f, normal.y);
        float edgeLight = powr(saturate(dot(normal, normalize(float3(.48, .56, .63)))), 14.f);
        float glaze = powr(saturate(dot(normal, normalize(float3(.62, -.65, .45)))), 8.f);
        float edge = exp(-sq((r - .955f) * 24.f));
        float caustic = exp(-sq((mu - .41f) * 8.1f)) * saturate(.5f + .5f * dot(n, float2(.63, -.75)));
        float3 enamel = in.body == 0   ? float3(.43, .037, .013)
                        : in.body == 1 ? float3(.006, .056, .127)
                                       : float3(.62, .25, .032);
        float grain = granular(p, mu, .014f * t);
        rgb = enamel * (.17f + 1.23f * shade + glaze * 2.64f) * (.99f + .50f * grain);
        rgb += float3(1, .90, .77) *
               (shine * 3.8f + .030f * shade + .45f * caustic + .061f * horizon + .22f * edgeLight);
        rgb = mix(rgb, float3(1.46, .76, .21) * (.35f + shade + caustic), edge);
        return half4(half3(rgb * alpha), half(alpha));
    }
    float rays = r < 2.8f ? flames(n, h, t) : .36f;
    float3 base = bodyColor(in.body, mode, tint);
    float corona = (.135f + 1.75f * powr(rays, 3.5f)) * exp(-h * (9.4f - 4.1f * rays));
    float halo = .108f * exp(-.46f * r * r) + .005f * exp(-.124f * r * r);
    float k = 1.f + .26f * active;
    if (mode == Eclipse) {
        float rim = exp(-sq((r - 1.f) / (.027f + 1.4f / in.radius)));
        float v = .5f + .5f * dot(n, normalize(float2(cos(t * .54f), sin(t * .54f))));
        float flare = powr(saturate(v), 33.f);
        float inner = smoothstep(.45f, 1.f, r);
        float3 core = float3(.00018, .00026, .00052) + .003f * inner * inner * tint;
        rgb = core * alpha + base * (1.f - alpha) * k * (corona * (1.21f + flare * 1.65f) + halo);
        rgb += (base + float3(.25, .24, .2)) * rim * k * (1.f + .77f * rays + 2.f * flare);
        rgb += base * .44f * flare * exp(-sq((r - 1.f) * 9.f));
    } else if (mode == Obsidian) {
        float3 normal = float3(p, mu);
        float3 reflected = reflect(float3(0, 0, -1), normal);

        // The key and the lower reflection curve around a polished sphere.
        float reflection = exp(-sq((reflected.y + .25f * reflected.x - .79f) * 8.7f));
        reflection *= smoothstep(-.07f, .57f, reflected.z) * smoothstep(-.46f, .42f, -reflected.x);
        float hot = powr(saturate(dot(normal, normalize(float3(-.36, .45, .82)))), 180.f);
        float low = powr(saturate(dot(normal, normalize(float3(.57, -.44, .42)))), 9.f);
        float limb = powr(1.f - mu, 1.6f);
        float crux = exp(-sq((mu - .54f) * 6.2f));
        float stripe = smoothstep(.26f, .76f, reflected.y + .24f * reflected.x);
        float2 model = reflected.xy / max(.45f, reflected.z + 1.41f);
        float2 rot = float2(dot(s.lens.xy, model), dot(s.lens.xy, float2(-model.y, model.x)));
        float2 line = abs(fract(rot * 5.5f + .5f) - .5f);
        float wires = exp(-sq(min(line.x, line.y) * 20.f)) * smoothstep(.08f, .73f, -p.y);
        rgb = tint * (.005f + .58f * limb + 1.97f * low + .21f * crux);
        rgb += float3(.86, .93, 1.08) * (.85f * reflection + .068f * stripe + 4.9f * hot + .155f * wires);
        rgb = rgb * alpha + base * k * ((1.f - alpha) * (.28f * corona) + halo * .29f);
    } else {
        if (alpha > 0) {
            float heat = granular(p, mu, .056f * t);
            float brightness = max(.15f, 1.f + 2.04f * heat);
            float3 center = mix(base, float3(2.3, 2.12, 1.92), .14f);
            rgb =
                alpha * brightness *
                (base * (.18f + .51f * mu) + center * (.29f * mu) + float3(.70, .63, .54) * powr(mu, 2.9f));
            rgb += tint * (.10f + .17f * rays) * exp(-sq((r - 1.f) * 20.f));
        }
        rgb += base * k * ((1.f - alpha) * corona + halo);
    }
    float flare = exp(-sq(p.y * 10.5f)) * exp(-abs(p.x) * .60f);
    rgb += base * flare * (.033f + .069f * active) * (1.f - alpha) * (1.f - smoothstep(5.f, 6.3f, r));
    return half4(half3(rgb), half(alpha));
}
