#include "Potential.h"

fragment half4 weaveSky(Quad q [[stage_in]], constant Scene& s [[buffer(0)]],
                        texture2d<half> sky [[texture(0)]]) {
    using namespace weave;
    int mode = int(s.material.wire.x);
    if (mode == Porcelain)
        return half4(2.76h, 2.45h, 1.98h, 1);
    float2 p = (q.uv - .5f) * .813f + .5f + s.sky.xy;
    float3 dust = float3(sky.sample(linearClamp, p).rgb);
    float3 light = dust * .63f + float3(.00032, .00061, .0034);
    if (mode == LiquidGold)
        light = dot(light, float3(.5, .4, .1)) * float3(.57, .29, .18);
    if (mode == Aurora)
        light = 1.55f * light + float3(0, .002, .004);
    if (mode == Obsidian || mode == Eclipse)
        light *= .42f;
    return half4(half3(light), 1);
}

namespace weave {
struct Grid {
    float4 pos [[position]];
    float2 world;
    float3 filament, bed;
    float2 brushed;
    float4 detail; // reflected light, wave glints, crest, coating opacity
};

inline float2 gradient(float2 p, constant Scene& s) {
    const float e = .0028f * (1.f - .919f * s.insert.w);
    float2 dx = float2(e, 0), dy = float2(0, e);
    return float2(fabric::sample(p + dx, s).z - fabric::sample(p - dx, s).z,
                  fabric::sample(p + dy, s).z - fabric::sample(p - dy, s).z) /
           (2.f * e);
}
inline float3 camera(constant Scene& s) {
    return s.eye.xyz + s.eye.w * float3(s.lens.y * s.lens.z, -s.lens.x * s.lens.z, s.lens.w);
}
// Continuous strips of reflected light. Evaluated on the true normal and
// view vector so glints follow the wells, even as the grid changes slope.
inline float highlight(float3 R, float bend, float facing) {
    float primary = dot(R, float3(.68, .31, .665)) - .48f;
    float secondary = dot(R, float3(-.40, .90, .16)) + .13f;
    float stripe = .29f * exp(-42.f * sq(primary)) + .91f * exp(-440.f * sq(primary));
    float rim = .54f * exp(-185.f * sq(secondary)) + .28f * exp(-25.f * sq(secondary));
    return (stripe + rim) * (.014f + .89f * bend) + .48f * bend * powr(1.f - facing, 3.f);
}
inline float3 silver(int mode) {
    if (mode == Eclipse)
        return float3(.152, .163, .18);
    if (mode == LiquidGold)
        return float3(.33, .137, .031);
    if (mode == Aurora)
        return float3(.074, .226, .34);
    if (mode == Obsidian)
        return float3(.091, .131, .206);
    if (mode == Afterglow)
        return float3(.084, .136, .221);
    return float3(.159, .219, .314);
}
inline float3 aurora(float2 xy, float height, float3 n, float3 R, float time) {
    float phase = xy.x * 1.58f + sin(xy.y * 3.25f - time * .27f) * .8f + height * 2.65f + n.y * .66f;
    float t = .5f + .50f * sin(phase + R.x * .86f + time * .23f);
    float3 c = mix(float3(.413, .056, 1.46), float3(.012, .45, 1.32), smoothstep(.0f, .61f, t));
    c = mix(c, float3(.018, 1.31, .73), smoothstep(.48f, 1.f, t));
    return c;
}
} // namespace weave

vertex weave::Grid weaveVertex(uint v [[vertex_id]], uint row [[instance_id]],
                               constant Scene& s [[buffer(0)]]) {
    using namespace weave;
    const int mode = int(s.material.wire.x);
    float2 xy = float2(fabric::coordinate(v / 2, 0, s), fabric::coordinate(row + (v & 1), 1, s));
    auto sheet = fabric::sample(xy, s);
    float3 p = float3(xy, sheet.z);
    float3 clip = view(p, s);
    float3 N = normalize(float3(-weave::gradient(xy, s), 1.f));
    float3 V = normalize(camera(s) - p);
    float3 R = reflect(-V, N);
    float facing = saturate(abs(dot(N, V)));
    float bend = sqrt(saturate(1.f - N.z * N.z));
    float spec = highlight(R, bend, facing) * s.material.wire.w;
    float fade = exp(-.55f * norm2(xy));
    float far = smoothstep(.48f, 1.65f, clip.z);
    fade *= 1.f - .52f * far;
    float U = potential(xy, s);
    float join = smoothstep(joinLevel() - .68f, joinLevel() + .68f, U);
    float potentialGlow = s.material.response.x * join;
    float3 local = 0, totalColor = 0, reflection = 0;
    float weight = 0, nearby = 0, biggest = 0, ambientOcclusion = 0;
    float3 reflectionBand = 0;
    for (int k = 0; k < 3; k++) {
        float4 anchor = s.contact[k];
        float2 r = xy - anchor.xy;
        float d2 = norm2(r), m = sqrt(anchor.w);
        float bright = m * (1.90f * exp(-d2 * 17.f) + .26f * exp(-d2 * 4.7f));
        float share = anchor.w / (.025f + d2);
        float3 source = s.color[k].rgb;
        local += source * bright;
        nearby += bright;
        totalColor += share * source;
        weight += share;
        biggest = max(biggest, share);
        float3 L = normalize(float3(-r, .075f - sheet.z));
        float glint = saturate(dot(R, L));
        reflection += source * (powr(glint, 28.f) * 1.80f + powr(glint, 4.f) * .23f) * exp(-2.f * d2);
        float2 walk = normalize(float2(s.lens.y, -s.lens.x));
        float lateral = dot(r, s.lens.xy), forward = dot(r, walk);
        float smear = forward + .083f * dot(R, float3(-.21, .58, 0));
        float skew = lateral + .041f * dot(N.xy, s.lens.xy);
        float width = .024f + .062f * abs(smear);
        float wave = .6f + .4f * cos(forward * 66.f + 3.2f * R.z + 3.f * R.x);
        float slit = exp(-sq(skew / width)) * (.44f + .86f * wave) + .25f * exp(-sq(skew / .122f));
        reflectionBand += source * slit * exp(-sq(smear / .74f)) * smoothstep(-.02f, .38f, smear);
        ambientOcclusion += exp(-d2 * 24.f) * m;
    }
    float share = 1.f - biggest / weight;
    float3 source = totalColor / weight;
    float sharedLight = smoothstep(.20f, .56f, share);
    float white = .21f + .25f * sharedLight;
    float3 heat = mix(source, float3(1.15), white);
    float3 wire = silver(mode) * (.9f + .15f * N.y);
    {
        float rim = exp(-sq((N.z - .801f) / .09f));
        float sweep = powr(saturate(.5f + .5f * dot(R, float3(.72, .44, .53))), 5.f);
        float d = dot(N, V);
        spec += s.material.wire.w * .90f * rim * (.12f + 2.9f * sweep);
        spec *= mix(.29f, 1.f, smoothstep(-.4f, .26f, d));
        float light = .54f + .22f * (.5f + .5f * sin(R.z * 4.9f + R.x * 2.7f)) +
                      .32f * powr(saturate(1.f - .40f * norm2(xy)), 3.f);
        wire *= light;
    }
    // Normals of both cylindrical filaments vary along the height field.
    // A grazing softbox is mostly reflected where its half-vector is
    // perpendicular to the local tangent of the respective wire.
    float2 brushed = 0;
    {
        float3 key = normalize(V + normalize(float3(-.38f, .61f, .87f)));
        float3 fill = normalize(V + normalize(float3(.72f, -.24f, .75f)));
        float3 tx = normalize(float3(0, N.z, -N.y));
        float3 ty = normalize(float3(N.z, 0, -N.x));
        float2 e = float2(dot(tx, key), dot(ty, key));
        float2 f = float2(dot(tx, fill), dot(ty, fill));
        float2 grain = exp(-112.f * e * e) + .45f * exp(-218.f * f * f);
        brushed = (.13f + .85f * bend) * grain * fade * s.material.wire.w * s.material.response.w;
        wire *= float3(.86, .96, 1.12);
    }
    float3 bed = 0;
    float opacity = 0.f;
    float3 pearl = float3(.86f, .96f, 1.14f);
    float3 warm = float3(1.75f, .96f, .36f);
    float pulse = sheet.light.x + sheet.light.y;
    float crest = 0;
    float3 scatter = 0;
    for (int i = 0; i < 2; i++) {
        if (s.waves[i].w <= 0)
            continue;
        float reach = distance(xy, s.waves[i].xy) - 1.20f * s.waves[i].z;
        float flash = s.waves[i].w * exp(-sq(reach / .048f));
        crest += flash;
        scatter += flash * s.tints[i].rgb;
    }
    if (mode == Porcelain) {
        float3 ceramic;
        float3 lightDir = normalize(float3(-.72, .39, .57));
        float shade = .58f + .70f * dot(lightDir, N);
        {
            float falloff = exp(-norm2(xy) * .54f);
            ceramic = mix(float3(1.36f, 1.08f, .76f), float3(3.78f, 3.47f, 2.95f), falloff);
            shade *= .72f + .34f * powr(saturate(dot(V, N)), .76f);
        }
        float occlusion = exp(-ambientOcclusion * 1.96f);
        bed = ceramic * max(.10f, shade) * occlusion + spec * float3(.94, .76, .37);
        opacity = 1.f;
        wire = mix(float3(.009, .011, .022), float3(.34, .145, .022), saturate(bend * 1.35f));
        wire += warm * spec * .54f + .185f * source * potentialGlow;
    } else {
        float3 accent = mix(local, float3(nearby), .215f);
        if (mode == Platinum) {
            accent = mix(local, float3(nearby), .30f);
            float3 satin = mix(float3(.64, .83, 1.09), float3(.99, .93, .79), .5f + .5f * R.z);
            wire += satin * (.051f + .32f * spec) * bend;
            bed += satin * .008f * spec;
        } else if (mode == Living || mode == Afterglow) {
            wire *= .72f;
            float shoulder = exp(-sq((U - joinLevel()) / .66f));
            float3 bright = source * float3(1.21, 1.18, 1.16);
            wire += shoulder * (.28f + .84f * sharedLight) * mix(bright, pearl, .32f);
            bed += potentialGlow * bright * (.014f + .052f * sharedLight);
            heat = mix(bright, pearl, .24f * sharedLight);
            accent = mix(local, float3(nearby), .13f);
        }
        if (mode == Eclipse) {
            accent = mix(float3(nearby), local, .13f);
            pearl = float3(1.16, 1.19, 1.24);
            heat = mix(heat, float3(1.15), .86f);
        } else if (mode == LiquidGold) {
            pearl = float3(2.45, 1.63, .60);
            accent = local * .74f;
            float caustic =
                exp(-sq((R.y + .48f * sin(2.f * xy.x + 1.1f * R.x)) / .092f)) * (.11f + .89f * bend);
            wire += warm * (caustic * 1.7f + .09f * spec);
            bed += float3(1.43, .64, .061) * (.061f * caustic + .030f * spec);
            heat = mix(source, warm, .5f);
            bed += float3(.013, .003, .00035) * sq(bend) + spec * warm * .022f;
            bed += .024f * reflection + .066f * reflectionBand;
        } else if (mode == Obsidian) {
            bed = float3(.00027, .00043, .0012) + .013f * spec * pearl + reflection * .11f +
                  .48f * reflectionBand;
            wire += .25f * reflectionBand;
            wire *= .84f;
            bed += .009f * local * sq(bend);
            bed += float3(.004, .006, .010) * sq(1.f - facing);
            opacity = .17f;
            accent = mix(local, float3(nearby), .14f);
        } else if (mode == Aurora) {
            float3 iridescent = aurora(xy, sheet.z, N, R, s.clock.x);
            float x = 1.8f * xy.y + 1.34f * sin(xy.x * 2.4f + .21f * s.clock.x) + .55f * R.y + .52f * bend;
            float curtain = exp(-sq((sin(x * 2.16f)) / .48f));
            wire = iridescent * (.17f + .35f * curtain);
            accent = mix(local, iridescent * nearby, .34f);
            pearl = mix(iridescent, pearl, .39f);
            heat = mix(source, iridescent, .49f);
            bed = iridescent * (.003f + .029f * sq(bend) + .026f * spec + .032f * curtain);
            opacity = .11f;
        }
        wire += accent * .74f + spec * pearl * .81f + reflection * .24f;
        wire += heat * potentialGlow * (.56f + 1.40f * sharedLight);
        bed += heat * potentialGlow * (.007f + .032f * sharedLight);
        wire += pulse * .39f * (pearl + source) + scatter * 1.53f;
        bed += scatter * .024f;
        wire *= fade * s.material.wire.z;
        bed *= fade;
    }
    // A ceramic surface occludes its far side. With transparent wires we
    // retain both sides of the fold.
    return {float4(clip.xy, clip.z - .20f, clip.z), xy, wire, bed, brushed,
            float4(spec, pulse, crest, opacity)};
}

namespace weave {
struct Coverage {
    float strands, major, nodes, glow;
    float2 filament;
};
inline Coverage lines(float2 p, constant Scene& s) {
    float2 q = p / s.shape.z;
    float2 a = dfdx(q), b = dfdy(q);
    float2 slope = max(sqrt(a * a + b * b), .00001f);
    float2 d = abs(fract(q + .5f) - .5f) / slope;
    float2 D = abs(fract(q * .20f + .5f) - .5f) * 5.f / slope;
    float px = s.plate.y / 1080.f;
    float w = .405f * px * s.material.wire.y;
    float sigma = sqrt(w * w + .13f);
    float2 f = exp(-.5f * d * d / (sigma * sigma)) * (w / sigma);
    float2 g = exp(-.5f * D * D / (sigma * sigma * 1.55f)) * (w / sigma);
    float2 glow = exp(-.5f * d * d / (sigma * sigma * 7.f));
    float2 density = slope * w;
    f = mix(f, min(.54f, 2.5066f * density), smoothstep(.09f, .232f, density));
    g = mix(g, min(.54f, .62f * density), smoothstep(.36f, .94f, density));
    f *= 1.f - .84f * smoothstep(.125f, .5f, density);
    g *= 1.f - .93f * smoothstep(.52f, 2.f, density);
    return {f.x + f.y - f.x * f.y, g.x + g.y - g.x * g.y, f.x * f.y, glow.x + glow.y, f};
}
} // namespace weave

fragment half4 weaveFragment(weave::Grid in [[stage_in]], constant Scene& s [[buffer(0)]],
                             texture2d<half> memory [[texture(2)]]) {
    using namespace weave;
    int mode = int(s.material.wire.x);
    Coverage w = lines(in.world, s);
    float spec = in.detail.x, pulse = in.detail.y;
    float glints = w.nodes * (.38f + spec * 1.63f + pulse * 2.9f);
    if (mode == Porcelain) {
        float coverage = saturate(w.strands + .49f * w.major + .12f * w.nodes);
        float gilding = dot(w.filament, in.brushed);
        float3 ink = mix(in.filament, float3(.65, .312, .051) * (1.f + .69f * spec + gilding),
                         saturate(w.major * 1.28f));
        float3 pigment = mix(in.bed, ink, 1.f - powr(max(0.f, 1.f - coverage), 3.8f));
        return half4(half3(pigment + saturate(glints) * float3(.71, .34, .035)), 1);
    }
    float3 light = in.filament;
    if (s.material.response.y > 0.f) {
        float3 h = sampleHistory(memory, in.world);
        float3 imprint = h[0] * s.color[0].rgb + h[1] * s.color[1].rgb + h[2] * s.color[2].rgb;
        light += imprint * s.material.response.y * (1.36f + 1.36f * w.nodes);
    }
    // Resolve a pinpoint glint at a crossing as the crest passes it.
    float3 flash = float3(.87f, .95f, 1.f);
    if (mode == LiquidGold)
        flash = float3(1.62f, 1.07f, .36f);
    float twinkle = in.detail.z * (3.9f * w.nodes + .32f * w.glow * w.glow);
    float3 emission = in.bed + light * (w.strands + .68f * w.major + .021f * w.glow + glints);
    float3 steel =
        mode == LiquidGold ? float3(1.91f, 1.14f, .36f) : mix(float3(.73f, .88f, 1.0f), light, .33f);
    emission += steel * dot(w.filament, in.brushed) * (.77f + .40f * w.major) + twinkle * flash;
    return half4(half3(emission), half(in.detail.w));
}
