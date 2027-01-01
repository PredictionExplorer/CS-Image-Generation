// One continuous surface, lit with two long area lights and the three stars.
// Compute the broad fields in material space. Evaluate the wire cross-section
// and compensate for projected density at film resolution.
namespace gold {
struct Sample {
    float4 position [[position]];
    float2 uv;
    float3 bodyLight, ground, reflection;
    float2 cylinder;
    float4 detail; // glint, wavefront, distance fade, defocus
};
inline float power(float v, float a) {
    return powr(saturate(v), a);
}
inline float strip(float r, float scale) {
    return exp(-sq(r * scale));
}
inline float2 brush(float3 H, float3 tx, float3 ty, float spread) {
    float2 e = float2(dot(H, tx), dot(H, ty)) * spread;
    return exp(-e * e);
}
inline float3 polar(float phase, float3 R, float3 N, float2 p, float time) {
    float shift = time * .12f + phase;
    float q = 1.1f * sin(1.32f * p.x + shift) + 2.21f * p.y - .37f * p.x + .32f * R.x;
    float r = sin(3.84f * p.x + 1.97f * p.y + shift) + .32f * sin(6.1f * p.y + .77f * shift);
    float hue = .5f + .5f * sin(q + .60f * r + phase + N.y * .72f);
    float3 c = mix(float3(.57, .056, 1.64), float3(.008, .33, 1.48), smoothstep(.06f, .52f, hue));
    return mix(c, float3(.007, 1.44, .82), smoothstep(.37f, .93f, hue));
}
} // namespace gold

#include "../atelier/Lighting.metal"
#include "../atelier/Inlay.metal"
#include "../atelier/Leaf.metal"
#include "../atelier/Oblique.metal"
#include "../atelier/Alloy.metal"

fragment half4 goldSky(Quad q [[stage_in]], constant Scene& s [[buffer(0)]],
                       texture2d<half> sky [[texture(0)]]) {
    int mode = int(s.material.wire.x) == weave::Passage ? weave::Director : int(s.material.wire.x);
    float2 p = (q.uv - .5f) * .813f + .5f + s.sky.xy;
    float3 dust = float3(sky.sample(linearClamp, p).rgb);
    float2 xy = (2.f * q.uv - 1.f) * float2(1, -s.plate.y / s.plate.x) - s.pose.xy;
    float slope = dot(xy, float2(-s.pose.w, s.pose.z)) / (s.eye.w * s.plate.z);
    float elevation = slope * s.lens.z - s.lens.w;
    float3 v = mode == weave::AuroraII ? float3(.024, .062, .124) : float3(.094, .042, .009);
    float3 deep = mode == weave::GoldII ? float3(.00055, .00031, .00036) : float3(.00027, .00048, .0015);
    float x = saturate(dust.b * 100.f);
    float3 color;
    {
        float edge = gold::strip(elevation + .027f, 52.f);
        float softness = gold::strip(elevation + .02f, 15.f);
        float window = gold::strip(xy.x + .57f * cos(1.3f * s.optics.z + s.clock.x * .3f), 1.78f);
        float3 tint = mode == weave::GoldII || mode == weave::EclipseGold ? float3(.68, .33, .13)
                                                                          : float3(.14, .56, .80);
        color = deep * .44f + .28f * dust + v * .033f * softness * x;
        color += tint * (.010f * edge + .019f * softness) * (.045f + .96f * window) * (.63f + x);
    }
    if (mode == weave::Celestial || mode == weave::AuroraII || mode == weave::Director) {
        float2 P = float2(xy.x - s.sky.x, xy.y + s.sky.y);
        float m = elevation - .14f - .043f * sin(4.f * P.x + .16f * s.clock.x);
        color += float3(.001, .012, .018) * gold::strip(m, 14.f) * x;
    }
    if (s.material.wire.x == weave::Passage && s.cinema.w > 0.f) {
        // A low, cool band returns over the far horizon in the final descent.
        float angle = xy.x + .29f * sin(s.optics.z);
        float z = angle * 1.94f + s.clock.x * .15f;
        float band = .094f + .058f * sin(1.83f * z) + .036f * sin(4.1f * z + .1f * cos(z));
        float depth = gold::strip(elevation - .052f + .042f * cos(z * 2.6f), 6.9f);
        float spread = gold::strip(elevation - band, 12.f);
        float gleam = (.03f + .97f * gold::strip(sin(z * 7.1f + 3.f * elevation), 1.5f));
        float3 winter =
            mix(float3(.035, .027, .133), float3(.002, .14, .111), .5f + .5f * cos(z * 2.6f - .38f));
        color += winter * (.014f + .143f * spread + .057f * gleam) * depth * s.cinema.w;
    }
    if (s.design.look != atelier::Untreated)
        color = atelier::atmosphere(s, color, xy, elevation);
    if (s.design.look == atelier::Folio) {
        int family = int(s.paper.z);
        float blue = family == 1 || family == 5 ? 1.f : (family == 4 ? .69f : .19f);
        float3 dusk = family == 3 ? float3(.033f, .004f, .017f) : float3(.021f, .007f, .0017f);
        float z = .42f * s.design.filmTime + s.optics.z;
        float band = .072f + .047f * sin(1.87f * xy.x + z) + .035f * sin(5.32f * xy.x - .7f * z);
        float field = gold::strip(elevation - band, 8.3f);
        float3 arcs = gold::polar(s.optics.z, float3(0, 0, 1), float3(0, 1, 0), xy, s.design.filmTime);
        float brume = .32f + .68f * fBm(8.f * xy + z, 3);
        color = color * (.42f + .32f * blue) + field * mix(dusk, .044f * arcs, blue) * brume;
    }
    if (s.design.look == atelier::Tenebrae)
        color *= float3(.052f, .018f, .009f);
    if (s.design.look == atelier::Verdigris)
        color *= float3(.34f, .86f, 1.29f);
    return half4(half3(color * (1.f - s.returnLight.x)), 1);
}

vertex gold::Sample goldVertex(uint v [[vertex_id]], uint row [[instance_id]],
                               constant Scene& s [[buffer(0)]]) {
    using namespace gold;
    const int mode = int(s.material.wire.x) == weave::Passage ? weave::Director : int(s.material.wire.x);
    const bool polarView = mode == weave::AuroraII,
               celestial = mode == weave::Celestial || mode == weave::Director;
    float2 xy = {fabric::coordinate(v / 2, 0, s), fabric::coordinate(row + (v & 1), 1, s)};
    auto sheet = fabric::sample(xy, s);
    float3 p = float3(xy, sheet.z);
    float3 position = view(p, s);
    float3 N = normalize(float3(-weave::gradient(xy, s), 1));
    float3 V = normalize(weave::camera(s) - p), R = reflect(-V, N);
    float bend = length(N.xy), facing = dot(V, N);
    float side = smoothstep(-.18f, .18f, facing);
    float phase = s.optics.z, t = s.clock.x;
    float3 lamp = normalize(float3(cos(phase) * .84f, sin(phase) * .84f, 1.f));
    float3 box = normalize(float3(-.57f, .42f, .83f));
    float3 tx = normalize(float3(0, N.z, -N.y)), ty = normalize(float3(N.z, 0, -N.x));
    float2 bars = brush(normalize(lamp + V), tx, ty, 10.f) + .56f * brush(normalize(box + V), tx, ty, 16.f);
    float3 tone = polar(phase, R, N, xy, t);
    float lampAngle = dot(lamp, R) - .49f;
    float key = .42f * strip(lampAngle, 6.f) + 1.28f * strip(lampAngle, 26.f);
    float gleam = strip(dot(box, R) - .55f, 16.f);
    float grazing = power(1.f - abs(facing), 4.6f);
    float gloss = (.53f * key + .65f * gleam + .71f * grazing) * bend;
    float crest = 0;
    for (int j = 0; j < 2; j++) {
        float x = distance(xy, s.waves[j].xy) - s.waves[j].z * 1.20f;
        crest += strip(x, 27.f) * s.waves[j].w;
    }
    float U = weave::potential(xy, s);
    float f = smoothstep(weave::joinLevel() - .70f, weave::joinLevel() + .70f, U);
    float3 total = 0, light = 0, reflected = 0;
    float sum = 0, dominant = 0;
    for (int j = 0; j < 3; j++) {
        float2 q = xy - s.contact[j].xy;
        float d2 = norm2(q);
        float m = s.contact[j].w;
        float3 c = s.color[j].rgb;
        float w = m / (.022f + d2);
        total += w * c;
        sum += w;
        dominant = max(dominant, w);
        float aura = exp(-d2 * 7.1f);
        light += sqrt(m) * c * (.28f * aura + 1.88f * exp(-d2 * 31.f));
        float3 L = normalize(float3(-q, .089f - sheet.z));
        float mark = dot(L, R);
        float flare = power(mark, 29.f) + .13f * power(mark, 4.f);
        float3 H = L + V;
        float2 b = brush(H * rsqrt(max(dot(H, H), 1.e-8f)), tx, ty, 14.f);
        bars += aura * .87f * b;
        reflected += c * flare * aura;
    }
    float3 source = total / sum;
    float balance = smoothstep(.17f, .62f, 1.f - dominant / sum);
    float saddle = balance * f * s.material.response.x;
    float shimmer = 1.f + .52f * s.cinema.z + 1.24f * s.optics.w;
    float blaze = shimmer * saddle;
    float fall =
        exp(-norm2(xy) * (.57f + .18f * s.cinema.y)) * (.98f - .71f * smoothstep(1.11f, 2.53f, position.z));
    const float3 white = mode == weave::EclipseGold ? float3(2.32, 1.83, 1.19)
                         : polarView                ? mix(tone, float3(1), .51f)
                                                    : float3(1.81, 1.16, .46);
    float rim = strip(N.z - .76f, 10.f) * (.078f + .83f * power(dot(N, box), 5.f));
    float3 filaments, bed, shine;
    float directional =
        (.08f + .92f * bend) * (.92f * strip(R.z - .32f + .22f * sin(1.24f * xy.x + phase), 5.1f) +
                                1.37f * strip(N.z - .775f, 12.2f));
    directional += .71f * bend * power(dot(R, normalize(lamp + box)), 12.f);
    {
        float streak = strip(dot(R, normalize(float3(-.63, .84, .26))) - .34f, 15.f);
        float bendBand = strip(N.z - .71f, 7.9f);
        float incidence = .29f + .71f * power(1.f - abs(facing), 2.9f);
        float mixColor = polarView ? .70f : .32f;
        float3 bright = mix(float3(1.80, 1.18, .42), polarView ? tone : white, mixColor);
        float3 quiet = polarView ? tone * .095f : float3(.151, .052, .007);
        if (mode == weave::EclipseGold)
            quiet = float3(.155f, .068f, .014f);
        float3 vein = white * (.44f * gloss + .69f * rim + .92f * streak * bend + .46f * bendBand);
        float3 near =
            mix(quiet, quiet * 2.05f, saturate(.26f * strip(R.z - .32f, 5.1f) + .48f * bend + .11f * U));
        float3 shroud = polarView ? mix(source, tone, .50f) : mix(source, white, .13f);
        filaments =
            (near + light * .45f + vein + reflected * .93f + shroud * blaze * .71f) * (.46f + .54f * side);
        bed = reflected * .066f + bright * (.008f * streak * incidence + .002f * gloss) +
              shroud * .008f * blaze;
        float cold = strip(sin(.42f * phase + xy.x * 1.22f + 1.85f * xy.y + .34f * t + .88f * bend), 3.7f);
        float glow =
            .004f * bend + .014f * bendBand + .008f * gloss + .011f * rim + .016f * cold + .046f * blaze;
        if (celestial) {
            float hot = power((U - 3.55f) / 3.54f, .94f);
            float3 peacock = mix(tone, float3(.014, .65f, 1.04f), .21f);
            bed += peacock * glow * (.16f + .85f * hot) * (mode == weave::Director ? 1.12f : 1.34f);
            filaments += .17f * peacock * bend;
        } else if (polarView) {
            float baseGlow = strip(sin(.43f * phase + 1.55f * xy.y + sin(1.9f * xy.x + .24f * t)), 4.f);
            bed += tone * (glow * .99f + .010f * baseGlow);
            filaments += tone * (.155f + .27f * cold);
        }
        float where = strip(R.x + R.z * .48f + .05f, 8.5f);
        fall *= exp(-.15f * norm2(xy));
        if (mode == weave::EclipseGold)
            filaments *= .87f;
        if (mode == weave::GoldII || polarView) {
            filaments += bright * .55f * where * incidence;
            bed += bright * .006f * bendBand;
        }
        {
            float band = strip(
                sin(1.67f * xy.y + .87f * xy.x + N.x * .51f + 1.21f * sin(2.21f * xy.x + phase) + .27f * t),
                3.3f);
            float theatre = mode == weave::Celestial ? 1.68f : mode == weave::Director ? 1.18f : 1.21f;
            if (celestial) {
                float3 sapphire = float3(.045f, .068f, 1.31f);
                float3 green = float3(.009f, .85f, .68f);
                float3 hue = mix(sapphire, green, .5f + .5f * sin(xy.y * 2.f + .15f * t + phase + R.y));
                float amt = f * .42f + .33f * bend + blaze * .36f;
                float strength = theatre * (.068f * amt + .007f) * (.38f + .56f * band);
                bed += hue * strength;
                filaments = mix(filaments, filaments * float3(.81f, .96f, 1.23f), .7f * bend);
            } else if (polarView) {
                bed += theatre * tone * (.008f + .016f * bend) * band;
                filaments += theatre * tone * .07f * strip(2.f * N.x + N.y - .38f, 4.8f);
            } else if (mode == weave::GoldII) {
                filaments += theatre * float3(1.f, .44f, .039f) * (.15f + .44f * rim) * bend;
                filaments *= float3(1.03, .91, .76);
                bed +=
                    float3(.015, .006, .00025) * theatre * strip(sin(.82f + R.x + .41f * xy.x), 6.f) * bend;
            }
        }
        shine = bright;
    }
    float sharp = abs(1.f / max(.1f, position.z) - s.optics.x);
    float blur =
        s.optics.y * mix(smoothstep(.085f, .95f, sharp), smoothstep(.009f, .33f, sharp), s.insert.z);
    float2 spec = bars * (.071f + 1.14f * bend) * s.material.wire.w * .87f;
    float glint = (rim + gloss + crest * 1.67f + blaze * .35f + directional) * s.material.response.w;
    spec *= 2.10f;
    glint *= 2.52f;
    blur *= .61f;
    if (s.design.look != atelier::Untreated)
        atelier::illuminate(s, p, N, R, facing, f, balance, source, reflected, filaments, bed, shine, spec,
                            glint, fall);
    if (s.design.look == atelier::Chiaroscuro)
        atelier::oblique(s, p, N, R, facing, reflected, filaments, bed, shine, spec, glint, fall);
    if (atelier::vesper(s.design.look)) {
        float3 base = bed, wire = filaments, metal = shine;
        float sparkle = glint, attenuation = fall;
        float2 sensitivity = spec;
        atelier::oblique(s, p, N, R, facing, reflected, filaments, bed, shine, spec, glint, fall);
        float weight = .55f + .19f * s.insert.z;
        filaments = mix(wire, filaments, weight);
        bed = mix(base, bed, weight);
        shine = mix(metal, shine, weight);
        spec = mix(sensitivity, spec, weight);
        glint = mix(sparkle, glint, weight);
        fall = mix(attenuation, fall, weight);
        // The path of the light through the shot is set by the actual
        // fraction of copper hidden by the moving silhouette.
        float eclipse = s.transit.x;
        float cold = s.transit.w;
        fall *= 1.f - .84f * eclipse;
        bed = mix(bed, bed * float3(.34f, .69f, 1.87f), cold);
        shine = mix(shine, float3(.65f, 1.2f, 1.68f), .68f * eclipse);
        filaments *= mix(float3(1), float3(.78f, .86f, 1.49f), cold);
        if (s.design.look == atelier::Folio) {
            int family = int(s.paper.z);
            if (family == 1 || family == 5) {
                float3 plain = bed;
                atelier::alloy(s, p, N, R, facing, filaments, bed, shine, spec, glint, fall);
                bed = mix(plain, bed, .29f + .49f * s.paper.y);
            } else if (family == 4) {
                bed *= float3(.58f, .69f, 1.36f);
                filaments *= float3(1.013f, .926f, 1.147f);
            } else if (family == 2) {
                bed *= .22f;
                filaments *= float3(1.11f, .94f, .73f);
                shine *= float3(1.13f, .91f, .69f);
            } else if (family == 3) {
                bed *= float3(.88f, .38f, .86f);
                filaments *= float3(1.21f, .92f, .88f);
            }
        } else if (s.design.look != atelier::Vesper)
            atelier::alloy(s, p, N, R, facing, filaments, bed, shine, spec, glint, fall);
    }
    if (s.design.look == atelier::Folio) {
        // Only real sheet normals can catch this strip of light. A warm
        // key skims the folds while cool reflections stay in the valleys.
        float angle = .32f * s.design.filmTime + phase;
        float2 axis = float2(cos(angle), sin(angle));
        float crestLine = dot(R.xy, axis) + .41f * R.z;
        float softbox = strip(crestLine - .31f, 4.1f);
        float lip = strip(crestLine - .33f, 19.f);
        float silk = power(1.f - abs(facing), 2.35f) * (.14f + bend);
        float3 foil = mix(float3(1.67f, .73f, .115f), float3(2.18f, 1.81f, .93f), lip);
        float skimming = (.19f * softbox + .67f * lip) * bend + .21f * silk;
        float temper = 1.f - .80f * s.transit.x;
        filaments = filaments * float3(1.04f, .96f, .81f) + temper * foil * skimming;
        shine = mix(shine, foil, .16f + .37f * lip);
        glint += temper * skimming * .63f;
        bed += foil * temper * skimming * .0049f;
        if (s.horizon.y > 0.f) {
            // The key only reflects where there is actually wire. It
            // follows the silhouette of each fold and fades into the sky.
            float coordinate = position.x / max(.02f, position.z);
            float arc = coordinate - s.horizon.z + .116f * N.x + .081f * R.z;
            float taper = strip(arc, 3.72f);
            float lean = strip(arc, 17.f);
            float skim = .23f + .66f * bend + .48f * power(1.f - abs(facing), 3.2f);
            float light = (.72f * taper + 1.16f * lean) * s.horizon.w * skim;
            float3 flame = float3(2.23f, 1.19f, .32f);
            float3 backing = mix(foil, flame, .65f);
            float slope = dot(R.xy, s.lens.xy) + .38f * R.z;
            float dip = strip(slope - 1.58f * s.horizon.z, 7.2f);
            light += dip * (.49f + 2.67f * bend) * s.horizon.w;
            light *= s.horizon.x;
            shine = mix(shine, backing, .49f * s.horizon.y);
            filaments += 1.28f * light * backing;
            glint += 1.61f * light;
            spec += float2(.25f, .41f) * light;
            bed += .009f * light * backing;
        }
    }
    if (s.design.look == atelier::Relief || s.design.look == atelier::Reverie) {
        float3 base = bed, threads = filaments, key = shine;
        float2 hi = spec;
        float points = glint;
        atelier::leaf(s, p, N, R, facing, reflected, filaments, bed, shine, spec, glint);
        if (s.design.look == atelier::Reverie) {
            float amount = .25f + .12f * s.design.focus;
            bed = mix(base, bed, amount);
            filaments = mix(threads, filaments, amount);
            shine = mix(key, shine, amount);
            spec = mix(hi, spec, amount);
            glint = mix(points, glint, amount);
        }
    }
    return {float4(position.xy, position.z - .01f, position.z),
            xy,
            filaments * s.material.wire.z,
            bed,
            shine,
            spec,
            float4(glint, crest, fall, blur)};
}

inline half4 wireDetail(gold::Sample srf, constant Scene& s, texture2d<half> memory, float division) {
    using namespace gold;
    float2 q = (srf.uv - s.insert.xy) / s.shape.z * division;
    float2 dx = dfdx(q), dy = dfdy(q), slope = max(sqrt(dx * dx + dy * dy), .00001f);
    float2 d = abs(fract(q + .5f) - .5f) / slope, majorDist = 5.f * abs(fract(q * .2f + .5f) - .5f) / slope;
    float px = s.plate.y / 1080.f, w = .41f * s.material.wire.y * px;
    float sigma2 = w * w + .13f + sq(px * srf.detail.w);
    float aa = w * rsqrt(sigma2);
    float2 line = exp(-.5f * d * d / sigma2) * aa;
    float2 major = exp(-.36f * majorDist * majorDist / sigma2) * aa;
    float2 haze = exp(-.057f * d * d / sigma2) * aa;
    float2 density = slope * sqrt(sigma2);
    line = mix(line, min(.47f, 2.5066f * density) * aa, smoothstep(.10f, .241f, density));
    line *= 1.f - .94f * smoothstep(.14f, .52f, density);
    major *= 1.f - smoothstep(.45f, 1.25f, density);
    float node = line.x * line.y;
    float filament = line.x + line.y - .74f * node;
    float halo = haze.x + haze.y;
    float3 mat = srf.bodyLight;
    float3 trace = weave::sampleHistory(memory, srf.uv);
    float3 trail = trace.x * s.color[0].xyz + trace.y * s.color[1].xyz + trace.z * s.color[2].xyz;
    mat += trail * s.material.response.y * (1.f + node * .78f);
    float3 lit = mat * (filament + .47f * (major.x + major.y) + .021f * halo);
    lit += srf.reflection * dot(line, srf.cylinder);
    lit += srf.reflection * srf.detail.x * (node * 1.82f + .026f * sq(halo));
    lit += srf.reflection * srf.detail.y * (1.84f * filament + .16f * sq(halo));
    {
        float2 micro = exp(-1.9f * d * d / sigma2) * aa;
        float2 spark = exp(-.135f * d * d / sigma2) * aa;
        float glints = srf.detail.x;
        lit += srf.reflection * (.32f * dot(micro, srf.cylinder) + .31f * glints * spark.x * spark.y);
    }
    {
        float2 x = exp(-.7f * d * d / sigma2) * aa;
        float2 y = exp(-.052f * d * d / sigma2) * aa;
        float needles = powr(saturate(.26f * srf.detail.x), 2.8f);
        lit += srf.reflection * needles * (.58f * dot(x, y.yx) + 1.74f * node);
    }
    float pulse = srf.detail.y;
    float3 wave = mix(float3(1.62f, .96f, .29f), srf.reflection, .56f);
    if (s.material.wire.x == weave::AuroraII)
        wave = float3(.41f, 1.26f, 1.57f);
    lit += wave * pulse * (3.38f * filament + 3.5f * node + .026f);
    if (s.design.look == atelier::Filigree || atelier::selective(s.design.look)) {
        float flash = saturate(.15f * srf.detail.x + .42f * (srf.cylinder.x + srf.cylinder.y));
        float weave = s.design.look == atelier::Filigree
                          ? 1.f
                          : mix(.054f + .49f * flash, .11f + .74f * flash, s.insert.z);
        if (s.design.look == atelier::Nocturne)
            weave *= .53f;
        lit += weave *
               atelier::twist(s, q, slope, d, sigma2, aa, line, srf.reflection, srf.detail.x, srf.cylinder);
    }
    if (s.engraving.z > 0.f) {
        lit *= 1.f - .960f * s.engraving.z;
        srf.ground *= 1.f - .916f * s.engraving.z;
    }
    if (s.returnLight.x > 0.f) {
        float curtain = sq(1.f - s.returnLight.x);
        lit *= curtain;
        srf.ground *= curtain;
    }
    if (s.insert.z == 0.f) {
        float3 bed = s.material.wire.x == weave::Passage ? srf.ground * .91f : srf.ground;
        return half4(half3((lit + bed) * srf.detail.z), 0);
    }
    // Between the principal strands, a finer set of wires resolves
    // in close shots. Suppress it as the spacing falls below a pixel.
    float2 bars = abs(fract(q * 3.f + .5f) - .5f) / (slope * 3.f);
    float2 strands = exp(-1.62f * bars * bars / sigma2) * aa;
    strands *= 1.f - smoothstep(.028f, .069f, density);
    float backing = strands.x + strands.y;
    float pinpoint = strands.x * strands.y;
    float3 inlay = mix(float3(.57f, .22f, .03f), srf.reflection, .39f);
    float depth = smoothstep(.015f, .28f, aa);
    float specular = .31f * filament + .69f * srf.detail.x;
    float3 etch = inlay * (.092f * backing + pinpoint * (.22f + .49f * specular));
    float3 enlarged = lit * (.65f + .13f * srf.detail.x) + etch * depth;
    enlarged += srf.ground * float3(.14f, .23f, .54f);
    return half4(
        half3(mix(lit + srf.ground * .91f, enlarged, s.insert.z) * srf.detail.z * (1.f - s.returnLight.x)),
        0);
}
fragment half4 goldMesh(gold::Sample srf [[stage_in]], constant Scene& s [[buffer(0)]],
                        texture2d<half> memory [[texture(2)]]) {
    if (s.insert.w <= 0.f)
        return wireDetail(srf, s, memory, 1.f);
    float zoom = clamp(log2(max(1.f, s.plate.z / 4.f)), 0.f, 5.f);
    float coarse = exp2(floor(zoom));
    float weight = smoothstep(.09f, .91f, fract(zoom));
    // Let the closest bend fall into shadow to keep the two rims clear.
    srf.bodyLight *= 1.f - .49f * s.insert.w;
    srf.reflection *= 1.f - .46f * s.insert.w;
    srf.ground *= 1.f - .38f * s.insert.w;
    // Nested wire sets preserve the locations of larger threads.
    return mix(wireDetail(srf, s, memory, coarse), wireDetail(srf, s, memory, 2.f * coarse), half(weight));
}
fragment half4 goldTrails(Quad q [[stage_in]], constant Scene& s [[buffer(0)]],
                          texture2d<half, access::read> optical [[texture(1)]],
                          texture2d<half> veil0 [[texture(3)]],
                          texture2d<half> veil1 [[texture(4)]],
                          texture2d<half> veil2 [[texture(5)]],
                          texture2d<half> veil3 [[texture(6)]],
                          texture2d<half> veil4 [[texture(7)]],
                          texture2d<half> veil5 [[texture(8)]],
                          texture2d<half> veil6 [[texture(9)]],
                          texture2d<half> veil7 [[texture(10)]]) {
    half4 exposure = optical.read(uint2(q.pos.xy));
    float3 h = float3(exposure.rgb);
    float3 light = h[0] * s.color[0].xyz + h[1] * s.color[1].xyz + h[2] * s.color[2].xyz;
    if (s.design.look == atelier::Folio) {
        // Keep historical strands in the colour of their own star even
        // when the lens has cast the three roles in a different order.
        float3 white = float3(1.0f, .79f, .51f) * (h.x + h.y + h.z);
        light += .074f * white * s.engraving.z;
        if (s.brush.x > 0.f) {
            float spec = float(exposure.w);
            light = light * .94f + float3(2.04f, 1.64f, 1.13f) * spec;
        }
        if (s.engraving.y >= 3.f) {
            float3 leaf = float3(1.84f, .88f, .15f) * (h.x + h.y + h.z);
            float amount = s.engraving.y == 3.f ? .69f : .26f;
            light = mix(light, leaf, amount) + .39f * white * saturate(h.x + h.y + h.z);
        }
    } else if (s.design.look == atelier::Quill || s.design.look == atelier::Gilt ||
               s.design.look == atelier::Reverie || s.design.look == atelier::Palimpsest ||
               atelier::vesper(s.design.look)) {
        float3 alloy = h.x * float3(2.12f, .56f, .092f) + h.y * float3(1.77f, 1.42f, .89f) +
                       h.z * float3(2.32f, 1.16f, .143f);
        light = mix(light, alloy,
                    s.design.look == atelier::Quill ? .36f + .58f * s.engraving.z : .87f * s.engraving.z);
    }
    float strength = saturate(h.x + h.y + h.z);
    float3 radiant = light * (1.f + .44f * strength);
    if (s.brush.x > 0.f) {
        // Ease the brightest crossings before bloom. The three channels
        // share one gain, preserving hue. Silver reaches the shoulder first.
        float brightest = max(radiant.x, max(radiant.y, radiant.z));
        float grey = min(radiant.x, min(radiant.y, radiant.z)) / max(.001f, brightest);
        float compression = .061f + .56f * smoothstep(.23f, .87f, grey);
        float headroom = max(0.f, brightest - 1.02f);
        float preserve = headroom / (1.f + compression * headroom);
        radiant *= 1.f - (headroom - preserve) / max(.001f, brightest);
    }
    if (s.movement.w > 0.f && (s.movement.y > 0.f || s.movement.z > 0.f)) {
        float2 uv = q.pos.xy / s.plate.xy;
        float3 t0 = float3(veil0.sample(linearClamp, uv).rgb);
        float3 t1 = float3(veil1.sample(linearClamp, uv).rgb);
        float3 t2 = float3(veil2.sample(linearClamp, uv).rgb);
        float3 t3 = float3(veil3.sample(linearClamp, uv).rgb);
        float3 t4 = float3(veil4.sample(linearClamp, uv).rgb);
        float3 t5 = float3(veil5.sample(linearClamp, uv).rgb);
        float3 t6 = float3(veil6.sample(linearClamp, uv).rgb);
        float3 t7 = float3(veil7.sample(linearClamp, uv).rgb);
        // A pair of soft lobes. Interpolate between octaves in sensor
        // space so a hair has the same halo in a print and in a film.
        float shift = log2(max(1.f,s.plate.x/1296.f));
        float3 narrow = mix(mix(mix(t0, t1, saturate(shift)), t2, saturate(shift-1.f)),t3,saturate(shift-2.f));
        float3 middle = mix(mix(mix(t2, t3, saturate(shift)), t4, saturate(shift-1.f)),t5,saturate(shift-2.f));
        float3 wide = mix(mix(mix(t4, t5, saturate(shift)), t6, saturate(shift-1.f)),t7,saturate(shift-2.f));
        float3 field = (.64f*narrow+.47f*middle)*s.movement.y + (.51f*middle+.97f*wide)*s.movement.z;
        float3 colour = field[0]*s.color[0].xyz+field[1]*s.color[1].xyz+field[2]*s.color[2].xyz;
        float high = max(colour.x,max(colour.y,colour.z));
        float achromatic = min(colour.x,min(colour.y,colour.z))/max(.0001f,high);
        float3 pigment = colour/max(.0001f,high);
        pigment = pigment*(.35f+.65f*pigment);
        float dissipate = (1.f-.63f*strength)*(1.f-.43f*achromatic);
        radiant += pigment*dissipate*(high/(1.f+1.04f*high));
    }
    return half4(half3(radiant), half(.65f * strength));
}

inline half3 goldBloom(half3 a, half3 b, half3 c, half3 d, half3 e, half3 f, half3 g, half3 h, float size) {
    half t = half(saturate(log2(size / 1080.f)));
    half k = half(saturate(log2(size / 2160.f)));
    return mix(mix(.035h * a + .035h * b + .041h * c + .046h * d + .05h * e + .06h * f,
                   .035h * b + .035h * c + .041h * d + .046h * e + .05h * f + .06h * g, t),
               .035h * c + .035h * d + .041h * e + .046h * f + .05h * g + .06h * h, k);
}
