// The visible surface is a hemisphere in the transported triangle's frame.
// The centres, screen-space discs, depth order and contact points still come
// from the original star vertex pass. Radiance is premultiplied and linear.
namespace solar {
inline float3 cameraToSheet(float3 n, constant Scene& s) {
    float x = dot(n.xy, s.pose.zw);
    float y = dot(n.xy, float2(-s.pose.w, s.pose.z));
    float depth = y * s.lens.w - n.z * s.lens.z;
    return float3(x * s.lens.x - depth * s.lens.y, x * s.lens.y + depth * s.lens.x,
                  y * s.lens.z + n.z * s.lens.w);
}

// A latitude-preserving spin and two localized eddies. Work in 3D across
// the poles and the meridian so detail never crosses a texture seam.
inline float3 whirl(float3 n, float3 pole, float strength, float size) {
    float z = dot(n, pole);
    float angle = strength * exp((z - 1.f) / size);
    return pole * z + (n - pole * z) * cos(angle) + cross(pole, n) * sin(angle);
}
struct Weather {
    float band;
    float stream;
    float boundary;
    float granules;
    float filament;
    float cell;
    float jet;
};
inline Weather structureOnStar(float3 n, float seed, float seconds, float pixels, float mu) {
    using namespace gold;
    float3 a = normalize(float3(sin(seed), .41f * cos(seed * 1.25f), cos(seed)));
    float3 b = normalize(float3(sin(seed + 2.41f), -.51f, cos(seed + 2.41f)));
    float t = seconds * .147f;
    float3 v = spin(n, .43f * n.y + .35f * sin(5.1f * n.y + seed) + .084f * t);
    v = whirl(v, a, 3.29f + .16f * sin(t), .078f);
    v = whirl(v, b, -3.76f + .21f * cos(t), .057f);
    float3 q = v * 2.42f + float3(seed * .82f, seed * .23f, seed * .17f);
    float3 wind =
        float3(turbulence(q + .13f * t, 4), turbulence(q.yzx + 14.2f, 4), turbulence(q.zxy - 8.33f, 4));
    float3 drift = cross(v, wind);
    float3 f = v + .28f * drift;
    float veil = turbulence(4.7f * f + wind + .12f * t, 4);
    float eddy = turbulence(13.2f * f + wind * 1.27f + .48f * veil + .16f * t, 4);
    float3 w = f + .032f * eddy + .069f * wind;
    float filaments = turbulence(w * 27.6f + 1.66f * wind, 4);
    // A broad curve remains at small sizes. Suppress the fine isophotes
    // below their projected sampling limit and near the foreshortened limb.
    float footprint = pixels * (.38f + .62f * mu);
    float detail = smoothstep(18.f, 196.f, footprint);
    float fine = smoothstep(70.f, 426.f, footprint);
    float p = w.y + .047f * veil + .033f * eddy + .011f * filaments;
    float stratum = 21.2f * p + 1.43f * sin(6.8f * p + 2.9f * v.z + seed) + .76f * wind.x;
    float cloud = .49f + .28f * sin(stratum) + .13f * cos(2.743f * stratum + 1.1f * veil + seed) +
                  detail * .09f * cos(stratum * 6.17f + eddy * 1.52f);
    float hot = .52f + .75f * wind.z + .54f * veil + .37f * eddy + .28f * filaments;
    float grain = turbulence(w * 119.f + 1.53f * filaments + .14f * t, 3);
    float surface = smoothstep(-.09f, .87f, hot + .31f * grain * detail);
    float crack = eddy * .35f + .91f * veil + .13f * wind.y + .061f * filaments;
    float fissure = strip(crack, 19.f + 44.f * detail);
    float plait = .46f * strip(crack + .026f, 38.f) + .21f * strip(crack - .046f, 43.f);
    float ridge = cos(9.6f * stratum + 11.27f * filaments + 7.49f * eddy);
    float strand = power(.5f + .5f * ridge, 5.f) * detail;
    float tuft = power(.5f + .5f * cos(17.2f * stratum - 17.3f * eddy), 5.f) * fine;
    float cells = turbulence(f * 49.f + wind + eddy * .63f, 3);
    float tile = strip(cells + filaments * .29f, 11.f + 6.f * detail);
    Weather x;
    x.band = saturate(cloud + .35f * veil + .18f * eddy);
    x.stream = surface;
    x.boundary = fissure + .64f * plait;
    x.granules = grain * detail + .32f * filaments;
    x.filament = strand + .67f * tuft;
    x.cell = tile * (.45f + .55f * detail);
    x.jet = strip(sin(stratum * .92f + .2f * veil), 5.88f + .94f * detail);
    return x;
}

// Both of the other bodies provide light. A small finite angular radius
// rounds off the terminator and the mirror image of the bright source.
// The backlit crescent and the contact beads follow actual projected discs.
struct Illumination {
    float3 diffuse;
    float3 reflection;
    float3 edge;
    float3 bead;
    float rim;
};
inline Illumination companionLight(int k, float3 n, float2 normal, float2 uv, float pixels,
                                   constant Scene& s) {
    using namespace gold;
    Illumination result;
    result.diffuse = float3(0);
    result.reflection = float3(0);
    result.edge = float3(0);
    result.bead = float3(0);
    result.rim = 0.f;
    float3 mirror = reflect(float3(0, 0, -1), n);
    float3 here = float3(s.contact[k].xy, 0.f);
    float3 a = view(here, s);
    float gate = 2.f * pixels / s.plate.x;
    float2 screen = float2(1.f, s.plate.y / s.plate.x);
    float2 point = a.xy / a.z * screen;
    for (int j = 0; j < 3; ++j) {
        if (j == k)
            continue;
        float3 there = float3(s.contact[j].xy, 0.f);
        float3 delta = there - here;
        float d2 = dot(delta, delta);
        float reach = rsqrt(max(1.e-8f, d2));
        float3 L = atelier::starAxes(delta * reach, s, 0.f);
        float r = radiusOf(s.contact[j].w) * s.light.z * (.55f + .414f / s.plate.z);
        float penumbra = clamp(r * reach, .025f, .57f);
        float attenuation = (.24f + .79f / (1.f + 5.7f * d2)) * smoothstep(0.f, .000042f, d2);
        float facing = dot(n, L);
        float daylight = .5f * (facing + sqrt(sq(facing) + sq(.43f * penumbra)));
        float3 tint = s.color[j].rgb;
        if (float(j) == s.order.w)
            tint *= .22f;
        float3 radiance = tint * attenuation;
        result.diffuse += radiance * daylight;
        float away = length(mirror - L);
        float key = 1.f - smoothstep(.44f * penumbra, 1.16f * penumbra + .044f, away);
        float narrow = strip(away, 1.f / (.044f + .49f * penumbra));
        float soft = strip(away, 1.f / (.253f + penumbra));
        result.reflection += radiance * (.74f * key + 1.36f * narrow + .114f * soft);
        float3 b = view(there, s);
        float2 centre = (b.xy / b.z * screen - point) / max(.00001f, gate);
        float distance = length(centre);
        float2 direction = centre / max(.077f, distance);
        float proximity = saturate(.5f + .5f * dot(normal, direction));
        float tilt = power(proximity, 6.f);
        float streak = power(proximity, 34.f);
        result.edge += radiance * (.17f * tilt + .61f * streak);
        result.rim += attenuation * (.73f * tilt + 1.51f * streak);
        if (k == int(s.order.w) && s.transit.w > 0.f) {
            float target = r * s.plate.z / (max(.001f, b.z) * gate);
            float contact = length(uv - centre) - target;
            float sharp = strip(contact, 1.f / (.035f + 2.f / pixels));
            float cusp = sharp + 1.72f * strip(contact, 1.f / (.011f + 1.f / pixels));
            float ring = strip(length(uv) - 1.f, 1.f / (.006f + 1.21f / pixels));
            float aura = strip(length(uv) - 1.f, 15.f);
            result.bead += mix(tint, float3(2.9f, 2.36f, 1.57f), .71f) * cusp * (ring * 1.55f + .17f * aura) *
                           smoothstep(.02f, .14f, b.z - a.z) * s.transit.w;
        }
    }
    return result;
}

// Reflection of a horizontal wire field in black glass. Intersect the
// reflected ray with a parallel plane. The horizon vanishes continuously
// as the ray becomes grazing, where the lines are too small to resolve.
inline float3 reflectedWire(float3 v, float mu, float pixels, float seed, constant Scene& s) {
    float3 ray = cameraToSheet(reflect(float3(0, 0, -1), v), s);
    float3 normal = cameraToSheet(v, s);
    float slope = -ray.z;
    if (slope < .16f)
        return float3(0);
    float2 point = normal.xy + ray.xy * ((1.47f + normal.z) / slope);
    float2 uv = point * .92f + float2(seed, -seed * .41f);
    float2 d = abs(fract(uv + .5f) - .5f);
    float w = sqrt(.000076f + sq(2.1f / (pixels * max(.16f, mu) * slope)));
    float line = exp(-sq(min(d.x, d.y) / w)) * .009f / w;
    float fade = smoothstep(.16f, .62f, slope) * smoothstep(.13f, .36f, mu);
    return float3(1.f, .451f, .116f) * fade * (.007f + .31f * line);
}

inline float3 nightside(Weather a, Illumination light, float3 n, float pixels, float seed, int style,
                        constant Scene& s) {
    using namespace gold;
    float mu = n.z;
    float eclipse = s.transit.x;
    float rim = power(1.f - mu, 2.63f);
    float sheen = strip(mu - .35f, 6.8f);
    float3 lapis = float3(.0026f, .0088f, .027f);
    float3 copper = float3(.087f, .021f, .005f);
    float3 amber = float3(1.98f, .59f, .061f);
    float3 goldLeaf = float3(2.14f, 1.08f, .35f);
    float3 moon = float3(.00024f, .00067f, .0015f);
    float3 body;
    if (style == StarSolar) {
        // Incandescent fissures in a much quieter shell of cooling lava.
        float fire = power(a.stream, 2.3f) * (.32f + 1.88f * a.band);
        float network = a.boundary * (.086f + .94f * fire) * (.83f + .79f * a.granules);
        float ember = fire * (.027f + .037f * a.cell + .047f * a.filament);
        body = moon + copper * (.12f + .82f * fire) + amber * (.34f * network + ember);
        body *= .49f + .51f * mu;
        body += light.diffuse * float3(.213f, .091f, .053f) * (.56f + .88f * a.band);
        body += light.reflection * (.16f + .14f * a.stream) + light.edge * rim * .51f;
    } else if (style == StarStrata) {
        // Smooth dark mineral bands carry a finer line of beaten gold.
        float cut = power(a.band, 2.1f);
        float3 stone = mix(lapis * .53f, copper, .61f * cut + .19f * a.stream);
        float line = (.014f * a.filament + .083f * a.jet + .036f * a.boundary) * (.25f + .95f * cut);
        body = moon + stone * (.22f + .81f * cut) + goldLeaf * line;
        body *= .31f + .69f * mu;
        body += light.diffuse * (.068f + .12f * cut) + light.reflection * .36f + light.edge * rim * .29f;
    } else {
        // Black opal, reflect the surrounding lights with a Fresnel edge.
        float3 inlay = mix(lapis, float3(.003f, .035f, .053f), a.stream);
        float3 filigree = mix(amber, float3(.062f, .69f, 1.16f), a.stream);
        body = moon + inlay * (.094f + .53f * sq(a.band)) +
               filigree * a.boundary * (.011f + .096f * power(a.band, 3.f));
        body += reflectedWire(n, mu, pixels, seed, s);
        body += light.diffuse * .044f + light.reflection * (.51f + 1.52f * rim) + light.edge * rim * .54f;
        body += float3(.004f, .018f, .029f) * sheen;
    }
    body += (copper * .91f + float3(.016f, .037f, .081f) * a.band) * (.62f * sheen + .42f * rim);
    return body * (1.f - .72f * eclipse);
}

inline float3 dayside(Weather a, Illumination light, float3 n, float3 tint, int style) {
    using namespace gold;
    float cool = smoothstep(.71f, 1.53f, tint.z);
    float3 below = mix(float3(.91f, .084f, .013f), float3(.013f, .13f, .44f), cool);
    float3 trough = mix(below, tint * .48f, .35f);
    float3 crest = mix(float3(2.84f, 1.93f, .85f), float3(1.32f, 2.32f, 2.68f), cool);
    float3 white = mix(float3(2.51f, 2.14f, 1.59f), float3(2.18f, 2.41f, 2.7f), cool);
    float3 emission;
    float mu = n.z;
    if (style == StarSolar) {
        float hot = saturate(.71f * a.stream + .24f * a.band + .45f * a.granules + .09f * a.cell);
        float blaze = power(hot, 2.33f);
        float3 fuel = mix(trough, tint, smoothstep(.18f, .81f, hot));
        emission = fuel * (.43f + 1.23f * blaze) + white * (.14f * a.boundary + .83f * sq(blaze));
        emission += crest * (.236f * a.cell + .16f * a.filament) * (.23f + .77f * a.stream);
    } else if (style == StarStrata) {
        float shear = saturate(.75f * a.band + .35f * a.stream + .065f * a.granules);
        emission =
            mix(trough, tint, shear) * (.52f + .82f * shear) + crest * (a.jet * .31f + .21f * a.filament);
        emission += white * (.48f * power(shear, 6.f) + .11f * a.boundary);
    } else {
        float opal = .69f * a.band + .31f * a.stream;
        emission = mix(trough * .43f, tint, opal) * (.31f + .94f * opal) +
                   crest * (.29f * a.boundary + .21f * a.jet + .08f * a.filament);
        emission += white * (.29f * sq(opal) + .037f * a.cell);
        emission += light.reflection * .54f;
    }
    float falloff = .104f + .896f * power(mu, 1.45f);
    emission *= falloff;
    emission += light.diffuse * .077f + light.edge * .57f * power(1.f - mu, 2.74f);
    return emission;
}

// The coronal fibres share the rotating field on the star. Evaluate the
// noise on a swept-back ray, from its foot to the dilute outer streamer.
inline float3 photosphericAir(float2 dir, float r, float3 tint, float phase, float seconds, float seed,
                              float pixels, bool dark, constant Scene& s) {
    using namespace gold;
    float height = max(0.f, r - 1.f);
    float advance = .112f * seconds;
    float3 v = spin(cameraToSheet(float3(dir, 0), s), phase);
    float3 pole = normalize(float3(cos(seed), .89f, sin(seed)));
    float axis = dot(v, pole);
    float3 lateral = cross(v, pole);
    float shear = turbulence(v * 4.28f + seed, 3);
    float3 foot = v + height * (lateral * (.29f * axis + .091f * shear) + pole * .17f);
    float stream = .49f + turbulence(foot * 9.2f + advance * .27f, 4);
    float filament = .48f + turbulence(foot * 37.f + stream * .69f + .47f * height - advance * .31f, 3);
    float hair = lattice(foot * 104.f + 2.07f * stream - advance * .93f + 2.15f * height);
    float detail = smoothstep(39.f, 234.f, pixels);
    float striae = mix(.53f, hair, detail);
    float density = .29f + .63f * sq(stream) + 1.62f * sq(filament);
    float core = (.077f + .61f * sq(striae)) * exp(-height * (21.f - 4.75f * filament));
    float brush = power(stream, 3.f) * (.31f + 1.23f * sq(filament)) * exp(-height * 5.92f);
    float corona = (core + .32f * brush) * density * (.48f + .76f * sq(axis));
    float3 warm = mix(float3(1.28f, .57f, .13f), tint, .31f);
    float3 color = dark ? warm : tint;
    return color * corona * (dark ? .33f : 1.06f) * (1.f - smoothstep(.63f, 1.36f, height));
}

#include "Helios.metal"

} // namespace solar
#include "Atlas.metal"

namespace solar {
inline half4 portraitStar(Sun input, constant Scene& s, texture2d<half> chart) {
    using namespace gold;
    int k = int(input.body);
    bool night = (float(k) == s.order.w);
    int style = int(s.stellar.x);
    float2 p = input.uv;
    float r = length(p);
    float2 dir = p / max(.00001f, r);
    float pixels = input.radius;
    float wide = 1.f - smoothstep(.059f, .156f, 2.f * pixels / s.plate.x);
    float pixel = 1.f / max(1.f, pixels);
    float mu = sqrt(saturate(1.f - r * r));
    float3 n = float3(p, mu);
    float edgeWidth = .00096f + .87f * pixel;
    float alpha = 1.f - smoothstep(1.f - edgeWidth, 1.f + edgeWidth, r);
    float seed = float(k) * 14.83f + s.optics.z;
    float seconds = s.clock.x + .32f * s.design.filmTime;
    float phase = seed + seconds * .13f;
    float3 c = s.color[k].rgb;
    float3 tint =
        mix(c * float3(1.01f, .66f, .33f), c * float3(.38f, .73f, 1.21f), smoothstep(.71f, 1.51f, c.b));
    float3 rimLight = float3(2.71f, 1.24f, .241f);
    float3 hotGold = float3(3.26f, 2.18f, .907f);
    float3 rgb = float3(0);
    if (r < 1.29f) {
        Illumination light = companionLight(k, n, dir, p, pixels, s);
        if (alpha > 0.f) {
            float3 axis = spin(cameraToSheet(n, s), phase);
            Weather cloud = structureOnStar(axis, seed, seconds, pixels, mu);
            if (style >= StarAtlas) {
                if (night) {
                    float3 skin = enamelGlobe(n, axis, cloud, light, seed, seconds, pixels, style, s);
                    if (style == StarAtlas || style == StarNightfall || style == StarMeridian ||
                        style == StarEquinox || style == StarAurelia || style == StarOpaline)
                        skin += trajectoryLeaf(chart, axis, mu, pixels, style, seconds, seed, s);
                    rgb = alpha * skin;
                } else {
                    rgb = alpha * jewel(n, axis, cloud, light, c, seed, seconds, pixels, style);
                }
            } else if (style >= StarHelios)
                rgb = alpha * (night ? shadowGlobe(n, axis, cloud, light, pixels, seed, seconds, style, s)
                                     : burningStar(n, axis, cloud, light, c, seconds, seed, pixels, style));
            else
                rgb = alpha * (night ? nightside(cloud, light, n, pixels, seed, style, s)
                                     : dayside(cloud, light, n, c, style));
        }
        float width =
            sqrt(sq(.0032f + (night && style >= StarMeridian ? .0053f * wide : 0.f)) + sq(.96f * pixel));
        float edge = strip(r - .9994f, 1.f / width);
        float support = strip(r - 1.f, 1.f / (.012f + pixel));
        float glint = strip(r - .992f, 28.f);
        float sharpness = .36f + .64f * min(1.f, .0051f / width);
        if (night) {
            float align = power(.5f + .5f * dot(dir, s.transit.yz), 6.f);
            float peak = power(align, 5.f);
            float powerOn = .49f + .64f * light.rim + s.transit.x * (.36f + 1.05f * align + 1.84f * peak);
            float3 metal = mix(rimLight, hotGold, saturate(.36f * light.rim + .57f * align));
            if (style >= StarHelios) {
                float tension = .5f + .5f * sin(3.9f * dot(dir, s.transit.yz) + seed);
                powerOn *= (.65f + .26f * tension + .47f * align);
                metal = mix(metal, float3(2.59f, .68f, .096f), .39f * (1.f - align));
            }
            if (style >= StarAtlas) {
                float farSide = power(.5f - .5f * dot(dir, s.transit.yz), 1.9f);
                powerOn += .14f + .27f * farSide + .71f * peak * s.transit.w;
                metal = mix(metal, rimLight, .39f);
            }
            if (style >= StarMeridian) {
                powerOn += .23f + .54f * wide;
                metal = mix(metal, float3(2.82f, 1.52f, .29f), .31f + .44f * wide);
                float key = .054f + .15f * light.rim + .18f * align;
                rgb += metal * key * wide * exp(-abs(r - 1.f) * 9.41f);
            }
            if (style >= StarAurelia) {
                // Underexpose the dark face as the horizon sweeps past.
                // Keep the amber rim legible at the end of a long dolly.
                metal = mix(metal, float3(2.97f, 1.46f, .192f), .28f + .29f * wide);
                powerOn *= .89f + .18f * wide;
                rgb *= 1.f - .26f * wide * alpha;
            }
            float3 gold = metal * powerOn;
            rgb += gold * (1.37f * edge * sharpness + .217f * support + .047f * glint);
            rgb +=
                light.edge * (.44f * edge + .19f * support) + light.bead * (style >= StarAtlas ? 1.87f : 1.f);
            if (style >= StarAtlas) {
                float glintWidth = .00084f + 1.29f * pixel;
                float doublet = strip(r - .984f, 1.f / glintWidth) * smoothstep(66.f, 310.f, pixels);
                rgb +=
                    gold * (.31f * doublet * (.13f + .87f * align) + .098f * peak * strip(r - .98f, 13.2f));
            }
            float penumbra = exp(-abs(r - 1.f) * 13.f);
            rgb += (.016f + .114f * s.transit.x * align) * penumbra * gold;
        } else {
            float3 chroma = mix(tint, c, .43f) * (style >= StarHelios ? .73f : 1.f);
            rgb += chroma * (.48f * edge * sharpness + .17f * support + .058f * glint) +
                   light.edge * (.32f * edge + .21f * support);
        }
    }
    if (night && style >= StarHelios) {
        if (r < 1.127f)
            rgb += limbScatter(k, p, r, mu, s) * (style >= StarMeridian ? .67f : 1.f);
        if (style >= StarMeridian)
            rgb += contactLight(p, k, pixels, r, s);
        if (r < 1.179f) {
            float amount = style == StarBoreal      ? 8.73f
                           : style == StarHelios    ? 2.21f
                           : style == StarNightfall ? 3.88f
                                                    : .71f;
            if (style >= StarMeridian)
                amount = (style == StarSolstice  ? .49f
                          : style == StarEquinox ? 6.26f
                                                 : 2.24f) *
                         (1.f - .83f * wide);
            if (style >= StarAurelia)
                amount = (style == StarOpaline ? 5.89f
                          : style == StarSable ? .62f
                                               : 2.37f) *
                         (1.f - .87f * wide);
            rgb += polarVeil(p, mu, r, phase, seed, seconds, pixels, s) * amount * (1.f - .76f * s.transit.x);
        }
    }
    if (r > .94f && r < 2.36f) {
        float weight = night ? .45f : 1.f;
        if (style == StarVitreous)
            weight *= .56f;
        if (style >= StarHelios)
            weight *= night ? .64f : style == StarRadiant ? 2.16f : style >= StarAtlas ? 1.18f : 1.54f;
        rgb += weight * photosphericAir(dir, r, tint, phase, seconds, seed, pixels, night, s) * (1.f - alpha);
    }
    if (style >= StarMeridian && !night && r > .976f && r < 2.43f) {
        float3 air = starWind(dir, max(0.f, r - 1.f), seed, phase, seconds, tint, s);
        rgb += air * (1.f - alpha) * (.79f + .83f * s.design.focus);
    }
    if (r < 1.65f && r > .52f && pixels > 22.f) {
        float2 arcs = atelier::arcade(p, r, mu, pixels, seconds, seed, s);
        float scale =
            smoothstep(22.f, 126.f, pixels) * (night ? .17f : 1.41f) * (style == StarVitreous ? .43f : 1.f);
        if (style >= StarHelios)
            scale *= night ? .1f : .79f;
        if (style >= StarMeridian && !night)
            scale *= 1.47f;
        if (style >= StarAurelia)
            scale *= night ? .32f : style == StarOpaline ? .84f : .72f;
        float3 fire = night ? rimLight : mix(tint, float3(1.84f, 1.33f, .92f), .21f);
        rgb += scale * fire * (arcs.x + .21f * arcs.y);
    }
    float halo = .035f * exp(-1.26f * r * r) + .0012f * exp(-.219f * r * r);
    float flare = .0041f * strip(p.y, 15.f) * exp(-r * .88f);
    rgb += (night ? rimLight * .57f : tint) * (1.f - alpha) * (halo + flare);
    return half4(half3(max(rgb, float3(0)) * (1.f - smoothstep(5.f, 6.25f, r))), half(alpha));
}
} // namespace solar
