namespace gold {
inline float3 spin(float3 v, float t) {
    float2 r = float2(cos(t), sin(t));
    return float3(v.x * r.x - v.z * r.y, v.y, v.z * r.x + v.x * r.y);
}

// Convection on a rotating spherical surface. Different projections keep
// the detail sharp where one coordinate flattens against the limb.
inline float surface(float3 n, float phase) {
    float3 q = spin(n, phase);
    float2 uv = q.xy + q.z * float2(.62f, .29f);
    float2 w = q.zy - q.x * float2(.43f, .26f);
    float2 warp = float2(fBm(uv * 3.6f, 4), fBm(w * 4.9f, 4)) - .47f;
    float a = fBm(uv * 6.8f + 1.8f * warp, 5);
    float b = fBm(w * 8.6f + .84f * warp, 4);
    float granules = noise(uv * 37.f + warp * 6.f + float2(b, a) * 4.f);
    float fine = .66f * granules + .34f * noise(w * 72.f + .91f * warp + float2(a, b) * 3.f);
    return .55f * a + .45f * b + .32f * (fine - .5f);
}

inline float plume(float2 u, float h, float time, float seed) {
    float2 p = u * 13.f + float2(seed, seed * 3.f) + time * float2(.081f, .042f);
    float bas = noise(p + cos(h * 1.7f) * .46f);
    float tendril = fBm(p * 3.6f + h * .48f + bas, 4);
    float plasma = noise(p * 11.2f + 2.6f * tendril + time * .18f);
    return saturate(.34f * bas + .50f * tendril + .32f * plasma);
}
inline float loops(float2 dir, float h, float time, float seed, float resolution, bool granular) {
    float radiation = 0;
    for (int j = 0; j < 6; j++) {
        float angle = seed + j * 2.39996f + time * .036f;
        float2 radial = float2(cos(angle), sin(angle));
        float a = dot(radial, dir);
        if (a < .91f)
            continue;
        float side = dot(dir, float2(-radial.y, radial.x)) + .32f * h * sin(time * .37f + seed);
        float activity = .5f + .5f * cos(.75f * time + 1.8f * j + seed);
        float size = .052f + activity * .164f;
        float reach = side / (size * .68f);
        float drift = granular ? fBm(dir * 38.f + 2.f * h + time * .26f, 3) - .49f : 0.f;
        float e = h + .013f * drift -
                  size * (1.f - reach * reach) * (.91f + .17f * sin(5.1f * side + time + seed));
        float glow = strip(e, 1.f / (.006f + 1.1f / resolution));
        float arc = (.047f + .24f * activity) * (glow + .20f * strip(e, 25.f));
        if (granular)
            arc = (.068f + .31f * activity) * (.66f + .68f * drift) *
                  (glow + .24f * strip(e, 21.f) + .33f * strip(e + .017f + .02f * drift, 120.f));
        radiation += arc * (1.f - smoothstep(.86f, 1.13f, abs(reach)));
    }
    return radiation;
}
} // namespace gold

#include "Granulation.metal"
#include "../atelier/Limb.metal"
#include "../atelier/Prominence.metal"
#include "Stellar.metal"

fragment half4 goldStar(Sun in [[stage_in]], constant Scene& s [[buffer(0)]],
                        texture2d<half> chart [[texture(11)]]) {
    using namespace gold;
    float2 p = in.uv;
    float r = length(p), h = max(0.f, r - 1.f);
    if (r > 6.25f)
        discard_fragment();
    if (s.stellar.x > 0.f)
        return solar::portraitStar(in, s, chart);
    float2 dir = p / max(r, .0001f);
    float mu = sqrt(saturate(1.f - r * r));
    float time = s.clock.x, seed = float(in.body) * 14.83f + s.optics.z;
    float3 c = s.color[in.body].rgb;
    float w = .007f + 1.05f / in.radius;
    float alpha = 1.f - smoothstep(1.f - w, 1.f + w, r);
    const bool closeFilm = int(s.material.wire.x) == weave::Passage;
    bool eclipse = int(s.material.wire.x) == weave::EclipseGold;
    float active = s.encounter[in.body];
    float bloom = s.optics.w * (.37f + .63f * active);
    float burst = 1.f + .19f * active + .22f * s.cinema.z + .80f * bloom;
    float3 star = 0;
    if (alpha > 0.f && !eclipse) {
        float3 n = float3(p, mu);
        if (closeFilm)
            star = solar::photo(n, c, seed, time, s);
        else {
            float granular = surface(n, seed + time * (.064f + .011f * float(in.body)));
            float dark = 1.f - .23f * (1.f - smoothstep(.22f, .36f, granular));
            float light = powr(max(granular + .225f, .1f), 2.04f) * 1.86f * dark;
            float3 center = float3(1.25, 1.15, 1.03);
            float3 core = c * (.17f + .91f * mu) + center * (.78f * power(mu, 3.6f));
            star = core * light;
        }
        float3 reflected = 0;
        for (int j = 0; j < 3; j++)
            if (j != int(in.body)) {
                float2 edge = s.contact[j].xy - s.contact[in.body].xy;
                float2 axis =
                    float2(dot(s.lens.xy, edge), dot(float2(-s.lens.y, s.lens.x), edge) * s.lens.w);
                float2 lightDirection = axis * rsqrt(max(1.e-8f, norm2(axis)));
                reflected += s.color[j].rgb * .47f * power(1.f - mu, 2.5f) *
                             power(dot(dir, lightDirection), 6.f) * exp(-norm2(edge) * 1.8f);
            }
        star += reflected;
    }
    float flare = closeFilm ? .44f : r < 2.71f ? plume(dir, h, time, seed) : .45f;
    float hair = 0.f;
    if (r > .95f && r < 1.33f)
        hair = loops(dir, h, time, seed, in.radius, closeFilm);
    float rim = strip(r - 1.f, 1.f / (.011f + 1.2f / in.radius));
    float chromosphere = (.075f + 2.5f * power(flare, 3.88f)) * exp(-h * (11.f - 5.1f * flare));
    float atmosphere = .083f * exp(-r * r * .49f) + .009f * exp(-r * r * .108f);
    float axis = .037f * strip(p.y, 13.5f) + .008f * strip(p.x, 16.f);
    float diffraction = axis * exp(-r * .53f) * (.87f + active + 5.8f * bloom);
    if (closeFilm) {
        chromosphere = r > .97f && r < 2.1f ? solar::gas(dir, h, seed, time) : 0.f;
        atmosphere = .061f * exp(-r * r * 1.44f) + .0025f * exp(-r * r * .278f);
        diffraction = axis * exp(-r * .71f) * (.18f + active * .31f + 1.8f * bloom);
    }
    float3 color = star * alpha;
    if (eclipse) {
        float ang = seed + time * .45f;
        float spot = power(.5f + .5f * dot(dir, float2(cos(ang), sin(ang))), 28.f);
        color = float3(.00027, .00018, .00014) * alpha;
        color += (.19f + spot * .62f) * c * strip(r - 1.f, 12.5f);
        color += (c + float3(.52, .38, .21)) * rim * (1.8f + 2.35f * spot);
    } else {
        color += c * rim * (.116f + .28f * flare);
    }
    if (closeFilm) {
        color += .069f * float3(1, .68, .36) * alpha * bloom;
        c *= (s.design.look == atelier::Folio ? c.z > 1.25f : in.body == 1) ? float3(.35f, .68f, 1.23f)
                                                                            : float3(1.f, .71f, .49f);
        burst *= .65f;
    } else if (!eclipse) {
        color += .26f * float3(1, .88, .68) * alpha * bloom;
    }
    color += c * burst * (1.f - alpha) *
             (chromosphere + (1.f + .66f * active) * hair + atmosphere + diffraction);
    // Root the arcs in the same rotating frame as the granulation.
    // The shutter control below gates the entire emitted image.
    if ((s.design.look == atelier::Prominence || atelier::vesper(s.design.look)) && r < 1.65f &&
        in.radius > 26.f) {
        float amount = smoothstep(26.f, 115.f, in.radius) * (atelier::vesper(s.design.look) ? .66f : 1.f);
        float2 corona = atelier::arcade(p, r, mu, in.radius, time, seed, s);
        float3 frost = (s.design.look == atelier::Folio ? c.z > 1.25f : in.body == 1)
                           ? float3(1.23, 1.78, 2.6)
                           : float3(2.78, 1.33, .26);
        color *= 1.f - amount * alpha * (.17f + .24f * corona.y);
        color += (mix(c, frost, .27f) * corona.x + frost * corona.y * .17f) * amount;
    }
    bool finish = atelier::designed(s.design.look);
    float lightCue = finish ? s.returnLight.w : s.design.filmTime;
    bool dawn = atelier::closeStudy(s.design.look) && lightCue < 4.25f;
    // The opening shutter belongs to the one tracked disc. A second
    // star entering through a corner must not repeat the same wipe.
    if (s.design.look == atelier::Folio && in.body != uint(s.returnLight.y))
        dawn = false;
    bool shadow = (s.design.look == atelier::Umbra ||
                   ((atelier::engraving(s.design.look) || finish) && s.design.signature == 47)) &&
                  in.body == 2;
    if (s.design.look == atelier::Folio)
        shadow = s.order.w >= 0.f && float(in.body) == s.order.w;
    if (s.design.look == atelier::Lacquer || s.design.look == atelier::Corona ||
        s.design.look == atelier::Nocturne || dawn || shadow) {
        float3 night =
            atelier::darkSun(in, s, star, s.color[in.body].rgb, dir, r, mu, w, bloom, hair, chromosphere);
        if (s.design.look == atelier::Lacquer)
            color = night;
        else {
            float t = s.design.filmTime;
            float ang = seed + .37f * t;
            float2 axis = float2(cos(ang), sin(ang));
            // A moving mask for the light inside the disc. Its timing is
            // an exposure choice, never an extra occluder in the orbit.
            float span =
                dawn ? smoothstep(.12f, 3.90f, lightCue)
                     : smoothstep(.14f, 2.23f, t) * (1.f - smoothstep(.495f, .925f, s.design.focus));
            float curve = length(p + axis * 2.45f * span);
            float cut = curve - 1.21f + .044f * mu;
            float3 body = night;
            if ((s.design.look == atelier::Kindling ||
                 (s.design.look == atelier::Folio && !shadow && s.paper.w < .50f) ||
                 ((s.design.look == atelier::Inscription || finish) && s.design.signature == 41 &&
                  s.design.look != atelier::Folio)) &&
                dawn) {
                float ray = dot(p, axis) * .28f + mu * .27f;
                float fuel = dot(star, float3(.19, .71, .10));
                float warm = 1.f - exp(-fuel * .43f);
                float rising = mix(-1.22f, .56f, smoothstep(.03f, 3.50f, lightCue));
                float light = smoothstep(-.255f, .265f, rising + .74f * warm + .64f * ray);
                float heat = strip((rising + .74f * warm + .64f * ray), 5.8f);
                float3 tip = s.color[in.body].rgb * float3(1, .38f, .13f) * heat * .28f;
                body = mix(night, color, mix(light, span, smoothstep(.86f, 1.05f, r))) + tip * alpha;
            } else if (!shadow && (s.design.look == atelier::Corona || dawn)) {
                float face = mix(smoothstep(-.085f, .085f, cut), span, smoothstep(.90f, 1.03f, r));
                body = mix(night, color, face);
                body += s.color[in.body].rgb * strip(cut, 39.f) * alpha * (.58f + 1.2f * mu) *
                        (.4f + .62f * bloom);
            } else {
                float rimshine = power(.5f + .50f * dot(dir, axis), 5.f);
                float fine = powr(saturate(1.f - mu), 6.f) * rimshine;
                body += alpha * star * fine * (.11f + .48f * rimshine);
                if (shadow) {
                    float lane = power(1.f - mu, 2.f) * (.049f + .26f * rimshine);
                    body += star * alpha * (.0011f + .17f * lane);
                    body += s.color[in.body].rgb * lane * alpha * .28f;
                }
                body += s.color[in.body].rgb * strip(r - 1.f, 1.f / (.009f + 1.55f / in.radius)) * .42f;
            }
            color = body;
        }
    }
    if (s.design.look == atelier::Folio && shadow && alpha > 0.f) {
        // Expose the same rotating convection through the shadow. Keep the
        // texture attached to the star as the camera crosses the line of sight.
        float material = .5f + .5f * sin(s.optics.z * 2.35f + 3.77f * s.paper.w);
        float fire = smoothstep(.23f, .60f, material);
        float enamel = smoothstep(.68f, .93f, material);
        float radiance = dot(star, float3(.23f, .67f, .10f));
        float flux = radiance / (1.f + .47f * radiance);
        float ember = smoothstep(.46f, 1.54f, flux);
        float cloud = smoothstep(.18f, 1.44f, flux);
        float3 metal = mix(float3(.14f, .013f, .0016f), float3(.004f, .038f, .129f), enamel);
        float3 vein = mix(float3(1.17f, .29f, .019f), float3(.38f, .71f, .98f), enamel);
        float3 under = metal * sq(cloud) + vein * (.49f * sq(sq(ember)) + .0034f * flux);
        float direction = dot(dir, s.transit.yz);
        float shine = .5f + .50f * saturate(direction);
        float dim = 1.f - .79f * s.transit.x;
        color += under * alpha * fire * (.46f + .66f * shine) * dim;
    }
    if (atelier::vesper(s.design.look) && s.transit.w > 0.f && shadow) {
        float align = power(.5f + .5f * dot(dir, s.transit.yz), 6.7f);
        float tip = power(align, 5.1f);
        float narrow = strip(r - 1.001f, 1.f / (.005f + 1.16f / in.radius));
        float heat = s.transit.x * (.15f + 1.22f * align + 1.6f * tip);
        float3 edge = mix(float3(2.21f, .57f, .038f), float3(2.77f, 2.01f, .93f), align);
        color *= 1.f - s.transit.x * (1.f - align) * .51f;
        color += edge * heat * (1.4f * narrow + .083f * strip(r - 1.f, 8.7f) + .27f * strip(r - 1.f, 31.f));
    }
    if (s.design.look == atelier::Orrery && s.design.signature == 47) {
        // A luminous atmosphere preserves the legibility of a small
        // marker without enlarging its occulting radius. Specify its
        // falloff in fractions of the film gate.
        float resolve = 1.f - smoothstep(.0026f, .0115f, in.radius / s.plate.x);
        float strength = resolve * resolve;
        float3 tint = s.color[in.body].rgb;
        float core = strip(r - 1.11f, 1.84f);
        float halo = exp(-sq(r * .412f));
        float mist = exp(-sq(r * .246f));
        float luminous = (4.26f * core + .51f * halo + .034f * mist) * smoothstep(.58f, 1.07f, r);
        if (in.body == 2) {
            // Leave the centre of even the smallest silhouette dark.
            // Excess light here would scatter back across the whole disc.
            luminous = (.41f * core + .065f * halo + .003f * mist) * smoothstep(.82f, 1.19f, r);
            color += tint * luminous * strength;
        } else {
            color = color * (1.f + strength * alpha * 1.03f) + tint * luminous * strength * .51f;
        }
    }
    if (s.design.look == atelier::Tenebrae) {
        float facing = sqrt(saturate(1.f - r * r));
        if (!shadow) {
            // Keep the texture of the hottest areas and roll off the
            // centre. A reduced scattering radius leaves space for gold.
            float y = dot(color, float3(.265, .676, .059));
            float relief = smoothstep(.007f, 1.47f, y);
            color *= .41f + .43f * relief + .05f * facing;
            color += c * alpha * .008f * smoothstep(.12f, .64f, y);
        }
    }
    if (s.returnLight.x > 0.f) {
        float dark = s.returnLight.x;
        if (in.body == uint(s.returnLight.y)) {
            float3 edge = atelier::limb(p, dir, r, s.returnLight.z, in.radius);
            if (s.design.look == atelier::Folio)
                edge += atelier::coronaLight(dir, r, s.returnLight.z, s);
            color = mix(color, edge, dark);
        } else {
            color *= 1.f - dark;
            alpha *= 1.f - dark;
        }
    }
    return half4(half3(color * (1.f - smoothstep(5.f, 6.25f, r))), half(alpha));
}
