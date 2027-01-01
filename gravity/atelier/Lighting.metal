// Broad reflections are sampled on the geometry. The pixel shader
// handles resolved wires, so the two scales stay independent.
#include "Selective.metal"
namespace atelier {
inline void illuminate(constant Scene& s, float3 p, float3 N, float3 R, float facing, float hot,
                       float balance, float3 source, float3 reflection, thread float3& wire,
                       thread float3& bed, thread float3& shine, thread float2& spec, thread float& glint,
                       thread float& fall) {
    using namespace gold;
    if (selective(s.design.look)) {
        enamel(s, p, N, R, facing, hot, balance, source, reflection, wire, bed, shine, spec, glint, fall);
        return;
    }
    float t = s.design.filmTime;
    float phase = t * .24f + s.optics.z;
    float bend = length(N.xy);
    float angle = dot(R, float3(.45, .14, .874)) - .37f;
    float sweep = .44f * sin(1.7f * p.y - .63f * p.x + phase) + .25f * N.x;
    float narrow = strip(angle - sweep, 18.f);
    float broad = strip(angle - sweep, 3.5f);
    float edge = power(1.f - abs(facing), 2.7f);
    float moon = strip(R.z - .91f + .24f * p.y - .38f * cos(phase * .82f + .8f * p.x), 6.f);
    float crest = strip(N.z - .85f, .69f * 16.f);
    float crossing = smoothstep(.44f, .86f, balance) * hot;
    float3 amber = float3(1.78f, .85f, .148f);
    float3 champagne = float3(1.99f, 1.58f, .94f);
    float3 lapis = float3(.044f, .087f, .83f);
    if (s.design.look == Filigree) {
        float brush = .5f + .5f * cos(3.f * p.x - 2.4f * p.y + phase + .68f * R.x);
        float3 gilt = mix(amber, champagne, .37f * brush + .39f * narrow);
        float flare = (.68f * narrow + .47f * broad + .42f * moon) * (.22f + .78f * bend);
        wire = wire * float3(1.04f, .81f, .63f) + gilt * (.19f * brush + .70f * flare + .61f * crossing);
        bed = bed * float3(.14f, .064f, .044f) + float3(.0017f, .00036f, .00005f) * brush +
              gilt * (.013f * reflection + .005f * moon + .0008f * crest);
        shine = gilt;
        spec *= .79f + .69f * brush;
        glint = glint * .65f + (.74f + 3.3f * flare) * (.12f + .61f * crest + .41f * hot);
        fall *= .95f;
    } else if (s.design.look == Lacquer) {
        float3 ember = float3(1.57f, .55f, .074f);
        float3 black = float3(.000041f, .000076f, .00018f);
        float line = strip(N.z - .778f, 21.f) * (.14f + .86f * edge);
        float rich = .36f * crest + .66f * narrow + .22f * broad + .39f * moon;
        float3 glimmer = mix(ember, champagne, .38f + .32f * narrow + .28f * moon);
        wire = wire * (.18f + .57f * rich) + glimmer * (.05f * hot + .93f * line + .056f);
        bed = black + glimmer * (.19f * line + .013f * rich + .025f * narrow * hot) + reflection * .28f +
              float3(.018f, .022f, .046f) * moon * edge;
        shine = glimmer;
        spec *= .67f + .82f * rich;
        glint = glint * .45f + 1.47f * line;
        fall *= .82f;
    } else if (s.design.look == Opal) {
        float wave = 2.6f * p.y + .66f * sin(2.9f * p.x + phase) + 2.23f * N.x + 2.8f * R.z + .47f * phase;
        float2 h = .5f + .5f * sin(float2(wave, 1.46f * wave + phase + .37f * R.x));
        float3 azure = mix(lapis, float3(.004f, 1.075f, .74f), smoothstep(.06f, .97f, h.x));
        float3 oil = mix(azure, float3(.69f, .038f, .97f), .69f * power(h.y, 3.1f));
        float band = strip(sin(.74f * wave - .18f), 3.2f);
        float depth = (.20f + .66f * bend + .46f * edge + .28f * hot);
        float3 tint = mix(oil, mix(amber, champagne, moon),
                          saturate(.21f + .75f * narrow + .36f * hot + .32f * broad));
        wire = .72f * wire + tint * (.49f * depth + .13f + .53f * band) + .17f * hot * amber;
        bed = oil * (.0045f + .036f * depth + .075f * band * depth + .041f * hot + .03f * broad) +
              reflection * .094f + (.003f + .008f * hot) * source;
        shine = mix(tint, champagne, .48f) + .31f * oil;
        spec *= 1.23f;
        glint = glint * .72f + 1.07f * band * depth;
        fall *= .93f;
    } else if (s.design.look == Calligraphy) {
        wire = wire * .41f + amber * (.016f + .10f * broad + .17f * crest);
        bed = bed * .12f + float3(.00023f, .00038f, .0013f) +
              lapis * (.006f * moon + .012f * edge + .004f * hot);
        spec *= .30f;
        glint *= .25f;
        shine = mix(source, champagne, .57f);
        fall *= .65f;
    }
}

// Directional atmospheric colour is confined to the grazing view.
inline float3 atmosphere(constant Scene& s, float3 sky, float2 xy, float altitude) {
    using namespace gold;
    const float phase = s.design.filmTime * .18f + s.optics.z;
    if (s.design.look == Filigree || s.design.look == Lacquer) {
        float fog = strip(altitude - .046f, 12.f) * strip(xy.x - .58f * sin(phase), 1.9f);
        float3 haze =
            s.design.look == Filigree ? float3(.022f, .009f, .001f) : float3(.006f, .002f, .0003f);
        return sky * float3(.46f, .25f, .22f) + fog * haze;
    }
    if (s.design.look == Opal) {
        float elevation =
            altitude + .034f * cos(xy.x * 3.1f + phase + .35f * sin(7.f * xy.x + phase * .43f));
        float shaft = power(
            .5f + .5f * sin(38.f * xy.x + .96f * sin(9.f * xy.x + phase) + 7.f * altitude + phase), 2.1f);
        float3 spectrum = mix(float3(.037f, .07f, .85f), float3(.004f, .85f, .53f),
                              .5f + .49f * sin(2.56f * xy.x - phase));
        float arc = strip(elevation - .068f, 15.4f);
        return .72f * sky +
               spectrum * (.034f * arc + .019f * strip(elevation - .13f, 9.1f) * (.44f + .56f * shaft));
    }
    if (selective(s.design.look)) {
        float bloom = strip(altitude - .027f, 32.f);
        float3 hue =
            mix(float3(.005, .082, .119), float3(.045, .013, .127), .5f + .5f * sin(2.f * xy.x + phase));
        float curtain = .064f + .062f * sin(3.6f * xy.x + .96f * cos(2.62f * xy.x + phase) + .66f * phase);
        float arc = strip(altitude - curtain, 17.f);
        float strand = power(
            .5f + .5f * sin(42.f * xy.x + 1.06f * sin(6.f * xy.x + phase) + 6.f * altitude + phase), 1.57f);
        float depth = strip(altitude - .126f, 8.6f);
        float intensity = s.design.look == Solstice ? .38f : s.design.look == Nocturne ? .033f : .18f;
        if (closeStudy(s.design.look)) {
            float2 uv = float2(2.9f * xy.x + .04f * s.design.filmTime, altitude * 5.f);
            float fold = fBm(uv * .84f + phase, 3);
            float texture = fBm(float2(11.f * uv.x + 2.6f * fold + .36f * uv.y, uv.y * .85f), 4);
            float shimmer =
                strip(altitude - .056f + .081f * (fold - .4f) + .055f * sin(xy.x * 4.f + phase), 14.8f);
            return .63f * sky + .26f * hue * (shimmer * .19f + depth * .83f * powr(texture, 1.76f));
        }
        return .55f * sky + intensity * hue * (.16f * bloom + .38f * arc + depth * (.38f * strand + .12f));
    }
    return sky * .62f;
}
} // namespace atelier
