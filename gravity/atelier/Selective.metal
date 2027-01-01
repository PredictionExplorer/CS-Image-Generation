// The broad key moves continuously. A winding wire only catches it near
// a specular reflection, leaving the star silhouettes clear in the distance.
namespace atelier {
struct Window {
    float edge, soft, gloss;
    float3 cool;
};
inline Window softBox(float3 R, float3 p, float3 N, float t) {
    using namespace gold;
    float3 key = normalize(float3(-.83f, .74f, .68f));
    float lean = .29f * cos(t * .53f + .37f * p.x) + .23f * R.y;
    float ray = dot(key, R) + lean - .26f + .36f * sin(p.x * .63f + p.y * 1.4f - .34f * t);
    float edge = strip(ray, 22.f), soft = strip(ray, 5.3f);
    float second = strip(R.z - .85f + .21f * cos(.37f * t - 1.29f * p.x), 9.8f);
    float gloss = .26f * soft + .72f * edge + .61f * second;
    float phase = 1.84f * p.y + .97f * sin(2.51f * p.x + .19f * t) + .14f * t + N.y + 1.63f * R.x;
    float blend = .5f + .5f * sin(phase);
    float3 cold = mix(float3(.12f, .054f, .84f), float3(.007f, .46f, .74f), smoothstep(.06f, .59f, blend));
    return {edge, soft, gloss, mix(cold, float3(.003f, .75f, .56f), smoothstep(.5f, .94f, blend))};
}
inline void enamel(constant Scene& s, float3 p, float3 N, float3 R, float facing, float hot, float balance,
                   float3 source, float3 reflection, thread float3& wire, thread float3& bed,
                   thread float3& shine, thread float2& spec, thread float& glint, thread float& fall) {
    using namespace gold;
    bool dark = s.design.look == Nocturne;
    bool opal = s.design.look == Solstice || closeStudy(s.design.look) || engraving(s.design.look);
    float t = s.design.filmTime + s.optics.z;
    Window w = softBox(R, p, N, t);
    float bend = length(N.xy);
    float wall = strip(N.z - .79f, 12.f);
    float close = s.insert.z;
    float edge = power(1.f - abs(facing), 3.4f);
    float nearest = 3.f;
    float3 light = 0;
    float cascade = 0;
    float3 blue = 0;
    for (int j = 0; j < 3; j++) {
        float2 v = p.xy - s.contact[j].xy;
        float d = length(v), r = d * rsqrt(s.contact[j].w);
        float2 e = v / max(d, .0001f);
        float3 c = s.color[j].rgb;
        float shoulder = strip(r - .33f, 5.2f);
        float caustic = strip(dot(e, normalize(float2(.49f, -.92f))) - .55f, 13.f) * shoulder;
        float radial = strip(r, 2.98f);
        nearest = min(nearest, r);
        light += c * (.061f * shoulder + .83f * radial + .22f * caustic);
        blue += w.cool * (.74f * shoulder + .36f * radial + .87f * caustic);
        cascade += shoulder * strip(sin(8.f * d + .7f * R.y - .62f * t), 5.f);
    }
    float contour = strip(nearest - .33f, 4.4f);
    float activity = .08f + .87f * contour + .42f * bend;
    float sparkle = (.075f + .41f * bend) * (.63f * w.soft + 1.55f * w.edge) + .58f * wall;
    float3 gold = mix(float3(1.92f, .83f, .127f), float3(2.22f, 1.76f, .92f),
                      saturate(.32f * wall + .62f * w.gloss + .22f * edge));
    float crossing = hot * balance;
    float contrast = (.15f + .46f * bend + .21f * w.gloss + .13f * hot);
    float3 bronze = float3(.043f, .013f, .002f);
    float trace = .45f * crossing + .13f * cascade + .22f * activity * w.gloss + .14f * wall;
    float3 core = mix(wire, wire * float3(1.09f, .86f, .65f), .54f) * contrast;
    wire = core + bronze + .45f * light + trace * gold;
    float velvet = .18f + .41f * contour + .22f * edge;
    bed = .0023f * light + .00018f * source + .027f * reflection;
    bed += gold * velvet * (.017f * sparkle + .003f * w.gloss + .016f * cascade);
    float3 sky = .00019f * float3(.21f, .34f, 1.f);
    bed += sky;
    if (dark) {
        wire *= float3(1.f, .93f, .78f) * (.63f + .39f * w.gloss);
        bed += .046f * reflection + .023f * sparkle * gold * edge;
        bed += .008f * blue * velvet;
    } else if (opal) {
        wire = mix(wire, wire * float3(.50f, .89f, 1.65f), .41f * w.soft) + .33f * blue * velvet;
        bed += .061f * blue * velvet + .069f * contour * edge * w.cool + .013f * w.cool * w.soft;
        bed += w.cool * (.035f * crossing + .051f * wall + .018f * hot * w.soft);
    } else {
        bed += blue * .021f * velvet + .014f * w.cool * hot * edge + .008f * w.cool * w.soft;
    }
    // At a high angle the large unbent regions stay quiet.
    float overhead = smoothstep(.73f, .98f, s.lens.w);
    float outside = 1.f - smoothstep(.68f, 1.42f, nearest);
    fall *= (.32f + .68f * outside) * mix(1.f, .32f + .68f * saturate(bend * 1.7f), overhead);
    spec *= .26f + .46f * contour + .45f * w.gloss;
    shine = gold + (opal ? .44f : .17f) * w.cool * bend;
    glint = glint * (.21f + .23f * wall + .16f * w.gloss) + 1.47f * sparkle + 1.2f * cascade;
    wire *= 1.f - .29f * close;
    if (closeStudy(s.design.look)) {
        bed *= float3(.72f, .48f, .58f);
        wire *= float3(1.05f, .908f, .83f);
        glint += .23f * w.gloss + .58f * hot * w.soft;
    }
    glint *= 1.f - .26f * close;
    spec *= 1.f - .29f * close;
}
} // namespace atelier
