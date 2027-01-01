namespace atelier {
// Keep fine wire and reflected colour physically registered to the
// moving surface. The camera can travel past both at very different rates.
inline void alloy(constant Scene& s, float3 p, float3 N, float3 R, float facing, thread float3& wire,
                  thread float3& bed, thread float3& shine, thread float2& spec, thread float& glint,
                  thread float& fall) {
    using namespace gold;
    float bend = length(N.xy);
    float rim = power(1.f - abs(facing), 4.f);
    float sweep = s.design.filmTime * .22f + s.optics.z;
    float3 key = float3(cos(sweep), sin(sweep), 0.f);
    float normal = dot(N, key);
    float grazing = strip(N.z - .76f, 16.f);
    float silk = strip(dot(R, key) - .47f + .42f * p.y, 11.f) * (.12f + .88f * bend);
    float leaf = strip(dot(R, key) - .47f + .42f * p.y, 34.f) * bend;
    if (s.design.look == Tenebrae) {
        float3 amber = float3(2.41f, 1.17f, .19f);
        float3 pale = float3(2.1f, 1.71f, .91f);
        float3 metal = mix(amber, pale, saturate(.51f * rim + .66f * silk + .44f * normal));
        float crest = .54f * grazing + 1.3f * leaf + .78f * bend * rim;
        bed = bed * float3(.075f, .047f, .028f) + metal * (.017f * crest + .005f * silk);
        wire = wire * (.13f + .73f * bend + .61f * silk) + metal * (.016f + .81f * crest);
        glint *= .19f + .82f * bend + .72f * silk;
        spec *= .53f;
        shine = metal;
        fall *= .49f + .28f * bend + .47f * rim;
        return;
    }
    float phase = 1.43f * p.x + .61f * p.y - .27f * sweep + N.y + .34f * sin(p.x * 2.38f + sweep);
    float gradation = .5f + .5f * sin(phase + R.x + 1.61f * normal);
    float3 lapis = float3(.071f, .049f, .81f);
    float3 turquoise = float3(.003f, .90f, .78f);
    float3 smalt = float3(.009f, .27f, .86f);
    float3 cold = mix(lapis, smalt, smoothstep(.04f, .67f, gradation));
    cold = mix(cold, turquoise, smoothstep(.49f, .97f, gradation));
    float band = strip(sin(phase * 3.1f + .54f * sin(4.1f * p.y + .42f * sweep) + .38f * bend), 3.9f);
    float3 teal = cold * (.06f + .94f * bend + .29f * rim + .49f * silk);
    float pearl = s.transit.w;
    float layer = .011f + .041f * band + .034f * silk + .097f * rim + .091f * grazing;
    bed = bed * float3(.29f, .57f, .78f) + teal * layer +
          cold * (.0014f + .011f * band + .18f * pearl * (.18f + .71f * bend));
    float bright = .19f * band + .21f * silk + .57f * rim + .79f * grazing;
    wire = wire * float3(.88f, .90f, .86f) + teal * bright + .28f * leaf;
    shine = mix(shine, shine * float3(.16f, 1.37f, 1.94f) + teal,
                saturate(.6f * band + .53f * normal + .3f * pearl));
    glint += .68f * leaf;
}
} // namespace atelier
