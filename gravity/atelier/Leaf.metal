namespace atelier {
// The three sources are tiny area lights. A broader fourth reflection
// sweeps across the polished gold between the wires at grazing angles.
inline void leaf(constant Scene& s, float3 p, float3 N, float3 R, float facing, float3 reflected,
                 thread float3& wire, thread float3& bed, thread float3& shine, thread float2& spec,
                 thread float& glint) {
    using namespace gold;
    float t = s.design.filmTime;
    float angle = .204f * t + s.optics.z;
    float tilt = .61f + .30f * cos(.42f * t);
    float3 pole = normalize(float3(cos(angle), sin(angle), tilt));
    float3 across = float3(-sin(angle), cos(angle), 0.f);
    float3 above = cross(pole, across);
    float2 field = float2(dot(R, above), dot(R, across));
    float3 sunGold = float3(2.51f, 1.12f, .163f);
    float3 pearl = float3(1.92f, 1.52f, .74f);
    float edge = power(1.f - abs(facing), 4.f);
    float breast = length(N.xy);
    float mask = smoothstep(-.29f, .26f, dot(pole, R));
    float ribbon = strip(field.x + .18f, 34.f) * strip(field.y, 1.34f) * mask;
    float mirror = strip(field.x + .17f, 6.f) * mask;
    float reverse = strip(R.z - .53f + N.x * .61f, 8.9f);
    float sheet = strip(N.z - .871f, 18.f);
    float bend = strip(R.z + .31f, 11.f);
    float3 radiance = float3(.000092f, .00013f, .00034f);
    float3 metal = mix(sunGold, pearl, saturate(edge + .49f * sheet + .39f * ribbon));
    float sheen = (.125f + breast) * (.068f * ribbon + .016f * mirror + .099f * edge + .019f * bend);
    float broad = (.002f + .053f * breast) * reverse + .038f * sheet * mirror;
    float silk = 1.f + .14f * sin(12.6f * p.y + .51f * R.x + .36f * t) +
                 .11f * sin(35.2f * p.y + 2.6f * R.y + .52f * t);
    float3 warm = metal * (sheen + broad) * silk;
    float3 ice = float3(.018f, .23f, .44f) * edge * (.094f + .32f * mirror);
    bed = .31f * bed + radiance + .27f * reflected + ice + warm;
    wire = wire * .70f + metal * (.36f * breast + .24f * sheet + .68f * ribbon);
    shine = metal;
    glint = glint * .70f + .78f * mirror + .61f * sheet + 1.46f * ribbon;
    spec *= 1.27f + .52f * ribbon;
}
} // namespace atelier
