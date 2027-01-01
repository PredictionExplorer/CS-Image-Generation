// Long, narrow lamps over the plane concentrate the highlights in
// the folded regions. The unbent parts of the mesh fall into shadow.
namespace atelier {
inline void oblique(constant Scene& s, float3 p, float3 N, float3 R, float facing, float3 reflected,
                    thread float3& wire, thread float3& bed, thread float3& shine, thread float2& spec,
                    thread float& glint, thread float& fall) {
    using namespace gold;
    float t = s.design.filmTime;
    float turn = .193f * t + s.optics.z;
    float3 along = float3(cos(turn), sin(turn), 0.f);
    float3 across = float3(along.y, -along.x, 0.f);
    float3 up = float3(0, 0, 1);
    float3 key = normalize(.46f * up + along);
    float3 normal = cross(across, key);
    float plane = dot(R, normal) + .20f * dot(p, along) + .14f;
    float front = smoothstep(-.44f, .54f, dot(key, R));
    float soft = strip(plane, 6.8f) * front;
    float sharp = strip(plane, 48.f) * front;
    float opposite = strip(dot(R, .89f * across + .457f * up) + .31f + .16f * p.y, 11.f);
    float slope = length(N.xy);
    float ridge = strip(N.z - .76f, 19.f);
    float tilt = max(.033f, abs(facing));
    float rim = strip(tilt - .065f, 13.f);
    float glancing = power(1.f - tilt, 3.45f);
    float2 cuts = abs(float2(dot(across, N), dot(along, N)));
    float bright = power(dot(N, key), 1.48f);
    float thin =
        (.11f + .89f * slope) * (.21f * soft + 1.72f * sharp + 1.37f * ridge * bright + .25f * opposite);
    float3 hot = float3(2.84f, 1.36f, .123f);
    float3 light = float3(2.21f, 1.83f, .96f);
    float3 metal = mix(hot, light, saturate(.73f * sharp + .45f * rim + .38f * opposite + .41f * bright));
    float3 midnight = float3(.010f, .105f, .206f);
    float dark = .012f + .33f * bright + .86f * soft + .22f * opposite + .15f * ridge;
    float3 reflection = metal * (.38f * thin + .008f * glancing + .29f * rim * slope + .121f * bright);
    bed = bed * float3(.073f, .24f, .41f) + .027f * reflected + .054f * reflection +
          midnight * (.042f * glancing + .034f * opposite);
    float3 weave = wire * (.268f + .97f * dark) + metal * (.035f + .68f * thin + .25f * rim);
    wire = weave;
    shine = metal;
    spec *= .46f + 1.67f * cuts + .51f * soft;
    glint = glint * .76f + 1.27f * thin + .74f * rim;
    fall *= (.82f + .18f * power(1.f - slope, .38f)) * (1.f - .29f * s.insert.z * (1.f - slope));
}
} // namespace atelier
