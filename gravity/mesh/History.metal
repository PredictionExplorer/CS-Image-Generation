// A three-channel exposure in coordinates of Triangle's moving sheet.
// Rebuild from the recorded history at every shutter instant. Random access,
// simultaneous crossings, and the pre-roll are all deterministic.
namespace weave {
struct Mark {
    float4 pos [[position]];
    float2 uv;
    float length, fade;
    uint body [[flat]];
};
inline float3 pigment(uint k) {
    if (k == 0)
        return float3(.39, .068, .039);
    if (k == 1)
        return float3(.020, .11, .23);
    return float3(.72, .35, .053);
}
inline float3 sampleHistory(texture2d<half> memory, float2 p) {
    float2 uv = .5f + p * float2(1, -1) * (.5f / historyExtent());
    return float3(memory.sample(linearClamp, uv, level(0)).rgb);
}
} // namespace weave

kernel void historyProbe(texture2d<half> memory [[texture(0)]], constant float4* points [[buffer(0)]],
                         device float* results [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float4 q = points[i];
    results[i] = weave::sampleHistory(memory, q.xy)[int(q.z)] / q.w;
}
vertex weave::Mark imprintVertex(uint v [[vertex_id]], uint k [[instance_id]],
                                 constant Scene& s [[buffer(0)]],
                                 device const float4* motion [[buffer(1)]]) {
    float step = s.clock.z * s.material.response.z / float(weave::HistorySegments);
    float time = s.plate.w - float(v / 6) * step;
    float2 a = atStep(motion, time, k, s).xy, b = atStep(motion, time - step, k, s).xy;
    float2 delta = b - a;
    float len = length(delta), age = (float(v / 6) + .5f) / float(weave::HistorySegments);
    float2 t = len > 1e-7f ? delta / len : float2(1, 0);
    float2 local = corners[v % 6] * float2(.5f * len + .12f, .12f);
    float2 xy = (a + b) * .5f + t * local.x + float2(-t.y, t.x) * local.y;
    float weight = exp(-age * 1.5f) * (1.f - smoothstep(.55f, 1.f, age));
    return {float4(xy / weave::historyExtent(), 0, 1), local, .5f * len, weight, k};
}
fragment half4 imprintFragment(weave::Mark m [[stage_in]]) {
    float d2 = sq(max(abs(m.uv.x) - m.length, 0.f)) + sq(m.uv.y);
    half4 result = 0;
    result[m.body] = half((.75f * exp(-d2 * 880.f) + .25f * exp(-d2 * 305.f)) * m.fade);
    return result;
}

fragment half4 weaveTrails(Quad q [[stage_in]], constant Scene& s [[buffer(0)]],
                           texture2d<half, access::read> optical [[texture(1)]]) {
    float3 hits = float3(optical.read(uint2(q.pos.xy)).rgb);
    float a = saturate(hits.r + hits.g + hits.b);
    if (s.material.wire.x == weave::Porcelain) {
        float3 ink = hits.r * weave::pigment(0) + hits.g * weave::pigment(1) + hits.b * weave::pigment(2);
        float density = 1.f - powr(1.f - a, 1.6f);
        return half4(half3(ink * .87f * density / max(.001f, a)), half(density));
    }
    float3 light = hits.r * s.color[0].rgb + hits.g * s.color[1].rgb + hits.b * s.color[2].rgb;
    return half4(half3(light + min(hits.r + hits.g + hits.b, 1.f) * light * .28f), half(.42f * a));
}
