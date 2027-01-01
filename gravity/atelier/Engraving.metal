inline float3 printMark(float step, int k, device const float4* motion, constant Scene& s) {
    float3 mark = headPosition(step, k, motion, s);
    if (s.design.look == atelier::Folio && s.engraving.y >= 2.f && s.engraving.y < 4.f) {
        // A sheet impression: an earlier planar position deposited on the
        // present surface. Do not move a body's recorded centre to make this mark.
        mark.z = fabric::sample(mark.xy, s).z + .0015f;
    }
    return mark;
}
// Reproject the path from source time zero to the current instant using
// the same lens as the moving dots. Interval starts are fixed in orbit
// time. The last segment alone is shortened to follow the shutter.
vertex Ribbon engravingVertex(uint v [[vertex_id]], uint strand [[instance_id]],
                              constant Scene& s [[buffer(0)]], device const float4* motion [[buffer(1)]],
                              device const float4* ruler [[buffer(2)]]) {
    uint k = strand % 3;
    float lightTime = s.movement.w>0.f ? s.movement.x : s.design.filmTime;
    float stop = s.plate.w, start = s.clock.y;
    float stride = (s.clock.w - start) / float(atelier::InkSegments);
    float t0 = start + float(v / 6) * stride;
    const Ribbon hidden = {float4(2, 2, 0, 1), float2(0), 0, 1, 0, k, float2(0)};
    if (t0 >= stop || stop <= start)
        return hidden;
    float t1 = min(t0 + stride, stop);
    float age = 1.f - (t0 - start) / (stop - start);
    float frontier = 1.13f * s.engraving.y;
    if (s.design.look == atelier::Folio)
        frontier = s.paper.x;
    float weight = 1.f - smoothstep(frontier - .11f, frontier, age);
    if (weight <= 0.f)
        return hidden;
    float3 p = view(printMark(t0, k, motion, s), s);
    float3 q = view(printMark(t1, k, motion, s), s);
    if (min(p.z, q.z) <= .02f)
        return hidden;
    float2 aspect = float2(1.f, s.plate.y / s.plate.x);
    float2 a = p.xy / p.z * aspect;
    float2 b = q.xy / q.z * aspect;
    float2 difference = b - a;
    float len = length(difference);
    float2 tangent = len > 1.e-8f ? difference / len : float2(1, 0);
    float2 norm = float2(-tangent.y, tangent.x);
    float size = s.engraving.w * (.00125f + .00072f * sq(1.f - age));
    // The pen changes pressure as the projected arc turns. Each vertex
    // remains on the sampled orbit. A soft key scans the developed line.
    float pressure = 1.f;
    if (s.design.look == atelier::Folio) {
        float speed = len * 10000.f / (stride * s.plate.z);
        float dwell = 1.f - smoothstep(.043f, .35f, speed);
        float along = dot(tangent, float2(.44f, .898f));
        pressure = .51f + .57f * dwell + .61f * sq(along);
        float u = age / s.paper.x;
        // A thin blade on the upstroke gives way to a fuller downstroke.
        // Taper width as well as flux, even where the path ends in a bend.
        float taper = mix(1.f, .09f, smoothstep(.48f, .99f, u));
        size *= pressure * taper * (1.27f + .27f * cos(14.5f * u + float(k) + s.optics.z));
    }
    float2 pen = 0;
    float reach = size * 2.43f + 1.65f / s.plate.x;
    float2 uv = corners[v % 6] * float2(.5f * len + reach, reach);
    float2 screen = ((a + b) * .5f + tangent * uv.x + norm * uv.y) / aspect;
    float accent = exp(-sq((age - frontier + .1f) * 26.f));
    float light = s.engraving.x * weight * (.28f + .69f * powr(1.f - age, 1.66f) + .93f * accent);
    if (s.design.look == atelier::Quill)
        light *= .58f + .36f * sq(1.f - age);
    if (s.design.look == atelier::Reverie) {
        float fade = 1.f - smoothstep(s.design.signature == 41 ? .42f : .13f,
                                      s.design.signature == 41 ? .93f : .35f, age);
        float x = .46f * (a.x + b.x) + .22f * (a.y + b.y);
        float sheen = exp(-sq(4.f * (x - .67f * (lightTime - 23.f))));
        light = s.engraving.x * fade * (.47f + .41f * sq(1.f - age) + .87f * sheen);
    }
    if (s.design.look == atelier::Palimpsest || atelier::vesper(s.design.look)) {
        // A reading light follows the age of the line on the mesh.
        // Four bands of adjacent material respond at staggered times.
        bool longArcs = s.design.signature == 41;
        float length = longArcs ? .946f : .318f;
        if (s.design.look == atelier::Folio)
            length = s.paper.x;
        float history = 1.f - smoothstep(length * .50f, length, age);
        float stage = (lightTime - (longArcs ? 18.56f : 16.98f)) * .168f;
        if (s.design.look == atelier::Folio)
            stage = (lightTime - 18.45f) * .201f;
        float u = age / length;
        float lit = smoothstep(-.40f, .19f, stage - .68f * u);
        float glint = exp(-sq((stage - .26f - .81f * u) * 9.1f));
        float lines = .5f + .5f * cos(4.f * 3.14159265f * u + .56f * float(k));
        light = s.engraving.x * history * lit * (.73f + .39f * lines + 1.11f * glint) *
                (.62f + .44f * sq(1.f - age));
    }
    if (s.design.look == atelier::Folio) {
        float u = age / s.paper.x;
        float phase = dot(.5f * (a + b), float2(.84f, .41f)) + .26f * u;
        float key = exp(-sq(6.3f * (phase - .388f * (lightTime - 22.55f))));
        float glide = exp(-sq(13.f * (u - .216f * (lightTime - 19.42f))));
        light *= .48f + .34f * pressure + 1.93f * key + 1.37f * glide;
        light *= 1.f - smoothstep(.77f, .995f, u);
        if (s.engraving.y >= 3.f) {
            float r = dot(tangent, float2(.84f, .543f));
            float glint = exp(-sq(r * 8.3f));
            float pearl = exp(-sq((phase + .34f) * 15.1f));
            light = s.engraving.x * (1.f - smoothstep(.62f, .98f, u)) *
                    (.50f + .43f * sq(r) + 1.17f * glint + .56f * key + 1.47f * pearl);
        }
    }
    if (s.design.look == atelier::Gilt) {
        float position = (.50f * (a.x + b.x) + .25f * (a.y + b.y));
        // A moving pool of light picks out the lines already etched into
        // the plane. Damp the most distant history for the busier #47.
        float stopLine = 1.68f - 3.46f * s.engraving.x;
        float lit = smoothstep(-.45f, .45f, position - stopLine);
        float glint = exp(-sq((position - stopLine) * 5.4f));
        float history = s.design.signature == 47 ? 1.f - smoothstep(.156f, .273f, age) : 1.f;
        light =
            history * (.24f + .63f * sq(1.f - age)) * (.41f * glint + .68f * lit + .095f * s.engraving.x);
    }
    if (s.brush.x >= 1.f) {
        float scale = 1.f / ((stop - start) * s.paper.x);
        return filamentSegment(v, strand, t0, t1, (stop - t0) * scale, (stop - t1) * scale,
                               float3(a, 1.f / p.z), float3(b, 1.f / q.z), light, true, ruler, s);
    }
    return {float4(screen, 0, 1), uv, .5f * len, size, light, k, pen};
}
