// A second family of surfaces. The grain, mantle and chromosphere occupy
// different depths. All variation is in the local rotating sphere frame.

// Two closest jittered sites in a 3D cell lattice, sampled on the sphere.
// Keep the noise field continuous over the poles. The difference between
// distances makes the fine dark lanes that separate convection cells.
inline float2 convectionCells(float3 p) {
    float3 cell = floor(p), uv = fract(p);
    float near = 8.f, next = 8.f;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                float3 offset = float3(float(x), float(y), float(z));
                uint3 grid = uint3(int3(cell + offset));
                uint key = grid.x + 6383u * grid.y + 12705199u * grid.z;
                float3 jitter = float3(hash(key + 17u), hash(key + 17u * 31u), hash(key + 81173u));
                float3 delta = offset + .21f + .58f * jitter - uv;
                float d = dot(delta, delta);
                next = min(next, max(near, d));
                near = min(near, d);
            }
    return float2(sqrt(near), sqrt(next) - sqrt(near));
}

inline float3 burningStar(float3 n, float3 v, Weather weather, Illumination light, float3 tint, float seconds,
                          float seed, float pixels, int style) {
    using namespace gold;
    float mu = n.z;
    float foot = pixels * max(.12f, mu);
    float cool = smoothstep(.52f, 1.51f, tint.b);
    float3 ruby = float3(1.12f, .072f, .009f);
    float3 sapphire = float3(.009f, .095f, .46f);
    float3 base = mix(ruby, sapphire, cool);
    float3 amber = mix(float3(2.31f, .84f, .14f), float3(.14f, 1.24f, 2.58f), cool);
    float3 white = mix(float3(2.54f, 2.16f, 1.46f), float3(1.78f, 2.54f, 2.87f), cool);
    float age = .125f * seconds;
    float3 flow = whirl(v, normalize(float3(cos(seed + .63f), .13f, sin(seed + .63f))), 2.68f, .136f);
    float3 q = flow * 2.41f + float3(seed, 17.05f, .14f * age);
    float3 wind = float3(turbulence(q, 4), turbulence(q.zxy + 15.2f, 4), turbulence(q.yzx + 8.1f, 4));
    float3 vortex = flow + .113f * cross(flow, wind);
    float spat = turbulence(vortex * 5.14f + wind * .96f + age * .18f, 4);
    float eddy = turbulence(vortex * 17.f + 1.83f * wind + spat * .87f, 4);
    float ridge = spat + .29f * eddy;
    float3 cloud = vortex + .096f * wind + .012f * eddy;
    float2 cells = convectionCells(cloud * 53.f + age * .25f);
    float grain = 1.f - smoothstep(.15f, .82f, cells.x);
    float net = 1.f - smoothstep(.006f, .103f, cells.y);
    float detail = smoothstep(35.f, 188.f, foot);
    float micro = mix(.44f, grain - .56f * net, detail);
    float waves = .42f * weather.band + .58f * weather.stream;
    float stripe = strip(ridge - .047f, 13.f) + .37f * strip(ridge - .111f, 28.f);
    float ribbon = strip(ridge + .148f, 32.f) + .41f * strip(ridge + .173f, 43.f);
    float high = weather.filament * .64f + weather.jet * .47f;
    float hot =
        saturate(.18f + .53f * waves + .66f * spat + .39f * eddy + .39f * micro + .26f * weather.granules);
    // The brightness of the cooler shelf follows the same circulating
    // field, so its reflected light reads through the hottest filaments.
    float3 deep = mix(base, tint, .23f) * (.23f + .39f * hot);
    float3 lightColor = mix(amber, tint, .52f);
    float3 fire = mix(deep, lightColor * (.36f + .84f * hot), smoothstep(.12f, .83f, hot));
    float spotted = smoothstep(-.33f, -.13f, ridge - .11f * wind.y);
    fire *= .29f + .71f * spotted;
    float peak = power(hot, 4.12f);
    float core = (.42f + 1.38f * peak) * (.45f + .55f * hot);
    float plume = (.46f * stripe + .36f * ribbon) * (.10f + 1.1f * sq(waves));
    float granular = (.143f * weather.cell + .38f * high + .29f * weather.boundary) * (.19f + hot);
    fire += white * (.71f * peak + .49f * plume + .51f * granular) + tint * (.26f * plume + .23f * high);
    fire += white * .16f * core;
    if (style == StarBoreal)
        fire = mix(fire, mix(base * .42f, tint, weather.band) + white * .31f * high, .23f);
    if (style == StarGilded)
        fire += amber * sq(stripe) * (.16f + .14f * hot);
    // Geometric falloff at the photosphere and a deeper luminous layer.
    float curvature = .043f + .877f * power(mu, 1.83f);
    float gleam = power(mu, 4.1f) * (.42f + .28f * waves);
    float3 radiance = fire * curvature + mix(tint, white, .41f) * gleam;
    radiance += light.diffuse * .047f + light.edge * .29f * power(1.f - mu, 3.68f);
    radiance += tint * (.043f + .07f * hot) * smoothstep(.36f, .97f, 1.f - mu);
    return radiance;
}

// Integrate along the visible length of a transparent shell. Use true
// directions to both companion centres, not the surface-contact offsets.
// This is artistic single scattering with a finite stellar light source.
inline float3 limbScatter(int k, float2 point, float r, float mu, constant Scene& s) {
    float r2 = r * r;
    float zmax = sqrt(max(0.f, 1.127f * 1.127f - r2));
    float zmin = r <= 1.f ? mu : -zmax;
    float spacing = (zmax - zmin) / 8.f;
    float3 scattering = float3(0);
    for (int j = 0; j < 3; ++j) {
        if (j == k)
            continue;
        float3 separation = float3(s.contact[j].xy - s.contact[k].xy, 0);
        float d = length(separation);
        float radius = radiusOf(s.contact[j].w) * s.light.z * (.55f + .414f / s.plate.z);
        float3 light = atelier::starAxes(separation / max(d, .0001f), s, 0.f);
        float3 tint = s.color[j].rgb;
        float soft = clamp(radius / max(.0001f, d), .025f, .41f);
        float forward = gold::power(-light.z, 8.f);
        float strength = smoothstep(.0002f, .007f, d) * (.27f + .79f / (1.f + 4.1f * d * d));
        float3 gas = mix(float3(.051f, .39f, 1.32f), tint, .64f);
        float3 fleck = mix(float3(2.4f, 1.48f, .61f), tint, .27f);
        float2 integral = float2(0);
        for (int i = 0; i < 8; ++i) {
            float z = zmin + (float(i) + .5f) * spacing;
            float3 pos = float3(point, z);
            float radiusNow = length(pos);
            float above = max(0.f, radiusNow - 1.f);
            float horizon = sqrt(max(0.f, sq(radiusNow) - 1.f));
            float sun = dot(light, pos);
            float visible = smoothstep(-soft, soft, sun + horizon);
            float hot = smoothstep(.07f, .6f, sun + .36f);
            float blue = exp(-above * 44.f) * (.21f + .79f * hot);
            float gold = exp(-above * 130.f) * (.12f + .88f * forward);
            integral += visible * float2(blue, gold) * spacing;
        }
        scattering += strength * (gas * .53f * integral.x + fleck * 1.28f * integral.y);
    }
    return scattering * (1.f - smoothstep(1.085f, 1.127f, r));
}

// An emission curtain at magnetic latitude, above the opaque sphere.
// The thin layers are evaluated on a curved ray on both sides of the
// silhouette. A fixed stratified integral keeps the lights steady in film.
inline float3 polarVeil(float2 point, float mu, float r, float phase, float seed, float time, float pixels,
                        constant Scene& s) {
    using namespace gold;
    float3 pole = normalize(float3(.53f * sin(seed * .76f), .67f, .65f * cos(seed * 1.78f)));
    float zmax = sqrt(max(0.f, 1.179f * 1.179f - r * r));
    float zmin = r <= 1.f ? mu : -zmax;
    float dt = (zmax - zmin) / 12.f;
    float3 top = float3(.32f, .062f, .76f);
    float3 low = float3(.019f, 1.19f, .88f);
    float3 color = float3(0);
    float t = time * .15f;
    for (int j = 0; j < 12; ++j) {
        float z = zmin + (float(j) + .5f) * dt;
        float3 local = spin(cameraToSheet(float3(point, z), s), phase);
        float distance = length(local);
        float3 n = local / max(.00001f, distance);
        float height = max(0.f, distance - 1.f);
        float latitude = abs(dot(n, pole));
        if (latitude < .46f || latitude > .975f)
            continue;
        float3 anchor = n + height * .67f * cross(n, pole);
        float ripple = turbulence(anchor * 4.1f + .14f * t + seed, 3);
        float twist = lattice(anchor * 9.7f + ripple * 2.15f + .13f * t);
        float band = .747f + .243f * ripple + .055f * (twist - .5f) - .32f * height;
        float width = .014f + height * .058f + 1.f / max(16.f, pixels);
        float light = strip(latitude - band, 1.f / width) + .27f * strip(latitude - band + .051f, 31.f);
        float ray = lattice(anchor * 35.1f + twist * .4f - t * .34f);
        float haze = (.18f + 1.47f * sq(ray)) * smoothstep(.0f, .041f, height) * exp(-height * 21.6f);
        float shimmer = .61f + .39f * sin(5.4f * twist + 2.3f * t + seed);
        color += mix(low, top, smoothstep(.036f, .118f, height)) * haze * light * dt * shimmer;
    }
    return color * (1.f - smoothstep(1.084f, 1.179f, r));
}

inline float3 shadowGlobe(float3 n, float3 local, Weather a, Illumination light, float pixels, float seed,
                          float seconds, int style, constant Scene& s) {
    using namespace gold;
    float mu = n.z;
    float thin = power(1.f - mu, 2.9f);
    float deep = smoothstep(.11f, .93f, mu);
    float3 copper = float3(1.54f, .383f, .027f);
    float3 amber = float3(2.87f, 1.42f, .219f);
    float3 ink = float3(.0014f, .0024f, .0069f);
    float3 sea = float3(.0031f, .021f, .061f);
    float base = style == StarBoreal ? .29f : .071f;
    float tau = seed + seconds * .082f;
    float3 v = spin(local, .49f * sin(local.y * 3.9f + tau));
    float3 q = v * 3.18f + seed;
    float d = turbulence(q + .33f * a.band, 5);
    float mixin = turbulence(v * 13.f + d * 1.96f + a.band * .23f, 3);
    float veins = strip(d + .22f * mixin, 37.f) + .41f * strip(d + .22f * mixin - .034f, 73.f);
    float thinGold = a.boundary * (.19f + .96f * power(a.band, 3.f)) + .37f * a.jet + .086f * a.filament;
    float flame = power(.61f * a.stream + .49f * a.band, 2.42f);
    float land = smoothstep(-.24f, .12f, d + .43f * mixin);
    float3 stone = mix(ink, sea, .24f + .69f * a.stream);
    float3 planet = stone * (.18f + .94f * sq(a.band) + .57f * land);
    float embers = .029f + .71f * flame;
    float day = .12f + .88f * deep;
    float shade = smoothstep(-.18f, .95f, dot(n, normalize(float3(-.53f, .67f, .41f))));
    float map = (.017f + .066f * thinGold + .15f * veins + .19f * a.boundary) * embers;
    planet += copper * map * day * (.46f + .54f * shade);
    planet += amber * sq(veins) * sq(flame) * .17f;
    if (style == StarBoreal) {
        planet = planet * .38f + sea * sq(a.band) * .49f;
        planet += float3(.010f, .027f, .11f) * thin;
    }
    if (style == StarGilded) {
        // Golden seams trace the cooling front on polished volcanic glass.
        float2 cells = convectionCells(v * 7.26f + 1.81f * d + .41f * mixin);
        float seam = strip(cells.y, 29.f) * (.23f + .77f * land);
        planet = mix(planet, copper * (.023f + .16f * flame + .035f * a.filament), .41f);
        planet += amber * seam * (.12f + .47f * flame) * day;
        planet += copper * thinGold * (.16f + .24f * flame) * day;
    }
    float3 reflection = reflectedWire(n, mu, pixels, seed, s);
    float3 highlights = (.39f + 1.39f * thin) * light.reflection;
    planet *= .72f + .28f * mu;
    planet += reflection * (.14f + .32f * land) + highlights * (.43f + .63f * land);
    planet += light.diffuse * float3(.23f, .18f, .155f) * (base + .42f * sq(a.band) + .098f * land);
    planet += light.edge * (.13f * thin + .061f * strip(mu - .293f, 6.49f));
    return planet * (1.f - .79f * s.transit.x);
}
