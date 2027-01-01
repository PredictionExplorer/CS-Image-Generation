// The panorama comes from the replay, projected before the triangle
// transform. Sample explicitly by projected footprint to avoid shimmer
// at a grazing angle, or a seam at the longitude cut.
constexpr sampler chartFilter(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear,
                              mip_filter::linear);

namespace solar {
inline float3 trajectoryLeaf(texture2d<half> chart, float3 v, float mu, float pixels, int style, float time,
                             float seed, constant Scene& s) {
    using namespace gold;
    float azimuth = atan2(v.z, v.x);
    float latitude = asin(clamp(v.y, -1.f, 1.f));
    float2 mapUV = float2(.5f + azimuth * .15915494f, .5f + latitude * .31830989f);
    float stretch = rsqrt(max(.042f, 1.f - v.y * v.y));
    float mip = 651.9f * sqrt(stretch) / (pixels * max(.39f, mu));
    float lod = clamp(log2(max(1.f, mip)), 0.f, 10.f);
    float4 drawing = float4(chart.sample(chartFilter, mapUV, level(lod)));
    float3 strokes = drawing.rgb;
    float warmth = style == StarAtlas ? .46f : .75f;
    float3 foil = float3(2.42f, 1.08f, .19f);
    float3 color = float3(0);
    float wave = .5f + .5f * sin(.58f * time + .73f * seed);
    float3 axis = normalize(float3(cos(time * .21f + seed), .46f + wave * .22f, sin(time * .21f + seed)));
    float sheen = strip(dot(axis, v) - .32f, 8.42f);
    for (int k = 0; k < 3; ++k) {
        float3 ink = mix(s.color[k].rgb, foil, warmth);
        float shimmer = strip(dot(v, axis) + .33f - .14f * float(k), 31.f);
        float light = (.21f + .26f * wave + .87f * sheen + 1.53f * shimmer) * (.63f + .37f * mu);
        color += ink * strokes[k] * light;
    }
    float distance = smoothstep(14.f, 136.f, pixels);
    float strength = style == StarAtlas      ? 1.05f
                     : style == StarMeridian ? .42f
                     : style == StarEquinox  ? .134f
                                             : .32f;
    if (style >= StarAurelia) {
        // Let intersections catch a cut of white gold. The chart's RGB
        // stores the soft shoulders. Alpha contains the fine metal spine.
        float crossLight = strokes.x * strokes.y + strokes.y * strokes.z + strokes.z * strokes.x;
        float glint = .36f + .78f * sheen + 1.02f * sq(crossLight);
        float strengthOfCut = style == StarAurelia ? .86f : .46f;
        color = color * .32f + (foil + float3(.17f, .24f, .32f)) * drawing.a * glint * strengthOfCut;
        color *= s.stellar.z;
        strength = style == StarAurelia ? .42f : .28f;
    }
    if (style >= StarMeridian) {
        // A tiny glint follows the instantaneous bearing of each body
        // on its own inlaid curve. Subpixel marks conserve their energy.
        float3 points = float3(0);
        float width = sqrt(sq(.0091f) + sq(1.24f / pixels));
        for (int k = 0; k < 3; ++k) {
            float3 q = s.indices[k].xyz;
            float d = length(v - q);
            float core = strip(d, 1.f / width) * sq(.0091f / width);
            float heart = strip(d, 25.f);
            float wide = strip(d, 10.8f);
            float3 point = mix(s.color[k].rgb, float3(2.94f, 1.34f, .31f), .26f);
            points += s.indices[k].w * point * (4.8f * core + .183f * heart + .016f * wide);
            color += point * strokes[k] * (.64f * wide + .47f * strip(d, 4.86f));
        }
        color *= .39f + .72f * mu;
        color += points * (style == StarMeridian || style >= StarAurelia ? 1.46f : 1.02f);
        distance = smoothstep(.054f, .17f, 2.f * pixels / s.plate.x);
    }
    return color * distance * strength * (1.f - .64f * s.transit.x) * (.33f + .67f * mu);
}

inline float3 jewel(float3 n, float3 v, Weather a, Illumination light, float3 tint, float seed, float time,
                    float pixels, int style) {
    using namespace gold;
    float mu = n.z;
    float cool = smoothstep(.63f, 1.52f, tint.b);
    float3 depths = mix(float3(.268f, .009f, .003f), float3(.002f, .022f, .128f), cool);
    float3 crest = mix(float3(2.28f, .393f, .028f), float3(.028f, .49f, 1.86f), cool);
    float3 glass = mix(tint, crest, .43f);
    float3 peak = mix(float3(3.1f, 1.98f, .85f), float3(.85f, 2.42f, 3.28f), cool);
    float3 hottest = mix(float3(2.91f, 2.4f, 1.97f), float3(2.54f, 2.71f, 3.25f), cool);
    // Slow, broad jets carry an inset layer of bright, fine-scale gas.
    float3 pole = normalize(float3(cos(seed), .37f, sin(seed)));
    float3 flow = whirl(v, pole, -3.84f, .094f);
    float3 cell = spin(flow, 1.32f * flow.y + .24f * sin(4.4f * flow.y + seed));
    float mist = turbulence(cell * 2.61f + seed + .021f * time, 4);
    float lace = turbulence(cell * 8.68f + mist * 1.43f + .034f * time, 4);
    float flowline = cell.y + mist * .22f + lace * .075f;
    float level = .5f + .5f * sin(19.62f * flowline + 4.33f * mist + seed);
    float rim = strip(mist + .17f * lace, 22.f);
    float fog = saturate(.39f * a.stream + .27f * a.band + .21f * level + .18f + .26f * mist + .24f * lace);
    float contrast = smoothstep(.23f, .93f, fog);
    float weather = .69f * contrast + .23f * a.stream + .11f * a.granules;
    float fire = smoothstep(.36f, .95f, weather);
    float line =
        (.43f * a.boundary + .37f * a.jet + .26f * a.filament + .31f * rim) * (.24f + .76f * contrast);
    float3 body = mix(depths, glass, saturate(.039f + .95f * weather));
    body += peak * (.73f * fire + .77f * line) + hottest * (.62f * sq(fire) + .14f * a.cell * weather);
    float jet = power(level, 5.9f);
    body += crest * jet * (.047f + .21f * fire) + peak * .14f * a.filament;
    if (style == StarRadiant) {
        float2 grain = convectionCells(flow * 42.f + .59f * mist + lace * .21f);
        float warm = smoothstep(.0f, .19f, grain.y) * (.47f + .63f * a.stream);
        float sparkle = mix(.26f, warm, smoothstep(26.f, 232.f, pixels * mu));
        body = body * (.62f + .61f * sparkle) + tint * .44f * contrast +
               peak * sq(sparkle) * (.28f + .54f * weather) + hottest * .37f * sq(line);
    }
    if (style == StarNightfall) {
        float layer = smoothstep(.038f, .91f, a.band);
        float3 marble = mix(crest * .34f, tint, layer) + peak * .34f * line;
        body = mix(body, marble, .22f);
    }
    // A cool, deep limb separates the surface from its hot outer gas.
    float limb = .061f + .79f * power(mu, 1.71f);
    float core = power(mu, 4.7f) * (.21f + .46f * weather);
    float3 result = body * limb + mix(tint, peak, .31f) * core;
    result += depths * .24f + glass * strip(mu - .27f, 6.6f) * (.06f + .14f * contrast);
    result += light.diffuse * .038f + light.edge * .29f * power(1.f - mu, 3.58f);
    if (style >= StarMeridian) {
        // Hold pigment in the bright central whorl. Let the cooler and
        // warmer stars have different activity, right out to the limb.
        float edge = power(1.f - mu, 1.27f);
        float whorl = smoothstep(.023f, .88f, a.band + .39f * mist);
        float shadow = .64f + .33f * whorl + .16f * fire;
        float3 saturated = mix(float3(1.16f, .49f, .26f), float3(.38f, .91f, 1.23f), cool);
        float3 prism = mix(saturated, float3(1.f), .19f + .51f * fire);
        result *= prism * shadow * (.91f - .37f * edge);
        float feature = power(a.stream * .63f + line * .72f + .26f * a.granules, 3.3f);
        result += peak * (.56f * feature + .08f * rim) * (.16f + .94f * mu);
        result += hottest * .21f * core;
        float excess = max(0.f, max(result.r, max(result.g, result.b)) - 2.19f);
        result /= 1.f + excess * .153f;
    }
    if (style >= StarAurelia) {
        // At close range resolve smaller cells over the curved gas. Their
        // temperature varies with the local current. The widest views
        // integrate this microstructure into one constant area average.
        float detail = smoothstep(42.f, 242.f, pixels * max(.11f, mu));
        float3 q = flow * 93.f + .41f * mist + lace * .87f + seed + .068f * time;
        float2 cellPair = convectionCells(q);
        float boundary = strip(cellPair.y, 15.6f);
        float grain = turbulence(v * 132.4f + mist + 1.23f * lace + seed, 3);
        float thermal = (.37f - cellPair.x) + grain * .47f;
        float factor = 1.f + detail * (.167f + .236f * thermal - .28f * boundary);
        float pearl = power(a.band * .72f + .45f * level + .24f * grain, 4.22f);
        float3 spectrum = mix(float3(1.13f, .69f, .39f), float3(.59f, .96f, 1.23f), cool);
        float3 highlight = mix(crest, hottest, .52f);
        float colourMix = style == StarOpaline ? .72f : style == StarSable ? .31f : .54f;
        float3 pigment = mix(float3(1.f), spectrum, colourMix);
        float angle = powr(max(.0f, mu), .74f);
        float form = (.69f + .27f * angle) * (.91f + .15f * fire);
        result = result * pigment * form * factor;
        result += highlight * (.14f * pearl + .16f * line) * angle * detail;
        result += glass * power(1.f - mu, 5.1f) * (.037f + .073f * weather);
        if (style == StarOpaline) {
            float bands = smoothstep(.16f, .91f, a.band);
            float3 raised = mix(crest * .24f, tint, .16f + .79f * bands) * (.63f + .61f * weather);
            result = mix(result, (raised + peak * line) * limb, .26f);
        }
        float y = dot(result, float3(.22f, .67f, .11f));
        result *= 1.f / (1.f + .079f * max(0.f, y - 1.54f));
    }
    return result;
}

inline float3 enamelGlobe(float3 n, float3 v, Weather a, Illumination light, float seed, float time,
                          float pixels, int style, constant Scene& s) {
    using namespace gold;
    float mu = n.z;
    float3 bronze = float3(1.6f, .367f, .036f);
    float3 goldLeaf = float3(1.92f, .91f, .155f);
    float3 ink = float3(.00084f, .00138f, .0038f);
    float3 lapis = float3(.0032f, .0201f, .047f);
    float3 garnet = float3(.039f, .0082f, .0036f);
    float3 night = mix(ink, lapis, a.stream);
    float whirlpool = turbulence(v * 4.f + a.band * .43f + .011f * time, 4);
    float heat = sq(a.stream) * (.127f + .88f * sq(a.band));
    float fissure = .83f * a.boundary + .45f * a.jet + .16f * a.filament;
    float shadow = saturate(.51f + .42f * dot(n, normalize(float3(-.4f, .62f, .29f))) + .21f * whirlpool);
    float3 body = night * (.2f + .36f * shadow) + garnet * (.18f + .67f * heat);
    body += bronze * heat * (.057f + .39f * fissure);
    body += goldLeaf * sq(a.boundary) * (.026f + .041f * a.granules) * a.band;
    if (style == StarAtlas)
        body *= .31f;
    if (style == StarRadiant) {
        body += bronze * (.019f + .076f * heat + .46f * heat * fissure);
        body += goldLeaf * sq(a.jet) * a.stream * .033f;
    }
    float reflective = power(1.f - mu, 2.3f);
    float facing = smoothstep(.01f, .46f, mu);
    body *= .18f + .82f * power(mu, .49f);
    float grain = .58f + .52f * a.band;
    float3 key = light.diffuse * float3(.155f, .118f, .103f) * (.22f + .46f * sq(grain));
    body += key * facing;
    body += light.reflection * (.66f + .87f * reflective) * (.44f + .71f * a.stream);
    body += light.edge * .23f * reflective;
    body += reflectedWire(n, mu, pixels, seed, s) * (style == StarAtlas ? .24f : .63f);
    body += mix(garnet, lapis, a.band) * (.29f + .91f * heat) * strip(mu - .29f, 7.12f);
    if (style >= StarMeridian) {
        float near = smoothstep(.054f, .176f, 2.f * pixels / s.plate.x);
        float restraint = .37f + .55f * near;
        float backlight = s.transit.x;
        float daylight = (.12f + .69f * sq(a.band)) * (.43f + .85f * mu);
        float heatMap = smoothstep(.098f, .83f, heat + .31f * fissure);
        float3 ember = bronze * (.027f + .14f * fissure) * heatMap;
        float3 indigo = lapis * (.14f + .61f * sq(a.stream)) + .11f * ink;
        float3 mineral = mix(ember, indigo, style == StarSolstice ? .05f : .79f);
        float3 pearl = (.31f + .68f * mu) * min(body, float3(.25f, .18f, .16f)) * .39f;
        float3 bronzeEdge = goldLeaf * reflective * (.008f + .036f * heatMap);
        body = mineral * daylight + pearl + bronzeEdge;
        if (style == StarEquinox)
            body += ember * .71f + indigo * sq(a.band);
        if (style == StarSolstice)
            body += bronze * (.096f * sq(fissure) + .04f * a.jet) * heatMap;
        body += key * (.26f + .81f * shadow) * facing;
        body *= restraint * (1.f - .64f * backlight);
        body += light.reflection * (.34f + .87f * reflective) * grain * (1.f - .64f * backlight);
        body += light.edge * .16f * reflective;
        body += reflectedWire(n, mu, pixels, seed, s) * (.121f + .263f * grain);
        if (style >= StarAurelia) {
            float nearEdge = power(1.f - mu, 2.1f);
            float3 weather = whirlpool * float3(.001f, .003f, .007f);
            float3 coolCore = ink * .38f + lapis * sq(a.band) * .43f;
            float contrast = .27f + .68f * shadow + .32f * nearEdge;
            float etching = (.041f * sq(fissure) + .024f * a.jet) * (.26f + .74f * heat);
            float filigree = strip(whirlpool + .114f * a.granules, 96.f);
            float bright = style == StarSable ? .16f : style == StarAurelia ? .61f : .82f;
            body *= style == StarSable ? .31f : style == StarAurelia ? .56f : .63f;
            body += (coolCore + weather + bronze * etching + goldLeaf * filigree * .046f * heat) * contrast *
                    bright * near * (1.f - .66f * backlight);
            body +=
                light.reflection * (.17f + .51f * nearEdge) * (.053f + sq(a.band)) * (1.f - .66f * backlight);
            body += light.edge * .057f * nearEdge;
        }
        return body;
    }
    return body * (1.f - .76f * s.transit.x);
}
// Conjugate points on the two projected limbs. A finite pupil turns a
// tangent into a tiny rush of light. The contact point is computed from
// the same optical radii used by the vertex shader. Weight both cusps
// continuously, including the instant they merge or separate.
inline float3 contactLight(float2 p, int k, float pixels, float r, constant Scene& s) {
    using namespace gold;
    if (s.transit.w <= 0.f || r > 2.12f || r < .49f)
        return float3(0);
    float3 a = view(float3(s.contact[k].xy, 0), s);
    float2 aspect = float2(1.f, s.plate.y / s.plate.x);
    float pix = 1.f / pixels;
    float3 light = float3(0);
    for (int j = 0; j < 3; ++j) {
        if (j == k)
            continue;
        float3 b = view(float3(s.contact[j].xy, 0), s);
        float scale = s.plate.x / (2.f * pixels);
        float2 vector = (b.xy / b.z - a.xy / a.z) * aspect * scale;
        float distance = length(vector);
        float other =
            radiusOf(s.contact[j].w) * s.light.z * (.55f * s.plate.z + .414f) * scale / max(.001f, b.z);
        if (distance < .022f || distance > other + 1.1f || b.z <= a.z)
            continue;
        float abscissa = (1.f + sq(distance) - sq(other)) / (2.f * distance);
        float visible = 1.f - smoothstep(.93f, 1.105f, abs(abscissa));
        float height = sqrt(max(.0001f, 1.f - sq(abscissa)));
        float2 u = vector / distance, v = float2(-u.y, u.x);
        float event = s.transit.w * smoothstep(.022f, .18f, distance) * smoothstep(.0f, .051f, b.z - a.z);
        float3 tint = mix(s.color[j].rgb, float3(2.48f, 1.83f, 1.11f), .65f);
        for (int side = 0; side < 2; ++side) {
            float sign = side == 0 ? 1.f : -1.f;
            float2 cusp = u * clamp(abscissa, -1.f, 1.f) + sign * v * height;
            float2 d = p - cusp;
            float width = sqrt(sq(.0039f) + sq(.81f * pix));
            float halo = strip(length(d), 11.1f);
            float core = strip(length(d), 1.f / (.016f + pix));
            float2 arm = float2(dot(d, float2(.995f, .10f)), dot(d, float2(-.10f, .995f)));
            float star = strip(arm.y, 1.f / width) * exp(-abs(arm.x) * 6.71f) +
                         .51f * strip(arm.x, 1.f / width) * exp(-abs(arm.y) * 9.2f);
            float heat = .41f + .58f * power(.5f + .5f * dot(cusp, float2(.422f, .906f)), 2.26f);
            float peak = 1.f + 1.66f * sq(abscissa);
            light += tint * heat * event * visible * peak *
                     (1.14f * core + .129f * halo + .43f * star * .0049f / width);
        }
    }
    return light * smoothstep(.49f, .81f, r) * (1.f - smoothstep(1.71f, 2.12f, r));
}

// A thin, glowing core, a much broader, dimmer envelope and a faint stream
// of gas share a single rotating foot. The hair moves with the spherical
// surface rather than being a 2D radial blur of the light underneath.
inline float3 starWind(float2 dir, float h, float seed, float phase, float time, float3 tint,
                       constant Scene& s) {
    using namespace gold;
    float3 foot = spin(cameraToSheet(float3(dir, 0), s), phase);
    float3 pole = normalize(float3(cos(seed), .51f, sin(seed)));
    float3 tangent = cross(foot, pole);
    float latitude = dot(foot, pole);
    float3 v = foot + .13f * tangent * h + .081f * pole * h * latitude;
    float t = .08f * time;
    float low = turbulence(v * 5.36f + seed + .12f * t, 3);
    float streamer = turbulence(v * 22.8f + .43f * low + seed - h * .48f + t * .47f, 3);
    float flare = power(.61f + .84f * low + .76f * streamer, 3.74f);
    float hair = lattice(v * 107.3f + .85f * low + .46f * streamer + t * .74f - h);
    float wind = power(.82f * hair + .42f * streamer + .11f, 3.f);
    float glow = .027f * exp(-h * 4.86f) + (.11f + .44f * wind) * exp(-h * 14.7f);
    float rays = (.029f + .27f * wind) * exp(-h * 4.32f) * (.5f + 1.11f * sq(latitude));
    return tint * flare * (glow + rays) * (1.f - smoothstep(.63f, 1.43f, h));
}
} // namespace solar
