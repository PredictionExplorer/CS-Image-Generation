// Measure the isolated stroke layer before compositing. This deliberately
// includes same-body self-crossings and uses a short window on the sensor.
// A geometric mean line width inferred from a final image is unreliable
// where the grid, the three trails and stellar highlights coincide.
namespace metrology {
constexpr int ticks = 128, perFrame = 6 * ticks;
static_assert(perFrame % 64 == 0);

struct Reading {
    double age;
    double length;
};
struct Summary {
    double integral = 0, track = 0, effective = 0, span = 0, peak = 0;
    int valid = 0;
    void add(float4 measure, double ds, double pixels, double scale) {
        check(std::isfinite(measure.x + measure.y + measure.z + measure.w) && measure.x >= 0,
              "Invalid trail energy");
        integral += measure.x * ds * pixels;
        peak = std::max(peak, double(measure.z));
        if (measure.z < .032 || measure.x < .07 * scale)
            return;
        valid++;
        effective += measure.y * ds * pixels;
        span += 2. * measure.w * ds * pixels;
        track += ds;
    }
    void write() const {
        std::printf(",%d,%.5f,%.5f,%.5f,%.5f,%.6f", valid, track, integral,
                    effective / std::max(1.e-10, track), span / std::max(1.e-10, track), peak);
    }
};

template <class Renderer> void measure(Renderer& r, int step) {
    const auto& rig = r.shot;
    check(rig.look == atelier::Folio && step > 0 && step <= 60, "Use Folio and a valid frame stride");
    const int frames = (Shot::N + step - 1) / step;
    const int count = frames * perFrame;
    const double width = rig.w, height = rig.h, native = 3456. / width;
    // Match the working-copy lens at every sensor pitch. A fixed 64-texel
    // cross section would cut the fine outer strands off on the larger plates.
    const double scale = width / 1296.;
    const int radius = std::max(1, int(std::round(64. * scale)));
    const double guard = radius + 1.;
    std::vector<float4> axes(count), measurements(count);
    std::vector<Reading> samples(count);
    std::vector<Scene> scenes;
    auto sensor = [&](auto q) {
        return folio::Point{(1. + q.x) * .5 * width, (height - q.y * width) * .5};
    };
    for (int f = 0; f < frames; f++) {
        const Scene scene = rig.evaluate(Shot::seconds(f * step));
        scenes.push_back(scene);
        std::array<folio::Point, 3> heads;
        std::array<double, 3> radii;
        for (int k = 0; k < 3; k++) {
            auto q = rig.project(scene, k);
            heads[k] = sensor(q);
            radii[k] = rig.radius(scene, rig.at(scene.plate.w, k).w) * q.inv * width * .5;
        }
        for (int pass = 0; pass < 2; pass++) {
            Scene s = scene;
            if (pass) {
                if (s.engraving.x <= 0)
                    continue;
                s.light.x = (s.plate.w - s.clock.y) * s.paper.x / s.clock.z;
            }
            for (int k = 0; k < 3; k++) {
                for (int j = 0; j < ticks; j++) {
                    double u = (j + .5) * .94 / ticks;
                    auto p = sensor(rig.project(s, k, float(u)));
                    if (std::min({p.real(), p.imag(), width - p.real(), height - p.imag()}) < guard)
                        continue;
                    bool hidden = false;
                    for (int m = 0; m < 3; m++)
                        hidden |= std::abs(p - heads[m]) < radii[m] + 3. * scale;
                    if (hidden)
                        continue;
                    double h = .15 / ticks;
                    auto tangent =
                        sensor(rig.project(s, k, float(u + h))) - sensor(rig.project(s, k, float(u - h)));
                    double arc = std::abs(tangent);
                    if (arc < 1.e-5)
                        continue;
                    int index = f * perFrame + (3 * pass + k) * ticks + j;
                    axes[index] = {float(p.real() / width), float(p.imag() / height),
                                   float(-tangent.imag() / (arc * width)),
                                   float(tangent.real() / (arc * height))};
                    samples[index] = {u, arc * native * .94 / .30};
                }
            }
        }
    }
    const GLuint sampler = program({"section.comp"});
    auto directions = buffer(count * sizeof(float4), axes.data());
    bindStorage(4, directions);
    auto values = buffer(count * sizeof(float4), nullptr);
    bindStorage(5, values);
    for (int f = 0; f < frames; f++) {
        const Scene& s = scenes[f];
        glNamedBufferSubData(r.camera, 0, sizeof(s), &s);
        r.begin(r.trailFB, r.optical);
        if (s.light.w > 0)
            r.brushes(s);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        r.optical.sample(0);
        glUseProgram(sampler);
        glUniform1i(0, f * perFrame);
        glUniform1i(1, ticks);
        glUniform1i(2, radius);
        glDispatchCompute(perFrame / 64, 1, 1);
    }
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(values, 0, count * sizeof(float4), measurements.data());
    checkGL("Stroke measurement");
    std::printf("frame,t,fresh,history,space0,space1,space2,impression");
    for (const char* group : {"all", "inner", "middle", "tip", "a", "b", "c"})
        for (const char* key : {"count", "length", "flux", "width", "span", "peak"})
            std::printf(",%s_%s", group, key);
    std::puts("");
    for (int f = 0; f < frames; f++) {
        const auto& s = scenes[f];
        int history = s.engraving.x > .25f;
        std::printf("%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d", f * step, s.design.filmTime, s.brush.y,
                    s.brush.z, s.spread.x, s.spread.y, s.spread.z, history);
        std::array<Summary, 7> summary{};
        for (int j = 0; j < 3 * ticks; j++) {
            int pos = f * perFrame + 3 * history * ticks + j;
            auto [u, arc] = samples[pos];
            if (!arc)
                continue;
            summary[0].add(measurements[pos], arc, native, scale);
            summary[4 + j / ticks].add(measurements[pos], arc, native, scale);
            summary[u < .25 ? 1 : u < .60 ? 2 : 3].add(measurements[pos], arc, native, scale);
        }
        for (const auto& entry : summary)
            entry.write();
        std::puts("");
    }
    glDeleteBuffers(1, &directions);
    glDeleteBuffers(1, &values);
    glDeleteProgram(sampler);
}
} // namespace metrology
