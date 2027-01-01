// Headless OpenGL backend for Gravity's moving sheets and gold films.
// Inputs and CLI are compatible with the Metal experiment, including
// report/audit modes. The production Rust renderer is independent.
#include "Program.h"
#include "Scout.h"
#include "../Shots.h"
#include "../atelier/Dust.h"
#include "../folio/StillDust.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <regex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace {
using namespace linuxgl;
constexpr int slots = 3;
static_assert(sizeof(Scene) == 832 && sizeof(debris::Exposure) == 48);

std::string env(const char* name, const char* fallback = "") {
    const char* q = std::getenv(name);
    return q && *q ? q : fallback;
}

template <class T> T parse(std::string_view text) {
    T result{};
    const auto [p, status] = std::from_chars(text.data(), text.data() + text.size(), result);
    check(status == std::errc{} && p == text.data() + text.size() && std::isfinite(result),
          "Invalid number");
    return result;
}

struct Recording {
    std::vector<float4> data;
    Shot shot;
    Recording(int id, int w, int h, Surface mode, std::string_view name, const weave::Preset* style) {
        const std::string stem = "output/work/" + std::to_string(id);
        std::ifstream file(stem + ".f32", std::ios::binary | std::ios::ate);
        check(file.good(), "Missing replay " + stem);
        auto size = static_cast<size_t>(file.tellg());
        check(size % (3 * sizeof(float4)) == 0 && size >= 3000000 * sizeof(float4) && size < 200000000,
              "Bad replay length");
        data.resize(size / sizeof(float4));
        file.seekg(0);
        check(bool(file.read(reinterpret_cast<char*>(data.data()), size)), "Short replay");
        const int last = int(data.size() / 3) - 1, first = last - 999999;
        std::ifstream info(stem + ".json");
        std::stringstream header;
        header << info.rdbuf();
        auto text = header.str();
        for (auto [key, value] :
             std::array<std::pair<const char*, int>, 3>{{{"steps", 1000000}, {"id", id}, {"pre", first}}}) {
            auto pattern =
                std::regex(std::string("\"") + key + "\"\\s*:\\s*" + std::to_string(value) + "\\b");
            check(std::regex_search(text, pattern), "Replay metadata mismatch");
        }
        shot.look = atelier::baseLook(name);
        shot.coda = atelier::codaFor(name);
        check(shot.coda == atelier::Coda::Original ||
                  (id == 47 && mode == Triangle && style == weave::select("Passage")),
              "Codas require the Vesper camera on #47");
        shot.prepare(id, first, last, w, h, data.data(), mode, style);
    }
};

struct Texture {
    GLuint id = 0;
    int w = 0, h = 0;
    void create(int width, int height, GLenum format = GL_RGBA16F) {
        w = width;
        h = height;
        glCreateTextures(GL_TEXTURE_2D, 1, &id);
        glTextureStorage2D(id, 1, format, w, h);
        glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        checkGL("Allocate linear image");
    }
    void sample(int unit) const { glBindTextureUnit(unit, id); }
    void image(int unit, GLenum mode = GL_WRITE_ONLY) const {
        glBindImageTexture(unit, id, 0, GL_FALSE, 0, mode, GL_RGBA16F);
    }
    void dispatch() const {
        glDispatchCompute((w + 15) / 16, (h + 15) / 16, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
};

GLuint buffer(GLsizeiptr bytes, const void* data = nullptr, GLbitfield flags = 0) {
    GLuint obj;
    glCreateBuffers(1, &obj);
    glNamedBufferStorage(obj, bytes, data, flags);
    checkGL("Allocate buffer");
    return obj;
}
GLuint uploadParticles(const Shot& shot) {
    const int number = shot.number;
    std::string path = "output/work/atelier/" + std::to_string(number) + "-dust.f32";
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "Missing tracer data");
    const size_t bytes = sizeof(float4) * size_t(debris::Words);
    struct stat info{};
    check(!fstat(fd, &info) && size_t(info.st_size) == bytes, "Incorrect tracer length");
    void* data = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    check(data != MAP_FAILED, "Cannot map tracer data");
    auto windows = photography::stillDust(static_cast<const float4*>(data), shot.photographs);
    // Mesa's software backend guarantees 128 MiB per storage block.
    // A full film's 546 MiB tracer cache is an unfiltered float table.
    // A rectangular texture keeps the interpolation bit-for-bit explicit.
    constexpr int width = 8192;
    const auto* src = windows.empty() ? static_cast<const float4*>(data) : windows.data();
    const size_t count = windows.empty() ? size_t(debris::Words) : windows.size();
    const int rows = int(count / width), last = int(count % width);
    Texture cache;
    cache.create(width, rows + (last != 0), GL_RGBA32F);
    if (rows)
        glTextureSubImage2D(cache.id, 0, 0, 0, width, rows, GL_RGBA, GL_FLOAT, src);
    if (last)
        glTextureSubImage2D(cache.id, 0, 0, rows, last, 1, GL_RGBA, GL_FLOAT, src + size_t(rows) * width);
    const auto obj = cache.id;
    checkGL("Read tracer table");
    munmap(data, bytes);
    return obj;
}

void awaitFence(GLsync sync) {
    GLenum status = GL_TIMEOUT_EXPIRED;
    while (status == GL_TIMEOUT_EXPIRED)
        status = glClientWaitSync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ULL);
    check(status != GL_WAIT_FAILED, "Software renderer did not complete");
    glDeleteSync(sync);
}
void bindStorage(int unit, GLuint id) {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, unit, id);
}

void audit(const Recording& data, int w, int h, int shutter) {
    const auto& shot = data.shot;
    check(shot.support.active(), "Audit requires a moving sheet");
    const int count = shot.sampleCount(shutter);
    std::vector<Scene> scenes(count);
    std::vector<float4> delta(3 * count);
    shot.auditScenes(scenes.data(), shutter);
    bindStorage(1, buffer(data.data.size() * sizeof(float4), data.data.data()));
    bindStorage(4, buffer(count * sizeof(Scene), scenes.data()));
    auto result = buffer(delta.size() * sizeof(float4));
    bindStorage(5, result);
    glUseProgram(program({"contactCheck.comp"}));
    glUniform1i(0, 3 * count);
    glDispatchCompute((3 * count + 63) / 64, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(result, 0, delta.size() * sizeof(float4), delta.data());
    checkGL("Contact audit");
    double error = 0;
    for (auto v : delta) {
        const double px = std::hypot(v.x * w * .5, v.y * h * .5);
        check(px < .01 && v.z < .00001f && v.w == 1.f,
              "Contact displacement outside the allowed error: " + std::to_string(px));
        error = std::max(error, px);
    }
    const char* name = shot.look != atelier::Untreated   ? atelier::nameOf(shot.look).data()
                       : shot.finish                     ? shot.finish->name.data()
                       : shot.support.kind() == Triangle ? "Triangle"
                                                         : "Elastic";
    std::printf("{\"id\":%d,\"surface\":\"%s\",\"contactChecks\":%d,\"maxContactErrorPx\":%.10g}\n",
                shot.number, name, 3 * count, error);
}

// The software renderer writes a different mapped frame in each slot. The CPU may
// read only after the matching fence, before the next use of that slot.
struct Readback {
    GLuint pixels = 0, invalid = 0;
    const void* raw = nullptr;
    const GLuint* flags = nullptr;
    GLsync fence = nullptr;
    void allocate(size_t bytes) {
        constexpr GLbitfield mode = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        pixels = buffer(bytes, nullptr, mode | GL_CLIENT_STORAGE_BIT);
        const GLuint zero = 0;
        invalid = buffer(sizeof(GLuint), &zero, mode);
        raw = glMapNamedBufferRange(pixels, 0, bytes, mode);
        flags = static_cast<const GLuint*>(glMapNamedBufferRange(invalid, 0, sizeof(GLuint), mode));
        check(raw && flags, "Cannot map frame");
    }
    void flush(size_t bytes) {
        check(fence != nullptr, "No matching exposure");
        awaitFence(fence);
        fence = nullptr;
        check(*flags == 0, "Non-finite radiance");
        check(std::fwrite(raw, 1, bytes, stdout) == bytes, "Output pipe closed");
    }
};

enum class Blend { opaque, add, over, maximum };
struct Pass {
    GLuint id = 0;
    Blend blend = Blend::opaque;
    void create(const std::string& vertex, const std::string& fragment, Blend mode) {
        id = program({vertex + ".vert", fragment + ".frag"});
        blend = mode;
        GLuint camera = glGetUniformBlockIndex(id, "CameraBlock");
        if (camera != GL_INVALID_INDEX) {
            GLint size = 0;
            glGetActiveUniformBlockiv(id, camera, GL_UNIFORM_BLOCK_DATA_SIZE, &size);
            check(size == sizeof(Scene), "Camera layout mismatch in " + vertex);
        }
    }
    void draw(int count, int instances = 1, GLenum type = GL_TRIANGLES, int first = 0) const {
        glUseProgram(id);
        if (blend == Blend::opaque)
            glDisable(GL_BLEND);
        else {
            glEnable(GL_BLEND);
            glBlendEquation(blend == Blend::maximum ? GL_MAX : GL_FUNC_ADD);
            glBlendFunc(GL_ONE, blend == Blend::over ? GL_ONE_MINUS_SRC_ALPHA : GL_ONE);
        }
        glDrawArraysInstanced(type, first, count, instances);
    }
};

GLuint framebuffer(Texture color, Texture depth = {}) {
    GLuint result;
    glCreateFramebuffers(1, &result);
    glNamedFramebufferTexture(result, GL_COLOR_ATTACHMENT0, color.id, 0);
    if (depth.id)
        glNamedFramebufferTexture(result, GL_DEPTH_ATTACHMENT, depth.id, 0);
    check(glCheckNamedFramebufferStatus(result, GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
          "Incomplete target");
    return result;
}
struct Renderer {
    const Shot& shot;
    int w, h, shutter;
    size_t bytes;
    Pass skyPass, points, mesh, particles, trails, engrave, imprint, emit, mask, bodies;
    Texture sky, frame, optical, memory, depth, sum, glow[8];
    GLuint camera = 0, endpoints = 0, mainFB = 0, trailFB = 0, memoryFB = 0;
    GLuint integrate = 0, soften = 0, film = 0, chart = 0;
    std::array<Readback, slots> queue{};
    const bool study, edition, porcelain;
    const float proofLength = parse<float>(env("GRAVITY_TEST_TAIL", "1"));
    const float proofAngle = parse<float>(env("GRAVITY_TEST_ANGLE", "0"));
    Renderer(const Recording& data, int width, int height, int temporal)
        : shot(data.shot), w(width), h(height), shutter(temporal), bytes(size_t(w) * h * 8),
          study(shot.finish != nullptr), edition(gold::enabled(shot.finish)),
          porcelain(study && shot.finish->finish == weave::Porcelain) {
        check(proofLength > 0.f && proofLength <= 2.f && proofAngle >= 0.f && proofAngle <= 90.f,
              "Invalid proof parameters");
        GLuint vao = 0;
        glCreateVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glDisable(GL_DITHER);
        glDisable(GL_CULL_FACE);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_FRAMEBUFFER_SRGB);
        if (!shot.chart.texels.empty()) {
            using Map = photography::OrbitAtlas;
            glCreateTextures(GL_TEXTURE_2D, 1, &chart);
            glTextureStorage2D(chart, Map::levels, GL_RGBA8, Map::width, Map::height);
            glTextureSubImage2D(chart, 0, 0, 0, Map::width, Map::height, GL_RGBA, GL_UNSIGNED_BYTE,
                                shot.chart.texels.data());
            glTextureParameteri(chart, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
            glTextureParameteri(chart, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTextureParameteri(chart, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTextureParameteri(chart, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glGenerateTextureMipmap(chart);
            checkGL("Orbit inlay");
        }
        frame.create(shot.w, shot.h);
        optical.create(shot.w, shot.h);
        if (porcelain)
            depth.create(shot.w, shot.h, GL_DEPTH_COMPONENT32F);
        if (shutter > 1)
            sum.create(shot.w, shot.h);
        else
            sum = frame;
        if (study && shot.finish->memory > 0) {
            memory.create(weave::HistorySize, weave::HistorySize);
            memoryFB = framebuffer(memory);
            imprint.create("imprintVertex", "imprintFragment", Blend::maximum);
        }
        mainFB = framebuffer(frame, depth);
        trailFB = framebuffer(optical);
        sky.create(2688, int(std::round(2688. * h / w)));
        int a = shot.w, b = shot.h;
        for (auto& image : glow) {
            a = (a + 1) / 2;
            b = (b + 1) / 2;
            image.create(a, b);
        }
        camera = buffer(sizeof(Scene), nullptr, GL_DYNAMIC_STORAGE_BIT);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, camera);
        bindStorage(1, buffer(data.data.size() * sizeof(float4), data.data.data()));
        const auto& readings = shot.collection.stroke.travel.table;
        if (!readings.empty())
            bindStorage(6, buffer(readings.size() * sizeof(float4), readings.data()));
        if (atelier::withDust(shot.look)) {
            glBindTextureUnit(12, uploadParticles(shot));
            endpoints = buffer(2 * sizeof(debris::Exposure), nullptr, GL_DYNAMIC_STORAGE_BIT);
            glBindBufferBase(GL_UNIFORM_BUFFER, 2, endpoints);
            particles.create("moteVertex", "moteFragment", Blend::add);
        }
        skyPass.create("quadVertex",
                       edition ? "goldSky"
                       : study ? "weaveSky"
                               : "skyFragment",
                       Blend::opaque);
        points.create("starVertex", "starFragment", Blend::add);
        mesh.create(edition ? "goldVertex"
                    : study ? "weaveVertex"
                            : "meshVertex",
                    edition ? "goldMesh"
                    : study ? "weaveFragment"
                            : "meshFragment",
                    study ? Blend::over : Blend::add);
        trails.create("ribbonVertex", "ribbonFragment", Blend::maximum);
        if (atelier::engraving(shot.look))
            engrave.create("engravingVertex", "ribbonFragment", Blend::maximum);
        emit.create("quadVertex",
                    edition ? "goldTrails"
                    : study ? "weaveTrails"
                            : "trailLight",
                    study ? Blend::over : Blend::add);
        if (!study)
            mask.create("sunVertex", "maskFragment", Blend::over);
        bodies.create("sunVertex",
                      edition ? "goldStar"
                      : study ? "weaveStar"
                              : "sunFragment",
                      study ? Blend::over : Blend::add);
        integrate = program({"integrate.comp"});
        soften = program({"soften.comp"});
        film = program({"film.comp"});
        glUseProgram(program({"dust.comp"}));
        sky.image(0);
        sky.dispatch();
        for (auto& slot : queue)
            slot.allocate(bytes);
        checkGL("Setup");
        std::fprintf(stderr, "Gravity #%d | %dx%d -> %dx%d | shutter x%d\n", shot.number, shot.w, shot.h, w,
                     h, shutter);
    }
    void begin(GLuint target, const Texture& image, bool clear = true) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target);
        glViewport(0, 0, image.w, image.h);
        if (clear)
            glClear(GL_COLOR_BUFFER_BIT);
    }
    void exposeHistory(const Scene& s) {
        glNamedBufferSubData(camera, 0, sizeof(s), &s);
        if (memoryFB) {
            begin(memoryFB, memory);
            imprint.draw(weave::HistorySegments * 6, 3);
        }
    }
    // Probe the exact floating-point texture used by the material. Twelve
    // locations on each film frame sample four past times on all tracks.
    void auditHistory() {
        check(memoryFB, "The selected material has no history texture");
        constexpr int probes = 12, count = probes * Shot::N;
        const GLuint sampler = program({"historyProbe.comp"});
        std::vector<float4> positions(count);
        std::vector<float> coverage(count);
        for (int i = 0; i < Shot::N; i++) {
            const auto s = shot.evaluate(Shot::seconds(i));
            const double step = double(s.clock.z) * s.material.response.z / double(weave::HistorySegments);
            for (int j = 0; j < probes; j++) {
                const int k = j % 3, segment = (j / 3) * (weave::HistorySegments / 6);
                const double age = (segment + .5) / double(weave::HistorySegments);
                const auto p = shot.at(s.plate.w - segment * step, k);
                positions[probes * i + j] = {p.x, p.y, float(k), float(std::exp(-1.5 * age))};
            }
        }
        bindStorage(4, buffer(count * sizeof(float4), positions.data()));
        const auto result = buffer(count * sizeof(float), nullptr);
        bindStorage(5, result);
        for (int i = 0; i < Shot::N; i++) {
            exposeHistory(shot.evaluate(Shot::seconds(i)));
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glUseProgram(sampler);
            memory.sample(0);
            glUniform1i(0, i * probes);
            glDispatchCompute(1, 1, 1);
        }
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetNamedBufferSubData(result, 0, count * sizeof(float), coverage.data());
        checkGL("History readback");
        for (int i = 0; i < count; i++)
            check(coverage[i] >= .96f && std::isfinite(coverage[i]),
                  "Missing imprint in frame " + std::to_string(i / probes) + ", probe " +
                      std::to_string(i % probes));
        std::printf("{\"id\":%d,\"finish\":\"%s\",\"samples\":%d,\"minimumCoverage\":%.9g}\n", shot.number,
                    shot.finish->name.data(), count, *std::min_element(coverage.begin(), coverage.end()));
    }
    void brushes(const Scene& s) {
        trails.draw(PATH * 6, strandInstances(s));
        if (engrave.id && s.engraving.x > 0.f) {
            const EngravedRange range(s);
            engrave.draw(range.count, strandInstances(s), GL_TRIANGLES, range.first);
        }
    }
    void draw(const Scene& s) {
        exposeHistory(s);
        if (s.light.w > 0.f) {
            begin(trailFB, optical);
            brushes(s);
            if (s.movement.w > 0.f && (s.movement.y > 0.f || s.movement.z > 0.f)) {
                // Blur only the three trail channels before adding any stars
                // or mesh highlights. Reuse these textures for scene bloom.
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                const Texture* input = &optical;
                glUseProgram(soften);
                for (const auto& level : glow) {
                    input->sample(0);
                    level.image(1);
                    level.dispatch();
                    input = &level;
                }
            }
        }
        begin(mainFB, frame, false);
        sky.sample(0);
        skyPass.draw(6);
        if (s.sky.z > 0)
            points.draw(6, study ? 1150 : STARS);
        (memoryFB ? memory : sky).sample(2);
        if (porcelain) {
            glClear(GL_DEPTH_BUFFER_BIT);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
        }
        int n = fabric::divisions(s);
        mesh.draw((n + 1) * 2, n, GL_TRIANGLE_STRIP);
        if (porcelain)
            glDisable(GL_DEPTH_TEST);
        if (particles.id)
            particles.draw(6, debris::Number);
        if (s.light.w > 0.f) {
            optical.sample(1);
            for (int i = 0; i < 8; i++)
                glow[i].sample(3 + i);
            emit.draw(6);
        }
        if (!study)
            mask.draw(6, 3);
        glBindTextureUnit(11, chart ? chart : sky.id);
        bodies.draw(6, 3);
    }
    void expose(int slot, double t) {
        auto& target = queue.at(slot);
        check(!target.fence, "Frame slot still in use");
        const int samples = shot.sampling.samples(t, shutter);
        if (endpoints) {
            debris::Exposure blade[2];
            for (int j = 0; j < 2; j++) {
                const auto s = shot.evaluate(shot.exposeTime(t, j ? 63 : 0, 64));
                blade[j] = {s.pose, s.lens, {s.plate.w - s.clock.y, s.eye.w, s.plate.z, shot.sampling.interval(samples)}};
            }
            glNamedBufferSubData(endpoints, 0, sizeof(blade), blade);
        }
        for (int j = 0; j < samples; ++j) {
            auto scene = shot.evaluate(shot.exposeTime(t, j, samples));
            scene.light.x *= proofLength;
            if (proofAngle > 0.f) {
                scene.lens.z = std::cos(proofAngle * gravity::radians);
                scene.lens.w = std::sin(proofAngle * gravity::radians);
            }
            draw(scene);
            if (shutter > 1) {
                glUseProgram(integrate);
                frame.sample(0);
                sum.image(1, GL_READ_WRITE);
                glUniform2f(0, 1.f / samples, float(j));
                sum.dispatch();
            }
        }
        const Texture* src = &sum;
        glUseProgram(soften);
        for (const auto& next : glow) {
            src->sample(0);
            next.image(1);
            next.dispatch();
            src = &next;
        }
        glUseProgram(film);
        glUniform2i(0, w, h);
        sum.sample(0);
        for (int j = 0; j < 8; j++)
            glow[j].sample(j + 1);
        const auto centre = shot.evaluate(t);
        glNamedBufferSubData(camera, 0, sizeof(centre), &centre);
        bindStorage(5, target.invalid);
        // Split the final *write* only. Every sample and blur still sees the
        // whole picture. Offsets are aligned for every supported image width.
        constexpr int rows = 1024;
        const GLsizeiptr stride = GLsizeiptr(w) * 8;
        for (int y = 0; y < h; y += rows) {
            const int count = std::min(rows, h - y);
            glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 4, target.pixels, stride * y, stride * count);
            glUniform1i(1, y);
            glDispatchCompute((w + 15) / 16, (count + 15) / 16, 1);
        }
        glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
        target.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        checkGL("Exposure");
    }
};

#include "StrokeProbe.h"

// Compare camera uniforms at every shutter sample, the centre and the
// two tracer endpoints. Only identical exposures may share RGBA pixels.
// All these lenses use the same Vesper programs, buffers and seed.
void sharedRange(const Shot& rig, int shutter) {
    check(rig.number == 47 && rig.look == atelier::Vesper && rig.coda != atelier::Coda::Original,
          "An alternate #47 ending is required");
    Shot original = rig;
    original.coda = atelier::Coda::Original;
    auto differs = [&](double t) {
        Scene a = original.evaluate(t), b = rig.evaluate(t);
        check(a.plate.w == b.plate.w, "Source clock mismatch");
        return std::memcmp(&a, &b, sizeof(Scene)) != 0;
    };
    int start = Shot::N, end = 0;
    for (int i = 0; i < Shot::N; i++) {
        const double t = Shot::seconds(i);
        bool changed =
            differs(t) || differs(Shot::shutterTime(t, 0, 64)) || differs(Shot::shutterTime(t, 63, 64));
        for (int j = 0; j < shutter; j++)
            changed |= differs(Shot::shutterTime(t, j, shutter));
        if (changed) {
            start = std::min(i, start);
            end = i + 1;
        }
    }
    check(start > 0 && end > start && end < Shot::N, "Ending must share both transitions");
    std::printf("%d %d\n", start, end);
}

Surface surface(std::string_view text) {
    if (text == "triangle")
        return Triangle;
    if (text == "original")
        return Original;
    if (text == "elastic")
        return Elastic;
    throw std::invalid_argument("This server backend supports original, elastic and triangle");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--looks") {
        for (unsigned i = 1; i < atelier::LookCount; i++) {
            auto look = static_cast<atelier::Look>(i);
            std::printf("%s %s %s\n", atelier::names[i].data(), atelier::withDust(look) ? "dust" : "clear",
                        atelier::timing(look).data());
        }
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--base-look") {
        std::puts(atelier::nameOf(atelier::baseLook(argv[2])).data());
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--particles") {
        std::puts(atelier::withDust(atelier::baseLook(argv[2])) ? "dust" : "clear");
        return 0;
    }
    if (argc < 7)
        throw std::invalid_argument("gravity id width height spatial temporal "
                                    "film|report|audit|history|scout|shared-range|time...");
    int id = parse<int>(argv[1]), w = parse<int>(argv[2]), h = parse<int>(argv[3]);
    int spatial = parse<int>(argv[4]), temporal = parse<int>(argv[5]);
    check(id >= 0 && w > 0 && h > 0 && spatial > 0 && spatial <= 4 && w <= 16384 / spatial &&
              h <= 16384 / spatial && temporal > 0 && temporal <= 32,
          "Invalid capture settings");
    auto start = std::chrono::steady_clock::now();
    Recording data(id, w * spatial, h * spatial,
                   surface(env("GRAVITY_SURFACE", env("GRAVITY_FINISH").empty() ? "original" : "triangle")),
                   env("GRAVITY_LOOK"), weave::select(env("GRAVITY_FINISH")));
    std::string mode = argv[6];
    if (mode == "shared-range") {
        sharedRange(data.shot, temporal);
        return 0;
    }
    if (mode == "scout") {
        check(id == 47 && data.shot.look == atelier::Vesper, "The scout uses Vesper on #47");
        scout::search(data.shot);
        return 0;
    }
    if (mode == "report") {
        data.shot.report(stdout, w, h);
        return 0;
    }
    Context context;
    if (mode == "audit") {
        audit(data, w, h, temporal);
        return 0;
    }
    if (mode == "strokes") {
        check(argc == 8 && spatial == 1 && temporal == 1,
              "Usage: gravity id width height 1 1 strokes stride");
        Renderer renderer(data, w, h, temporal);
        metrology::measure(renderer, parse<int>(argv[7]));
        return 0;
    }
    if (mode == "history") {
        Renderer(data, w, h, temporal).auditHistory();
        return 0;
    }
    std::vector<double> times;
    if (mode == "film") {
        auto& camera = data.shot;
        int first = parse<int>(env("GRAVITY_FIRST", "0"));
        int stop = std::getenv("GRAVITY_END") ? parse<int>(env("GRAVITY_END")) : camera.frameCount();
        check(first >= 0 && first < stop && stop <= camera.frameCount(), "Invalid frame range");
        for (int f = first; f < stop; f++)
            times.push_back(camera.frameTime(f));
    } else {
        for (int i = 6; i < argc; i++) {
            double t = parse<double>(argv[i]);
            check(t >= 0. && t <= data.shot.lastTime(), "Invalid exposure time");
            times.push_back(t);
        }
    }
    Renderer renderer(data, w, h, temporal);
    const int n = int(times.size());
    for (int i = 0; i < n + slots; i++) {
        if (i >= slots)
            renderer.queue[i % slots].flush(renderer.bytes);
        if (i < n)
            renderer.expose(i % slots, times[i]);
        int finished = i - slots + 1;
        if (finished > 0 && (finished % 60 == 0 || finished == n)) {
            double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::fprintf(stderr, "%d/%d frames | %.1fs | %.2f fps\n", finished, n, elapsed,
                         finished / elapsed);
        }
    }
    return std::fflush(stdout) != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Gravity: %s\n", e.what());
    return 1;
}
