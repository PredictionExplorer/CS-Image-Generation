#pragma once
#define GL_GLEXT_PROTOTYPES 1
#define EGL_EGLEXT_PROTOTYPES 1
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <string_view>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

namespace linuxgl {
inline void check(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline void checkGL(const char* phase) {
    if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error(std::string(phase) + " GL error " + std::to_string(err));
}
class Context {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;

  public:
    Context() {
        check(access("/dev/dri", F_OK) != 0 && access("/dev/nvidia0", F_OK) != 0 &&
                  access("/dev/nvidiactl", F_OK) != 0 && access("/dev/kfd", F_OK) != 0,
              "Gravity requires a private device namespace without graphics devices");
        // Never enumerate hardware or let GLVND try a vendor driver. The
        // only supported ICD is Mesa surfaceless llvmpipe on the host CPU.
        for (const auto& [key, value] : {
                 std::pair{"__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json"},
                 std::pair{"LIBGL_ALWAYS_SOFTWARE", "true"},
                 std::pair{"GALLIUM_DRIVER", "llvmpipe"},
                 std::pair{"EGL_PLATFORM", "surfaceless"}})
            check(setenv(key, value, 1) == 0, std::string("Cannot set ") + key);
        check(unsetenv("__EGL_VENDOR_LIBRARY_DIRS") == 0, "Cannot isolate Mesa");
        display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        check(display != EGL_NO_DISPLAY && eglInitialize(display, nullptr, nullptr), "Mesa unavailable");
        check(eglBindAPI(EGL_OPENGL_API), "OpenGL unavailable");
        const EGLint attributes[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
                                     EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                     EGL_NONE};
        context = eglCreateContext(display, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attributes);
        check(context != EGL_NO_CONTEXT && eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context),
              "Mesa OpenGL 4.5 software context unavailable");
        const auto* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        check(renderer && std::string_view(renderer).starts_with("llvmpipe ("),
              "Refusing non-CPU rendering");
        GLint64 block = 0;
        glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &block);
        std::fprintf(stderr, "Headless %s | %s | SSBO limit %lld MiB\n", glGetString(GL_RENDERER),
                     glGetString(GL_VERSION), (long long)(block >> 20));
        glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
        checkGL("EGL setup");
    }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() {
        eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(display, context);
        eglTerminate(display);
    }
};
} // namespace linuxgl
