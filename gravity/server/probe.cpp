#include "Program.h"
#include <filesystem>
#include "../Shots.h"
int main() try {
    linuxgl::Context context;
    std::fprintf(stderr, "Scene size %zu bytes\n", sizeof(Scene));
    bool ok = true;
    for (auto const& file : std::filesystem::directory_iterator("output/work/server/glsl")) {
        try {
            glDeleteShader(linuxgl::shader(file.path().filename()));
        } catch (std::exception& ex) {
            ok = false;
            std::fprintf(stderr, "%s\n", ex.what());
        }
    }
    return ok ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
