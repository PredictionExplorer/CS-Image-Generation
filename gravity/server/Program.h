#pragma once
#include "Context.h"
#include <fstream>
#include <sstream>
#include <initializer_list>

namespace linuxgl {
inline GLuint shader(const std::string& file) {
    const GLenum type = file.ends_with(".vert")   ? GL_VERTEX_SHADER
                        : file.ends_with(".frag") ? GL_FRAGMENT_SHADER
                                                  : GL_COMPUTE_SHADER;
    std::ifstream input("output/work/server/glsl/" + file);
    check(bool(input), "Missing shader " + file);
    std::stringstream code;
    code << input.rdbuf();
    const auto source = code.str();
    const char* ptr = source.c_str();
    const GLuint id = glCreateShader(type);
    glShaderSource(id, 1, &ptr, nullptr);
    glCompileShader(id);
    GLint ok = 0;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[8192]{};
        glGetShaderInfoLog(id, sizeof(log) - 1, nullptr, log);
        glDeleteShader(id);
        throw std::runtime_error(file + "\n" + log);
    }
    return id;
}
inline GLuint program(std::initializer_list<std::string> files) {
    GLuint p = glCreateProgram();
    for (const auto& path : files) {
        GLuint s = shader(path);
        glAttachShader(p, s);
        glDeleteShader(s);
    }
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[8192]{};
        glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
        glDeleteProgram(p);
        throw std::runtime_error(*files.begin() + " link: " + log);
    }
    return p;
}
} // namespace linuxgl
