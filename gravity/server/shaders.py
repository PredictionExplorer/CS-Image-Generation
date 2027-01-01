"""Build the headless GL stages from the same functions used by Metal.

This is specific to the numeric subset used by Gravity. There are no copies of
the material, lighting, or camera presets on the server. Generate only reachable
functions, and fail the build on unsupported entry points or missing fields.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output/work/server/glsl"


def shared_source():
    return subprocess.check_output(
        [
            "cpp",
            "-P",
            "-D__METAL_VERSION__=310",
            "-DGRAVITY_OPENGL=1",
            "-Iserver",
            "-x",
            "c++",
            "Gravity.metal",
        ],
        cwd=ROOT,
        text=True,
    )


SOURCE = shared_source()
STRUCTS = dict(re.findall(r"\bstruct\s+(\w+)\s*\{([^{}]+)\};", SOURCE))
FUNCTIONS = {}
header = re.compile(
    r"^(inline|vertex|fragment|kernel)\s+([\w:]+)\s+(\w+)\s*\((.*?)\)\s*\{", re.S | re.M
)
for match in header.finditer(SOURCE):
    stage, kind, name, parameters = match.groups()
    opening = match.end()
    depth = 1
    for end in range(opening, len(SOURCE)):
        if SOURCE[end] == "{":
            depth += 1
        if SOURCE[end] == "}":
            depth -= 1
        if depth == 0:
            break
    if depth or name in FUNCTIONS:
        raise ValueError(f"Unclosed or duplicate function {name}")
    FUNCTIONS[name] = stage, kind.split("::")[-1], parameters, SOURCE[opening:end]


# Keep integral vertex indices signed. The hash itself must shift unsigned
# words. GL 4.6 promotes neither splatted scalars nor struct constructors.
def adapt(text):
    text = re.sub(r"\b(?:weave|atelier|fabric|debris|gold|solar)::", "", text)
    text = re.sub(r"using namespace \w+;", "", text)
    text = re.sub(r"\s*\[\[\w+(?:\(\d+\))?\]\]", "", text)
    text = re.sub(r"\bthread\s+(\w+)&", r"inout \1", text)
    text = re.sub(r"\bconstant\s+(\w+)&", r"\1", text)
    text = re.sub(r"\bdevice const float4\* (motion|cache|ruler),\s*", "", text)
    text = re.sub(r"\b(?:motion|cache|ruler),\s*", "", text)
    text = text.replace("texture2d<half>", "sampler2D")
    text = text.replace("constexpr ", "const ").replace("auto sheet", "SurfaceSample sheet")
    text = re.sub(r"\b(?:Look|unsigned|uint)\b", "int", text)
    text = re.sub(r"\b(?:half|float)([234])\b", r"vec\1", text)
    text = re.sub(r"\b(?:uint|int)([234])\b", r"ivec\1", text)
    text = re.sub(r"(?<=[0-9.])[fh]\b|(?<=\d)u\b", "", text)
    text = re.sub(r"\bhalf\b", "float", text)
    text = text.replace("atan2(", "atan(").replace("rsqrt(", "inversesqrt(")
    text = text.replace("dfdx(", "dFdx(").replace("dfdy(", "dFdy(").replace("powr(", "pow(")
    text = text.replace("discard_fragment();", "discard;")
    text = re.sub(
        r"(\w+)\.sample\(linearClamp, (\w+)(?:, level\(0\))?\)", r"textureLod(\1, \2, 0.)", text
    )
    text = re.sub(
        r"optical\.read\(ivec2\((\w+)\.pos\.xy\)\)", r"texelFetch(optical,ivec2(\1.pos.xy),0)", text
    )
    text = re.sub(
        r"\bmin\((\.\d+), ([^()]*?(?:slope|density)[^()]*?)\)", r"min(vec2(\1), \2)", text
    )
    text = text.replace(
        "chart.sample(chartFilter, mapUV, level(lod))", "textureLod(chart, mapUV, lod)"
    )
    # These identifiers are valid Metal names but GLSL keywords.
    text = re.sub(
        r"\b(in|out|sample|packed|active|input|output|partition|filter|common|patch|layout|smooth|fixed|precision|varying|external|flat|centroid)\b",
        r"g_\1",
        text,
    )
    return text


def declarations():
    rows = ["#version 450 core", "#define saturate(x) clamp((x), 0., 1.)"]
    for block in re.findall(r"\benum[^{]*\{([^}]+)\}", SOURCE):
        previous = None
        for entry in block.strip().strip(",").split(","):
            key, sep, value = entry.strip().partition("=")
            value = value.strip() if sep else (previous + "+1" if previous else "0")
            rows.append(f"const int {key.strip()} = {value};")
            previous = key.strip()
    for name, fields in STRUCTS.items():
        rows.append("struct " + name + " {" + adapt(fields) + "};")
    rows.append("""
const vec2 corners[6] = vec2[6](vec2(-1,-1),vec2(1,-1),vec2(1,1),
                                 vec2(-1,-1),vec2(1,1),vec2(-1,1));
layout(std140,binding=0) uniform CameraBlock { Scene cameraSample; };
layout(std430,binding=1) readonly buffer OrbitBlock { vec4 motion[]; };
layout(std140,binding=2) uniform ShutterBlock { Exposure endpoints[2]; };
layout(binding=12) uniform sampler2D dustCache;
vec4 dustAt(int i) { return texelFetch(dustCache, ivec2(i % 8192, i / 8192), 0); }
layout(std430,binding=6) readonly buffer MeasuredPath { vec4 ruler[]; };
""")
    return "\n".join(rows) + "\n"


COMMON = declarations()


def convert_function(name):
    stage, ret, params, body = FUNCTIONS[name]
    if name == "hash":
        return "float hash(int key){uint x=uint(key);" + body + "}\n"
    if stage == "vertex":
        # Vertex arguments are supplied by the wrapper, with the same
        # names as in the Metal entry point.
        ids = re.findall(r"uint (\w+) \[\[(?:vertex|instance)_id\]\]", params)
        params = ", ".join([f"int {v}" for v in ids] + ["Scene s"])
    if stage == "fragment":
        first = params.split(" [[stage_in]]")[0]
        params = first + ", Scene s"
    body = re.sub(r"\breturn\s*\{([^;]*)\};", rf"return {ret}(\1);", body)
    body = re.sub(r"\b(\w+)\s+(\w+)\s*=\s*\{([^;]*)\};", r"\1 \2 = \1(\3);", body)
    body = adapt(body)

    def splat(m):
        declaration = m.group(0)
        return re.sub(r"(=\s*)0(?=,|;)", r"\g<1>" + m[1] + "(0)", declaration)

    body = re.sub(r"\b(vec[234])\s+\w+\s*=\s*0(?:,\s*\w+\s*=\s*0)*;", splat, body)
    return adapt(ret) + " " + adapt(name) + "(" + adapt(params) + ") {" + body + "}\n"


def functions_for(text):
    ordered = {}

    def visit(source):
        for name in re.findall(r"\b(\w+)\s*\(", source):
            if name in ordered or name not in FUNCTIONS:
                continue
            stage, _, _, body = FUNCTIONS[name]
            if stage == "inline":
                visit(body)
                ordered[name] = convert_function(name)

    visit(text)
    return "\n".join(ordered.values())


def attributes(name, fragment):
    args, declarations, outputs = [], [], []
    position = None
    for item in STRUCTS[name].split(";"):
        if not item.strip():
            continue
        if "[[position]]" in item:
            position = item.split()[1]
            args.append("gl_FragCoord")
            continue
        flat = "flat " if "[[flat]]" in item else ""
        datatype, names = adapt(item).split(None, 1)
        for field in names.split(","):
            field = field.strip()
            wire = "v_" + field
            mode = "in" if fragment else "out"
            declarations.append(f"layout(location={len(outputs)}) {flat}{mode} {datatype} {wire};")
            args.append(wire)
            outputs.append(f"{wire} = result.{field};")
    if position is None:
        raise ValueError(f"Missing screen position in {name}")
    return "\n".join(declarations) + "\n", ",".join(args), "\n".join(outputs), position


def graphics(name):
    kind, ret, params, body = FUNCTIONS[name]
    fragment = kind == "fragment"
    structure = params.split()[0].split("::")[-1] if fragment else ret
    uniforms, args, assignments, pos = attributes(structure, fragment)
    stage = COMMON + uniforms
    for var, unit in re.findall(r">\s*(\w+)\s*\[\[texture\((\d+)\)\]\]", params):
        stage += f"layout(binding={unit}) uniform sampler2D {var};\n"
    stage += functions_for(body) + convert_function(name)
    if fragment:
        # At a projected fold, a subpixel triangle can collapse in llvmpipe's
        # rasterizer. Its window depth, reciprocal w and every interpolant are
        # then undefined. It has no coverage. Keep the valid surface underneath.
        guard = ""
        if name == "goldMesh":
            guard = (
                "if (any(isnan(gl_FragCoord.zw)) || any(isinf(gl_FragCoord.zw))"
                " || gl_FragCoord.w <= 0.) discard;\n    "
            )
        return (
            stage
            + f"""
layout(location=0) out vec4 pixel;
void main() {{ {guard}pixel = {name}({structure}({args}),cameraSample); }}
"""
        )
    ids = "gl_VertexID," + ("gl_InstanceID," if "[[instance_id]]" in params else "")
    return (
        stage
        + f"""
void main() {{
    {ret} result = {name}({ids}cameraSample);
    gl_Position = result.{pos};
    gl_Position.y = -gl_Position.y;
    {assignments}
}}
"""
    )


def compute(name):
    _, _, _, body = FUNCTIONS[name]
    if name == "dust":
        body = (
            adapt(body)
            .replace("g_out.get_width()", "extent.x")
            .replace("g_out.get_height()", "extent.y")
        )
        body = re.sub(r"g_out\.write\((.*), i\);", r"imageStore(target,i,\1);", body)
        return (
            COMMON
            + functions_for(body)
            + """
layout(local_size_x=16,local_size_y=16) in;
layout(rgba16f,binding=0) uniform writeonly image2D target;
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy);
    ivec2 extent=imageSize(target);
"""
            + body
            + "}\n"
        )
    if name == "soften":
        body = (
            adapt(body)
            .replace("dst.get_width()", "extent.x")
            .replace("dst.get_height()", "extent.y")
        )
        body = body.replace("float(src.get_width())", "float(textureSize(src,0).x)")
        body = body.replace("float(src.get_height())", "float(textureSize(src,0).y)")
        body = body.replace("src.get_width(), src.get_height()", "textureSize(src,0)")
        body = body.replace("src.sample(linearClamp,", "textureLod(src,").replace(
            "src.g_sample(linearClamp,", "textureLod(src,"
        )
        body = re.sub(r"textureLod\(src, ([^)]+)\)", r"textureLod(src, \1,0.)", body)
        body = body.replace("dst.write(h * .25, p);", "imageStore(target,p,h*.25);")
        return (
            COMMON
            + """
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D src;
layout(rgba16f,binding=1) uniform writeonly image2D target;
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    ivec2 extent=imageSize(target);
"""
            + body
            + "}\n"
        )
    if name == "integrate":
        return (
            COMMON
            + """
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D src;
layout(rgba16f,binding=1) uniform image2D target;
layout(location=0) uniform vec2 weights;
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,imageSize(target))))return;
    vec4 h=texelFetch(src,p,0)*weights.x;
    if(weights.y>0.) h+=imageLoad(target,p);
    imageStore(target,p,h);
}
"""
        )
    if name == "film":
        text = body[body.index("float2 uv") : body.index("uint location")]
        text = re.sub(
            r"ushort3 bits .*?memory_order_relaxed\);",
            "if(any(isinf(value.rgb)) || any(isnan(value.rgb))) atomicOr(invalid,1u);",
            text,
            flags=re.S,
        )
        text = adapt(text).replace("image.get_width()", "textureSize(exposure,0).x")
        text = text.replace("image.read(q)", "texelFetch(exposure,q,0)").replace(
            "vec3 sum = 0;", "vec3 sum = vec3(0);"
        )
        return (
            COMMON
            + functions_for(body)
            + """
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D exposure;
layout(location=0) uniform ivec2 outputSize;
layout(location=1) uniform int firstRow;
layout(std430,binding=4) writeonly buffer Pixels { uvec2 pixels[]; };
layout(std430,binding=5) buffer Check { uint invalid; };
"""
            + "".join(f"layout(binding={i + 1}) uniform sampler2D b{i};\n" for i in range(8))
            + """
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    p.y+=firstRow;
    if(any(greaterThanEqual(p,outputSize)))return;
    Scene s=cameraSample;
"""
            + text
            + """
    uvec3 code = uvec3(clamp(rgb*65535. + .5 + dither*53.,0.,65535.));
    pixels[(p.y-firstRow)*outputSize.x+p.x]=uvec2(code.x|(code.y<<16),code.z|0xffff0000u);
}
"""
        )
    if name == "historyProbe":
        return (
            COMMON
            + functions_for(body)
            + """
layout(local_size_x=12) in;
layout(binding=0) uniform sampler2D memory;
layout(std430,binding=4) readonly buffer SamplePositions { vec4 points[]; };
layout(std430,binding=5) writeonly buffer MeasuredValues { float results[]; };
layout(location=0) uniform int first;
void main(){
    int i=first+int(gl_GlobalInvocationID.x);
"""
            + adapt(body)
            + "}\n"
        )
    if name == "contactCheck":
        return (
            COMMON
            + functions_for(body)
            + """
layout(local_size_x=64) in;
layout(std430,binding=4) readonly buffer TestInputs { Scene scenes[]; };
layout(std430,binding=5) writeonly buffer TestOutput { vec4 residual[]; };
layout(location=0) uniform int count;
void main(){
    int index=int(gl_GlobalInvocationID.x);
    if(index>=count)return;
"""
            + adapt(body)
            + "}\n"
        )
    raise KeyError(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    compiled = {}
    for name, (kind, *_) in FUNCTIONS.items():
        if kind == "inline":
            continue
        ext = {"vertex": "vert", "fragment": "frag", "kernel": "comp"}[kind]
        source = compute(name) if kind == "kernel" else graphics(name)
        if name == "moteVertex":
            source, changes = re.subn(r"\bcache\[([^\[\]]+)\]", r"dustAt(\1)", source)
            if changes != 8 or "cache[" in source:
                raise ValueError("Unexpected tracer access")
        compiled[f"{name}.{ext}"] = source
    required = {
        "goldStar.frag",
        "goldVertex.vert",
        "engravingVertex.vert",
        "film.comp",
        "goldMesh.frag",
        "dust.comp",
        "contactCheck.comp",
        "historyProbe.comp",
        "integrate.comp",
        "soften.comp",
        "ribbonVertex.vert",
        "moteVertex.vert",
        "imprintVertex.vert",
    }
    missing = required.difference(compiled)
    if missing:
        raise RuntimeError(f"Missing graphics stages {sorted(missing)}")
    for filename, source in compiled.items():
        file = OUT / filename
        if file.exists() and file.read_text() == source:
            continue
        temporary = file.with_suffix(file.suffix + ".part")
        temporary.write_text(source)
        temporary.replace(file)
    print(len(compiled), "GLSL stages, generated from shared Gravity sources")


if __name__ == "__main__":
    main()
