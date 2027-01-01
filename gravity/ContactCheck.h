#pragma once
// Run the same Metal functions used in the mesh and body passes on every
// exposed sample. Report discrepancy in final plate pixels, before rasterization.
// The CPU tests independently cover the physical track and contact constraints.
#include "Shots.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gravity {
inline void auditContact(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> test,
                         id<MTLBuffer> motion, const Shot& camera, int shutter, int outWidth, int outHeight) {
    if (!camera.support.active())
        throw std::runtime_error("Contact audit needs a moving surface");
    const int count = camera.sampleCount(shutter);
    auto scenes = [device newBufferWithLength:count * sizeof(Scene) options:MTLResourceStorageModeShared];
    auto results = [device newBufferWithLength:count * 3 * sizeof(float4)
                                       options:MTLResourceStorageModeShared];
    if (!scenes || !results)
        throw std::runtime_error("Missing Metal audit buffers");
    auto* scene = static_cast<Scene*>(scenes.contents);
    camera.auditScenes(scene, shutter);
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:test];
    [encoder setBuffer:scenes offset:0 atIndex:0];
    [encoder setBuffer:motion offset:0 atIndex:1];
    [encoder setBuffer:results offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(3 * count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(test.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("Metal contact check failed");
    const auto* delta = static_cast<const float4*>(results.contents);
    double error = 0;
    for (int i = 0; i < 3 * count; i++) {
        double pixels = std::hypot(delta[i].x * outWidth * .5, delta[i].y * outHeight * .5);
        if (!(pixels < .01) || !(delta[i].z < .00001f) || delta[i].w != 1)
            throw std::runtime_error("Contact displacement outside the allowed error");
        error = std::max(error, pixels);
    }
    printf("{\"id\":%d,\"surface\":\"%s\",\"gpuContacts\":%d,\"maxContactErrorPx\":%.10g}\n", camera.number,
           camera.look != atelier::Untreated ? atelier::nameOf(camera.look).data()
           : camera.finish                   ? camera.finish->name.data()
                                             : (camera.support.kind() == Elastic ? "Elastic" : "Triangle"),
           3 * count, error);
}
} // namespace gravity
