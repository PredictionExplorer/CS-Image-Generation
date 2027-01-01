#pragma once
#include "../Shots.h"

// The same pass supplies the film and the alignment test. Each colour channel
// is independent and the maximum blend prevents extra light at a hairpin.
namespace weave {
inline void expose(id<MTLCommandBuffer> cmd, id<MTLTexture> tex, id<MTLRenderPipelineState> pipeline,
                   id<MTLBuffer> motion, const Scene& scene) {
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = tex;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto e = [cmd renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipeline];
    [e setVertexBytes:&scene length:sizeof(scene) atIndex:0];
    [e setVertexBuffer:motion offset:0 atIndex:1];
    [e drawPrimitives:MTLPrimitiveTypeTriangle
          vertexStart:0
          vertexCount:HistorySegments * 6
        instanceCount:3];
    [e endEncoding];
}

inline void checkImprints(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLTexture> tex,
                          id<MTLRenderPipelineState> pipeline, id<MTLComputePipelineState> sampler,
                          id<MTLBuffer> motion, const Shot& camera) {
    if (!tex || !pipeline || !camera.finish || camera.finish->memory <= 0)
        throw std::invalid_argument("Select a finish with surface memory");
    constexpr int probes = 12;
    auto output = [device newBufferWithLength:probes * sizeof(float) options:MTLResourceStorageModeShared];
    if (!output)
        throw std::runtime_error("Cannot allocate history audit");
    double minimum = 1.;
    for (int frame = 0; frame < Shot::N; frame++)
        @autoreleasepool {
            Scene s = camera.evaluate(Shot::seconds(frame));
            float4 samples[probes];
            for (int i = 0; i < probes; i++) {
                int k = i % 3, segment = i / 3 * (HistorySegments / 6);
                double age = (segment + .5) / HistorySegments;
                auto p = camera.at(double(s.plate.w) - segment * (double(s.clock.z) *
                                                                  s.material.response.z / HistorySegments),
                                   k);
                samples[i] = {p.x, p.y, float(k), float(std::exp(-age * 1.5))};
            }
            auto cmd = [queue commandBuffer];
            expose(cmd, tex, pipeline, motion, s);
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:sampler];
            [e setTexture:tex atIndex:0];
            [e setBytes:samples length:sizeof(samples) atIndex:0];
            [e setBuffer:output offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(probes, 1, 1) threadsPerThreadgroup:MTLSizeMake(probes, 1, 1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error("History readback failed");
            const auto* values = static_cast<const float*>(output.contents);
            for (int i = 0; i < probes; i++) {
                if (!(values[i] >= .96f)) {
                    fprintf(stderr, "Missing imprint in frame %d, probe %d, %.5g\n", frame, i, values[i]);
                    throw std::runtime_error("Incorrect material-space exposure");
                }
                minimum = std::min(minimum, double(values[i]));
            }
        }
    printf("{\"id\":%d,\"finish\":\"%s\",\"samples\":%d,\"minimumCoverage\":%.9g}\n", camera.number,
           camera.finish->name.data(), Shot::N * probes, minimum);
}
} // namespace weave
