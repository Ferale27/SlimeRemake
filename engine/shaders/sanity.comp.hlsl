// Phase 0 sanity compute shader verifying the HLSL (SM 6.6) -> SPIR-V (Vulkan 1.3) dxc pipeline.

[[vk::binding(0, 0)]]
RWStructuredBuffer<float4> gOutBuffer;

[numthreads(64, 1, 1)]
void CSMain(uint3 dispatchThreadId : SV_DispatchThreadID) {
    const uint idx = dispatchThreadId.x;
    gOutBuffer[idx] = float4(0.14f, 0.52f, 0.88f, 1.0f);
}
