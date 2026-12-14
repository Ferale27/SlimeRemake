struct FullscreenVSOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

FullscreenVSOut VSMain(uint vertexId : SV_VertexID) {
    // Fullscreen triangle covering Vulkan NDC [-1, 1] x [-1, 1] with UV [0, 1] top-left origin
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    FullscreenVSOut o;
    o.position = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv       = uv;
    return o;
}
