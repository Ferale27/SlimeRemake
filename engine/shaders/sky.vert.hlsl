#include "common.hlsli"

struct SkyVSOut {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

SkyVSOut VSMain(uint vertexId : SV_VertexID) {
    // Fullscreen triangle covering [-1, 1] x [-1, 1]
    float2 pos = float2(
        (vertexId == 2) ? 3.0f : -1.0f,
        (vertexId == 1) ? 3.0f : -1.0f
    );
    SkyVSOut o;
    o.position = float4(pos, 1.0f, 1.0f);
    o.ndc      = pos;
    return o;
}
