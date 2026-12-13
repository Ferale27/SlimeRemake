#include "common.hlsli"

struct SlimeFaceVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldT   : TEXCOORD1;
    float3 worldB   : TEXCOORD2;
    float3 worldN   : TEXCOORD3;
    float2 uv0      : TEXCOORD4;
    float4 color    : COLOR0;
};

struct SlimeFaceVSInput {
    [[vk::location(0)]] float3 pos     : POSITION;
    [[vk::location(1)]] float3 normal  : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0     : TEXCOORD0;
    [[vk::location(5)]] float4 color   : COLOR0;
};

SlimeFaceVSOut VSMain(SlimeFaceVSInput v) {
    ObjectData obj = gObjects[gPush.objectIdx];

    float4 wp = mul(obj.model, float4(v.pos, 1.0f));
    float3 wn = normalize(mul((float3x3)obj.normalMat, v.normal));
    float3 wt = normalize(mul((float3x3)obj.model, v.tangent.xyz));
    // Gram-Schmidt orthogonalize tangent and build right-handed bitangent
    wt = normalize(wt - wn * dot(wn, wt));
    float3 wb = cross(wn, wt) * v.tangent.w;

    SlimeFaceVSOut o;
    o.position = mul(gScene.viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldT   = wt;
    o.worldB   = wb;
    o.worldN   = wn;
    o.uv0      = v.uv0;
    o.color    = v.color;
    return o;
}
