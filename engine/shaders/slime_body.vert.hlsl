#include "common.hlsli"

struct SlimeBodyVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv0      : TEXCOORD2;
    float2 uv1      : TEXCOORD3;
};

struct SlimeBodyVSInput {
    [[vk::location(0)]] float3 pos    : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(3)]] float2 uv0    : TEXCOORD0;
    [[vk::location(4)]] float2 uv1    : TEXCOORD1;
};

SlimeBodyVSOut VSMain(SlimeBodyVSInput v) {
    ObjectData obj = gObjects[gPush.objectIdx];

    float4 wp = mul(obj.model, float4(v.pos, 1.0f));
    float3 wn = normalize(mul((float3x3)obj.normalMat, v.normal));

    SlimeBodyVSOut o;
    o.position = mul(gScene.viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldNrm = wn;
    o.uv0      = v.uv0;
    o.uv1      = v.uv1;
    return o;
}
