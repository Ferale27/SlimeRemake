#include "common.hlsli"
#include "slime_deform.hlsli"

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
    [[vk::location(5)]] float4 color  : COLOR0;
};

SlimeBodyVSOut VSMain(SlimeBodyVSInput v, uint instanceId : SV_InstanceID) {
    // gPush.objectIdx serves as baseInstance offset for instanced slime batches
    SlimeInstanceData inst = gSlimeInstances[gPush.objectIdx + instanceId];

    float3 wp, wn, dummyT;
    deformSlime1To1(inst, v.pos, v.normal, float3(1.0f, 0.0f, 0.0f), v.color.a, wp, wn, dummyT);

    SlimeBodyVSOut o;
    o.position = mul(gScene.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNrm = wn;
    o.uv0      = v.uv0;
    o.uv1      = v.uv1;
    return o;
}
