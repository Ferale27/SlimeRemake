#include "common.hlsli"
#include "slime_deform.hlsli"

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

SlimeFaceVSOut VSMain(SlimeFaceVSInput v, uint instanceId : SV_InstanceID) {
    SlimeInstanceData inst = gSlimeInstances[gPush.objectIdx + instanceId];

    float3 wp, wn, wt;
    deformSlime1To1(inst, v.pos, v.normal, v.tangent.xyz, v.color.a, wp, wn, wt);

    wt = normalize(wt - wn * dot(wn, wt));
    float3 wb = cross(wn, wt) * v.tangent.w;

    SlimeFaceVSOut o;
    o.position = mul(gScene.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldT   = wt;
    o.worldB   = wb;
    o.worldN   = wn;
    o.uv0      = v.uv0;
    o.color    = v.color;
    return o;
}
