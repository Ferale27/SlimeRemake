#include "common.hlsli"
#include "shadow_common.hlsli"
#include "slime_deform.hlsli"

struct ShadowSlimeVSInput {
    [[vk::location(0)]] float3 pos   : POSITION;
    [[vk::location(5)]] float4 color : COLOR0;
};

float4 VSMain(ShadowSlimeVSInput v, uint instanceId : SV_InstanceID) : SV_Position {
    SlimeInstanceData inst = gSlimeInstances[gPush.objectIdx + instanceId];

    float3 wp, dummyN, dummyT;
    deformSlime1To1(inst, v.pos, float3(0.0f, 1.0f, 0.0f), float3(1.0f, 0.0f, 0.0f), v.color.a, wp, dummyN, dummyT);

    return mul(gShadow.lightViewProj[gPush.flags], float4(wp, 1.0f));
}
