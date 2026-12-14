#include "common.hlsli"
#include "shadow_common.hlsli"

struct RanchInstanceData {
    float4x4 model;
    float4x4 normalMat;
    uint     matIdx;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

[[vk::binding(5, 1)]] StructuredBuffer<RanchInstanceData> gRanchInstances;

struct ShadowRanchVSInput {
    [[vk::location(0)]] float3 pos : POSITION;
};

float4 VSMain(ShadowRanchVSInput v, uint instanceId : SV_InstanceID) : SV_Position {
    RanchInstanceData inst = gRanchInstances[instanceId];
    float4 wp = mul(inst.model, float4(v.pos, 1.0f));
    return mul(gShadow.lightViewProj[gPush.flags], wp);
}
