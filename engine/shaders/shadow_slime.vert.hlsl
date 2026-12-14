#include "common.hlsli"
#include "shadow_common.hlsli"

struct SlimeInstanceData {
    float4 posRadius;        // xyz = worldPos (anchored at bottom y=0), w = scale
    float4 yawSquashMatExpr; // x = yaw, y = squash, z = bodyMatIdx, w = exprIdx
};

[[vk::binding(7, 1)]] StructuredBuffer<SlimeInstanceData> gSlimeInstances;

struct ShadowSlimeVSInput {
    [[vk::location(0)]] float3 pos : POSITION;
};

float4 VSMain(ShadowSlimeVSInput v, uint instanceId : SV_InstanceID) : SV_Position {
    SlimeInstanceData inst = gSlimeInstances[gPush.objectIdx + instanceId];

    float sy  = clamp(1.0f + inst.yawSquashMatExpr.y, 0.55f, 1.55f);
    float sxz = rsqrt(sy);
    float sc  = inst.posRadius.w;

    float3 squashedPos = float3(v.pos.x * sxz, v.pos.y * sy, v.pos.z * sxz) * sc;

    float yaw = inst.yawSquashMatExpr.x;
    float sY  = sin(yaw);
    float cY  = cos(yaw);

    float3 rotPos = float3(
        squashedPos.x * cY + squashedPos.z * sY,
        squashedPos.y,
       -squashedPos.x * sY + squashedPos.z * cY
    );

    float3 wp = rotPos + inst.posRadius.xyz;
    return mul(gShadow.lightViewProj[gPush.flags], float4(wp, 1.0f));
}
