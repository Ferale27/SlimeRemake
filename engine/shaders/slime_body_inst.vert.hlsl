#include "common.hlsli"

struct SlimeInstanceData {
    float4 posRadius;       // xyz = worldPos (anchored at bottom y=0), w = scale
    float4 yawSquashMatExpr; // x = yaw, y = squash, z = bodyMatIdx, w = exprIdx
};

[[vk::binding(7, 1)]] StructuredBuffer<SlimeInstanceData> gSlimeInstances;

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

SlimeBodyVSOut VSMain(SlimeBodyVSInput v, uint instanceId : SV_InstanceID) {
    // gPush.objectIdx serves as baseInstance offset for instanced slime batches
    SlimeInstanceData inst = gSlimeInstances[gPush.objectIdx + instanceId];

    // Volume-preserving jelly squash & stretch (scaleXZ^2 * scaleY = 1.0)
    float sy  = clamp(1.0f + inst.yawSquashMatExpr.y, 0.55f, 1.55f);
    float sxz = rsqrt(sy);
    float sc  = inst.posRadius.w;

    float3 squashedPos = float3(v.pos.x * sxz, v.pos.y * sy, v.pos.z * sxz) * sc;
    float3 squashedNrm = normalize(float3(v.normal.x / sxz, v.normal.y / sy, v.normal.z / sxz));

    float yaw = inst.yawSquashMatExpr.x;
    float sY  = sin(yaw);
    float cY  = cos(yaw);

    float3 rotPos = float3(
        squashedPos.x * cY + squashedPos.z * sY,
        squashedPos.y,
       -squashedPos.x * sY + squashedPos.z * cY
    );
    float3 rotNrm = normalize(float3(
        squashedNrm.x * cY + squashedNrm.z * sY,
        squashedNrm.y,
       -squashedNrm.x * sY + squashedNrm.z * cY
    ));

    float3 wp = rotPos + inst.posRadius.xyz;

    SlimeBodyVSOut o;
    o.position = mul(gScene.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNrm = rotNrm;
    o.uv0      = v.uv0;
    o.uv1      = v.uv1;
    return o;
}
