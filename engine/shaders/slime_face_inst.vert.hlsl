#include "common.hlsli"

struct SlimeInstanceData {
    float4 posRadius;
    float4 yawSquashMatExpr;
};

[[vk::binding(7, 1)]] StructuredBuffer<SlimeInstanceData> gSlimeInstances;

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

    float sy  = clamp(1.0f + inst.yawSquashMatExpr.y, 0.55f, 1.55f);
    float sxz = rsqrt(sy);
    float sc  = inst.posRadius.w;

    float3 squashedPos = float3(v.pos.x * sxz, v.pos.y * sy, v.pos.z * sxz) * sc;
    float3 squashedNrm = normalize(float3(v.normal.x / sxz, v.normal.y / sy, v.normal.z / sxz));
    float3 squashedTan = normalize(float3(v.tangent.x * sxz, v.tangent.y * sy, v.tangent.z * sxz));

    float yaw = inst.yawSquashMatExpr.x;
    float sY  = sin(yaw);
    float cY  = cos(yaw);

    float3 rotPos = float3(
        squashedPos.x * cY + squashedPos.z * sY,
        squashedPos.y,
       -squashedPos.x * sY + squashedPos.z * cY
    );
    float3 wn = normalize(float3(
        squashedNrm.x * cY + squashedNrm.z * sY,
        squashedNrm.y,
       -squashedNrm.x * sY + squashedNrm.z * cY
    ));
    float3 wt = normalize(float3(
        squashedTan.x * cY + squashedTan.z * sY,
        squashedTan.y,
       -squashedTan.x * sY + squashedTan.z * cY
    ));

    wt = normalize(wt - wn * dot(wn, wt));
    float3 wb = cross(wn, wt) * v.tangent.w;
    float3 wp = rotPos + inst.posRadius.xyz;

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
