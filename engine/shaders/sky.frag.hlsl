#include "common.hlsli"

struct SkyVSOut {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

float4 PSMain(SkyVSOut input) : SV_Target0 {
    // Reconstruct world-space view ray from Vulkan NDC
    float4 farClip  = float4(input.ndc.x, input.ndc.y, 1.0f, 1.0f);
    float4 farWorld = mul(gScene.invViewProj, farClip);
    float3 dir      = normalize(farWorld.xyz / farWorld.w - gScene.cameraPosTime.xyz);

    // Sunny Far, Far Range Ranch daytime sky gradient (Gamma space)
    float3 zenithCol  = float3(0.18f, 0.56f, 0.94f);
    float3 midSkyCol  = float3(0.42f, 0.78f, 0.96f);
    float3 horizonCol = float3(0.76f, 0.92f, 0.95f);
    float3 groundCol  = float3(0.55f, 0.74f, 0.72f);

    float h = dir.y;
    float3 sky = (h >= 0.0f)
        ? lerp(horizonCol, lerp(midSkyCol, zenithCol, pow(saturate(h), 0.75f)), smoothstep(0.0f, 0.55f, h))
        : lerp(horizonCol, groundCol, smoothstep(0.0f, -0.35f, h));

    // Warm sun halo & soft sun disc matching Ranch sunlight direction
    float3 sunDir = normalize(gScene.sunDirIntensity.xyz);
    float sunDot = saturate(dot(dir, sunDir));
    float sunHalo = pow(sunDot, 12.0f) * 0.25f;
    float sunDisc = smoothstep(0.9965f, 0.9988f, sunDot) * 0.75f;
    sky += gScene.sunColor.rgb * (sunHalo + sunDisc);

    return float4(srgbToLinear(sky), 1.0f);
}
