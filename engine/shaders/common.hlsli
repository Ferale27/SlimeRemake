#ifndef SLIME_COMMON_HLSLI
#define SLIME_COMMON_HLSLI

// Global Bindless Descriptor Set (set = 0)
[[vk::binding(0, 0)]] SamplerState gSamplers[2]; // 0 = Linear Repeat, 1 = Linear Clamp
[[vk::binding(1, 0)]] Texture2D    gTextures[1024];

static const uint SAMPLER_REPEAT = 0;
static const uint SAMPLER_CLAMP  = 1;

// Per-Frame Scene Uniforms & GPU Material Tables (set = 1)
struct SceneUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4   cameraPosTime;          // xyz = cameraPos, w = time (seconds)
    float4   ambientSky;             // rgb = exact RenderDoc 2*cb2[0] = (0.8392, 0.6980, 0.5216) in Gamma space
    float4   ambientGround;          // rgb = warm ground bounce
    float4   sunDirIntensity;        // xyz = normalized direction TO sun, w = intensity
    float4   sunColor;               // rgb = sun tint in Gamma space
    float4   fogColor;               // rgb = horizon/fog tint
    float4   skyZenith;              // rgb = zenith color, w = dayTimeHours (0..24)
    float4   skyHorizon;             // rgb = horizon color, w = nightFactor (0..1)
    float4   fogParams;              // x = density, y = startDist, z = heightBase, w = heightFalloff
    float4   pointLightPosRadius[4]; // xyz = worldPos, w = radius (0 = disabled)
    float4   pointLightColor[4];     // rgb = color (Gamma), w = intensity
};

struct ObjectData {
    float4x4 model;
    float4x4 normalMat;
};

struct SlimeBodyMat {
    float4 topColor;
    float4 middleColor;
    float4 bottomColor;
    float4 glossParams;  // x=Gloss, y=GlossPower, z=UVHorizAdj, w=UVContrib
    float4 stripeRemap1; // minIn, maxIn, minOut, maxOut
    float4 bodyParams;   // x=BodyLightingContrib, y=StripeSpeed, z=StripeUV1, w=0
    uint   stripeTexIdx;
    uint   useStripes;
    uint   pad0;
    uint   pad1;
};

struct SlimeFaceMat {
    float4 color0;      // Eyes: EyeRed   | Mouth: MouthTop
    float4 color1;      // Eyes: EyeGreen | Mouth: MouthMid
    float4 color2;      // Eyes: EyeBlue  | Mouth: MouthBot
    float4 animParams0; // ScaleAmp, XScaleSpd, YScaleSpd, WiggleAmp
    float4 animParams1; // XWiggleSpd, YWiggleSpd, SmoothStepBase, Cutoff
    float4 extraParams; // EyeGlare, DepthGreen, DepthBlue, pad
    uint   faceAtlasTexIdx;
    uint   dripsTexIdx;
    uint   pad0;
    uint   pad1;
};

struct EnvMat {
    float4 rampUpper;
    float4 rampLower;
    float4 texScales0; // primary, detail, topperMain, topperDetail
    float4 texScales1; // noise, topperDepth, topperCoverage, topperDepthStrength
    float4 flags;      // isTopperOnly, gloss, glossPower, rampOffset
    uint   primaryTexIdx;
    uint   detailTexIdx;
    uint   topperMainTexIdx;
    uint   topperDetailTexIdx;
    uint   noiseMaskTexIdx;
    uint   topperDepthTexIdx;
    uint   pad0;
    uint   pad1;
};

[[vk::binding(0, 1)]] ConstantBuffer<SceneUniforms>  gScene;
[[vk::binding(1, 1)]] StructuredBuffer<ObjectData>   gObjects;
[[vk::binding(2, 1)]] StructuredBuffer<SlimeBodyMat> gSlimeBodyMats;
[[vk::binding(3, 1)]] StructuredBuffer<SlimeFaceMat> gSlimeFaceMats;
[[vk::binding(4, 1)]] StructuredBuffer<EnvMat>       gEnvMats;

struct DrawPushConstants {
    uint objectIdx;
    uint matIdx;
    uint flags;
    uint pad;
};
[[vk::push_constant]] DrawPushConstants gPush;

struct VSInput {
    [[vk::location(0)]] float3 pos     : POSITION;
    [[vk::location(1)]] float3 normal  : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0     : TEXCOORD0;
    [[vk::location(4)]] float2 uv1     : TEXCOORD1;
    [[vk::location(5)]] float4 color   : COLOR0;
};

// Exact IEC 61966-2-1 sRGB -> Linear conversion so Gamma-space Unity equations
// produce byte-identical values when written to our VK_FORMAT_B8G8R8A8_SRGB swapchain.
float3 srgbToLinear(float3 srgb) {
    float3 c = saturate(srgb);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, 2.4f);
    return lerp(hi, lo, step(c, 0.04045f));
}

float4 sampleBindless(uint texIdx, uint samplerIdx, float2 uv) {
    return gTextures[NonUniformResourceIndex(texIdx)].Sample(gSamplers[samplerIdx], uv);
}

// Atmospheric exponential distance + height fog with directional solar in-scattering (Gamma space)
float3 applyAtmosphericFog(float3 colGamma, float3 worldPos, float3 viewDirFromCam, float dist, out float outFogFactor) {
    float startDist  = gScene.fogParams.y;
    float d          = max(dist - startDist, 0.0f);
    float distFog    = 1.0f - exp(-d * gScene.fogParams.x);
    float heightAbove = max(worldPos.y - gScene.fogParams.z, 0.0f);
    float heightMod   = lerp(0.72f, 1.15f, exp(-heightAbove * gScene.fogParams.w));
    float fogFactor   = saturate(distFog * heightMod) * 0.78f;
    outFogFactor      = fogFactor;

    float3 sunDir     = normalize(gScene.sunDirIntensity.xyz);
    float  sunAlign   = saturate(dot(viewDirFromCam, sunDir));
    float  inScatter  = pow(sunAlign, 6.0f) * (1.0f - gScene.skyHorizon.w * 0.85f);
    float3 fogTint    = lerp(gScene.fogColor.rgb, gScene.sunColor.rgb * 1.06f, saturate(inScatter * 0.42f));
    return lerp(colGamma, fogTint, fogFactor);
}

// Evaluates up to 4 local ranch point lights (porch lamp, lanterns, market) in Gamma space
float3 evalRanchPointLights(float3 worldPos, float3 N) {
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float radius = gScene.pointLightPosRadius[i].w;
        if (radius <= 0.01f) continue;
        float3 toL   = gScene.pointLightPosRadius[i].xyz - worldPos;
        float  d2    = dot(toL, toL);
        float  r2    = radius * radius;
        if (d2 >= r2) continue;
        float  d     = sqrt(max(d2, 1e-5f));
        float3 Ldir  = toL / d;
        float  ndotl = saturate(dot(N, Ldir) * 0.72f + 0.28f); // soft stylized wrap diffuse
        float  atten = saturate(1.0f - d / radius);
        atten *= atten;
        acc += gScene.pointLightColor[i].rgb * (gScene.pointLightColor[i].w * atten * ndotl);
    }
    return acc;
}

#endif // SLIME_COMMON_HLSLI
