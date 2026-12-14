#include "common.hlsli"

struct SkyVSOut {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

float2 grad2(float2 p) {
    float2 q = float2(
        dot(p, float2(127.1f, 311.7f)),
        dot(p, float2(269.5f, 183.3f))
    );
    return -1.0f + 2.0f * frac(sin(q) * 43758.5453123f);
}

float perlinNoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

    float a = dot(grad2(i + float2(0.0f, 0.0f)), f - float2(0.0f, 0.0f));
    float b = dot(grad2(i + float2(1.0f, 0.0f)), f - float2(1.0f, 0.0f));
    float c = dot(grad2(i + float2(0.0f, 1.0f)), f - float2(0.0f, 1.0f));
    float d = dot(grad2(i + float2(1.0f, 1.0f)), f - float2(1.0f, 1.0f));

    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 0.5f + 0.5f;
}

float fbmClouds(float2 p) {
    float v = 0.0f;
    v += 0.55f * perlinNoise(p);
    v += 0.30f * perlinNoise(p * 2.07f + float2(13.4f, 7.1f));
    v += 0.15f * perlinNoise(p * 4.19f + float2(27.2f, 19.3f));
    return v;
}

float4 PSMain(SkyVSOut input) : SV_Target0 {
    // Reconstruct world-space view ray from Vulkan NDC
    float4 farClip  = float4(input.ndc.x, input.ndc.y, 1.0f, 1.0f);
    float4 farWorld = mul(gScene.invViewProj, farClip);
    float3 dir      = normalize(farWorld.xyz / farWorld.w - gScene.cameraPosTime.xyz);

    // Exact level3 SkyboxDyno colors: _SkyColor=(0.059, 0.514, 0.651), _HorizonColor=(0.431, 0.882, 0.694)
    float3 zenithCol  = float3(0.059f, 0.514f, 0.651f);
    float3 midSkyCol  = float3(0.140f, 0.720f, 0.740f);
    float3 horizonCol = float3(0.431f, 0.882f, 0.694f);
    float3 groundCol  = float3(0.431f, 0.780f, 0.680f);

    float h = dir.y;
    float3 sky = (h >= 0.0f)
        ? lerp(horizonCol, lerp(midSkyCol, zenithCol, pow(saturate(h), 0.75f)), smoothstep(0.0f, 0.58f, h))
        : lerp(horizonCol, groundCol, smoothstep(0.0f, -0.35f, h));

    // Soft stylized drifting Far, Far Range clouds (no hard diagonal seams)
    if (h > 0.01f) {
        float2 cloudUv = dir.xz / (h + 0.30f) * 0.85f + float2(gScene.cameraPosTime.w * 0.005f, gScene.cameraPosTime.w * 0.002f);
        float  n       = fbmClouds(cloudUv);
        float  cloud   = smoothstep(0.52f, 0.67f, n) * smoothstep(0.01f, 0.16f, h) * smoothstep(0.85f, 0.28f, h);
        float3 cloudCol = lerp(float3(0.58f, 0.92f, 0.86f), float3(0.86f, 0.98f, 0.94f), smoothstep(0.55f, 0.76f, n));
        sky = lerp(sky, cloudCol, cloud * 0.75f);
    }

    // Warm sun halo & soft HDR sun disc (triggers soft Dual-Kawase Bloom)
    float3 sunDir  = normalize(gScene.sunDirIntensity.xyz);
    float  sunDot  = saturate(dot(dir, sunDir));
    float  sunHalo = pow(sunDot, 12.0f) * 0.24f;
    float  sunDisc = smoothstep(0.9965f, 0.9988f, sunDot);
    sky += gScene.sunColor.rgb * sunHalo;

    float3 hdrSky = srgbToLinear(sky) + float3(2.4f, 2.0f, 1.3f) * sunDisc;
    return float4(hdrSky, 1.0f);
}
