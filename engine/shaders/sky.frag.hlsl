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

float hash31(float3 p) {
    p = frac(p * 0.1031f);
    p += dot(p, p.yzx + 33.33f);
    return frac((p.x + p.y) * p.z);
}

float4 PSMain(SkyVSOut input) : SV_Target0 {
    // Reconstruct world-space view ray from Vulkan NDC
    float4 farClip  = float4(input.ndc.x, input.ndc.y, 1.0f, 1.0f);
    float4 farWorld = mul(gScene.invViewProj, farClip);
    float3 dir      = normalize(farWorld.xyz / farWorld.w - gScene.cameraPosTime.xyz);

    float  nightFactor = gScene.skyHorizon.w;
    float3 zenithCol   = gScene.skyZenith.rgb;
    float3 horizonCol  = gScene.skyHorizon.rgb;
    float3 midSkyCol   = lerp(horizonCol, zenithCol, 0.52f);
    float3 groundCol   = horizonCol * 0.88f;

    float h = dir.y;
    float3 sky = (h >= 0.0f)
        ? lerp(horizonCol, lerp(midSkyCol, zenithCol, pow(saturate(h), 0.72f)), smoothstep(0.0f, 0.56f, h))
        : lerp(horizonCol, groundCol, smoothstep(0.0f, -0.35f, h));

    // Soft warm horizon atmospheric haze band
    float3 sunDir = normalize(gScene.sunDirIntensity.xyz);
    float  sunDot = saturate(dot(dir, sunDir));
    float  hazeBand = exp(-abs(h) * 7.5f) * (1.0f - nightFactor * 0.65f);
    sky = lerp(sky, lerp(horizonCol, gScene.sunColor.rgb * 1.08f, pow(sunDot, 3.0f) * 0.55f), hazeBand * 0.35f);

    // Subtle twinkling stars visible at twilight/night
    if (nightFactor > 0.05f && h > 0.02f) {
        float3 cell = floor(dir * 190.0f);
        float  rnd  = hash31(cell);
        if (rnd > 0.992f) {
            float twinkle = 0.65f + 0.35f * sin(gScene.cameraPosTime.w * 2.4f + rnd * 120.0f);
            float starAmt = smoothstep(0.02f, 0.22f, h) * nightFactor * twinkle;
            sky += float3(0.85f, 0.92f, 1.00f) * starAmt * 0.95f;
        }
    }

    // Iconic Far, Far Range distant ringed planet softly blended into the upper sky
    float3 planetDir = normalize(float3(-0.56f, 0.44f, -0.70f));
    float  pCos      = dot(dir, planetDir);
    if (pCos > 0.988f && h > 0.05f) {
        float  pEdge   = smoothstep(0.9905f, 0.9916f, pCos);
        float3 pRight  = normalize(cross(float3(0.0f, 1.0f, 0.0f), planetDir));
        float3 pUp     = cross(planetDir, pRight);
        float2 pLocal  = float2(dot(dir - planetDir, pRight), dot(dir - planetDir, pUp)) * 7.8f;
        float  pLit    = saturate(dot(normalize(float3(pLocal.x, pLocal.y, 0.7f)), sunDir) * 0.65f + 0.45f);
        float  pBands  = 0.88f + 0.12f * sin(pLocal.y * 8.5f + pLocal.x * 2.0f);
        float3 pCol    = lerp(zenithCol * 1.15f, float3(0.95f, 0.78f, 0.72f), pLit * pBands);
        float  pAlpha  = pEdge * lerp(0.32f, 0.62f, nightFactor);
        sky = lerp(sky, pCol, pAlpha);
    }

    // Authentic Steam `SR/AMP/Skybox/Clouds1Layer` using real extracted `PerlinFullSoft_alpha.png`
    // (faster than multi-octave procedural Perlin and matches Steam's painterly stylized ribbons 1:1)
    if (h > 0.01f) {
        uint   cloudTexIdx = (uint)(gScene.fogColor.w + 0.5f);
        float  t           = gScene.cameraPosTime.w;
        float2 skyPlane    = dir.xz / (h + 0.34f);
        float2 uv1         = skyPlane * 0.145f + float2(t * 0.0022f, t * 0.0009f);
        float2 uv2         = skyPlane * 0.092f + float2(-t * 0.0014f, t * 0.0016f) + float2(0.37f, 0.61f);
        float  n           = 0.0f;
        float  nSun        = 0.0f;
        if (cloudTexIdx > 1u) {
            float s1    = sampleBindless(cloudTexIdx, SAMPLER_REPEAT, uv1).r;
            float s2    = sampleBindless(cloudTexIdx, SAMPLER_REPEAT, uv2).r;
            n           = s1 * 0.62f + s2 * 0.38f;
            float2 sOff = sunDir.xz * 0.032f;
            float s1Sun = sampleBindless(cloudTexIdx, SAMPLER_REPEAT, uv1 + sOff).r;
            float s2Sun = sampleBindless(cloudTexIdx, SAMPLER_REPEAT, uv2 + sOff).r;
            nSun        = s1Sun * 0.62f + s2Sun * 0.38f;
        } else {
            float nBase  = fbmClouds(skyPlane * 0.62f + float2(t * 0.004f, t * 0.0018f));
            float nBroad = perlinNoise(skyPlane * 0.30f + float2(5.2f, 2.7f));
            n            = nBase * 0.62f + nBroad * 0.38f;
            nSun         = n;
        }
        float  horizonFade = smoothstep(0.015f, 0.10f, h) * smoothstep(0.92f, 0.22f, h);
        // Steam `Clouds 1 layer` (`_Softness = 0.043`, `_NoiseRemapMin/Max = 0.432..0.543`):
        // crisp cartoon cloud islands with clean turquoise underside rim and soft sunlit core
        float  cloud       = smoothstep(0.492f, 0.518f, n) * horizonFade;
        float  innerRim    = smoothstep(0.510f, 0.565f, n);
        float  litEdge     = saturate((n - nSun) * 4.5f + 0.58f);
        // Exact Steam `Clouds 1 layer` palette: pale mint-cyan core + bright aqua-teal shading rim
        float3 cloudDark   = lerp(float3(0.32f, 0.86f, 0.88f), float3(0.05f, 0.16f, 0.36f), nightFactor);
        float3 cloudLit    = lerp(float3(0.76f, 0.99f, 0.95f), gScene.sunColor.rgb * 1.06f, 0.16f);
        cloudLit           = lerp(cloudLit, float3(0.28f, 0.40f, 0.58f), nightFactor);
        float3 cloudCol    = lerp(cloudDark, cloudLit, saturate(innerRim * 0.65f + litEdge * 0.45f));
        sky = lerp(sky, cloudCol, cloud * lerp(0.92f, 0.48f, nightFactor));
    }

    // Warm sun/moon halo & soft HDR celestial disc (triggers soft Dual-Kawase Bloom)
    float  sunHalo = pow(sunDot, 10.0f) * lerp(0.28f, 0.14f, nightFactor);
    float  sunDisc = smoothstep(0.9965f, 0.9988f, sunDot);
    sky += gScene.sunColor.rgb * sunHalo;

    float3 discHdr = lerp(float3(2.4f, 2.0f, 1.3f), float3(0.95f, 1.15f, 1.55f), nightFactor);
    float3 hdrSky  = srgbToLinear(sky) + discHdr * sunDisc;
    return float4(hdrSky, 1.0f);
}
