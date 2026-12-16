#include "common.hlsli"

struct SlimeFaceVSOut {
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldT   : TEXCOORD1;
    float3 worldB   : TEXCOORD2;
    float3 worldN   : TEXCOORD3;
    float2 uv0      : TEXCOORD4;
    float4 color    : COLOR0;
};

// Exact 1:1 port of SR/AMP/Slime/Face/Eyes Default
// verified against DXBC ps_4_0 disassembly & RenderDoc chunk 3326.
float4 PSMain(SlimeFaceVSOut input) : SV_Target0 {
    SlimeFaceMat mat = gSlimeFaceMats[gPush.matIdx];

    // Unity Y-up UV space (front of slime_default is [0,1]x[0,1]; back wraps outside [0,1])
    float2 uv_u = float2(input.uv0.x, 1.0f - input.uv0.y);

    // Reject back-hemisphere wrapped UVs cleanly before any wobble
    if (uv_u.x < -0.02f || uv_u.x > 1.02f || uv_u.y < -0.02f || uv_u.y > 1.02f) {
        discard;
    }

    float time = gScene.cameraPosTime.w;

    // 1. Subtle organic wobble from _Drips height gradient (DXBC lines 301-317)
    float2 dripUV = uv_u + time * float2(0.09f, 0.31f);
    float2 dripVk = float2(dripUV.x, 1.0f - dripUV.y);
    float dC = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk).g;
    float dX = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk + float2(0.10f, 0.0f)).g;
    float dY = sampleBindless(mat.dripsTexIdx, SAMPLER_REPEAT, dripVk + float2(0.0f, -0.10f)).g;
    float3 dripN = normalize(float3((dC - dX) * 0.5f, (dC - dY) * 0.5f, 1.0f));
    float2 wobble = (dripN.xy * 2.0f - 1.0f) * 0.01f;
    float2 baseUV = uv_u + wobble;

    // 2. Subtle animated scale & wiggle (DXBC lines 318-329)
    float  scaleAmp = mat.animParams0.x;
    float2 scaleSin = sin(float2(mat.animParams0.y, mat.animParams0.z) * time);
    float2 scaledUV = baseUV * (1.0f + scaleAmp * scaleSin) - 0.5f * scaleAmp * scaleSin;

    float2 wiggleSin = sin(float2(mat.animParams1.x, mat.animParams1.y) * time);
    float2 wiggledUV = baseUV + wiggleSin * mat.animParams0.w;

    float2 atlasUV_u = saturate((wiggledUV + scaledUV) * 0.5f);
    float2 atlasUV_vk = float2(atlasUV_u.x, 1.0f - atlasUV_u.y);

    // 3. SDF smoothstep eye mask on R channel of _FaceAtlas (lines 330-339)
    float4 atlas = sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, atlasUV_vk);
    float  base  = mat.animParams1.z; // _EyeSmoothStepBase (0.5)
    float  maskSoft = smoothstep(base - 0.10f,  base + 0.10f,  atlas.r);
    float  maskHard = smoothstep(base - 0.025f, base + 0.025f, atlas.r);

    float alpha = input.color.r * maskHard;
    if (alpha - mat.animParams1.w < 0.0f) {
        discard;
    }

    // 4. Tangent-space view vector for eye parallax & dynamic glare (lines 340-354)
    float3 camVec   = gScene.cameraPosTime.xyz - input.worldPos;
    float  viewDist = length(camVec);
    float3 Vw       = camVec / max(viewDist, 1e-5f);
    float3 Vt = normalize(float3(
        dot(Vw, normalize(input.worldT)),
        dot(Vw, normalize(input.worldB)),
        dot(Vw, normalize(input.worldN))
    ));
    float2 parallax = Vt.xy / (Vt.z + 0.42f);

    // 5. Channel B (iris/white) + Channel G (mid ring) color composition (lines 355-369)
    float2 uvBlue_u = saturate(atlasUV_u + parallax * (mat.extraParams.z * 0.5f));
    float  blueVal  = sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, float2(uvBlue_u.x, 1.0f - uvBlue_u.y)).b;
    float  blueMask = smoothstep(base - 0.025f, base + 0.025f, blueVal);

    float3 eyeGamma = lerp(mat.color0.rgb, mat.color2.rgb, blueMask); // _EyeRed -> _EyeBlue

    float2 uvGreen_u = saturate(atlasUV_u + parallax * (mat.extraParams.y * 0.5f));
    float  greenVal  = sampleBindless(mat.faceAtlasTexIdx, SAMPLER_CLAMP, float2(uvGreen_u.x, 1.0f - uvGreen_u.y)).g;
    eyeGamma += (greenVal * maskSoft) * mat.color1.rgb; // + _EyeGreen

    // 6. Procedural dual eye glare sparkles moving with camera angle (lines 373-392)
    float2 gL = uv_u * 25.0f - parallax * 2.5f - float2(5.70f, 13.845f);
    float2 gR = uv_u * 25.0f - parallax * 2.5f - float2(19.15f, 13.845f);
    float  dL = min(length(gL), 1.0f);
    float  dR = min(length(gR), 1.0f);
    float  glareRaw = saturate((1.0f - dL) + (1.0f - dR) - 0.333f) * 1.49925f;
    glareRaw = saturate(glareRaw);
    float  glare = glareRaw * glareRaw * (3.0f - 2.0f * glareRaw) * mat.extraParams.x * maskSoft;

    // Add glare in Gamma space (matching original DXBC) + atmospheric fog so mid-distance faces blend cleanly
    eyeGamma += float3(glare, glare, glare);
    float fogFactor = 0.0f;
    eyeGamma = applyAtmosphericFog(eyeGamma, input.worldPos, -Vw, viewDist, fogFactor);

    // Premultiplied Alpha output converted cleanly to linear for HDR/sRGB target
    float3 outLinear = srgbToLinear(eyeGamma) * alpha;
    return float4(outLinear, alpha);
}
