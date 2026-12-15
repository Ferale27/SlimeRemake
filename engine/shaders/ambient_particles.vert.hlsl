#include "common.hlsli"

struct ParticleVSOut {
    float4 position : SV_Position;
    float2 quadUv   : TEXCOORD0;
    float4 color    : COLOR0;
};

float hash11(float p) {
    p = frac(p * 0.1031f);
    p *= p + 33.33f;
    p *= p + p;
    return frac(p);
}

ParticleVSOut VSMain(uint vertexId : SV_VertexID) {
    uint pid    = vertexId / 6u;
    uint corner = vertexId % 6u;

    static const float2 CORNERS[6] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f,  1.0f),
    };

    float fid = float(pid) + 1.0f;
    float rx  = hash11(fid * 1.17f);
    float ry  = hash11(fid * 2.39f + 17.3f);
    float rz  = hash11(fid * 3.71f + 41.7f);
    float r4  = hash11(fid * 5.13f + 73.1f);

    float  t       = gScene.cameraPosTime.w;
    float3 camPos  = gScene.cameraPosTime.xyz;
    float3 boxSize = float3(42.0f, 12.0f, 42.0f);

    // Gentle breeze & floating pollen drift wrapped toroidally around camera
    float3 drift = float3(
        t * (0.28f + 0.18f * r4) + sin(t * 0.65f + rx * 6.2831f) * 0.55f,
        sin(t * (0.55f + 0.35f * r4) + ry * 6.2831f) * 0.45f,
        t * 0.14f + cos(t * 0.52f + rz * 6.2831f) * 0.55f
    );
    float3 rel = frac(float3(rx, ry, rz) + (drift - camPos) / boxSize) - 0.5f;
    float3 wp  = camPos + rel * boxSize;
    wp.y = max(wp.y, 0.35f);

    float3 toCam = camPos - wp;
    float  dist  = length(toCam);
    float3 viewD = toCam / max(dist, 1e-4f);

    float3 upRef   = (abs(viewD.y) < 0.98f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 right   = normalize(cross(upRef, viewD));
    float3 up      = cross(viewD, right);

    float nightFactor = gScene.skyHorizon.w;
    float size        = lerp(0.032f, 0.056f, r4) * lerp(1.0f, 1.35f, nightFactor);
    float2 q          = CORNERS[corner];
    float3 vertWorld  = wp + (right * q.x + up * q.y) * size;

    float fadeNear = smoothstep(1.2f, 3.4f, dist);
    float fadeFar  = smoothstep(21.0f, 12.5f, dist);
    float twinkle  = 0.50f + 0.50f * sin(t * (1.8f + 2.2f * r4) + fid * 1.91f);
    float alpha    = fadeNear * fadeFar * twinkle * lerp(0.38f, 0.85f, nightFactor);

    float3 dayCol   = float3(1.35f, 1.18f, 0.68f); // warm sunlit pollen mote
    float3 nightCol = lerp(float3(0.45f, 1.65f, 1.30f), float3(1.60f, 1.25f, 0.48f), step(0.5f, r4));
    float3 pCol     = lerp(dayCol, nightCol, nightFactor);

    ParticleVSOut o;
    o.position = mul(gScene.viewProj, float4(vertWorld, 1.0f));
    o.quadUv   = q;
    o.color    = float4(pCol, alpha);
    return o;
}
