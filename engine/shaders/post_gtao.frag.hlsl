[[vk::binding(0, 0)]] Texture2D<float> gDepth;
[[vk::binding(1, 0)]] SamplerState     gLinearClamp;

struct PostPush {
    float4 p0; // x=tanHalfFov, y=aspect, z=zNear, w=zFar
    float4 p1; // x=invW, y=invH, z=worldRadius, w=power
};
[[vk::push_constant]] PostPush gPc;

struct FSIn {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float linearizeDepth(float d) {
    float zNear = gPc.p0.z;
    float zFar  = gPc.p0.w;
    return (zNear * zFar) / max(zFar - d * (zFar - zNear), 1e-5f);
}

float3 reconstructViewPos(float2 uv, float zView) {
    float2 ndc = uv * 2.0f - 1.0f;
    float  x   =  ndc.x * gPc.p0.x * gPc.p0.y * zView;
    float  y   = -ndc.y * gPc.p0.x * zView;
    return float3(x, y, -zView);
}

// Interleaved Gradient Noise (Jimenez) for banding-free per-pixel direction jitter
float ign(float2 pix) {
    return frac(52.9829189f * frac(dot(pix, float2(0.06711056f, 0.00583715f))));
}

float PSMain(FSIn input) : SV_Target0 {
    float dCenter = gDepth.SampleLevel(gLinearClamp, input.uv, 0.0f).r;
    if (dCenter >= 0.9998f) {
        return 1.0f; // Sky: no ambient occlusion
    }

    float  zC = linearizeDepth(dCenter);
    float3 P  = reconstructViewPos(input.uv, zC);

    // Reconstruct geometric normal from neighbor depth derivatives (smallest slope picks true surface across edges)
    float2 tx = gPc.p1.xy;
    float  zR = linearizeDepth(gDepth.SampleLevel(gLinearClamp, input.uv + float2(tx.x, 0.0f), 0.0f).r);
    float  zL = linearizeDepth(gDepth.SampleLevel(gLinearClamp, input.uv - float2(tx.x, 0.0f), 0.0f).r);
    float  zD = linearizeDepth(gDepth.SampleLevel(gLinearClamp, input.uv + float2(0.0f, tx.y), 0.0f).r);
    float  zU = linearizeDepth(gDepth.SampleLevel(gLinearClamp, input.uv - float2(0.0f, tx.y), 0.0f).r);

    float3 dPdx = (abs(zR - zC) < abs(zL - zC))
        ? (reconstructViewPos(input.uv + float2(tx.x, 0.0f), zR) - P)
        : (P - reconstructViewPos(input.uv - float2(tx.x, 0.0f), zL));
    float3 dPdy = (abs(zD - zC) < abs(zU - zC))
        ? (reconstructViewPos(input.uv + float2(0.0f, tx.y), zD) - P)
        : (P - reconstructViewPos(input.uv - float2(0.0f, tx.y), zU));

    float3 N = normalize(cross(dPdy, dPdx));
    if (N.z < 0.0f) N = -N;

    float worldRadius = gPc.p1.z;
    // Project world-space radius to UV radius (clamped so close-ups stay cache-friendly)
    float uvRadiusY = clamp(worldRadius / max(2.0f * zC * gPc.p0.x, 1e-4f), 0.004f, 0.085f);
    float2 uvRadius = float2(uvRadiusY / max(gPc.p0.y, 0.1f), uvRadiusY);

    float randAngle = ign(input.position.xy) * 6.2831853f;
    float randStep  = ign(input.position.xy + float2(17.0f, 31.0f));

    static const int NUM_DIRS  = 4;
    static const int NUM_STEPS = 3;
    float occ = 0.0f;

    // Precompute initial direction once and rotate by 90 deg per iteration (zero sin/cos inside loop!)
    float sa, ca;
    sincos(randAngle, sa, ca);
    float2 unitDir = float2(ca, sa);
    const float maxDistSq = (worldRadius * 1.6f) * (worldRadius * 1.6f);
    const float invFalloffR = 1.0f / (worldRadius * 1.45f);

    [unroll]
    for (int d = 0; d < NUM_DIRS; ++d) {
        float2 dir = unitDir * uvRadius;
        float  maxElev = 0.0f;

        [unroll]
        for (int s = 1; s <= NUM_STEPS; ++s) {
            float  fracS = (float(s) - 0.5f + randStep * 0.5f) * (1.0f / float(NUM_STEPS));
            float2 suv   = input.uv + dir * fracS;
            if (suv.x < 0.0f || suv.x > 1.0f || suv.y < 0.0f || suv.y > 1.0f) continue;

            float sd = gDepth.SampleLevel(gLinearClamp, suv, 0.0f).r;
            if (sd >= 0.9998f) continue;

            float3 S      = reconstructViewPos(suv, linearizeDepth(sd));
            float3 diff   = S - P;
            float  distSq = dot(diff, diff);
            if (distSq < 1e-8f || distSq > maxDistSq) continue;

            float invDist = rsqrt(distSq);
            float dist    = distSq * invDist;
            float nd      = dot(N, diff) * invDist - 0.12f;
            float falloff = saturate(1.0f - dist * invFalloffR);
            maxElev = max(maxElev, saturate(nd) * falloff * falloff);
        }
        occ += maxElev;
        unitDir = float2(-unitDir.y, unitDir.x); // exact 90 deg rotation (zero ALU mul!)
    }

    float ao = saturate(1.0f - (occ / float(NUM_DIRS)) * gPc.p1.w);
    // Fade AO out gently in far distance fog
    float distFade = saturate((zC - 65.0f) / 35.0f);
    return lerp(ao, 1.0f, distFade);
}
