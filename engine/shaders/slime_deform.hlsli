#ifndef SLIME_DEFORM_HLSLI
#define SLIME_DEFORM_HLSLI

struct SlimeInstanceData {
    float4 posScale;     // xyz = sphere center worldPos, w = uniform scale (r / 0.5)
    float4 rotQuat;      // xyzw = exact 3D RigidBody orientation quaternion
    float4 rubberOffset; // xyz = exact RubberBoneEffect Appearance-local offset, w = idlePhase
};

[[vk::binding(7, 1)]] StructuredBuffer<SlimeInstanceData> gSlimeInstances;

float3 quatRotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Position-only 6-bone Linear Blend Skinning (used by depth-only CSM shadow pass & shared by deformSlime1To1)
float3 deformSlimePosOnly(SlimeInstanceData inst, float3 localPos, float wRubber) {
    float4 q      = inst.rotQuat;
    float  sc     = inst.posScale.w;
    float3 rubOff = inst.rubberOffset.xyz;

    // Subtle 1.967s Idle clip breathing sway (resources.assets pid=1936)
    float idleT = gScene.cameraPosTime.w * (6.2831853f / 1.9667f) + inst.rubberOffset.w;
    float idleY = (0.5f - 0.5f * cos(idleT)) * 0.024f;

    // 1. Exact 6-bone Linear Blend Skinning in Appearance space (y in [0..1])
    float3 skinnedPos = localPos + rubOff * wRubber + float3(0.0f, idleY * saturate(localPos.y), 0.0f);

    // 2. Transform from Appearance space to Rigidbody sphere-center space (Appearance localPos = (0, -0.5, 0))
    float3 bodyPos = (skinnedPos - float3(0.0f, 0.5f, 0.0f)) * sc;

    // 3. Rotate by exact 3D RigidBody orientation quaternion q and translate to sphere center
    return quatRotate(q, bodyPos) + inst.posScale.xyz;
}

// Exact 1:1 Unity Slime Rig & RubberBoneEffect 6-Bone Linear Blend Skinning:
// - Bones 0,1,3,4 (bone_skin_rig/fro/lef/bac) translate by exact RubberBoneEffect localOffset
// - Bones 2,5 (bone_skin_bot/top) remain anchored to Appearance -> w_rubber = w[0]+w[1]+w[3]+w[4] baked in vertex color.a
// - Appearance is at local (0, -0.5, 0) relative to the RigidBody sphere center, rotated by 3D quaternion rotQuat
void deformSlime1To1(
    SlimeInstanceData inst,
    float3 localPos,
    float3 localNrm,
    float3 localTan,
    float  wRubber,
    out float3 outWorldPos,
    out float3 outWorldNrm,
    out float3 outWorldTan
) {
    outWorldPos = deformSlimePosOnly(inst, localPos, wRubber);

    float4 q      = inst.rotQuat;
    float3 rubOff = inst.rubberOffset.xyz;

    // 4. Gently adapt surface normal to rubber sag/lag so glossy highlight tracks the deformed jelly
    float3 nMod = normalize(localNrm - float3(rubOff.x, rubOff.y * 0.55f, rubOff.z) * (wRubber * 0.45f));
    outWorldNrm = normalize(quatRotate(q, nMod));
    outWorldTan = normalize(quatRotate(q, localTan));
}

#endif // SLIME_DEFORM_HLSLI
