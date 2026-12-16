"""
Phase 3 Real Ranch Extractor for SlimeEngine.

Extracts the full `cellRanch_Home` hierarchy from Slime Rancher (`level3` + `sharedassets2/3` + `resources`)
in strictly read-only mode, cooking:
  - `assets_cooked/ranch_home/meshes/mesh_XXXX.smesh` (deduplicated unique meshes, Unity LH -> Vulkan RH CCW)
  - `assets_cooked/ranch_home/textures/*.png` (all referenced albedo/topper/detail/noise textures)
  - `assets_cooked/ranch_home/materials.json`
  - `assets_cooked/ranch_home/ranch_instances.json` (world transforms shifted so courtyard center = (0,0,0))
  - `assets_cooked/ranch_home/ranch_colliders.scol` (static MeshCollider triangles + BoxCollider OBBs for Jolt)
  - `assets_cooked/ranch_home/heightgrid.bin` (256x256 fast courtyard height & normal grid for 5,000 AVX2 slimes)
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import UnityPy
from UnityPy.helpers.MeshHelper import MeshHandler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_common import cook_unity_mesh, export_texture_png, srgb_to_linear_rgba

DEFAULT_DATA_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Slime Rancher\SlimeRancher_Data")
OUT_ROOT = Path("assets_cooked/ranch_home")

# Center of the open Ranch courtyard in Unity World Space (near areaPlane01 / house front)
ORIGIN_UNITY = np.array([101.4, 12.25, -114.6], dtype=np.float64)

# Shaders / material names that are invisible triggers, holographic projectors, or glass/FX overlays
SKIP_SHADER_KEYWORDS = (
    "projector",
    "additive",
    "vitamizer",
    "corralbarrier",
    "ranchbarrier",
    "solarshield",
    "vac cone",
    "particles/",
    "fx/",
)
SKIP_NAME_KEYWORDS = (
    "buildsite_",
    "lightcolumn",
    "airnet",
    "corralbarrier",
    "_proxy",
    "trigger",
    "fx_",
)


def trs_to_mat4(pos: Any, rot: Any, scl: Any) -> np.ndarray:
    """Builds a 4x4 column-vector TRS matrix in Unity coordinates."""
    qx, qy, qz, qw = float(rot.x), float(rot.y), float(rot.z), float(rot.w)
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-8:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    sx, sy, sz = float(scl.x), float(scl.y), float(scl.z)

    m = np.eye(4, dtype=np.float64)
    m[0, 0] = (1.0 - 2.0 * (yy + zz)) * sx
    m[0, 1] = (2.0 * (xy - wz)) * sy
    m[0, 2] = (2.0 * (xz + wy)) * sz
    m[0, 3] = float(pos.x)

    m[1, 0] = (2.0 * (xy + wz)) * sx
    m[1, 1] = (1.0 - 2.0 * (xx + zz)) * sy
    m[1, 2] = (2.0 * (yz - wx)) * sz
    m[1, 3] = float(pos.y)

    m[2, 0] = (2.0 * (xz - wy)) * sx
    m[2, 1] = (2.0 * (yz + wx)) * sy
    m[2, 2] = (1.0 - 2.0 * (xx + yy)) * sz
    m[2, 3] = float(pos.z)
    return m


def unity_mat_to_vulkan(m_unity: np.ndarray, shift_origin: bool = True) -> np.ndarray:
    """
    Converts a Unity LH column-vector 4x4 transform matrix into Vulkan RH space
    consistent with Z-flipped .smesh vertices:
      p_vk = S_z * p_unity  =>  M_vk = S_z * M_unity * S_z
    and shifts world origin so ORIGIN_UNITY maps to (0, 0, 0).
    """
    m = m_unity.copy()
    if shift_origin:
        m[0, 3] -= ORIGIN_UNITY[0]
        m[1, 3] -= ORIGIN_UNITY[1]
        m[2, 3] -= ORIGIN_UNITY[2]

    # Conjugate by diag(1, 1, -1, 1): flips signs of row 2 and col 2 (except [2,2])
    m[2, :] *= -1.0
    m[:, 2] *= -1.0
    return m


def mat_to_col_major_list(m: np.ndarray) -> list[float]:
    # GLM mat4 is column-major
    return [round(float(m[r, c]), 6) for c in range(4) for r in range(4)]


def _read_material_raw(mat_obj: Any) -> dict[str, Any]:
    shader_name = ""
    try:
        if mat_obj.m_Shader and mat_obj.m_Shader.path_id != 0:
            sh = mat_obj.m_Shader.read()
            pf = getattr(sh, "m_ParsedForm", None)
            shader_name = getattr(pf, "m_Name", "") if pf else (sh.m_Name or "")
    except Exception:
        pass

    kw_raw = getattr(mat_obj, "m_ShaderKeywords", "")
    if isinstance(kw_raw, (list, tuple)):
        keywords = set(kw_raw)
    elif isinstance(kw_raw, str):
        keywords = set(kw_raw.split())
    else:
        keywords = set()

    sp = mat_obj.m_SavedProperties
    colors: dict[str, list[float]] = {}
    for k, v in sp.m_Colors:
        colors[k] = [round(float(v.r), 5), round(float(v.g), 5), round(float(v.b), 5), round(float(v.a), 5)]

    floats: dict[str, float] = {k: round(float(v), 5) for k, v in sp.m_Floats}

    raw_texs: dict[str, dict[str, Any]] = {}
    for k, tv in sp.m_TexEnvs:
        if tv.m_Texture and tv.m_Texture.path_id != 0:
            try:
                td = tv.m_Texture.read()
                if td.object_reader.type.name != "Texture2D":
                    continue
                raw_texs[k] = {
                    "tex_obj": td,
                    "scale": [round(float(tv.m_Scale.x), 5), round(float(tv.m_Scale.y), 5)],
                    "offset": [round(float(tv.m_Offset.x), 5), round(float(tv.m_Offset.y), 5)],
                }
            except Exception:
                pass

    return {
        "name": mat_obj.m_Name or "UnnamedMat",
        "shader": shader_name,
        "keywords": keywords,
        "colors": colors,
        "floats": floats,
        "raw_texs": raw_texs,
    }


def extract_material_entry(
    raw_mat: dict[str, Any],
    textures_dir: Path,
    textures_registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    shader_name: str = raw_mat["shader"]
    keywords: set[str] = raw_mat["keywords"]
    colors: dict[str, list[float]] = raw_mat["colors"]
    floats: dict[str, float] = raw_mat["floats"]
    raw_texs: dict[str, dict[str, Any]] = raw_mat["raw_texs"]

    def export_slot(slot_name: str | None) -> tuple[str, list[float], list[float]]:
        if not slot_name or slot_name not in raw_texs:
            return "", [1.0, 1.0], [0.0, 0.0]
        entry = raw_texs[slot_name]
        info = export_texture_png(entry["tex_obj"], textures_dir, slot_name, textures_registry)
        return info["file"], entry["scale"], entry["offset"]

    def first_present(*names: str) -> str | None:
        for n in names:
            if n in raw_texs:
                return n
        return None

    low_sh = shader_name.lower()
    is_triplanar = "triplanar" in low_sh
    is_topper_only = "topper only" in low_sh
    is_recolor = shader_name.startswith("SR/Actor/Recolor")
    is_window = "ranchwindow" in low_sh
    is_leaves = "leaves" in low_sh
    is_vac_glass = "vac (glass)" in low_sh
    is_glass = is_vac_glass or (shader_name == "Standard" and "_ALPHABLEND_ON" in keywords)
    is_lucky_cat = "matcap stripe" in low_sh
    is_shimmer = "shimmer body" in low_sh
    use_mesh_uvs = floats.get("_UseMeshUVs", 0.0) > 0.5

    # SR/Paintlight/Leaves is opaque world-space triplanar (A=255 everywhere in DXBC);
    # only actual alpha-test shaders (GrassUV / AlphaTest / Cutout) use alpha_cutoff.
    alpha_cutoff = 0.0
    if not is_leaves and any(k in low_sh for k in ("grassuv", "alphatest", "cutout")):
        alpha_cutoff = floats.get("_Cutoff", 0.45)
        if alpha_cutoff <= 0.0:
            alpha_cutoff = 0.45

    base_color = colors.get("_Color", [1.0, 1.0, 1.0, 1.0])
    recolor_dark: list[list[float]] = []
    recolor_lit: list[list[float]] = []
    if is_recolor:
        for ci in range(8):
            c0 = colors.get(f"_Color{ci}0", [0.5, 0.5, 0.5, 1.0])
            c1 = colors.get(f"_Color{ci}1", c0)
            recolor_dark.append(c0)
            recolor_lit.append(c1)

    has_topper_tex = "_Topper_MainTex" in raw_texs
    topper_cov = floats.get("_TopperCoverage", 0.75 if has_topper_tex else 0.0)
    has_topper = has_topper_tex and (is_topper_only or topper_cov > 0.001)

    p_tex, p_scale, p_offset = "", [1.0, 1.0], [0.0, 0.0]
    d_tex, d_scale, _ = "", [0.2, 0.2], [0.0, 0.0]
    tm_tex, tm_scale, _ = "", [0.25, 0.25], [0.0, 0.0]
    td_tex, td_scale, td_offset = "", [0.2, 0.2], [0.0, 0.0]
    noise_tex, noise_scale, _ = "", [0.2, 0.2], [0.0, 0.0]
    depth_tex, depth_scale, _ = "", [0.25, 0.25], [0.0, 0.0]
    topper_depth_tex, topper_depth_scale = "", [0.25, 0.25]
    ao_tex, ao_scale, _ = "", [1.0, 1.0], [0.0, 0.0]
    override_tex = ""

    if is_recolor:
        p_tex, p_scale, _ = export_slot("_ColorMask")
        d_tex, d_scale, _ = export_slot("_Normal")
        tm_tex, tm_scale, _ = export_slot("_PaintStrokes")
        td_tex, _, _ = export_slot("_GlowRamp")
        ao_tex, _, _ = export_slot("_AmbientOcclusion")
        override_tex, _, _ = export_slot("_Override")
        if not tm_tex:
            tm_scale = [0.12, 0.12]
        # Store _Normal scale in topper_detail_scale for existing RanchWorld.cpp packing
        td_scale = d_scale if d_tex else [0.25, 0.25]
    elif is_window:
        p_tex, p_scale, p_offset = export_slot("_Interior")
        d_tex, d_scale, _ = export_slot("_InteriorShadow")
        tm_tex, _, _ = export_slot("_MatCap")
        td_tex, td_scale, td_offset = export_slot(first_present("_IneriorFurniture", "_InteriorFurniture"))
        depth_tex, depth_scale, _ = export_slot("_InteriorDepth")
        ao_tex, ao_scale, _ = export_slot("_Normal")
        tm_scale = [1.0, 1.0]
    elif is_leaves:
        p_tex, p_scale, _ = export_slot("_PrimaryTex")
        d_tex, d_scale, _ = export_slot("_DetailTex")
        tm_tex, tm_scale, _ = export_slot("_CoreTex")
        noise_tex, noise_scale, _ = export_slot("_DetailNoiseMask")
        depth_tex, depth_scale, _ = export_slot("_Depth")
    elif is_glass:
        if is_vac_glass:
            p_tex, p_scale, _ = export_slot("_Detail")
            d_tex, d_scale, _ = export_slot("_Normal")
            tm_tex, tm_scale, _ = export_slot("_MainTex")
        else:
            p_tex, p_scale, _ = export_slot("_MainTex")
            d_tex, d_scale, _ = export_slot("_EmissionMap")
    elif is_lucky_cat:
        p_tex, p_scale, _ = export_slot("_StripeTexture")
        tm_tex, tm_scale, _ = export_slot("_CubemapOverride")
        base_color = colors.get("_TopColor", [1.0, 0.8415, 0.2279, 1.0])
    elif is_shimmer:
        p_tex, p_scale, _ = export_slot("_Noise")
        d_tex, d_scale, _ = export_slot("_Sparkles")
        base_color = [0.65, 0.88, 1.0, 1.0]
    else:
        p_slot = first_present("_PrimaryTex", "_MainTex", "_Albedo", "_PrimaryLowerTex", "_MatCap", "_ColorRamp")
        d_slot = first_present("_DetailTex", "_BumpMap")
        p_tex, p_scale, _ = export_slot(p_slot)
        d_tex, d_scale, _ = export_slot(d_slot)
        if has_topper:
            tm_tex, tm_scale, _ = export_slot("_Topper_MainTex")
            td_tex, td_scale, _ = export_slot("_TopperDetailTex")
        noise_tex, noise_scale, _ = export_slot("_DetailNoiseMask")
        # Preserve BOTH _Depth (for base rocks/cliffs/wood) AND _TopperDepth (for upward topper)
        base_d_slot = first_present("_Depth", "_TopperDepth")
        depth_tex, depth_scale, _ = export_slot(base_d_slot)
        if has_topper and "_TopperDepth" in raw_texs:
            topper_depth_tex, topper_depth_scale, _ = export_slot("_TopperDepth")

    return {
        "name": raw_mat["name"],
        "shader": shader_name,
        "is_triplanar": is_triplanar,
        "is_topper_only": is_topper_only,
        "is_recolor": is_recolor,
        "is_window": is_window,
        "is_leaves": is_leaves,
        "is_glass": is_glass,
        "is_vac_glass": is_vac_glass,
        "is_special_prop": is_lucky_cat or is_shimmer,
        "use_mesh_uvs": use_mesh_uvs,
        "has_topper": has_topper,
        "alpha_cutoff": alpha_cutoff,
        "base_color": base_color,
        "ramp_upper": colors.get("_RampUpper", [0.6324, 0.5379, 0.3348, 1.0]),
        "ramp_lower": colors.get("_SeaLevelRampLower", [0.3098, 0.4078, 0.3922, 1.0]),
        "topper_coverage": topper_cov,
        "topper_depth_strength": floats.get("_TopperDepthStrength", 0.5),
        "top_or_bottom": floats.get("_ToporBottom", 0.0),
        "gloss": floats.get("_Gloss", 0.0),
        "furniture_spread": floats.get("_FurnitureSpread", 0.333),
        "primary_tex": p_tex,
        "primary_scale": p_scale,
        "primary_offset": p_offset,
        "detail_tex": d_tex,
        "detail_scale": d_scale,
        "topper_main_tex": tm_tex,
        "topper_main_scale": tm_scale,
        "topper_detail_tex": td_tex,
        "topper_detail_scale": td_scale,
        "topper_detail_offset": td_offset,
        "noise_tex": noise_tex,
        "noise_scale": noise_scale,
        "depth_tex": depth_tex,
        "depth_scale": depth_scale,
        "topper_depth_tex": topper_depth_tex,
        "topper_depth_scale": topper_depth_scale,
        "ao_tex": ao_tex,
        "ao_scale": ao_scale,
        "override_tex": override_tex,
        "ao_uv1": floats.get("_AOUV1", 0.0) > 0.5,
        "override_uv1": floats.get("_OverrideUV1", 0.0) > 0.5,
        "nrm_triplanar": floats.get("_NRMTriplanar", 1.0) > 0.5,
        "nrm_uv1": floats.get("_NRMUV1", 0.0) > 0.5,
        "rim_strength": floats.get("_RimStrength", 0.5),
        "recolor_dark": recolor_dark,
        "recolor_lit": recolor_lit,
    }


def should_skip_renderer(go_name: str, raw_mat: dict[str, Any]) -> bool:
    gn = go_name.lower()
    mn = raw_mat["name"].lower()
    sh = raw_mat["shader"].lower()
    if any(k in gn or k in mn for k in SKIP_NAME_KEYWORDS):
        return True
    if any(k in sh for k in SKIP_SHADER_KEYWORDS):
        return True
    base_col = raw_mat["colors"].get("_Color", [1.0, 1.0, 1.0, 1.0])
    if base_col[3] < 0.08:
        return True
    return False


def build_heightgrid(
    verts: np.ndarray,
    tris: np.ndarray,
    boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> tuple[float, float, float]:
    """
    Rasterizes upward-facing static triangles (+ flat box tops) into a fast 256x256 heightgrid
    covering the Ranch courtyard [-55, +55] x [-55, +55] around origin (0,0,0),
    returning the exact ground height at spawn (0, 0).
    """
    res = 256
    min_x, max_x = -55.0, 55.0
    min_z, max_z = -55.0, 55.0

    heights = np.full((res, res), -1e9, dtype=np.float32)
    normals = np.zeros((res, res, 3), dtype=np.float32)
    normals[:, :, 1] = 1.0

    cell_dx = (max_x - min_x) / (res - 1)
    cell_dz = (max_z - min_z) / (res - 1)

    # 1. Rasterize wide flat floor BoxColliders first (proper OBB XZ projection; excludes tall walls/corral barriers/roofs!)
    for center, half_ext, rot_q in boxes:
        qx, qy, qz, qw = [float(v) for v in rot_q]
        cx, cy, cz = [float(v) for v in center]
        hx, hy, hz = [float(v) for v in half_ext]
        up_y = 1.0 - 2.0 * (qx * qx + qz * qz)
        top_y = cy + hy * up_y
        # Only true walkable floor slabs (wide in both XZ >= 1.2m, level, top <= 2.2m)
        if up_y < 0.88 or min(hx, hz) < 1.2 or top_y > 2.2:
            continue
        ax_x = 1.0 - 2.0 * (qy * qy + qz * qz)
        ax_z = 2.0 * (qx * qz - qw * qy)
        az_x = 2.0 * (qx * qz + qw * qy)
        az_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        ext_x = abs(ax_x) * hx + abs(az_x) * hz
        ext_z = abs(ax_z) * hx + abs(az_z) * hz
        ix0 = max(0, int(math.floor((cx - ext_x - min_x) / cell_dx)))
        ix1 = min(res - 1, int(math.ceil((cx + ext_x - min_x) / cell_dx)))
        iz0 = max(0, int(math.floor((cz - ext_z - min_z) / cell_dz)))
        iz1 = min(res - 1, int(math.ceil((cz + ext_z - min_z) / cell_dz)))
        for iz in range(iz0, iz1 + 1):
            dz = (min_z + iz * cell_dz) - cz
            for ix in range(ix0, ix1 + 1):
                dx = (min_x + ix * cell_dx) - cx
                lx = dx * ax_x + dz * ax_z
                lz = dx * az_x + dz * az_z
                if abs(lx) <= hx and abs(lz) <= hz:
                    if top_y > heights[iz, ix]:
                        heights[iz, ix] = top_y
                        normals[iz, ix] = (0.0, 1.0, 0.0)

    # 2. Rasterize walkable ground MeshCollider triangles (ny > 0.65, y <= 2.4m to reject roofs/archways/overhangs)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1)
    valid = fl > 1e-6
    fn[valid] /= fl[valid, None]

    up_idx = np.where(valid & (fn[:, 1] > 0.65))[0]
    for ti in up_idx:
        p0, p1, p2 = v0[ti], v1[ti], v2[ti]
        n = fn[ti]
        tx_min = min(p0[0], p1[0], p2[0])
        tx_max = max(p0[0], p1[0], p2[0])
        tz_min = min(p0[2], p1[2], p2[2])
        tz_max = max(p0[2], p1[2], p2[2])
        if tx_max < min_x or tx_min > max_x or tz_max < min_z or tz_min > max_z:
            continue
        # Reject roofs, archways, overhangs, and tall walls (> 2.4m above courtyard)
        if min(p0[1], p1[1], p2[1]) > 2.4 or max(p0[1], p1[1], p2[1]) > 2.8:
            continue

        ix0 = max(0, int(math.floor((tx_min - min_x) / cell_dx)))
        ix1 = min(res - 1, int(math.ceil((tx_max - min_x) / cell_dx)))
        iz0 = max(0, int(math.floor((tz_min - min_z) / cell_dz)))
        iz1 = min(res - 1, int(math.ceil((tz_max - min_z) / cell_dz)))

        # Barycentric in XZ
        denom = (p1[2] - p2[2]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[2] - p2[2])
        if abs(denom) < 1e-7:
            continue
        inv_d = 1.0 / denom

        for iz in range(iz0, iz1 + 1):
            gz = min_z + iz * cell_dz
            for ix in range(ix0, ix1 + 1):
                gx = min_x + ix * cell_dx
                w0 = ((p1[2] - p2[2]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gz - p2[2])) * inv_d
                w1 = ((p2[2] - p0[2]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gz - p2[2])) * inv_d
                w2 = 1.0 - w0 - w1
                if w0 >= -0.02 and w1 >= -0.02 and w2 >= -0.02:
                    y = float(w0 * p0[1] + w1 * p1[1] + w2 * p2[1])
                    if y <= 2.4 and y > heights[iz, ix]:
                        heights[iz, ix] = y
                        normals[iz, ix] = n

    # 3. Nearest-neighbor fill for any uncovered cells (BFS / iterative dilation)
    valid_mask = heights > -1e8
    filled_count = int(np.sum(valid_mask))
    if filled_count == 0:
        heights.fill(0.0)
    else:
        for _ in range(res):
            if np.all(valid_mask):
                break
            new_h = heights.copy()
            new_n = normals.copy()
            for dz, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                shifted_mask = np.roll(np.roll(valid_mask, dz, axis=0), dx, axis=1)
                if dz == -1: shifted_mask[-1, :] = False
                if dz == 1:  shifted_mask[0, :] = False
                if dx == -1: shifted_mask[:, -1] = False
                if dx == 1:  shifted_mask[:, 0] = False
                take = (~valid_mask) & shifted_mask
                if np.any(take):
                    sh_h = np.roll(np.roll(heights, dz, axis=0), dx, axis=1)
                    sh_n = np.roll(np.roll(normals, dz, axis=0), dx, axis=1)
                    new_h[take] = sh_h[take]
                    new_n[take] = sh_n[take]
                    valid_mask[take] = True
            heights = new_h
            normals = new_n

    # 4. Recompute smooth finite-difference terrain normals directly from heightgrid
    gh_z, gh_x = np.gradient(heights, cell_dz, cell_dx)
    nx_g = -gh_x
    ny_g = np.ones_like(heights, dtype=np.float32)
    nz_g = -gh_z
    nl = np.sqrt(nx_g * nx_g + ny_g * ny_g + nz_g * nz_g)
    normals[:, :, 0] = nx_g / nl
    normals[:, :, 1] = ny_g / nl
    normals[:, :, 2] = nz_g / nl

    # Write binary heightgrid.bin: magic(4s='HGRD'), res(I), minX, maxX, minZ, maxZ(4f), heights(res*res*f), normals(res*res*3f)
    hdr = struct.pack("<4sI4f", b"HGRD", res, min_x, max_x, min_z, max_z)
    out_path.write_bytes(hdr + heights.astype(np.float32).tobytes() + normals.astype(np.float32).tobytes())

    mid = res // 2
    ground_y = float(heights[mid, mid])
    print(f"HeightGrid {res}x{res} built: coverage={filled_count}/{res*res} cells, centerHeight={ground_y:.3f}m")
    return (0.0, ground_y + 1.15, 0.0)


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    print(f"Loading Unity assets from {data_dir} (read-only)...", flush=True)
    env = UnityPy.load(
        str(data_dir / "level3"),
        str(data_dir / "sharedassets3.assets"),
        str(data_dir / "sharedassets2.assets"),
        str(data_dir / "resources.assets"),
    )

    root_tr = None
    for obj in env.objects:
        if obj.type.name == "GameObject" and obj.path_id == 51948:
            go = obj.read()
            for c in go.m_Components:
                co = c.component if hasattr(c, "component") else c
                if co.type.name == "Transform":
                    root_tr = co.read()
                    break
            break

    if root_tr is None:
        print("ERROR: cellRanch_Home (pid=51948) not found in level3", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    meshes_dir = OUT_ROOT / "meshes"
    textures_dir = OUT_ROOT / "textures"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    textures_dir.mkdir(parents=True, exist_ok=True)

    mesh_cache: dict[tuple[str, int], int] = {}
    mesh_list: list[str] = []
    mesh_submesh_counts: list[int] = []

    raw_mat_cache: dict[tuple[str, int], dict[str, Any]] = {}
    mat_cache: dict[tuple[str, int], int] = {}
    mat_list: list[dict[str, Any]] = []
    textures_registry: dict[str, dict[str, Any]] = {}

    instances: list[dict[str, Any]] = []

    # Static collider accumulators (Vulkan RH shifted coordinates)
    col_verts_parts: list[np.ndarray] = []
    col_tris_parts: list[np.ndarray] = []
    col_vert_offset = 0
    col_mesh_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    col_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    skipped_renderers = 0
    skipped_neg_det = 0

    def get_cooked_mesh_idx(mesh_ptr: Any) -> int | None:
        if not mesh_ptr or mesh_ptr.path_id == 0:
            return None
        try:
            m = mesh_ptr.read()
        except Exception:
            return None
        bank = m.object_reader.assets_file.name
        key = (bank, m.object_reader.path_id)
        if key in mesh_cache:
            return mesh_cache[key]

        idx = len(mesh_list)
        rel_path = f"meshes/mesh_{idx:04d}.smesh"
        try:
            meta = cook_unity_mesh(m, OUT_ROOT / rel_path, bank, key[1])
        except Exception:
            return None
        mesh_cache[key] = idx
        mesh_list.append(rel_path)
        mesh_submesh_counts.append(meta["submesh_count"])
        return idx

    def get_cooked_mat_idx(go_name: str, mat_ptr: Any) -> int | None:
        if not mat_ptr or mat_ptr.path_id == 0:
            return None
        try:
            mat_obj = mat_ptr.read()
        except Exception:
            return None
        bank = mat_obj.object_reader.assets_file.name
        key = (bank, mat_obj.object_reader.path_id)
        if key not in raw_mat_cache:
            raw_mat_cache[key] = _read_material_raw(mat_obj)
        raw_mat = raw_mat_cache[key]
        if should_skip_renderer(go_name, raw_mat):
            return -1
        if key in mat_cache:
            return mat_cache[key]
        entry = extract_material_entry(raw_mat, textures_dir, textures_registry)
        idx = len(mat_list)
        mat_cache[key] = idx
        mat_list.append(entry)
        return idx

    def get_collider_mesh_data(mesh_ptr: Any) -> tuple[np.ndarray, np.ndarray] | None:
        if not mesh_ptr or mesh_ptr.path_id == 0:
            return None
        try:
            m = mesh_ptr.read()
        except Exception:
            return None
        key = (m.object_reader.assets_file.name, m.object_reader.path_id)
        if key in col_mesh_cache:
            return col_mesh_cache[key]
        try:
            mh = MeshHandler(m)
            mh.process()
            if not mh.m_Vertices:
                return None
            # Convert local vertices Unity LH -> Vulkan RH (flip Z)
            v_np = np.array([[float(v[0]), float(v[1]), -float(v[2])] for v in mh.m_Vertices], dtype=np.float32)
            tris_list = []
            vc = len(v_np)
            for sm in mh.get_triangles():
                for t in sm:
                    i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
                    if 0 <= i0 < vc and 0 <= i1 < vc and 0 <= i2 < vc:
                        tris_list.append((i0, i2, i1))
            if not tris_list:
                return None
            t_np = np.array(tris_list, dtype=np.uint32)
            col_mesh_cache[key] = (v_np, t_np)
            return v_np, t_np
        except Exception:
            return None

    # Identity matrix shifted by -ORIGIN_UNITY in Vulkan RH for static-batched meshes
    baked_origin_mat = unity_mat_to_vulkan(np.eye(4, dtype=np.float64), shift_origin=True)
    baked_origin_list = mat_to_col_major_list(baked_origin_mat)

    def walk(tr: Any, parent_unity: np.ndarray, parent_active: bool) -> None:
        nonlocal col_vert_offset, skipped_renderers, skipped_neg_det
        go = tr.m_GameObject.read()
        active = parent_active and bool(getattr(go, "m_IsActive", True))
        if not active:
            return

        local_m = trs_to_mat4(tr.m_LocalPosition, tr.m_LocalRotation, tr.m_LocalScale)
        world_unity = parent_unity @ local_m

        mr = mf = None
        mesh_colliders = []
        box_colliders = []

        for c in go.m_Components:
            co = c.component if hasattr(c, "component") else c
            t = co.type.name
            if t == "MeshRenderer":
                mr = co.read()
            elif t == "MeshFilter":
                mf = co.read()
            elif t == "MeshCollider":
                mesh_colliders.append(co.read())
            elif t == "BoxCollider":
                box_colliders.append(co.read())

        # Collect static colliders (exclude triggers)
        for mc in mesh_colliders:
            if getattr(mc, "m_IsTrigger", False):
                continue
            cm = get_collider_mesh_data(getattr(mc, "m_Mesh", None))
            if cm is not None:
                lv, lt = cm
                m_vk = unity_mat_to_vulkan(world_unity, shift_origin=True)
                if np.linalg.det(m_vk[:3, :3]) < 0:
                    lt = lt[:, [0, 2, 1]]
                ones = np.ones((len(lv), 1), dtype=np.float32)
                wv = (np.hstack([lv, ones]) @ m_vk.T)[:, :3].astype(np.float32)
                col_verts_parts.append(wv)
                col_tris_parts.append(lt + col_vert_offset)
                col_vert_offset += len(wv)

        for bc in box_colliders:
            if getattr(bc, "m_IsTrigger", False):
                continue
            # Extract world center, half extents, and rotation quaternion in Vulkan RH
            c_u = np.array([float(bc.m_Center.x), float(bc.m_Center.y), float(bc.m_Center.z), 1.0], dtype=np.float64)
            s_u = np.array([float(bc.m_Size.x), float(bc.m_Size.y), float(bc.m_Size.z)], dtype=np.float64)
            if np.any(s_u <= 1e-4):
                continue
            m_vk = unity_mat_to_vulkan(world_unity, shift_origin=True)
            c_vk = (m_vk @ np.array([c_u[0], c_u[1], -c_u[2], 1.0]))[:3]
            # Extract scale & orthonormal rotation from m_vk[:3,:3]
            rot_mat = m_vk[:3, :3].copy()
            ax_s = np.linalg.norm(rot_mat, axis=0)
            if np.any(ax_s < 1e-5):
                continue
            rot_mat /= ax_s
            if np.linalg.det(rot_mat) < 0:
                rot_mat[:, 2] *= -1.0
            half_ext = (s_u * ax_s * 0.5).astype(np.float32)
            # Rotation matrix -> quaternion (x, y, z, w)
            tr_r = rot_mat[0, 0] + rot_mat[1, 1] + rot_mat[2, 2]
            if tr_r > 0:
                S = math.sqrt(tr_r + 1.0) * 2.0
                qw = 0.25 * S
                qx = (rot_mat[2, 1] - rot_mat[1, 2]) / S
                qy = (rot_mat[0, 2] - rot_mat[2, 0]) / S
                qz = (rot_mat[1, 0] - rot_mat[0, 1]) / S
            elif (rot_mat[0, 0] > rot_mat[1, 1]) and (rot_mat[0, 0] > rot_mat[2, 2]):
                S = math.sqrt(1.0 + rot_mat[0, 0] - rot_mat[1, 1] - rot_mat[2, 2]) * 2.0
                qw = (rot_mat[2, 1] - rot_mat[1, 2]) / S
                qx = 0.25 * S
                qy = (rot_mat[0, 1] + rot_mat[1, 0]) / S
                qz = (rot_mat[0, 2] + rot_mat[2, 0]) / S
            elif rot_mat[1, 1] > rot_mat[2, 2]:
                S = math.sqrt(1.0 + rot_mat[1, 1] - rot_mat[0, 0] - rot_mat[2, 2]) * 2.0
                qw = (rot_mat[0, 2] - rot_mat[2, 0]) / S
                qx = (rot_mat[0, 1] + rot_mat[1, 0]) / S
                qy = 0.25 * S
                qz = (rot_mat[1, 2] + rot_mat[2, 1]) / S
            else:
                S = math.sqrt(1.0 + rot_mat[2, 2] - rot_mat[0, 0] - rot_mat[1, 1]) * 2.0
                qw = (rot_mat[1, 0] - rot_mat[0, 1]) / S
                qx = (rot_mat[0, 2] + rot_mat[2, 0]) / S
                qy = (rot_mat[1, 2] + rot_mat[2, 1]) / S
                qz = 0.25 * S
            col_boxes.append((c_vk.astype(np.float32), half_ext, np.array([qx, qy, qz, qw], dtype=np.float32)))

        # Collect renderable MeshRenderer instances
        if mr is not None and mf is not None and getattr(mr, "m_Enabled", True):
            mesh_idx = get_cooked_mesh_idx(getattr(mf, "m_Mesh", None))
            if mesh_idx is not None:
                sb = getattr(mr, "m_StaticBatchInfo", None)
                is_batched = sb is not None and sb.subMeshCount > 0
                m_vk = baked_origin_mat if is_batched else unity_mat_to_vulkan(world_unity, shift_origin=True)
                if np.linalg.det(m_vk[:3, :3]) <= 1e-7:
                    skipped_neg_det += 1
                else:
                    mat_ptrs = list(getattr(mr, "m_Materials", []) or [])
                    if is_batched:
                        sub_start = int(sb.firstSubMesh)
                        sub_count = int(sb.subMeshCount)
                    else:
                        sub_start = 0
                        sub_count = mesh_submesh_counts[mesh_idx]

                    model_list = baked_origin_list if is_batched else mat_to_col_major_list(m_vk)
                    for local_i in range(sub_count):
                        sm_idx = sub_start + local_i
                        if sm_idx >= mesh_submesh_counts[mesh_idx]:
                            continue
                        mp = mat_ptrs[min(local_i, len(mat_ptrs) - 1)] if mat_ptrs else None
                        mat_idx = get_cooked_mat_idx(go.m_Name, mp)
                        if mat_idx is None:
                            continue
                        if mat_idx < 0:
                            skipped_renderers += 1
                            continue
                        instances.append({
                            "meshIdx": mesh_idx,
                            "submeshIdx": sm_idx,
                            "matIdx": mat_idx,
                            "model": model_list,
                        })

        for ch in tr.m_Children:
            walk(ch.read(), world_unity, active)

    print("Traversing cellRanch_Home hierarchy...", flush=True)
    walk(root_tr, np.eye(4, dtype=np.float64), True)

    all_col_verts = np.vstack(col_verts_parts) if col_verts_parts else np.zeros((0, 3), dtype=np.float32)
    all_col_tris = np.vstack(col_tris_parts) if col_tris_parts else np.zeros((0, 3), dtype=np.uint32)

    spawn_pt = build_heightgrid(all_col_verts, all_col_tris, col_boxes, OUT_ROOT / "heightgrid.bin")

    bounds_min = all_col_verts.min(axis=0).tolist() if len(all_col_verts) > 0 else [-60.0, -5.0, -60.0]
    bounds_max = all_col_verts.max(axis=0).tolist() if len(all_col_verts) > 0 else [60.0, 40.0, 60.0]

    # Write binary ranch_colliders.scol
    # Header: magic(4s='SCOL'), version(I=1), vertexCount(I), triCount(I), boxCount(I), spawn(3f), boundsMin(3f), boundsMax(3f) = 56 bytes
    scol_hdr = struct.pack(
        "<4sIIII9f",
        b"SCOL", 1,
        len(all_col_verts), len(all_col_tris), len(col_boxes),
        spawn_pt[0], spawn_pt[1], spawn_pt[2],
        bounds_min[0], bounds_min[1], bounds_min[2],
        bounds_max[0], bounds_max[1], bounds_max[2],
    )
    box_bytes = bytearray()
    for c, he, q in col_boxes:
        box_bytes.extend(struct.pack("<10f", c[0], c[1], c[2], he[0], he[1], he[2], q[0], q[1], q[2], q[3]))
    (OUT_ROOT / "ranch_colliders.scol").write_bytes(
        scol_hdr + all_col_verts.astype(np.float32).tobytes() + all_col_tris.astype(np.uint32).tobytes() + bytes(box_bytes)
    )

    (OUT_ROOT / "materials.json").write_text(json.dumps(mat_list, indent=2), encoding="utf-8")
    instances_doc = {
        "origin_unity": ORIGIN_UNITY.tolist(),
        "spawn_point": [round(float(x), 4) for x in spawn_pt],
        "bounds_min": [round(float(x), 4) for x in bounds_min],
        "bounds_max": [round(float(x), 4) for x in bounds_max],
        "meshes": mesh_list,
        "instances": instances,
    }
    (OUT_ROOT / "ranch_instances.json").write_text(json.dumps(instances_doc), encoding="utf-8")

    # Remove any stale/orphan PNGs in textures_dir that are no longer referenced by active materials
    expected_pngs = {f"{safe}.png" for safe in textures_registry}
    removed_orphans = 0
    for png_path in textures_dir.glob("*.png"):
        if png_path.name not in expected_pngs:
            png_path.unlink(missing_ok=True)
            removed_orphans += 1

    print(
        f"\nRanch extraction COMPLETE:\n"
        f"  Unique meshes   : {len(mesh_list)}\n"
        f"  Unique materials: {len(mat_list)}\n"
        f"  Unique textures : {len(textures_registry)} (removed {removed_orphans} orphan PNGs)\n"
        f"  Draw instances  : {len(instances)} (skipped FX/glass/proxy={skipped_renderers}, negDet={skipped_neg_det})\n"
        f"  Static colliders: {len(all_col_verts)} verts, {len(all_col_tris)} tris, {len(col_boxes)} boxes\n"
        f"  Spawn point (VK): {spawn_pt}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
