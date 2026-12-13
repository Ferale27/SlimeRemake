"""
Common cooking utilities for SlimeEngine Phase 1+ extraction pipeline.

Implements exact Unity (Left-Handed, Y-up, UV Y-up) -> Vulkan (Right-Handed, Y-up, UV Y-down)
coordinate conversion and binary SlimeMesh v1 (.smesh) serialization + quantitative validation.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from UnityPy.helpers.MeshHelper import MeshHandler

SMESH_MAGIC = b"SMSH"
SMESH_VERSION = 1

ATTR_HAS_NORMALS       = 1 << 0
ATTR_HAS_TANGENTS      = 1 << 1
ATTR_HAS_UV0           = 1 << 2
ATTR_HAS_UV1           = 1 << 3
ATTR_HAS_VERTEX_COLORS = 1 << 4

# Header: 64 bytes fixed
# magic(4s), version(I), vertexCount(I), indexCount(I), submeshCount(I),
# attributeFlags(I), reserved0(I), aabbMin(3f), aabbMax(3f), pad(12x)
HEADER_STRUCT = struct.Struct("<4sIIIIII6f12x")
SUBMESH_STRUCT = struct.Struct("<IIII")
# Vertex: 72 bytes interleaved (pos3, norm3, tan4, uv0_2, uv1_2, color4)
VERTEX_STRUCT = struct.Struct("<18f")

assert HEADER_STRUCT.size == 64
assert SUBMESH_STRUCT.size == 16
assert VERTEX_STRUCT.size == 72


def is_linear_texture_slot(slot_name: str, tex_name: str) -> bool:
    """Determines whether a texture should be sampled as UNORM (Linear) vs sRGB."""
    s = slot_name.lower()
    t = tex_name.lower()
    linear_hints = (
        "normal", "nrm_", "depth", "dpt", "mask", "noise", "perlin",
        "stripe", "splat", "ao_", "specular", "spec", "spc", "falloff",
        "alpha", "drips", "faceatlas", "face_", "height", "rough"
    )
    return any(h in s or h in t for h in linear_hints)


def srgb_to_linear_channel(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def srgb_to_linear_rgba(rgba: tuple[float, float, float, float]) -> list[float]:
    return [
        round(srgb_to_linear_channel(max(0.0, rgba[0])), 6),
        round(srgb_to_linear_channel(max(0.0, rgba[1])), 6),
        round(srgb_to_linear_channel(max(0.0, rgba[2])), 6),
        round(rgba[3], 6),
    ]


def _normalize3(x: float, y: float, z: float) -> tuple[float, float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-8:
        return (0.0, 1.0, 0.0)
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv)


def _compute_fallback_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], face_n)
    np.add.at(normals, tris[:, 1], face_n)
    np.add.at(normals, tris[:, 2], face_n)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens = np.where(lens < 1e-8, 1.0, lens)
    return (normals / lens).astype(np.float32)


def cook_unity_mesh(
    unity_mesh: Any,
    out_smesh_path: Path,
    source_bank: str,
    source_path_id: int,
) -> dict[str, Any]:
    """
    Converts a Unity Mesh object into a Vulkan-ready .smesh binary + .meta.json companion.

    Coordinate conversion (Unity LH Y-up, UV Y-up -> Vulkan RH Y-up, UV Y-down):
      Position : (x, y, z)      -> (x, y, -z)
      Normal   : (nx, ny, nz)   -> normalize(nx, ny, -nz)
      Tangent  : (tx, ty, tz,w) -> (normalize(tx, ty, -tz), -w)
      UV0, UV1 : (u, v)         -> (u, 1.0 - v)
      Color    : RGBA preserved verbatim (float4 in [0, 1])
      Winding  : (i0, i1, i2)   -> (i0, i2, i1)  [preserves CCW front-facing]
    """
    mh = MeshHandler(unity_mesh)
    mh.process()

    if not mh.m_Vertices:
        raise ValueError(f"Mesh '{unity_mesh.m_Name}' has 0 vertices after MeshHandler.process()")

    vcount = len(mh.m_Vertices)
    submesh_tris = mh.get_triangles()

    # Build flat index buffer + submesh table with flipped winding (i0, i2, i1)
    indices_list: list[int] = []
    submeshes: list[tuple[int, int, int]] = []
    for sub_idx, tris in enumerate(submesh_tris):
        offset = len(indices_list)
        for tri in tris:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            if 0 <= i0 < vcount and 0 <= i1 < vcount and 0 <= i2 < vcount:
                indices_list.append(i0)
                indices_list.append(i2)
                indices_list.append(i1)
        count = len(indices_list) - offset
        submeshes.append((offset, count, sub_idx))

    if not indices_list:
        raise ValueError(f"Mesh '{unity_mesh.m_Name}' produced 0 triangle indices")

    indices_np = np.array(indices_list, dtype=np.uint32)

    # Positions (Unity LH -> Vulkan RH: flip Z)
    pos_np = np.zeros((vcount, 3), dtype=np.float32)
    for i, v in enumerate(mh.m_Vertices):
        pos_np[i] = (float(v[0]), float(v[1]), -float(v[2]))

    attr_flags = 0

    # Normals
    if mh.m_Normals and len(mh.m_Normals) == vcount:
        attr_flags |= ATTR_HAS_NORMALS
        norm_np = np.zeros((vcount, 3), dtype=np.float32)
        for i, n in enumerate(mh.m_Normals):
            norm_np[i] = _normalize3(float(n[0]), float(n[1]), -float(n[2]))
    else:
        norm_np = _compute_fallback_normals(pos_np, indices_np)

    # Tangents (flip Z and negate handedness w because single-axis reflection flips orientation)
    tan_np = np.zeros((vcount, 4), dtype=np.float32)
    if mh.m_Tangents and len(mh.m_Tangents) == vcount:
        attr_flags |= ATTR_HAS_TANGENTS
        for i, t in enumerate(mh.m_Tangents):
            tx, ty, tz = _normalize3(float(t[0]), float(t[1]), -float(t[2]))
            tw = -float(t[3]) if len(t) >= 4 else -1.0
            tw = -1.0 if tw < 0.0 else 1.0
            tan_np[i] = (tx, ty, tz, tw)
    else:
        tan_np[:, 0] = 1.0
        tan_np[:, 3] = 1.0

    # UV0 (Y-up -> Y-down)
    uv0_np = np.zeros((vcount, 2), dtype=np.float32)
    if mh.m_UV0 and len(mh.m_UV0) == vcount:
        attr_flags |= ATTR_HAS_UV0
        for i, uv in enumerate(mh.m_UV0):
            uv0_np[i] = (float(uv[0]), 1.0 - float(uv[1]))

    # UV1 (Y-up -> Y-down)
    uv1_np = np.zeros((vcount, 2), dtype=np.float32)
    if mh.m_UV1 and len(mh.m_UV1) == vcount:
        attr_flags |= ATTR_HAS_UV1
        for i, uv in enumerate(mh.m_UV1):
            uv1_np[i] = (float(uv[0]), 1.0 - float(uv[1]))

    # Vertex Colors RGBA
    col_np = np.ones((vcount, 4), dtype=np.float32)
    if mh.m_Colors and len(mh.m_Colors) == vcount:
        attr_flags |= ATTR_HAS_VERTEX_COLORS
        # Detect whether UnityPy returned 0..255 or 0..1
        max_val = max(max(c) for c in mh.m_Colors[: min(64, vcount)])
        scale = (1.0 / 255.0) if max_val > 1.5 else 1.0
        for i, c in enumerate(mh.m_Colors):
            r = float(c[0]) * scale if len(c) > 0 else 1.0
            g = float(c[1]) * scale if len(c) > 1 else 1.0
            b = float(c[2]) * scale if len(c) > 2 else 1.0
            a = float(c[3]) * scale if len(c) > 3 else 1.0
            col_np[i] = (r, g, b, a)

    aabb_min = pos_np.min(axis=0).tolist()
    aabb_max = pos_np.max(axis=0).tolist()

    # Pack interleaved vertex buffer: [pos3, norm3, tan4, uv0_2, uv1_2, col4] = 18 float32s
    interleaved = np.concatenate([pos_np, norm_np, tan_np, uv0_np, uv1_np, col_np], axis=1)
    assert interleaved.shape == (vcount, 18) and interleaved.dtype == np.float32

    out_smesh_path.parent.mkdir(parents=True, exist_ok=True)
    with out_smesh_path.open("wb") as f:
        f.write(
            HEADER_STRUCT.pack(
                SMESH_MAGIC,
                SMESH_VERSION,
                vcount,
                len(indices_list),
                len(submeshes),
                attr_flags,
                0,
                aabb_min[0], aabb_min[1], aabb_min[2],
                aabb_max[0], aabb_max[1], aabb_max[2],
            )
        )
        for off, cnt, mat_idx in submeshes:
            f.write(SUBMESH_STRUCT.pack(off, cnt, mat_idx, 0))
        f.write(interleaved.tobytes())
        f.write(indices_np.tobytes())

    meta = {
        "name": unity_mesh.m_Name,
        "source_bank": source_bank,
        "source_path_id": source_path_id,
        "coordinate_space": "Vulkan_RH_YUp_UVYDown_CCW",
        "vertex_count": vcount,
        "index_count": len(indices_list),
        "triangle_count": len(indices_list) // 3,
        "submesh_count": len(submeshes),
        "submeshes": [
            {"index_offset": off, "index_count": cnt, "material_index": mat_idx}
            for off, cnt, mat_idx in submeshes
        ],
        "attributes": {
            "normals": bool(attr_flags & ATTR_HAS_NORMALS),
            "tangents": bool(attr_flags & ATTR_HAS_TANGENTS),
            "uv0": bool(attr_flags & ATTR_HAS_UV0),
            "uv1": bool(attr_flags & ATTR_HAS_UV1),
            "vertex_colors": bool(attr_flags & ATTR_HAS_VERTEX_COLORS),
        },
        "aabb_min": [round(x, 5) for x in aabb_min],
        "aabb_max": [round(x, 5) for x in aabb_max],
        "bone_hash_count": len(getattr(unity_mesh, "m_BoneNameHashes", []) or []),
        "blendshape_count": len(getattr(getattr(unity_mesh, "m_Shapes", None), "channels", []) or []),
    }

    meta_path = out_smesh_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def validate_smesh(smesh_path: Path) -> dict[str, Any]:
    """Quantitatively validates a cooked .smesh binary file."""
    data = smesh_path.read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError(f"{smesh_path}: file too small ({len(data)} bytes)")

    magic, version, vcount, icount, smcount, flags, _res, *aabb = HEADER_STRUCT.unpack_from(data, 0)
    if magic != SMESH_MAGIC:
        raise ValueError(f"{smesh_path}: bad magic {magic!r}")
    if version != SMESH_VERSION:
        raise ValueError(f"{smesh_path}: bad version {version}")
    if vcount == 0 or icount == 0 or (icount % 3) != 0:
        raise ValueError(f"{smesh_path}: invalid counts v={vcount}, i={icount}")

    expected_size = HEADER_STRUCT.size + smcount * SUBMESH_STRUCT.size + vcount * VERTEX_STRUCT.size + icount * 4
    if len(data) != expected_size:
        raise ValueError(f"{smesh_path}: size mismatch {len(data)} != {expected_size}")

    verts_offset = HEADER_STRUCT.size + smcount * SUBMESH_STRUCT.size
    indices_offset = verts_offset + vcount * VERTEX_STRUCT.size

    verts = np.frombuffer(data, dtype=np.float32, count=vcount * 18, offset=verts_offset).reshape(vcount, 18)
    indices = np.frombuffer(data, dtype=np.uint32, count=icount, offset=indices_offset)

    if not np.all(np.isfinite(verts)):
        raise ValueError(f"{smesh_path}: contains NaN or Inf vertex values")
    if int(indices.max()) >= vcount:
        raise ValueError(f"{smesh_path}: index out of range")

    pos = verts[:, 0:3]
    norms = verts[:, 3:6]
    tans = verts[:, 6:10]
    cols = verts[:, 14:18]

    norm_lens = np.linalg.norm(norms, axis=1)
    max_norm_err = float(np.max(np.abs(norm_lens - 1.0)))
    max_tan_w_err = float(np.max(np.abs(np.abs(tans[:, 3]) - 1.0)))

    # Winding consistency check against vertex normals
    tris = indices.reshape(-1, 3)
    e1 = pos[tris[:, 1]] - pos[tris[:, 0]]
    e2 = pos[tris[:, 2]] - pos[tris[:, 0]]
    geo_n = np.cross(e1, e2)
    geo_len = np.linalg.norm(geo_n, axis=1)
    valid_tris = geo_len > 1e-8
    avg_vn = norms[tris[:, 0]] + norms[tris[:, 1]] + norms[tris[:, 2]]
    dots = np.sum(geo_n[valid_tris] * avg_vn[valid_tris], axis=1)
    winding_match_pct = float(np.mean(dots > 0.0) * 100.0) if len(dots) > 0 else 0.0

    # Color stats (checks whether non-white vertex colors are present)
    has_non_white_vc = bool(np.any(np.abs(cols - 1.0) > 1e-3))

    return {
        "file": str(smesh_path.as_posix()),
        "bytes": len(data),
        "vertices": vcount,
        "triangles": icount // 3,
        "submeshes": smcount,
        "max_normal_len_err": round(max_norm_err, 6),
        "max_tangent_w_err": round(max_tan_w_err, 6),
        "winding_ccw_match_pct": round(winding_match_pct, 2),
        "flag_has_vertex_colors": bool(flags & ATTR_HAS_VERTEX_COLORS),
        "has_non_white_vertex_colors": has_non_white_vc,
        "ok": max_norm_err < 1e-3 and max_tan_w_err < 1e-3 and winding_match_pct >= 85.0,
    }


def export_texture_png(
    tex_obj: Any,
    out_dir: Path,
    slot_name: str,
    exported_registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Exports a Unity Texture2D object to PNG and records its color space metadata."""
    tex_name = tex_obj.m_Name or f"tex_{tex_obj.object_reader.path_id}"
    safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tex_name)
    out_path = out_dir / f"{safe}.png"
    linear = is_linear_texture_slot(slot_name, tex_name)

    if safe not in exported_registry:
        out_dir.mkdir(parents=True, exist_ok=True)
        img = tex_obj.image
        img.save(out_path)
        exported_registry[safe] = {
            "name": tex_name,
            "file": f"textures/{safe}.png",
            "width": img.width,
            "height": img.height,
            "mode": img.mode,
            "unity_format": str(getattr(tex_obj, "m_TextureFormat", "")),
            "color_space": "Linear" if linear else "sRGB",
            "slots_seen": [slot_name],
        }
    else:
        if slot_name not in exported_registry[safe]["slots_seen"]:
            exported_registry[safe]["slots_seen"].append(slot_name)

    return {
        "name": tex_name,
        "file": f"textures/{safe}.png",
        "color_space": "Linear" if linear else "sRGB",
    }


def export_material_json(
    mat_obj: Any,
    out_path: Path,
    textures_dir: Path,
    textures_registry: dict[str, dict[str, Any]],
    source_bank: str,
    source_path_id: int,
) -> dict[str, Any]:
    """Serializes a Unity Material's shader name, keywords, colors, floats, and textures."""
    shader_name = ""
    try:
        if mat_obj.m_Shader and mat_obj.m_Shader.path_id != 0:
            sh = mat_obj.m_Shader.read()
            pf = getattr(sh, "m_ParsedForm", None)
            shader_name = getattr(pf, "m_Name", "") if pf else (sh.m_Name or "")
    except Exception:
        shader_name = f"unresolved(pid={mat_obj.m_Shader.path_id})" if mat_obj.m_Shader else ""

    sp = mat_obj.m_SavedProperties

    colors_out: dict[str, Any] = {}
    for k, v in sp.m_Colors:
        rgba = (round(float(v.r), 6), round(float(v.g), 6), round(float(v.b), 6), round(float(v.a), 6))
        colors_out[k] = {
            "srgb": list(rgba),
            "linear": srgb_to_linear_rgba(rgba),
        }

    floats_out: dict[str, float] = {k: round(float(v), 6) for k, v in sp.m_Floats}

    texs_out: dict[str, Any] = {}
    for k, tv in sp.m_TexEnvs:
        if tv.m_Texture and tv.m_Texture.path_id != 0:
            try:
                tex_data = tv.m_Texture.read()
                info = export_texture_png(tex_data, textures_dir, k, textures_registry)
                texs_out[k] = {
                    **info,
                    "scale": [round(float(tv.m_Scale.x), 6), round(float(tv.m_Scale.y), 6)],
                    "offset": [round(float(tv.m_Offset.x), 6), round(float(tv.m_Offset.y), 6)],
                }
            except Exception as exc:
                texs_out[k] = {"error": str(exc), "path_id": tv.m_Texture.path_id}

    kw = getattr(mat_obj, "m_ShaderKeywords", "")
    if isinstance(kw, (list, tuple)):
        keywords = list(kw)
    elif isinstance(kw, str):
        keywords = [x for x in kw.split() if x]
    else:
        keywords = []

    mat_dict = {
        "name": mat_obj.m_Name,
        "source_bank": source_bank,
        "source_path_id": source_path_id,
        "shader": shader_name,
        "keywords": keywords,
        "colors": colors_out,
        "floats": floats_out,
        "textures": texs_out,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mat_dict, indent=2), encoding="utf-8")
    return mat_dict
