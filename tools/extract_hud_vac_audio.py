"""
1:1 Steam Asset Extractor for SlimeEngine:
  - Vacpack 3D viewmodel meshes (`vac_body.smesh`, `vac_glass.smesh`, `vac_cone.smesh`) + `vac_meta.json`
  - Vacpack Recolor/Glass/Dial/VFX textures
  - Real HUD sprites (`ammo_frame_*`, `meter_*`, `health_heart`, `energy_bolt`, `newbucks_coin`,
    `notif_day`, `notif_moon`, `notif_mail`, `reticleCircle`, `iconSlimePink`, `iconSlimeTabby`)
  - Real Slime Rancher font (`OpenSans-Bold.ttf`) + baked crisp bitmap font atlas (`font_opensans_bold.png/.json`)
  - Real Skybox/Cloud textures (`PerlinFullSoft_alpha.png`, `distantclouds.png`)
  - Real Audio clips (19 `.wav` files: Ranch music, Vacpack cycle, footsteps, jump/land, slime bounces)

Strictly read-only against Steam's `SlimeRancher_Data`.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import UnityPy
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_common import (
    HEADER_STRUCT,
    SUBMESH_STRUCT,
    VERTEX_STRUCT,
    cook_unity_mesh,
)

DEFAULT_DATA_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Slime Rancher\SlimeRancher_Data")
OUT_ROOT = Path("assets_cooked/ui_vac_audio")

HUD_SPRITES = {
    "ammo_fill",
    "ammo_frame_back_empty",
    "ammo_frame_back_loaded",
    "ammo_frame_front_empty",
    "ammo_frame_front_loaded",
    "ammo_glow",
    "ammo_key",
    "meter_back",
    "meter_front",
    "meter_health_fill",
    "meter_energy_fill",
    "health_heart",
    "energy_bolt",
    "newbucks_coin",
    "notif_day",
    "notif_moon",
    "notif_mail",
    "reticleCircle",
    "iconSlimePink",
    "iconSlimeTabby",
}

TEXTURES_2D = {
    "mask_vac4",
    "nrm_vac",
    "ao_vac",
    "dtl_metal",
    "rmp_blue",
    "dtl_glass",
    "nrm_glass",
    "matcap_glass",
    "dial_face",
    "dial_arrow",
    "dialShadow",
    "scanlines",
    "scanlines_wide",
    "vac_turbulance",
    "vac_rampwave",
    "vac_ring",
    "vac_nozzledust",
    "PerlinFullSoft_alpha",
    "distantclouds",
}

AUDIO_CLIPS = {
    "musicRanchTheme",
    "vac_initiate_01",
    "vac_sustained_02",
    "vac_end_01",
    "vac_shoot_01",
    "vac_emptyshot",
    "vac_pulse_01",
    "vac_pulse_04",
    "vac_ammo_select",
    "slime_despawn_04",
    "largo_jump_03",
    "step_dirt_01",
    "step_dirt_02",
    "step_dirt_03",
    "player_jump_02",
    "player_jump_land_01",
    "slime_bounce_01",
    "slime_bounce_02",
    "slime_bounce_03",
    "slime_bounce_04",
    "slime_splat_01",
    "vo_slime_jump_01",
}


def bake_font_atlas(ttf_path: Path, out_png: Path, out_json: Path, px_size: int = 56) -> None:
    """Bakes a crisp RGBA bitmap atlas from the extracted Steam OpenSans-Bold TTF."""
    # Printable ASCII 32..126 + Spanish accented chars used by HUD ("Día")
    chars = [chr(c) for c in range(32, 127)] + ["í", "Í", "á", "é", "ó", "ú", "ñ", "Ñ"]
    font = ImageFont.truetype(str(ttf_path), px_size)

    atlas_w, atlas_h = 1024, 512
    atlas = Image.new("RGBA", (atlas_w, atlas_h), (255, 255, 255, 0))
    draw = ImageDraw.Draw(atlas)

    ascent, descent = font.getmetrics()
    line_height = ascent + descent

    pad = 4
    cur_x, cur_y = pad, pad
    row_h = 0
    glyphs: dict[str, dict[str, float]] = {}

    for ch in chars:
        bbox = font.getbbox(ch)
        adv = float(font.getlength(ch))
        if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            glyphs[ch] = {
                "u0": 0.0, "v0": 0.0, "u1": 0.0, "v1": 0.0,
                "w": 0.0, "h": 0.0, "xoff": 0.0, "yoff": 0.0, "advance": round(adv, 3),
            }
            continue
        x0, y0, x1, y1 = bbox
        gw = x1 - x0
        gh = y1 - y0
        if cur_x + gw + pad >= atlas_w:
            cur_x = pad
            cur_y += row_h + pad
            row_h = 0
        if cur_y + gh + pad >= atlas_h:
            raise RuntimeError("Font atlas overflow; increase atlas height")

        # Render white glyph with alpha channel directly into RGBA atlas
        glyph_mask = Image.new("L", (gw + 2, gh + 2), 0)
        gdraw = ImageDraw.Draw(glyph_mask)
        gdraw.text((-x0 + 1, -y0 + 1), ch, fill=255, font=font)
        white = Image.new("RGBA", (gw + 2, gh + 2), (255, 255, 255, 255))
        white.putalpha(glyph_mask)
        atlas.paste(white, (cur_x, cur_y))

        glyphs[ch] = {
            "u0": round(cur_x / atlas_w, 6),
            "v0": round(cur_y / atlas_h, 6),
            "u1": round((cur_x + gw + 2) / atlas_w, 6),
            "v1": round((cur_y + gh + 2) / atlas_h, 6),
            "w": float(gw + 2),
            "h": float(gh + 2),
            "xoff": float(x0 - 1),
            "yoff": float(y0 - 1),
            "advance": round(adv, 3),
        }
        cur_x += gw + 2 + pad
        row_h = max(row_h, gh + 2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(out_png)
    out_json.write_text(
        json.dumps(
            {
                "font_name": ttf_path.stem,
                "px_size": px_size,
                "ascent": ascent,
                "descent": descent,
                "line_height": line_height,
                "atlas_width": atlas_w,
                "atlas_height": atlas_h,
                "glyphs": glyphs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Baked Steam font atlas: {out_png} ({len(glyphs)} glyphs, line_h={line_height})")


def embed_vac_bone_indices(unity_mesh_obj: Any, smesh_path: Path) -> dict[int, int]:
    """Reads single-bone rigid indices from Unity `vac` mesh stream 2 and embeds float(boneIdx) into CookedVertex.color.r."""
    tree = unity_mesh_obj.read_typetree()
    vd = tree["m_VertexData"]
    vcount = int(vd["m_VertexCount"])
    raw = bytes(vd["m_DataSize"])

    # Stream 0: pos(12)+nrm(12)+tan(16)=40B/v; Stream 1: uv0(8)+uv1(8)=16B/v; Stream 2: uint32 boneIndex (4B/v)
    s0_al = ((vcount * 40) + 15) & ~15
    s1_al = ((vcount * 16) + 15) & ~15
    s2_off = s0_al + s1_al
    rem = len(raw) - s2_off
    if rem < vcount * 4:
        raise RuntimeError(f"Unexpected vac stream 2 size: rem={rem}, vcount={vcount}")
    bone_indices = struct.unpack_from(f"<{vcount}I", raw, s2_off)

    data = bytearray(smesh_path.read_bytes())
    magic, version, sm_vcount, icount, smcount, flags, _res, *_aabb = HEADER_STRUCT.unpack_from(data, 0)
    if sm_vcount != vcount:
        raise RuntimeError(f"vac_body.smesh vcount mismatch: {sm_vcount} != {vcount}")

    verts_offset = HEADER_STRUCT.size + smcount * SUBMESH_STRUCT.size
    verts = np.frombuffer(data, dtype=np.float32, count=vcount * 18, offset=verts_offset).reshape(vcount, 18).copy()
    counts: dict[int, int] = {}
    for vi, bi in enumerate(bone_indices):
        b = int(bi)
        counts[b] = counts.get(b, 0) + 1
        verts[vi, 14] = float(b)  # CookedVertex.color.r = boneIndex [0..4]
    data[verts_offset : verts_offset + vcount * VERTEX_STRUCT.size] = verts.tobytes()
    smesh_path.write_bytes(data)
    return counts


def _eval_streamed_curve(frames: list[tuple[float, dict[int, tuple[float, float, float, float]]]], curve_idx: int, t: float) -> float | None:
    last_t = None
    last_c = None
    for ft, fmap in frames:
        if ft > t + 1e-6:
            break
        if curve_idx in fmap:
            last_t = ft
            last_c = fmap[curve_idx]
    if last_c is None:
        return None
    dt = max(0.0, t - last_t)
    c0, c1, c2, c3 = last_c
    return ((c0 * dt + c1) * dt + c2) * dt + c3


def _sample_vac_clip(clip_tree: dict[str, Any], rest_bones: list[dict[str, Any]]) -> dict[str, Any]:
    """Samples all 5 Vac bones (pos, quat, scale) at 30 Hz from a Unity AnimationClip TypeTree."""
    bone_paths = [
        "bone_vac/bone_barrel",   # 0
        "bone_vac/bone_handle",   # 1
        "bone_vac/bone_spiral",   # 2
        "bone_vac/bone_trigger",  # 3
        "bone_vac",               # 4
    ]
    hash_to_bone = {zlib.crc32(p.encode("utf-8")) & 0xFFFFFFFF: idx for idx, p in enumerate(bone_paths)}

    mc = clip_tree.get("m_MuscleClip", {})
    clip_data = mc.get("m_Clip", {}).get("data", {})
    gbs = clip_tree.get("m_ClipBindingConstant", {}).get("genericBindings", [])
    streamed = clip_data.get("m_StreamedClip", {})
    dense = clip_data.get("m_DenseClip", {})
    const_vals = clip_data.get("m_ConstantClip", {}).get("data", [])

    s_data = streamed.get("data", [])
    frames: list[tuple[float, dict[int, tuple[float, float, float, float]]]] = []
    pos = 0
    while pos + 2 <= len(s_data):
        t_val = struct.unpack("<f", struct.pack("<I", s_data[pos]))[0]
        cnt = s_data[pos + 1]
        pos += 2
        fmap: dict[int, tuple[float, float, float, float]] = {}
        for _ in range(cnt):
            if pos + 5 > len(s_data):
                break
            c_idx = s_data[pos]
            c0 = struct.unpack("<f", struct.pack("<I", s_data[pos + 1]))[0]
            c1 = struct.unpack("<f", struct.pack("<I", s_data[pos + 2]))[0]
            c2 = struct.unpack("<f", struct.pack("<I", s_data[pos + 3]))[0]
            c3 = struct.unpack("<f", struct.pack("<I", s_data[pos + 4]))[0]
            pos += 5
            fmap[c_idx] = (c0, c1, c2, c3)
        frames.append((t_val, fmap))

    n_stream = int(streamed.get("curveCount", 0))
    n_dense = int(dense.get("m_CurveCount", 0))
    d_samples = dense.get("m_SampleArray", [])
    d_rate = float(dense.get("m_SampleRate", 30.0))
    d_fcount = int(dense.get("m_FrameCount", 0))
    d_begin = float(dense.get("m_BeginTime", 0.0))

    def eval_curve(idx: int, t: float) -> float:
        if idx < n_stream:
            v = _eval_streamed_curve(frames, idx, t)
            return float(v) if v is not None else 0.0
        if idx < n_stream + n_dense:
            di = idx - n_stream
            if d_fcount <= 0:
                return 0.0
            f = (t - d_begin) * d_rate
            f0 = max(0, min(d_fcount - 1, int(math.floor(f))))
            f1 = max(0, min(d_fcount - 1, f0 + 1))
            frac = max(0.0, min(1.0, f - f0))
            return float(d_samples[f0 * n_dense + di] + (d_samples[f1 * n_dense + di] - d_samples[f0 * n_dense + di]) * frac)
        ci = idx - n_stream - n_dense
        return float(const_vals[ci]) if 0 <= ci < len(const_vals) else 0.0

    attr_dims = {1: 3, 2: 4, 3: 3, 4: 3}
    # Map (bone_idx, attr) -> curve_start_idx
    bone_curves: dict[tuple[int, int], int] = {}
    cursor = 0
    for gb in gbs:
        ph = int(gb.get("path", 0))
        attr = int(gb.get("attribute", 0))
        dim = attr_dims.get(attr, 1)
        if ph in hash_to_bone:
            bone_curves[(hash_to_bone[ph], attr)] = cursor
        cursor += dim

    stop_t = float(mc.get("m_StopTime", 1.0))
    sample_rate = 30.0
    frame_count = max(2, int(round(stop_t * sample_rate)) + 1)

    sampled_frames = []
    for fi in range(frame_count):
        t = (stop_t * fi / (frame_count - 1)) if frame_count > 1 else 0.0
        bones_at_t = []
        for bi in range(5):
            # Start from rest pose
            p = list(rest_bones[bi]["pos"])
            q = list(rest_bones[bi]["rot"])
            s = list(rest_bones[bi]["scale"])
            if (bi, 1) in bone_curves:
                c0 = bone_curves[(bi, 1)]
                p = [round(eval_curve(c0 + k, t), 6) for k in range(3)]
            if (bi, 2) in bone_curves:
                c0 = bone_curves[(bi, 2)]
                raw_q = [eval_curve(c0 + k, t) for k in range(4)]
                ql = math.sqrt(sum(v * v for v in raw_q)) or 1.0
                q = [round(v / ql, 6) for v in raw_q]
            if (bi, 3) in bone_curves:
                c0 = bone_curves[(bi, 3)]
                s = [round(eval_curve(c0 + k, t), 6) for k in range(3)]
            bones_at_t.append({"p": p, "q": q, "s": s})
        sampled_frames.append(bones_at_t)

    return {
        "name": clip_tree.get("m_Name", ""),
        "duration": round(stop_t, 6),
        "loop": bool(mc.get("m_LoopTime", False)),
        "sample_rate": sample_rate,
        "frames": sampled_frames,
    }


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    print(f"Loading Steam assets from {data_dir} (read-only)...", flush=True)
    env = UnityPy.load(
        str(data_dir / "level3"),
        str(data_dir / "sharedassets2.assets"),
        str(data_dir / "sharedassets3.assets"),
        str(data_dir / "resources.assets"),
    )

    tex_dir = OUT_ROOT / "textures"
    audio_dir = OUT_ROOT / "audio"
    font_dir = OUT_ROOT / "fonts"
    tex_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    font_dir.mkdir(parents=True, exist_ok=True)

    done_sprites: set[str] = set()
    done_tex: set[str] = set()
    done_audio: set[str] = set()
    vac_meta: dict[str, Any] = {}
    font_extracted = False

    # First pass: Sprites (exact Unity sprite rects) & Fonts & Meshes & Materials & Audio
    for obj in env.objects:
        t = obj.type.name
        if t == "Sprite":
            d = obj.read()
            name = d.m_Name or ""
            if name in HUD_SPRITES and name not in done_sprites:
                img = d.image
                out_p = tex_dir / f"{name}.png"
                img.save(out_p)
                done_sprites.add(name)
                print(f"  [Sprite] {name}.png ({img.width}x{img.height} {img.mode})")
        elif t == "Texture2D":
            d = obj.read()
            name = d.m_Name or ""
            if name in TEXTURES_2D and name not in done_tex:
                img = d.image
                out_p = tex_dir / f"{name}.png"
                img.save(out_p)
                done_tex.add(name)
                print(f"  [Tex2D]  {name}.png ({img.width}x{img.height} {img.mode})")
        elif t == "Font":
            d = obj.read()
            if (d.m_Name or "") == "OpenSans-Bold" and not font_extracted:
                raw = bytes(getattr(d, "m_FontData", b""))
                if raw:
                    ttf_path = font_dir / "OpenSans-Bold.ttf"
                    ttf_path.write_bytes(raw)
                    bake_font_atlas(
                        ttf_path,
                        tex_dir / "font_opensans_bold.png",
                        OUT_ROOT / "font_opensans_bold.json",
                    )
                    font_extracted = True
        elif t == "Mesh":
            d = obj.read()
            name = d.m_Name or ""
            if name == "vac" and "vac_body" not in vac_meta:
                meta = cook_unity_mesh(d, OUT_ROOT / "vac_body.smesh", obj.assets_file.name, obj.path_id)
                b_counts = embed_vac_bone_indices(obj, OUT_ROOT / "vac_body.smesh")
                t_mesh = obj.read_typetree()
                bindposes_row = []
                for bp in t_mesh.get("m_BindPose", []):
                    bindposes_row.append([round(float(bp[f"e{r}{c}"]), 6) for r in range(4) for c in range(4)])
                vac_meta["vac_body"] = {
                    "vertices": meta["vertex_count"],
                    "triangles": meta["triangle_count"],
                    "submeshes": meta["submesh_count"],
                    "aabb_min": meta["aabb_min"],
                    "aabb_max": meta["aabb_max"],
                    "bone_vertex_counts": {str(k): v for k, v in sorted(b_counts.items())},
                    "bindposes": bindposes_row,
                }
                print(f"  [Mesh]   vac_body.smesh ({meta['triangle_count']} tris, bones={sorted(b_counts.items())})")
            elif name == "glass" and "vac_glass" not in vac_meta:
                # Specifically pick the vac glass cylinder (~918 verts / 1680 tris)
                if len(getattr(d, "m_VertexData", None).m_VertexCount if hasattr(d, "m_VertexData") else []) if False else True:
                    vc = getattr(getattr(d, "m_VertexData", None), "m_VertexCount", 0)
                    if 800 <= vc <= 1200:
                        meta = cook_unity_mesh(d, OUT_ROOT / "vac_glass.smesh", obj.assets_file.name, obj.path_id)
                        vac_meta["vac_glass"] = {
                            "vertices": meta["vertex_count"],
                            "triangles": meta["triangle_count"],
                            "submeshes": meta["submesh_count"],
                            "aabb_min": meta["aabb_min"],
                            "aabb_max": meta["aabb_max"],
                        }
                        print(f"  [Mesh]   vac_glass.smesh ({meta['triangle_count']} tris)")
            elif name == "vac_cone" and "vac_cone" not in vac_meta:
                meta = cook_unity_mesh(d, OUT_ROOT / "vac_cone.smesh", obj.assets_file.name, obj.path_id)
                vac_meta["vac_cone"] = {
                    "vertices": meta["vertex_count"],
                    "triangles": meta["triangle_count"],
                    "submeshes": meta["submesh_count"],
                    "aabb_min": meta["aabb_min"],
                    "aabb_max": meta["aabb_max"],
                }
                print(f"  [Mesh]   vac_cone.smesh ({meta['triangle_count']} tris, aabb={meta['aabb_min']}..{meta['aabb_max']})")
        elif t == "Material":
            d = obj.read()
            if (d.m_Name or "") == "Vac Material" and "material" not in vac_meta:
                sp = d.m_SavedProperties
                colors = {k: [round(float(v.r), 5), round(float(v.g), 5), round(float(v.b), 5), round(float(v.a), 5)] for k, v in sp.m_Colors}
                vac_meta["material"] = {
                    "recolor_dark": [colors.get(f"_Color{i}0", [0, 0, 0, 0]) for i in range(8)],
                    "recolor_lit": [colors.get(f"_Color{i}1", [0, 0, 0, 0]) for i in range(8)],
                    "base_color": colors.get("_Color", [0.8, 0.8, 0.8, 1.0]),
                }
        elif t == "AudioClip":
            d = obj.read()
            name = d.m_Name or ""
            if name in AUDIO_CLIPS and name not in done_audio:
                out_wav = audio_dir / f"{name}.wav"
                if out_wav.exists() and out_wav.stat().st_size > 1024:
                    done_audio.add(name)
                    continue
                try:
                    samples = d.samples
                    if samples:
                        _, data_bytes = next(iter(samples.items()))
                        out_wav.write_bytes(data_bytes)
                        done_audio.add(name)
                        print(f"  [Audio]  {name}.wav ({len(data_bytes)} bytes)")
                except Exception as exc:
                    print(f"  [Audio!] Failed {name}: {exc}")

    # Fallback pass for any AudioClips whose .resource stream needed direct sharedassets load
    missing_audio = AUDIO_CLIPS - done_audio
    if missing_audio:
        audio_env = UnityPy.load(str(data_dir / "sharedassets2.assets"), str(data_dir / "sharedassets3.assets"))
        for obj in audio_env.objects:
            if obj.type.name == "AudioClip":
                d = obj.read()
                name = d.m_Name or ""
                if name in missing_audio and name not in done_audio:
                    out_wav = audio_dir / f"{name}.wav"
                    try:
                        samples = d.samples
                        if samples:
                            _, data_bytes = next(iter(samples.items()))
                            out_wav.write_bytes(data_bytes)
                            done_audio.add(name)
                            print(f"  [Audio]  {name}.wav ({len(data_bytes)} bytes)")
                    except Exception as exc:
                        print(f"  [Audio!] Fallback failed {name}: {exc}")

    # Analyze mask_vac4.png to inspect recolor regions & glow alpha channel
    mask_p = tex_dir / "mask_vac4.png"
    if mask_p.exists():
        arr = np.array(Image.open(mask_p).convert("RGBA"))
        print(
            f"mask_vac4 stats: shape={arr.shape}, R=[{arr[:,:,0].min()}..{arr[:,:,0].max()}], "
            f"G=[{arr[:,:,1].min()}..{arr[:,:,1].max()}], B=[{arr[:,:,2].min()}..{arr[:,:,2].max()}], "
            f"A=[{arr[:,:,3].min()}..{arr[:,:,3].max()}] (A>128 px={int(np.sum(arr[:,:,3]>128))})"
        )

    # Extract exact 5-bone `Vac Animator Controller v2` clips (Idle, Suck, Blow, Reload, Sprint)
    rest_bones = [
        {"name": "bone_barrel",  "pos": [0.03467, 0.0, 0.0],       "rot": [0.5, 0.5, 0.5, 0.5],                   "scale": [1.0, 1.0, 1.0]},
        {"name": "bone_handle",  "pos": [0.02937, -0.01205, 0.01449], "rot": [0.0, 0.0, 0.0, 1.0],                "scale": [1.0, 1.0, 1.0]},
        {"name": "bone_spiral",  "pos": [0.03040, 0.0, 0.0],       "rot": [0.5, 0.5, 0.5, 0.5],                   "scale": [1.0, 1.0, 1.0]},
        {"name": "bone_trigger", "pos": [0.00430, 0.00320, 0.0],   "rot": [0.0, 0.0, 0.0, 1.0],                   "scale": [1.0, 1.0, 1.0]},
        {"name": "bone_vac",     "pos": [0.01401, -0.01409, 0.01925], "rot": [0.05632, 0.76247, -0.06694, -0.64108], "scale": [1.0, 1.0, 1.0]},
    ]
    vac_anims_out: dict[str, Any] = {
        "bones": rest_bones,
        "bindposes": vac_meta.get("vac_body", {}).get("bindposes", []),
        "clips": {},
    }
    for obj in env.objects:
        if obj.type.name == "AnimatorController":
            d = obj.read()
            if (d.m_Name or "") == "Vac Animator Controller v2":
                for c_pptr in d.m_AnimationClips:
                    c_obj = c_pptr.deref()
                    c_tree = c_obj.read_typetree()
                    cname = c_tree.get("m_Name", "")
                    if cname:
                        vac_anims_out["clips"][cname] = _sample_vac_clip(c_tree, rest_bones)
                        print(f"  [Anim]   {cname} ({len(vac_anims_out['clips'][cname]['frames'])} frames, {vac_anims_out['clips'][cname]['duration']:.3f}s)")
                break
    (OUT_ROOT / "vac_anims.json").write_text(json.dumps(vac_anims_out, indent=2), encoding="utf-8")

    (OUT_ROOT / "vac_meta.json").write_text(json.dumps(vac_meta, indent=2), encoding="utf-8")
    print(
        f"Done! Sprites={len(done_sprites)}/{len(HUD_SPRITES)}, "
        f"Tex2D={len(done_tex)}/{len(TEXTURES_2D)}, Audio={len(done_audio)}/{len(AUDIO_CLIPS)}, "
        f"Font={font_extracted}"
    )
    missing_s = sorted(HUD_SPRITES - done_sprites)
    missing_t = sorted(TEXTURES_2D - done_tex)
    if missing_s:
        print("Missing sprites:", missing_s)
    if missing_t:
        print("Missing tex2d:", missing_t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
