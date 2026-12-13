"""
Phase 1 Targeted Asset Extractor for SlimeEngine.

Extracts ONLY the Phase 1 visual-milestone slice from the user's local Steam copy of Slime Rancher:
  1. Pink Slime  : body mesh, face mesh, body material (3-color palette), eyes & mouth materials + face atlases
  2. Tabby Slime : body mesh, face mesh, ears & tail accessory mesh, striped body material + body_stripes, eyes & tabby mouth materials + face atlases
  3. Ranch Env   : real Ranch grass ground mound (with Vertex Colors), Ranch cobblestones (with Vertex Colors),
                   Ranch/Reef rock mesh, Ranch Home proxy slice (with Vertex Colors), Triplanar Topper materials + textures,
                   and Ranch scene RenderSettings (ambient sky/equator/ground + fog).

Outputs cooked binaries (.smesh), materials (.smat.json), textures (.png), and manifest.json
into assets_cooked/phase1/ and quantitatively validates every single mesh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import UnityPy

from cook_common import (
    cook_unity_mesh,
    export_material_json,
    export_texture_png,
    srgb_to_linear_rgba,
    validate_smesh,
)

DEFAULT_DATA_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Slime Rancher\SlimeRancher_Data")
OUT_ROOT = Path("assets_cooked/phase1")


def find_by_path_id(env: UnityPy.Environment, type_name: str, path_id: int) -> Any:
    for obj in env.objects:
        if obj.type.name == type_name and obj.path_id == path_id:
            return obj.read()
    raise KeyError(f"{type_name} with path_id={path_id} not found")


def find_first_by_name(env: UnityPy.Environment, type_name: str, name: str) -> tuple[Any, int]:
    for obj in env.objects:
        if obj.type.name == type_name:
            d = obj.read()
            if getattr(d, "m_Name", "") == name:
                return d, obj.path_id
    raise KeyError(f"{type_name} named '{name}' not found")


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    if not data_dir.exists():
        print(f"ERROR: SlimeRancher_Data not found at {data_dir}", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    textures_dir = OUT_ROOT / "textures"
    textures_registry: dict[str, dict[str, Any]] = {}
    cooked_meshes: list[dict[str, Any]] = []
    cooked_materials: list[dict[str, Any]] = []

    print(f"Loading resources.assets from {data_dir}...", flush=True)
    env_res = UnityPy.load(str(data_dir / "resources.assets"))

    # ------------------------------------------------------------------
    # 1. SLIME SHARED + PINK SLIME ASSETS
    # ------------------------------------------------------------------
    pink_dir = OUT_ROOT / "pink_slime"
    tabby_dir = OUT_ROOT / "tabby_slime"

    slime_body_mesh = find_by_path_id(env_res, "Mesh", 1551)     # slime_default
    slime_face_mesh = find_by_path_id(env_res, "Mesh", 1595)     # slime_face_LOD0
    tabby_ears_mesh = find_by_path_id(env_res, "Mesh", 1534)     # ears_n_tail_LOD0

    print("Cooking Slime meshes (.smesh)...", flush=True)
    cooked_meshes.append(cook_unity_mesh(slime_body_mesh, pink_dir / "body.smesh", "resources.assets", 1551))
    cooked_meshes.append(cook_unity_mesh(slime_face_mesh, pink_dir / "face.smesh", "resources.assets", 1595))

    cooked_meshes.append(cook_unity_mesh(slime_body_mesh, tabby_dir / "body.smesh", "resources.assets", 1551))
    cooked_meshes.append(cook_unity_mesh(slime_face_mesh, tabby_dir / "face.smesh", "resources.assets", 1595))
    cooked_meshes.append(cook_unity_mesh(tabby_ears_mesh, tabby_dir / "ears_and_tail.smesh", "resources.assets", 1534))

    print("Cooking Pink & Tabby materials (.smat.json + textures)...", flush=True)
    # Pink Slime materials
    pink_body_mat = find_by_path_id(env_res, "Material", 189)    # slimePinkBase (SR/AMP/Slime/Body/Default)
    eye_happy_mat = find_by_path_id(env_res, "Material", 82)     # eyeHappy (SR/AMP/Slime/Face/Eyes Default)
    mouth_happy_mat = find_by_path_id(env_res, "Material", 93)   # mouthHappy (SR/AMP/Slime/Face/Mouth Default)

    cooked_materials.append(export_material_json(pink_body_mat, pink_dir / "body.smat.json", textures_dir, textures_registry, "resources.assets", 189))
    cooked_materials.append(export_material_json(eye_happy_mat, pink_dir / "eyes_happy.smat.json", textures_dir, textures_registry, "resources.assets", 82))
    cooked_materials.append(export_material_json(mouth_happy_mat, pink_dir / "mouth_happy.smat.json", textures_dir, textures_registry, "resources.assets", 93))

    # Tabby Slime materials
    tabby_body_mat = find_by_path_id(env_res, "Material", 260)   # slimeTabbyBase (SR/AMP/Slime/Body/Stripe)
    mouth_tabby_mat = find_by_path_id(env_res, "Material", 98)   # mouthTabby (SR/AMP/Slime/Face/Mouth Default, face_tabby_happy)

    cooked_materials.append(export_material_json(tabby_body_mat, tabby_dir / "body.smat.json", textures_dir, textures_registry, "resources.assets", 260))
    cooked_materials.append(export_material_json(eye_happy_mat, tabby_dir / "eyes_happy.smat.json", textures_dir, textures_registry, "resources.assets", 82))
    cooked_materials.append(export_material_json(mouth_tabby_mat, tabby_dir / "mouth_happy.smat.json", textures_dir, textures_registry, "resources.assets", 98))

    # Extra facial expressions (blink & elated) for Phase 2 live expression testing
    for extra_tex_name in ("face_default_blink", "face_default_elated", "face_tabby_elated"):
        tex_obj, _ = find_first_by_name(env_res, "Texture2D", extra_tex_name)
        export_texture_png(tex_obj, textures_dir, "_FaceAtlas", textures_registry)

    # ------------------------------------------------------------------
    # 2. RANCH ENVIRONMENT (GROUND MOUND, COBBLESTONES, ROCK, LIGHTING)
    # ------------------------------------------------------------------
    ranch_dir = OUT_ROOT / "ranch_env"
    print(f"Loading sharedassets2.assets, sharedassets3.assets & level3 from {data_dir}...", flush=True)
    env_s2 = UnityPy.load(str(data_dir / "sharedassets2.assets"))
    env_s3 = UnityPy.load(str(data_dir / "sharedassets3.assets"))
    env_l3 = UnityPy.load(str(data_dir / "level3"))

    ranch_mesh_specs = [
        ("ranch_ground_mound.smesh", env_s2, "sharedassets2.assets", 2126),   # decalMound01 (has real Vertex Colors)
        ("ranch_cobblestones.smesh", env_s3, "sharedassets3.assets", 1533),   # houseCobblestones (has real Vertex Colors)
        ("ranch_rock.smesh",         env_s2, "sharedassets2.assets", 1993),   # polySurface40 (Reef/Ranch decoRock05)
        ("ranch_home_proxy.smesh",   env_s3, "sharedassets3.assets", 619),    # cellRanch_Home_Proxy (real Vertex Colors + Tangents + UV0 + UV1)
    ]

    print("Cooking Ranch environment meshes (.smesh)...", flush=True)
    for out_name, src_env, bank_name, pid in ranch_mesh_specs:
        mesh_obj = find_by_path_id(src_env, "Mesh", pid)
        cooked_meshes.append(cook_unity_mesh(mesh_obj, ranch_dir / out_name, bank_name, pid))

    ranch_mat_specs = [
        ("grass_reef.smat.json", 56),   # objGrassReef01 (SR/Paintlight/Triplanar Topper Only)
        ("rock_reef.smat.json",  42),   # envReefRocky01 (SR/Paintlight/Triplanar Topper)
        ("cliff_reef.smat.json", 40),   # envReefNav02   (SR/Paintlight/Triplanar Topper)
    ]

    print("Cooking Ranch materials (.smat.json + textures)...", flush=True)
    for out_name, pid in ranch_mat_specs:
        mat_obj = find_by_path_id(env_s3, "Material", pid)
        cooked_materials.append(export_material_json(mat_obj, ranch_dir / out_name, textures_dir, textures_registry, "sharedassets3.assets", pid))

    # Extract Ranch scene RenderSettings (hemispheric ambient + fog)
    lighting_data: dict[str, Any] = {}
    for obj in env_l3.objects:
        if obj.type.name == "RenderSettings":
            rs = obj.read()
            def _col(c: Any) -> dict[str, Any]:
                srgb = (round(float(c.r), 6), round(float(c.g), 6), round(float(c.b), 6), round(float(c.a), 6))
                return {"srgb": list(srgb), "linear": srgb_to_linear_rgba(srgb)}
            lighting_data = {
                "source_bank": "level3",
                "ambient_mode": int(getattr(rs, "m_AmbientMode", 0)),
                "ambient_intensity": round(float(getattr(rs, "m_AmbientIntensity", 1.0)), 6),
                "ambient_sky": _col(rs.m_AmbientSkyColor),
                "ambient_equator": _col(rs.m_AmbientEquatorColor),
                "ambient_ground": _col(rs.m_AmbientGroundColor),
                "fog_color": _col(rs.m_FogColor),
            }
            break

    (ranch_dir / "ranch_lighting.json").write_text(json.dumps(lighting_data, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. QUANTITATIVE VALIDATION OF EVERY COOKED .smesh
    # ------------------------------------------------------------------
    print("\nValidating all cooked .smesh files...", flush=True)
    smesh_files = sorted(OUT_ROOT.rglob("*.smesh"))
    validations = []
    all_ok = True
    for sf in smesh_files:
        v = validate_smesh(sf)
        validations.append(v)
        status = "OK" if v["ok"] else "WARN"
        if not v["ok"]:
            all_ok = False
        print(
            f"  [{status}] {v['file']} | verts={v['vertices']} tris={v['triangles']} "
            f"| normErr={v['max_normal_len_err']} tanWErr={v['max_tangent_w_err']} "
            f"| ccwMatch={v['winding_ccw_match_pct']}% | VC={v['flag_has_vertex_colors']} (nonWhite={v['has_non_white_vertex_colors']})"
        )

    manifest = {
        "phase": 1,
        "source_unity_version": "2019.4.29f1",
        "coordinate_convention": "Vulkan_RH_YUp_UVYDown_CCW",
        "slime_prefab_local_transforms": {
            "body":          {"pos": [0.0, 0.0, 0.0], "rot_quat": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
            "face":          {"pos": [0.0, 0.0, 0.0], "rot_quat": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
            "ears_and_tail": {"pos": [0.0, 0.0, 0.0], "rot_quat": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        },
        "mesh_validations": validations,
        "textures": textures_registry,
        "ranch_lighting": lighting_data,
    }
    manifest_path = OUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote manifest: {manifest_path} ({len(validations)} meshes, {len(cooked_materials)} materials, {len(textures_registry)} textures)")

    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
