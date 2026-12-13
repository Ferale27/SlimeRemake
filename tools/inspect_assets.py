"""
Phase 1 read-only asset inspector for Slime Rancher (Unity 2019.4.29f1).
Discovers exact Mesh, Material, Texture2D, Shader, and MonoBehaviour names & path_ids
for Pink Slime, Tabby Slime (body + face + ears + tail), and Ranch terrain/rocks.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import UnityPy

DEFAULT_DATA_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Slime Rancher\SlimeRancher_Data")


def safe_name(obj_data: Any) -> str:
    return getattr(obj_data, "m_Name", "") or ""


def inspect_bank(data_dir: Path, filename: str) -> dict[str, Any]:
    path = data_dir / filename
    if not path.exists():
        return {"error": f"Not found: {path}"}

    print(f"Scanning {filename} ({path.stat().st_size / (1024*1024):.1f} MB)...", flush=True)
    env = UnityPy.load(str(path))

    result: dict[str, list[dict[str, Any]]] = {
        "slime_meshes": [],
        "slime_materials": [],
        "slime_textures": [],
        "slime_shaders": [],
        "ranch_meshes": [],
        "ranch_materials": [],
        "ranch_textures": [],
        "terrain_data": [],
        "slime_monobehaviours": [],
    }

    slime_kw = ("slime", "pink", "tabby", "face", "eye", "mouth", "ear", "tail")
    ranch_kw = ("ranch", "reef", "rock", "cliff", "ground", "terrain", "grass", "splat", "corral", "path", "dirt")

    for obj in env.objects:
        tname = obj.type.name
        if tname not in ("Mesh", "Material", "Texture2D", "Shader", "TerrainData", "MonoBehaviour"):
            continue

        try:
            data = obj.read()
        except Exception:
            continue

        name = safe_name(data)
        low = name.lower()

        if tname == "Shader":
            if any(k in low for k in ("slime", "sr/", "terrain", "ranch", "env", "rock", "ground", "triplanar", "splat", "monomi")):
                result["slime_shaders"].append({"name": name, "path_id": obj.path_id})
            continue

        if tname == "TerrainData":
            result["terrain_data"].append({"name": name, "path_id": obj.path_id})
            continue

        if tname == "MonoBehaviour":
            if any(k in low for k in ("pink", "tabby", "slimeface", "slimeappearance", "ranch")):
                entry = {"name": name, "path_id": obj.path_id}
                try:
                    tree = obj.read_typetree()
                    if isinstance(tree, dict):
                        entry["keys"] = list(tree.keys())[:20]
                except Exception:
                    pass
                result["slime_monobehaviours"].append(entry)
            continue

        if tname == "Mesh":
            if any(k in low for k in slime_kw):
                vcount = getattr(data.m_VertexData, "m_VertexCount", 0) if hasattr(data, "m_VertexData") else 0
                sub_count = len(getattr(data, "m_SubMeshes", []) or [])
                result["slime_meshes"].append({
                    "name": name,
                    "path_id": obj.path_id,
                    "vertices": vcount,
                    "submeshes": sub_count,
                })
            elif any(k in low for k in ranch_kw):
                vcount = getattr(data.m_VertexData, "m_VertexCount", 0) if hasattr(data, "m_VertexData") else 0
                if vcount >= 24:
                    result["ranch_meshes"].append({
                        "name": name,
                        "path_id": obj.path_id,
                        "vertices": vcount,
                        "submeshes": len(getattr(data, "m_SubMeshes", []) or []),
                    })

        elif tname == "Material":
            if any(k in low for k in slime_kw):
                shader_name = ""
                try:
                    if data.m_Shader and data.m_Shader.path_id != 0:
                        shader_name = safe_name(data.m_Shader.read())
                except Exception:
                    pass
                props = {}
                try:
                    sp = data.m_SavedProperties
                    props["colors"] = [k for k, _ in sp.m_Colors] if hasattr(sp.m_Colors, "__iter__") and not isinstance(sp.m_Colors, dict) else list(sp.m_Colors.keys())
                    props["floats"] = [k for k, _ in sp.m_Floats] if hasattr(sp.m_Floats, "__iter__") and not isinstance(sp.m_Floats, dict) else list(sp.m_Floats.keys())
                    props["texs"] = [k for k, _ in sp.m_TexEnvs] if hasattr(sp.m_TexEnvs, "__iter__") and not isinstance(sp.m_TexEnvs, dict) else list(sp.m_TexEnvs.keys())
                except Exception:
                    pass
                result["slime_materials"].append({
                    "name": name,
                    "path_id": obj.path_id,
                    "shader": shader_name,
                    "props": props,
                })
            elif any(k in low for k in ranch_kw):
                shader_name = ""
                try:
                    if data.m_Shader and data.m_Shader.path_id != 0:
                        shader_name = safe_name(data.m_Shader.read())
                except Exception:
                    pass
                result["ranch_materials"].append({
                    "name": name,
                    "path_id": obj.path_id,
                    "shader": shader_name,
                })

        elif tname == "Texture2D":
            if any(k in low for k in ("slime", "pink", "tabby", "eye", "mouth", "face")):
                result["slime_textures"].append({
                    "name": name,
                    "path_id": obj.path_id,
                    "w": getattr(data, "m_Width", 0),
                    "h": getattr(data, "m_Height", 0),
                    "fmt": str(getattr(data, "m_TextureFormat", "")),
                })
            elif any(k in low for k in ("splat", "ranch", "terrain", "reef_rock", "reefrock", "grass", "dirt")):
                result["ranch_textures"].append({
                    "name": name,
                    "path_id": obj.path_id,
                    "w": getattr(data, "m_Width", 0),
                    "h": getattr(data, "m_Height", 0),
                    "fmt": str(getattr(data, "m_TextureFormat", "")),
                })

    return result


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    banks = [
        "resources.assets",
        "sharedassets0.assets",
        "sharedassets2.assets",
        "sharedassets3.assets",
        "level3",
    ]

    summary: dict[str, Any] = {}
    for bank in banks:
        summary[bank] = inspect_bank(data_dir, bank)

    out_dir = Path("assets_cooked/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "asset_index_report.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote full asset index report to: {out_file}")

    for bank, data in summary.items():
        if "error" in data:
            print(f"  {bank}: {data['error']}")
            continue
        print(
            f"  {bank}: slime_meshes={len(data['slime_meshes'])}, "
            f"slime_mats={len(data['slime_materials'])}, "
            f"slime_tex={len(data['slime_textures'])}, "
            f"shaders={len(data['slime_shaders'])}, "
            f"ranch_meshes={len(data['ranch_meshes'])}, "
            f"terrain={len(data['terrain_data'])}, "
            f"mono={len(data['slime_monobehaviours'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
