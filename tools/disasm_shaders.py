"""
Disassembles the original Unity DXBC (D3D11 SM5) shader subprograms for the Phase 1 shaders
using Windows' built-in d3dcompiler_47.dll (D3DDisassemble), strictly read-only from Steam install.
Outputs disassembly into assets_cooked/phase1/shader_disasm/ for mathematical analysis.
"""

from __future__ import annotations

import ctypes
import struct
from pathlib import Path

import lz4.block
import UnityPy

DEFAULT_DATA_DIR = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Slime Rancher\SlimeRancher_Data")
OUT_DIR = Path("assets_cooked/phase1/shader_disasm")

d3dc = ctypes.WinDLL("d3dcompiler_47.dll")


class ID3DBlobVtbl(ctypes.Structure):
    _fields_ = [
        ("QueryInterface", ctypes.c_void_p),
        ("AddRef", ctypes.c_void_p),
        ("Release", ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)),
        ("GetBufferPointer", ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)),
        ("GetBufferSize", ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)),
    ]


class ID3DBlob(ctypes.Structure):
    _fields_ = [("lpVtbl", ctypes.POINTER(ID3DBlobVtbl))]


def disasm_dxbc(blob_bytes: bytes) -> str:
    out_blob = ctypes.c_void_p()
    hr = d3dc.D3DDisassemble(
        blob_bytes,
        ctypes.c_size_t(len(blob_bytes)),
        ctypes.c_uint(0),
        None,
        ctypes.byref(out_blob),
    )
    if hr != 0 or not out_blob.value:
        return ""
    blob = ctypes.cast(out_blob, ctypes.POINTER(ID3DBlob))
    ptr = blob.contents.lpVtbl.contents.GetBufferPointer(out_blob)
    sz = blob.contents.lpVtbl.contents.GetBufferSize(out_blob)
    text = ctypes.string_at(ptr, sz).decode("ascii", errors="replace").replace("\x00", "")
    blob.contents.lpVtbl.contents.Release(out_blob)
    return text


def extract_shader_dxbc(shader_obj, label: str) -> None:
    offsets = list(shader_obj.offsets)
    comp_lens = list(shader_obj.compressedLengths)
    decomp_lens = list(shader_obj.decompressedLengths)
    raw = bytes(shader_obj.compressedBlob)

    safe = label.replace("/", "_").replace(" ", "_")
    dxbc_hits: list[tuple[int, str, str]] = []

    for blob_idx, (off, clen, dlen) in enumerate(zip(offsets, comp_lens, decomp_lens)):
        if isinstance(off, (list, tuple)):
            pairs = list(zip(off, clen, dlen))
        else:
            pairs = [(off, clen, dlen)]
        for sub_idx, (o, cl, dl) in enumerate(pairs):
            if cl <= 0 or dl <= 0:
                continue
            chunk = raw[o : o + cl]
            try:
                decomp = lz4.block.decompress(chunk, uncompressed_size=dl)
            except Exception:
                continue
            pos = 0
            while True:
                idx = decomp.find(b"DXBC", pos)
                if idx == -1 or idx + 28 > len(decomp):
                    break
                total_size = struct.unpack_from("<I", decomp, idx + 24)[0]
                if 32 <= total_size <= len(decomp) - idx:
                    dxbc_bytes = decomp[idx : idx + total_size]
                    asm = disasm_dxbc(dxbc_bytes)
                    if asm:
                        stage = "unknown"
                        for line in asm.splitlines():
                            s = line.strip()
                            if s.startswith(("vs_", "ps_", "gs_", "cs_")):
                                stage = s
                                break
                        dxbc_hits.append((len(dxbc_hits), stage, asm))
                    pos = idx + total_size
                else:
                    pos = idx + 4

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen = set()
    unique_hits = []
    for _, stage, asm in dxbc_hits:
        key = (stage, asm)
        if key not in seen:
            seen.add(key)
            unique_hits.append((stage, asm))

    out_file = OUT_DIR / f"{safe}_dxbc.asm"
    parts = [f"// Disassembled DXBC programs for '{label}' (unique={len(unique_hits)} / total={len(dxbc_hits)})\n"]
    for i, (stage, asm) in enumerate(unique_hits):
        parts.append(f"\n// ==================== PROGRAM {i} ({stage}) ====================\n")
        parts.append(asm)
    out_file.write_text("\n".join(parts), encoding="utf-8")
    print(f"Disassembled '{label}': {len(unique_hits)} unique DXBC programs -> {out_file}")


def main() -> int:
    env_res = UnityPy.load(str(DEFAULT_DATA_DIR / "resources.assets"))
    for obj in env_res.objects:
        if obj.type.name == "Shader" and obj.path_id in (1735, 1772, 1738, 1711):
            sh = obj.read()
            extract_shader_dxbc(sh, sh.m_ParsedForm.m_Name)

    env_s3 = UnityPy.load(str(DEFAULT_DATA_DIR / "sharedassets3.assets"))
    for obj in env_s3.objects:
        if obj.type.name == "Shader":
            sh = obj.read()
            sname = getattr(getattr(sh, "m_ParsedForm", None), "m_Name", "") or sh.m_Name
            if sname in ("SR/Paintlight/Triplanar Topper", "SR/Paintlight/Triplanar Topper Only"):
                extract_shader_dxbc(sh, sname)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
