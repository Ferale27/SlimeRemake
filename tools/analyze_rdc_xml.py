"""
Parses a RenderDoc zip.xml capture (assets_cooked/phase1/captures/ranch_slimes.zip + ranch_slimes)
to extract live D3D11 pipeline state, Blend/Depth/Rasterizer states, RenderTarget formats,
and live Pixel Shader Constant Buffer values (_LightColor0, _TopColor, _MiddleColor, _BottomColor,
camera pos, face blend states, and post-processing passes).
"""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

XML_PATH = Path("assets_cooked/phase1/captures/ranch_slimes.zip")
BIN_ZIP_PATH = Path("assets_cooked/phase1/captures/ranch_slimes")
OUT_JSON = Path("assets_cooked/phase1/captures/rdc_live_analysis.json")


def _enum_str(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return elem.attrib.get("string", elem.text or "")


def _parse_blend(chunk: ET.Element) -> tuple[str, dict[str, Any]]:
    rid = chunk.find("ResourceId[@name='pState']")
    desc = chunk.find("struct[@name='Descriptor']")
    rt0 = desc.find("array[@name='RenderTarget']/struct") if desc is not None else None
    info = {
        "AlphaToCoverage": desc.findtext("bool[@name='AlphaToCoverageEnable']") if desc is not None else "",
        "BlendEnable": rt0.findtext("bool[@name='BlendEnable']") if rt0 is not None else "",
        "SrcBlend": _enum_str(rt0.find("enum[@name='SrcBlend']")) if rt0 is not None else "",
        "DestBlend": _enum_str(rt0.find("enum[@name='DestBlend']")) if rt0 is not None else "",
        "BlendOp": _enum_str(rt0.find("enum[@name='BlendOp']")) if rt0 is not None else "",
        "SrcBlendAlpha": _enum_str(rt0.find("enum[@name='SrcBlendAlpha']")) if rt0 is not None else "",
        "DestBlendAlpha": _enum_str(rt0.find("enum[@name='DestBlendAlpha']")) if rt0 is not None else "",
        "WriteMask": rt0.findtext("uint[@name='RenderTargetWriteMask']") if rt0 is not None else "",
    }
    return (rid.text if rid is not None else ""), info


def _parse_depth(chunk: ET.Element) -> tuple[str, dict[str, Any]]:
    rid = chunk.find("ResourceId[@name='pState']")
    desc = chunk.find("struct[@name='Descriptor']")
    info = {
        "DepthEnable": desc.findtext("bool[@name='DepthEnable']") if desc is not None else "",
        "DepthWriteMask": _enum_str(desc.find("enum[@name='DepthWriteMask']")) if desc is not None else "",
        "DepthFunc": _enum_str(desc.find("enum[@name='DepthFunc']")) if desc is not None else "",
        "StencilEnable": desc.findtext("bool[@name='StencilEnable']") if desc is not None else "",
    }
    return (rid.text if rid is not None else ""), info


def _parse_rast(chunk: ET.Element) -> tuple[str, dict[str, Any]]:
    rid = chunk.find("ResourceId[@name='pState']")
    desc = chunk.find("struct[@name='Descriptor']")
    info = {
        "FillMode": _enum_str(desc.find("enum[@name='FillMode']")) if desc is not None else "",
        "CullMode": _enum_str(desc.find("enum[@name='CullMode']")) if desc is not None else "",
        "FrontCCW": desc.findtext("bool[@name='FrontCounterClockwise']") if desc is not None else "",
        "DepthBias": desc.findtext("int[@name='DepthBias']") if desc is not None else "",
        "SlopeScaledDepthBias": desc.findtext("float[@name='SlopeScaledDepthBias']") if desc is not None else "",
    }
    return (rid.text if rid is not None else ""), info


def _read_buffer_bytes(elem: ET.Element | None, zf: zipfile.ZipFile) -> bytes:
    if elem is None:
        return b""
    buf_idx = elem.attrib.get("buffer")
    if buf_idx is not None:
        try:
            return zf.read(f"{int(buf_idx):06d}")
        except KeyError:
            return b""
    return b""


def _bytes_to_vec4s(b: bytes, max_vecs: int = 16) -> list[list[float]]:
    n = min(len(b) // 16, max_vecs)
    out = []
    for i in range(n):
        v = struct.unpack_from("<4f", b, i * 16)
        out.append([round(x, 5) for x in v])
    return out


def main() -> int:
    zf = zipfile.ZipFile(BIN_ZIP_PATH, "r")

    blend_states: dict[str, dict[str, Any]] = {}
    depth_states: dict[str, dict[str, Any]] = {}
    rast_states: dict[str, dict[str, Any]] = {}
    tex2d_descs: dict[str, dict[str, Any]] = {}
    rtv_to_res: dict[str, str] = {}
    ps_bytecode_len: dict[str, int] = {}
    buf_contents: dict[str, bytes] = {}

    # Current tracked GPU pipeline state
    cur_blend = ""
    cur_depth = ""
    cur_rast = ""
    cur_ps = ""
    cur_rtvs: list[str] = []
    cur_ps_cbs: dict[int, str] = {}
    cur_dsv = ""

    slime_events: list[dict[str, Any]] = []
    face_candidate_events: list[dict[str, Any]] = []
    post_passes: list[dict[str, Any]] = []

    with XML_PATH.open("rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag != "chunk":
                continue
            cname = elem.attrib.get("name", "")
            cidx = int(elem.attrib.get("chunkIndex", "-1"))

            if cname == "ID3D11Device::CreateBlendState":
                rid, info = _parse_blend(elem)
                if rid:
                    blend_states[rid] = info
            elif cname == "ID3D11Device::CreateDepthStencilState":
                rid, info = _parse_depth(elem)
                if rid:
                    depth_states[rid] = info
            elif cname == "ID3D11Device::CreateRasterizerState":
                rid, info = _parse_rast(elem)
                if rid:
                    rast_states[rid] = info
            elif cname == "ID3D11Device::CreateTexture2D":
                rid = elem.findtext("ResourceId[@name='pTexture']") or ""
                desc = elem.find("struct[@name='Descriptor']")
                if rid and desc is not None:
                    tex2d_descs[rid] = {
                        "w": int(desc.findtext("uint[@name='Width']") or 0),
                        "h": int(desc.findtext("uint[@name='Height']") or 0),
                        "fmt": _enum_str(desc.find("enum[@name='Format']")),
                    }
            elif cname == "ID3D11Device::CreateRenderTargetView":
                rid = elem.findtext("ResourceId[@name='pView']") or ""
                res = elem.findtext("ResourceId[@name='pResource']") or ""
                if rid and res:
                    rtv_to_res[rid] = res
            elif cname == "ID3D11Device::CreatePixelShader":
                rid = elem.findtext("ResourceId[@name='pShader']") or ""
                bc = elem.find("buffer[@name='pShaderBytecode']")
                if rid and bc is not None:
                    ps_bytecode_len[rid] = int(bc.attrib.get("byteLength", "0"))
            elif cname in ("ID3D11DeviceContext::UpdateSubresource", "ID3D11DeviceContext::UpdateSubresource1"):
                rid = elem.findtext("ResourceId[@name='pDstResource']") or ""
                b = _read_buffer_bytes(elem.find("buffer[@name='pSrcData']"), zf)
                if rid and b:
                    buf_contents[rid] = b
            elif cname == "ID3D11DeviceContext::Unmap":
                rid = elem.findtext("ResourceId[@name='pResource']") or ""
                b = _read_buffer_bytes(elem.find("buffer[@name='MapData']"), zf)
                if rid and b:
                    buf_contents[rid] = b
            elif cname == "ID3D11DeviceContext::OMSetBlendState":
                cur_blend = elem.findtext("ResourceId[@name='pBlendState']") or ""
            elif cname == "ID3D11DeviceContext::OMSetDepthStencilState":
                cur_depth = elem.findtext("ResourceId[@name='pDepthStencilState']") or ""
            elif cname == "ID3D11DeviceContext::RSSetState":
                cur_rast = elem.findtext("ResourceId[@name='pRasterizerState']") or ""
            elif cname == "ID3D11DeviceContext::PSSetShader":
                cur_ps = elem.findtext("ResourceId[@name='pPixelShader']") or ""
            elif cname == "ID3D11DeviceContext::OMSetRenderTargets":
                arr = elem.find("array[@name='ppRenderTargetViews']")
                cur_rtvs = [x.text for x in arr.findall("ResourceId")] if arr is not None else []
                cur_dsv = elem.findtext("ResourceId[@name='pDepthStencilView']") or ""
            elif cname in ("ID3D11DeviceContext::PSSetConstantBuffers", "ID3D11DeviceContext::PSSetConstantBuffers1"):
                start = int(elem.findtext("uint[@name='StartSlot']") or 0)
                arr = elem.find("array[@name='ppConstantBuffers']")
                if arr is not None:
                    for offset, r in enumerate(arr.findall("ResourceId")):
                        cur_ps_cbs[start + offset] = r.text or ""
            elif cname == "ID3D11DeviceContext::DrawIndexed":
                ic = int(elem.findtext("uint[@name='IndexCount']") or 0)
                rt_info = [tex2d_descs.get(rtv_to_res.get(r, ""), {"rtv": r}) for r in cur_rtvs if r != "0"]
                # Record body (1296), ears_n_tail (804), and face candidates (small tris ~60..400 in main RT after chunk 2000)
                if ic in (1296, 804) and rt_info and rt_info[0].get("w", 0) >= 1280:
                    cb_dump = {}
                    for slot in (0, 1, 2):
                        bid = cur_ps_cbs.get(slot, "")
                        if bid and bid in buf_contents:
                            cb_dump[f"cb{slot}"] = _bytes_to_vec4s(buf_contents[bid], 14)
                    slime_events.append({
                        "chunk": cidx,
                        "indexCount": ic,
                        "kind": "body" if ic == 1296 else "ears_and_tail",
                        "ps_id": cur_ps,
                        "ps_bytes": ps_bytecode_len.get(cur_ps, 0),
                        "rt0": rt_info[0],
                        "blend": blend_states.get(cur_blend, {}),
                        "depth": depth_states.get(cur_depth, {}),
                        "rast": rast_states.get(cur_rast, {}),
                        "ps_cbs": cb_dump,
                    })
                elif ic in (360, 294, 240, 228, 126, 78, 36, 24) or (30 <= ic <= 400 and rt_info and rt_info[0].get("w", 0) >= 1280 and cidx >= 2400 and cur_ps):
                    # Possible face draws or fullscreen quads (ic==6)
                    if ic != 6:
                        cb0_id = cur_ps_cbs.get(0, "")
                        face_candidate_events.append({
                            "chunk": cidx,
                            "indexCount": ic,
                            "ps_id": cur_ps,
                            "ps_bytes": ps_bytecode_len.get(cur_ps, 0),
                            "rt0": rt_info[0] if rt_info else {},
                            "blend": blend_states.get(cur_blend, {}),
                            "depth": depth_states.get(cur_depth, {}),
                            "rast": rast_states.get(cur_rast, {}),
                            "cb0": _bytes_to_vec4s(buf_contents.get(cb0_id, b""), 13) if cb0_id else [],
                        })
                elif ic == 6 and rt_info and cidx >= 2400:
                    post_passes.append({
                        "chunk": cidx,
                        "ps_id": cur_ps,
                        "ps_bytes": ps_bytecode_len.get(cur_ps, 0),
                        "rt0": rt_info[0],
                        "blend": blend_states.get(cur_blend, {}),
                    })

            elem.clear()

    summary = {
        "slime_main_rt_draws": slime_events,
        "face_candidate_draws": face_candidate_events[:40],
        "post_processing_quads": post_passes[:30],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"  Slime main-RT draws (1296/804): {len(slime_events)}")
    for ev in slime_events:
        cb0 = ev["ps_cbs"].get("cb0", [])
        cb2 = ev["ps_cbs"].get("cb2", [])
        print(f"    chunk={ev['chunk']} kind={ev['kind']} rt={ev['rt0']} blend={ev['blend'].get('BlendEnable')} depthW={ev['depth'].get('DepthWriteMask')} cull={ev['rast'].get('CullMode')} cb2[0]={cb2[0] if cb2 else None} cb0_len={len(cb0)}")
    print(f"  Face/small candidate draws (chunk>=2400): {len(face_candidate_events)}")
    for fc in face_candidate_events[:20]:
        print(f"    chunk={fc['chunk']} ic={fc['indexCount']} ps={fc['ps_id']}({fc['ps_bytes']}B) blend={fc['blend'].get('BlendEnable')}({fc['blend'].get('SrcBlend')}->{fc['blend'].get('DestBlend')}) depthW={fc['depth'].get('DepthWriteMask')} depthF={fc['depth'].get('DepthFunc')} cull={fc['rast'].get('CullMode')}")
    print(f"  Post-processing fullscreen quads (ic=6, chunk>=2400): {len(post_passes)}")
    for pp in post_passes[:15]:
        print(f"    chunk={pp['chunk']} ps={pp['ps_id']}({pp['ps_bytes']}B) rt={pp['rt0']} blend={pp['blend'].get('BlendEnable')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
