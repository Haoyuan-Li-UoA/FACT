#!/usr/bin/env python3
"""Extract selected entries from the concatenated local ZIP headers in CODE-15%.

This is a recovery helper for the local `4916206.zip`, which appears to be a
concatenation of CODE-15% inner ZIP files rather than a single readable ZIP.
It writes only to CODE-specific external-data folders.
"""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path


LOCAL = b"PK\x03\x04"
ZIP64_EXTRA_ID = 0x0001


def parse_zip64_sizes(extra: bytes, uncomp32: int, comp32: int) -> tuple[int, int]:
    pos = 0
    uncomp = None if uncomp32 == 0xFFFFFFFF else uncomp32
    comp = None if comp32 == 0xFFFFFFFF else comp32
    while pos + 4 <= len(extra):
        header_id, size = struct.unpack("<HH", extra[pos : pos + 4])
        pos += 4
        data = extra[pos : pos + size]
        pos += size
        if header_id != ZIP64_EXTRA_ID:
            continue
        vals = []
        for i in range(0, len(data), 8):
            if i + 8 <= len(data):
                vals.append(struct.unpack("<Q", data[i : i + 8])[0])
        cursor = 0
        if uncomp is None and cursor < len(vals):
            uncomp = vals[cursor]
            cursor += 1
        if comp is None and cursor < len(vals):
            comp = vals[cursor]
    if uncomp is None or comp is None:
        raise ValueError("Could not resolve ZIP64 sizes from local header extra field")
    return int(uncomp), int(comp)


def read_local_headers(path: Path, target_names: set[str] | None = None, chunk_size: int = 64 * 1024 * 1024) -> list[dict]:
    headers = []
    found_targets: set[str] = set()
    last_target_offset: int | None = None
    overlap = 256
    offset = 0
    carry = b""
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            data = carry + block
            base = offset - len(carry)
            pos = 0
            while True:
                idx = data.find(LOCAL, pos)
                if idx < 0:
                    break
                if idx + 30 > len(data):
                    break
                vals = struct.unpack("<IHHHHHIIIHH", data[idx : idx + 30])
                method = vals[3]
                crc = vals[6]
                comp32 = vals[7]
                uncomp32 = vals[8]
                name_len = vals[9]
                extra_len = vals[10]
                name_start = idx + 30
                name_end = name_start + name_len
                extra_end = name_end + extra_len
                if extra_end > len(data):
                    break
                name = data[name_start:name_end].decode("utf-8", errors="replace")
                extra = data[name_end:extra_end]
                try:
                    uncomp, comp = parse_zip64_sizes(extra, uncomp32, comp32)
                except ValueError:
                    uncomp, comp = int(uncomp32), int(comp32)
                header = {
                    "offset": base + idx,
                    "name": name,
                    "method": method,
                    "crc32": crc,
                    "compressed_size": comp,
                    "uncompressed_size": uncomp,
                    "data_start": base + extra_end,
                }
                headers.append(header)
                if target_names is not None and name in target_names:
                    found_targets.add(name)
                    last_target_offset = header["offset"]
                elif (
                    target_names is not None
                    and target_names.issubset(found_targets)
                    and last_target_offset is not None
                    and header["offset"] > last_target_offset
                ):
                    return headers
                pos = idx + 4
            carry = data[-overlap:]
            offset += len(block)
    return headers


def copy_stored(src, dst, size: int, chunk_size: int) -> None:
    remaining = size
    while remaining:
        chunk = src.read(min(chunk_size, remaining))
        if not chunk:
            raise EOFError("Unexpected EOF while copying stored entry")
        dst.write(chunk)
        remaining -= len(chunk)


def inflate_deflated(src, dst, size: int, chunk_size: int) -> None:
    remaining = size
    decomp = zlib.decompressobj(-15)
    while remaining:
        chunk = src.read(min(chunk_size, remaining))
        if not chunk:
            raise EOFError("Unexpected EOF while inflating deflated entry")
        remaining -= len(chunk)
        out = decomp.decompress(chunk)
        if out:
            dst.write(out)
    tail = decomp.flush()
    if tail:
        dst.write(tail)


def extract_entries(zip_path: Path, out_dir: Path, names: set[str], chunk_size: int) -> list[dict]:
    headers = read_local_headers(zip_path, names)
    by_offset = sorted(headers, key=lambda h: h["offset"])
    for i, h in enumerate(by_offset[:-1]):
        if h["method"] == 0 and h["compressed_size"] == 0:
            h["compressed_size"] = max(0, by_offset[i + 1]["offset"] - h["data_start"])
            h["uncompressed_size"] = h["compressed_size"]
    selected = [h for h in headers if h["name"] in names]
    if not selected:
        raise RuntimeError(f"No requested entries found: {sorted(names)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zip_path.open("rb") as src:
        for h in selected:
            out_path = out_dir / h["name"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src.seek(h["data_start"])
            with out_path.open("wb") as dst:
                if h["method"] == 0:
                    copy_stored(src, dst, h["compressed_size"], chunk_size)
                elif h["method"] == 8:
                    inflate_deflated(src, dst, h["compressed_size"], chunk_size)
                else:
                    raise ValueError(f"Unsupported compression method {h['method']} for {h['name']}")
            extracted.append({**h, "out_path": str(out_path), "out_size": out_path.stat().st_size})
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract selected CODE-15% entries from malformed local archive.")
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path("external_data/code15_raw/4916206.zip"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("external_data/code15_raw/extracted"),
    )
    parser.add_argument("--entries", nargs="+", default=["exams.csv"])
    parser.add_argument("--chunk-size", type=int, default=8 * 1024 * 1024)
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("external_data/code15_manifests/code15_extracted_entries.json"),
    )
    args = parser.parse_args()

    extracted = extract_entries(args.zip_path, args.out_dir, set(args.entries), args.chunk_size)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(extracted, indent=2), encoding="utf-8")
    print(json.dumps(extracted, indent=2))
    print(f"[code15-extract] wrote {args.manifest_out}")


if __name__ == "__main__":
    main()
