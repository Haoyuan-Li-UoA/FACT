#!/usr/bin/env python3
"""Scan a possibly concatenated CODE-15% zip for embedded zip headers.

This does not extract data. It finds ZIP local-file headers and end-of-central
directory records so we can decide whether a damaged archive can be carved.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


LOCAL = b"PK\x03\x04"
EOCD = b"PK\x05\x06"
ZIP64_EOCD = b"PK\x06\x06"


def scan(path: Path, chunk_size: int = 64 * 1024 * 1024) -> dict:
    local_hits: list[dict] = []
    eocd_offsets: list[int] = []
    zip64_eocd_offsets: list[int] = []
    overlap = 128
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
                abs_idx = base + idx
                if idx + 30 <= len(data):
                    header = data[idx : idx + 30]
                    vals = struct.unpack("<IHHHHHIIIHH", header)
                    comp_method = vals[3]
                    crc = vals[6]
                    comp_size = vals[7]
                    uncomp_size = vals[8]
                    name_len = vals[9]
                    extra_len = vals[10]
                    name_start = idx + 30
                    name_end = name_start + name_len
                    if name_end <= len(data):
                        raw_name = data[name_start:name_end]
                        try:
                            name = raw_name.decode("utf-8")
                        except UnicodeDecodeError:
                            name = raw_name.decode("latin1", errors="replace")
                        local_hits.append(
                            {
                                "offset": abs_idx,
                                "name": name,
                                "compression_method": comp_method,
                                "crc32": crc,
                                "compressed_size_32": comp_size,
                                "uncompressed_size_32": uncomp_size,
                                "name_len": name_len,
                                "extra_len": extra_len,
                            }
                        )
                pos = idx + 4

            pos = 0
            while True:
                idx = data.find(EOCD, pos)
                if idx < 0:
                    break
                eocd_offsets.append(base + idx)
                pos = idx + 4

            pos = 0
            while True:
                idx = data.find(ZIP64_EOCD, pos)
                if idx < 0:
                    break
                zip64_eocd_offsets.append(base + idx)
                pos = idx + 4

            carry = data[-overlap:]
            offset += len(block)

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "local_file_headers": local_hits,
        "eocd_offsets": eocd_offsets,
        "zip64_eocd_offsets": zip64_eocd_offsets,
        "n_local_file_headers": len(local_hits),
        "n_eocd": len(eocd_offsets),
        "n_zip64_eocd": len(zip64_eocd_offsets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan malformed CODE-15% zip for embedded headers.")
    parser.add_argument("zip_path", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("external_data/code15_manifests/code15_zip_carve_inventory.json"),
    )
    args = parser.parse_args()

    result = scan(args.zip_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "local_file_headers"}, indent=2))
    for hit in result["local_file_headers"][:50]:
        print(hit)
    print(f"[code15-carve] wrote {args.out}")


if __name__ == "__main__":
    main()
