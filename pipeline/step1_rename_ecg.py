"""
Step 1: 将 ukb_ecg_row 下的 XML 文件重命名为 {eid}_{DDMMYYYY}.xml
"""
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "ukb_ecg_row"
QUARANTINE_DIR = ROOT / "questionable_data" / "ecg_raw_data"


def get_ecg_date(xml_path):
    tree = ET.parse(xml_path)
    dt = tree.getroot().find("ObservationDateTime")
    day   = dt.findtext("Day").zfill(2)
    month = dt.findtext("Month").zfill(2)
    year  = dt.findtext("Year")
    return f"{day}{month}{year}"


def run():
    files = list(SRC_DIR.glob("*.xml"))
    print(f"[Step 1] 共找到 {len(files)} 个 XML 文件")

    renamed, skipped, errors = 0, 0, 0

    for f in files:
        eid = f.name.split("_")[0]
        try:
            date_str = get_ecg_date(f)
            new_path = SRC_DIR / f"{eid}_{date_str}.xml"

            if new_path == f:
                skipped += 1
                continue
            if new_path.exists():
                QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
                f.rename(QUARANTINE_DIR / f.name)
                print(f"  [隔离] {f.name} -> questionable_data/ecg_raw_data/")
                skipped += 1
                continue

            f.rename(new_path)
            renamed += 1
        except Exception as e:
            print(f"  [错误] {f.name}: {e}")
            errors += 1

    print(f"[Step 1] 完成：重命名 {renamed}，隔离 {skipped}，错误 {errors}\n")


if __name__ == "__main__":
    run()
