"""Final evaluation script.
Processes ALL queries from records.xlsx, including absent ones (NONE).
Does not skip Q15/Q16.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from openpyxl import load_workbook
from compare_clip_large import compare, build_text
from run_baseline import features, similarity


def read_sheet(path, sheet_name):
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[sheet_name]
        rows = list(ws.values)
        if not rows:
            return []
        header = [str(c).strip() if c else f"col{i}" for i, c in enumerate(rows[0])]
        data = []
        for r in rows[1:]:
            if any(r):
                data.append(dict(zip(header, r)))
        return data
    finally:
        wb.close()


def run(project: Path, output: Path):
    # Load catalogue
    cat_data = read_sheet(project / "Catalogue_With_Front_And_Back.xlsx", "Catalogue")
    items = []
    for r in cat_data:
        iid = r.get("Item_ID") or r.get("Item ID")
        photo = r.get("Catalogue_Photo_Filename") or r.get("Photo")
        if not iid or not photo:
            continue
        p = project / "catalogue" / str(photo)
        if p.exists():
            items.append((str(iid), p, build_text(r)))
        else:
            print(f"[Warn] Catalogue photo missing: {photo}")

    # Load ALL queries (including NONE)
    q_data = read_sheet(project / "records.xlsx", "Queries")
    cases = []
    for r in q_data:
        qphoto = r.get("Query photo") or r.get("Query Photo")
        if not qphoto:
            continue
        qpath = project / "queries" / str(qphoto)
        desc = str(r.get("Query description") or r.get("Query Description") or "")
        expected = str(r.get("Correct item ID") or r.get("Correct Item ID") or "NONE")
        if qpath.exists():
            cases.append((qpath, desc, expected))
        else:
            print(f"[Warn] Query photo not found: {qphoto} (skipped)")

    print(f"Catalogue: {len(items)} items")
    print(f"Queries to process: {len(cases)} (including absent)")

    # Thresholds
    th_file = Path(__file__).parent / "pilot_thresholds.json"
    thresholds = json.loads(th_file.read_text())["thresholds"] if th_file.exists() else {}

    all_results = []

    # --- colour_and_edges ---
    gal = [(iid, features(p)) for iid, p, _ in items]
    for qp, _, exp in cases:
        qf = features(qp)
        sc = sorted(((similarity(qf, f), iid) for iid, f in gal), reverse=True)
        order = [i for _, i in sc]
        rank = order.index(exp) + 1 if exp in order else ""
        all_results.append([
            qp.name, "colour_and_edges", exp,
            order[0] if order else "",
            order[1] if len(order)>1 else "",
            order[2] if len(order)>2 else "",
            rank,
            round(sc[0][0], 4) if sc else 0
        ])

    # --- CLIP (image_only + image_and_text) ---
    with tempfile.TemporaryDirectory() as td:
        cpath = Path(td) / "clip.csv"
        compare(items, cases, 0.25, cpath)
        with cpath.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                all_results.append([
                    row["query"], row["method"], row["expected"],
                    row["top1"], row["top2"], row["top3"],
                    row["expected_rank"], row["top1_similarity"]
                ])

    # Write
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["query","method","expected","top1","top2","top3","expected_rank","top1_score","threshold","decision"])
        for row in sorted(all_results, key=lambda x: (x[0], x[1])):
            method = row[1]
            th = float(thresholds.get(method, 0))
            try:
                score = float(row[7]) if row[7] not in ("", None) else 0.0
            except:
                score = 0.0
            decision = "NONE" if score < th else (row[3] or "NONE")
            w.writerow([*row, th, decision])

    print(f"Total rows written: {len(all_results)}")
    print(f"Output saved to: {output.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.project, args.output)
