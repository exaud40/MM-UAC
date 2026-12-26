# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:28:44 2026

@author: Exaud
"""

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

REPORT = []


def say(s=""):
    print(s)
    REPORT.append(str(s))


def load(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return json.load(f)["openlabel"]


def group_of(name):
    return int(name.split("_")[0])


def read_pcd_header(path):
    lines = []
    with open(path, "rb") as f:
        while True:
            ln = f.readline().decode("ascii", errors="replace").strip()
            lines.append(ln)
            if ln.startswith("DATA") or len(lines) > 40:
                break
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory that contains the extracted OSDaR23 sequences")
    ap.add_argument("--out", default="index.json")
    ap.add_argument("--report", default="index_report.txt")
    a = ap.parse_args()

    label_files = sorted(glob.glob(os.path.join(a.root, "**", "*_labels.json"), recursive=True))
    if not label_files:
        raise SystemExit(f"no *_labels.json found under {a.root}\n--root must be the folder where the OSDaR23 archives are extracted (it contains the sequence folders, each with its *_labels.json)")
    for p in (a.out, a.report):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    frames, seq_info = [], {}
    bbox_cs, cuboid_cs = Counter(), Counter()
    cls_cuboids, cls_frames = Counter(), Counter()
    radar_dup = Counter()
    offsets = []

    for lp in label_files:
        seq = os.path.basename(lp)[: -len("_labels.json")]
        sdir = os.path.dirname(lp)
        ol = load(lp)
        types = {oid: o.get("type", "unknown") for oid, o in ol.get("objects", {}).items()}
        keys = sorted(int(k) for k in ol["frames"].keys())
        seq_info[seq] = dict(dir=sdir, group=group_of(seq), n=len(keys), kmin=keys[0], kmax=keys[-1])
        for k in keys:
            fr = ol["frames"][str(k)]
            st = fr["frame_properties"]["streams"]
            rec = dict(seq=seq, key=k, group=group_of(seq), lidar_ts=float(fr["frame_properties"]["timestamp"]),
                       uris={s: os.path.join(sdir, v["uri"].lstrip("/")) for s, v in st.items()},
                       sync={s: float(v["stream_properties"]["sync"]["timestamp"]) for s, v in st.items()
                             if "stream_properties" in v and "sync" in v["stream_properties"]})
            ru = st.get("radar", {}).get("uri", "")
            rec["radar_duplicate"] = ru.endswith("_duplicate.png")
            radar_dup[rec["radar_duplicate"]] += 1
            if "radar" in rec["sync"]:
                offsets.append(rec["sync"]["radar"] - rec["lidar_ts"])
            seen = set()
            for oid, o in fr.get("objects", {}).items():
                od = o.get("object_data", {})
                for b in od.get("bbox", []):
                    bbox_cs[b.get("coordinate_system")] += 1
                for c in od.get("cuboid", []):
                    cuboid_cs[c.get("coordinate_system")] += 1
                    if c.get("coordinate_system") == "lidar":
                        cls_cuboids[types.get(oid, "unknown")] += 1
                        seen.add(types.get(oid, "unknown"))
            for t in seen:
                cls_frames[t] += 1
            frames.append(rec)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(sequences=seq_info, frames=frames), f)

    say(f"sequences {len(seq_info)}, frames {len(frames)}")
    say(f"streams in a frame: {sorted(frames[0]['uris'].keys())}")
    say(f"radar frames flagged duplicate: {dict(radar_dup)}")
    if offsets:
        offs = sorted(offsets)
        say(f"radar-lidar timestamp offset (s): min {offs[0]:.3f}, median {offs[len(offs)//2]:.3f}, max {offs[-1]:.3f}")
    say(f"coordinate systems of 2-D boxes: {dict(bbox_cs)}")
    say(f"coordinate systems of cuboids:  {dict(cuboid_cs)}")

    say("\n=== LiDAR cuboids per class (count, frames containing it) ===")
    for t, n in cls_cuboids.most_common():
        say(f"  {t:20s} {n:7d}  {cls_frames[t]:5d} frames")

    say("\n=== scene groups and contiguity (for episodes and splits) ===")
    groups = defaultdict(list)
    for s, i in seq_info.items():
        groups[i["group"]].append((i["kmin"], i["kmax"], s))
    for g in sorted(groups):
        parts = sorted(groups[g])
        chain, runs = [parts[0]], []
        for p in parts[1:]:
            if p[0] == chain[-1][1] + 1:
                chain.append(p)
            else:
                runs.append(chain)
                chain = [p]
        runs.append(chain)
        desc = "; ".join(f"{len(r)} part(s), {sum(x[1]-x[0]+1 for x in r)} frames contiguous" for r in runs)
        say(f"  group {g:2d}: {sum(i['n'] for s, i in seq_info.items() if i['group']==g):4d} frames | {desc}")

    first = frames[0]
    say("\n=== PCD header of the first LiDAR file ===")
    for ln in read_pcd_header(first["uris"]["lidar"]):
        say("  " + ln)

    say("\n=== image shapes ===")
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        for s in ("radar", "rgb_center", "ir_center"):
            if s in first["uris"]:
                im = Image.open(first["uris"][s])
                say(f"  {s}: size {im.size}, mode {im.mode}")
    except Exception as e:
        say(f"  PIL probe failed: {e}")

    cal = os.path.join(seq_info[first["seq"]]["dir"], "calibration.txt")
    say(f"\n=== calibration.txt (first 40 lines) of {first['seq']} ===")
    try:
        with open(cal, encoding="utf-8", errors="replace") as f:
            for i, ln in enumerate(f):
                if i >= 40:
                    break
                say("  " + ln.rstrip()[:160])
    except OSError as e:
        say(f"  cannot read: {e}")

    with open(a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print(f"\nwritten {a.report} and {a.out}")


if __name__ == "__main__":
    main()
