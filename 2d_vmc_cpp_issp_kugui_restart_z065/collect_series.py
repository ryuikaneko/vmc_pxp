#!/usr/bin/env python3
"""Collect summary CSVs and optionally pack snapshots into bounded ZIPs."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_STORED, ZipFile

MAX_BYTES = 90_000_000  # Strict decimal bytes, below the GitHub regular-file limit.
KEYS = ("energy_density", "energy_density_error", "v_score", "v_score_error",
        "m_cdw_squared", "m_cdw_squared_error", "m_cdw_signed", "m_cdw_signed_error",
        "m_cdw_rms", "m_cdw_rms_error", "longitudinal_magnetization",
        "longitudinal_magnetization_error", "transverse_magnetization",
        "transverse_magnetization_error", "acceptance", "mpi_ranks")


def points(root, require_complete):
    for manifest in sorted(root.glob("L*/series.json")):
        cfg = json.loads(manifest.read_text())
        found = 0
        for i,t in enumerate(cfg["ticks"]):
            point = manifest.parent/f"step_{t:08d}"
            done = point/"done.json"
            if not done.is_file():
                if require_complete:
                    raise FileNotFoundError(f"missing measurement: L={cfg['L']} step={t}")
                continue
            r = json.loads(done.read_text())
            if (r["index"],r["step"])!=(i,t):
                raise ValueError(f"incorrect completion record: {done}")
            summary = point/r["summary"]
            with summary.open() as f:
                s = next(csv.DictReader(f))
            if int(s["Lx"]) != cfg["L"]:
                raise ValueError(f"incorrect L in {summary}")
            found += 1
            data = dict(L=cfg["L"], index=i, iteration=t, start_iteration=cfg["start"],
                        additional_iterations=t-cfg["start"], average_steps=r["average"],
                        readout_seed=r["seed"], **{k:s[k] for k in KEYS})
            yield data,summary
        print(f"L={cfg['L']}: {found}/{len(cfg['ticks'])} measurement points")


def pack_zip(entries, where, stem, cap):
    """All parts are directly usable ZIPs; files are never split internally."""
    groups, group, estimate = [], [], 22
    for path, name in entries:
        # classic ZIP local header (30) + central header (46) + name twice.
        cost = path.stat().st_size + 76 + 2*len(name.encode("utf-8"))
        if 22+cost >= cap:
            raise ValueError(f"one entry cannot fit below the chosen limit: {path}")
        if estimate+cost >= cap or len(group)>=60000:
            groups.append(group)
            group,estimate = [],22
        group.append((path,name))
        estimate += cost
    if group:
        groups.append(group)
    made = []
    for i,group in enumerate(groups,1):
        suffix = f".part{i:03d}" if len(groups)>1 else ""
        dst = where/f"{stem}{suffix}.zip"
        fd = tempfile.NamedTemporaryFile(prefix="."+dst.name,dir=where,delete=False)
        tmp=Path(fd.name)
        fd.close()
        try:
            with ZipFile(tmp,"w",compression=ZIP_STORED,allowZip64=False) as z:
                for path,name in group:
                    z.write(path,name)
            if tmp.stat().st_size >= cap:
                raise ValueError(f"archive reached byte limit: {dst}")
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        made.append(dst)
        print(f"{dst}: {dst.stat().st_size:,} bytes, {len(group)} entries")
    return made


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("series",type=Path)
    p.add_argument("--out",type=Path,default=Path("series_export"))
    p.add_argument("--pack",action="store_true")
    p.add_argument("--require-complete",action="store_true")
    p.add_argument("--cap-bytes",type=int,default=MAX_BYTES)
    a=p.parse_args()
    if not 0<a.cap_bytes<=MAX_BYTES:
        p.error("cap must be between 1 and 90,000,000 bytes")
    records=sorted(points(a.series,a.require_complete),
                   key=lambda x:(x[0]["L"],x[0]["iteration"]))
    if not records:
        p.error("no completed measurement points")
    a.out.mkdir(parents=True,exist_ok=True)
    grouped={}
    for r,s in records:
        grouped.setdefault(r["L"],[]).append((r,s))
    for L,group in grouped.items():
        if a.pack:
            entries=[]
            for r,summary in group:
                tag=summary.stem
                d=summary.parent
                expected=[summary,d/f"{tag}_parameters.csv",d/f"{tag}_cdw_chains.csv"]
                if r["index"]:
                    expected.extend([d/f"{tag}_theta_{t:08d}.bin.gz"
                                     for t in (r["iteration"]-100,r["iteration"])])
                for f in expected:
                    if not f.is_file():
                        raise FileNotFoundError(f)
                    entries.append((f,f"{r['iteration']:08d}/{f.name}"))
            stem=f"L{L}_t{group[0][0]['iteration']}_t{group[-1][0]['iteration']}"
            packs=pack_zip(entries,a.out,stem,a.cap_bytes)
            (a.out/f"{stem}_archives.txt").write_text("".join(f"{f.name}\n" for f in packs))
    with (a.out/"convergence.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0][0]))
        w.writeheader()
        w.writerows(r for r,s in records)


if __name__=="__main__":
    main()
