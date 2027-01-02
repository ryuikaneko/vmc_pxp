#!/usr/bin/env python3
"""Plot pure square-lattice PXP observables from completed Kugui series and ED."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

SERIES = (
    ("VMC, 1sub, $z=0.65$", "2d_vmc_cpp_issp_kugui_restart_z065/series_out", 0.65, False, "red", "o"),
    ("VMC, 1sub, $z=2.2$", "2d_vmc_cpp_issp_kugui_fromscratch_z220/series_out_z220_1sub", 2.2, False, "green", "^"),
    ("VMC, 2sub, $z=2.2$", "2d_vmc_cpp_issp_kugui_fromscratch_z220_2sub/series_out_z220_2sub", 2.2, True, "blue", "v"),
)
OBS = ("energy_density", "longitudinal_magnetization", "v_score", "m_cdw_squared")
FIELDS = ("series", "L", "iteration", "source", *[k for n in OBS for k in (n, n + "_error")])
STEP = re.compile(r"step_(\d+)$")
SIZE = re.compile(r"L(\d+)$")


def warn(message):
    print(f"warning: {message}", file=sys.stderr)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_vmc(root, label, z, checkerboard, min_final=False):
    result = []
    if not root.is_dir():
        warn(f"{label}: no directory {root}")
        return result
    for folder in sorted(root.iterdir()):
        match = SIZE.fullmatch(folder.name)
        if not folder.is_dir() or not match:
            continue
        L = int(match[1])
        if L < 2 or L % 2:
            continue
        metadata = folder / "series.json"
        try:
            ticks = json.loads(metadata.read_text())["ticks"]
            expected = int(ticks[-1])
        except (OSError, ValueError, IndexError, TypeError, KeyError):
            expected = None
            if min_final:
                warn(f"{label}, L={L}: no valid planned final step in {metadata}")
                continue
        candidates = sorted(
            ((int(m[1]), d) for d in folder.iterdir()
             if d.is_dir() and (m := STEP.fullmatch(d.name))),
            reverse=True,
        )
        for it, step in candidates:
            if min_final and it != expected:
                continue
            marker = step / "done.json"
            if not marker.is_file():
                continue
            try:
                done = json.loads(marker.read_text())
                if int(done["step"]) != it:
                    raise ValueError("marker iteration does not match directory")
                rel = Path(done["summary"])
                path = step / rel
                if rel.is_absolute() or not path.resolve().is_relative_to(step.resolve()):
                    raise ValueError("summary path is outside its step directory")
                [raw] = rows(path)
                if int(done["index"]) == 0 or raw.get("measure_only") == "1":
                    continue  # baseline, not an additional SR block
                if int(done["average"]) != 100 or int(raw["averaged_iterations"]) != 100:
                    raise ValueError("not a last-100-update measurement")
                if any(int(raw[k]) != v for k, v in (("Lx", L), ("Ly", L), ("N", L*L))):
                    raise ValueError("inconsistent lattice size")
                if tuple(number(raw[k]) for k in ("jx", "jn", "jp")) != (1, 0, 0):
                    raise ValueError("not the pure PXP point (jx,jn,jp)=(1,0,0)")
                if not math.isclose(float(raw["z"]), z, rel_tol=1e-10):
                    raise ValueError("wrong z")
                if raw["parameterization"].startswith("checkerboard") != checkerboard:
                    raise ValueError("wrong sublattice parameterization")
                values = {n: number(raw.get(n)) for n in FIELDS[4:]}
                if any(values[k] is None for k in OBS):
                    raise ValueError("missing or non-finite observable")
                if not 0 <= values["m_cdw_squared"] <= 1 + 1e-10:
                    raise ValueError("CDW squared outside physical range")
                if any(values[k + "_error"] is not None and values[k + "_error"] < 0 for k in OBS):
                    raise ValueError("negative error bar")
            except (OSError, csv.Error, ValueError, KeyError, TypeError) as err:
                warn(f"{label}, L={L}, step={it}: {err}; skipping")
                continue
            if expected is not None and it != expected:
                warn(f"{label}, L={L}: latest completed step {it}; planned final {expected}")
            result.append(dict(series=label, L=L, iteration=it, source=str(path), **values))
            break
        else:
            warn(f"{label}, L={L}: no eligible completed SR measurement")
    return sorted(result, key=lambda d: d["L"])


def read_convergence(path, label, final_only):
    """Read collect_series.py output; the caller identifies its series."""
    best = {}
    for raw in rows(path):
        try:
            L, it = int(raw["L"]), int(raw["iteration"])
            first = int(raw["start_iteration"])
            added = int(raw["additional_iterations"])
            if (L < 2 or L % 2 or added <= 0 or it != first + added
                    or int(raw["average_steps"]) != 100 or (final_only and added != 2000)):
                continue
            values = {n: number(raw.get(n)) for n in FIELDS[4:]}
            if any(values[n] is None for n in OBS):
                raise ValueError("missing or non-finite observable")
            if not 0 <= values["m_cdw_squared"] <= 1 + 1e-10:
                raise ValueError("CDW squared outside physical range")
            if any(values[k + "_error"] is not None and values[k + "_error"] < 0 for k in OBS):
                raise ValueError("negative error bar")
        except (KeyError, TypeError, ValueError) as err:
            warn(f"{label}, {path}: {err}; skipping row")
            continue
        previous = best.get(L)
        if previous and previous["iteration"] == it:
            raise ValueError(f"{path}: duplicate L={L}, iteration={it}")
        if previous is None or it > previous["iteration"]:
            best[L] = dict(series=label, L=L, iteration=it, source=str(path), **values)
    return [best[L] for L in sorted(best)]


def read_ed(path):
    result = []
    for raw in rows(path):
        L, N = int(raw["L"]), int(raw["N"])
        if L % 2 or N != L*L:
            continue
        # The even-L ED ground state is translation invariant (mean D = 0).
        # S_conn(pi,pi) = <D^2>/N in that case, in density n_i convention.
        result.append(dict(series="ED", L=L, iteration=None, source=str(path),
                           energy_density=float(raw["energy_density"]),
                           longitudinal_magnetization=float(raw["sigma_z"]),
                           m_cdw_squared=4*float(raw["S_pipi_connected"])/N))
    if not result:
        raise ValueError(f"no even-L square ED data in {path}")
    return sorted(result, key=lambda d: d["L"])


def plotted(row, name, rms):
    y, dy = row.get(name), row.get(name + "_error")
    if y is not None and name == "m_cdw_squared" and rms:
        y = math.sqrt(max(0, y))
        dy = dy/(2*y) if dy is not None and y > 0 else None
    return y, dy


def plot(ed, series, output, rms, x_max):
    plt.rcParams.update({
        "font.size": 24, "legend.fontsize": 20, "axes.linewidth": 1.8,
        "lines.linewidth": 3.0, "lines.markersize": 12, "pdf.fonttype": 42,
    })
#    labels = ("Energy\ndensity", "Longitudinal\nmagnetization", "V-score",
#              r"$m_{\mathrm{CDW}}$" if rms else r"$m_{\mathrm{CDW}}^2$")
    labels = ("Energy\ndensity", "Longitudinal\nmagnetization", "V-score",
              "Checkerboard\nmagnetization" if rms else r"$m_{\mathrm{CDW}}^2$")
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.6), sharex=True,
                             gridspec_kw={"hspace": 0.0})
    handles = {}
    for idx, (ax, name, ylabel) in enumerate(zip(axes, OBS, labels)):
        for dataset, label, color, marker, style in [
            (ed, "ED", "black", "s", "--"),
            *((data, spec[0], spec[4], spec[5], "-")
              for spec, data in zip(SERIES, series))
        ]:
            points = sorted((1/r["L"], *plotted(r, name, rms))
                            for r in dataset if r.get(name) is not None)
            if not points:
                continue
            x, y, dy = map(list, zip(*points))
            if any(e is not None for e in dy):
                handle = ax.errorbar(x, y, yerr=[math.nan if e is None else e for e in dy],
                                     marker=marker, linestyle=style, color=color,
                                     mfc="none", mew=3, capsize=4.5, capthick=3, elinewidth=3)
            else:
                handle, = ax.plot(x, y, marker=marker, linestyle=style, color=color,
                                  mfc="none", mew=3)
            handles.setdefault(label, handle)
        ax.set_ylabel(ylabel, fontsize=19, labelpad=10)
        ax.set_xlim(0, x_max)
        ax.margins(y=0.16)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        fmt = ScalarFormatter(useOffset=False, useMathText=True)
        fmt.set_powerlimits((-3, 3))
        ax.yaxis.set_major_formatter(fmt)
        ax.text(.035, .08, f"({chr(97+idx)})", transform=ax.transAxes, fontsize=24,
                bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none"))
        ax.tick_params(direction="in", top=True, right=True, length=4, width=1.2,
                       pad=4, labelsize=22, labelbottom=(idx == 3))
        ax.grid(alpha=.25)
    axes[-1].set_xlabel(r"$1/L$")
    order = [k for k in ("ED", *(item[0] for item in SERIES)) if k in handles]
    fig.subplots_adjust(left=.17, right=.97, bottom=.10, top=.96, hspace=.17)
    fig.align_ylabels(axes)
    ax_energy = axes[0]
    legend = ax_energy.legend([handles[k] for k in order], order, loc="upper center",
                              ncol=len(order), fontsize=18, handlelength=1.35, handletextpad=.5,
                              columnspacing=.75, bbox_to_anchor=(.5, .99),
                              frameon=True, facecolor="white", edgecolor="none",
                              framealpha=1)
    # Reserve only the extra y headroom needed for the in-panel legend.
    fig.canvas.draw()
    legend_bottom = legend.get_window_extent(fig.canvas.get_renderer()).y0
    clear_fraction = (legend_bottom - ax_energy.bbox.y0) / ax_energy.bbox.height - .035
    ymin, ymax = ax_energy.get_ylim()
    if 0 < clear_fraction < 1:
        ax_energy.set_ylim(ymin, ymin + (ymax - ymin) / clear_fraction)
    # Omit ticks too close to a shared border rather than spacing the frames apart.
    for idx, ax in enumerate(axes):
        lo, hi = ax.get_ylim()
#        margin = .095 * (hi - lo)
        margin = .020 * (hi - lo)
        lower = lo + (margin if idx < len(axes) - 1 else 0)
        upper = hi - (margin if idx > 0 else 0)
        ticks = [t for t in ax.get_yticks() if lower <= t <= upper]
        if len(ticks) >= 2:
            ax.set_yticks(ticks)
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--ed-file", type=Path)
    p.add_argument("--z065", type=Path, help="series_out or convergence.csv for z=0.65 1sub")
    p.add_argument("--z220-1sub", type=Path, help="series_out or convergence.csv for z=2.2 1sub")
    p.add_argument("--z220-2sub", type=Path, help="series_out or convergence.csv for z=2.2 2sub")
    p.add_argument("--output-dir", type=Path, default=Path("finite_size_plots_2d/jx1_jn0_jp0_aspect1"))
    p.add_argument("--cdw", choices=("squared", "rms"), default="rms")
    p.add_argument("--final-only", action="store_true", help="skip unfinished sequences, even if intermediate blocks were completed")
    p.add_argument("--x-max", type=float, default=None)
    a = p.parse_args()
    ed = read_ed(a.ed_file or a.root/"2d_ed_python/dat_2d_summary.csv")
    series = []
    for spec, override in zip(SERIES, (a.z065, a.z220_1sub, a.z220_2sub)):
        label, directory, z, checkerboard, *_ = spec
        source = override or a.root/directory
        if source.suffix.lower() == ".csv":
            data = read_convergence(source, label, a.final_only)
        else:
            data = read_vmc(source, label, z, checkerboard, a.final_only)
        series.append(data)
        print(f"{label}: " + (", ".join(f"L={r['L']} @ {r['iteration']}" for r in data) or "no points"))
    if not any(series):
        raise SystemExit("No completed VMC summaries found. No new plot was written.")
    if a.x_max is not None and a.x_max <= 0:
        p.error("--x-max must be positive")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    name = "combined_observables_vs_inverse_sqrtN"
    all_rows = ed + [r for s in series for r in s]
    with (a.output_dir / "plotted_points.csv").open("w", newline="", encoding="utf-8") as fd:
        writer = csv.DictWriter(fd, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    plot(ed, series, a.output_dir/name, a.cdw == "rms",
         a.x_max if a.x_max is not None else 1.1/min(r["L"] for r in all_rows))
    print(f"Saved {a.output_dir/name}.pdf/.png and plotted_points.csv")


if __name__ == "__main__":
    main()
