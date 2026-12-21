"""Generate the README preview from a fictitious observation and the bundled
operability snapshot. No real APTX, target catalog, or observation is used.

Run from the repository: python examples/make_preview.py
The demonstration is not an APT-validated mask.
"""
from pathlib import Path
import io
import sys

import numpy as np
from PIL import Image
from lxml import etree as ET
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import msaplanner as m


def demo():
    rng = np.random.default_rng(31)
    operability = m.load_operability()
    centers = []
    shift = -40
    for quadrant in range(1, 5):
        selected = []
        while len(selected) < 17:
            d, s = int(rng.integers(55, 346)), int(rng.integers(8, 164))
            if any(abs(s - old[2]) < 5 for old in selected):
                continue
            if any(operability.status((quadrant, d + dd, s + ds))
                   for dd in (0, shift) for ds in (-1, 0, 1)):
                continue
            selected.append((quadrant, d, s))
        centers.extend(selected)
    # Give the preview source a visible detector gap in both configurations.
    model = m.WavelengthModel(mode="extended")
    i = next(i for i, (q, d, s) in enumerate(centers)
             if all(model.coverage("G235M_F170LP", (q, d + dd, s)).gap
                    for dd in (0, shift)))
    centers[0], centers[i] = centers[i], centers[0]

    root = ET.Element("Catalog")
    ET.SubElement(root, "Name").text = "Synthetic preview catalog"
    rows = ["ID,RA,DEC,Weight,Reference,NRS_F140X"]
    for i, sh in enumerate(centers):
        x, y = m.mask_xy(*sh)
        rows.append(f"{1001+i},{150-x/3600:.12f},{y/3600:.12f},1000,false,21.0")
    ET.SubElement(root, "CatalogAsCsv").text = "\n".join(rows) + "\n"
    cat = m.Catalog.load(root)
    configs = {}
    for name, dd in (("c1", 0), ("c2", shift)):
        groups = [tuple((q, d+dd, s+ds) for ds in (-1, 0, 1))
                  for q, d, s in centers]
        commanded = {sh for group in groups for sh in group}
        point = (150 - dd*m.PITCH_D/3600, 0)
        configs[name] = m.Config(name, commanded, groups, set(cat.rows),
                                 set(), [point], [], None)
    obs = m.Obs("1", "Synthetic example", "demo", cat, 0., "NONE",
                "", "", configs, "G235M_F170LP")
    return obs, operability, model


def render(fig):
    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    obs, operability, model = demo()
    fig = Figure(figsize=(8.6, 8.0), dpi=150, facecolor="white")
    ax = m.mask_overview(fig, obs, obs.configs["c1"],
                         m.OverlayOptions(operability))
    # Give the exported legend generous space and improve README-scale text.
    ax.set_title("MSA mask · synthetic example · G235M/F170LP", fontsize=13)
    legend = ax.get_legend()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2,
              handles=legend.legend_handles,
              labels=[text.get_text() for text in legend.get_texts()],
              fontsize=9, frameon=False)
    selected = m.source_shutter(obs, obs.configs["c1"], "1001").shutter
    x, y = m.mask_xy(*selected)
    ax.scatter(x, y, s=82, facecolors="none", edgecolors="#305f9b",
               linewidths=1.3, zorder=9)
    ax.annotate("1001", (x,y), xytext=(6,7), textcoords="offset points",
                fontsize=8, color="#244f7d", zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    fig.texts[1].set_text("Synthetic example: 204 commanded shutters; 68 saved slitlet centres. "
                          "Fixed apertures: nominal SIAF registration.")
    for text in fig.texts:
        text.set_fontsize(7)
    mask = render(fig)

    rows = m.source_coverage(obs, "1001", model)
    assert all(row.prediction and row.prediction.gap for row in rows)
    fig = Figure(figsize=(8.6, 4.0), dpi=150, facecolor="white")
    ax = m.coverage_plot(fig, obs, "1001", rows, model)
    ax.set_title("Source 1001 · predicted wavelength coverage\n"
                 "G235M/F170LP · extended range", loc="left", fontsize=12)
    fig.subplots_adjust(bottom=.32)
    legend = ax.get_legend()
    ax.legend(handles=legend.legend_handles,
              labels=[text.get_text() for text in legend.get_texts()],
              loc="upper center", bbox_to_anchor=(.5, -.21), ncol=3,
              fontsize=8, frameon=False)
    fig.texts[0].set_position((.025, .025))
    coverage = render(fig)

    combined = Image.new("RGB", (mask.width, mask.height + coverage.height),
                         "white")
    combined.paste(mask, (0, 0))
    combined.paste(coverage, (0, mask.height))
    combined.save(ROOT / "examples" / "preview.png", optimize=True)


if __name__ == "__main__":
    main()
