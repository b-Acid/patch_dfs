"""What did each selector actually learn? Position statistics of the k=10 selections on the
Imagenette test set, computed from the saved selections only (no model, no GPU).

    python3 scripts/figures/selection_stats.py   ->  results/selection_stats.json

For each method: the first pick (k=1) and its frequency, the effective number of distinct
positions used at k=10 (1 / sum p_j^2 of the normalised marginal; a fixed mask of 10 positions
gives 10, uniform random gives ~196), the union of positions ever selected, the fraction of picks
on the outermost ring, and the mean pairwise grid distance between picked patches (random ~7.3).
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
N = 196


def kept_to_masks(arr):
    return np.stack([np.bincount(v.astype(int), minlength=N) for v in arr]).astype(float)


def load(rel, key):
    return np.load(os.path.join(RES, rel))[key].astype(float)


METHODS = {
    "zeroed": ("dime/imagenette/seed0/test_masks.npz", "mask_budget10", "mask_budget1"),
    "tokdrop": ("dime/imagenette_token/seed0/test_masks.npz", "mask_budget10", "mask_budget1"),
    "onepass_g2": ("sparse/imagenette_onepass_g2/seed0/test_kept.npz", "kept_10", "kept_1"),
    "onepass_g4": ("sparse/imagenette_onepass_g4/seed0/test_kept.npz", "kept_10", "kept_1"),
}


def freq(m):
    """Fraction of images that select each cell."""
    return (m > 0).sum(0) / len(m)


def neff(m):
    q = freq(m)
    q = q / q.sum()
    return float(1.0 / np.sum(q ** 2))


def describe(m):
    rows, cols = np.divmod(np.arange(N), 14)
    border = np.zeros(N, bool)
    border[rows == 0] = border[rows == 13] = border[cols == 0] = border[cols == 13] = True
    spreads = []
    for mi in m:
        sel = np.flatnonzero(mi)
        if len(sel) < 2:
            continue
        r, c = rows[sel], cols[sel]
        d = np.sqrt((r[:, None] - r[None]) ** 2 + (c[:, None] - c[None]) ** 2)
        iu = np.triu_indices(len(sel), 1)
        spreads.append(d[iu].mean())
    return {
        "n_images": len(m),
        "k_mean": float(m.sum(1).mean()),
        "neff_positions": round(neff(m), 1),
        "union_positions": int((m.sum(0) > 0).sum()),
        "border_frac": round(float(m[:, border].sum() / m.sum()), 3),
        "spread": round(float(np.mean(spreads)), 2),
        "marginal": freq(m).round(5).tolist(),  # fraction of images selecting each cell
    }


def stepwise(rel, steps=(1, 2, 3, 4, 5)):
    """Per-step concentration of the serial loop: step t = mask_budget_t minus mask_budget_{t-1}."""
    d = np.load(os.path.join(RES, rel))
    out = {}
    prev = np.zeros_like(d["mask_budget1"].astype(float))
    for t in steps:
        m = d[f"mask_budget{t}"].astype(float)
        step = m - prev
        prev = m
        pos = step.argmax(1)
        freq = np.bincount(pos, minlength=N) / len(pos)
        top = int(freq.argmax())
        q = freq / freq.sum()
        out[str(t)] = {
            "top_pos": top, "top_row": top // 14, "top_col": top % 14,
            "top_freq": round(float(freq[top]), 3),
            "neff": round(float(1.0 / np.sum(q ** 2)), 1),
            "used": int((freq > 0).sum()),
        }
    return out


def cluster(rel):
    """Where steps 2-10 land: fraction in the central 6x6 and mean distance from grid centre."""
    d = np.load(os.path.join(RES, rel))
    m10 = d["mask_budget10"].astype(float)
    m1 = d["mask_budget1"].astype(float)
    rows, cols = np.divmod(np.arange(N), 14)
    img, pos = np.nonzero(m10)
    img1, pos1 = np.nonzero(m1)
    first = set(zip(img1.tolist(), pos1.tolist()))
    keep = np.array([(i, p) not in first for i, p in zip(img.tolist(), pos.tolist())])
    r, c = rows[pos[keep]], cols[pos[keep]]
    central = (r >= 4) & (r <= 9) & (c >= 4) & (c <= 9)
    return {
        "steps2_10_central6x6_frac": round(float(central.mean()), 3),
        "steps2_10_dist_center": round(float(np.sqrt((r - 6.5) ** 2 + (c - 6.5) ** 2).mean()), 2),
    }


def mask_concentration(rel):
    m = np.load(os.path.join(RES, rel))["mask_budget10"]
    flat = m.reshape(len(m), -1)
    uniq, counts = np.unique(flat, axis=0, return_counts=True)
    return {"most_common_mask_images": int(counts.max()), "distinct_masks": len(uniq),
            "n_images": len(m)}


def first_pick(m1):
    pos = m1.argmax(1)
    vals, cnt = np.unique(pos, return_counts=True)
    i = cnt.argmax()
    p = int(vals[i])
    return {"pos": p, "row": p // 14, "col": p % 14, "freq": round(float(cnt[i] / len(pos)), 4)}


def main():
    out = {"dataset": "imagenette test (3925)", "k": 10, "methods": {}}
    for name, (rel, k10, k1) in METHODS.items():
        m10 = load(rel, k10)
        if k10.startswith("kept"):
            m10 = kept_to_masks(m10)
        d = describe(m10)
        m1 = load(rel, k1)
        d["first_pick"] = first_pick(kept_to_masks(m1) if k1.startswith("kept") else m1)
        if not k10.startswith("kept"):
            d["stepwise"] = stepwise(rel)
            d["cluster"] = cluster(rel)
            if name == "zeroed":
                d["mask_concentration"] = mask_concentration(rel)
        out["methods"][name] = d
    rng = np.random.default_rng(0)
    n = out["methods"]["zeroed"]["n_images"]
    rnd = np.stack([np.isin(np.arange(N), rng.choice(N, 10, replace=False)).astype(float) for _ in range(n)])
    out["random_k10"] = describe(rnd)
    out["fixed_mask_of_10"] = {"neff_positions": 10.0}
    path = os.path.join(RES, "selection_stats.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for name, d in out["methods"].items():
        fp = d["first_pick"]
        print(f"{name:12s} first=({fp['row']},{fp['col']}) x{fp['freq']:.0%}  neff={d['neff_positions']:6.1f}  "
              f"union={d['union_positions']:3d}  border={d['border_frac']:.3f}  spread={d['spread']:.2f}")
    print(f"random       neff={out['random_k10']['neff_positions']:.1f}  border={out['random_k10']['border_frac']:.3f}  spread={out['random_k10']['spread']:.2f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
