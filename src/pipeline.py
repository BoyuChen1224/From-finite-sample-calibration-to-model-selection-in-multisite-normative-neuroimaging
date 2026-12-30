"""In-memory analysis from paired healthy-control parcel arrays to site summaries."""
from collections import defaultdict
from pathlib import Path
import numpy as np

from . import inference, refit
from .design import ALL_SITES, CFG, DEVELOPMENT, M, PKEY, S, check, layouts, near
from .normative import concatenate, fit_source
from .selection import evaluate, select

FIELDS = ("subject_hash", "site", "age", "sex", "education", "mean_fd",
          "tr", "timepoints", "thickness", "falff")


def load_controls(path):
    """Require one aligned control-only archive and a joint QC population."""
    with np.load(Path(path), allow_pickle=False) as archive:
        check(set(archive.files) == set(FIELDS), "expected exactly the documented HC arrays")
        data = {k: archive[k] for k in FIELDS}
    keys = data["subject_hash"]
    n = len(keys)
    check(keys.dtype.kind == "U" and len(np.unique(keys)) == n and np.all(keys != ""),
          "unique nonempty local string keys required")
    for k in FIELDS:
        x = data[k]
        expected = (n, 360) if k in ("thickness", "falff") else (n,)
        check(x.shape == expected, "invalid shape for " + k)
        if k not in ("site", "subject_hash"):
            check(x.dtype.kind in "fiu" and np.isfinite(x).all(), "invalid values for " + k)
    check(set(data["site"]) == set(ALL_SITES), "site assignment mismatch")
    check(np.isin(data["sex"], [1, 2]).all() and (data["tr"] > 0).all()
          and (data["timepoints"] >= 100).all() and (data["mean_fd"] <= 0.2).all(),
          "check covariates or motion QC")
    sizes = [np.count_nonzero(data["site"] == s) for s in S]
    check(n == 1291 and sum(sizes) == 582 and min(sizes) >= 20
          and sum(min(x // 2, x - 15) for x in sizes) == 284,
          "study cohort or split totals differ")
    return data


def fit(data, development_target=None):
    """Train on source sites, optionally holding out a single development site."""
    def join(sites):
        return concatenate({k: v[data["site"] == s] for k, v in data.items()} for s in sites)

    if development_target is not None:
        check(development_target in DEVELOPMENT, "invalid development target")
    source = join([s for s in DEVELOPMENT if s != development_target])
    target = join(S if development_target is None else [development_target])
    out = {m: fit_source(source, target, m) for m in M}
    if development_target is None and data["thickness"].shape[1] == 360:
        for i, m in enumerate(M):
            check(np.flatnonzero(~out[m]["estimable"].astype(bool)).tolist() ==
                  ([] if i == 0 else [119]), "unexpected estimability mask")
    return out


def site_inputs(fitted, site):
    """Pair modalities using a common, sorted local key vector."""
    inputs = []
    keys = None
    for m in M:
        src = fitted[m]
        ix = np.flatnonzero(src["site"] == site)
        ids = src["subject_hash"][ix].astype(str)
        perm = np.argsort(ids)
        if keys is None:
            keys = ids[perm]
            check(len(set(keys)) == len(keys), "duplicate keys")
        check(np.array_equal(ids[perm], keys), "modality pairing changed")
        mask = src["estimable"].astype(bool)
        x = src["raw_z"][ix[perm]][:, mask]
        pri = np.stack([src[k][mask] for k in PKEY])
        check(np.isfinite(x).all() and np.isfinite(pri).all() and
              (pri[[1, 3]] >= 0).all(), "invalid source estimates")
        inputs.append((x, pri))
    return keys, inputs


def lock(inputs, pool, hold, roles, with_refit=True):
    """Only the pool enters the selection and refitting functions."""
    check(not np.intersect1d(pool, hold).size and len(set(pool)) == len(pool)
          and len(set(hold)) == len(hold), "outer overlap")
    blocks = []
    for x, pri in inputs:
        local = x[pool]
        z = select(local, pri, roles)
        z["choice"].setflags(write=False)
        if len(pool) == 15:
            near(z["par"][:, 4:], z["par"][0, 4:], "M2(15) drift")
        f = refit.refit(local, roles, z["choice"]) if with_refit else None
        blocks.append((z, f))
    return blocks


def assess(inputs, hold, blocks):
    """Apply fixed parameters and choices to the paired held-out rows."""
    both, extended = [], []
    for (x, _), (z, f) in zip(inputs, blocks):
        h = x[hold]
        row = evaluate(h, z["par"], z["choice"])
        near(row["crps"][:, 0], row["crps"][0, 0], "M0 drift")
        near(row["crps"][:, 4] - row["crps"][:, 5], row["individual_diff"].mean(1))
        if f is not None:
            extended.append(refit.score(h, f, row, z["choice"]))
        both.append({**row, **{k: z[k] for k in ("choice", "judge", "counts", "diag")}})
    return {k: np.stack([b[k] for b in both]) for k in both[0]}, extended


def decisions(fitted, exhaustive=False):
    """Lock all main decisions before any holdout evaluation. Export aggregate rows only."""
    pending, design = {}, {}
    tab = defaultdict(list)
    losses, choices = [], []
    for site in S:
        ids, inputs = site_inputs(fitted, site)
        _, pool, hold, idx = next(layouts(ids, site))
        design[site] = (len(pool), len(hold))
        pending[site] = (inputs, hold, lock(inputs, pool, hold, idx))
        tab["design"].append(dict(site=site, pool=len(pool), holdout=len(hold), repeats=len(idx)))
    for site in S:
        inputs, hold, blocks = pending.pop(site)
        widths = [x.shape[1] for x, _ in inputs]
        z, extra = assess(inputs, hold, blocks)
        inference.calc(tab, site, "main", z, widths, len(hold))
        losses.append(np.stack(extra))
        choices.append(z["choice"])
        if exhaustive and design[site][0] == 15:
            ids, _ = site_inputs(fitted, site)
            _, pool, h, idx = next(row for row in layouts(ids, site) if row[0] == "exact")
            check(np.array_equal(h, hold), "exhaustive holdout changed")
            ex, _ = assess(inputs, h, lock(inputs, pool, h, idx, False))
            inference.calc(tab, site, "exact", ex, widths, len(h))
    out = inference.summarize(tab)
    if not exhaustive or not any(r["layout"] == "exact" for r in out["site_effects"]):
        out.pop("exhaustive_replacement", None)
    extended = refit.build(np.stack(losses), np.stack(choices), design)
    out.update({"refit_" + name: rows for name, rows in extended.items()})
    return out


def development(data, template=False):
    """Optional source-site sensitivity or full-width residual template."""
    tab = defaultdict(list)
    residuals = {m: [] for m in M}
    for site in DEVELOPMENT:
        if not template and np.sum(data["site"] == site) < 27:
            continue
        fitted = fit(data, site)
        if template:
            for m in M:
                residuals[m].append(fitted[m]["raw_z"])
            continue
        ids, inputs = site_inputs(fitted, site)
        archives = [{}, {}]
        for label, pool, h, idx in layouts(ids, site):
            z, _ = assess(inputs, h, lock(inputs, pool, h, idx, False))
            for i in range(2):
                for k in ("choice", "crps"):
                    archives[i][label + "_" + k] = z[k][i]
        inference.development_summary(tab, site, archives)
    if template:
        from .calibration import empirical_template
        return empirical_template(*(np.concatenate(residuals[m]) for m in M))
    return dict(tab)
