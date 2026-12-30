"""Historical prediction comparisons and nested evaluation-size sensitivity."""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import hashlib
import math
import json
import numpy as np
from .design import CFG, S as LOCKED_SITES, M as MODALITIES, PKEY, sample_indices
from .calibration import reference
from .normative import partial_pooling_posterior, unpooled_affine
from .scores import (gaussian_crps, gaussian_nlpd, gaussian_pit, pit_rms_deviation,
                     exact_sign_flip_pvalue, bootstrap_mean_ci, holm_adjust)

METHODS = ("M0_strict_loso", "M1_unpooled_affine", "M2_partial_pooling_affine")
GATES = ("fixed_original", "adaptive_bonferroni", "adaptive_joint_mc")
VALIDATION_SITES = LOCKED_SITES


def _hash_obj(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _stable_uint32(content_key: str) -> int:
    return int(hashlib.sha256(content_key.encode()).hexdigest()[:8], 16)


def _seed_entropy(cfg: dict[str, Any], content_key: str, stream_code: int) -> list[int]:
    return [int(cfg["randomness"]["base_seed"]), int(stream_code), _stable_uint32(content_key)]


def _stable_rng(cfg: dict[str, Any], content_key: str, stream_code: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(_seed_entropy(cfg, content_key, stream_code)))


def _fixed_spec(cfg: dict[str, Any], n: int) -> dict[str, Any]:
    fixed = cfg["gates"]["fixed_original"]
    k_min = int(math.ceil(float(fixed["coverage_min"]) * n - 1e-12))
    k_max = int(math.floor(float(fixed["coverage_max"]) * n + 1e-12))
    spec = {
        "n": n,
        "gate_method": "fixed_original",
        "mean_abs_max": float(fixed["mean_abs_max"]),
        "sd_min": float(fixed["sd_min"]),
        "sd_max": float(fixed["sd_max"]),
        "coverage_min": float(fixed["coverage_min"]),
        "coverage_max": float(fixed["coverage_max"]),
        "coverage_k_min": k_min,
        "coverage_k_max": k_max,
        "component_tail_alpha": "not_applicable",
    }
    return spec


def _spec_hash(spec: dict[str, Any]) -> str:
    return _hash_obj(spec)


def _gate_components(q: np.ndarray, spec: dict[str, Any]) -> dict[str, np.ndarray]:
    values = np.asarray(q, float)
    n = int(spec["n"])
    if values.ndim != 2 or values.shape[0] != n or values.shape[1] <= 0:
        raise RuntimeError("q array violates gate dimension contract")
    if not np.isfinite(values).all():
        raise RuntimeError("q array contains a non-finite value")
    means = np.mean(values, axis=0)
    sds = np.std(values, axis=0, ddof=1)
    counts = np.sum(np.abs(values) <= 1.96, axis=0).astype(int)
    mean_pass = np.abs(means) <= float(spec["mean_abs_max"])
    sd_pass = (sds >= float(spec["sd_min"])) & (sds <= float(spec["sd_max"]))
    coverage_pass = (counts >= int(spec["coverage_k_min"])) & (counts <= int(spec["coverage_k_max"]))
    return {
        "mean_pass": mean_pass,
        "sd_pass": sd_pass,
        "coverage_pass": coverage_pass,
        "pass": mean_pass & sd_pass & coverage_pass,
        "mean": means,
        "sd": sds,
        "coverage_k": counts,
    }


def _fixed_violation(cfg: dict[str, Any], components: dict[str, np.ndarray], n_test: int) -> float:
    fixed = cfg["gates"]["fixed_original"]
    means, sds, counts = components["mean"], components["sd"], components["coverage_k"]
    n = int(n_test)
    if n < 2:
        raise RuntimeError("fixed violation requires at least two test observations")
    coverage = counts / float(n)
    return float(np.mean(
        np.maximum(np.abs(means) - float(fixed["mean_abs_max"]), 0.0) / float(fixed["violation_mean_denominator"])
        + np.maximum.reduce((
            float(fixed["sd_min"]) - sds,
            sds - float(fixed["sd_max"]),
            np.zeros_like(sds),
        )) / float(fixed["violation_sd_denominator"])
        + np.maximum.reduce((
            float(fixed["coverage_min"]) - coverage,
            coverage - float(fixed["coverage_max"]),
            np.zeros_like(coverage),
        )) / float(fixed["violation_coverage_denominator"])
    ))


def _metric_row(
    cfg: dict[str, Any], q: np.ndarray, spec: dict[str, Any], site: str, modality: str,
    repeat: int, method: str, budget: int, threshold_hash: str,
) -> dict[str, Any]:
    components = _gate_components(q, spec)
    gate = spec["gate_method"]
    violation: Any = ""
    if gate == "fixed_original":
        violation = _fixed_violation(cfg, components, int(spec["n"]))
    return {
        "site": site,
        "modality": modality,
        "repeat": repeat,
        "budget": budget,
        "method": method,
        "gate_method": gate,
        "gate_id": gate,
        "n_test": int(spec["n"]),
        "regions_estimable": int(q.shape[1]),
        "mean_component_pass_fraction": float(np.mean(components["mean_pass"])),
        "sd_component_pass_fraction": float(np.mean(components["sd_pass"])),
        "coverage_component_pass_fraction": float(np.mean(components["coverage_pass"])),
        "whole_brain_pass_fraction": float(np.mean(components["pass"])),
        "whole_brain_mean_violation_score": violation,
        "threshold_hash": threshold_hash if gate != "fixed_original" else _spec_hash(spec),
        "threshold_row_key": f"{gate}|n={int(spec['n'])}",
        "coverage_k_min": int(spec["coverage_k_min"]),
        "coverage_k_max": int(spec["coverage_k_max"]),
        "gate_definition_version": "ideal_reference" if gate != "fixed_original" else "fixed_original",
        "status": "estimable",
    }


def _quantiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise RuntimeError("non-finite or empty aggregation group")
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "q025": float(np.quantile(arr, 0.025)),
        "q05": float(np.quantile(arr, 0.05)),
        "q50": float(np.quantile(arr, 0.50)),
        "q95": float(np.quantile(arr, 0.95)),
        "q975": float(np.quantile(arr, 0.975)),
    }


def _summarize_rows(rows: list[dict[str, str]], group_keys: tuple[str, ...], include_n: bool = False) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    metrics = ("mean_component_pass_fraction", "sd_component_pass_fraction", "coverage_component_pass_fraction", "whole_brain_pass_fraction")
    output: list[dict[str, Any]] = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        if len(values) != 200:
            raise RuntimeError(f"aggregation group has {len(values)} rather than 200 repeats: {key}")
        row: dict[str, Any] = {name: value for name, value in zip(group_keys, key)}
        row["repeats"] = 200
        row["n_test"] = int(values[0]["n_test"])
        row["regions_estimable"] = int(values[0]["regions_estimable"])
        row["gate_method"] = values[0]["gate_method"]
        row["gate_id"] = values[0]["gate_id"]
        row["threshold_hash"] = values[0]["threshold_hash"]
        row["threshold_row_key"] = values[0]["threshold_row_key"]
        row["coverage_k_min"] = int(values[0]["coverage_k_min"])
        row["coverage_k_max"] = int(values[0]["coverage_k_max"])
        row["gate_definition_version"] = values[0]["gate_definition_version"]
        for metric in metrics:
            stats = _quantiles([float(value[metric]) for value in values])
            prefix = metric.replace("_component_pass_fraction", "").replace("whole_brain_pass_fraction", "whole_brain")
            for suffix, stat in stats.items():
                row[f"{prefix}_repeat_{suffix}"] = stat
        violations = [value["whole_brain_mean_violation_score"] for value in values if value["whole_brain_mean_violation_score"] not in {"", None}]
        row["whole_brain_mean_violation_score"] = float(np.mean([float(value) for value in violations])) if violations else ""
        output.append(row)
    return output


def _bootstrap_ci(values: np.ndarray, label: str, replicates: int) -> tuple[float, float]:
    seed = int(_stable_uint32(f"site_bootstrap|{label}"))
    rng = np.random.default_rng(np.random.SeedSequence([20260911, 4401, seed]))
    sampled = values[rng.integers(0, len(values), size=(replicates, len(values)))]
    means = sampled.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _locked_contrasts(site_summary: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    lookup = {(row["site"], row["modality"], int(row["budget"]), row["method"], row["gate_method"]): row for row in site_summary}
    metrics = (
        "mean_repeat_mean", "sd_repeat_mean", "coverage_repeat_mean", "whole_brain_repeat_mean",
    )
    metric_labels = {
        "mean_repeat_mean": "mean_component_pass_fraction",
        "sd_repeat_mean": "sd_component_pass_fraction",
        "coverage_repeat_mean": "coverage_component_pass_fraction",
        "whole_brain_repeat_mean": "whole_brain_pass_fraction",
    }
    pairs = (("fixed_original", "adaptive_bonferroni"), ("fixed_original", "adaptive_joint_mc"), ("adaptive_bonferroni", "adaptive_joint_mc"))
    output: list[dict[str, Any]] = []
    for modality in MODALITIES:
        for budget in (5, 10):
            for method in METHODS:
                for gate_a, gate_b in pairs:
                    for summary_metric in metrics:
                        values = np.asarray([
                            float(lookup[(site, modality, budget, method, gate_b)][summary_metric])
                            - float(lookup[(site, modality, budget, method, gate_a)][summary_metric])
                            for site in LOCKED_SITES
                        ])
                        low, high = _bootstrap_ci(values, f"locked|{modality}|{budget}|{method}|{gate_a}|{gate_b}|{summary_metric}", int(cfg["bootstrap"]["site_cluster_replicates"]))
                        output.append({
                            "modality": modality,
                            "budget": budget,
                            "method": method,
                            "gate_a": gate_a,
                            "gate_b": gate_b,
                            "contrast": f"{gate_b}_minus_{gate_a}",
                            "metric": metric_labels[summary_metric],
                            "sites": 8,
                            "site_mean_difference": float(np.mean(values)),
                            "site_min_difference": float(np.min(values)),
                            "site_max_difference": float(np.max(values)),
                            "bootstrap_ci_low": low,
                            "bootstrap_ci_high": high,
                            "direction_positive_sites": int(np.sum(values > 0)),
                            "direction_negative_sites": int(np.sum(values < 0)),
                            "direction_zero_sites": int(np.sum(values == 0)),
                            **{f"difference_{site}": float(value) for site, value in zip(LOCKED_SITES, values)},
                        })
    return output


def _ladder_site_summary(ladder_rows: list[dict[str, str]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _summarize_rows(ladder_rows, ("site", "modality", "n_test", "method", "gate_method"))
    lookup = {(row["site"], row["modality"], int(row["n_test"]), row["gate_method"]): row for row in rows}
    for row in rows:
        n = int(row["n_test"])
        if n == 10:
            row["paired_repeat_difference_vs_n10"] = ""
        else:
            base = lookup[(row["site"], row["modality"], 10, row["gate_method"])]
            row["paired_repeat_difference_vs_n10"] = float(row["whole_brain_repeat_mean"] - base["whole_brain_repeat_mean"])
        row["natural_feasible_site_count_for_n"] = int(sum(int(cfg["expected_hc_n"][site]) >= n for site in LOCKED_SITES))
    return rows


def _ladder_inference(site_summary: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    lookup = {(row["site"], row["modality"], int(row["n_test"]), row["gate_method"]): row for row in site_summary}
    layers = [
        ("primary_all_8_common_n10_vs_n20", list(LOCKED_SITES), 10, 20),
        ("restrictive_common_4_n10_n20", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 10, 20),
        ("restrictive_common_4_n10_n30", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 10, 30),
        ("restrictive_common_4_n10_n50", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 10, 50),
        ("restrictive_common_4_n20_n30", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 20, 30),
        ("restrictive_common_4_n20_n50", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 20, 50),
        ("restrictive_common_4_n30_n50", [s for s in LOCKED_SITES if cfg["expected_hc_n"][s] >= 50], 30, 50),
    ]
    metrics = {
        "mean_component_pass_fraction": "mean_repeat_mean",
        "sd_component_pass_fraction": "sd_repeat_mean",
        "coverage_component_pass_fraction": "coverage_repeat_mean",
        "whole_brain_pass_fraction": "whole_brain_repeat_mean",
    }
    output: list[dict[str, Any]] = []
    for layer, sites, n_a, n_b in layers:
        for modality in MODALITIES:
            for gate in GATES:
                for metric, summary_field in metrics.items():
                    values = np.asarray([
                        float(lookup[(site, modality, n_b, gate)][summary_field]) - float(lookup[(site, modality, n_a, gate)][summary_field])
                        for site in sites
                    ])
                    low, high = _bootstrap_ci(values, f"ladder|{layer}|{modality}|{gate}|{metric}", int(cfg["bootstrap"]["site_cluster_replicates"]))
                    output.append({
                        "layer": layer, "modality": modality, "gate_method": gate,
                        "n_a": n_a, "n_b": n_b, "metric": metric, "sites": len(sites),
                        "site_mean_difference_n_b_minus_n_a": float(np.mean(values)),
                        "site_min_difference": float(np.min(values)), "site_max_difference": float(np.max(values)),
                        "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                        "direction_positive_sites": int(np.sum(values > 0)),
                        "direction_negative_sites": int(np.sum(values < 0)),
                        "direction_zero_sites": int(np.sum(values == 0)),
                        **{f"difference_{site}": float(value) for site, value in zip(sites, values)},
                    })
    return output


def comparisons(site_rows):
    """Compute the eight primary M2 vs M1 comparisons as one Holm family."""
    lookup = {(r["site"], r["modality"], r["budget"], r["method"]): r for r in site_rows}
    comparisons = []
    for family, candidate, baseline in (
        ("primary", "M2_partial_pooling_affine", "M1_unpooled_affine"),
        ("secondary", "M2_partial_pooling_affine", "M0_strict_loso"),
    ):
        for modality in MODALITIES:
            for budget in (5, 10):
                for endpoint in ("nlpd", "crps"):
                    differences = np.asarray([
                        lookup[(site, modality, budget, candidate)][endpoint]
                        - lookup[(site, modality, budget, baseline)][endpoint]
                        for site in VALIDATION_SITES
                    ])
                    label = f"{family}|{candidate}|{baseline}|{modality}|{budget}|{endpoint}"
                    low, high = bootstrap_mean_ci(differences, label, CFG["bootstrap"])
                    comparisons.append({
                        "family": family, "candidate": candidate, "baseline": baseline,
                        "contrast": "M2_minus_M1" if family == "primary" else "M2_minus_M0",
                        "modality": modality, "budget": budget, "endpoint": endpoint, "sites": 8,
                        "mean_paired_difference": float(np.mean(differences)),
                        "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                        "exact_sign_flip_p": exact_sign_flip_pvalue(differences),
                        "holm_p_primary_family_8": "", "direction_favoring_m2": "negative",
                        **{f"difference_{site}": float(value) for site, value in zip(VALIDATION_SITES, differences)},
                    })
    primary_indices = [i for i, row in enumerate(comparisons) if row["family"] == "primary"]
    adjusted = holm_adjust([comparisons[i]["exact_sign_flip_p"] for i in primary_indices])
    for i, value in zip(primary_indices, adjusted):
        comparisons[i]["holm_p_primary_family_8"] = value
    return comparisons


def gate_rows(cfg, q, site, modality, repeat, method, budget):
    n = len(q)
    for spec in [_fixed_spec(cfg, n)] + [dict(g, gate_method=g["method"]) for g in reference(n)]:
        yield _metric_row(cfg, q, spec, site, modality, repeat, method, budget, _spec_hash(spec))


def historical(fitted):
    """Keep source row order for both historical protocols, before decision sorting."""
    cfg = dict(CFG["bridge"])
    sizes = {s: int(np.sum(fitted[MODALITIES[0]]["site"] == s)) for s in LOCKED_SITES}
    cfg["expected_hc_n"] = sizes
    if min(sizes.values()) < 20 or sum(n >= 50 for n in sizes.values()) != 4:
        raise ValueError("historical ladder requires eight eligible sites and four common sites")
    locked, ladder, proper = [], [], []
    groups = defaultdict(list)
    for modality in MODALITIES:
        src = fitted[modality]
        mask = src["estimable"].astype(bool)
        pri = {k: src[k][mask] for k in PKEY}
        for site in LOCKED_SITES:
            raw = src["raw_z"][src["site"] == site][:, mask]
            for repeat in range(CFG["repeats"]):
                test, adapt = sample_indices(site, repeat, len(raw), 10)
                y = raw[test]
                for budget in (5, 10):
                    x = raw[adapt[:budget]]
                    post = partial_pooling_posterior(x, pri)
                    params = [(np.zeros(mask.sum()), np.ones(mask.sum())), unpooled_affine(x),
                              (post.location, np.exp(post.log_scale))]
                    for method, (mu, sd) in zip(METHODS, params):
                        q = (y - mu) / sd
                        locked.extend(gate_rows(cfg, q, site, modality, repeat, method, budget))
                        pit = gaussian_pit(y, mu, sd)
                        groups[site, modality, budget, method].append([
                            gaussian_nlpd(y, mu, sd).mean(), gaussian_crps(y, mu, sd).mean(),
                            pit_rms_deviation(pit), pit.mean(), pit.var()])
                ladder_cfg = cfg["m0_n_ladder"]
                key = ladder_cfg["permutation_key"].format(site=site, repeat=repeat)
                order = _stable_rng(cfg, key, ladder_cfg["stream_code"]).permutation(len(raw))
                for n in ladder_cfg["sample_sizes"]:
                    if len(raw) >= n:
                        ladder.extend(gate_rows(cfg, raw[order[:n]], site, modality, repeat, METHODS[0], 0))
    for (s, m, b, method), values in sorted(groups.items()):
        fields = ["nlpd", "crps", "pit_rms_deviation", "pit_mean", "pit_variance"]
        proper.append(dict(site=s, modality=m, budget=b, method=method, repeats=len(values),
                           **dict(zip(fields, np.mean(values, axis=0)))))
    sites = _summarize_rows(locked, ("site", "modality", "budget", "method", "gate_method"))
    sizes = _ladder_site_summary(ladder, cfg)
    return dict(proper_sites=proper, proper_comparisons=comparisons(proper),
                gate_sites=sites, gate_contrasts=_locked_contrasts(sites, cfg),
                ladder_sites=sizes, ladder_contrasts=_ladder_inference(sizes, cfg))
