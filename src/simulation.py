"""Gate sensitivity with paired samples and independent ideal validation."""
from __future__ import annotations
import json
import math
from typing import Any
import numpy as np
from .calibration import (
    analytical_gate, audit_correlation_matrix, cfg_base_seed, clopper_pearson,
    dependence_correlations, exact_gate_component_alphas, expand_arithmetic_grid,
    fixed_gate_specs, fixed_original_gate, fraction_summary, gate_pass_arrays,
    inherited_correlations, joint_mc_candidate_gate, latent_chunk, mc_se,
    population_gate_status, rng_for, scenario_values, seed_descriptor, summary_statistics,
    reference, settings,
)

def _chunks(total: int, chunk: int):
    offset = 0
    while offset < total:
        size = min(int(chunk), total - offset)
        yield offset, size
        offset += size


def _failure_summary(successes: int, total: int) -> dict[str, float]:
    failure_count = int(total - successes)
    failure = failure_count / float(total)
    low, high = clopper_pearson(failure_count, total)
    return {"failure": float(failure), "failure_count": failure_count,
            "failure_mc_se": mc_se(failure, total), "failure_ci_low": low, "failure_ci_high": high}


def _gate_payload(
    cfg: dict[str, Any], n: int, regions: int, correlation: dict[str, Any], scenario: dict[str, Any],
    gate: dict[str, Any], component_counts: np.ndarray, joint_count: int, fractions: np.ndarray,
    total_region_replicates: int, sample_batch_key: str, analysis: str,
    correlation_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    component_probabilities = component_counts.astype(float) / float(total_region_replicates)
    region_probability = float(joint_count / float(total_region_replicates))
    ci_low, ci_high = clopper_pearson(int(joint_count), int(total_region_replicates))
    wb = fraction_summary(fractions)
    population = population_gate_status(scenario, n, gate)
    valid = bool(population["population_overall_gate_pass"])
    false_failure = (1.0 - region_probability) if valid else None
    false_pass = region_probability if not valid else None
    payload = {
        "analysis": analysis, "n": int(n), "R": int(regions),
        "correlation": correlation["name"], "scenario": scenario["name"],
        "gate_method": gate["method"], "gate_id": gate.get("gate_id", gate["method"]),
        "gate": gate, "sample_batch_key": sample_batch_key,
        "same_sample_reused_across_fixed_gates": analysis == "fixed_tolerance",
        "region_replicates": int(total_region_replicates),
        "region_mean_pass_probability": float(component_probabilities[0]),
        "region_sd_pass_probability": float(component_probabilities[1]),
        "region_coverage_pass_probability": float(component_probabilities[2]),
        "region_pass_probability": region_probability,
        "region_pass_count": int(joint_count),
        "region_pass_ci_low": ci_low, "region_pass_ci_high": ci_high,
        "region_pass_mc_se": mc_se(region_probability, total_region_replicates),
        "mean_actual_alpha": exact_gate_component_alphas(n, gate)["mean_actual_alpha"],
        "sd_actual_alpha": exact_gate_component_alphas(n, gate)["sd_actual_alpha"],
        "coverage_actual_alpha": exact_gate_component_alphas(n, gate)["coverage_actual_alpha"],
        "population_gate_status": "valid" if valid else "invalid",
        "false_failure_rate": false_failure, "false_pass_rate": false_pass,
        **population, **wb,
    }
    if correlation_audit is not None:
        payload["correlation_matrix_audit"] = correlation_audit
    return payload


def _dependence_metrics(p: float, fractions: np.ndarray, regions: int) -> dict[str, Any]:
    x = np.asarray(fractions, float).ravel()
    if x.size < 2 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise RuntimeError("invalid whole-brain fraction vector")
    variance = float(np.var(x, ddof=1))
    out = {"region_pass_probability": float(p), "fraction_variance": variance}
    if not (0 < p < 1) or variance <= 0 or not np.isfinite(variance) or x.size < 1000:
        out.update({"average_indicator_correlation": None, "design_effect": None, "r_eff": None, "r_eff_status": "NA_boundary_or_unstable"})
        return out
    denominator = p * (1 - p)
    design_effect = variance / (denominator / regions)
    avg_cov = (regions * regions * variance - regions * denominator) / (regions * (regions - 1))
    avg_corr = avg_cov / denominator
    r_eff = denominator / variance
    if not (-1 / (regions - 1) - 0.05 - 1e-6 <= avg_corr <= 1.05 + 1e-6 and 0.95 - 1e-6 <= r_eff <= regions * 1.05 + 1e-6):
        out.update({"average_indicator_correlation": None, "design_effect": None, "r_eff": None, "r_eff_status": "NA_outside_interpretable_range"})
        return out
    out.update({"average_indicator_correlation": float(avg_corr), "design_effect": float(design_effect),
                "r_eff": float(r_eff), "r_eff_status": "stable" if 1 - 1e-6 <= r_eff <= regions + 1e-6 else ("stable_near_boundary" if r_eff < 1 else "stable_near_independence")})
    return out

def calibrate(cfg: dict[str, Any], n: int) -> dict[str, Any]:
    """Calibrate and independently validate both adaptive gates for one n."""


    adaptive_cfg = cfg["grids"]["adaptive_gate"]
    total = int(adaptive_cfg["calibration_replicates"])
    target = float(adaptive_cfg["target_joint_false_failure"])
    gate_a = analytical_gate(n, target)
    alphas = expand_arithmetic_grid(adaptive_cfg["candidate_tail_alpha_grid"])
    gates = [joint_mc_candidate_gate(n, alpha) for alpha in alphas]
    n_candidates = len(gates)
    candidate_component_counts = np.zeros((n_candidates, 3), dtype=np.int64)
    candidate_joint_counts = np.zeros(n_candidates, dtype=np.int64)
    a_component_counts = np.zeros(3, dtype=np.int64)
    a_joint_count = 0
    rng = rng_for(cfg, 3101, f"adaptive_calibration|n={n}")
    for _, e in _chunks(total, int(adaptive_cfg.get("calibration_chunk_replicates", cfg["monte_carlo"]["adaptive_chunk_replicates"]))):
        x = rng.standard_normal((e, n))
        if not np.isfinite(x).all():
            raise RuntimeError("nonfinite value in adaptive calibration stream")
        means = np.mean(x, axis=1)
        sds = np.std(x, axis=1, ddof=1)
        counts = np.sum(np.abs(x) <= 1.96, axis=1, dtype=np.int16)
        mp, sp, cp, jp = gate_pass_arrays(means, sds, counts, n, gate_a)
        a_component_counts += np.array([np.sum(mp), np.sum(sp), np.sum(cp)], dtype=np.int64)
        a_joint_count += int(np.sum(jp))
        for i, gate in enumerate(gates):
            mp, sp, cp, jp = gate_pass_arrays(means, sds, counts, n, gate)
            candidate_component_counts[i] += np.array([np.sum(mp), np.sum(sp), np.sum(cp)], dtype=np.int64)
            candidate_joint_counts[i] += int(np.sum(jp))

    candidate_table: list[dict[str, Any]] = []
    eligible: list[int] = []
    for i, (alpha, gate) in enumerate(zip(alphas, gates)):
        summary = _failure_summary(int(candidate_joint_counts[i]), total)
        candidate = {
            "candidate_index": int(i), "tail_alpha": float(alpha), "gate": gate,
            "joint_false_failure": summary["failure"], "joint_false_failure_count": summary["failure_count"],
            "joint_false_failure_mc_se": summary["failure_mc_se"],
            "joint_false_failure_ci_low": summary["failure_ci_low"], "joint_false_failure_ci_high": summary["failure_ci_high"],
            "eligible": bool(summary["failure"] <= target and summary["failure_ci_high"] <= target),
        }
        candidate_table.append(candidate)
        if candidate["eligible"]:
            eligible.append(i)
    if not eligible:
        raise RuntimeError(f"no conservative adaptive candidate for n={n}")
    selected_index = sorted(eligible, key=lambda i: (abs(candidate_table[i]["joint_false_failure"] - target), -alphas[i]))[0]
    selected_gate = gates[selected_index]

    def _method_payload(method: str, gate: dict[str, Any], counts: np.ndarray, joint: int, stream: str, cal_search: dict[str, Any] | None = None) -> dict[str, Any]:
        summary = _failure_summary(joint, total)
        actual = exact_gate_component_alphas(n, gate)
        payload = {
            "method": method, "n": int(n), "gate": gate,
            "component_tail_alpha": float(gate["component_tail_alpha"]),
            "mean_actual_alpha": actual["mean_actual_alpha"], "sd_actual_alpha": actual["sd_actual_alpha"],
            "coverage_actual_alpha": actual["coverage_actual_alpha"],
            "coverage_acceptance_probability": actual["coverage_acceptance_probability"],
            "calibration_replicates": int(total), "calibration_stream": seed_descriptor(cfg_base_seed(cfg), 3101, f"adaptive_calibration|n={n}"),
            "calibration_joint_false_failure": summary["failure"],
            "calibration_joint_false_failure_count": summary["failure_count"],
            "calibration_joint_false_failure_mc_se": summary["failure_mc_se"],
            "calibration_joint_false_failure_ci_low": summary["failure_ci_low"],
            "calibration_joint_false_failure_ci_high": summary["failure_ci_high"],
            "target_joint_false_failure": target,
        }
        if cal_search is not None:
            payload["candidate_selection"] = cal_search
        return payload

    a_payload = _method_payload("adaptive_bonferroni", gate_a, a_component_counts, a_joint_count, "calibration")
    b_payload = _method_payload("adaptive_joint_mc", selected_gate, candidate_component_counts[selected_index], int(candidate_joint_counts[selected_index]), "calibration", {
        "selected_index": int(selected_index), "selected_tail_alpha": float(alphas[selected_index]),
        "eligible_count": len(eligible), "candidate_count": n_candidates,
        "selection_rule": adaptive_cfg["candidate_selection"],
    })
    b_payload["candidate_search_table"] = candidate_table

    # A separate validation stream is generated once and evaluated only after
    # the candidate was selected from the calibration stream.
    validation_total = int(adaptive_cfg["validation_replicates"])
    validation_rng = rng_for(cfg, 3102, f"adaptive_validation|n={n}")
    validation_counts = {"adaptive_bonferroni": [np.zeros(3, dtype=np.int64), 0], "adaptive_joint_mc": [np.zeros(3, dtype=np.int64), 0]}
    for _, e in _chunks(validation_total, int(adaptive_cfg.get("validation_chunk_replicates", cfg["monte_carlo"]["adaptive_chunk_replicates"]))):
        x = validation_rng.standard_normal((e, n))
        if not np.isfinite(x).all():
            raise RuntimeError("nonfinite value in adaptive validation stream")
        means = np.mean(x, axis=1); sds = np.std(x, axis=1, ddof=1); counts = np.sum(np.abs(x) <= 1.96, axis=1, dtype=np.int16)
        for method, gate in (("adaptive_bonferroni", gate_a), ("adaptive_joint_mc", selected_gate)):
            mp, sp, cp, jp = gate_pass_arrays(means, sds, counts, n, gate)
            validation_counts[method][0] += np.array([np.sum(mp), np.sum(sp), np.sum(cp)], dtype=np.int64)
            validation_counts[method][1] += int(np.sum(jp))
    for payload in (a_payload, b_payload):
        method = payload["method"]
        counts, joint = validation_counts[method]
        summary = _failure_summary(int(joint), validation_total)
        payload.update({
            "validation_replicates": validation_total,
            "validation_stream": seed_descriptor(cfg_base_seed(cfg), 3102, f"adaptive_validation|n={n}"),
            "validation_joint_false_failure": summary["failure"],
            "validation_joint_false_failure_count": summary["failure_count"],
            "validation_joint_false_failure_mc_se": summary["failure_mc_se"],
            "validation_joint_false_failure_ci_low": summary["failure_ci_low"],
            "validation_joint_false_failure_ci_high": summary["failure_ci_high"],
            "validation_bias_from_calibration": summary["failure"] - payload["calibration_joint_false_failure"],
            "validation_component_actual_alpha_mean": float(1.0 - counts[0] / validation_total),
            "validation_component_actual_alpha_sd": float(1.0 - counts[1] / validation_total),
            "validation_component_actual_alpha_coverage": float(1.0 - counts[2] / validation_total),
        })
    return {p["method"]: p for p in (a_payload, b_payload)}

def run_fixed(cfg: dict[str, Any], task: dict[str, Any], inherited: dict[str, Any], adaptive_payloads: dict[tuple[int, str], dict[str, Any]]) -> list[dict[str, Any]]:
    n = int(task["n"]); corr_index = int(task["correlation_index"])
    correlation = inherited_correlations(cfg)[corr_index]
    empirical = inherited.get("empirical")
    corr_audit = audit_correlation_matrix(correlation, 360, empirical)
    fixed_gates = fixed_gate_specs(cfg)
    adaptive_gates = []
    for method in ("adaptive_bonferroni", "adaptive_joint_mc"):
        gate = dict(adaptive_payloads[(n, method)]["gate"]); gate["gate_id"] = method
        adaptive_gates.append(gate)
    gates = fixed_gates + adaptive_gates
    scenarios = [dict(x) for x in cfg["inherited_tfs_contract"]["scenarios"]]
    experiments = int(cfg["grids"]["fixed_tolerance"]["experiments"])
    regions = int(cfg["grids"]["fixed_tolerance"]["regions_per_experiment"])
    total = int(cfg["grids"]["fixed_tolerance"]["region_replicates"])
    if experiments * regions != total:
        raise RuntimeError("fixed region replicate count is not an integer whole-brain design")
    g = len(gates); s = len(scenarios)
    component_counts = np.zeros((s, g, 3), dtype=np.int64)
    joint_counts = np.zeros((s, g), dtype=np.int64)
    fractions = np.empty((s, g, experiments), dtype=np.float32)
    sample_key = f"fixed|n={n}|correlation={correlation['name']}"
    rng = rng_for(cfg, 2101, sample_key)
    for experiment_offset, e in _chunks(experiments, int(cfg["monte_carlo"]["fixed_chunk_experiments"])):
        base = latent_chunk(rng, e, n, regions, correlation, empirical)
        second = latent_chunk(rng, e, n, regions, correlation, empirical)
        if not np.isfinite(base).all() or not np.isfinite(second).all():
            raise RuntimeError("nonfinite latent sample in fixed task")
        for si, scenario in enumerate(scenarios):
            values = scenario_values(base, second, rng, scenario)
            means, sds, counts = summary_statistics(values)
            for gi, gate in enumerate(gates):
                mp, sp, cp, jp = gate_pass_arrays(means, sds, counts, n, gate)
                component_counts[si, gi] += np.array([np.sum(mp), np.sum(sp), np.sum(cp)], dtype=np.int64)
                joint_counts[si, gi] += int(np.sum(jp))
                fractions[si, gi, experiment_offset:experiment_offset + e] = np.mean(jp, axis=1, dtype=np.float64)
    rows = []
    for si, scenario in enumerate(scenarios):
        for gi, gate in enumerate(gates):
            analysis = "fixed_tolerance" if gi < len(fixed_gates) else "adaptive_fixed_batch_validation"
            payload = _gate_payload(cfg, n, regions, correlation, scenario, gate,
                                    component_counts[si, gi], int(joint_counts[si, gi]), fractions[si, gi],
                                    total, sample_key, analysis, corr_audit)
            rows.append({"record_type": "fixed_operating" if analysis == "fixed_tolerance" else "adaptive_fixed_batch_validation",
                         "payload_json": json.dumps(payload, sort_keys=True, allow_nan=False)})
    output = []
    for row in rows:
        if row["record_type"] != "region_dependence":
            data = json.loads(row["payload_json"])
            data["whole_brain_mcse"] = data["fraction_sd"] / math.sqrt(data["whole_brain_experiments"])
            output.append(data)
    return output

def run_dependence(cfg: dict[str, Any], task: dict[str, Any], inherited: dict[str, Any], adaptive_payloads: dict[tuple[int, str], dict[str, Any]]) -> list[dict[str, Any]]:
    n = int(task["n"]); corr_index = int(task["correlation_index"])
    correlation = dependence_correlations(cfg)[corr_index]
    empirical = inherited.get("empirical")
    regions_grid = [int(x) for x in cfg["grids"]["dependence"]["region_counts"]]
    regions_grid = [360] if correlation["kind"] == "empirical_resampling" else regions_grid
    scenarios = [dict(x) for x in cfg["inherited_tfs_contract"]["scenarios"]]
    gates = [fixed_original_gate(cfg)]
    for method in ("adaptive_bonferroni", "adaptive_joint_mc"):
        gate = dict(adaptive_payloads[(n, method)]["gate"]); gate["gate_id"] = method
        gates.append(gate)
    rows = []
    for regions in regions_grid:
        corr_audit = audit_correlation_matrix(correlation, regions, empirical)
        experiments = int(cfg["grids"]["dependence"]["whole_brain_experiments"])
        g = len(gates); s = len(scenarios)
        component_counts = np.zeros((s, g, 3), dtype=np.int64)
        joint_counts = np.zeros((s, g), dtype=np.int64)
        fractions = np.empty((s, g, experiments), dtype=np.float32)
        sample_key = f"dependence|n={n}|correlation={correlation['name']}|R={regions}"
        rng = rng_for(cfg, 4101, sample_key)
        for experiment_offset, e in _chunks(experiments, int(cfg["monte_carlo"]["dependence_chunk_experiments"])):
            base = latent_chunk(rng, e, n, regions, correlation, empirical)
            second = latent_chunk(rng, e, n, regions, correlation, empirical)
            if not np.isfinite(base).all() or not np.isfinite(second).all():
                raise RuntimeError("nonfinite latent sample in dependence task")
            for si, scenario in enumerate(scenarios):
                values = scenario_values(base, second, rng, scenario)
                means, sds, counts = summary_statistics(values)
                for gi, gate in enumerate(gates):
                    mp, sp, cp, jp = gate_pass_arrays(means, sds, counts, n, gate)
                    component_counts[si, gi] += np.array([np.sum(mp), np.sum(sp), np.sum(cp)], dtype=np.int64)
                    joint_counts[si, gi] += int(np.sum(jp))
                    fractions[si, gi, experiment_offset:experiment_offset + e] = np.mean(jp, axis=1, dtype=np.float64)
        total_region = experiments * regions
        for si, scenario in enumerate(scenarios):
            for gi, gate in enumerate(gates):
                fraction = fractions[si, gi]
                p = float(joint_counts[si, gi] / total_region)
                population = population_gate_status(scenario, n, gate)
                dependence = _dependence_metrics(p, fraction, regions)
                region_ci = clopper_pearson(int(joint_counts[si, gi]), total_region)
                common = {
                    "analysis": "dependence", "n": n, "R": regions, "correlation": correlation["name"],
                    "scenario": scenario["name"], "gate_method": gate["method"], "gate_id": gate["gate_id"],
                    "gate": gate, "sample_batch_key": sample_key, "same_sample_reused_across_gates": True,
                    "region_replicates": total_region, "whole_brain_experiments": experiments,
                    "region_mean_pass_probability": float(component_counts[si, gi, 0] / total_region),
                    "region_sd_pass_probability": float(component_counts[si, gi, 1] / total_region),
                    "region_coverage_pass_probability": float(component_counts[si, gi, 2] / total_region),
                    "region_pass_probability": p, "region_pass_count": int(joint_counts[si, gi]),
                    "region_pass_ci_low": region_ci[0], "region_pass_ci_high": region_ci[1],
                    "region_pass_mc_se": mc_se(p, total_region), "correlation_matrix_audit": corr_audit,
                    "population_gate_status": "valid" if population["population_overall_gate_pass"] else "invalid",
                    "false_failure_rate": (1 - p) if population["population_overall_gate_pass"] else None,
                    "false_pass_rate": p if not population["population_overall_gate_pass"] else None,
                    **population, **dependence,
                }
                rows.append({"record_type": "region_dependence", "payload_json": json.dumps(common, sort_keys=True, allow_nan=False)})
                wb = fraction_summary(fraction)
                wb_payload = {**common, **wb, "analysis": "whole_brain_quantiles"}
                rows.append({"record_type": "whole_brain", "payload_json": json.dumps(wb_payload, sort_keys=True, allow_nan=False)})
    output = []
    for row in rows:
        if row["record_type"] != "region_dependence":
            data = json.loads(row["payload_json"])
            data["whole_brain_mcse"] = data["fraction_sd"] / math.sqrt(data["whole_brain_experiments"])
            output.append(data)
    return output


def simulate(n=10, mode="fixed", correlation=0, empirical=None, *, full=False):
    """One cell at a time. Reduced runs retain the historical operating cutoffs."""
    cfg = settings()
    grids = cfg["grids"]
    if n not in grids["test_sample_sizes"]:
        raise ValueError("sample size outside design")
    if not full:
        grids["adaptive_gate"].update(calibration_replicates=4096, validation_replicates=4096)
        grids["fixed_tolerance"].update(experiments=8, region_replicates=8 * 360)
        grids["dependence"].update(whole_brain_experiments=8, region_counts=[360])
    if mode == "calibrate":
        return calibrate(cfg, n)
    if mode == "baseline":
        from .mechanism import initial_simulation
        return initial_simulation(cfg, n, correlation, empirical)
    runner, structures = {"fixed": (run_fixed, inherited_correlations),
                          "dependence": (run_dependence, dependence_correlations)}[mode]
    if not 0 <= correlation < len(structures(cfg)):
        raise ValueError("correlation index outside design")
    if structures(cfg)[correlation]["kind"] == "empirical_resampling":
        if empirical is None or empirical.shape != (1418, 360) or not np.isfinite(empirical).all():
            raise ValueError("supply the native development template")
    gates = {(n, g["method"]): {"gate": g} for g in reference(n)}
    return runner(cfg, dict(n=n, correlation_index=correlation), {"empirical": empirical}, gates)
