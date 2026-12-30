"""Regional gates, distributions and whole-brain Monte Carlo summaries."""
from __future__ import annotations
import hashlib
import math
import json
from decimal import Decimal
from functools import lru_cache
from typing import Any
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import beta, binom, chi2, norm, skewnorm, t, rankdata
from .design import CONFIG


def settings():
    return json.loads((CONFIG / 'simulation.json').read_text())


def stable_uint32(content_key: str) -> int:
    return int(hashlib.sha256(content_key.encode("utf-8")).hexdigest()[:8], 16)


def seed_descriptor(base_seed: int, stream_code: int, content_key: str) -> dict[str, Any]:
    return {
        "base_seed": int(base_seed),
        "stream_code": int(stream_code),
        "content_key": content_key,
        "stable_uint32": stable_uint32(content_key),
        "entropy": [int(base_seed), int(stream_code), stable_uint32(content_key)],
    }


def rng_for(cfg: dict[str, Any], stream_code: int, content_key: str) -> np.random.Generator:
    seed = seed_descriptor(int(cfg["monte_carlo"].get("base_seed", cfg["seed_contract"]["base_seed"])), stream_code, content_key)
    return np.random.default_rng(np.random.SeedSequence(seed["entropy"]))


def cfg_base_seed(cfg: dict[str, Any]) -> int:
    return int(cfg["seed_contract"]["base_seed"])


def expand_arithmetic_grid(spec: dict[str, Any]) -> list[float]:
    start = Decimal(str(spec["start"]))
    stop = Decimal(str(spec["stop"]))
    step = Decimal(str(spec["step"]))
    if step <= 0 or stop < start:
        raise ValueError("invalid arithmetic grid")
    values: list[float] = []
    current = start
    while current <= stop + step / Decimal(1000000):
        values.append(float(current))
        current += step
    if not values or abs(values[-1] - float(stop)) > 1e-12:
        raise RuntimeError("arithmetic grid does not terminate at stop")
    return values


def population_properties(scenario: dict[str, Any]) -> tuple[float, float, float]:
    family = scenario["family"]
    if family == "normal":
        mu, sigma = float(scenario["location"]), float(scenario["scale"])
        coverage = norm.cdf((1.96 - mu) / sigma) - norm.cdf((-1.96 - mu) / sigma)
        return mu, sigma, float(coverage)
    if family == "student_t":
        df = int(scenario["df"])
        if df <= 2:
            raise ValueError("standardized Student-t requires df > 2")
        multiplier = math.sqrt((df - 2.0) / df)
        coverage = t.cdf(1.96 / multiplier, df) - t.cdf(-1.96 / multiplier, df)
        return 0.0, 1.0, float(coverage)
    if family == "skew_normal":
        shape = float(scenario["shape"])
        delta = shape / math.sqrt(1.0 + shape * shape)
        raw_mean = delta * math.sqrt(2.0 / math.pi)
        raw_sd = math.sqrt(1.0 - 2.0 * delta * delta / math.pi)
        lo, hi = -1.96 * raw_sd + raw_mean, 1.96 * raw_sd + raw_mean
        coverage = skewnorm.cdf(hi, shape) - skewnorm.cdf(lo, shape)
        return 0.0, 1.0, float(coverage)
    raise ValueError(f"unknown scenario family {family}")


def coverage_integer_domain(n: int, lower: float, upper: float) -> tuple[int, int]:
    if n < 1 or not (0 <= lower <= upper <= 1):
        raise ValueError("invalid coverage interval")
    # The tiny tolerance only protects decimal endpoints such as 0.90 from
    # binary representation; the mathematical interval remains closed.
    lo = max(0, int(math.ceil(n * float(lower) - 1e-12)))
    hi = min(n, int(math.floor(n * float(upper) + 1e-12)))
    if lo > hi:
        raise ValueError("coverage interval accepts no integer count")
    return lo, hi


@lru_cache(maxsize=35000)
def exact_binomial_acceptance(n: int, p: float, k_min: int, k_max: int) -> float:
    if not (0 <= k_min <= k_max <= n) or not (0 < p < 1):
        raise ValueError("invalid binomial acceptance domain")
    k = np.arange(k_min, k_max + 1)
    return float(np.sum(binom.pmf(k, n, p)))


def narrowest_binomial_acceptance(n: int, p: float, tail_alpha: float) -> dict[str, Any]:
    if not (0 < p < 1 and 0 < tail_alpha < 1):
        raise ValueError("invalid binomial gate parameters")
    candidates: list[tuple[int, float, float, int, int]] = []
    target = 1.0 - float(tail_alpha)
    for k_min in range(n + 1):
        for k_max in range(k_min, n + 1):
            probability = exact_binomial_acceptance(n, p, k_min, k_max)
            if probability + 1e-15 >= target:
                midpoint = (k_min + k_max) / 2.0
                candidates.append((k_max - k_min + 1, probability, abs(midpoint - n * p), k_min, k_max))
    if not candidates:
        raise RuntimeError("binomial interval search found no acceptance domain")
    candidates.sort(key=lambda item: (item[0], -item[1], item[2], item[3]))
    width, probability, _, k_min, k_max = candidates[0]
    return {
        "k_min": int(k_min), "k_max": int(k_max), "width": int(width),
        "acceptance_probability": float(probability),
        "actual_tail_alpha": float(1.0 - probability),
        "target_tail_alpha": float(tail_alpha),
    }


def analytical_gate(n: int, target_alpha: float) -> dict[str, Any]:
    component_alpha = float(target_alpha) / 3.0
    mean_limit = float(norm.ppf(1.0 - component_alpha / 2.0) / math.sqrt(n))
    df = n - 1
    sd_min = float(math.sqrt(chi2.ppf(component_alpha / 2.0, df) / df))
    sd_max = float(math.sqrt(chi2.ppf(1.0 - component_alpha / 2.0, df) / df))
    coverage = narrowest_binomial_acceptance(n, 0.95, component_alpha)
    return {
        "method": "adaptive_bonferroni",
        "n": int(n), "component_tail_alpha": component_alpha,
        "mean_abs_max": mean_limit, "sd_min": sd_min, "sd_max": sd_max,
        "coverage_k_min": coverage["k_min"], "coverage_k_max": coverage["k_max"],
        "coverage_min": coverage["k_min"] / n, "coverage_max": coverage["k_max"] / n,
        "coverage_acceptance_probability": coverage["acceptance_probability"],
        "coverage_actual_alpha": coverage["actual_tail_alpha"],
        "coverage_target_alpha": component_alpha,
    }


def joint_mc_candidate_gate(n: int, tail_alpha: float) -> dict[str, Any]:
    component = analytical_gate(n, float(tail_alpha) * 3.0)
    component["method"] = "adaptive_joint_mc"
    component["component_tail_alpha"] = float(tail_alpha)
    component["coverage_target_alpha"] = float(tail_alpha)
    return component


def fixed_gate_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    fixed = cfg["grids"]["fixed_tolerance"]
    for delta in fixed["mean_absolute_max"]:
        for sd in fixed["sd_intervals"]:
            for coverage in fixed["coverage_intervals"]:
                output.append({
                    "method": "fixed_tolerance",
                    "gate_id": f"delta_{float(delta):.2f}|{sd['name']}|{coverage['name']}",
                    "mean_abs_max": float(delta),
                    "sd_min": float(sd["min"]), "sd_max": float(sd["max"]),
                    "coverage_min": float(coverage["min"]), "coverage_max": float(coverage["max"]),
                    "coverage_k_min": None, "coverage_k_max": None,
                })
    if len(output) != 27:
        raise RuntimeError("fixed tolerance grid is not 3×3×3")
    return output


def fixed_original_gate(cfg: dict[str, Any]) -> dict[str, Any]:
    gate = dict(cfg["fixed_original_gate"])
    gate["mean_abs_max"] = float(gate.pop("mean_absolute_max"))
    gate.update({"method": "fixed_original", "gate_id": "fixed_original", "coverage_k_min": None, "coverage_k_max": None})
    return gate


def gate_pass_arrays(mean: np.ndarray, sd: np.ndarray, coverage_count: np.ndarray, n: int, gate: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = [np.asarray(mean, float), np.asarray(sd, float), np.asarray(coverage_count, int)]
    if any(np.any(~np.isfinite(x)) for x in arrays[:2]) or np.any(arrays[2] < 0) or np.any(arrays[2] > n):
        raise ValueError("nonfinite or invalid calibration summary")
    mean_pass = np.abs(arrays[0]) <= float(gate["mean_abs_max"])
    sd_pass = (arrays[1] >= float(gate["sd_min"])) & (arrays[1] <= float(gate["sd_max"]))
    if gate.get("coverage_k_min") is not None:
        coverage_pass = (arrays[2] >= int(gate["coverage_k_min"])) & (arrays[2] <= int(gate["coverage_k_max"]))
    else:
        coverage = arrays[2] / float(n)
        coverage_pass = (coverage >= float(gate["coverage_min"])) & (coverage <= float(gate["coverage_max"]))
    return mean_pass, sd_pass, coverage_pass, mean_pass & sd_pass & coverage_pass


def summary_statistics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, float)
    if x.ndim != 3 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("simulation values must be finite experiments×n×regions with n≥2")
    mean = np.mean(x, axis=1)
    sd = np.std(x, axis=1, ddof=1)
    coverage_count = np.sum(np.abs(x) <= 1.96, axis=1, dtype=np.int16)
    return mean, sd, coverage_count


def latent_chunk(
    rng: np.random.Generator,
    experiments: int,
    n: int,
    regions: int,
    correlation: dict[str, Any],
    empirical: np.ndarray | None,
) -> np.ndarray:
    kind = correlation["kind"]
    if experiments < 1 or n < 1 or regions < 1:
        raise ValueError("invalid latent chunk dimensions")
    if kind == "independent":
        return rng.standard_normal((experiments, n, regions))
    if kind == "equicorrelation":
        rho = float(correlation["rho"])
        if not (0 <= rho < 1):
            raise ValueError("equicorrelation rho must be in [0,1)")
        common = rng.standard_normal((experiments, n, 1))
        noise = rng.standard_normal((experiments, n, regions))
        return math.sqrt(rho) * common + math.sqrt(1.0 - rho) * noise
    if kind == "block_7":
        rho = float(correlation["rho"])
        blocks = int(correlation["blocks"])
        if not (0 <= rho < 1) or blocks < 1 or regions < blocks:
            raise ValueError("invalid seven-block correlation specification")
        block_ids = np.empty(regions, dtype=int)
        for block, indices in enumerate(np.array_split(np.arange(regions), blocks)):
            block_ids[indices] = block
        common = rng.standard_normal((experiments, n, blocks))
        noise = rng.standard_normal((experiments, n, regions))
        return math.sqrt(rho) * common[:, :, block_ids] + math.sqrt(1.0 - rho) * noise
    if kind == "block":
        rho = float(correlation["rho"])
        block_size = int(correlation["block_size"])
        if not (0 <= rho < 1) or block_size < 1 or regions != 360:
            raise ValueError("invalid inherited block correlation specification")
        block_ids = np.arange(regions, dtype=int) // block_size
        blocks = int(block_ids.max()) + 1
        common = rng.standard_normal((experiments, n, blocks))
        noise = rng.standard_normal((experiments, n, regions))
        return math.sqrt(rho) * common[:, :, block_ids] + math.sqrt(1.0 - rho) * noise
    if kind == "empirical_resampling":
        if empirical is None or empirical.ndim != 2 or empirical.shape[1] != 360 or regions != 360:
            raise RuntimeError("empirical copula is only valid at its native 360 regions")
        indices = rng.integers(0, empirical.shape[0], size=experiments * n)
        return np.asarray(empirical[indices].reshape(experiments, n, regions), float)
    raise ValueError(f"unknown correlation kind {kind}")


def scenario_values(base: np.ndarray, second: np.ndarray, rng: np.random.Generator, scenario: dict[str, Any]) -> np.ndarray:
    if base.shape != second.shape or base.ndim != 3:
        raise ValueError("scenario latent arrays have incompatible shapes")
    family = scenario["family"]
    if family == "normal":
        return float(scenario["location"]) + float(scenario["scale"]) * base
    if family == "student_t":
        df = int(scenario["df"])
        mixing = np.sqrt(rng.chisquare(df, size=base.shape[:2]) / df)[:, :, None]
        return base / mixing * math.sqrt((df - 2.0) / df)
    if family == "skew_normal":
        shape = float(scenario["shape"])
        delta = shape / math.sqrt(1.0 + shape * shape)
        raw = delta * np.abs(base) + math.sqrt(1.0 - delta * delta) * second
        raw_mean = delta * math.sqrt(2.0 / math.pi)
        raw_sd = math.sqrt(1.0 - 2.0 * delta * delta / math.pi)
        return (raw - raw_mean) / raw_sd
    raise ValueError(f"unknown scenario family {family}")


def correlation_matrix(correlation: dict[str, Any], regions: int, empirical: np.ndarray | None = None) -> np.ndarray:
    kind = correlation["kind"]
    if kind == "independent":
        return np.eye(regions, dtype=float)
    if kind == "equicorrelation":
        rho = float(correlation["rho"])
        return np.full((regions, regions), rho, dtype=float) + np.eye(regions) * (1.0 - rho)
    if kind == "block_7":
        rho = float(correlation["rho"])
        blocks = int(correlation["blocks"])
        ids = np.empty(regions, dtype=int)
        for block, indices in enumerate(np.array_split(np.arange(regions), blocks)):
            ids[indices] = block
        return np.where(ids[:, None] == ids[None, :], rho, 0.0) + np.eye(regions) * (1.0 - rho)
    if kind == "block":
        rho = float(correlation["rho"])
        block_size = int(correlation["block_size"])
        ids = np.arange(regions) // block_size
        return np.where(ids[:, None] == ids[None, :], rho, 0.0) + np.eye(regions) * (1.0 - rho)
    if kind == "empirical_resampling":
        if empirical is None or empirical.shape[1] != regions:
            raise ValueError("empirical matrix dimension mismatch")
        return np.corrcoef(empirical, rowvar=False)
    raise ValueError(f"unknown correlation kind {kind}")


def audit_correlation_matrix(correlation: dict[str, Any], regions: int, empirical: np.ndarray | None = None) -> dict[str, Any]:
    matrix = np.asarray(correlation_matrix(correlation, regions, empirical), float)
    if matrix.shape != (regions, regions) or not np.isfinite(matrix).all():
        raise RuntimeError("correlation matrix is missing or nonfinite")
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10) or not np.allclose(np.diag(matrix), 1.0, rtol=0, atol=1e-10):
        raise RuntimeError("correlation matrix is not symmetric with unit diagonal")
    eigenvalues = np.linalg.eigvalsh(matrix)
    minimum = float(np.min(eigenvalues)); maximum = float(np.max(eigenvalues))
    condition = float(maximum / minimum) if minimum > 0 else math.inf
    if minimum <= 1e-10 or not np.isfinite(condition) or condition > 1e8:
        raise RuntimeError(f"correlation matrix failed PD/condition check: min_eig={minimum} condition={condition}")
    return {
        "correlation": correlation["name"], "regions": int(regions),
        "min_eigenvalue": minimum, "max_eigenvalue": maximum,
        "condition_number": condition, "nearest_pd_correction": False,
    }


def exact_gate_component_alphas(n: int, gate: dict[str, Any]) -> dict[str, float]:
    df = n - 1
    mean_alpha = float(2.0 * norm.sf(float(gate["mean_abs_max"]) * math.sqrt(n)))
    sd_low = float(chi2.cdf(df * float(gate["sd_min"]) ** 2, df))
    sd_high = float(chi2.sf(df * float(gate["sd_max"]) ** 2, df))
    if gate.get("coverage_k_min") is not None:
        accepted = exact_binomial_acceptance(n, 0.95, int(gate["coverage_k_min"]), int(gate["coverage_k_max"]))
        coverage_alpha = 1.0 - accepted
    else:
        k_min, k_max = coverage_integer_domain(n, float(gate["coverage_min"]), float(gate["coverage_max"]))
        accepted = exact_binomial_acceptance(n, 0.95, k_min, k_max)
        coverage_alpha = 1.0 - accepted
    return {"mean_actual_alpha": mean_alpha, "sd_actual_alpha": sd_low + sd_high,
            "coverage_actual_alpha": float(coverage_alpha), "coverage_acceptance_probability": float(accepted)}


def clopper_pearson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total < 1 or not (0 <= successes <= total):
        raise ValueError("invalid count for binomial interval")
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if successes == 0 else float(beta.ppf(tail, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(1.0 - tail, successes + 1, total - successes))
    return lower, upper


def mc_se(probability: float, total: int) -> float:
    if total < 1 or not (0 <= probability <= 1):
        raise ValueError("invalid Monte Carlo probability")
    return float(math.sqrt(probability * (1.0 - probability) / total))


def fraction_summary(fractions: np.ndarray, thresholds: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90)) -> dict[str, Any]:
    x = np.asarray(fractions, float).ravel()
    if x.size < 2 or np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError("invalid whole-brain pass fractions")
    output: dict[str, Any] = {
        "whole_brain_experiments": int(x.size),
        "fraction_mean": float(np.mean(x)), "fraction_sd": float(np.std(x, ddof=1)),
        "fraction_q025": float(np.quantile(x, 0.025)), "fraction_q05": float(np.quantile(x, 0.05)),
        "fraction_q50": float(np.quantile(x, 0.50)), "fraction_q95": float(np.quantile(x, 0.95)),
        "fraction_q975": float(np.quantile(x, 0.975)),
    }
    for threshold in thresholds:
        probability = float(np.mean(x >= threshold))
        count = int(np.sum(x >= threshold))
        ci_low, ci_high = clopper_pearson(count, x.size)
        key = f"fraction_ge_{threshold:.2f}"
        output[key] = probability
        output[f"{key}_mc_se"] = mc_se(probability, x.size)
        output[f"{key}_ci_low"] = ci_low
        output[f"{key}_ci_high"] = ci_high
    return output


def population_gate_status(scenario: dict[str, Any], n: int, gate: dict[str, Any]) -> dict[str, Any]:
    mean, sd, coverage = population_properties(scenario)
    mean_pass = abs(mean) <= float(gate["mean_abs_max"])
    sd_pass = float(gate["sd_min"]) <= sd <= float(gate["sd_max"])
    population_k = n * coverage
    if gate.get("coverage_k_min") is not None:
        coverage_pass = int(gate["coverage_k_min"]) <= population_k <= int(gate["coverage_k_max"])
    else:
        coverage_pass = float(gate["coverage_min"]) <= coverage <= float(gate["coverage_max"])
    return {"population_mean": mean, "population_sd": sd, "population_coverage": coverage,
            "population_coverage_k": population_k, "population_mean_gate_pass": bool(mean_pass),
            "population_sd_gate_pass": bool(sd_pass), "population_coverage_gate_pass": bool(coverage_pass),
            "population_overall_gate_pass": bool(mean_pass and sd_pass and coverage_pass)}


def inherited_correlations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(x) for x in cfg["inherited_tfs_contract"]["correlation_structures"]]


def dependence_correlations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(x) for x in cfg["grids"]["dependence"]["correlation_structures"]]

def _normal_scores(x: np.ndarray, label: str) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    rows = x.shape[0]
    for region in range(x.shape[1]):
        column = np.asarray(x[:, region], float)
        if np.ptp(column) == 0:
            seed = 20260911 + int.from_bytes(f"{label}|{region}".encode(), "little") % 1000000007
            order = np.random.default_rng(seed).permutation(rows)
            ranks = np.empty(rows, int); ranks[order] = np.arange(1, rows + 1)
        else:
            ranks = rankdata(column, method="average")
        u = (np.asarray(ranks, float) - 0.5) / rows
        out[:, region] = ndtri(u).astype(np.float32)
    return out


def empirical_template(thickness, falff):
    """Stack development leave-one-site-out residuals in original site and row order."""
    if thickness.shape != falff.shape or thickness.shape[1] != 360:
        raise ValueError('paired 360-region matrices required')
    if not np.isfinite(thickness).all() or not np.isfinite(falff).all():
        raise ValueError('nonfinite residuals')
    return np.concatenate([_normal_scores(thickness, 'thickness'),
                           _normal_scores(falff, 'non_gsr_falff')]).astype(float)


@lru_cache(maxsize=6)
def reference(n):
    """Rebuild analytical and ideal-MC cutoffs from the selected tail probabilities."""
    cfg = settings()
    return (analytical_gate(n, cfg['grids']['adaptive_gate']['target_joint_false_failure']),
            joint_mc_candidate_gate(n, cfg['joint_tail_alpha'][str(n)]))
