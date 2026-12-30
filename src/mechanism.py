"""Original fixed-gate experiment and separate prior-based adaptation simulation."""
import math
from collections import defaultdict
import numpy as np
from scipy.special import digamma, polygamma
from .design import M, PKEY
from .scores import gaussian_crps, gaussian_nlpd, calibration_components
from .calibration import population_properties, settings

def _posterior(prior_mean, prior_tau2, observed, obs_var):
    weight = np.divide(prior_tau2, prior_tau2 + obs_var, out=np.zeros_like(prior_tau2), where=(prior_tau2 + obs_var) > 0)
    estimate = prior_mean + weight * (observed - prior_mean)
    return estimate, weight

def adaptation_simulation(modality, source, *, full=False):
    """Use priors from the source model, with common draws across conditions."""
    cfg = settings()
    task_id = M.index(modality)
    estimable = source['estimable'].astype(bool)
    priors = {k: np.asarray(source[k][estimable], float) for k in PKEY}
    regions = np.flatnonzero(estimable)
    total = cfg['mechanism']['region_replicates'] if full else 128
    seed = int(cfg["seed"]) + 70000001 * (task_id + 1)
    rng = np.random.default_rng(seed)
    combinations = [(s, m, n) for s in cfg["mechanism"]["scenarios"] for m in cfg["mechanism"]["adaptation_sizes"] for n in cfg["mechanism"]["test_sizes"]]
    quantities = ("nlpd", "crps", "location_error", "location_squared_error", "log_scale_error", "log_scale_squared_error", "location_weight", "log_scale_weight")
    sums = defaultdict(float); sums2 = defaultdict(float); counts = defaultdict(int)
    max_m, max_n, chunk = 10, 50, 10000
    for start in range(0, total, chunk):
        size = min(chunk, total - start)
        sampled = rng.integers(0, len(regions), size=size)
        raw = rng.standard_normal((size, max_m + max_n))
        for scenario, m, n in combinations:
            true_location, true_scale = float(scenario["location"]), float(scenario["scale"])
            values = true_location + true_scale * raw
            adaptation, test = values[:, :m], values[:, max_m:max_m + n]
            sample_var = np.var(adaptation, axis=1, ddof=1)
            m1_location = np.mean(adaptation, axis=1); m1_scale = np.sqrt(sample_var)
            loc_prior = priors["location_prior_mean"][sampled]
            loc_tau2 = priors["location_prior_tau2"][sampled]
            log_prior = priors["log_scale_prior_mean"][sampled]
            log_tau2 = priors["log_scale_prior_tau2"][sampled]
            m2_location, loc_weight = _posterior(loc_prior, loc_tau2, m1_location, sample_var / m)
            nu = m - 1
            bias = 0.5 * (float(digamma(nu / 2.0)) + math.log(2.0) - math.log(nu))
            observed_log = np.log(m1_scale) - bias
            log_obs_var = np.full(size, 0.25 * float(polygamma(1, nu / 2.0)))
            m2_log_scale, log_weight = _posterior(log_prior, log_tau2, observed_log, log_obs_var)
            specifications = {
                "M1_unpooled_affine": (m1_location, m1_scale, np.ones(size), np.ones(size)),
                "M2_partial_pooling_affine": (m2_location, np.exp(m2_log_scale), loc_weight, log_weight),
            }
            for method, (location, scale, lw, sw) in specifications.items():
                metrics = {
                    "nlpd": np.mean(gaussian_nlpd(test, location[:, None], scale[:, None]), axis=1),
                    "crps": np.mean(gaussian_crps(test, location[:, None], scale[:, None]), axis=1),
                    "location_error": location - true_location,
                    "location_squared_error": (location - true_location) ** 2,
                    "log_scale_error": np.log(scale) - math.log(true_scale),
                    "log_scale_squared_error": (np.log(scale) - math.log(true_scale)) ** 2,
                    "location_weight": lw, "log_scale_weight": sw,
                }
                key0 = (scenario["name"], m, n, method)
                for quantity, value in metrics.items():
                    key = key0 + (quantity,)
                    sums[key] += float(np.sum(value)); sums2[key] += float(np.sum(value * value)); counts[key] += value.size
    rows = []
    for scenario, m, n in combinations:
        for method in ("M1_unpooled_affine", "M2_partial_pooling_affine"):
            row = {"modality": modality, "scenario": scenario["name"], "true_location": scenario["location"],
                   "true_scale": scenario["scale"], "adaptation_m": m, "test_n": n, "method": method,
                   "region_replicates": total, "seed": seed}
            for quantity in quantities:
                key = (scenario["name"], m, n, method, quantity); count = counts[key]
                mean = sums[key] / count
                variance = max(0.0, sums2[key] / count - mean * mean)
                row[quantity] = mean; row[f"{quantity}_mcse"] = math.sqrt(variance / count)
            rows.append(row)
    return rows

def _latent(rng: np.random.Generator, experiments: int, n: int, correlation: dict, empirical: np.ndarray | None) -> np.ndarray:
    kind = correlation["kind"]
    if kind == "independent":
        return rng.standard_normal((experiments, n, 360))
    if kind == "block":
        block_size, rho = int(correlation["block_size"]), float(correlation["rho"])
        blocks = 360 // block_size
        common = rng.standard_normal((experiments, n, blocks))
        noise = rng.standard_normal((experiments, n, 360))
        return math.sqrt(rho) * np.repeat(common, block_size, axis=2) + math.sqrt(1.0 - rho) * noise
    if kind == "empirical_resampling":
        if empirical is None or empirical.ndim != 2 or empirical.shape[1] != 360:
            raise RuntimeError("empirical copula template is unavailable")
        idx = rng.integers(0, empirical.shape[0], size=experiments * n)
        return empirical[idx].reshape(experiments, n, 360)
    raise ValueError(f"unknown correlation kind {kind}")


def _scenario_values(base: np.ndarray, second: np.ndarray, rng: np.random.Generator, scenario: dict) -> np.ndarray:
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

def initial_simulation(cfg, n, correlation_index, empirical=None):
    """Original fixed-gate stream. The later sensitivity grid uses different draws."""
    scenarios = cfg['inherited_tfs_contract']['scenarios']
    correlations = cfg['inherited_tfs_contract']['correlation_structures']
    if not 0 <= correlation_index < len(correlations):
        raise ValueError("unknown correlation")
    correlation = correlations[correlation_index]
    task_id = cfg['grids']['test_sample_sizes'].index(n) * len(correlations) + correlation_index
    total = cfg['grids']['fixed_tolerance']['region_replicates']
    experiments_total = total // 360
    seed = int(cfg["seed"]) + 1000003 * (task_id + 1)
    rng = np.random.default_rng(seed)
    violation = np.empty((len(scenarios), total), dtype=np.float32)
    experiment_pass = np.empty((len(scenarios), experiments_total), dtype=np.float32)
    sums = {s["name"]: {k: 0.0 for k in ("abs_mean", "sd", "coverage", "mean_pass", "sd_pass", "coverage_pass", "pass")} for s in scenarios}
    offset = experiment_offset = 0
    chunk_experiments = 8
    while experiment_offset < experiments_total:
        e = min(chunk_experiments, experiments_total - experiment_offset)
        base = _latent(rng, e, int(n), correlation, empirical)
        second = _latent(rng, e, int(n), correlation, empirical)
        for si, scenario in enumerate(scenarios):
            values = _scenario_values(base, second, rng, scenario).transpose(0, 2, 1)
            components = calibration_components(values)
            flat_n = e * 360
            violation[si, offset:offset + flat_n] = components["violation"].ravel()
            experiment_pass[si, experiment_offset:experiment_offset + e] = components["pass"].mean(axis=1)
            acc = sums[scenario["name"]]
            acc["abs_mean"] += float(np.sum(np.abs(components["mean"])))
            for key in ("sd", "coverage", "mean_pass", "sd_pass", "coverage_pass", "pass"):
                acc[key] += float(np.sum(components[key]))
        offset += e * 360
        experiment_offset += e
    rows = []
    for si, scenario in enumerate(scenarios):
        pop_mean, pop_sd, pop_coverage = population_properties(scenario)
        truth_mean = abs(pop_mean) <= 0.10
        truth_sd = 0.80 <= pop_sd <= 1.20
        truth_coverage = 0.90 <= pop_coverage <= 0.98
        truth_pass = truth_mean and truth_sd and truth_coverage
        acc = sums[scenario["name"]]
        sample_pass = acc["pass"] / total
        v = violation[si]
        ep = experiment_pass[si]
        rows.append({
            "task_id": task_id, "seed": seed, "n": n, "correlation": correlation["name"],
            "scenario": scenario["name"], "family": scenario["family"], "region_replicates": total,
            "experiments_360_regions": experiments_total,
            "population_mean": pop_mean, "population_sd": pop_sd, "population_coverage": pop_coverage,
            "population_mean_gate_pass": int(truth_mean), "population_sd_gate_pass": int(truth_sd),
            "population_coverage_gate_pass": int(truth_coverage), "population_overall_gate_pass": int(truth_pass),
            "region_pass_probability": sample_pass,
            "mean_violation_score": float(np.mean(v)), "violation_q025": float(np.quantile(v, 0.025)),
            "violation_q50": float(np.quantile(v, 0.5)), "violation_q975": float(np.quantile(v, 0.975)),
            "mean_absolute_sample_mean": acc["abs_mean"] / total, "mean_sample_sd": acc["sd"] / total,
            "mean_empirical_coverage": acc["coverage"] / total,
            "sample_mean_gate_pass_probability": acc["mean_pass"] / total,
            "sample_sd_gate_pass_probability": acc["sd_pass"] / total,
            "sample_coverage_gate_pass_probability": acc["coverage_pass"] / total,
            "overall_false_positive_probability": sample_pass if not truth_pass else 0.0,
            "overall_false_negative_probability": 1.0 - sample_pass if truth_pass else 0.0,
            "mean_gate_misclassification_probability": (1.0 - acc["mean_pass"] / total) if truth_mean else acc["mean_pass"] / total,
            "sd_gate_misclassification_probability": (1.0 - acc["sd_pass"] / total) if truth_sd else acc["sd_pass"] / total,
            "coverage_gate_misclassification_probability": (1.0 - acc["coverage_pass"] / total) if truth_coverage else acc["coverage_pass"] / total,
            "experiment_pass_fraction_mean": float(np.mean(ep)),
            "experiment_pass_fraction_q025": float(np.quantile(ep, 0.025)),
            "experiment_pass_fraction_q50": float(np.quantile(ep, 0.5)),
            "experiment_pass_fraction_q975": float(np.quantile(ep, 0.975)),
        })
    return rows
