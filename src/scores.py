"""Historical scoring, ideal reference and paired site inference."""
import hashlib
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

def gaussian_nlpd(observation: np.ndarray, location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Gaussian negative log predictive density, including the required log(scale)."""
    y, mu, sigma = np.broadcast_arrays(
        np.asarray(observation, float), np.asarray(location, float), np.asarray(scale, float)
    )
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("Gaussian NLPD requires finite positive scale")
    q = (y - mu) / sigma
    return 0.5 * math.log(2.0 * math.pi) + np.log(sigma) + 0.5 * q * q


def gaussian_crps(observation: np.ndarray, location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Closed-form CRPS for N(location, scale^2); lower is better."""
    y, mu, sigma = np.broadcast_arrays(
        np.asarray(observation, float), np.asarray(location, float), np.asarray(scale, float)
    )
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("Gaussian CRPS requires finite positive scale")
    q = (y - mu) / sigma
    phi = np.exp(-0.5 * q * q) / math.sqrt(2.0 * math.pi)
    return sigma * (q * (2.0 * ndtr(q) - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def gaussian_pit(observation: np.ndarray, location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    y, mu, sigma = np.broadcast_arrays(
        np.asarray(observation, float), np.asarray(location, float), np.asarray(scale, float)
    )
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("Gaussian PIT requires finite positive scale")
    return ndtr((y - mu) / sigma)


def pit_rms_deviation(pit: np.ndarray) -> float:
    u = np.sort(np.asarray(pit, float).ravel())
    if u.size == 0 or np.any(~np.isfinite(u)) or np.any((u < 0) | (u > 1)):
        raise ValueError("invalid PIT values")
    target = (np.arange(1, u.size + 1) - 0.5) / u.size
    return float(np.sqrt(np.mean((u - target) ** 2)))


def calibration_components(z: np.ndarray) -> dict[str, np.ndarray]:
    x = np.asarray(z, float)
    means = np.mean(x, axis=-1)
    sds = np.std(x, axis=-1, ddof=1)
    coverage = np.mean(np.abs(x) <= 1.96, axis=-1)
    mean_pass = np.abs(means) <= 0.10
    sd_pass = (sds >= 0.80) & (sds <= 1.20)
    coverage_pass = (coverage >= 0.90) & (coverage <= 0.98)
    violation = (
        np.maximum(np.abs(means) - 0.10, 0.0) / 0.10
        + np.maximum.reduce((0.80 - sds, sds - 1.20, np.zeros_like(sds))) / 0.20
        + np.maximum.reduce((0.90 - coverage, coverage - 0.98, np.zeros_like(coverage))) / 0.04
    )
    return {
        "mean": means, "sd": sds, "coverage": coverage,
        "mean_pass": mean_pass, "sd_pass": sd_pass, "coverage_pass": coverage_pass,
        "pass": mean_pass & sd_pass & coverage_pass, "violation": violation,
    }


def benchmark_standard_normal(replicates: int = 2_000_000, seed: int = 20260911) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((replicates, 10))
    c = calibration_components(x)
    return {
        "region_pass_probability": float(np.mean(c["pass"])),
        "mean_violation_score": float(np.mean(c["violation"])),
        "mean_absolute_sample_mean": float(np.mean(np.abs(c["mean"]))),
        "mean_sample_sd": float(np.mean(c["sd"])),
        "mean_empirical_coverage": float(np.mean(c["coverage"])),
    }


def exact_sign_flip_pvalue(values: np.ndarray) -> float:
    x = np.asarray(values, float)
    if x.ndim != 1 or x.size != 8 or np.any(~np.isfinite(x)):
        raise ValueError("exact paired sign-flip inference requires eight finite site differences")
    observed = abs(float(np.mean(x)))
    signs = 1 - 2 * ((np.arange(1 << x.size)[:, None] >> np.arange(x.size)) & 1)
    permuted = np.abs(np.mean(signs * x[None, :], axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def bootstrap_mean_ci(values: np.ndarray, seed_label: str, replicates: int = 10000) -> tuple[float, float]:
    x = np.asarray(values, float)
    seed = 20260911 + int(hashlib.sha256(seed_label.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    sampled = x[rng.integers(0, x.size, size=(replicates, x.size))]
    means = sampled.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def holm_adjust(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
