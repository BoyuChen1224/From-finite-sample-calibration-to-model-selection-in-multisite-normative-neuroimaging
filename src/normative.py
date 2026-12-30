"""Site-grouped ridge regression, source priors and local affine predictors."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Any
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import digamma, polygamma
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
from .design import CFG, M, check

@dataclass
class Relation:
    alpha: float
    spline_knots: int

    def _impute_continuous(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] < 3:
            raise ValueError("normative design must contain age, sex, and education")
        if not np.isfinite(x[:, 1]).all():
            raise ValueError("Sex must use a complete fixed binary encoding and is never imputed")
        self.continuous_x_columns = np.array([0, *range(2, x.shape[1])], dtype=int)
        if fit:
            self.imputer = SimpleImputer(strategy="median").fit(x[:, self.continuous_x_columns])
        xi = x.copy()
        xi[:, self.continuous_x_columns] = self.imputer.transform(x[:, self.continuous_x_columns])
        return xi

    def _model_design(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        xi = self._impute_continuous(x, fit=fit)
        if fit:
            self.spline = SplineTransformer(
                n_knots=self.spline_knots, degree=3, knots="quantile", include_bias=False
            ).fit(xi[:, [0]])
        design = np.column_stack((self.spline.transform(xi[:, [0]]), xi[:, 1:]))
        self.sex_design_column = self.spline.n_features_out_
        self.continuous_design_columns = np.array(
            [j for j in range(design.shape[1]) if j != self.sex_design_column], dtype=int
        )
        if fit:
            self.scaler = StandardScaler().fit(design[:, self.continuous_design_columns])
        scaled = design.copy()
        scaled[:, self.continuous_design_columns] = self.scaler.transform(
            design[:, self.continuous_design_columns]
        )
        return scaled

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Relation":
        design = self._model_design(x, fit=True)
        self.ridge = Ridge(alpha=self.alpha).fit(design, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.ridge.predict(self._model_design(x))

    @property
    def last_covariate_coefficient(self) -> float:
        return float(self.ridge.coef_[-1])


def choose_alpha(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
    spline_knots: int,
    requested_folds: int,
) -> tuple[float, dict[float, float], int]:
    n_splits = min(requested_folds, np.unique(groups).size)
    if n_splits < 2:
        raise ValueError("alpha selection requires at least two training HC sites")
    splitter = GroupKFold(n_splits=n_splits)
    scores: dict[float, float] = {}
    for alpha in alphas:
        pred = np.full(y.size, np.nan)
        for train, test in splitter.split(x, y, groups):
            pred[test] = Relation(alpha, spline_knots).fit(x[train], y[train]).predict(x[test])
        scores[float(alpha)] = float(np.mean((y - pred) ** 2))
    best_mse = min(scores.values())
    tied = [alpha for alpha, mse in scores.items() if np.isclose(mse, best_mse, rtol=1e-12, atol=1e-15)]
    return max(tied), scores, n_splits


def parcel_mean(values: np.ndarray, labels: np.ndarray, label_id: int) -> float:
    if values.shape != labels.shape:
        raise ValueError("surface and label arrays differ in shape")
    mask = labels == label_id
    if not np.any(mask):
        raise ValueError(f"empty parcel label {label_id}")
    selected = values[mask]
    if not np.isfinite(selected).all():
        raise ValueError(f"non-finite value in parcel label {label_id}")
    return float(np.mean(selected, dtype=np.float64))

def concatenate(items: Iterable[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    items = list(items)
    keys = items[0].keys()
    return {k: np.concatenate([x[k] for x in items], axis=0) for k in keys}


def modality_design(data: dict[str, np.ndarray], modality: str, region: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.column_stack((data["age"], data["sex"], data["education"]))
    if modality in {"non_gsr_falff", "scfd"}:
        x = np.column_stack((x, data["mean_fd"], data["tr"], data["timepoints"]))
        if modality == "scfd":
            x = np.column_stack((x, data["thickness"][:, region]))
        y = data["falff"][:, region]
    elif modality == "thickness":
        y = data["thickness"][:, region]
    else:
        raise ValueError(f"unsupported modality {modality}")
    return np.asarray(x, float), np.asarray(y, float)


def reml_normal(y: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
    """Intercept-only normal-normal REML: mean, tau^2, SE(mean)."""
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    keep = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[keep], v[keep]
    if y.size < 2:
        raise ValueError("REML needs at least two source sites")

    def objective(log_tau2: float) -> float:
        tau2 = math.exp(log_tau2)
        w = 1.0 / (v + tau2)
        mu = float(np.sum(w * y) / np.sum(w))
        return 0.5 * (np.sum(np.log(v + tau2)) + math.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    upper = max(float(np.var(y, ddof=1) * 100.0), float(np.max(v) * 100.0), 1.0)
    fit = minimize_scalar(objective, bounds=(math.log(1e-12), math.log(upper)), method="bounded", options={"xatol": 1e-10})
    tau2_positive = float(math.exp(fit.x))
    q0 = objective(math.log(1e-12))
    tau2 = 0.0 if q0 <= float(fit.fun) + 1e-9 else tau2_positive
    w = 1.0 / (v + tau2)
    mu = float(np.sum(w * y) / np.sum(w))
    return mu, tau2, float(math.sqrt(1.0 / np.sum(w)))


def site_hierarchy(oof_z: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Estimate source-site distributions for residual location and log scale."""
    loc_y, loc_v, log_y, log_v = [], [], [], []
    for site in sorted(set(groups.tolist())):
        z = np.asarray(oof_z[groups == site], float)
        n = z.size
        if n < 3:
            raise ValueError("source site too small for hierarchy")
        s2 = float(np.var(z, ddof=1))
        if not np.isfinite(s2) or s2 <= 0:
            raise ValueError("nonpositive source site residual variance")
        loc_y.append(float(np.mean(z)))
        loc_v.append(s2 / n)
        nu = n - 1
        bias = 0.5 * (float(digamma(nu / 2.0)) + math.log(2.0) - math.log(nu))
        log_y.append(float(math.log(math.sqrt(s2)) - bias))
        log_v.append(0.25 * float(polygamma(1, nu / 2.0)))
    loc_mu, loc_tau2, loc_mu_se = reml_normal(np.asarray(loc_y), np.asarray(loc_v))
    log_mu, log_tau2, log_mu_se = reml_normal(np.asarray(log_y), np.asarray(log_v))
    return {
        "location_prior_mean": loc_mu, "location_prior_tau2": loc_tau2, "location_prior_mean_se": loc_mu_se,
        "log_scale_prior_mean": log_mu, "log_scale_prior_tau2": log_tau2, "log_scale_prior_mean_se": log_mu_se,
        "source_site_n": len(loc_y),
    }


@dataclass(frozen=True)
class AffinePosterior:
    location: np.ndarray
    log_scale: np.ndarray
    location_sd: np.ndarray
    log_scale_sd: np.ndarray
    location_weight: np.ndarray
    log_scale_weight: np.ndarray


def _posterior(prior_mean: np.ndarray, prior_tau2: np.ndarray, observed: np.ndarray, obs_var: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau2 = np.maximum(np.asarray(prior_tau2, float), 0.0)
    obs_var = np.asarray(obs_var, float)
    weight = np.divide(tau2, tau2 + obs_var, out=np.zeros_like(tau2), where=(tau2 + obs_var) > 0)
    mean = np.asarray(prior_mean, float) + weight * (np.asarray(observed, float) - np.asarray(prior_mean, float))
    variance = np.divide(tau2 * obs_var, tau2 + obs_var, out=np.zeros_like(tau2), where=(tau2 + obs_var) > 0)
    return mean, np.sqrt(np.maximum(variance, 0.0)), weight


def partial_pooling_posterior(adaptation_z: np.ndarray | None, priors: dict[str, np.ndarray]) -> AffinePosterior:
    loc_mu = np.asarray(priors["location_prior_mean"], float)
    loc_tau2 = np.asarray(priors["location_prior_tau2"], float)
    log_mu = np.asarray(priors["log_scale_prior_mean"], float)
    log_tau2 = np.asarray(priors["log_scale_prior_tau2"], float)
    if adaptation_z is None or len(adaptation_z) == 0:
        zero = np.zeros_like(loc_mu)
        return AffinePosterior(loc_mu, log_mu, np.sqrt(loc_tau2), np.sqrt(log_tau2), zero, zero)
    z = np.asarray(adaptation_z, float)
    m = z.shape[0]
    if m < 2 or z.ndim != 2 or z.shape[1] != loc_mu.size:
        raise ValueError("adaptation matrix violates partial-pooling contract")
    observed_loc = np.mean(z, axis=0)
    sample_var = np.var(z, axis=0, ddof=1)
    if np.any(~np.isfinite(sample_var)) or np.any(sample_var <= 0):
        raise ValueError("nonpositive target adaptation variance")
    loc, loc_sd, loc_w = _posterior(loc_mu, loc_tau2, observed_loc, sample_var / m)
    nu = m - 1
    bias = 0.5 * (float(digamma(nu / 2.0)) + math.log(2.0) - math.log(nu))
    observed_log = np.log(np.sqrt(sample_var)) - bias
    log_obs_var = np.full(loc_mu.size, 0.25 * float(polygamma(1, nu / 2.0)))
    log_scale, log_sd, log_w = _posterior(log_mu, log_tau2, observed_log, log_obs_var)
    return AffinePosterior(loc, log_scale, loc_sd, log_sd, loc_w, log_w)


def unpooled_affine(adaptation_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(adaptation_z, float)
    location = np.mean(z, axis=0)
    scale = np.std(z, axis=0, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("nonpositive M1 adaptation scale")
    return location, scale


def calibration_metrics(z: np.ndarray) -> dict[str, Any]:
    z = np.asarray(z, float)
    if z.ndim != 2 or z.shape[0] != 10 or z.shape[1] != 360:
        raise ValueError("primary metric requires exactly 10 HC x 360 regions")
    means = np.mean(z, axis=0)
    sds = np.std(z, axis=0, ddof=1)
    coverage = np.mean(np.abs(z) <= 1.96, axis=0)
    passed = (np.abs(means) <= 0.10) & (sds >= 0.80) & (sds <= 1.20) & (coverage >= 0.90) & (coverage <= 0.98)
    violation = (
        np.maximum(np.abs(means) - 0.10, 0.0) / 0.10
        + np.maximum.reduce((0.80 - sds, sds - 1.20, np.zeros_like(sds))) / 0.20
        + np.maximum.reduce((0.90 - coverage, coverage - 0.98, np.zeros_like(coverage))) / 0.04
    )
    return {
        "region_pass_fraction": float(np.mean(passed)),
        "threshold_violation_score": float(np.mean(violation)),
        "mean_abs_location": float(np.mean(np.abs(means))),
        "mean_sd": float(np.mean(sds)),
        "mean_coverage": float(np.mean(coverage)),
        "passing_regions": int(np.sum(passed)),
    }

def fit_source(source, target, modality):
    """Use grouped out-of-fold errors for priors and scale, then predict held-out sites."""
    cfg = CFG
    width = source["thickness"].shape[1]
    check(modality in M, "unsupported modality")
    check(not np.intersect1d(source["subject_hash"], target["subject_hash"]).size,
          "source and target share participant keys")
    if set(source["site"]) & set(target["site"]):
        raise AssertionError("target site entered source normative fit")
    alphas = [float(x) for x in cfg["source_model"]["ridge_alphas"]]
    knots = int(cfg["source_model"]["age_spline_quantile_knots"])
    folds = int(cfg["source_model"]["inner_group_folds"])
    raw_z = np.full((len(target["subject_hash"]), width), np.nan)
    audit_names = (
        "alpha", "residual_scale", "inner_group_folds", "location_prior_mean", "location_prior_tau2",
        "location_prior_mean_se", "log_scale_prior_mean", "log_scale_prior_tau2",
        "log_scale_prior_mean_se", "source_site_n", "alpha_score_0.1", "alpha_score_1",
        "alpha_score_10", "alpha_score_100", "estimable",
    )
    audit = {k: np.full(width, np.nan) for k in audit_names}
    for region in range(width):
        x, y = modality_design(source, modality, region)
        groups = source["site"]
        alpha, scores, n_splits = choose_alpha(x, y, groups, alphas, knots, folds)
        oof = np.full(y.size, np.nan)
        for train, test in GroupKFold(n_splits=n_splits).split(x, y, groups):
            if set(groups[train]) & set(groups[test]):
                raise AssertionError("source site leakage in grouped OOF")
            oof[test] = Relation(alpha, knots).fit(x[train], y[train]).predict(x[test])
        model = Relation(alpha, knots).fit(x, y)
        xt, yt = modality_design(target, modality, region)
        residual_scale = float(np.sqrt(np.mean((y - oof) ** 2)))
        tolerance = float(cfg["source_model"]["nonpositive_scale_tolerance"])
        if not np.isfinite(residual_scale):
            raise ValueError(f"nonfinite source scale at region {region + 1}")
        if residual_scale <= tolerance:
            if np.max(np.abs(y - oof)) > tolerance or np.max(np.abs(yt - model.predict(xt))) > tolerance:
                raise ValueError(f"small but nondegenerate source scale at region {region + 1}")
            raw_z[:, region] = 0.0
            hierarchy = {
                "location_prior_mean": 0.0, "location_prior_tau2": 0.0, "location_prior_mean_se": 0.0,
                "log_scale_prior_mean": 0.0, "log_scale_prior_tau2": 0.0, "log_scale_prior_mean_se": 0.0,
                "source_site_n": len(set(groups.tolist())),
            }
            estimable = 0.0
        else:
            hierarchy = site_hierarchy((y - oof) / residual_scale, groups)
            raw_z[:, region] = (yt - model.predict(xt)) / residual_scale
            estimable = 1.0
        row = {
            "alpha": alpha, "residual_scale": residual_scale, "inner_group_folds": n_splits,
            **hierarchy,
            "alpha_score_0.1": scores.get(0.1, np.nan), "alpha_score_1": scores.get(1.0, np.nan),
            "alpha_score_10": scores.get(10.0, np.nan), "alpha_score_100": scores.get(100.0, np.nan),
            "estimable": estimable,
        }
        for k in audit_names:
            audit[k][region] = row[k]
    if not np.isfinite(raw_z).all():
        raise RuntimeError("source prediction produced nonfinite target HC z")
    return dict(raw_z=raw_z, site=target["site"], subject_hash=target["subject_hash"], **audit)
