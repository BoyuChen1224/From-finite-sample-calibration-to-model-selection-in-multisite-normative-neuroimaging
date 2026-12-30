# Reproduction guide

Run commands from the repository root. Use Python 3.12.7, NumPy 1.26.2, SciPy 1.13.1 and scikit-learn 1.3.2. The original software records also list pandas 2.1.3 and PyYAML 6.0.2. The released entry point reads JSON and writes CSV with the standard library. Floating-point reductions and near ties may depend on the numerical libraries and hardware.

## Simulations without study data

```bash
python run.py baseline --n 10
python run.py calibrate --n 10
python run.py fixed --n 10 --correlation 0
python run.py dependence --n 10 --correlation 1
python run.py dependence --correlation 7
python run.py mechanism
```

Short runs use 4,096 independent draws per calibration or validation stream, eight whole brains per simulation cell and 128 draws for the adaptation experiment. The default size is 10. Add `--out ../new-directory` to save summaries. For a full simulation cell add `--full` explicitly. The original sizes are 10, 20, 30, 50, 100 and 200. Each full calibration stream has 1,000,080 draws. Full fixed cells have 2,778 brains of 360 regions, and dependence cells have 5,000 brains at each configured width. Full settings are computationally expensive.

| Command | Correlation indices in configuration order |
|---|---|
| baseline, fixed | 0 independent, 1 blocks of 20 with correlation 0.5, 2 empirical |
| dependence | 0 independent, 1–3 equicorrelated, 4–6 seven contiguous blocks, 7 empirical. The three correlations are 0.2, 0.5 and 0.8. |

The original fixed gate requires absolute mean at most 0.10, sample SD from 0.80 to 1.20, and coverage from 0.90 to 0.98 for the closed interval ±1.96. At ten observations only nine covered values qualify. The integer domain is computed separately for each size. Compare the 27 gates on the same draws. For the reported nominal rejection rates use the independent ideal-normal rows of `fixed`, and the separate validation rows of `calibrate`. The earlier `baseline` experiment uses a different random stream.

Bonferroni allocates 0.05/3 per component. Joint-MC searches 400 common tail probabilities. The mean uses the normal distribution, the SD uses chi-square and coverage uses the shortest contiguous binomial interval at nominal probability 0.95. Calibration uses stream 3101. Both the rejection estimate and the two-sided 95% Clopper–Pearson upper bound must be at most 0.05. Select the estimate closest to 0.05 and prefer the larger tail probability in a tie. Validate once on stream 3102. Compare full-run selected tail probabilities to `joint_tail_alpha` in the simulation configuration. The other commands use those original ideal-normal settings independently of the demo run. This ideal reference excludes uncertainty from local estimation.

The ten scenarios share base draws. Student t uses a shared chi-square draw across regions within each observation. The skewed scenario uses two latent arrays. For dependent regions use `whole_brain_mcse`, the SD of the replicate pass fraction divided by the square root of the number of brains. The retained regional binomial SE and limits describe an independence calculation. Read quantiles and exceedances across brains. Effective region counts are suppressed for unstable cells.

## With authorized data

Prepare the [control archive](data_format.md). These commands refit source models locally. Plan resources before starting. Use a distinct private output directory for each command.

```bash
python run.py history --input ../controlled/hc.npz --out ../local-history
python run.py decision --input ../controlled/hc.npz --out ../local-decisions --exhaustive
python run.py development --input ../controlled/hc.npz --out ../local-development
python run.py mechanism --full --input ../controlled/hc.npz --out ../local-mechanism
python run.py dependence --n 10 --correlation 7 --full --input ../controlled/hc.npz --out ../local-dependence
```

1. The source model uses age, sex and education, adding motion, TR and time points for non-GSR fALFF. Within each training fold, impute continuous values by medians, use a cubic age spline with four quantile knots and scale continuous design columns. Leave sex unscaled. Five-fold GroupKFold separates sites. Minimize pooled out-of-fold MSE over 0.1, 1, 10 and 100. Choose the largest near-tied penalty with relative tolerance 1e-12 and absolute tolerance 1e-15. The same folds yield the residual RMSE without a degrees-of-freedom correction. This is non-nested. Priors use out-of-fold residuals divided by RMSE. Targets use predictions from all source rows divided into residual units by the same RMSE. At RMSE ≤ 1e-12 require both source and target maximum absolute prediction errors within tolerance or stop.
2. Fit separate normal random-effects models by region for location and corrected log SD. For sample variance s² with ν = m − 1, the location sampling variance is s²/m. Subtract [digamma(ν/2) − log(ν/2)]/2 from log SD and use trigamma(ν/2)/4 for its sampling variance. The REML lower boundary can give zero heterogeneity. M2 weights local observations by between-site variance divided by total variance. Predict with point estimates. M1 uses the raw local mean and sample SD.
3. Historical comparisons use 200 site-specific permutations with ten evaluation controls and nested adaptation sizes of five and ten. Score the same predictions by all three gates. A separate M0 permutation stream uses nested evaluation samples. Compare 10 with 20 at eight sites and all four sizes on the common four sites eligible at 50. For CRPS and negative log predictive density (NLPD), apply Holm once across eight M2 versus M1 tests. M2 versus M0 is descriptive.
4. For decision validation, deterministic ranks in `src/design.py` use the original seed, namespace, site, phase and local keys. Hold out the smaller of half the site rounded down and the site size minus 15. Both modalities share draw indices. The first five adapt the models and the next ten select. Exact ties prefer M0, M1(5), M2(5) in that order. Comparisons of numerical consistency use absolute tolerance 1e-12 and relative tolerance 1e-10. All main selections are locked before scoring the holdouts. M2(15) is a direct comparator. The exploratory extension maps unchanged choices to M0, M1(15) or that same M2(15).
5. Average repeated losses within site and modality and give modalities equal weight. Use the eight paired site differences for the t interval (7 df), 10,000 paired site bootstrap samples and all 256 two-sided sign flips with slack 1e-15. Inspect site deletion, all six tie orders and fixed-model holdout deletion. The optional exhaustive calculation replaces repeated draws for minimal pools by all 3,003 partitions. The separate development command holds out each eligible source site from training and examines 50 outer draws at sizes 24 and 27. Refitting is exploratory and reports descriptive intervals without new significance tests.
6. The prior-based simulation samples source prior tuples by region. It pairs M1 and M2 at adaptation sizes 5 and 10 and evaluation sizes 10, 20 and 50. The first ten columns are reserved for adaptation, with unused columns left out. Full runs use one million regional draws. For empirical dependence, pool both 709-row development leave-one-site-out matrices after separate marginal normal scoring. Constant columns receive seeded artificial ranks. Resample whole rows at 360 regions only. The small empirical demo generates both matrices independently. Do not interpret this discrete template as a continuous Gaussian sample.

## Evidence limits

The public code adapts the scientific loops to in-memory arrays. The original process barriers and storage system are outside the package. Historical bridge calculations follow the surviving final implementation. Earlier execution snapshots for some bridge tasks and the earliest standalone ridge helper could not be verified byte for byte. Exact study numbers require controlled inputs or authorized summaries. Local tests check formulas, allocation isolation and synthetic execution. No full study rerun is implied.
