# From finite-sample calibration to model selection in multisite normative neuroimaging

How often does a calibration gate reject an ideal model when a site has few controls? Does selecting a model by its regional pass count improve predictions for other controls at the same site? This repository connects finite-sample simulations, historical predictive comparisons, an independent holdout experiment and an exploratory refitting analysis.

## Quick start

Use Python 3.12.7 and run from the repository root. The numerical dependencies in [requirements.txt](requirements.txt) match the study environment. Set one thread for each numerical library when comparing runs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python run.py calibrate
python run.py fixed
python run.py dependence --correlation 4
python run.py decision --out ../synthetic-results
python -m unittest discover -s tests -v
```

The calibration command estimates cutoffs on a small ideal-normal sample and checks them on a separate stream. The fixed command returns 290 summaries across ten scenarios, with 27 tolerances and two size-adjusted gates per scenario. The decision example generates four parcels per modality, fits both source models, makes 200 draws per target site, and reports one paired estimate across eight sites. Look for `primary.csv`, `transition_means.csv` and `refit_contrasts.csv`. Each output directory must be new and outside the code tree. Omit `--out` to print summaries only.

With the pinned environment and default synthetic seed, the example returned a G minus C CRPS difference of about 0.0102675 and a refitted C minus direct M2(15) difference of about 0.0079978. These are synthetic checks. See the [run guide](docs/reproducibility.md) for the original simulation budgets and [analysis map](docs/manuscript_mapping.md) for the endpoints and tables.

## Study design

1. Fit regional ridge models on 15 source sites. Estimate source residual scales and the distributions of site means and log standard deviations using grouped out-of-fold errors.
2. Compare the unadapted source prediction (M0), a local mean and SD (M1), and partially pooled estimates (M2) for cortical thickness and non-GSR fALFF.
3. Compare gates on the same historical predictions. Separately, use five of 15 local controls for adaptation and ten for selection. G maximizes the number of regions passing Joint-MC. C minimizes continuous ranked probability score (CRPS).
4. Evaluate the locked choices on disjoint controls. Lower loss is better. The primary contrast is G minus C. Both modalities and all eight target sites receive equal weight. The 3,200 decisions are repeated measurements within sites.
5. In the exploratory extension, keep each choice and refit its local parameters on all 15 controls. M0 stays unchanged.

## Data and scope

The code includes synthetic data generation and aggregate analysis scripts. It contains no DIRECT observations, models, empirical templates, split lists or study output tables. The real-data interface starts with [QC-passed control parcels](docs/data_format.md). Exact allocation also depends on the original private keys and ordering.

Obtain [DIRECT Phase II, Science Data Bank](https://doi.org/10.57760/sciencedb.psych.00689) directly from the provider. Follow the [consortium access instructions](https://rfmri.org/DIRECTPhase2) and submit the signed [data use agreement](https://rfmri.org/sites/default/files/DIRECT_Phase2_Data_Use_Agreement.pdf) to request archive access and phenotypes. Follow the applicable agreement on confidentiality, attribution and reporting. Keep all data and derived files in an authorized environment.

The consortium identifies [Chen et al., Science Bulletin (2025)](https://doi.org/10.1016/j.scib.2025.05.042) and [Chen et al., Psychoradiology (2022)](https://doi.org/10.1093/psyrad/kkac005) as required references. Use a separately authorized HCP-MMP1.0 atlas for parcellation. See [Glasser et al. (2016)](https://doi.org/10.1038/nature18933).

No software license has been selected. Cite the code by title and commit when reporting a reproduction.
