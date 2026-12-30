# Analysis map

Use the endpoint names below to locate results. Numbered links remain unverified for all seven main figures, four main tables, six supplementary figures and 35 supplementary tables. No figure numbering or final panel rendering is inferred.

| Method or result | Source in src/ | Command after python run.py | Input | Output or check |
|---|---|---|---|---|
| Ridge, out-of-fold residual scale and REML | normative.py, pipeline.py | decision | QC parcels or synthetic controls | Source predictions and prior tuples in memory |
| Initial fixed gate and violation scores | scores.py, mechanism.py | baseline | Simulated distributions | baseline.csv |
| Integer domains, Bonferroni, Joint-MC | calibration.py, simulation.py | calibrate | Independent normal draws | search.csv, thresholds.csv |
| Original gate and tolerance surface | calibration.py, simulation.py | fixed | Common draws for 27 fixed gates | fixed.csv, filter ideal_normal and independent |
| Dependence and whole-brain tails | calibration.py, simulation.py | dependence | Parametric draws or development template | dependence.csv, fraction quantiles and whole-brain MCSE |
| Adaptation bias and proper scores | mechanism.py | mechanism | Source priors or synthetic estimates | mechanism.csv, subtract M1 from M2 within matched cells |
| Historical fixed predictions and evaluation size | history.py | history | Original within-site order | gate_sites.csv, gate_contrasts.csv, ladder_sites.csv, ladder_contrasts.csv |
| Eight historical tests | history.py, scores.py | history | Site-level CRPS and NLPD | proper_sites.csv, proper_comparisons.csv |
| Holdout selection and primary contrast | design.py, selection.py, inference.py | decision | Matched control arrays | strategy_means.csv, primary.csv, site_effects.csv |
| Disagreement and sensitivity | inference.py | decision --exhaustive | Locked choices and losses | transitions.csv, transition_means.csv, opportunity.csv, tie_means.csv, leave_site_out.csv, holdout_influence.csv, exhaustive_replacement.csv |
| Development stability | pipeline.py, inference.py | development | Authorized source controls | development_splits.csv, development_stability.csv |
| Exploratory refit | refit.py | decision | Same draws, choices and holdouts | refit_strategy_scores.csv, refit_contrasts.csv, refit_contributions.csv, refit_transitions.csv, refit_decomposition.csv, refit_site_effects.csv, refit_leave_site_out.csv |

Append `--out` and a new directory for CSV files. See [reproduction guide](reproducibility.md) for input flags. For primary summaries choose `modality=equal` and `layout=main` where present. Never sum the combined modality rows together with their components. The signed contribution of a transition equals its frequency times its conditional mean difference. Divide by the net G minus C contrast to obtain its percentage when the denominator is nonzero. For gap reduction use one minus the ratio of the refitted to original C minus M2(15) contrasts. Keep unrounded estimates until the final display.
