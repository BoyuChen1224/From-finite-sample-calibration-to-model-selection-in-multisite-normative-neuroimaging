# Authorized input contract

The entry point is one local NumPy NPZ file of healthy controls after joint quality control. Each row must refer to the same person across all arrays. Retain the provider's within-site order for historical permutations. Use the original order of the 23 site codes, with the two-letter prefix IS and a three-digit ordinal. The eight target ordinals are specified in `configs/design.json`. All other sites supply the training data. The file is loaded with `allow_pickle=False`.

| Array | Shape and type | Meaning |
|---|---|---|
| subject_hash | N Unicode strings | Unique, stable local pseudonyms. Never share keys or crosswalks. |
| site | N Unicode strings | Original study site code, also used in the randomization keys |
| age, education | Each N numeric | Age and education in years |
| sex | N numeric | Complete provider coding, 1 or 2 |
| mean_fd | N numeric | Jenkinson mean framewise displacement in mm |
| tr, timepoints | Each N numeric | Positive repetition time in the provider's original units and number of time points |
| thickness | N × 360 float64 | Mean cortical thickness by parcel, in mm |
| falff | N × 360 float64 | Mean non-GSR fALFF by parcel |

Use exactly these fields. Do not include patient records, clinical scores or raw identifiers. Use `numpy.savez(path, **arrays)` in the authorized environment. The reader checks alignment dimensions, unique keys, finite values, study totals, acquisition and selected QC fields. A single combined archive cannot detect upstream misalignment of rows.

## Upstream preparation

- Join the healthy-control phenotype, acquisition and motion records locally to both hemispheres of each modality. Require finite covariates, valid sex encoding, positive TR and at least 100 time points. Require finite motion summaries, maximum absolute translation at most 3 mm and rotation at most 3 degrees across axes, and Jenkinson mean FD at most 0.20 mm.
- Use fsaverage5 thickness and the non-GSR fALFF surface product (fALFF_FunSurfWC). Require all four finite arrays with 10,242 vertices per hemisphere. Compute arithmetic means in float64 within the matching hemisphere and local label, in HCP-MMP1.0 global order 1 through 360. See `parcel_mean` in `src/normative.py`. Atlas acquisition and file conversion are external steps.
- Keep all columns for source fitting. The expected estimable sets are 360 thickness columns and 359 fALFF columns. The latter excludes one-based column 120 after the source scale check. The initial fixed-gate calculation counted a degenerate column as a failure. Later scores, gate comparisons and decisions use the estimable subset. The historical dependence template retains all 360 columns.
- The study used 1,291 controls, including 709 source and 582 target controls. A total of 284 target controls were held out, leaving 298 available locally. Matching totals alone cannot verify individual identity. New local pseudonyms permit a fresh allocation under the same design. Exact reproduction requires the original private pseudonyms or their authorized derivation, the same order and QC decisions. The public package does not provide the private namespace.

Use private storage for inputs, intermediate arrays and all locally generated results, including small-cell and site summaries. The example generator uses separate artificial keys and independent random parameters.
