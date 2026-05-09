# Triangulating the Distance to IC 4725 (M25) with Gaia DR3, Main-Sequence Fitting, and the Cluster Cepheid U Sgr

## Goal
Measure the distance to the open cluster `IC 4725 / M25` using multiple steps of the distance ladder and test whether the results are mutually consistent.

The analysis was built to go beyond the senior Hyades example by combining:

- Gaia astrometric membership selection
- a color-magnitude-diagram distance fit
- a Cepheid-based comparison using `U Sgr`

## Files Produced
- Analysis script: `project-3-distances-to-clusters/analysis/ic4725_m25_distance_analysis.py`
- Raw Gaia field data: `project-3-distances-to-clusters/data/ic4725_gaia_dr3.csv`
- Membership table: `project-3-distances-to-clusters/data/ic4725_membership.csv`
- Summary numbers: `project-3-distances-to-clusters/data/ic4725_summary.json`
- Best-fit isochrone: `project-3-distances-to-clusters/data/ic4725_best_isochrone.csv`
- M25 target note: `project-3-distances-to-clusters/report/why_m25.md`

## Data And Workflow
1. Gaia DR3 field extraction was performed around the M25 center using the VizieR Gaia DR3 catalog with a `0.5 deg` radius and `G < 17.5`.
2. A quality-cleaned sample was created using astrometric and photometric cuts, including `RUWE < 1.4`.
3. Cluster membership was determined in `(parallax, pmra, pmdec)` space using a reproducible astrometric metric and then refined with a radial cut.
4. A PARSEC Gaia-band isochrone grid was downloaded with `ezpadova` and fit in `DM`, `A_V`, and age.
5. `U Sgr` was checked against the same cluster astrometric selection and used for an independent Cepheid-based distance estimate via a Gaia-band Period-Wesenheit relation.

## Sample Sizes
| Stage | Count |
| --- | ---: |
| Raw Gaia field stars | 45,187 |
| Quality-cut stars | 40,417 |
| Candidate members | 547 |
| Strict astrometric members | 481 |
| Final strict members | 436 |

The adopted radial extent from the candidate-member density profile is about `0.4375 deg`.

## Main Results
| Method | Result |
| --- | --- |
| Gaia weighted-mean parallax | `1.5088 +/- 0.0012 mas` |
| Gaia parallax distance | `662.8 +/- 6.6 pc` |
| Median Bailer-Jones photogeometric distance | `646.9 pc` |
| Best CMD fit distance modulus | `DM = 9.20` |
| Best CMD fit distance | `691.8 pc` |
| Best CMD fit extinction | `A_V = 1.55` |
| Best CMD fit age | `79.4 Myr` |
| U Sgr Cepheid PW distance | `658.4 pc` |

## Interpretation
The key result is that all three distance routes land in the same general range:

- Gaia parallax: about `663 pc`
- Bailer-Jones: about `647 pc`
- Cepheid PW: about `658 pc`
- CMD fit: about `692 pc`

This is exactly the kind of result that makes M25 scientifically valuable. The methods are not identical, but they are consistent at the level expected for real astrophysical data once reddening, calibration, and model assumptions are considered.

The most important tension is not actually the distance. It is the extinction.

Our fit prefers `A_V = 1.55`, which is:

- close to the older M25 photometric review value `A_V = 1.62`
- somewhat higher than the shared-paper value `A_V = 1.4`
- much higher than the automated literature value `A_V = 0.84`

This directly supports the scientific point highlighted in the professor-shared paper: automated cluster solutions can underestimate extinction, and that in turn can bias inferred ages upward.

## Comparison With Literature
| Source | Distance / DM | Extinction | Age |
| --- | --- | --- | --- |
| This work, Gaia parallax | `662.8 pc` | not fit directly | not fit directly |
| This work, CMD | `DM = 9.20`, `691.8 pc` | `A_V = 1.55` | `79.4 Myr` |
| This work, U Sgr Cepheid PW | `659.4 pc` | built into PW approach | not age-based |
| Shared paper (`IC 4725`) | `DM = 9.2` | `A_V = 1.4` | `85 Myr` |
| Automated literature quoted in shared paper | same `DM` comparison basis | `A_V = 0.84` | `110 Myr` |
| Older M25 review | `600 pc` | `A_V = 1.62` | `94.5 Myr` |

### Scientific Reading Of This Table
- The best-fit `DM = 9.20` matches the shared-paper distance scale almost exactly.
- The fitted extinction is higher than the automated value and closer to the manually interpreted literature values.
- The fitted age of about `79 Myr` is much closer to the shared-paper `~85 Myr` interpretation than to the automated `110 Myr` value.
- The `U Sgr` Cepheid comparison does not look like an outlier. Instead, it sits close to the Gaia parallax result and strengthens the case that M25 is a coherent distance-ladder benchmark.

## U Sgr As A Cluster Cross-Check
`U Sgr` survives the strict astrometric membership cut in this workflow. Its Gaia astrometry is consistent with the M25 member distribution and its Gaia mean photometry yields a Cepheid-based distance that agrees well with the cluster-scale astrometric distance. Its combined astrometric offset from the cluster centroid is only about `0.79 sigma` in the adopted selection metric.

This is the strongest reason to prefer M25 over Hyades for the final project report. Instead of simply comparing parallax and CMD fitting, the project can compare:

- cluster parallax distance
- cluster photometric distance
- Cepheid-based distance linked to a known cluster member

That is a much more research-like structure.

## Important Caveats
1. The formal uncertainty on the weighted-mean parallax distance is very small because the member sample is large. In practice, Gaia parallax systematics are larger than that formal error, so the parallax distance uncertainty in the final comparison includes a systematic floor.
2. The CMD fit uses a compact solar-metallicity PARSEC grid and approximate Gaia-band extinction coefficients. This is suitable for a project report, but not a precision stellar-population paper.
3. `U Sgr` is not present in the Gaia DR3 `vari_cepheid` table, so the Cepheid comparison here uses the literature period together with Gaia mean photometry and a Gaia-band Period-Wesenheit calibration, rather than a fresh time-series period fit.

## Figure Guide
The project generated the following figure set:

1. `../figures/01_sky_distribution.png`
2. `../figures/02_proper_motion.png`
3. `../figures/03_distance_histograms.png`
4. `../figures/04_cmds.png`
5. `../figures/05_absolute_cmd.png`
6. `../figures/06_radial_density.png`
7. `../figures/07_inner_outer_cmd.png`
8. `../figures/08_membership_sensitivity.png`
9. `../figures/09_membership_sensitivity.png`
10. `../figures/10_dm_av_heatmap.png`
11. `../figures/11_age_av_heatmap.png`
12. `../figures/12_cmd_bootstrap_histograms.png`
13. `../figures/13_cmd_bootstrap_scatter.png`
14. `../figures/14_u_sgr_membership_panels.png`
15. `../figures/15_u_sgr_astrometric_offsets.png`
16. `../figures/16_distance_comparison.png`
17. `../figures/17_literature_comparison.png`

## Key Plots

### Sky Distribution
![Sky distribution](../figures/01_sky_distribution.png)

### Proper-Motion Selection
![Proper motion](../figures/02_proper_motion.png)

### CMD And Best-Fit Isochrone
![CMDs](../figures/04_cmds.png)

### Fit Diagnostics
![DM-Av heatmap](../figures/10_dm_av_heatmap.png)

### U Sgr Membership Panels
![U Sgr membership](../figures/14_u_sgr_membership_panels.png)

### Final Distance Comparison
![Distance comparison](../figures/16_distance_comparison.png)

## Bottom Line
M25 works exactly as hoped.

It gives a project that is much more sophisticated than a standard Hyades reproduction while still remaining feasible:

- the cluster is clean enough to analyze with Gaia DR3
- the literature is rich enough for real scientific comparison
- the extinction story is nontrivial
- the Cepheid `U Sgr` adds a genuine distance-ladder cross-check

If this were turned into the final submission, the strongest narrative would be:

**M25 is a well-studied open cluster whose Gaia parallax distance, CMD-based distance, and cluster-Cepheid comparison are broadly consistent, while the extinction fit supports the claim that manual astrophysical interpretation can outperform automated catalog solutions in reddened clusters.**
