#set page(margin: (x: 1.7cm, y: 1.8cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

= Dust Temperature and Column Density Report

In this report, I present the Herschel-based modified-blackbody analysis of the Sh2-104 field using the four available continuum bands at `160`, `250`, `350`, and `500` micron. The main products are dust-temperature and column-density maps together with diagnostics for flux preservation, fit quality, uncertainty behavior, and threshold sensitivity. The accepted baseline map contains `687` fitted pixels spanning `15.08-39.39` K in dust temperature and `5.52 times 10^20 - 5.42 times 10^21 cm^-2` in column density. Because the fitted map extent is sensitive to the adopted `500` micron threshold, the strongest scientific conclusion is robust map characterization with explicit quality controls rather than an over-detailed physical interpretation of every pixel.

= Methodology

I followed the workflow below from the supplied Herschel FITS files to the final temperature and column-density products and supporting diagnostics.

== Input Maps and Unit Harmonization

1. I used the four Herschel input maps stored under `data/original/`, corresponding to the PACS `160` micron band and the SPIRE `250`, `350`, and `500` micron bands.

2. I converted each band to a common surface-brightness unit of `Jy/sr` before any cross-band comparison. For the PACS `160` micron map, which is stored in `Jy/pixel`, the conversion used the header pixel area. For the three SPIRE maps, which are stored in `Jy/beam`, the conversion used the adopted beam solid angles recorded in `outputs/qc/metadata_summary.json`.

3. The resulting beam solid angles were `1.10318 times 10^-8 sr` at `250` micron, `1.95385 times 10^-8 sr` at `350` micron, and `4.24093 times 10^-8 sr` at `500` micron. These values are consistent with the beam-area values cited in the original project material.

== Beam Matching, Reprojection, and Cropping

4. Because the four Herschel bands do not share the same angular resolution, I convolved the `160`, `250`, and `350` micron maps to the `500` micron beam using the supplied kernels under `data/kernels/`. I kept the `500` micron map as the common-resolution target.

5. I then reprojected the convolved `160`, `250`, and `350` micron maps onto the `500` micron WCS and shape so that every fitted pixel corresponded to the same sky location across all four bands.

6. I cropped all four bands to the same target-centered square field using a center of `RA = 304.4188516 deg`, `Dec = 36.76957 deg`, and a crop radius of `8.5` arcmin. This preserved a common fitting region while avoiding the need to interpret the full original frames.

7. As a convolution-quality diagnostic, I compared the total finite-pixel flux before and after beam matching. The final flux ratios remain close to unity: `1.0000089` for PACS `160`, `0.9999498` for SPIRE `250`, and `0.9996952` for SPIRE `350`. These ratios indicate that the local implementation preserves flux much better than the larger intermediate losses shown in the PDF screenshots, likely because the modern workflow handles missing values and boundaries more conservatively.

== Modified-Blackbody Fitting and Acceptance Threshold

8. I fitted a single-temperature modified blackbody to each valid pixel using the four wavelengths `160`, `250`, `350`, and `500` micron. The working model is

   $I_nu = mu m_H kappa_0 N(H_2) (nu / nu_0)^beta B_nu(T_d),$

   with `beta = 1.8`, `kappa_0 = 0.01`, `mu = 2.8`, and `nu_0 = 1000 GHz`, matching the assumptions summarized in the original report.

9. The fit bounds were `5-70` K in dust temperature and `10^15 - 10^27 m^-2` in column density before conversion to `cm^-2` for reporting. A pixel had to have at least three valid bands and pass the baseline `500` micron intensity threshold of `3.10 times 10^7 Jy/sr` in order to enter the accepted final science mask.

10. I recorded not only the fitted `T_d` and `N(H_2)` values but also reduced chi-square, residual RMS, valid-band count, fit status, and Monte Carlo uncertainty estimates. The uncertainty model used calibration fractions of `10%` at `160` micron and `7%` at `250`, `350`, and `500` micron, combined with a local noise-floor estimate from each cropped band.

   Mathematically, for each band I assigned a flux uncertainty of the form

   $sigma_lambda = sqrt((f_("cal",lambda) I_lambda)^2 + sigma_("noise",lambda)^2),$

   where $f_("cal",lambda)$ is the adopted fractional calibration term and $sigma_("noise",lambda)$ is the band-specific noise floor in `Jy/sr`. For each accepted pixel, I then generated `12` perturbed flux vectors,

   $I_lambda^(k) = I_lambda + epsilon_lambda^(k), quad epsilon_lambda^(k) ~ N(0, sigma_lambda^2),$

   re-fitted the modified-blackbody model to each realization, and took the parameter uncertainties from the scatter of the recovered solutions. In practice, the reported `1-sigma` uncertainty is the sample standard deviation of the Monte Carlo results, for example

   $sigma_(T_d) = sqrt((1)/(n-1) sum_(k=1)^n (T_d^(k) - overline(T_d))^2),$

   with an analogous expression for $N(H_2)$. Scientifically, this step propagates plausible measurement-space perturbations through the nonlinear modified-blackbody fit, so the uncertainty maps quantify how strongly the inferred temperature and column density would move if the same pixel were re-measured with the same noise and calibration budget.

== Sensitivity Checks

11. I also repeated the map-acceptance step using threshold factors of `0.8`, `1.0`, and `1.2` relative to the baseline `500` micron cutoff. This sensitivity study tests how strongly the final fitted area depends on the threshold policy.

= Results

== Processing Summary

I summarize the final baseline map solution below.

#table(
  columns: 5,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Quantity], [Value], [Quantity], [Value], [Comment],
  [Accepted fits], [687], [Low-signal pixels], [4642], [baseline threshold applied],
  [Optimizer failures], [0], [Insufficient-band failures], [0], [all accepted fits use stable four-band inputs],
  [Temperature range], [`15.08-39.39 K`], [Column-density range], [`5.52e20-5.42e21 cm^-2`], [accepted science mask only],
  [Median temperature], [`25.69 K`], [Median column density], [`1.59e21 cm^-2`], [accepted science mask only],
)

These numbers show that the baseline solution is not driven by widespread optimizer failures. The main control on map extent is the `500` micron signal threshold rather than numerical instability in the fit itself.

== Final Output Inventory

I summarize the main reduction, fitting, and diagnostic products below.

#table(
  columns: 3,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Product], [Location], [Role],
  [Main QC map figure], [`outputs/maps/td_nh2_qc_maps.png`], [primary science and QC overview],
  [Example pixel fit], [`outputs/plots/example_pixel_fit.png`], [representative fit diagnostic],
  [Threshold sensitivity plot], [`outputs/plots/threshold_sensitivity.png`], [robustness diagnostic],
  [Fit coverage plot], [`outputs/plots/fit_coverage.png`], [accepted-mask diagnostic],
  [Machine-readable run summary], [`outputs/qc/run_summary.json`], [all quoted values and diagnostics],
  [Flux-conservation table], [`outputs/qc/flux_summary.csv`], [convolution support diagnostic],
  [Metadata summary], [`outputs/qc/metadata_summary.json`], [unit conversion and input summary],
)

== Main Science Maps

The combined science and quality-control map panel is shown below.

#figure(
  image("outputs/maps/td_nh2_qc_maps.png", width: 92%),
  caption: [Dust-temperature, column-density, uncertainty, and fit-quality products for the accepted Sh2-104 solution. The left panels show the main science maps, while the right panels show the corresponding uncertainty and residual-quality context needed to interpret those maps conservatively.]
)

The accepted baseline map spans `15.08-39.39 K` in fitted dust temperature and `5.52e20-5.42e21 cm^-2` in fitted column density. The corresponding median values are `25.69 K` and `1.59e21 cm^-2` respectively.

== Example Pixel Fit

An example fit at pixel `(23, 45)` is shown below.

#figure(
  image("outputs/plots/example_pixel_fit.png", width: 72%),
  caption: [Modified-blackbody fit at example pixel `(23, 45)`. This panel shows the fitted spectral energy distribution together with residual and uncertainty diagnostics for one accepted pixel.] 
)

= Analysis and Discussion

== Map-Level Interpretation

Across the field, the fitted temperatures and column densities are not uniform. The accepted pixels span a broad temperature range from about `15` K to nearly `39.4` K and a column-density range from about `5.5e20` to `5.4e21 cm^-2`. The median values of `25.69 K` and `1.59e21 cm^-2` show that the accepted field is neither dominated by only the hottest pixels nor restricted to only the densest structures.

The most defensible interpretation is therefore that the Sh2-104 field contains meaningful spatial variation in dust temperature and line-of-sight column density across the accepted region. However, I do not attempt a more detailed physical segmentation of substructures, because that would require stronger external constraints than are available in the present workflow.

== Threshold Sensitivity

The threshold-sensitivity results provide the clearest quantitative robustness check on the accepted map extent. When the `500` micron threshold is lowered to `0.8` times the baseline value, the accepted fit count increases from `687` to `984`. When the threshold is raised to `1.2` times the baseline value, the accepted fit count decreases to `501`.

At the same time, the higher-signal central region remains stable. This shows that the threshold primarily changes the spatial coverage of the accepted map rather than forcing a qualitatively different solution in the better-constrained part of the field.

== Fit Quality and Uncertainty Behavior

The reduced-chi-square summary for accepted pixels ranges from about `0.00019` to `2.65`, with a median of about `0.309`. The residual RMS summary ranges from about `6.38e4 Jy/sr` to `4.25e7 Jy/sr`, with a median of about `2.68e6 Jy/sr`. These values show that the single-temperature modified-blackbody model is not exact at every pixel, but it remains generally well behaved across the accepted region.

The Monte Carlo uncertainty products add a layer of interpretation that is absent from the original Colab/PDF workflow. For the accepted science mask, the median temperature uncertainty is about `2.82 K`, and the median column-density uncertainty is about `5.08e20 cm^-2`. These are parameter-space uncertainties: they are not the map-to-map scatter of neighboring pixels, and they are not simply the residual RMS of the fit. Instead, they estimate the expected `1-sigma` spread in recovered `T_d` and `N(H_2)` for a given pixel under repeated noisy realizations of the same four-band measurement. This makes it possible to distinguish well-constrained and weakly constrained regions instead of treating every fitted pixel as equally secure.

= Quality and Limitations

The main strengths of this run are straightforward.

1. The convolution flux-ratio checks remain very close to unity, which supports the local beam-matching implementation.

2. The accepted baseline solution contains `687` successful fits with no optimizer failures in the accepted set.

3. The final product set includes explicit fit-quality, uncertainty, threshold-sensitivity, and coverage diagnostics rather than only the final `T_d` and `N(H_2)` maps.

The main limitations are also clear.

1. The accepted map extent depends on the `500` micron threshold policy, as shown by the change from `984` accepted pixels at `0.8` times the baseline threshold to `501` at `1.2` times the baseline threshold.

2. The fitted model is a single-temperature, fixed-`beta` modified blackbody. This is a standard and useful approximation, but it is still an approximation.

3. The local convolution diagnostics do not reproduce the larger intermediate flux losses shown in the original PDF screenshots. The modern implementation appears to preserve flux more effectively, but that means the local intermediate products should not be described as an exact numerical copy of those legacy screenshots.

4. The report supports map characterization, quality assessment, and robustness analysis, but it does not support a more detailed physical decomposition of the field than the present data and assumptions can justify.

Taken together, these points support a robust local reproduction of the intended dust-mapping workflow, together with a more explicit scientific account of where the fitted results are stable and where they remain threshold- or model-dependent.

= Diagnostics

The figures in this section provide the main support diagnostics for the final interpretation.

== Threshold and Coverage Diagnostics

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("outputs/plots/threshold_sensitivity.png", width: 100%),
    image("outputs/plots/fit_coverage.png", width: 100%),
  ),
  caption: [Support diagnostics for report-level interpretation. Left: threshold-sensitivity summary showing how accepted fit count and median fitted quantities vary with the `500` micron cutoff. Right: accepted fit-coverage mask, showing where the `687` baseline accepted pixels lie spatially within the cropped field.] 
)

== Science and Fit Diagnostics

#figure(
  grid(
    columns: (2fr, 1fr),
    gutter: 10pt,
    image("outputs/maps/td_nh2_qc_maps.png", width: 100%),
    image("outputs/plots/example_pixel_fit.png", width: 100%),
  ),
  caption: [Main science and fit diagnostics. Left: the combined map panel containing `T_d`, `N(H_2)`, uncertainty, and residual-quality information. Right: an example pixel fit shown as a representative local fit diagnostic.] 
)

== Reproducibility Files

The generated products themselves provide the complete evidence trail for the final result:
- `outputs/qc/run_summary.json` records the uncertainty assumptions, threshold sensitivity, map summaries, and report-supporting plot paths.
- `outputs/qc/flux_summary.csv` records the pre- and post-convolution flux totals used for beam-matching quality checks.
- `outputs/qc/metadata_summary.json` records the input-map units, shapes, beam solid angles, and conversion summary.

Together, these files make the report reproducible without requiring manual reconstruction of hidden intermediate values.

= Conclusion

In summary, I produced a consistent local solution for the Sh2-104 field, with `687` accepted fitted pixels at the baseline threshold and fitted ranges of `15.08-39.39 K` in dust temperature and `5.52e20-5.42e21 cm^-2` in column density. The added uncertainty, fit-quality, threshold-sensitivity, and coverage diagnostics make the final products scientifically stronger than a bare two-map output alone. The appropriate conclusion is therefore a robust dust-temperature and column-density mapping result with explicit quality controls, rather than an overinterpreted physical model of every spatial feature in the field.
