#set page(margin: (x: 1.7cm, y: 1.8cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

= BL Lac Differential Photometry Report

In this report, I present the reduction and differential-photometry analysis of BL Lac data obtained in August 2020. The main products are nightly and combined differential light curves for `20200824` and `20200825`, together with diagnostics for reference-star behavior, instrumental trends, and calibrated image quality. The data show clear intra-night variability relative to the ensemble reference stars, but the time coverage is too short to justify fitting a physical or periodic model to either nightly sequence.

= Methodology

I followed the workflow below from the raw nightly directories to the final light-curve products and supporting diagnostics.

== Data Discovery and Night Selection

1. I first scanned the `data/` directory for nightly subdirectories with `yyyymmdd` names and then searched each night for `bias`, `dark`, `flat`, and science-image folders. This established which nights could be processed uniformly and which had to be skipped.

2. I loaded all FITS frames through a common reader that also sanitizes outdated header keywords before reuse. In particular, I converted `RADECSYS` to `RADESYSa` and added `MJD-OBS` from `DATE-OBS` where needed so that WCS handling and calibrated output headers remained clean and standards-compliant.

3. I treated the first discovered night, `20200819`, as the fallback flat source because it contains flat files even though it lacks the full calibration set needed to produce a final BL Lac light curve of its own.

== Calibration Products and Flat-Fallback Strategy

4. For each night with usable calibration data, I created a master bias frame by median-combining all valid bias images. This removes the detector zero level.

5. I created a master dark in counts per second by subtracting the master bias from each dark frame, dividing by exposure time, and then median-combining the corrected dark stack. Expressing the dark this way makes the correction portable across science frames with the same detector but different exposure lengths.

6. I created a normalized master flat by bias- and dark-correcting the flat frames, combining them, and then dividing the result by its median valid level. The science-frame calibration follows

   $I_("cal") = (I_("raw") - I_("bias") - t_("exp") I_("dark")) / I_("flat").$

7. Inside the completed pipeline path, the final science nights did not use their own dedicated flat products, so I used the `20200819` flat files as the fallback flat source for both `20200824` and `20200825`. Bias and dark products were still built from the science night being reduced. This fallback-flat choice is one of the main practical limitations of the final reduction.

== Aperture Definitions and Source List

8. I parsed `source/data_and_python_codes/RefStar_BLLac.reg` to obtain the sky coordinates and aperture/annulus sizes for four sources: the target `BL-Lac` and the three reference stars, `ref-A`, `ref-B`, and `ref-C`.

9. I used these aperture definitions directly in the modern pipeline rather than the legacy scripts, which kept the final measurement chain in one place and made it easier to inspect.

== Frame-Level Photometry and Ensemble Construction

10. For each calibrated BL Lac science frame, I performed aperture photometry with a circular source aperture and a local background annulus. From the background-subtracted net flux, I computed the instrumental magnitude of each source and propagated the measurement uncertainty.

11. I wrote every source measurement to `outputs/tables/frame_photometry.csv`, including `JD` and `MJD`, the source ID, calibrated-frame path, net flux and net-flux uncertainty, instrumental magnitude and instrumental-magnitude uncertainty, quality flag, and calibrated preview path.

12. I formed the ensemble reference magnitude as the mean instrumental magnitude of the valid reference stars, and I computed the differential magnitude as

   $m_("diff") = m_("target") - <m_("ref")>.$

13. I propagated the target and ensemble-reference magnitude uncertainties into the final `differential_mag_err` values in the nightly and combined light-curve tables. I also carried both `JD` and `MJD` into the machine-readable outputs while presenting the final figures on the MJD axis.

== Final Differential-Light-Curve Products

14. I wrote the nightly and combined differential light curves to:
   - `outputs/tables/differential_light_curve_20200824.csv`
   - `outputs/tables/differential_light_curve_20200825.csv`
   - `outputs/tables/differential_light_curve_20200824_20200825.csv`

15. I wrote matching plots under `outputs/plots/`, calibrated FITS frames under `outputs/calibrated/`, calibrated PNG previews under `outputs/calibrated_png/`, and a machine-readable summary to `outputs/reports/pipeline_summary.json`.

16. I also derived additional support diagnostics from the generated tables:
   - `outputs/tables/nightly_variability_summary.csv`
   - `outputs/tables/reference_star_stability_by_night.csv`
   - `outputs/plots/reference_star_stability_by_night.png`
   - `outputs/plots/target_vs_ensemble_trends_by_night.png`

= Results

== Processing Summary

The pipeline discovered four date directories in total, but only two of them yielded final BL Lac differential light curves. The night-by-night summary is:

#table(
  columns: 5,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Night], [Role], [Status], [Points], [Flat Source],
  [20200819], [fallback-flat source], [no science light curve], [0], [self],
  [20200824], [science night], [used], [16], [20200819 fallback],
  [20200825], [science night], [used], [17], [20200819 fallback],
  [20200830], [science night], [skipped: missing bias/dark], [0], [-],
)

The final run produced 33 differential-light-curve points in total and 132 individual source-photometry rows in `outputs/tables/frame_photometry.csv`. This is exactly consistent with 33 processed science frames times 4 measured sources per frame. All 132 source measurements were flagged `OK`, so the final differential light curves are not driven by obviously failed aperture extractions.

== Final Output Inventory

I summarize the main reduction and analysis products below.

#table(
  columns: 3,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Product], [Location], [Role],
  [Nightly light-curve plots], [`plots/`], [primary science figures],
  [Nightly and combined light-curve CSVs], [`tables/`], [final science tables],
  [Frame photometry table], [`tables/frame_photometry.csv`], [per-frame evidence trail],
  [Reference-star stability table], [`tables/reference_star_stability_by_night.csv`], [support diagnostic],
  [Nightly variability summary], [`tables/nightly_variability_summary.csv`], [compact quantitative summary],
  [Calibrated FITS frames], [`calibrated/<date>/`], [reduced image products],
  [Calibrated PNG previews], [`calibrated_png/<date>/`], [quick-look diagnostics],
  [Pipeline summary JSON], [`pipeline_summary.json`], [machine-readable run summary],
)

== Nightly Light Curves

The nightly quantitative summary from `outputs/tables/nightly_variability_summary.csv` is:

#table(
  columns: 6,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Night], [Points], [Duration (hr)], [Peak-to-Peak (mag)], [Mean $sigma$ (mag)], [Span / Mean $sigma$],
  [20200824], [16], [1.830], [0.0428], [0.00203], [21.12],
  [20200825], [17], [1.751], [0.0911], [0.00256], [35.55],
)

These numbers show that both nights contain variability well above the formal point-to-point uncertainty scale, and that `20200825` is the more strongly variable of the two.

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("outputs/plots/differential_light_curve_20200824.png", width: 100%),
    image("outputs/plots/differential_light_curve_20200825.png", width: 100%),
  ),
  caption: [Nightly BL Lac differential light curves for `20200824` and `20200825`, plotted on the MJD axis. The plotted points include propagated magnitude uncertainties and are presented without any fitted model overlay, because these short nightly segments do not support a reliable physical waveform fit.]
)

== Combined Light Curve

The combined two-night light curve is shown below.

#figure(
  image("outputs/plots/differential_light_curve_20200824_20200825.png", width: 88%),
  caption: [Combined differential light curve for `20200824` and `20200825`, plotted on the MJD axis and showing the two-night offset and the different night-scale behavior of the target relative to the ensemble reference stars.]
)

= Analysis and Discussion

== Night 20200824

On `20200824`, the differential magnitude ranges from about `-1.058` to `-1.015`, for a total span of about `0.0428` mag over about `1.83` hours. The curve is not flat: it shows a shallow night-scale trend with smaller local fluctuations superimposed on it. The mean uncertainty per point is only about `0.0020` mag, so the observed structure is substantially larger than the formal point noise.

This night supports a clear detection of intra-night variability, but not a strongly structured waveform. The time coverage and the lack of repeated structure are not sufficient to justify a periodic or physical model fit.

== Night 20200825

On `20200825`, the differential magnitude ranges from about `-0.737` to `-0.646`, for a total span of about `0.0911` mag over about `1.75` hours. This is more than twice the peak-to-peak amplitude of `20200824`, while the average uncertainty remains only about `0.0026` mag.

The shape is qualitatively different as well. Instead of a mild night-scale trend, `20200825` shows a much stronger overall drift with a partial reversal. The sequence is visually asymmetric and does not resemble a clean single-cycle sinusoid. The most defensible interpretation is therefore strong intra-night variability rather than a well-constrained physical waveform.

== Night-to-Night Comparison

The combined light curve shows that the `20200825` sequence sits at a substantially different differential-magnitude level from the `20200824` sequence. Because the analysis is based on differential photometry rather than a full absolute calibration to a catalog magnitude scale, I interpret this as a change in the target brightness relative to the ensemble reference over the observing interval rather than as a direct absolute-magnitude statement.

An important point is that the two nights are not merely offset copies of the same short pattern. `20200824` shows a lower-amplitude night with a span of only about `0.043` mag, while `20200825` shows a stronger night with a span of about `0.091` mag. This supports the conclusion that the target behavior changed meaningfully from one night to the next.

== Reference-Star Stability

The reference-star stability diagnostics clarify what the differential measurement is removing. The table `outputs/tables/reference_star_stability_by_night.csv` shows that the reference stars are not constant in raw instrumental magnitude over the night. For example, on `20200824` the peak-to-peak instrumental-magnitude ranges of the three reference stars are about `0.310`, `0.344`, and `0.305` mag, while on `20200825` they are about `0.243`, `0.233`, and `0.254` mag.

This is not evidence that the reference stars themselves are intrinsically varying on that scale. Instead, it shows that the raw instrumental magnitudes absorb strong common-mode effects such as transparency changes, airmass evolution, and other night-dependent throughput variations. That is exactly why the ensemble differential-photometry step is necessary.

== Target Versus Ensemble Trends

The target-versus-ensemble diagnostic plot shows that the target instrumental magnitude and the ensemble reference magnitude both move substantially over the night. Their shared motion is consistent with common-mode observing conditions, while the differential light curve isolates the residual brightness behavior of BL Lac relative to the reference ensemble.

I therefore treat the differential curve as the main science product, while the instrumental-magnitude trend plots serve as support diagnostics. They strengthen the interpretation by showing that the final differential variability is not simply a raw instrumental drift copied directly from the image sequence.

= Quality and Limitations

The main strengths of this run are straightforward. Both science nights produced complete nightly light curves, no science frames were skipped after the final calibration and target-selection steps, and all 132 source measurements in `frame_photometry.csv` were flagged `OK`. The diagnostic tables and plots are therefore built on a complete final measurement set.

The main limitations are also clear.

1. Both science nights used fallback flats from `20200819` rather than their own dedicated flat products inside the final workflow. This is a practical limitation of the available calibration set and could contribute low-level systematics.

2. The total nightly coverage is short: only about `1.8` hours for `20200824` and `1.75` hours for `20200825`. That is enough to demonstrate intra-night variability, but not enough to establish periodicity or a physical model.

3. The results are differential rather than absolutely calibrated magnitudes. This is the correct quantity for the present workflow, but it means the curves should not be overinterpreted as direct catalog-magnitude light curves.

4. Two discovered nights (`20200819` and `20200830`) do not contribute final science light curves because they are missing the full calibration requirements for the same modern reduction path.

Taken together, these factors support a robust detection of relative brightness variation in BL Lac across the two usable nights, but they do not support a more detailed physical interpretation than the data can justify.

= Diagnostics

The figures in this section provide the main support diagnostics for the final interpretation.

== Light-Curve Support Diagnostics

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("outputs/plots/reference_star_stability_by_night.png", width: 100%),
    image("outputs/plots/target_vs_ensemble_trends_by_night.png", width: 100%),
  ),
  caption: [Support diagnostics derived from the existing photometry tables. Left: reference-star instrumental-magnitude behavior by night on the MJD axis. Right: target instrumental magnitude and ensemble reference magnitude by night on the MJD axis. Together these plots show why the differential light curve, rather than the raw instrumental trends alone, is the correct science product to interpret.]
)

== Calibrated Science-Frame Previews

The calibrated preview figures below document the reduced inputs using frames from the beginning and end of each usable night. These quick-look images are not the primary science result, but they are useful for visually checking the calibrated data products.

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("outputs/calibrated_png/20200824/BL-Lacertae-20200824@153717-R_Astrodon_2018_calibrated.png", width: 100%),
    image("outputs/calibrated_png/20200824/BL-Lacertae-20200824@172710-R_Astrodon_2018_calibrated.png", width: 100%),
  ),
  caption: [Representative calibrated science-frame previews for `20200824`, shown from the beginning and end of the usable sequence. These frames document the calibrated image inputs on which the aperture photometry and final differential light curve are based.]
)

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("outputs/calibrated_png/20200825/BL-Lacertae-20200825@160118-R_Astrodon_2018_calibrated.png", width: 100%),
    image("outputs/calibrated_png/20200825/BL-Lacertae-20200825@174625-R_Astrodon_2018_calibrated.png", width: 100%),
  ),
  caption: [Representative calibrated science-frame previews for `20200825`, shown from the beginning and end of the usable sequence. These frames provide the same quick-look documentation for the second final science night.]
)

== Reproducibility Files

The generated products themselves provide the complete evidence trail for the final result:
- `outputs/reports/pipeline_summary.json` records night discovery, skipped nights, fallback-flat usage, counts, and output paths.
- `outputs/tables/frame_photometry.csv` records the per-source, per-frame photometry measurements and quality flags.
- `outputs/tables/reference_star_stability_by_night.csv` and `outputs/tables/nightly_variability_summary.csv` summarize the support diagnostics used in this report.

Together, these files make the report reproducible without requiring any manual reinterpretation of hidden intermediate steps.

= Conclusion

In summary, I produced complete differential light curves for `20200824` and `20200825`, with 16 and 17 usable points respectively, while the other discovered nights were excluded because they did not satisfy the same calibration requirements. The final curves show clear intra-night variability relative to the ensemble reference stars, and the supporting diagnostics show that differential photometry is the correct quantity to interpret. The main limitations are the fallback-flat strategy, the short nightly coverage, and the single-band nature of the dataset; accordingly, the appropriate conclusion is variability detection and characterization rather than a fitted physical model.
