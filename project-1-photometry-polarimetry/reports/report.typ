#set page(margin: (x: 1.7cm, y: 1.8cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

= CepA6 Polarimetry Report

In this report, I present my full analysis workflow for CepA6 imaging polarimetry and the final results I obtained from my manual long-exposure labels. I use a step-by-step format to explain what I did, why I made each choice, and how I evaluated data quality. I then include the additional analyses requested for all manual-long stars: radial profiles, FWHM, ellipticity, 2D stellar profiles, seeing versus diffraction limit, and aperture-dependent flux extraction.

= Methodology

I followed the workflow below from raw data loading to final polarimetric outputs.

1. I loaded all bias and science FITS files and grouped science frames by half-wave plate angle (`p1`, `p2`, `p3`, `p4`) and exposure type. I focused this main analysis on long exposures.

2. I created a master bias frame and subtracted it from all science images. This gave me calibrated frames for each plate angle.

3. I aligned long exposures plate-by-plate and stacked them to improve signal-to-noise. I checked the stacked images visually before moving forward.

4. I detected sources and computed source-shape quantities (including FWHM-like metrics) on each stacked plate. This gave me a quality baseline for PSF behavior.

5. I manually labeled ordinary and extraordinary beam coordinates for each star across all four plate angles using my label file (`tables/manual_pair_labels.csv`). I used these coordinates as the authoritative inputs, because automatic pairing can fail in this field.

6. For each labeled E/O pair and each plate angle, I performed aperture photometry with local background handling and computed:
- beam fluxes $I_E$ and $I_O$,
- ratio observable $R(alpha) = (I_E - I_O)/(I_E + I_O)$,
- propagated uncertainty $sigma_{R(alpha)}$.

7. For each star, I fit the four-angle $R(alpha)$ sequence with a sinusoidal model including an additive offset term. From that fit I extracted polarization fraction $P$, polarization angle $theta$, offset $C$, and fit-quality terms including $chi^2_("red")$.

8. I evaluated fit reliability with consistency diagnostics (null behavior, reciprocal checks, and fit quality). Using these diagnostics, I flagged stars into good or poor quality and interpreted results accordingly.

9. I generated supporting visual diagnostics (fit plots, vector map, plate checks) and stored analysis tables under `tables/modes/manual_long/`.

This sequence is the exact path I used for the manual-long results reported below.

= Four Analysis Modes and How Automatic Pairing Works

For clarity, I used four analysis modes in this project:
- manual-long: long-exposure stacks with my manual E/O labels,
- auto-long: long-exposure stacks with automatic source pairing,
- auto-short: short exposures with automatic source pairing,
- manual-short: short exposures with my manual E/O labels.

In my workflow, the automatic method does not guess polarization directly from a single global step. Instead, it follows a sequence. First, it detects point sources on each plate image and builds candidate O/E pairs using geometric rules such as expected separation and orientation. Then it uses the p1 plate as a reference and estimates how stars shift from p1 to each other plate. Using that translation and the beam offset estimate, it predicts where the E and O components of each star should lie on each plate.

After prediction, it refines local centroids near those predicted points, performs aperture photometry, and checks whether the pair passes validity gates (for example, centroid lock and signal quality checks). Only stars that remain valid across all four plate angles are carried into the final polarization fit. This is why automatic results can sometimes have fewer usable stars than manual labeling: the pipeline is intentionally conservative when pair confidence is weak.

In practice, I treat the automatic modes as important cross-checks and reproducibility tests, while I keep manual-long as the primary scientific reference when pairing ambiguity is significant.

= Results

My manual-long run produced 7 stars with complete four-angle measurements. Based on my quality criteria, 5 stars were flagged good and 2 stars were flagged poor (`tables/modes/manual_long/polarization_star_diagnostics.csv`). The good stars show low to moderate reduced chi-square values and internally consistent behavior, while the poor stars are dominated by clear systematic inconsistencies and are kept only for transparency.

The final per-star values of $P$, $theta$, uncertainties, and quality flags are stored in:
- `tables/modes/manual_long/polarization_final_allstars_flagged_with_xy.csv`
- `tables/modes/manual_long/polarization_fit_table.csv`

For this run, the median reduced chi-square is about 0.50 and the median $sigma_P$ is about 0.0062 (absolute polarization fraction units), which indicates that the core set of good stars is reasonably well constrained.

For quick reference, I summarize the final manual-long fit values below.

#table(
  columns: 7,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Star], [P (%)], [sigma_P (%)], [theta (deg)], [sigma_theta (deg)], [chi2_red], [Flag],
  [1], [25.55], [0.10], [128.15], [0.10], [13700.88], [poor],
  [2], [1.13], [0.62], [70.73], [15.40], [0.05], [good],
  [3], [2.87], [0.09], [43.95], [0.92], [0.50], [good],
  [4], [16.93], [0.09], [33.22], [0.14], [8473.02], [poor],
  [5], [1.99], [2.89], [27.42], [42.85], [0.29], [good],
  [6], [2.43], [1.01], [63.23], [12.20], [0.07], [good],
  [7], [2.46], [1.60], [60.43], [19.50], [0.55], [good],
)

I also added two diagnostic summaries that strengthen the interpretation. The first plot shows null-test significance and reduced chi-square per star. The second shows normalized residual behavior and manual-versus-auto agreement for stars that overlap between both long-exposure modes.

#figure(
  image("../visualizations/manual_long_extras/manual_long_quality_diagnostics.png", width: 92%),
  caption: [Key quality diagnostics for manual-long stars: combined null significance and reduced chi-square.]
)

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/manual_long_extras/manual_long_residual_diagnostics.png", width: 100%),
    image("../visualizations/manual_long_extras/manual_vs_auto_long_comparison.png", width: 100%),
  ),
  caption: [Residual diagnostics and manual-vs-auto long comparison for overlapping stars.]
)

#figure(
  image("../visualizations/modes/optical_reference_highres.png", width: 84%),
  caption: [High-resolution optical field reference from SkyView (DSS2 Red, about 10 arcmin field).]
)

#figure(
  image("../visualizations/p1_sky_cutout_with_vectors.png", width: 86%),
  caption: [DSS2 Red sky cutout with polarization vectors for stars 1-7, including a right-side reference scale vector.]
)

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/modes/manual_long/star_2_r_fit.png", width: 100%),
    image("../visualizations/modes/manual_long/star_3_r_fit.png", width: 100%),
  ),
  caption: [Representative good-star fits: measured $R(alpha)$ points follow the fitted sinusoidal trend within uncertainties.]
)

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/modes/manual_long/star_1_r_fit.png", width: 100%),
    image("../visualizations/modes/manual_long/star_4_r_fit.png", width: 100%),
  ),
  caption: [Poor-star diagnostics: large systematic mismatch despite formal precision, so these stars are not used for physical interpretation.]
)

= Extra Analysis

In this section, I report the additional analyses requested for all manual-long stars.

== A) Plate Checks and Manual Pair Validation

I verified all four long stacked images and inspected manual E/O pair placements on each plate:

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/modes/manual_long/p1_long_stacked.png", width: 100%),
    image("../visualizations/modes/manual_long/p2_long_stacked.png", width: 100%),
    image("../visualizations/modes/manual_long/p3_long_stacked.png", width: 100%),
    image("../visualizations/modes/manual_long/p4_long_stacked.png", width: 100%),
  ),
  caption: [Long-exposure stacked images for all four plate angles.]
)

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/modes/manual_long/p1_all_pairs.png", width: 100%),
    image("../visualizations/modes/manual_long/p2_all_pairs.png", width: 100%),
    image("../visualizations/modes/manual_long/p3_all_pairs.png", width: 100%),
    image("../visualizations/modes/manual_long/p4_all_pairs.png", width: 100%),
  ),
  caption: [Manual E/O pairs overlaid on all four plates.]
)

== B) FWHM, Ellipticity, and 2D Stellar Profiles

I recomputed PSF statistics for manual-long stars and source catalogs. The main summary tables are:
- `tables/manual_long_extras/plate_psf_summary.csv`
- `tables/manual_long_extras/star_psf_metrics_by_plate.csv`
- `tables/manual_long_extras/star_psf_summary.csv`

For reference, the FWHM box-and-whisker plot is interpreted as follows: the center line is the median, the box is the interquartile range, and whiskers show typical spread excluding strong outliers. Wider boxes and higher medians indicate broader or less stable PSF.

#figure(
  grid(
    columns: 2,
    gutter: 10pt,
    image("../visualizations/manual_long_extras/manual_long_fwhm_boxplot.png", width: 100%),
    image("../visualizations/manual_long_extras/manual_long_ellipticity_summary.png", width: 100%),
  ),
  caption: [Manual-long PSF diagnostics by plate: FWHM distribution and median ellipticity.]
)

#figure(
  image("../visualizations/manual_long_extras/manual_long_2d_profiles.png", width: 96%),
  caption: [2D stellar core profiles for all manual-long stars on p1 (top: E beam, bottom: O beam).]
)

== C) Radial Profiles

I extracted radial profiles for all manual-long stars (E-beam centers on p1). The profile table is:
- `tables/manual_long_extras/manual_long_radial_profiles.csv`

#figure(
  image("../visualizations/manual_long_extras/manual_long_radial_profiles.png", width: 86%),
  caption: [Normalized radial profiles for all manual-long stars.]
)

== D) Expected 1m Resolution and Atmosphere Effect

I compared measured image quality with the theoretical diffraction limit for a 1m telescope at 550 nm (about 0.138 arcsec). For the provisional pixel-to-angle conversion, I now assume the 385 px image spans about 10 arcmin on sky, so

$"arcsec/pixel" = (10 times 60) / 385 approx 1.56.$

Using this scale, the measured stellar widths are still several arcseconds, much larger than the diffraction limit.

The physics is straightforward: diffraction sets the best possible core width from the aperture, with

$theta_("diff") approx 1.22 lambda / D,$

which gives about 0.138 arcsec for $lambda = 550$ nm and $D = 1$ m. Real ground-based images are broadened by atmospheric turbulence (seeing), plus smaller optical/focus/tracking effects, so the observed PSF is wider than the diffraction floor. A useful approximation is

$theta_("obs")^2 approx theta_("seeing")^2 + theta_("inst")^2 + theta_("diff")^2,$

and in this dataset the seeing term dominates.

#figure(
  image("../visualizations/manual_long_extras/manual_long_seeing_vs_diffraction.png", width: 74%),
  caption: [Measured seeing proxy by plate versus theoretical diffraction limit.]
)

== E) Aperture Photometry at Different Aperture Radii

I extracted fluxes for all manual-long stars across aperture radii from 2.5 to 5.5 pixels. These products are saved in:
- `tables/manual_long_extras/manual_long_aperture_flux_by_star_plate.csv`
- `tables/manual_long_extras/manual_long_aperture_flux_summary.csv`

As expected, net flux increases with aperture radius and then grows more slowly as the stellar flux becomes mostly enclosed. This supports the aperture-choice discussion with direct per-star evidence.

#figure(
  image("../visualizations/manual_long_extras/manual_long_aperture_flux_curves.png", width: 96%),
  caption: [E and O net flux versus aperture radius for each manual-long star (plate-averaged with spread bars).]
)

= Short Cross-Mode Check

Although my main interpretation is based on manual-long analysis, I also ran the same pipeline for auto-long, auto-short, and manual-short modes to verify that conclusions are not artifacts of a single processing path. The summary is stored in `tables/multi_mode_summary.csv`, and the comparison plot is shown below.

#figure(
  image("../visualizations/modes/mode_comparison_metrics.png", width: 86%),
  caption: [Compact comparison of quality counts and median uncertainty/fit metrics across the four analysis modes.]
)

= Conclusion

In summary, I completed a full manual-long polarimetric analysis from raw calibrated data through final fitted polarization quantities and quality flags, then extended the report with the full set of additional star-level checks. The manual-long results are internally consistent for the good-star subset, while the poor stars are clearly systematics-dominated and are treated as diagnostics only. The extra PSF, radial-profile, seeing, and aperture-dependence analyses support the reliability limits of the final interpretation and make the workflow reproducible.
