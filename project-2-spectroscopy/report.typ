#set page(margin: (x: 1.7cm, y: 1.8cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

= Galaxy Spectroscopy and Hubble Constant Estimation Report

In this report, I present my full analysis workflow for determining galaxy redshifts from spectroscopic data and estimating the Hubble constant $H_0$. I follow a structured pipeline starting from raw FITS spectra, through preprocessing and automated spectral line identification, to final redshift estimation and cosmological interpretation. I also discuss data quality, limitations of the method, and how outliers affect the final result.

= Methodology

I followed a structured pipeline to extract galaxy redshifts from spectroscopic data and estimate the Hubble constant. At each stage, I made design choices motivated by data quality, robustness, and physical consistency.

1. I loaded all FITS spectra and extracted wavelength, flux, inverse variance, and model arrays. I restricted the analysis to pixels with valid inverse variance (`ivar > 0`) to avoid undefined uncertainties.

2. I subtracted the sky contribution from the observed flux. This step is essential because sky emission can introduce artificial features that mimic spectral lines.

3. I removed negative flux values after sky subtraction. Since my analysis focuses only on emission features, negative values primarily represent noise fluctuations and would degrade peak detection.

4. I performed baseline correction using a low-order polynomial fit. The goal of this step is to remove the slowly varying continuum and isolate emission features. To prevent strong emission lines from biasing the fit, I first identified high-residual regions and excluded them before recomputing the baseline. This two-step approach improves robustness against bright lines.

5. I estimated the signal-to-noise ratio (SNR) using the provided error array. Instead of defining noise heuristically, I used the inverse variance information directly, which ensures that peak detection is statistically meaningful.

6. I filtered the spectrum by retaining only regions above an SNR threshold. This step reduces contamination from noise fluctuations and ensures that subsequent peak detection focuses only on significant features.

7. I grouped contiguous high-SNR regions into segments and identified a single representative peak per segment. This prevents multiple detections from the same physical line and ensures that each observed feature contributes only once to the redshift estimation.

8. I constructed a rest-frame spectral line catalog containing common emission lines (Hα, Hβ, [OIII], [NII], [SII], MgII, CIV, CIII). This catalog defines the hypothesis space for possible redshift solutions.

9. For each observed peak, I computed candidate redshifts using:
  $z = lambda_("obs") / lambda_("rest") - 1.$
  This generates multiple hypotheses per peak, corresponding to different possible line identifications.

10. I applied a voting scheme in redshift space by binning candidate values. This step is necessary because individual peak-to-line matches are ambiguous, but the correct redshift should be supported by multiple independent matches.

11. For each candidate redshift cluster, I performed forward validation. Instead of relying only on backward matching (observed → rest), I predicted where all catalog lines should appear in the observed spectrum:
  $lambda_("pred") = lambda_("rest") (1 + z).$

12. I matched predicted lines to observed peaks using a nearest-neighbor approach with a wavelength tolerance. I enforced a one-to-one matching rule to prevent a single observed peak from artificially supporting multiple lines.

13. I scored each redshift hypothesis based on:
  - number of matched lines,
  - number of distinct peaks explained,
  - number of unmatched predicted lines,
  - residual differences between predicted and observed wavelengths.

  This scoring function allows the algorithm to prefer physically consistent solutions rather than those with accidental matches.

14. I selected the redshift with the highest score as the final value for each spectrum. This step completes a fully automated redshift determination without manual line identification.

15. I converted redshift to recession velocity using:
  $v = c z,$
  assuming the low-redshift approximation.

16. I computed individual Hubble constant estimates:
  $H_0 = v / d,$
  where $d$ is the provided distance.

17. I applied outlier rejection based on deviation from the median $H_0$. This step is necessary because incorrect redshifts or inconsistent distance measurements can produce unphysical values that bias the final result.

18. I performed a linear fit constrained through the origin:
  $v = H_0 d.$
  This reflects the physical expectation that velocity should scale linearly with distance in the Hubble flow.

= Analysis and Discussion

The analysis reveals two distinct behaviors in the dataset.

First, a subset of galaxies produces tightly clustered $H_0$ values in the range $\sim 65$–$68$ km/s/Mpc. These objects show:
- multiple matched spectral lines,
- small wavelength residuals,
- consistent redshift solutions.

This indicates that the pipeline successfully identifies correct line associations and produces reliable redshift estimates.

Second, a few galaxies produce extreme outliers. These arise due to:

- ambiguous line identification when only a small number of peaks are detected,
- incorrect matching between observed features and catalog lines,
- use of high-redshift objects where the approximation $v = c z$ is no longer valid,
- inconsistencies between provided distances and inferred velocities.

These outliers strongly affect the linear fit if not removed, which is why automatic rejection is necessary.

An important observation is that the voting and validation framework successfully separates reliable solutions from ambiguous ones without manual intervention. The final result is therefore not only numerically reasonable but also methodologically robust.

= Interpretation

The final value:

$H_0 approx 67.6 "km/s/Mpc"$

is consistent with the cluster of reliable measurements and lies within the expected cosmological range.

The agreement between multiple independent galaxies suggests that the dominant uncertainties arise not from random noise but from systematic issues such as line misidentification and distance mismatch. By explicitly modeling and filtering these effects, the pipeline is able to recover a stable estimate of the Hubble constant.
