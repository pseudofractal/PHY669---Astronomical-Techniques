#set page(margin: (x: 1.7cm, y: 1.8cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)

= IC 4725 (M25) Distance-Ladder Report

In this report, I present my full Gaia-based distance analysis workflow for the open cluster `IC 4725 / M25` and the final distance comparisons I obtained. I use a step-by-step format to explain how I selected cluster members, how I estimated parallax, photogeometric, theoretical CMD, empirical Hyades-CMD, and Cepheid distances, and how I evaluated uncertainty and data quality.

I focus on M25 because it gives me a useful combination of real membership selection, non-negligible extinction, and a cluster Cepheid cross-check through `U Sgr`. I also use the Hyades as an empirical Gaia CMD reference sequence so that I can compare a theoretical photometric distance method and an empirical cluster-to-cluster photometric distance method inside the same report.

= Methodology

I followed the workflow below from Gaia field extraction to final distance comparison.

== Data Acquisition and Field Definition

1. I queried the Gaia DR3 catalog through VizieR in a circular field centered on the literature position of `IC 4725`, with radius `0.5 deg` and magnitude cut `G < 17.5`.

2. I extracted Gaia columns including sky position, parallax, proper motions, Gaia photometry, RUWE, radial velocity when available, and Gaia-provided extinction-related quantities. This gave me the astrometric and photometric information needed for both membership selection and later distance checks.

3. After I selected the cluster-member sample, I queried the Gaia archive for the Bailer-Jones `external.gaiaedr3_distance` table to obtain member-level geometric and photogeometric distances. I used these values as an external comparison to the direct parallax distance.

4. I treated the Cepheid `U Sgr` as a specific science target inside the same field rather than as a separate appendix object. This kept the cluster and Cepheid distance checks inside one consistent workflow.

== Quality Control and Membership Selection

5. I removed stars with poor or incomplete astrometric or photometric measurements. In particular, I applied a quality filter requiring finite parallax, proper motions, `BP-RP`, `G`, and `RUWE < 1.4`.

6. I estimated the cluster centroid in `(parallax, pmRA, pmDec)` space from a central field subset, and I derived a robust scale for each parameter using median-absolute-deviation statistics. This allowed me to set the astrometric selection using the observed cluster concentration rather than a fixed manual window.

7. I defined a dimensionless astrometric selection metric,

   $(d_ast)^2 = ((p - p_c)/sigma_p)^2 + ((mu_(alpha) - mu_(alpha,c))/sigma_(mu,alpha))^2 + ((mu_(delta) - mu_(delta,c))/sigma_(mu,delta))^2.$

8. I used stars with smaller values of this metric as the candidate cluster sample. I then applied a second radial-density cut to produce the final strict member list.

== Distance Indicators

9. I computed the cluster parallax distance from the weighted-mean member parallax,

   $d = 1000 / p$,

   and I used a total parallax error that includes both the formal weighted-mean uncertainty and a Gaia systematic floor of `0.015 mas`.

10. I took the Bailer-Jones comparison distance as the median member-star photogeometric distance. This gave me a second Gaia-based distance indicator with a different inference method.

11. I derived one photometric distance by fitting a grid of Gaia-band PARSEC isochrones downloaded through `ezpadova`. The fit explored distance modulus `DM`, extinction $upright(A)_upright(v)$, and age.

12. I derived a second photometric distance by building a Gaia-based Hyades reference sample, pruning it toward a single-star sequence, converting it to an absolute CMD, and fitting the M25 main sequence against that empirical ridge. In that comparison, I used the current cleaned M25 CMD solution to define a shared main-sequence comparison window, then solved for both distance modulus `DM` and extinction $upright(A)_upright(v)$ against the Hyades ridge. This is motivated by published Hyades single-star sequence work such as Brandner, Calissendorff, and Kopytova (2023), which shows that the Hyades can serve as a tight Gaia benchmark sequence.

13. For the Cepheid comparison, I used the Gaia-band Period-Wesenheit relation

   $W_G = a log P + b,$

   with `a = -3.06 +- 0.11` and `b = -2.96 +- 0.10`, together with the literature period of `U Sgr`, `P = 6.745241 d`. I used this as the standard-candle rung in the distance-ladder comparison.

== Uncertainty Treatment

14. I assigned bootstrap uncertainty ranges to the cluster parallax distance and the Bailer-Jones distance by resampling the strict member list.

15. I estimated the PARSEC CMD fit uncertainty by bootstrapping the member sample and re-optimizing the best-fit `DM`, $upright(A)_upright(v)$, and age over the same isochrone grid.

16. I estimated the Hyades-CMD fit uncertainty by bootstrapping the M25 main-sequence comparison sample and recomputing the best-fit `DM` and $upright(A)_upright(v)$ against the Hyades ridge.

17. I estimated the Cepheid distance uncertainty through Monte Carlo propagation of Gaia photometric errors and the quoted Period-Wesenheit calibration errors.

This means that my final method-comparison figure uses explicit uncertainty bars for all five distance methods rather than only point estimates.


= Results

My workflow produced a large Gaia field sample, a narrower strict-member sample, and five main distance indicators that I compare below.

== Processing Summary

The field-selection and membership statistics are summarized below.

#table(
  columns: 2,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Stage], [Count],
  [Raw Gaia field stars], [45,187],
  [Quality-cut stars], [40,417],
  [Candidate astrometric members], [547],
  [Strict astrometric members], [481],
  [Final strict members], [436],
)

The adopted cluster radius from the radial-density profile is approximately `0.4375 deg`.

== Main Parameter Table

For quick reference, I summarize the final parallax, photogeometric, theoretical-CMD, empirical-Hyades-CMD, and Cepheid values below.

#table(
  columns: 3,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Quantity], [Value], [Notes],
  [Weighted-mean cluster parallax], [`1.5088 +- 0.0012 mas`], [formal statistical error],
  [Parallax error used for distance], [`0.0150 mas`], [includes Gaia systematic floor],
  [Gaia parallax distance], [`662.8 +- 6.6 pc`], [systematic-dominated uncertainty],
  [Bootstrap parallax distance range], [`661.4` to `664.0 pc`], [member-resampling range],
  [Median Bailer-Jones photogeometric distance], [`646.9 pc`], [strict-member median],
  [Bootstrap Bailer-Jones range], [`646.0` to `647.8 pc`], [member-resampling range],
  [Best-fit CMD distance modulus], [`DM = 9.20`], [matches shared-paper scale],
  [Best-fit CMD distance], [`691.8 pc`], [bootstrap range `676.1` to `707.9 pc`],
  [Best-fit extinction], [$upright(A)_upright(v)$ = 1.55], [bootstrap range `1.50` to `1.55`],
  [Best-fit age], [`79.4 Myr`], [bootstrap range `66.1` to `83.2 Myr`],
  [Hyades-CMD distance modulus], [`DM = 9.46`], [bootstrap range `9.42` to `9.48`],
  [Hyades-CMD distance], [`779.8 pc`], [bootstrap range `765.6` to `787.0 pc`],
  [Hyades-CMD extinction], [$upright(A)_upright(v)$ = 1.46], [bootstrap range `1.44` to `1.50`],
  [`U Sgr` Cepheid distance], [`658.4 pc`], [Monte Carlo range `608.0` to `714.3 pc`],
)

== Distance Consistency

My distance comparison shows two behaviors.

- Gaia parallax distance: `662.8 pc`
- Bailer-Jones photogeometric distance: `646.9 pc`
- PARSEC CMD distance: `691.8 pc`
- Hyades-CMD distance: `779.8 pc`
- Cepheid Period-Wesenheit distance: `658.4 pc`

Four methods cluster in the range `646.9` to `691.8 pc`: Gaia parallax, Bailer-Jones, the PARSEC CMD fit, and the Cepheid comparison. The Hyades-anchored empirical CMD fit is higher, at `779.8 pc`.

I therefore treat the Hyades comparison as a useful but provisional empirical cross-check rather than as the primary distance scale. The fact that it prefers a larger distance indicates that direct cluster-to-cluster CMD alignment is more sensitive to unresolved binaries, reddening treatment, sequence-shape differences, and the exact comparison window than the other methods I used here.

== Comparison With Literature

I also compared my distance, extinction, and age estimates with literature reference values.

#table(
  columns: 4,
  align: center,
  inset: 5pt,
  stroke: 0.4pt,
  [Source], [Distance / DM], [Extinction], [Age],
  [This work, Gaia parallax], [`662.8 +- 6.6 pc`], [-], [-],
  [This work, CMD fit], [`DM = 9.20`, `691.8 pc`], [$upright(A)_upright(v)$ = 1.55], [`79.4 Myr`],
  [This work, Hyades CMD fit], [`DM = 9.46`, `779.8 pc`], [$upright(A)_upright(v)$ = 1.46], [-],
  [This work, `U Sgr` PW], [`658.4 pc`], [built into PW relation], [-],
  [Reference study summary], [`DM = 9.2`], [$upright(A)_upright(v)$ = 1.4], [`85 Myr`],
  [Automated literature quoted there], [same distance scale], [$upright(A)_upright(v)$ = 0.84], [`110 Myr`],
  [Older M25 photometric review], [`600 pc`], [$upright(A)_upright(v)$ = 1.62], [`94.5 Myr`],
)

The strongest tension with the literature is still not the extinction scale from my photometric methods, but the low automated extinction value. The PARSEC fit prefers $upright(A)_upright(v)$ = 1.55, and the Hyades-CMD comparison prefers $upright(A)_upright(v)$ = 1.46. Both are much closer to the manually interpreted literature than to the lower automated value $upright(A)_upright(v)$ = 0.84. This indicates that the lower-extinction automated solution is probably underestimating the reddening and shifting the age interpretation.

= Extra Analysis

In this section, I summarize the supporting diagnostics that I used to check membership, distance consistency, CMD fitting, and the Cepheid comparison.

== A) Membership and Spatial Diagnostics

I first checked whether the final cluster sample is spatially and kinematically coherent, and whether `U Sgr` behaves like a plausible member of that same population.

#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 10pt,
    image("figures/01_sky_distribution.png", width: 100%),
    image("figures/02_proper_motion.png", width: 100%),
    image("figures/06_radial_density.png", width: 100%),
  ),
  caption: [Sky, proper-motion, and radial-density diagnostics for the M25 field. The proper-motion diagram includes the astrometric member population, the cluster centroid, selection ellipses, and `U Sgr`. These plots are the first line of evidence that the final cluster sample is coherent and that `U Sgr` is not an obvious kinematic outlier.]
)

#figure(
  image("figures/15_u_sgr_astrometric_offsets.png", width: 100%),
  caption: [Astrometric-offset diagnostics for `U Sgr`. The strict-member histograms in parallax, `pmRA`, and `pmDec` include the cluster centroid, the 1-sigma cluster width, and the `U Sgr` location. The Cepheid sits comfortably inside the member distribution, with an overall astrometric offset metric of only about `0.79 sigma`.]
)

== B) Distance Diagnostics

I then compared the parallax-based and Bailer-Jones distance distributions to verify that the two Gaia-based distance measures are consistent with each other.

#figure(
  grid(
    columns: (2fr, 1fr),
    gutter: 10pt,
    image("figures/03_distance_histograms.png", width: 100%),
    image("figures/08_bj_vs_inverse_parallax.png", width: 100%),
  ),
  caption: [Distance diagnostics for the strict member set. Left: parallax and Bailer-Jones distributions with bootstrap uncertainty bands. Right: member-star Bailer-Jones photogeometric distances versus inverse-parallax distances. The points follow the expected one-to-one trend, which supports the use of both distance measures as internally consistent checks rather than contradictory estimates.]
)

== C) CMD and Isochrone Diagnostics

I next used CMD and isochrone-fit diagnostics to check whether the cleaned member sequence supports the preferred `DM`, $upright(A)_upright(v)$, and age solution.

#figure(
  grid(
    columns: (2fr, 1fr),
    gutter: 10pt,
    image("figures/04_cmds.png", width: 100%),
    image("figures/05_absolute_cmd.png", width: 100%),
  ),
  caption: [Raw-field and strict-member CMDs, followed by the extinction-corrected absolute CMD. The cleaned member sequence is much tighter than the raw field sequence, and the best-fit isochrone is consistent with the cluster main sequence and with a moderately reddened intermediate-age open cluster.]
)

#figure(
  image("figures/10_dm_av_heatmap.png", width: 100%),
  caption: [Isochrone-fit diagnostic surface at fixed age. The score across the `DM`--$upright(A)_upright(v)$ plane shows that the preferred region is not arbitrary and that the lower-extinction automated solution is not favored by the cleaned Gaia CMD.]
)

#figure(
  image("figures/11_age_av_heatmap.png", width: 100%),
  caption: [Isochrone-fit age-extinction diagnostic surface after minimizing over `DM`. This plot shows how the preferred extinction region behaves as the age changes across the model grid.]
)

#figure(
  image("figures/12_cmd_bootstrap_histograms.png", width: 100%),
  caption: [Bootstrap uncertainty diagnostics for the CMD fit. This figure shows the resampled distributions of best-fit distance modulus, extinction, and age.]
)

#figure(
  image("figures/13_cmd_bootstrap_scatter.png", width: 100%),
  caption: [Bootstrap coupling diagnostics for the CMD fit. This figure shows how the best-fit distance modulus, extinction, and age vary together across bootstrap realizations.]
)

== D) Hyades-Anchored CMD Comparison

I also compared the M25 main sequence directly to an empirical Hyades Gaia reference sample. The Hyades reference contains 58 stars after my quality, astrometric, and single-star-sequence cuts, and the M25 comparison uses 287 strict-member stars in the shared main-sequence window defined from the current cleaned M25 CMD solution.

#figure(
  image("figures/18_hyades_vs_m25_cmd.png", width: 100%),
  caption: [Hyades-anchored CMD comparison in the observed Gaia CMD plane. The raw Hyades reference stars and the M25 comparison stars are shown before alignment, followed by the same M25 comparison stars after I shift the Hyades reference stars and ridge by the best-fit color and magnitude translation. This makes the required shift visually explicit, while still showing that the Hyades-based solution produces a larger distance scale than the PARSEC fit.]
)

#figure(
  image("figures/19_hyades_shift_diagnostics.png", width: 100%),
  caption: [Hyades-CMD fit diagnostics: score surface in `DM` and $upright(A)_upright(v)$, plus bootstrap distributions for the empirical distance solution.]
)

== E) Cepheid and Final Comparison Diagnostics

Finally, I checked the role of `U Sgr` directly and compared all five distance indicators in one place.

#figure(
  image("figures/14_u_sgr_membership_panels.png", width: 100%),
  caption: [`U Sgr` highlighted on the sky map, proper-motion diagram, and cluster CMD. These three panels show that the Cepheid remains consistent with the cluster population across the main membership spaces I used.]
)

#figure(
  image("figures/16_distance_comparison.png", width: 88%),
  caption: [Final distance comparison across Gaia parallax, Bailer-Jones, PARSEC CMD fitting, Hyades-CMD fitting, and Cepheid PW distance. The Hyades method lies systematically above the tighter cluster of the other four methods.]
)

#figure(
  image("figures/17_literature_comparison.png", width: 88%),
  caption: [Comparison of this work to literature values for distance, extinction, and age. The panel set places the present-work estimates beside literature reference values using a common visual scale.]
)

= Analysis and Discussion

== Role of the Hyades Reference

I used the Hyades as an empirical Gaia CMD reference sequence for the M25 main-sequence comparison. This is useful because it gives me a photometric distance method that is anchored to a real cluster sequence rather than to a theoretical isochrone. In that sense, my approach is broadly consistent with recent empirical-isochrone work such as Rottensteiner and Meingast (2024), which uses observed cluster sequences directly as comparison objects.

In practice, the Hyades comparison is informative, but it is not as internally consistent as the other distance methods. Its best-fit distance is `779.8 pc`, which is clearly higher than the Gaia parallax, Bailer-Jones, PARSEC, and Cepheid results. This indicates that direct cluster-to-cluster CMD matching is sensitive to sequence broadening, unresolved binaries, and differences in the detailed shape of the compared main sequences.

I also checked how much the Hyades result moves when I change the comparison sample. Small changes to the member subset and the main-sequence fitting window move the Hyades distance by several tens of parsecs, even though it remains higher than the other methods. I therefore treat it as a valuable comparison exercise, but not as the tightest distance constraint in the report. This cautious interpretation is also consistent with recent Gaia CMD calibration work and main-sequence-fitting caution studies, such as Wang et al. (2024) and Valle et al. (2026), which show that small morphology or calibration differences can introduce noticeable systematic shifts.

== Extinction Interpretation

My PARSEC fit prefers $upright(A)_upright(v)$ = 1.55, and the Hyades-CMD comparison prefers $upright(A)_upright(v)$ = 1.46, compared with the literature reference $upright(A)_upright(v)$ = 1.4 and the automated $upright(A)_upright(v)$ = 0.84. This remains the main scientific tension in the report because it changes the age interpretation. A lower extinction shifts the cluster solution toward an older age, while the cleaned Gaia CMD and both photometric comparisons support a more strongly reddened interpretation that is closer to the manually interpreted literature.

In practice, this means the M25 case is not only a distance estimate. It also shows that extinction treatment matters directly when deriving cluster ages from Gaia CMD fitting.

== Cepheid Cross-Check

I used `U Sgr` as the direct distance-ladder cross-check. The Cepheid is astrometrically consistent with the cluster sample and yields a Gaia-band Period-Wesenheit distance of `658.4 pc`, with Monte Carlo range `608.0` to `714.3 pc`. This overlaps the cluster parallax distance well.

That agreement is important because it means the report does not rely on only one kind of comparison. Instead, I am comparing:

- cluster astrometric distance,
- cluster photometric distances,
- and a cluster-Cepheid standard-candle distance.

This gives the report a stronger internal cross-check than a simple parallax-versus-CMD comparison alone, and it also makes it clear which methods agree most closely with one another.

= Quality and Limitations

The main strengths of my analysis are:

1. a large Gaia member sample,
2. a reproducible astrometric membership workflow,
3. explicit bootstrap or Monte Carlo uncertainty estimates for all main distance indicators,
4. and a Cepheid comparison tied to a known cluster member.

I also note the following limitations.

1. The Gaia parallax distance is statistically very precise, but real Gaia systematics are larger than the formal weighted-mean error; accordingly, the reported parallax uncertainty includes a systematic floor.

2. The PARSEC CMD fitting uses a compact solar-metallicity grid and approximate Gaia-band extinction coefficients. This is appropriate for a project report, but it is not the same as a full precision cluster-parameter paper.

3. The Hyades-CMD comparison is empirical, but it is still sensitive to unresolved binaries, broadening of the M25 sequence, differences between the Hyades and M25 main-sequence shapes, and the exact member or fitting-window definition. This is the most likely reason that it produces a larger distance scale than the other methods.

4. `U Sgr` was not re-fit from raw time-series photometry here. Instead, the Cepheid comparison uses the literature period and Gaia mean photometry together with a Gaia-band PW calibration.

5. Literature comparison values do not all come with uniformly quoted uncertainties in the summary-level material available here, so the comparison plots distinguish between the present-work error bars and literature point values.

These limitations do not undermine my main conclusion. They define the scale at which I should interpret the result.

= Conclusion

In summary, I completed a Gaia-based distance-ladder analysis for `IC 4725 / M25` from Gaia field selection through final method comparison. The Gaia parallax distance, Bailer-Jones distance, PARSEC CMD fit, and Cepheid comparison all support a cluster distance of roughly `0.65` to `0.70 kpc`, while the empirical Hyades-CMD comparison prefers a larger distance of about `0.78 kpc`.

The photometric methods still agree that M25 is significantly reddened compared with the low-extinction automated literature solution, and the agreement between the cluster-scale and Cepheid-based distances makes the main result reasonably stable. At the same time, the Hyades comparison shows that empirical cluster-to-cluster CMD shifting is more sensitive to CMD systematics than the other methods I used here. This makes the final workflow both reproducible and scientifically informative.
