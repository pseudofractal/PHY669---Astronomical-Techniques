= Gas-Lighting the Universe! (~1 min)

Hi everyone I’ll talk about tracing cosmic gas using spectral lines.

Gas is one of the most important components of the universe. It forms stars, shapes galaxies, and carries signatures of physical conditions across enormous cosmic distances. Most of what we know about astrophysical gas comes from light emitted at very specific frequencies.

In this talk, I’ll first discuss why spectral lines are powerful probes of the universe, then connect them to molecular and atomic gas observations, and finally walk through several projects where I used data analysis and statistical methods to solve astrophysical problems.

The recurring theme is extracting physical meaning from noisy observational data.

= CO: The Darling Tracer of Molecular Gas (~1.5 min)

Carbon monoxide, or CO, is one of the most important molecules in astronomy.

Molecular hydrogen dominates molecular clouds, but it is difficult to observe directly in cold interstellar environments. CO, however, emits strong rotational transitions in the radio and millimeter regime.

On the left is a rotating diatomic molecule. Quantized rotational energy levels produce discrete transitions, and those transitions appear as spectral lines.

On the right is the rotational spectrum of carbon monoxide. Each transition corresponds to a different rotational state change.

These lines let us estimate temperature, density, and molecular gas content inside galaxies and star-forming regions.

Although this looks clean in textbooks, real astronomical spectra are noisy, blended, and incomplete. That motivates many of the computational methods I’ll discuss later.

= What Do I Need To Calculate? (~1.5 min)

To connect observed spectral lines to actual physics, several quantities need to be calculated.

We first determine the emitted electric field and the power radiated by accelerating charges using classical electrodynamics.

Then we move toward quantities directly useful in astrophysics: Einstein A coefficients for spontaneous emission, critical densities, opacity, and radiative transfer effects.

The equation shown here connects line properties to observable temperature changes.

The conceptual point is that every spectral line encodes physical conditions of the gas. By modeling those transitions carefully, we can infer densities, excitation states, and chemical composition from observations alone.

= A Molecular Forest: Sgr B2 (~1 min)

This spectrum from Sagittarius B2 near the Galactic Center shows why molecular spectroscopy becomes difficult in practice.

Instead of isolated clean lines, we often observe dense forests of overlapping transitions from many molecules.

Line confusion becomes a major challenge. Identifying spectral features manually is time consuming and can introduce bias.

This complexity motivated my later project on automated spectral line fitting and consensus redshift estimation.

= CO as an H2 Tracer (~1 min)

Here we see interacting galaxies observed in different tracers.

The red regions correspond to CO emission, which traces dense molecular gas, while the white regions show atomic hydrogen.

This illustrates why multi-line observations are important: different tracers reveal different physical phases of the interstellar medium.

By combining them, we can study galaxy interactions, gas inflows, and star formation processes.

= The Spin Flip That Changed Cosmology (~1 min)

Another extraordinarily important spectral line is the 21-centimeter hydrogen line.

This comes from a hyperfine spin-flip transition in neutral hydrogen.

Even though the transition probability is tiny, hydrogen is so abundant that the line becomes observable across entire galaxies.

The 21-centimeter line revolutionized radio astronomy because it allowed astronomers to map neutral hydrogen distributions on galactic scales.

= What Do We Observe? (~1 min)

This slide shows HI contours for a galaxy.

Instead of directly seeing dark matter or gas density, what we observe are spectral line intensities and Doppler shifts.

Those measurements can then be converted into velocity fields and gas distributions.

= Mapping Dark Matter (~1 min)

One of the most important discoveries enabled by spectral lines is the galactic rotation curve problem.

If visible matter alone dominated galaxies, rotational velocity should decrease with radius.

Instead, observations remain flat at large distances.

That discrepancy became one of the strongest pieces of evidence for dark matter.

= Projects Introduction (~0.5 min)

With that broader context established, I’ll now move to the computational and observational projects I worked on.

The common thread across these projects is methodological: how do we make reliable measurements when the data are noisy, incomplete, or affected by systematics?

= Project 1: Photo-Polarimetry Of Ceph A6 (~1.5 min)

This project focused on automating the identification of ordinary and extraordinary beam pairs in photo-polarimetric observations.

Traditionally, these pairs are identified manually, which is repetitive and error-prone.

I developed an automated discovery pipeline and also built a web dashboard that allowed rapid manual verification and automated downstream calculations.

The key contribution here was not just automation, but improving reproducibility and reducing human bias during data reduction.

Instead of relying entirely on hand-labeled pairs, the pipeline could generate candidates automatically, while the dashboard still allowed human inspection when needed.

That combination made the workflow faster, more consistent, and easier to audit.

= Project 2: Automated Redshift Estimation (~2 min)

The more novel part of this method was that I did not identify spectral lines one by one manually.

Instead, every detected emission peak was allowed to match several possible rest-frame lines, generating many candidate redshifts.

A wrong line match is usually isolated, but the correct redshift should be supported by multiple independent lines.

So I allowed the candidates to effectively vote in redshift space and searched for clusters of agreement.

After identifying promising redshift clusters, I performed a forward validation step.

For each candidate redshift, I predicted where all known emission lines should appear in the observed spectrum and compared those predicted positions with actual detected peaks.

This prevents a single accidental match from dominating the result.

The final redshift is the one that explains the largest number of observed peaks while minimizing wavelength residuals and avoiding excessive unmatched lines.

Conceptually, this becomes a consensus inference problem instead of a single-line identification problem.

That is important because astronomical spectra often contain noise peaks, missing lines, blended features, and ambiguous identifications. A robust redshift estimate should therefore be supported by global consistency across the spectrum, not by one attractive-looking line match.

= Project 3: Extinction Bias In Cluster Parameter Estimation (~2 min)

This project focused on how extinction assumptions affect inferred cluster properties.

After selecting a clean Gaia member population, I performed bootstrap isochrone fitting across distance modulus, extinction, and age simultaneously.

Instead of producing a single hand-tuned fit, the algorithm repeatedly explored parameter space and generated uncertainty distributions and score surfaces.

The interesting result was that the cleaned Gaia CMD systematically favored higher-extinction solutions than the lower automated literature value.

This matters because extinction and age are strongly coupled in color–magnitude diagram fitting.

If extinction is underestimated, the cluster can appear artificially older.

So the key result became methodological: automated low-extinction solutions may systematically bias inferred cluster ages.

The project emphasized uncertainty estimation and parameter degeneracy rather than only producing one best-fit solution.

In other words, the point was not simply to say “this is the cluster distance.” The more important point was to ask how assumptions about dust extinction propagate into the physical interpretation of the cluster.

= Project 4: Differential Photometry of BL Lac (~2 min)

The most important methodological aspect of this project was separating intrinsic source variability from observational systematics.

Raw instrumental magnitudes of both the target and reference stars changed significantly throughout the night due to atmospheric transparency variations, changing airmass, and instrumental effects.

Instead of interpreting those raw trends directly, I constructed an ensemble reference magnitude from multiple comparison stars.

I then computed differential magnitudes relative to that ensemble.

Because atmospheric and instrumental effects are shared across the field, they are largely removed in the differential measurement.

The resulting light curve isolates the residual variability of the BL Lac object itself rather than the observing conditions.

The supporting diagnostics are important because they demonstrate that the observed variability is not simply copied from the raw instrumental drift.

This is especially important for BL Lac objects because they are intrinsically variable active galactic nuclei. But to claim real variability, we first have to show that the signal survives after removing common-mode observational effects.

So the core result is not just the final light curve. It is the validation that the final light curve is measuring the source and not the atmosphere.

= Project 5: Molecular Cloud Mapping and Stability Analysis (~2 min)

This final project focused on deriving physical parameter maps and understanding how analysis choices affect inferred structures.

A major concern in observational mapping is determining whether the recovered structures are physically meaningful or artifacts of thresholding and noise treatment.

To address this, I tracked several diagnostics simultaneously:
- flux conservation after convolution,
- fit residuals and reduced chi-square,
- Monte Carlo uncertainty propagation,
- and threshold sensitivity of accepted pixels.

The key observation was that the central fitted regions remain relatively stable across different thresholds, while the outer map extent changes substantially depending on threshold policy.

That distinction is important because it tells us which inferred structures are robust and which are analysis-dependent.

The uncertainty maps also helped identify regions where parameter estimates become unreliable due to low signal-to-noise ratios.

So the methodological takeaway from this project was that uncertainty characterization and threshold sensitivity analysis are just as important as producing the final parameter maps themselves.

In other words, the final map is not enough. We also need to know which parts of the map are stable under reasonable analysis choices.

= Project 5: n(H2) Maps and Analysis (~1 min)

This slide shows the resulting column density and diagnostic maps.

The purpose of showing these together is to avoid treating the physical map as a standalone truth product.

A parameter map should always be interpreted alongside its quality-control information.

Regions with strong signal, stable fits, and low uncertainty are more trustworthy.

Regions that appear only under relaxed thresholds or have high residuals should be interpreted more cautiously.

This connects back to the broader theme of the talk: reliable astronomy is not only about extracting a number or an image from data. It is about understanding how robust that result is.

= Closing Slide (~1 min)

To conclude, these projects all revolve around a common theme: extracting reliable physical information from noisy astronomical observations.

Whether the task is estimating redshifts, fitting stellar populations, removing atmospheric systematics, or constructing molecular cloud maps, the challenge is not only measurement.

The deeper challenge is uncertainty management, validation, and methodological robustness.

Spectral lines and photometric measurements give us access to physical properties across the universe, but only if we are careful about how we interpret them.

Thank you for listening, and I’d be happy to take questions.
