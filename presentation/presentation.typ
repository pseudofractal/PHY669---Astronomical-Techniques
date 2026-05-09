#import "@preview/polylux:0.4.0": *
#import "@preview/pinit:0.2.2": *
#import "@preview/physica:0.9.8": *
#set page(paper: "presentation-16-9", fill: rgb("#1e1e2e"), margin: 1.5em)

#let text-size = 20pt
#let heading-size = 1.5 * text-size
#let important-size = 1.2 * text-size
#let funsies-size = 0.8 * text-size

#set text(size: text-size, fill: rgb("#cdd6f4"), font: "Maple Mono")
#show figure: set text(size: text-size * 0.8)
#show heading: set text(fill: rgb("#74c7ec"))
#show heading: set align(center)
#show link: set text(fill: rgb("#94e2d5"), style: "oblique")
#show link: underline
#show strong: set text(fill: rgb("#94e2d5"))
#show emph: set text(fill: rgb("#89dceb"))

#let important(term, size: important-size) = text(
  fill: rgb("#b4befe"),
  size,
  align(
    center,
    box(
      stroke: 0.1 * text-size + rgb("#94e2d5"),
      outset: important-size * 0.75,
    )[#term],
  ),
)

#let fig(src, height: auto, width: auto, body) = block(
  width: 100%,
  align(center, figure(
    image(src, height: height, width: width),
    caption: [#body],
  )),
)

#let funsies(term) = place(
  bottom + center,
  dx: 0pt,
  dy: 1.5 * heading-size,
  block(
    width: 100%,
    align(center)[#text(size: funsies-size, fill: rgb("#fab387"), term)],
  ),
)

#slide[
  #set align(horizon)
  #heading[#text(
    fill: rgb("#eba0ac"),
    size: 42pt,
  )[Gas-Lighting the Universe!]]

  #v(2em)

  Kshitish Kumar Ratha\

  #v(1em)

  #text(
    size: 18pt,
    fill: rgb("#74c7ec"),
  )[Tracing Cosmic Gas with Spectral Lines.]

  #funsies[Look out for these fun bits]
]

#slide[
  = $"CO"$: The Darling Tracer of Molecular Gas
  #v(1.5em)
  #columns(2, align(horizon)[
    #fig("images/rotating_diatomic_molecule.png")[Rotating Diatomic Molecule]
    #colbreak()
    #fig(
      "images/rotational_spectra_of_12C16O.png",
      height: 90%,
    )[Rotational Spectrum of $isotope(C, a: 12) isotope(O, a: 16)$]
  ])
  #funsies[Dont be fooled! The AMO story is a lot more complicated.]
]

#slide[
  = What do I need to calculate?
  #v(1.5em)
  - Calculate the *radiated electric field* $E_perp$ at a distance $r$.
  - Find the *instantaneous power* emitted using _Larmor's formula_.
  - Find the *time averaged power* emitted.
  - Find *Einstein $A$ coefficient* for spontaneous emission.
  - Calculate the *critical density* for the transition.
  - Calculate the *line opacity* coefficient.
  - Calculate the *change in background* temperature due to the line.

  #v(2em)

  $
    Delta T_R = ( (T_upright(X) - T_upright(C))/T_upright(X) ) N_upright(L) sqrt((ln 2)/ (4 pi^3)) (h c^3)/(k nu_0^2) g_upright(U)/g_upright(L) A_upright(U L)/(Delta v)
  $
]

#slide[
  = A Molecular Forest: Sgr B2
  #fig(
    "images/molecular_spectra_SgrB2_near_galactic_center.png",
    height: 84%,
  )[Molecular Spectra from SgrB2 near galactic center]
]

#slide[
  = $"CO"$ as a $"H"_2$ tracer
  #fig(
    "images/interaction_history_of_antennae_galaxies_ngc_4038_and_ngc_4039_h1_blue_CO_red.png",
    height: 80%,
  )[Interaction between NGC 4038 and 4039 \ $"HI"$: White    $"CO"$: red ]
]

#slide[
  = The Spin Flip That Changed Cosmology
  #set align(center + horizon)
  #image(
    "images/H1_hyperfine_flip.png",
    height: 80%,
  )
]

#slide[
  = What Do We Observe?
  #set align(center + horizon)
  #fig("images/h1_images.png", height: 80%)[HI contours for UGC 11707]
]

#slide[
  = Mapping Dark Matter
  #set align(center + horizon)
  #fig(
    "images/galactic_rotation_curve.png",
    height: 85%,
  )[Galactic Rotation Curve for NGC 3198]
]

#slide[
  #set align(horizon)
  #heading[#text(
    fill: rgb("#eba0ac"),
    size: 42pt,
  )[Projects!]]
]

#slide[
  = Project 1: Analysis Of Ceph A6
  #v(1em)
  #columns(2)[
    Novel Things:
    - Automated discovery of O and E pairs.
    - Web Dashboard for manual labelling of the pairs and automated calculations.
    #fig("images/p4_all_pairs.png", height: 90%)[Automated Discovery]]
  #fig("images/project-1-dashboard.png")[Dashboard]
  #fig("images/p1_sky_cutout_with_vectors.png")[Sky Cutout With Vectors]
]

#slide[
  = Project 2: Fitting Spectral Lines
  #v(2em)
  Raw peaks → candidate redshifts → voting cluster → forward validation

  #v(0.7em)

  1. Detect significant emission peaks
  2. Generate possible redshifts from every peak–line pairing
  3. Look for clusters in redshift space
  4. Predict all expected lines at candidate z
  5. Score the solution by consistency, residuals, and unmatched lines

  Agreed $H_0$ value: 67.6 km/s/Mpc

  #fig("images/pair_fitting.png")[Automatically Detected Lines]
]

#slide[
  = Project 3: Distance To Open Cluster M25
  #v(0.8em)

  Clean Gaia member selection → Tighter CMD sequence

  #v(0.6em)

  Distance Numbers:
  - Gaia parallax distance: 662.8 pc
  - Bailer-Jones photogeometric distance: 646.9 pc
  - Cepheid Period-Wesenheit distance: 658.4 pc
  - CMD fit distance: 691.8 pc

  #v(0.8em)

  AsteCA fits a PARSEC provided isochrone over:
  - Extinction $A_V$: $1.55$ vs $1.62$
  - Age: $79.4 "My"$
  #fig("images/ms25_isochrone.png")[Isochrone Fit for Selected Members]
]

#slide[

  = Project 4: Light Curve of BL Lac Object

  #fig(
    "images/bl_lac_differential_curve.png",
    height: 80%,
  )[Combined Light Curve]
]

#slide[
  = Project 5
  #columns(2)[
    I additionally tracked:
    - Flux conservation after convolution
    - Fit residuals and reduced chi-square
    - Monte Carlo uncertainty maps

    *Core fitted regions remain stable,
    while map extent depends strongly on threshold policy.*
    #colbreak()
    #fig(
      "images/example_pixel_fit.png",
    )[Pixel Fit]
    #colbreak()
  ]
]

#slide[
  #fig("images/td_nh2_qc_maps.png")[$n(H_2)$ maps and analysis]
]
