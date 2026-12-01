# Analytic model

FLUMEN's default model predicts the source-plane weak-lensing magnification
PDF. It emulates the semi-analytic lensing calculation with r200 halo edges.
`plane="image"` returns the corresponding image-plane PDF.

Since FLUMEN 0.7.0 the default (`mix3filF-v1`) includes the halo-filament
overlap correction: each filament's density is multiplied by 1 - F(M_f, z),
the fraction of its mass not already in halos above 1e7 Msun (excursion-set
walks, closed to the halo mass fraction of each cosmology). This narrows the
PDF: at Planck the source-plane width of ln(mu) drops by about 14% at z_s=1
and 12% at z_s=3. The previous default (`mix3-v1`, filaments not corrected)
is kept and can be loaded with
`flumen.model.load_analytic_model(version="mix3-v1")`.
A comparison model trained without any filaments (`mix3nofil-v1`) is also
selectable with `version="mix3nofil-v1"`. It is not the default and is less
accurate than the default (validation median error 0.84% of the peak against
0.52%; 14.8% against 5.4% at z_s 0.2–0.3). `version="mix3nofil-v2"` is the same
comparison model with smoothed low-redshift training targets and a wider left-edge
guard tolerance. The guard tolerance removes a failure of v1 at z_s below 0.3 (a flat
plateau or ramp left of the peak). Whether the smoothed targets help is not settled:
two independently trained 8-seed v1 ensembles differ by up to 40% in a redshift band
(z_s 0.3–0.5: 5.0% and 7.2%), v2 lies inside or just below that spread below z_s 0.5,
is better above z_s 1.5 (0.53% against 0.77% and 0.86%) and worse at z_s 0.7–1.0, and a
16-seed v1 ensemble matches v2 overall (0.60% against 0.61%). `version="mix3nofil-v3"`
adds 300 extra training configurations at z_s 0.2–0.35 and is the version to use below
z_s 0.5: at z_s 0.2–0.3 its validation median error is 8.0% of the peak (v1 and its
retraining: 14.1% and 13.2%; default 5.4%) and the 95th percentile and worst case are about
half of v1's (21% and 22%, against 41–44% and 53–62%). Above z_s 1 it is no better than v1.
The remaining low-redshift error comes from the very steep left wall of the no-filament PDF.

## Inputs

Required: source redshift `z_s`. Optional cosmology: `h`, `Om`, `sigma8`, `Ob`,
`ns`, `zeq`, `Ok`, `w0`, `wa`. Defaults are Planck-like. Supported parameter
ranges are exposed by `flumen.TRAINING_RANGE`; `z_s` spans 0.2–12. Curvature
and CPL dark energy are supported within the training domain.

## Accuracy and limits

Against its own semi-analytic targets on the validation split, the median KL
is about 1.3e-5 and the median maximum PDF error is 0.52% of the peak (95th
percentile 2.8%). This is about 1.8 times larger than for `mix3-v1` against
its targets. The largest errors are in the sparse low-z_s corner (z_s < 0.4):
median 5.4% of the peak at z_s 0.2-0.3, up to 46% for very narrow peaks
(width about 0.002 in ln mu). These are validation results, not new test
certification. Low-redshift N10 estimates were checked against analytic
references for `mix3-v1` (a few percent, up to about 5%) and have not been
re-checked for this model.

Below z_s=0.5, predictions depend on the halo-edge assumption. Far low-z
tails can be extrapolated. Original guard limitations remain.

The model is normalized in each requested plane. Finite output grids may
omit probability mass. It does not impose unit flux on the physical analytic
model. The optional older Monte-Carlo backend emulates a different calculation.
Both backends include the halo-filament overlap correction (MC since 0.6.0),
but they treat faint filaments differently: the analytic model keeps every
filament, the Monte-Carlo engine drops filaments below its convergence
threshold. Their PDFs differ, as they did before the correction.

Exact weights, export checks, source hashes and training provenance are kept
in the checkpoint metadata and internal freeze/qualification records.
