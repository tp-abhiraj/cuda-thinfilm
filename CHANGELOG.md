# Changelog

## 1.1.0 — manuscript revision

### Performance
- **Batched finite-difference gradients in local refinement.** For gradient-based
  methods (L-BFGS-B by default), `optimize_stack` now evaluates the current design and
  its N perturbed copies in one `MeritFunction.evaluate_batch` call, instead of N + 1
  sequential calls. The step rule follows SciPy's 2-point default, so the optimizer takes
  the same steps; refinement and the refinement stage of needle synthesis now benefit from
  the GPU. `batched_gradient=False` restores SciPy's sequential differences. The result
  reports `designs_evaluated` next to `nfev`.

### Physics fixes
- **Batched merit evaluation ignored per-target angle and polarization.**
  `MeritFunction.evaluate_batch`, used by differential evolution and needle synthesis,
  computed every target at the stack's own angle and polarization, so multi-angle or
  polarization-specific targets were silently evaluated at the stack's settings. It now
  computes spectra once per distinct (angle, polarization) pair and matches the
  single-design `evaluate()` to 1e-8 (regression test
  `test_batched_merit_respects_target_angle_and_polarization`).
- **Exit-medium branch rule.** The longitudinal factor q = N cos(theta) in the
  semi-infinite exit medium now always takes the decaying branch, Im(q) <= 0
  (convention N = n - ik, waves exp[i(wt - k0 q z)]). NumPy/CuPy return the principal
  root, which gave a *growing* evanescent wave beyond the critical angle. This
  affected attenuated-total-reflection / Kretschmann (surface-plasmon) geometries; the
  CPU, CUDA (all three kernels), S-matrix and admittance code paths are fixed.
  The branch of q inside finite layers does not affect r and t of the 2x2 TMM (the
  characteristic matrix is even in q) and is unchanged there; the S-matrix path also
  applies the decaying branch to finite layers.
- **Field distribution (`field_distribution`).** Incident-medium and substrate waves now
  use the same exp(-i k z) forward-wave convention as the transfer matrices (previously
  the standing wave in the incident medium was mirrored and the field grew inside an
  absorbing substrate). p-polarised amplitudes in the incident medium and substrate were
  corrected (Ex/Ez decomposition of the tangential-field coefficients).
- **Layer-resolved absorption, p-polarisation.** The incident power flux is now
  normalised with |cos theta0|^2 for p-polarisation; previously A_j was underestimated by
  cos^2(theta0) at oblique incidence (normal incidence and s-polarisation were correct).
- **Absorption profile.** `calculate_spatial_absorption_profile` now returns
  Q(z) = n alpha |E|^2 / Re(N0 cos theta0), so that its integral over a layer equals A_j.

### Performance / reporting
- Dispersion look-ups are memoised per material inside `_get_expanded_stack`
  (an (HL)^n stack with 1000 layers now evaluates the material models twice, not 1000 times).
- `optimize_stack` returns `nfev` and `nit`.
- New `benchmarks/benchmark_revision.py`: independent layer and wavelength scans,
  single-thread and all-core NumPy baselines, CUDA-event kernel timing and end-to-end
  timing, explicit cold-start measurement, median/IQR reporting, JSON/Markdown output.

### Tests and demonstrations
- New `tests/test_revision_physics.py` (Kretschmann SPR reference, sum of A_j = A for
  s/p at oblique incidence, integral of Q(z) = A_j, decay in absorbing substrate, field
  continuity).
- New `demonstration/fig1_antireflection_multilayer.py` (multilayer AR design optimised by
  differential evolution, used for Fig. 2 of the revised manuscript).
