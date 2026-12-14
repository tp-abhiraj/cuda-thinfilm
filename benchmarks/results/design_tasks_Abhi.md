| Task | Work done | CPU (s) | GPU (s) | Speed-up |
|---|---|---|---|---|
| A Local refinement (L-BFGS-B) | optimizer_iterations=50, merit_calls=58, designs_evaluated=1218 | 3.958 | 0.320 | 12.36x |
| B Global search (differential evolution) | generations=20, batched_calls=21, designs_per_call=300, spectra_evaluated=6300 | 41.955 | 1.217 | 34.48x |
| C Multi-angle search (0/20/40 deg, DE) | generations=10, batched_calls=11, designs_per_call=300, spectra_evaluated=9900 | 67.639 | 1.827 | 37.02x |
| D Needle synthesis | needle_iterations=2, final_layers=21 | 30.268 | 4.359 | 6.94x |
| E Monte Carlo tolerance | samples=1000 | 6.743 | 0.191 | 35.27x |
