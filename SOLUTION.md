# SMILES-2026 signal interference cancellation solution

## Reproducibility

I used Python 3 with `numpy`, `scipy`, and `gdown`.

One reproducible setup is:

```powershell
uv venv --python 3.11 .venv
.\.venv\Scripts\activate
uv pip install -r requirements.txt
python applicant_solution.py
```

The script expects `challenge.mat` in the repository root. If it is missing, it downloads it automatically. The final metric is written to `results.json` under `results["yours"]["average_db"]`.
The script computes both the baseline and the final solution on every run.

Current local result:

```json
{
  "baseline_average_db": 4.017808733932645,
  "yours_average_db": 13.116383284275418
}
```

Per channel:

| Channel | Score |
|---|---:|
| `ch0` | `15.37 dB` |
| `ch1` | `11.62 dB` |
| `ch2` | `13.31 dB` |
| `ch3` | `12.16 dB` |

## Final approach

The baseline already removes a useful TX-driven nonlinear component, so I kept that as the first stage. After that stage there is still a strong shared residual across the four RX channels, which I treat as an external coherent source.

The final pipeline is:

1. Fit the provided TX model.
2. Estimate the main external component from the RX residual after TX cancellation.
3. Build a second external estimate in the scored band after balancing channel powers.
4. Lift that band-limited estimate back to time domain with a mild iterative correction.
5. Blend that second estimate only into the weaker RX channels.
6. Apply small per-channel fractional-delay and curvature corrections to the TX and external components.
7. Apply per-channel complex gains and a small linear-in-time BEM-style correction.

So the final structure is still simple:

```text
rx_hat = rx - removed_tx - removed_external
```

The biggest gain came from modeling the post-baseline residual as structured interference instead of noise. After that, the most useful refinements were the delay/curvature correction and the conservative channel-dependent gain correction.

I kept the final version conservative because the scorer also checks whether the removed signal is still explainable as TX-driven interference plus a rank-1 shared external component. Some more aggressive fits reduced residual power but failed that guard and scored `0 dB`.

## Experiments and failed attempts

### Score progression

| Stage | Result |
|---|---:|
| Baseline only | `4.02 dB` |
| TX + plain rank-1 residual removal | `7.01 dB` |
| Fixed `TX_ALPHA` / `RANK1_ALPHA` tuning | `9.09 dB` |
| Real per-channel gain calibration | `9.31 dB` |
| Shared external waveform from time-domain residual | `10.11 dB` |
| Guarded complex-gain blends | `10.27 dB` |
| Broader constrained sweep | `10.49 dB` |
| Shared fractional-delay correction | `11.33 dB` |
| Channel-specific fractional-delay correction | `12.12 dB` |
| Delay and gain refinement | `12.90 dB` |
| Curvature term | `12.94 dB` |
| Time-varying BEM correction | `12.98 dB` |
| Channel-budgeted BEM correction | `13.02 dB` |
| Channel-selective band-aware refinement | `13.12 dB` |

### What did not stay

- Re-fitting TX after removing the rank-1 component made the score worse, around `5 dB`.
- Estimating the spatial direction in the scored band and subtracting it directly in time domain failed the explainability guard.
- Full complex per-channel gain calibration looked stronger numerically but failed the unexplained residual guard.
- A debiased TX refit / ALS-style pass was tested, but the first safe variants were only around `10.20 dB`.
- Replacing the whole external stage with a more strongly band-driven reconstruction was worse in this codebase.
- A fully band-aware external estimate on all channels also underperformed the calibrated time-domain version.

### Notes on the later refinements

- The best delay-and-gain candidates around `12.90 dB` were already close to the scorer guard, so later improvements had to stay conservative.
- A global BEM blend was too aggressive, so the useful version was the channel-budgeted one.
- The final band-aware refinement only helped when it was mixed into the weaker channels instead of replacing the whole external model.

## Final note

The final method stays close to the structure of the task: TX leakage is handled by the provided nonlinear model, and the remaining coherent interference is treated as a shared spatial source. Most of the work went into calibrating those two pieces carefully enough to improve the metric without breaking the scorer's validity checks.
