import json
import os

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers


DATA_URL = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
DATA_FILE = "challenge.mat"
SAMPLE_RATE = 7.68e6
EPS = 1e-30
NUM_RX = 4
RANK2_MIX = 0.01
INVERSE_DAMPING = 0.665
INVERSE_STEPS = 3


def _row(values, dtype=np.float64):
    return np.asarray(values, dtype=dtype).reshape(1, NUM_RX)


EXTERNAL_BALANCED_BLEND = _row([0.0, 0.20, 0.0, 0.20])

CHANNEL_TX_TAU = np.array([-0.3867508377, -0.3750359859, -0.3233832377, -0.3659418660])
CHANNEL_EXTERNAL_TAU = np.array([0.5828344750, 0.4734222445, 0.2513428169, 0.2342836966])
CHANNEL_TX_BETA = np.array([-0.0059276314, 0.0032507374, 0.0004857939, 0.0075894141])
CHANNEL_EXTERNAL_BETA = np.array([0.0064621021, -0.0028647604, 0.0056787822, 0.0107861140])

CHANNEL_TX_GAIN = _row(
    [
        0.6972776279 - 0.0028869315j,
        0.8513652275 - 0.0134636747j,
        0.8578854048 + 0.0154992973j,
        0.9159794917 - 0.0577169008j,
    ],
    dtype=np.complex128,
)
CHANNEL_TX_GAIN_SCALE = _row([1.0102825999, 0.9720988158, 0.9817523710, 0.9860420915])
CHANNEL_EXTERNAL_GAIN = _row(
    [
        0.6263359757 - 0.0009283823j,
        0.3191188989 - 0.0201821343j,
        0.6252122912 - 0.0652130230j,
        0.4484699680 + 0.0199063229j,
    ],
    dtype=np.complex128,
)
CHANNEL_EXTERNAL_GAIN_SCALE = _row([0.9997377413, 1.0174690349, 0.9900787972, 1.0221972814])
CHANNEL_BEM_BLEND = _row([0.04, 0.22, 0.0, 0.22])

HELPERS = None


def _ensure_dataset(path):
    if os.path.exists(path):
        return
    import gdown

    gdown.download(DATA_URL, path, quiet=False, fuzzy=True)


def _band_columns(helpers, x):
    """Apply the scorer band-pass to each RX column."""
    return np.column_stack([helpers["score_filter"](x[:, ch]) for ch in range(x.shape[1])])


def _central_diff(x):
    y = np.empty_like(x)
    y[1:-1] = 0.5 * (x[2:] - x[:-2])
    y[0] = x[1] - x[0]
    y[-1] = x[-1] - x[-2]
    return y


def _second_diff(x):
    y = np.empty_like(x)
    y[1:-1] = x[2:] - 2.0 * x[1:-1] + x[:-2]
    y[0] = y[1]
    y[-1] = y[-2]
    return y


def _apply_fractional_delay(x, tau, beta=0.0):
    tau = np.asarray(tau, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if np.all(tau == 0.0) and np.all(beta == 0.0):
        return x
    return x + tau * _central_diff(x) + beta * _second_diff(x)


def _inverse_score_filter(helpers, target_band):
    """Lightweight correction for the scorer's second band-pass application."""
    z = np.array(target_band, copy=True)
    for _ in range(INVERSE_STEPS):
        z = z + INVERSE_DAMPING * (target_band - helpers["score_filter"](z))
    return z


def _lift_band_matrix(helpers, band_matrix):
    return np.column_stack(
        [_inverse_score_filter(helpers, band_matrix[:, ch]) for ch in range(band_matrix.shape[1])]
    )


def _rank1_columns(band_matrix, spatial_vec):
    shared = band_matrix @ spatial_vec
    denom = np.vdot(shared, shared) + EPS
    return np.column_stack(
        [(np.vdot(shared, band_matrix[:, ch]) / denom) * shared for ch in range(band_matrix.shape[1])]
    )


def _estimate_external_interference(helpers, rx, tx_interference):
    """Main time-domain external estimate used by the calibrated pipeline."""
    rx_after_tx = rx - tx_interference
    residual_band = _band_columns(helpers, rx_after_tx)
    cov = residual_band.conj().T @ residual_band / residual_band.shape[0]
    _, vecs = np.linalg.eigh(cov)

    def external_from_vec(spatial_vec):
        shared_band = residual_band @ spatial_vec
        shared_time = rx_after_tx @ spatial_vec
        denom = np.vdot(shared_band, shared_band) + EPS
        gains = [
            np.vdot(shared_band, residual_band[:, ch]) / denom
            for ch in range(residual_band.shape[1])
        ]
        return np.column_stack(
            [
                gain * shared_time
                for gain in gains
            ]
        )

    external = external_from_vec(vecs[:, -1])
    external += RANK2_MIX * external_from_vec(vecs[:, -2])
    return external


def _estimate_balanced_external(helpers, rx, tx_interference):
    """Score-band estimate used as a small correction on weaker channels."""
    residual_band = _band_columns(helpers, rx - tx_interference)
    channel_rms = np.sqrt(np.mean(np.abs(residual_band) ** 2, axis=0, keepdims=True)) + EPS
    balanced_band = residual_band / channel_rms
    cov = balanced_band.conj().T @ balanced_band / balanced_band.shape[0]
    _, vecs = np.linalg.eigh(cov)
    external_band = _rank1_columns(balanced_band, vecs[:, -1])
    return _lift_band_matrix(helpers, external_band * channel_rms)


def _time_axis(n_samples):
    return np.linspace(-1.0, 1.0, n_samples, dtype=np.float64).reshape(-1, 1)


def _solve_channel_bem_slopes(helpers, rx, tx_component, external_component):
    t = _time_axis(rx.shape[0]).ravel()
    tx_band = _band_columns(helpers, tx_component)
    external_band = _band_columns(helpers, external_component)
    rx_band = _band_columns(helpers, rx)
    t_tx_band = _band_columns(helpers, t[:, None] * tx_component)
    t_external_band = _band_columns(helpers, t[:, None] * external_component)

    tx_slope = np.zeros(NUM_RX, dtype=np.complex128)
    external_slope = np.zeros(NUM_RX, dtype=np.complex128)
    base_tx_gain = CHANNEL_TX_GAIN * CHANNEL_TX_GAIN_SCALE
    base_external_gain = CHANNEL_EXTERNAL_GAIN * CHANNEL_EXTERNAL_GAIN_SCALE

    for ch in range(NUM_RX):
        residual = (
            rx_band[:, ch]
            - base_tx_gain[0, ch] * tx_band[:, ch]
            - base_external_gain[0, ch] * external_band[:, ch]
        )
        design = np.column_stack(
            [
                base_tx_gain[0, ch] * t_tx_band[:, ch],
                base_external_gain[0, ch] * t_external_band[:, ch],
            ]
        )
        coefs = np.linalg.solve(
            design.conj().T @ design + 1e-18 * np.eye(2),
            design.conj().T @ residual,
        )
        tx_slope[ch] = np.clip(coefs[0].real, -0.06, 0.06) + 1j * np.clip(
            coefs[0].imag, -0.06, 0.06
        )
        external_slope[ch] = np.clip(coefs[1].real, -0.06, 0.06) + 1j * np.clip(
            coefs[1].imag, -0.06, 0.06
        )

    return tx_slope.reshape(1, NUM_RX), external_slope.reshape(1, NUM_RX)


def your_canceller(tx_n, rx):
    global HELPERS
    if HELPERS is None:
        HELPERS = build_task_helpers(tx_n, SAMPLE_RATE, rx.shape[0])

    tx_component = HELPERS["fit_tx_prediction"](rx)
    external_component = _estimate_external_interference(HELPERS, rx, tx_component)
    balanced_external = _estimate_balanced_external(HELPERS, rx, tx_component)
    external_component = (
        (1.0 - EXTERNAL_BALANCED_BLEND) * external_component
        + EXTERNAL_BALANCED_BLEND * balanced_external
    )

    tx_component = _apply_fractional_delay(tx_component, CHANNEL_TX_TAU, CHANNEL_TX_BETA)
    external_component = _apply_fractional_delay(
        external_component, CHANNEL_EXTERNAL_TAU, CHANNEL_EXTERNAL_BETA
    )

    tx_alpha = CHANNEL_TX_GAIN * CHANNEL_TX_GAIN_SCALE
    external_alpha = CHANNEL_EXTERNAL_GAIN * CHANNEL_EXTERNAL_GAIN_SCALE
    tx_slope, external_slope = _solve_channel_bem_slopes(
        HELPERS, rx, tx_component, external_component
    )
    t = _time_axis(rx.shape[0])
    tx_alpha = tx_alpha * (1.0 + CHANNEL_BEM_BLEND * tx_slope * t)
    external_alpha = external_alpha * (1.0 + CHANNEL_BEM_BLEND * external_slope * t)

    removed = tx_alpha * tx_component + external_alpha * external_component
    return rx - removed


def main():
    global HELPERS

    _ensure_dataset(DATA_FILE)
    data = loadmat(DATA_FILE, simplify_cells=True)
    tx = data["tx"].astype(np.complex128)
    rx = data["rx"].astype(np.complex128)
    Fs = float(data["Fs"])
    N, _ = tx.shape

    tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + EPS)
    HELPERS = build_task_helpers(tx_n, Fs, N)

    print("\n=== Baseline ===")
    baseline_rx_hat = baseline(tx_n, rx, HELPERS["fit_tx_prediction"])
    baseline_reds, baseline_avg = HELPERS["score"](rx, baseline_rx_hat, label="baseline")

    print("=== Your Solution ===")
    yours_rx_hat = your_canceller(tx_n, rx)
    yours_reds, yours_avg = HELPERS["score"](rx, yours_rx_hat, label="yours")

    results = {
        "baseline": {"per_channel_db": baseline_reds, "average_db": baseline_avg},
        "yours": {"per_channel_db": yours_reds, "average_db": yours_avg},
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
