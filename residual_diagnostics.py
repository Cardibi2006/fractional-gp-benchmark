import numpy as np

def estimate_hurst_dfa(series, window_sizes=None):
    """
    Estimate the Hurst exponent of a time series using Detrended Fluctuation Analysis.
    A value close to 0.5 indicates white noise (no long memory).
    A value > 0.5 indicates long-range dependence (memory not fully extracted).
    """
    series = np.asarray(series).flatten()
    y = np.cumsum(series - np.mean(series))

    if window_sizes is None:
        max_window = len(series) // 4
        if max_window < 4:
            raise ValueError("Series too short for DFA.")
        window_sizes = np.unique(
            np.logspace(np.log10(4), np.log10(max_window), 20).astype(int)
        )

    F = []
    for n in window_sizes:
        segments = len(y) // n
        if segments == 0:
            continue
        rms = []
        for i in range(segments):
            seg = y[i * n:(i + 1) * n]
            x = np.arange(n)
            coeffs = np.polyfit(x, seg, 1)
            trend = np.polyval(coeffs, x)
            rms.append(np.mean((seg - trend) ** 2))
        F.append(np.sqrt(np.mean(rms)))

    F = np.array(F)
    valid = F > 0
    if valid.sum() < 2:
        return np.nan

    poly = np.polyfit(np.log(window_sizes[valid]), np.log(F[valid]), 1)
    return poly[0]