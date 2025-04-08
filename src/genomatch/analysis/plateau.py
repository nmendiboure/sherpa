import numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt
from itertools import groupby

def detect_plateau(x, y, window_size, threshold, min_duration=0.01):
    """Detects the longest plateau region above a threshold * max(smoothed_signal)."""
    smoothed = uniform_filter1d(y, size=window_size)
    peak_val = np.max(smoothed)
    mask = smoothed >= threshold * peak_val
    idx = np.where(mask)[0]

    if len(idx) == 0:
        return None, smoothed, 0

    groups = [list(g) for k, g in groupby(idx, key=lambda i, c=iter(range(len(idx))): i - next(c))]
    longest = max(groups, key=len)
    duration = len(longest) / len(x)

    if duration < min_duration:
        return None, smoothed, 0

    plateau_start_x = x[longest[0]]
    plateau_end_x = x[longest[-1]]

    return (plateau_start_x, plateau_end_x), smoothed, duration


def find_optimal_plateau(x, y, max_attempts=1000, min_duration=0.05, verbose=True):
    """
    Iteratively searches for optimal plateau by adjusting smoothing and threshold.
    Maximizes plateau duration above a relative threshold of the smoothed peak.
    """
    best_plateau = None
    best_duration = 0
    best_params = (0., 0.)
    best_smoothed = None

    np.random.seed(42)

    for attempt in range(max_attempts):
        # Random search within specified ranges
        window_size = np.random.choice(np.arange(5001, 20001, 1000))
        threshold = np.round(np.random.uniform(0.79, 0.99), 3)

        try:
            result, smoothed, duration = detect_plateau(x, y, window_size, threshold)

            if verbose:
                print(f"Try {attempt+1}: window={window_size}, threshold={threshold} → duration={duration:.3f}")

            if result and threshold > best_params[1] and (duration >= min_duration or duration >= best_duration):
                best_duration = duration
                best_plateau = result
                best_params = (window_size, threshold)
                best_smoothed = smoothed

        except Exception as e:
            if verbose:
                print(f"Try {attempt+1} failed: {e}")

    return best_plateau, best_smoothed, best_params, best_duration


if __name__ == "__main__":
    # Load your data
    npz_path = "/home/adminico/Documents/projects-data/genomatch/outputs/2025-04-08-10-39-38/3144911848/records/LY_aggregated.npz"
    data = np.load(npz_path)
    dlc_array = data["aggr_dlc"][0]
    timepoints = list(range(dlc_array.shape[0]))

    # Run auto plateau detection
    plateau_range, smoothed_y, params, dur = find_optimal_plateau(timepoints, dlc_array, max_attempts=300, min_duration=0.1)

    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(timepoints, dlc_array, alpha=0.4, label='Raw signal')
    plt.plot(timepoints, smoothed_y, label='Smoothed')
    if plateau_range:
        plt.axvspan(*plateau_range, color='orange', alpha=0.3, label='Detected Plateau')
        plt.title(f"Optimal Plateau Detected (Window={params[0]}, Threshold={params[1]}, Duration={dur:.3f})")
    else:
        plt.title("No Plateau Detected")
    plt.xlabel("Time")
    plt.ylabel("Proportion of D-loops")
    plt.legend()
    plt.tight_layout()
    plt.show()
