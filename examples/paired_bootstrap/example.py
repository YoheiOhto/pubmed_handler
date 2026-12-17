"""対応のある差の信頼区間を算出し、図にする"""
def plot(a, b, *, seed, repeats, level, ax=None):
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import bootstrap

    def difference(x, y, axis=-1):
        return np.mean(x - y, axis=axis)

    result = bootstrap((np.asarray(a), np.asarray(b)), difference, paired=True,
                       rng=np.random.default_rng(seed), n_resamples=repeats, confidence_level=level)
    low, high = result.confidence_interval
    center = difference(np.asarray(a), np.asarray(b))
    if not np.isfinite([low, center, high]).all():
        raise ValueError("undefined interval")
    if ax is None:
        _, ax = plt.subplots()
    ax.hlines(0, low, high)
    ax.scatter([center], [0])
    ax.axvline(0, linestyle="--", color="gray")
    ax.set_xlabel(f"Mean paired difference (A - B), {level:.1%} CI")
    ax.set_yticks([])
    return center, low, high
