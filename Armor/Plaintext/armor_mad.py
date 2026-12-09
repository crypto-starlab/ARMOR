"""MAD filtering shared by plaintext and single-process encrypted ARMOR."""

import numpy as np

from armor_filter_config import MAD_THRESHOLD


def mad_filter(values, candidates=None, *, lower_median=False):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        return [], float('nan')

    def median(samples):
        if lower_median:
            middle = (len(samples) - 1) // 2
            return float(np.partition(samples, middle)[middle])
        return float(np.median(samples))

    center = median(values)
    deviations = np.abs(values - center)
    mad = median(deviations)
    candidates = range(len(values)) if candidates is None else candidates
    if mad == 0:
        return list(candidates), center
    scores = 0.6745 * deviations / mad
    return [index for index in candidates if scores[index] <= MAD_THRESHOLD], center
