"""Raw/corrected crossover with paired calibration-bootstrap uncertainty."""
import numpy as np


def first_crossing(x, difference):
    x, d = np.asarray(x), np.asarray(difference)
    i = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    if not len(i):
        return float('nan')
    j = i[0]
    return float(x[j] - d[j] * (x[j+1]-x[j]) / (d[j+1]-d[j]))


def crossover_summary(x, expected, curves):
    samples = np.array([first_crossing(x, c-r) for c,r in zip(curves['corrected'], curves['raw'])])
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        raise ValueError('No calibration-bootstrap crossovers in plotted range')
    low, high = np.percentile(valid, [15.87,84.13])
    return dict(value=first_crossing(x, expected['corrected']-expected['raw']),
                lower=float(low), upper=float(high), samples=valid.tolist(),
                n_boot=len(samples), n_crossing=len(valid))
