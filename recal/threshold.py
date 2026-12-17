import numpy as np


def correct(p, pi_new, pi_ref, eps=1e-6):
    """Bayes prior-shift correction of posteriors.

    p'  = (pi_new/pi_ref) p / [ (pi_new/pi_ref) p + ((1-pi_new)/(1-pi_ref)) (1-p) ]
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    pi_new = float(np.clip(pi_new, 1e-3, 1 - 1e-3))
    a = pi_new / pi_ref
    b = (1 - pi_new) / (1 - pi_ref)
    return a * p / (a * p + b * (1 - p))