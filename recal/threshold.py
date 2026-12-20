import numpy as np


def correct(p, pi_new, pi_ref, eps=1e-6):
    """Apply Bayes prior-shift correction to predicted probabilities.

    Adjusts predicted probabilities based on the difference
    between the new class prior and the reference class prior.
    """
    # Clip probabilities to avoid numerical instability
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)

    # Keep the new class prior within a valid probability range
    pi_new = float(np.clip(pi_new, 1e-3, 1 - 1e-3))

    # Calculate positive and negative class adjustment factors
    a = pi_new / pi_ref
    b = (1 - pi_new) / (1 - pi_ref)

    # Return the corrected probabilities
    return a * p / (a * p + b * (1 - p))