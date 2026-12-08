"""Family Gaussian Naive Bayes entry point.

The model itself and the tremor-robust feature extraction live in
:mod:`domain.return_classifier`; this module keeps the historical
``predict(refs, traces)`` call shape used by the assessment worker so the
existing queue/task wiring (and any direct callers) keeps working.
"""

from domain import return_classifier


def predict(refs, traces, resting_band_deg: float = 0.6):
    """Score normalized two-direction traces against a reference snapshot.

    Each trace row needs ``direction``, ``elapsed_ms`` and ``angle_deg``;
    returned rows carry ``direction``, ``predicted_class``, ``confidence``,
    the four persisted feature columns and the tremor-aware basis.
    """
    return [
        return_classifier.classify_direction(
            refs,
            trace["direction"],
            trace["elapsed_ms"],
            trace["angle_deg"],
            resting_band_deg,
        )
        for trace in traces
    ]
