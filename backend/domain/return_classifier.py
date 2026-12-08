"""Tremor-aware return-curve classification core.

After the old wooden swing door was refitted with a light axle the protractor is
still read by hand.  Sub-degree reading jitter used to be summed into the raw
``reversal_deg`` feature, so a single genuine centre-return curve could be read
as a 返跳 (bounce) and the bench kept opening adjustment orders.

This module keeps the documented family Gaussian Naive Bayes model (trained on
the archived ``return_exemplars`` snapshot) but feeds it tremor-robust
features: a deadbanded reverse accumulation that ignores hand jitter, a robust
settling time and the averaged tail error.  Deterministic morphology guards
reconcile the posterior with the physical shape and every verdict carries a
machine-readable ``basis`` used by the bench ledger's stop-signing summary.

The module is pure Python/numpy/sklearn plus the local feature helper so it can
be exercised without a database.
"""

from __future__ import annotations

import hashlib
import threading
from random import Random

import numpy as np
from sklearn.naive_bayes import GaussianNB

from domain.curve_features import window

NORMAL = "normal"
DRAG = "drag"
BOUNCE = "bounce"
CLASSES = (NORMAL, DRAG, BOUNCE)

#: Point-to-point counter-motion below this many degrees is treated as protractor
#: hand tremor and removed from the reverse-accumulation feature.  Real return
#: legs in the archived bounce family are >= 2.3 deg per leg.
TREMOR_GATE_DEG = 0.8
#: A deadbanded reverse accumulation at/above this confirms a real bounce leg.
BOUNCE_LEG_MIN_DEG = 1.5
#: Slack allowed on the two-point tail centre when judging robust settlement.
#: The tail centre is the mean of the last two readings, which already averages
#: independent tremor; the allowance covers the residual low-frequency hand
#: shake on those two readings.  It stays far below a real drag tail (several
#: degrees outside the band), and the strict raw last-two band result remains
#: persisted as ``within_band`` for the independent witness audit.
TAIL_CENTER_SLACK_DEG = 0.6
#: Tail centre error beyond ``band + this`` together with slow early closure is
#: a drag signature (a true drag archive ends several degrees outside the band).
DRAG_TAIL_EXTRA_DEG = 0.9
DRAG_OPENING_SPEED_MAX = 16.0

#: Model feature order.  The first four names match the persisted judgment
#: columns so training rows and scored traces use an identical vector layout.
MODEL_FEATURES = (
    "resting_error_deg",
    "reversal_deg",
    "opening_speed",
    "settled_at_ms",
)

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, dict] = {}
_CACHE_MAX_ENTRIES = 16


def normalize_direction(direction: str, angles) -> list[float]:
    """Map either physical direction onto the family's positive release arc."""
    sign = 1.0 if direction == "cw" else -1.0
    return [sign * float(angle) for angle in angles]


def deadband_reversal(positions, gate: float = TREMOR_GATE_DEG) -> float:
    """Cumulative counter-closing motion after a per-step tremor deadband.

    The legacy metric sums every positive increment.  Hand tremor produces many
    sub-gate upticks on an otherwise monotone closing curve; subtracting the
    gate from each positive step makes those vanish while genuine reverse legs
    (multi-degree) survive with their amplitude mostly intact.
    """
    total = 0.0
    for first, second in zip(positions, positions[1:]):
        delta = second - first
        if delta > 0:
            total += max(0.0, delta - gate)
    return total


def robust_settled_at(elapsed_ms, positions, band: float) -> int:
    """First sample from which the curve stays inside the tremor-aware band.

    If the tail is still shaky at the last sample we report the last measured
    time rather than an artificial ``last + 1000`` sentinel, which would push
    the model feature far outside every class's training range.
    """
    limit = float(band) + TAIL_CENTER_SLACK_DEG
    for index, position in enumerate(positions):
        if all(abs(value) <= limit for value in positions[index:]):
            return int(elapsed_ms[index])
    return int(elapsed_ms[-1])


def analyze_curve(elapsed_ms, angle_deg, resting_band_deg: float = 0.6) -> dict:
    """Extract the tremor-robust feature vector plus traceable diagnostics."""
    positions = [float(value) for value in angle_deg]
    canonical = window(list(elapsed_ms), positions)
    tail = positions[-2:]
    tail_center_error = abs(sum(tail) / len(tail))
    tail_max = max(abs(value) for value in tail)
    return {
        # ---- model / persisted columns (robustized where tremor matters) ----
        "resting_error_deg": canonical["resting_error_deg"],
        "reversal_deg": deadband_reversal(positions),
        "opening_speed": canonical["opening_speed"],
        "settled_at_ms": robust_settled_at(elapsed_ms, positions, resting_band_deg),
        # ---- diagnostics kept for the stop-signing basis / audit ----
        "raw_reversal_deg": float(canonical["reversal_deg"]),
        "raw_settled_at_ms": int(canonical["settled_at_ms"]),
        "tail_center_error_deg": tail_center_error,
        "tail_max_deg": float(tail_max),
        "tail_spread_deg": abs(tail[0] - tail[1]),
        "tremor_gate_deg": TREMOR_GATE_DEG,
    }


def feature_vector(features: dict) -> np.ndarray:
    return np.array([[float(features[key]) for key in MODEL_FEATURES]], dtype=float)


def _refs_fingerprint(refs) -> str:
    digest = hashlib.sha256()
    for row in refs:
        digest.update(str(row["observed_class"]).encode("utf-8"))
        digest.update(b"|")
        digest.update(",".join(str(int(t)) for t in row["elapsed_ms"]).encode("utf-8"))
        digest.update(b"|")
        digest.update(",".join(f"{float(a):.6f}" for a in row["angle_deg"]).encode("utf-8"))
        digest.update(b";")
    return digest.hexdigest()


def _augment_with_tremor(refs, seed: int):
    """Add deterministic hand-tremor copies so the GNB is calibrated to jitter."""
    rnd = Random(seed)
    augmented = list(refs)
    noise_levels = (0.25, 0.45, 0.65, 0.9)
    for row in refs:
        base_angles = [float(a) for a in row["angle_deg"]]
        for sigma in noise_levels:
            augmented.append({
                "observed_class": row["observed_class"],
                "elapsed_ms": list(row["elapsed_ms"]),
                "angle_deg": [value + rnd.uniform(-sigma, sigma) for value in base_angles],
            })
    return augmented


def fit_model(refs, *, augment: bool = True) -> GaussianNB:
    """Fit the family Gaussian Naive Bayes on robust features."""
    train_rows = _augment_with_tremor(refs, 0x484558494E30) if augment else list(refs)
    design = np.array(
        [[analyze_curve(row["elapsed_ms"], row["angle_deg"])[key] for key in MODEL_FEATURES]
         for row in train_rows],
        dtype=float,
    )
    targets = [row["observed_class"] for row in train_rows]
    return GaussianNB(var_smoothing=1e-6).fit(design, targets)


def get_model(refs) -> dict:
    """Return a cached fitted bundle for an exact reference snapshot."""
    key = _refs_fingerprint(refs)
    with _CACHE_LOCK:
        bundle = _MODEL_CACHE.get(key)
        if bundle is None:
            model = fit_model(refs)
            bundle = {"model": model, "classes": tuple(str(c) for c in model.classes_)}
            if len(_MODEL_CACHE) >= _CACHE_MAX_ENTRIES:
                _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
            _MODEL_CACHE[key] = bundle
        return bundle


def reconcile(features: dict, probabilities: dict, model_class: str, band: float):
    """Reconcile the GNB posterior with deterministic morphology guards.

    Returns ``(final_class, guards, reasons)``.  Guards only override the model
    on decisive physical evidence; every decision gets a Chinese explanation
    that the bench interface can surface as the stop-signing basis.
    """
    reasons: list[str] = []
    guards: list[str] = []
    robust_reversal = float(features["reversal_deg"])
    tail_error = float(features["resting_error_deg"])
    speed = float(features["opening_speed"])

    if robust_reversal >= BOUNCE_LEG_MIN_DEG:
        guards.append("deadband_reversal")
        reasons.append(
            f"死区后反向累计 {robust_reversal:.2f}° ≥ 真实返跳确证线 {BOUNCE_LEG_MIN_DEG:.1f}°"
            f"（手抖死区 {TREMOR_GATE_DEG:.1f}°，未滤波累计 {features['raw_reversal_deg']:.2f}°），"
            "属真实运动反向而非量角器手抖"
        )
        return BOUNCE, guards, reasons

    if tail_error > band + DRAG_TAIL_EXTRA_DEG and speed < DRAG_OPENING_SPEED_MAX:
        guards.append("slow_tail")
        reasons.append(
            f"末段平均误差 {tail_error:.2f}° 仍远大于门体回位容差 {band:.1f}°，"
            f"且开头两段平均回位速度仅 {speed:.1f}°/s（< {DRAG_OPENING_SPEED_MAX:.0f}），判为拖滞"
        )
        return DRAG, guards, reasons

    # Tremor-safe override: the GNB can over-react to a tremor-perturbed settle
    # time even when the robust morphology is unambiguously a centre return --
    # no confirmed reverse leg, tail centre inside the tremor allowance and a
    # healthy early closure speed.  Real bounce/drag are already caught above.
    tail_settled_like_normal = tail_error <= band + TAIL_CENTER_SLACK_DEG
    if (
        model_class != NORMAL
        and robust_reversal < BOUNCE_LEG_MIN_DEG
        and tail_settled_like_normal
        and speed >= DRAG_OPENING_SPEED_MAX
    ):
        guards.append("tremor_normal_override")
        reasons.append(
            f"模型后验偏向 {model_class}，但死区反向累计仅 {robust_reversal:.2f}°（< 返跳确证线 "
            f"{BOUNCE_LEG_MIN_DEG:.1f}°）、末段中心误差 {tail_error:.2f}° 在手抖容差内、"
            f"开头回位速度 {speed:.1f}°/s 正常，形态学确认为手抖回中，纠正模型判定"
        )
        return NORMAL, guards, reasons

    if model_class != NORMAL:
        guards.append("family_model")
        reasons.append(
            f"门体弧度族高斯模型后验支持 {model_class}：正常 {probabilities.get(NORMAL, 0):.2f}、"
            f"拖滞 {probabilities.get(DRAG, 0):.2f}、返跳 {probabilities.get(BOUNCE, 0):.2f}"
        )
        return model_class, guards, reasons

    reasons.append(
        f"死区过滤后反向累计 {robust_reversal:.2f}° 低于手抖门限 {TREMOR_GATE_DEG:.1f}°，"
        f"末段中心误差 {tail_error:.2f}° 在容差 {band:.1f}° 附近，回位形态正常"
    )
    return NORMAL, guards, reasons


def classify_direction(refs, direction: str, elapsed_ms, angle_deg,
                       resting_band_deg: float = 0.6) -> dict:
    """Classify one normalized seven-point trace and build its judgment row."""
    normalized = normalize_direction(direction, angle_deg)
    features = analyze_curve(elapsed_ms, normalized, resting_band_deg)
    bundle = get_model(refs)
    model = bundle["model"]
    classes = bundle["classes"]
    proba = model.predict_proba(feature_vector(features))[0]
    probabilities = {cls: float(value) for cls, value in zip(classes, proba)}
    model_class = classes[int(np.argmax(proba))]
    model_confidence = float(proba[int(np.argmax(proba))])

    final_class, guards, reasons = reconcile(features, probabilities, model_class,
                                             float(resting_band_deg))
    within_band_raw = bool(features["tail_max_deg"] <= float(resting_band_deg))
    tail_settled = bool(features["resting_error_deg"] <= float(resting_band_deg)
                        + TAIL_CENTER_SLACK_DEG)
    clear = bool(final_class == NORMAL and tail_settled)

    basis = {
        "method": "gaussian-naive-bayes+deadband-tremor-guard",
        "direction": direction,
        "resting_band_deg": float(resting_band_deg),
        "tremor_gate_deg": TREMOR_GATE_DEG,
        "robust_reversal_deg": round(features["reversal_deg"], 4),
        "raw_reversal_deg": round(features["raw_reversal_deg"], 4),
        "tail_center_error_deg": round(features["resting_error_deg"], 4),
        "tail_max_deg": round(features["tail_max_deg"], 4),
        "tail_spread_deg": round(features["tail_spread_deg"], 4),
        "within_band_raw": within_band_raw,
        "tail_settled_robust": tail_settled,
        "model_class": model_class,
        "model_confidence": round(model_confidence, 6),
        "model_probabilities": {cls: round(value, 6) for cls, value in probabilities.items()},
        "guards": guards,
        "reasons": reasons,
        "clear": clear,
    }
    row = {
        "direction": direction,
        "predicted_class": final_class,
        "confidence": float(probabilities.get(final_class, model_confidence)),
        "resting_error_deg": features["resting_error_deg"],
        "reversal_deg": features["reversal_deg"],
        "opening_speed": features["opening_speed"],
        "settled_at_ms": features["settled_at_ms"],
        "within_band": within_band_raw,
        # extended columns (migration 050)
        "model_class": model_class,
        "model_confidence": model_confidence,
        "raw_reversal_deg": features["raw_reversal_deg"],
        "tremor_gate_deg": TREMOR_GATE_DEG,
        "tail_settled": tail_settled,
        "clear": clear,
        "basis": basis,
    }
    return row


def _direction_message(direction: str, predicted_class: str, basis: dict) -> str:
    direction_cn = "顺向(cw)" if direction == "cw" else "逆向(ccw)"
    reasons = basis.get("reasons") if isinstance(basis, dict) else None
    if reasons:
        return f"{direction_cn}：{reasons[0]}"
    label = {NORMAL: "正常", DRAG: "拖滞", BOUNCE: "返跳"}.get(predicted_class, predicted_class)
    return f"{direction_cn}：两向分类为 {label}，不满足签收条件"


def signing_summary(session: dict, door: dict, direction_rows, job_status: str | None = None) -> dict:
    """Build the queryable two-direction classification + stop-signing basis.

    ``direction_rows`` may be persisted ``direction_judgments`` rows or the
    in-memory rows produced by :func:`classify_direction`; both carry the same
    keys.  ``job_status`` lets the ledger distinguish a still-running
    assessment from a failed one that can be recovered on the original order.
    """
    band = float(door["resting_band_deg"]) if door is not None else 0.6
    directions = []
    blockers = []
    for row in direction_rows:
        basis = row.get("basis")
        if not isinstance(basis, dict):
            basis = {}
        item = {
            "direction": row["direction"],
            "predicted_class": row["predicted_class"],
            "model_class": row.get("model_class") or basis.get("model_class"),
            "confidence": row["confidence"],
            "within_band": bool(row["within_band"]),
            "tail_settled": row.get("tail_settled"),
            "clear": row.get("clear"),
            "reversal_deg": row["reversal_deg"],
            "raw_reversal_deg": row.get("raw_reversal_deg", basis.get("raw_reversal_deg")),
            "basis": basis,
        }
        directions.append(item)
        if row["predicted_class"] != NORMAL:
            blockers.append({
                "scope": "direction",
                "direction": row["direction"],
                "code": f"class_{row['predicted_class']}",
                "message": _direction_message(row["direction"], row["predicted_class"], basis),
            })
        elif row.get("clear") is False or row.get("tail_settled") is False:
            blockers.append({
                "scope": "direction",
                "direction": row["direction"],
                "code": "tail_not_settled",
                "message": (
                    f"{'顺向(cw)' if row['direction'] == 'cw' else '逆向(ccw)'}："
                    f"末段中心误差 {row.get('resting_error_deg', row.get('basis', {}).get('tail_center_error_deg'))}° "
                    f"未进入手抖容差回位带 {band:.1f}°，停签待返调"
                ),
            })

    state = session.get("state")
    if state == "recording" and len(directions) < 2:
        missing = []
        present = {item["direction"] for item in directions}
        if "cw" not in present:
            missing.append("顺向(cw)")
        if "ccw" not in present:
            missing.append("逆向(ccw)")
        blockers.append({
            "scope": "revision", "direction": None, "code": "traces_incomplete",
            "message": "两向七点录入未齐，尚缺：" + "、".join(missing) + "；齐套后调用 assess 首诊",
        })
    elif state == "queued" and not directions and job_status != "failed":
        blockers.append({
            "scope": "job", "direction": None, "code": "assessment_running",
            "message": "本修订首诊计算中，结论写入 direction_judgments 后可回查",
        })
    elif state == "witnessed":
        blockers = []

    can_witness = state == "ready" and not blockers
    stop_reasons = [blocker["message"] for blocker in blockers]
    return {
        "revision": session.get("revision"),
        "state": state,
        "door_code": session.get("door_code"),
        "resting_band_deg": band,
        "can_witness": can_witness,
        "witnessed": state == "witnessed",
        "blockers": blockers,
        # Alias kept explicit so callers reading "stop_reasons"/"stop_basis"
        # find the same stop-signing rationale.
        "stop_reasons": stop_reasons,
        "stop_basis": stop_reasons,
        "directions": directions,
        "rule": (
            "两向均判 normal 且鲁棒末段回位才置 ready 供独立见证；"
            "within_band 保留原始末两点对门体容差的判定，basis 记录手抖死区与停签依据"
        ),
    }
