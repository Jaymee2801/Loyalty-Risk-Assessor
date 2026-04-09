#!/usr/bin/env python3
"""
=============================================================
 Model : Customer Churn Predictor
 File  : churn_predictor.onnx
 Input : features  shape [1, 5]  float32
 Output: churn_score  shape [1, 1]         float32
 Score < 0.5  → LIKELY TO STAY 💚
 Score ≥ 0.5  → LIKELY TO CHURN 🔴

 Run   : python run_churn_predictor.py
 Needs : pip install onnxruntime numpy
=============================================================
"""

import numpy as np
import onnxruntime as rt
import os, sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "churn_predictor.onnx")

FEATURES = [
    ('days_inactive_norm', 'Days since last login / 30', '0.0–5.0'),
    ('support_tickets', 'Open support tickets count', '0–10'),
    ('billing_complaints', 'Billing complaints in 90 days', '0–5'),
    ('usage_drop', 'Usage drop vs prior 30 days (0–1)', '0.0–1.0'),
    ('competitors_mentioned', 'Competitor mentions in chats', '0–5'),
]

LABEL_LOW  = "LIKELY TO STAY 💚"
LABEL_HIGH = "LIKELY TO CHURN 🔴"

# ── load model ──────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_FILE} ...")
try:
    session = rt.InferenceSession(MODEL_FILE)
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
print("  Model loaded OK\n")

def predict(values: list) -> dict:
    """
    Run inference.
    Args:
        values: list of 5 floats (in order of FEATURES above)
    Returns:
        dict with keys: score, label, confidence, bar
    """
    x      = np.array([values], dtype=np.float32)
    raw    = float(session.run(None, {"features": x})[0][0][0])
    label  = LABEL_HIGH if raw >= 0.5 else LABEL_LOW
    conf   = raw if raw >= 0.5 else 1.0 - raw
    filled = int(conf * 20)
    bar    = "█" * filled + "░" * (20 - filled)
    return {"score": raw, "label": label, "confidence": conf, "bar": bar}

def show(result: dict, values: list, scenario: str = ""):
    if scenario:
        print(f"  Scenario   : {scenario}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.6f}")
    print()

# ── built-in demo ────────────────────────────────────────────────────────────
SAMPLES = [
    {"label": "Active happy user", "values": [0.1, 0.0, 0.0, 0.0, 0.0], "expected": "LIKELY TO STAY"},
    {"label": "Churning user", "values": [1.0, 3.0, 2.0, 0.8, 2.0], "expected": "LIKELY TO CHURN"},
    {"label": "At-risk user", "values": [0.6, 2.0, 1.0, 0.5, 1.0], "expected": "LIKELY TO CHURN"},
]

print("=" * 60)
print(f"  Customer Churn Predictor — Demo")
print("=" * 60 + "\n")
for s in SAMPLES:
    show(predict(s["values"]), s["values"], s["label"])

# ── interactive prompt ───────────────────────────────────────────────────────
feature_names = [f[0] for f in FEATURES]
print("✏️  Enter {} comma-separated values (or \'quit\'): ".format(5))
print("   Features: " + ", ".join(feature_names) + "\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not raw:
        continue
    try:
        vals = [float(x.strip()) for x in raw.split(",")]
        if len(vals) != 5:
            print(f"   ⚠  Need exactly 5 values.  Got {len(vals)}.\n")
            continue
        show(predict(vals), vals)
    except ValueError:
        print("   ⚠  Numbers only, please.\n")
