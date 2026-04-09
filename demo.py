"""
demo.py
-------
Demonstration of the two-layer INTERCLASS-nB / S&P 500 direction
prediction framework using synthetic data.

Run:
    python demo.py

The demo proceeds in four stages:
    1. Unit-test the INTERCLASS-nB classifier on a small toy example
    2. Test the criteria builder with a synthetic price matrix
    3. Run the full rolling back-test on a synthetic market (N=50, T=120)
    4. Compare all three aggregation methods

No external data is required — everything uses the synthetic market generator.
"""

import sys
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Unit test INTERCLASS-nB on a 3-stock toy example
# ─────────────────────────────────────────────────────────────────────────────

def test_classifier():
    print("\n" + "="*55)
    print("  STAGE 1 — INTERCLASS-nB Unit Test  (3 stocks, 5 classes)")
    print("="*55)

    from interclass_nb import InterclassNB
    from config import InterclassParams, ClassSchema

    clf = InterclassNB()

    # Three test stocks:
    #   Stock A — all criteria very high  → expect C4 or C5
    #   Stock B — all criteria medium     → expect C2 or C3
    #   Stock C — all criteria very low   → expect C1 or C2
    stocks = [
        [0.90, 0.90, 0.90, 0.90, 0.90, [0.06, 0.12]],   # A: high quality
        [0.50, 0.50, 0.50, 0.50, 0.50, [0.00, 0.04]],   # B: medium quality
        [0.10, 0.10, 0.10, 0.10, 0.10, [-0.08, -0.02]], # C: low quality
    ]

    results = clf.classify(stocks)

    labels = ["A (high)", "B (medium)", "C (low)"]
    for label, r in zip(labels, results):
        print(
            f"  Stock {label:12s} → "
            f"C{r['class_final']} | "
            f"direction={r['direction_score']:+d} | "
            f"credibility={r['credibility']:.3f} | "
            f"conj={r['class_pconj']} disj={r['class_pdisj']}"
        )

    # Basic sanity checks
    assert results[0]["class_final"] >= results[1]["class_final"], \
        "High-quality stock should be in a class ≥ medium-quality stock"
    assert results[1]["class_final"] >= results[2]["class_final"], \
        "Medium-quality stock should be in a class ≥ low-quality stock"
    print("\n  ✓  Ordering constraint satisfied.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Test criteria builder
# ─────────────────────────────────────────────────────────────────────────────

def test_criteria():
    print("\n" + "="*55)
    print("  STAGE 2 — Criteria Builder Test")
    print("="*55)

    from criteria import CriteriaBuilder, validate_criteria_matrix
    from data_utils import SyntheticMarket, SyntheticMarketConfig

    rng = np.random.default_rng(99)
    N, T = 20, 65

    market = SyntheticMarket(
        SyntheticMarketConfig(n_stocks=N, n_periods=T, random_seed=99)
    )

    window = market.get_window(60, training_window=60)
    builder = CriteriaBuilder(training_window=60, sigma_mult=3.0)

    sm, im = builder.fit_transform(
        window["fundamentals"], window["price_matrix"]
    )

    validate_criteria_matrix(sm, im)

    print(f"  Scalar criteria matrix shape  : {sm.shape}")
    print(f"  Interval criteria matrix shape: {im.shape}")
    print(f"  Scalar range  min={sm.min():.4f}, max={sm.max():.4f}")
    print(
        f"  Forecasted return interval range: "
        f"[{im[:,0].min():.4f}, {im[:,1].max():.4f}]"
    )
    print("  ✓  Criteria builder test passed.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Full rolling back-test (single method)
# ─────────────────────────────────────────────────────────────────────────────

def test_pipeline_single():
    print("\n" + "="*55)
    print("  STAGE 3 — Full Rolling Back-Test (index_weight)")
    print("="*55)

    from data_utils import SyntheticMarket, SyntheticMarketConfig
    from pipeline import TwoLayerPipeline

    market = SyntheticMarket(
        SyntheticMarketConfig(
            n_stocks   = 50,
            n_periods  = 100,
            random_seed = 2024,
        )
    )

    pipe = TwoLayerPipeline(
        aggregation_method = "index_weight",
        use_credibility    = True,
        calibrate_tau      = True,
    )
    pipe.run(market)
    print(pipe.summary())


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Compare all three aggregation methods
# ─────────────────────────────────────────────────────────────────────────────

def test_compare_methods():
    print("\n" + "="*55)
    print("  STAGE 4 — Three-Method Comparison")
    print("="*55)

    from data_utils import SyntheticMarket, SyntheticMarketConfig
    from pipeline import compare_methods

    market = SyntheticMarket(
        SyntheticMarketConfig(
            n_stocks    = 50,
            n_periods   = 100,
            random_seed = 2024,
        )
    )

    all_results = compare_methods(market)

    # Print summary comparison table
    print("\n" + "="*65)
    print("  COMPARISON TABLE: Directional Accuracy × Sharpe Ratio")
    print(f"  {'Method':<26}  {'Dir.Acc':>8}  {'MCC':>8}  {'Sharpe':>8}")
    print("  " + "─"*50)
    for method, m in all_results.items():
        print(
            f"  {method:<26}  "
            f"{m.get('directional_accuracy', 0):>8.4f}  "
            f"{m.get('mcc', 0):>8.4f}  "
            f"{m.get('sharpe_ratio', 0):>8.4f}"
        )
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "★"*55)
    print("  Two-Layer INTERCLASS-nB / S&P 500 Direction Predictor")
    print("  Demonstration Script")
    print("★"*55)

    try:
        test_classifier()
    except Exception as e:
        print(f"  ✗ Stage 1 failed: {e}")
        raise

    try:
        test_criteria()
    except Exception as e:
        print(f"  ✗ Stage 2 failed: {e}")
        raise

    try:
        test_pipeline_single()
    except Exception as e:
        print(f"  ✗ Stage 3 failed: {e}")
        raise

    try:
        test_compare_methods()
    except Exception as e:
        print(f"  ✗ Stage 4 failed: {e}")
        raise

    print("\n" + "★"*55)
    print("  All stages completed successfully.")
    print("★"*55 + "\n")
