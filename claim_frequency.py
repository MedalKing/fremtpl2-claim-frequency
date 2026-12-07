"""Claim frequency on freMTPL2freq: Poisson GLM vs. gradient boosting (LightGBM, Poisson loss).

Data: OpenML 41214 (freMTPL2freq, CC0), 678,013 French motor third-party liability
policies with their exposure (years) and number of claims.

Both models predict the expected number of claims for a policy given its exposure:
    E[ClaimNb] = Exposure * frequency(x)
- GLM: scikit-learn PoissonRegressor on frequency = ClaimNb / Exposure with sample weight
  Exposure, which for the Poisson log link is the same fit as ClaimNb with offset
  log(Exposure).
- GBM: LightGBM with objective "poisson" on ClaimNb and init_score = log(Exposure): the
  exposure as an explicit offset. Early stopping on a validation part of the training set.

The split: 38 % of the policies share every feature value with another policy (the
dataset splits some policyholders' contracts into several rows). A random split puts many
of these "twins" on both sides, which flatters a flexible model. So the main split is
grouped: all policies with the same feature values go to the same side. A random split is
kept for comparison (--split random).

Evaluation on a held-out 20 % test split (never used for fitting or early stopping):
- mean Poisson deviance of the predicted frequency, exposure-weighted (lower is better),
  and the share of the null model's deviance it explains (D^2);
- a 1,000-sample bootstrap of the test policies for the GBM - GLM deviance difference;
- Gini from the Lorenz curve (policies ordered by predicted frequency);
- lift: observed vs. predicted frequency by decile of predicted frequency;
- calibration: total predicted vs. observed claims.

    python claim_frequency.py                  # grouped split -> results/grouped/
    python claim_frequency.py --split random   # random split  -> results/random/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    StandardScaler,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "freMTPL2freq.parquet"
OUT = ROOT / "results"
SEED = 42  # overridden by --seed
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["VehGas"] = df["VehGas"].astype(str).str.strip("'")
    # Known data issues, handled as is common for this dataset: a handful of policies have
    # 5-16 claims (most with tiny exposure) and some exposures exceed a year.
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1.0)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def glm_pipeline() -> object:
    # Binned ages and power, log density, capped bonus-malus, one-hot categoricals: the
    # usual hand-made GLM features. The bins are learnt on the training data only.
    pre = ColumnTransformer(
        [
            (
                "binned",
                KBinsDiscretizer(
                    n_bins=10,
                    encode="onehot",
                    strategy="quantile",
                    quantile_method="averaged_inverted_cdf",
                ),
                ["VehAge", "DrivAge"],
            ),
            ("power", OneHotEncoder(handle_unknown="ignore", min_frequency=100), ["VehPower"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), CATEGORICAL),
            (
                "bm",
                make_pipeline(FunctionTransformer(lambda x: np.minimum(x, 150)), StandardScaler()),
                ["BonusMalus"],
            ),
            ("density", make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["Density"]),
        ]
    )
    return make_pipeline(pre, PoissonRegressor(alpha=1e-4, solver="newton-cholesky", max_iter=300))


def lorenz(y_claims: np.ndarray, exposure: np.ndarray, pred_freq: np.ndarray):
    """Cumulative share of exposure vs. claims, safest (lowest predicted risk) first."""
    order = np.argsort(pred_freq, kind="stable")
    cum_exposure = np.concatenate([[0], np.cumsum(exposure[order])]) / exposure.sum()
    cum_claims = np.concatenate([[0], np.cumsum(y_claims[order])]) / y_claims.sum()
    return cum_exposure, cum_claims


def gini(y_claims, exposure, pred_freq) -> float:
    x, y = lorenz(y_claims, exposure, pred_freq)
    return float(1 - 2 * np.trapezoid(y, x))


def lift_table(y_claims, exposure, pred_freq, n=10) -> pd.DataFrame:
    df = pd.DataFrame({"claims": y_claims, "exposure": exposure, "pred": pred_freq * exposure})
    order = np.argsort(pred_freq, kind="stable")
    # Deciles of exposure, not of policies, so each holds the same insured time.
    cum = np.cumsum(exposure[order]) / exposure.sum()
    decile = np.empty(len(df), dtype=int)
    decile[order] = np.minimum((cum * n).astype(int), n - 1) + 1
    df["decile"] = decile
    t = df.groupby("decile")[["claims", "exposure", "pred"]].sum()
    t["observed_freq"] = t["claims"] / t["exposure"]
    t["predicted_freq"] = t["pred"] / t["exposure"]
    return t


def split(df: pd.DataFrame, test_size: float, how: str, features: list[str]):
    if how == "random":
        return train_test_split(df, test_size=test_size, random_state=SEED)
    groups = df.groupby(features, observed=True).ngroup()
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    a, b = next(gss.split(df, groups=groups))
    return df.iloc[a], df.iloc[b]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["grouped", "random"], default="grouped")
    parser.add_argument("--seed", type=int, default=42, help="split, bagging and bootstrap seed")
    args = parser.parse_args()
    global SEED
    SEED = args.seed
    out = OUT / (args.split if args.seed == 42 else f"{args.split}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    df = load()
    features = CATEGORICAL + NUMERIC
    train, test = split(df, 0.2, args.split, features)
    fit, valid = split(train, 0.1, args.split, features)  # valid: for early stopping only

    y_test, e_test = test["ClaimNb"].to_numpy(float), test["Exposure"].to_numpy()
    f_test = y_test / e_test
    preds: dict[str, np.ndarray] = {}
    timings = {}

    # Null model: one frequency for everyone.
    preds["null"] = np.full(len(test), train["ClaimNb"].sum() / train["Exposure"].sum())

    t0 = time.perf_counter()
    glm = glm_pipeline()
    glm.fit(
        train[features],
        train["ClaimNb"] / train["Exposure"],
        poissonregressor__sample_weight=train["Exposure"],
    )
    timings["glm_s"] = round(time.perf_counter() - t0, 1)
    preds["glm"] = glm.predict(test[features])

    t0 = time.perf_counter()
    params = {
        "objective": "poisson",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": SEED,
        "verbose": -1,
    }
    dfit = lgb.Dataset(
        fit[features],
        fit["ClaimNb"],
        init_score=np.log(fit["Exposure"]),
        categorical_feature=CATEGORICAL,
    )
    dvalid = lgb.Dataset(
        valid[features], valid["ClaimNb"], init_score=np.log(valid["Exposure"]), reference=dfit
    )
    gbm = lgb.train(
        params,
        dfit,
        num_boost_round=3000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    timings["gbm_s"] = round(time.perf_counter() - t0, 1)
    # raw_score is log(frequency): the model was trained with log(exposure) as offset.
    preds["gbm"] = np.exp(
        gbm.predict(test[features], num_iteration=gbm.best_iteration, raw_score=True)
    )

    dev = {
        k: float(mean_poisson_deviance(f_test, p, sample_weight=e_test)) for k, p in preds.items()
    }

    # Bootstrap of the test policies: the GBM - GLM deviance difference.
    rng = np.random.default_rng(SEED)
    unit_glm = (
        2
        * e_test
        * (
            np.where(f_test > 0, f_test * np.log(np.where(f_test > 0, f_test, 1) / preds["glm"]), 0)
            - f_test
            + preds["glm"]
        )
    )
    unit_gbm = (
        2
        * e_test
        * (
            np.where(f_test > 0, f_test * np.log(np.where(f_test > 0, f_test, 1) / preds["gbm"]), 0)
            - f_test
            + preds["gbm"]
        )
    )
    assert np.isclose(unit_glm.sum() / e_test.sum(), dev["glm"])
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(test), len(test))
        diffs.append((unit_gbm[i].sum() - unit_glm[i].sum()) / e_test[i].sum())
    diffs = np.array(diffs)

    metrics = {
        "split": args.split,
        "seed": args.seed,
        "data": {
            "policies": len(df),
            "train": len(train),
            "test": len(test),
            "gbm_fit": len(fit),
            "gbm_early_stopping": len(valid),
            "test_claims": int(y_test.sum()),
            "test_exposure_years": round(float(e_test.sum()), 1),
            "observed_test_frequency": round(float(y_test.sum() / e_test.sum()), 5),
        },
        "mean_poisson_deviance": {k: round(v, 5) for k, v in dev.items()},
        "d2_vs_null": {k: round(1 - dev[k] / dev["null"], 4) for k in ("glm", "gbm")},
        "gbm_minus_glm_deviance": {
            "point": round(dev["gbm"] - dev["glm"], 5),
            "bootstrap_95ci": [
                round(float(np.percentile(diffs, 2.5)), 5),
                round(float(np.percentile(diffs, 97.5)), 5),
            ],
            "share_of_bootstrap_samples_gbm_better": round(float((diffs < 0).mean()), 3),
        },
        "gini": {k: round(gini(y_test, e_test, preds[k]), 4) for k in ("glm", "gbm")},
        "predicted_vs_observed_claims": {
            k: round(float((preds[k] * e_test).sum() / y_test.sum()), 4) for k in ("glm", "gbm")
        },
        "gbm_best_iteration": int(gbm.best_iteration),
        "fit_seconds": timings,
    }
    lifts = {k: lift_table(y_test, e_test, preds[k]) for k in ("glm", "gbm")}
    for k, t in lifts.items():
        t.round(5).to_csv(out / f"lift_{k}.csv")
        metrics[f"lift_top_vs_bottom_decile_observed_{k}"] = round(
            float(t["observed_freq"].iloc[-1] / t["observed_freq"].iloc[0]), 2
        )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # Lorenz curves.
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, label in (("glm", "Poisson GLM"), ("gbm", "LightGBM (Poisson)")):
        x, y = lorenz(y_test, e_test, preds[k])
        ax.plot(x, y, label=f"{label}, Gini {metrics['gini'][k]:.3f}")
    x, y = lorenz(y_test, e_test, f_test)
    ax.plot(x, y, ls=":", c="grey", label="Oracle (observed)")
    ax.plot([0, 1], [0, 1], ls="--", c="black", lw=0.8, label="Random")
    ax.set(
        xlabel="Cumulative share of exposure (lowest predicted risk first)",
        ylabel="Cumulative share of claims",
        title=f"Lorenz curve, test set ({args.split} split)",
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lorenz.png", dpi=150)

    # Lift: observed vs predicted by decile.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (k, label) in zip(axes, (("glm", "Poisson GLM"), ("gbm", "LightGBM (Poisson)"))):
        t = lifts[k]
        ax.bar(t.index, t["observed_freq"], color="#9dc8f7", label="Observed")
        ax.plot(t.index, t["predicted_freq"], "o-", c="#0f4a96", label="Predicted")
        ax.set(xlabel="Decile of predicted frequency (equal exposure)", title=label, xticks=t.index)
    axes[0].set_ylabel("Claims per year of exposure")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "lift.png", dpi=150)


if __name__ == "__main__":
    main()
