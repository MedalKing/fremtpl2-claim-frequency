# Claim frequency on freMTPL2: Poisson GLM vs. gradient boosting

The classic actuarial exercise: predict how many claims a motor policy will have per year of exposure, on the public French motor third-party liability dataset **freMTPL2freq** ([OpenML 41214](https://www.openml.org/d/41214), CC0; 678,013 policies). It compares a Poisson GLM with LightGBM using a Poisson loss, with the exposure as an offset in both.

## Results (grouped split, seed 42)

The test set is 135,470 policies with 7,268 claims over 71.6k policy-years. It's held out: not used for fitting or early stopping.

| | Null (one rate) | Poisson GLM | LightGBM (Poisson) |
|---|---|---|---|
| Mean Poisson deviance (exposure-weighted) | 0.6283 | 0.5958 | **0.5749** |
| Deviance explained vs. null (D²) | – | 5.2 % | **8.5 %** |
| Gini (Lorenz curve) | – | 0.290 | **0.347** |
| Observed frequency, top vs. bottom exposure decile | – | 6.4× | 8.6× |
| Predicted / observed claims, whole test set | – | 0.989 | 0.988 |

- **The GBM is better on every measure.** Its deviance is 0.0209 lower. A 1,000-sample bootstrap of the test policies puts the 95 % interval at 0.0188–0.0230, and the GBM was better in every sample.
- **Stable across splits:** with seeds 1, 2 and 3, D² is 5.2–5.4 % for the GLM and 8.5–8.7 % for the GBM, and the Gini is 0.280–0.290 and 0.337–0.345.
- **Both are calibrated overall,** within 1.6 % of the observed claim count on every split.
- **What this means in plain terms:** most of the variation in claim counts is noise. Even the better model explains under a tenth of the Poisson deviance, which is normal for claim frequency. The gain is in ranking risks: the GBM's top decile has about 8.6 times the claim frequency of its bottom decile, against 6.4 times for the GLM.

![Lorenz curves](results/grouped/lorenz.png)
![Lift by decile](results/grouped/lift.png)

## Method

- **Cleaning:** ClaimNb is capped at 4 and Exposure at 1 year, as is common for this dataset. Some policies have 5–16 claims, most with tiny exposure, and some exposures exceed a year.
- **Grouped split:** 38 % of the policies share every feature value with another policy, because the dataset splits some contracts into several rows. A random split puts many of these "twins" on both sides, so the main split keeps identical feature profiles together (`GroupShuffleSplit`, 80/20). A random split (`--split random`) gives nearly the same picture: D² 4.7 % against 8.1 %, Gini 0.276 against 0.332.
- **GLM:** scikit-learn `PoissonRegressor` (alpha 1e-4) on claims per year, weighted by exposure, which is equivalent to an offset of log(exposure).
  - Features: driver and vehicle age in 10 quantile bins; vehicle power, brand, fuel, area and region one-hot; log density; bonus-malus capped at 150.
  - No interactions.
- **GBM:** LightGBM, objective `poisson`, `init_score = log(Exposure)` as the offset, native categoricals, learning rate 0.05, 31 leaves, at least 200 rows per leaf. It stops early (100 rounds of patience) on 10 % of the training set, also grouped, and stopped at 498 rounds.
- **Metrics:** exposure-weighted mean Poisson deviance of the predicted frequency (`sklearn.metrics.mean_poisson_deviance`). The Gini is from the Lorenz curve of cumulative claims against cumulative exposure, ordered by predicted frequency. The lift deciles have equal exposure.

## Limitations

- **The GLM is a plain one:** no interactions and no tuned binning, so part of the GBM's gain is what a better-specified GLM would also capture. The GBM wasn't tuned beyond early stopping either.
- **Grouping by identical features is approximate:** the same policyholder can appear with changed features (for example bonus-malus), and there is no policyholder ID to group on.
- **One dataset, one period:** frequency only, with no claim severity, no time-based split and no business costs.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -c "from sklearn.datasets import fetch_openml; fetch_openml(data_id=41214, as_frame=True, data_home='data').frame.to_parquet('data/freMTPL2freq.parquet')"
python claim_frequency.py                 # grouped split -> results/grouped/
python claim_frequency.py --split random  # -> results/random/
python claim_frequency.py --seed 1        # -> results/grouped_seed1/
```

All five runs take about 15 s each on 16 CPUs.

## How this was built

I built this with an AI coding agent under my direction. The numbers above are from the runs in `results/`, which the script writes.

## Licence

Code: [MIT](LICENSE). Data: freMTPL2freq from OpenML (CC0), downloaded by the command above. It isn't included in this repository.
