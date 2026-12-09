# Stock-level realized volatility benchmark (Open Source Asset Pricing)

This independent experiment uses the [Open Source Cross-Sectional Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection) October 2026 release, revision `dd1054254c4501776432caa6d7ce5ecd9586f6a9`, CC BY 4.0. Attribution: Andrew Y. Chen and Tom Zimmermann (2022), "Open Source Cross-Sectional Asset Pricing," Critical Finance Review 11(2), 207–264. The upstream [calculation code](https://github.com/OpenSourceAP/CrossSection/blob/9f05339/Signals/pyCode/Predictors/ZZ0_RealizedVol_IdioVol3F_ReturnSkew3F.py) computes RealizedVol as the standard deviation of daily excess returns within a calendar month, on observations meeting the upstream FF3 regression/filter requirements (including at least 15 observations). This differs from the summary wording in SignalDoc; the implementation is authoritative for this benchmark. IdioVol3F uses daily FF3 residuals; BM is the published unsigned book-to-market characteristic. No raw individual returns are downloaded or distributed.

## Protocol

- Project only the five needed columns from the pinned parquet release. Raw source has 5,544,521 stock-month keys, including some date keys beyond its stated 2025 coverage (up to 2027-11); explicitly exclude all dates after December 2025 before creating labels. Exclude origin months before 2000.
- Join targets by PERMNO and exactly the following calendar month, never by next available row. Exclude missing current or next realized volatility. The last origin month is right-censored; do not count it as a missing outcome.
- Training labels end before January 2018. Freeze training; evaluate origins from January 2018 through November 2025. No holdout-based hyperparameter tuning. Compare persistence (this month's volatility), ridge using current volatility, and ridge with the two additional characteristics. Median imputation and scaling fitted on train only; alpha fixed at 1; predictions clipped at zero. This is an ex-post archive, not a contemporaneous data vintage; signal publication timing is not certified.
- 1,489,722 training observations; 819,513 scored holdout observations spanning 15,175 distinct PERMNOs; 4,907 of 824,420 eligible non-final holdout origins lack observed next-month volatility. Missing outcomes can include delisting, suspended trading, incomplete source coverage or insufficient observations; this is not a certified survivorship-free panel.

## Results

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence | 0.011851 | 0.040711 |
| Ridge, current volatility | 0.012656 | 0.035003 |
| Ridge, characteristics | 0.012087 | 0.034770 |

Volatility units are daily decimal return standard deviations. The richer ridge improves RMSE by 14.6% versus persistence but worsens MAE by 2.0%; hence it mitigates large forecast errors without uniformly improving typical errors. The 2020 target year is the only year in which it improves both metrics. No statistical significance, alpha, execution or environmental benefit is asserted. The benchmark is conditional on observed next-month volatility and the archival release, not a simulation of live trading. EPA-to-PERMNO linkage and verified security-level returns remain separate gates.

## Reproduce

From the repository root, install existing requirements and the stock-risk extra, then:

```sh
python stock_risk_demo.py --cache /tmp/osap-selected.parquet --output /tmp/osap-results.json
python -m unittest test_stock_risk_demo
```

Use a fresh cache path for a new retrieval. A supplied cache is treated as a trusted local copy; it is not authenticated. Do not commit raw data. The results JSON contains aggregate errors and annual metrics, not source observations.
