# First synthetic smoke run

**This result is generated entirely from synthetic observations with planted relationships. It is not a backtest, a real risk model, or evidence of investment performance.**

Seed: 42. 18 synthetic assets; 2,088 panel rows; 1,422 out-of-sample predictions (396 frozen holdout observations). Seven tests passed on Python 3.12. A nonfatal Pandas/NumPy timedelta deprecation warning occurred during testing.

Frozen holdout (2023 onward), units are annualized volatility in decimals:

| Model | MAE | RMSE |
|---|---:|---:|
| 63-observation naive baseline | 0.067217 | 0.087710 |
| Ridge, base features | 0.057690 | 0.077197 |
| Ridge + synthetic EPA feature | 0.056879 | 0.076211 |
| Shallow boosting, base features | 0.058181 | 0.078016 |
| Shallow boosting + synthetic EPA feature | 0.058284 | 0.077618 |

The environmental ablation makes a small improvement for ridge on this synthetic fixture but not on tree MAE. That is a useful illustration of why ablation and independent validation matter. No inferential or economic claims follow; the fixture was generated to exercise the design.

