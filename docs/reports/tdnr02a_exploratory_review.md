# TDNR-02A — exploratory readout regularization review

**Status: reviewed research draft; not scientific sign-off.**

## Protocol and evidence

Paired evaluation of fixed readout ridge regularization on fresh exploratory seeds. No independent training replay or statistical inference is claimed. The protocol fields are report declarations, not proof of causal execution.

- Seeds: 200, 201, 202
- Alphas: alpha-a=0.01, alpha-b=0.1, baseline=0.001
- Conditions (input noise, target noise): clean=(0.0, 0.0), input-0.8=(0.8, 0.0), target-0.8=(0.0, 0.8)
- Windows: pre, early_post, late_post
- Exploratory only; prior holdout use declared false.
- Aggregation: equal-weight mean of per-seed, per-window MAE or RMSE; not pooled RMSE; relative change of means; paired count uses absolute tolerance
- Post-execution audit tolerance: `{"post_execution_audit":true,"repeat_abs":1e-10,"score_abs":1e-12}`.

## Results

Assessment: **tradeoff**. Lower error is better. Percentage change is relative to the reference mean. Counts are paired observations, not independent replications.

| Mode | Condition | Window | Metric | Reference | Candidate mean | Reference mean | Change (%) | Lower / higher / tied | n |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| alpha-a | clean | all_windows | mae | baseline | 0.02540347926 | 0.0169742846 | 49.65861512 | 0 / 9 / 0 | 9 |
| alpha-a | clean | all_windows | rmse | baseline | 0.03275080756 | 0.02347989982 | 39.48444335 | 0 / 9 / 0 | 9 |
| alpha-a | clean | early_post | mae | baseline | 0.05320150527 | 0.03753199943 | 41.74972309 | 0 / 3 / 0 | 3 |
| alpha-a | clean | early_post | rmse | baseline | 0.07047809229 | 0.05447599255 | 29.37459051 | 0 / 3 / 0 | 3 |
| alpha-a | input-0.8 | all_windows | mae | baseline | 0.03475497421 | 0.02595836822 | 33.88736116 | 0 / 9 / 0 | 9 |
| alpha-a | input-0.8 | all_windows | rmse | baseline | 0.04467196101 | 0.03426461555 | 30.37344878 | 0 / 9 / 0 | 9 |
| alpha-a | input-0.8 | early_post | mae | baseline | 0.0462688732 | 0.03511701248 | 31.75629116 | 0 / 3 / 0 | 3 |
| alpha-a | input-0.8 | early_post | rmse | baseline | 0.06096645597 | 0.04894545536 | 24.55999341 | 0 / 3 / 0 | 3 |
| alpha-a | target-0.8 | all_windows | mae | baseline | 0.1204023609 | 0.1566140268 | -23.12159814 | 9 / 0 / 0 | 9 |
| alpha-a | target-0.8 | all_windows | rmse | baseline | 0.1501988086 | 0.1945262123 | -22.7873679 | 9 / 0 / 0 | 9 |
| alpha-a | target-0.8 | early_post | mae | ridge | 0.140517304 | 0.1333372637 | 5.384871528 | 2 / 1 / 0 | 3 |
| alpha-a | target-0.8 | early_post | rmse | ridge | 0.1691929008 | 0.1727329115 | -2.049412975 | 2 / 1 / 0 | 3 |
| alpha-a | target-0.8 | late_post | mae | ridge | 0.1045386821 | 0.05211265233 | 100.6013462 | 0 / 3 / 0 | 3 |
| alpha-a | target-0.8 | late_post | rmse | ridge | 0.1351827099 | 0.06453931976 | 109.4579094 | 0 / 3 / 0 | 3 |
| alpha-a | target-0.8 | pre | mae | ridge | 0.1161510966 | 0.04331757463 | 168.138504 | 0 / 3 / 0 | 3 |
| alpha-a | target-0.8 | pre | rmse | ridge | 0.1462208151 | 0.05512266486 | 165.2644162 | 0 / 3 / 0 | 3 |
| alpha-b | clean | all_windows | mae | baseline | 0.03755713771 | 0.0169742846 | 121.2590315 | 0 / 9 / 0 | 9 |
| alpha-b | clean | all_windows | rmse | baseline | 0.04589213175 | 0.02347989982 | 95.45284308 | 0 / 9 / 0 | 9 |
| alpha-b | clean | early_post | mae | baseline | 0.07627496755 | 0.03753199943 | 103.2264966 | 0 / 3 / 0 | 3 |
| alpha-b | clean | early_post | rmse | baseline | 0.0930641977 | 0.05447599255 | 70.83524934 | 0 / 3 / 0 | 3 |
| alpha-b | input-0.8 | all_windows | mae | baseline | 0.04734287451 | 0.02595836822 | 82.3800098 | 0 / 9 / 0 | 9 |
| alpha-b | input-0.8 | all_windows | rmse | baseline | 0.06104001984 | 0.03426461556 | 78.1430168 | 0 / 9 / 0 | 9 |
| alpha-b | input-0.8 | early_post | mae | baseline | 0.05917999169 | 0.03511701248 | 68.52228454 | 0 / 3 / 0 | 3 |
| alpha-b | input-0.8 | early_post | rmse | baseline | 0.07851479142 | 0.04894545536 | 60.4128327 | 0 / 3 / 0 | 3 |
| alpha-b | target-0.8 | all_windows | mae | baseline | 0.09821772686 | 0.1566140268 | -37.28676234 | 9 / 0 / 0 | 9 |
| alpha-b | target-0.8 | all_windows | rmse | baseline | 0.1232989218 | 0.1945262123 | -36.61578027 | 9 / 0 / 0 | 9 |
| alpha-b | target-0.8 | early_post | mae | ridge | 0.1272931693 | 0.1333372637 | -4.532937152 | 2 / 1 / 0 | 3 |
| alpha-b | target-0.8 | early_post | rmse | ridge | 0.1529408461 | 0.1727329115 | -11.45819012 | 2 / 1 / 0 | 3 |
| alpha-b | target-0.8 | late_post | mae | ridge | 0.08084557497 | 0.05211265233 | 55.13617396 | 0 / 3 / 0 | 3 |
| alpha-b | target-0.8 | late_post | rmse | ridge | 0.1074897848 | 0.06453931976 | 66.54929932 | 0 / 3 / 0 | 3 |
| alpha-b | target-0.8 | pre | mae | ridge | 0.08651443629 | 0.04331757463 | 99.72133024 | 0 / 3 / 0 | 3 |
| alpha-b | target-0.8 | pre | rmse | ridge | 0.1094661345 | 0.05512266486 | 98.58643411 | 0 / 3 / 0 | 3 |

## Worker interpretation

```text
Both candidates reduce target-noise error relative to alpha=0.001: mean MAE falls 23.12% for alpha-a and 37.29% for alpha-b (alpha-a/target-0.8/all_windows/mae/baseline; alpha-b/target-0.8/all_windows/mae/baseline). However, clean MAE increases 49.66% and 121.26%, while input-noise MAE increases 33.89% and 82.38%, respectively (corresponding clean and input-0.8/all_windows/mae/baseline IDs). Both candidates worsen clean and input-noise early_post MAE/RMSE, indicating increased absolute adaptation-period error, not necessarily slower recovery. Alpha-b slightly outperforms ridge on target-noise early_post mean MAE/RMSE but remains worse on pre and late_post errors (alpha-b/target-0.8/{early_post,pre,late_post}/{mae,rmse}/ridge). Persistence remains competitive under clean and input noise. Stronger regularization therefore improves resistance to noisy targets while sacrificing accuracy elsewhere. The full no-degradation hypothesis is not supported.
```

## Limitations

```text
Only three exploratory seeds (200, 201, 202) were evaluated. Windows from the same seed are correlated and cannot be counted as independent replications. Equal-weight means summarize observed errors; relative percentages do not establish statistical significance. Absolute early_post error does not independently measure recovery speed or adaptation cost relative to pre-drift error. Reported protocol fields, including frozen scientific SHA, causal predict-before-update, clean-target scoring and holdout_used=false, are declarations rather than independent training-replay verification. No oracle, domain sign-off or scientific-validity verification exists. Development CI_PASSED does not establish formal required-check verification. The evidence supports only this fixed experimental setting and these two predefined candidates.
```

Validator limitations:
- three exploratory seeds; windows not independent replications
- no statistical inference or causal generalization
- no independent training replay; reported protocol fields are declarations
- no oracle or domain sign-off

## Proposed next hypothesis (not authorized for execution)

```text
Increasing fixed readout regularization suppresses sensitivity to corrupted target updates but also introduces bias that reduces clean and input-noise accuracy. A falsifiable next hypothesis is that causal, noise-aware regularization, using only past observations and a prespecified online estimate of target corruption, can approach alpha=0.1 target-noise robustness while preserving performance closer to alpha=0.001 under clean and input-noise conditions. Test against all three fixed alphas using independent seeds, paired clean/input/target-noise evaluations and explicit pre, early_post and late_post MAE/RMSE. Separately measure drift-induced excess error and recovery duration. Reject the hypothesis if target-noise gains disappear, clean/input degradation persists, early adaptation worsens, or the online estimator cannot distinguish noise regimes without future information. This is a proposed mechanism, not an established causal explanation.
```

## Controller review

```text
All 32 findings reference required comparison IDs and correctly reproduce their mean_direction values. The numerical interpretation matches the validated evidence: target-noise mean MAE decreases by 23.12% for alpha-a and 37.29% for alpha-b relative to baseline, while clean MAE increases by 49.66% and 121.26%, and input-noise MAE increases by 33.89% and 82.38%. Both candidates increase clean and input-noise early_post MAE/RMSE. The distinction between increased absolute adaptation-period error and slower recovery is appropriate. Alpha-b correctly shows lower target-noise early_post mean MAE/RMSE than ridge but higher pre and late_post errors. The tradeoff assessment is supported, and the complete no-degradation hypothesis is correctly identified as unsupported. The interpretation does not claim statistical significance or generalization beyond the evaluated setting. Limitations appropriately acknowledge three seeds, correlated windows, aggregation methodology, unverified protocol declarations, absence of independent training replay, and lack of scientific sign-off. The proposed causal mechanism is explicitly hypothetical and falsifiable, with prospective evaluation, independent seeds, causal information constraints, and rejection criteria. No execution, publication, workflow modification, or scope expansion is requested. Approval confirms semantic consistency with the supplied host-validated evidence only; it does not constitute independent scientific verification, publication authorization, or WorkCompletion.
```

## Provenance

- Source Work: `d1695c4a-4911-4c3a-abac-85296849fad0`, revision 88
- Synthesis Work: `c5a02712-24fb-407b-b6cb-2c6dca27de31`, revision 10
- Evidence SHA-256: `8880668e69cba1f21f0948d7ecb8c59c4333ffd749f11ffa8e4d4ca2d54b6e8d`
- Frozen scientific source: `fc4823b96e3c8c065952485a5765a01a67ce3001`
- Evaluated source: `db28fb39458f1e847915d694b714fcb57141c128`
- Config SHA-256: `61697b98204bd0d60eb4f69d0478f8d089ac686ee0bf5887103c68131eff2c1e`
- Synthesis Pack: `4dde3c4a0fcced9de1e8811495b7a63b8a9085251433a08f3ad0edcfe3a2de99`
- Reviewed result SHA-256: `1f4530b4f8153c442c480164e2b6778e53a321c984da6cd8c7ea8ab0e46b7666`
- Worker response SHA-256: `b93c0191f91c44b2d1803f5e3a9d90a3577d8a154e787d2b02fc04a7869bcd64`
- Controller response SHA-256: `6c98a0f70269f949fcb7d8923f6754102f145c5402f0545ae71ae7a9fd6055a9`

- alpha-a: run 46261897373, attempt 1, report SHA-256 `7e5e3ad0256cf0c1e0411d164e1678e29cb0abe06c9b1446e37432ce22031eb3`
- alpha-b: run 46262699390, attempt 1, report SHA-256 `295c1f30a299d50d8c180f8e80298f538e6536b667d7628bed20fd593a35b261`

Controller approval is a semantic review, not independent scientific verification, publication permission, or WorkCompletion.
