# H2 analysis — recovery after a body change (final, 20 arms)

Data: `data/h2_body_change_{00-10,10-20}.csv` (780 rows, no duplicates). Figure: `to_human/figs/h2_body_change.png`.
Pre-change accuracy reference: H1's 5-min learned chain on the same arm (H2's pre-change babble uses the same
seed and length, 2000+arm, 5 min), mean 0.11% of reach.

## Results (mean over 20 arms of the per-arm median reach error, % of reach)

| change | stale URDF | stale chain | ft 6 s | ft 15 s | ft 30 s | ft 1 min | ft 2 min | scratch 6 s | scratch 1 min | scratch 2 min |
|---|---|---|---|---|---|---|---|---|---|---|
| link +5 cm | 8.55 | 8.51 | 4.01 | 2.13 | 0.90 | 0.32 | 0.16 | 41.90 | 1.80 | 0.32 |
| tool +8 cm | 12.50 | 12.37 | 4.53 | 2.10 | 0.87 | 0.36 | 0.18 | 41.18 | 1.39 | 0.25 |
| joint lock | 17.96 | 19.85 | 1.17 | 0.60 | 0.37 | 0.22 | 0.11 | 42.94 | 2.18 | 0.25 |

True FK of the changed body: 0.01–0.02%.

## Predictions (CONFIRMATORY)

1. **Stale URDF error ≈ size of the change — SUPPORTED.** Link ≥ 5% on 20/20 arms (min 5.66%), tool ≥ 8% on 20/20
   (min 8.14%), lock > 5% on 18/20.
2. **Fine-tuned beats stale URDF at 6 s — SUPPORTED.** 20/20 arms for every change (K* = 0.1 min, the smallest budget).
3. **Fine-tuned at 1 min within 2× of pre-change error — REFUTED.** 4/20 arms for each change. Median ratio 4.2 (link),
   5.7 (tool), 3.8 (lock); worst 25×. At 2 min it is 0.11–0.18%, about pre-change level.
4. **Fine-tuned ≤ scratch at every budget, gap largest at small budgets — PARTLY REFUTED.** Holds on 20/20 arms up
   to 15 s and at 30 s on 19/20 (link) and 20/20 (tool, lock); there the gap is 10–35×. At 1 min it holds on 12–19/20 arms
   and at 2 min on only 8–13/20. The gap is indeed largest at small budgets.

## Why P3 and P4 fail (hypothesis, to test)

The fine-tune refits *all* parameters on the new data only, for 300 steps. Most of the body did not change, but the
5 min of pre-change data that pinned those parameters down is not used. So after 1 min the fine-tuned model is
about as accurate as a 1-min fit can be with a good start (0.2–0.4%), not as accurate as the 5-min fit. Two
fixes, both cheap:
- **Sparse change:** penalise the parameter change from the pre-change model (L1 toward the old parameters), so
  only the parts that actually changed move. That is the same prior as "the body changed in one place".
- **Longer fine-tune:** 300 steps may be under-converged at 1–2 min of data (scratch uses 1500 steps × 32 restarts).
  This would explain P4's loss at 2 min.

## Exploratory observations

- The joint lock is the easiest change to recover from (1.2% at 6 s): the model only needs one joint's motion to
  vanish, and the remaining geometry is unchanged.
- Stale learned chain ≈ stale URDF: before the change the learned model is as good as the URDF, so after it the two
  fail equally.

## Correction

Progress report 1 and findings.md said "after 1 min the fine-tuned self-model is back to its pre-change accuracy".
That compared against the wrong reference. It needs ~2 min; at 1 min it is 3–6× the pre-change error.
