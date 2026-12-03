# Factory Doctor — 5-Fold Stratified CV Evaluation Log

- **Metric**: `macro_f1` (5-class equal-weighted Macro-F1)
- **CV Strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Classes**: `healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`

## Progression Summary

| Iter | ID | Name | OOF Macro-F1 | healthy | imbalance | misalignment | bearing_fault | looseness |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `iter_1_baseline` | Baseline (Starter Features + HistGradientBoostingClassifier) | **0.8496** | 0.7996 | 0.9294 | 0.8623 | 0.9315 | 0.7251 |

## Detailed Iteration Notes

### Iteration 1: Baseline (Starter Features + HistGradientBoostingClassifier) (`iter_1_baseline`)
- **OOF Macro-F1**: `0.849577`
- **Details**: Starter-style time stats + 5 wide FFT bands + metadata (22 features), 5-fold Stratified CV with HistGradientBoostingClassifier(class_weight='balanced').
- **Models**:
  - `baseline_hgb`: OOF Macro-F1 = `0.849577`
