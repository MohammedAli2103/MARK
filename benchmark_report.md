# Mark — Benchmark Comparison Report

- **Baseline Timestamp**: 2026-11-25T15:08:23Z
- **Upgraded Timestamp**: 2026-11-25T15:30:37Z
- **Strict Zero-Cost Policy Verified (`paid_service_invoked`)**: `False` (Confirmed: No paid service was invoked)

## Comparison Table

| Test | Baseline Time | Upgraded Time | Time Saved | Speed Change | Quality Before | Quality After |
|---|---:|---:|---:|---:|---:|---:|
| Simple question | 64.342s | 17.372s | +46.969s | +73.00% | 86.5 | 100.0 |
| Technical explanation | 95.536s | 31.855s | +63.681s | +66.66% | 100.0 | 100.0 |
| Research task | 100.899s | 30.240s | +70.659s | +70.03% | 86.1 | 86.3 |
| Complex research | 86.520s | 42.346s | +44.173s | +51.06% | 97.4 | 99.4 |
| Multi-step planning | 56.274s | 40.548s | +15.726s | +27.95% | 82.3 | 86.5 |
| Coding task | 149.709s | 107.543s | +42.165s | +28.16% | 51.8 | 100.0 |
| Failure recovery | Unavailable | 48.397s | N/A | N/A | 0.0 | 88.2 |
| Context recovery | Unavailable | 53.734s | N/A | N/A | 0.0 | 100.0 |
| Multi-source verification | 99.668s | 28.880s | +70.788s | +71.02% | 72.0 | 100.0 |
| End-to-end task | 135.238s | 118.769s | +16.469s | +12.18% | 68.0 | 98.0 |

## Summary Metrics

- **Baseline Avg / Median Time**: 98.5231s / 97.6017s
- **Upgraded Avg / Median Time**: 51.9684s / 41.4472s
- **Average Speed Change (comparable tests)**: 50.01%
- **Average Quality**: 64.41 -> 95.84 (+31.43)
- **Total Cache Hits (Upgraded)**: 4
- **Baseline Unsupported Tests**: Failure recovery, Context recovery
- **Upgraded Unsupported Tests**: None

## Cost & Provider Compliance (Phase 12.6)

| Test | Providers Used | External API Requests | Local Calls | Est. Tokens | Reported Tokens | Quota Errors | Paid Invoked |
|---|---|---:|---:|---:|---:|---:|---|
| Simple question | ollama:qwen3.5:4b | 0 | 2 | 1141 | 0 | 0 | False |
| Technical explanation | ollama:qwen3.5:4b | 0 | 2 | 2235 | 0 | 0 | False |
| Research task | deterministic_planner (gemini_unavailable_fallback), ollama:qwen3.5:4b | 1 | 2 | 2116 | 7670 | 0 | False |
| Complex research | deterministic_planner (gemini_unavailable_fallback), ollama:qwen3.5:4b | 1 | 2 | 3357 | 8874 | 0 | False |
| Multi-step planning | deterministic_planner (local_fallback), ollama:qwen3.5:4b | 0 | 2 | 2777 | 3866 | 0 | False |
| Coding task | deterministic_planner (local_fallback) | 0 | 6 | 486 | 0 | 0 | False |
| Failure recovery | deterministic_planner (local_fallback) | 0 | 4 | 560 | 0 | 0 | False |
| Context recovery | deterministic_planner (local_fallback) | 0 | 2 | 554 | 0 | 0 | False |
| Multi-source verification | deterministic_planner (gemini_unavailable_fallback), ollama:qwen3.5:4b | 1 | 2 | 1282 | 6565 | 0 | False |
| End-to-end task | deterministic_planner (gemini_unavailable_fallback), deterministic_planner (local_fallback) | 1 | 6 | 1022 | 0 | 0 | False |
