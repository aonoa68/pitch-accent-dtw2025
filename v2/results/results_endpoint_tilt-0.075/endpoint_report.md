# End-point test report

form: `../../../../新規収録2026/form_responses_20261202.csv`  scores: `results_endpoint_tilt-0.075` (znorm_new.py)  n_boot=10000  seed=0  include_flagged=False

Form responses 14; joined with audio 14; excluded by screening 0; used 14.

## f0dtw_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.3033 | [-0.3707, -0.1696] | [-0.3544, -0.1775] | 7/7 = 100% | [100, 100] | {'tokyo': 7} |
| kashiwabara | 68 | +0.0134 | [-0.0321, +0.0742] | [-0.1513, +0.1330] | 29/68 = 43% | [31, 54] | {'tarui': 29, 'tokyo': 23, 'kagoshima': 8, 'kansai': 8} |
| kansai | 7 | +0.4165 | [+0.2584, +0.4394] | [+0.2754, +0.4357] | 6/7 = 86% | [57, 100] | {'kansai': 6, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 52.0, p = 0.0002156, δ = -0.782
- Stage 3  Kashiwabara vs Kansai: U = 37.0, p = 3.465e-05, δ = -0.845
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 912.0, permutation p = 9.999e-05; medians ordered: yes

## meanlevel_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0059 | [-0.1315, +0.0330] | [-0.0867, +0.0177] | 3/7 = 43% | [14, 86] | {'tokyo': 3, 'tarui': 2, 'kagoshima': 2} |
| kashiwabara | 68 | -0.1052 | [-0.1310, -0.0783] | [-0.1640, -0.0539] | 15/68 = 22% | [13, 32] | {'tokyo': 39, 'tarui': 15, 'kagoshima': 12, 'kansai': 2} |
| kansai | 7 | +0.0103 | [-0.0776, +0.0319] | [-0.0703, +0.0236] | 2/7 = 29% | [0, 71] | {'kagoshima': 2, 'kansai': 2, 'tokyo': 2, 'tarui': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 22.0, p = 0.8048, Cliff's δ = -0.102  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 357.0, p = 0.02868, δ = +0.500
- Stage 3  Kashiwabara vs Kansai: U = 101.0, p = 0.0106, δ = -0.576
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 521.0, permutation p = 0.4039; medians ordered: no

## emd_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0402 | [-0.0566, -0.0312] | [-0.0520, -0.0322] | 3/7 = 43% | [14, 86] | {'tarui': 3, 'tokyo': 3, 'kagoshima': 1} |
| kashiwabara | 68 | -0.0003 | [-0.0194, +0.0137] | [-0.0383, +0.0324] | 24/68 = 35% | [25, 47] | {'tarui': 24, 'kagoshima': 22, 'tokyo': 12, 'kansai': 10} |
| kansai | 7 | +0.0731 | [+0.0302, +0.0957] | [+0.0384, +0.0895] | 2/7 = 29% | [0, 57] | {'tarui': 4, 'kansai': 2, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 126.0, p = 0.04044, δ = -0.471
- Stage 3  Kashiwabara vs Kansai: U = 73.0, p = 0.001508, δ = -0.693
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 802.0, permutation p = 0.0002; medians ordered: yes

