# End-point test report

form: `../../../../新規収録2026/form_responses_20261202.csv`  scores: `results_endpoint_tilt0` (znorm_new.py)  n_boot=10000  seed=0  include_flagged=False

Form responses 14; joined with audio 14; excluded by screening 0; used 14.

## f0dtw_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.2980 | [-0.3579, -0.1618] | [-0.3478, -0.1676] | 7/7 = 100% | [100, 100] | {'tokyo': 7} |
| kashiwabara | 68 | +0.0142 | [-0.0366, +0.0705] | [-0.1520, +0.1337] | 30/68 = 44% | [32, 56] | {'tarui': 30, 'tokyo': 22, 'kagoshima': 8, 'kansai': 8} |
| kansai | 7 | +0.4172 | [+0.2507, +0.4324] | [+0.2681, +0.4263] | 6/7 = 86% | [57, 100] | {'kansai': 6, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 54.0, p = 0.0002662, δ = -0.773
- Stage 3  Kashiwabara vs Kansai: U = 39.0, p = 4.557e-05, δ = -0.836
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 908.0, permutation p = 9.999e-05; medians ordered: yes

## meanlevel_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0061 | [-0.1246, +0.0308] | [-0.0842, +0.0178] | 3/7 = 43% | [14, 86] | {'tokyo': 3, 'tarui': 2, 'kagoshima': 2} |
| kashiwabara | 68 | -0.1083 | [-0.1297, -0.0759] | [-0.1613, -0.0508] | 15/68 = 22% | [13, 32] | {'tokyo': 40, 'tarui': 15, 'kagoshima': 12, 'kansai': 1} |
| kansai | 7 | +0.0096 | [-0.0795, +0.0364] | [-0.0735, +0.0266] | 2/7 = 29% | [0, 71] | {'kagoshima': 2, 'kansai': 2, 'tokyo': 2, 'tarui': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 21.0, p = 0.7104, Cliff's δ = -0.143  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 354.0, p = 0.03332, δ = +0.487
- Stage 3  Kashiwabara vs Kansai: U = 100.0, p = 0.00998, δ = -0.580
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 526.0, permutation p = 0.3833; medians ordered: no

## emd_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0370 | [-0.0567, -0.0287] | [-0.0503, -0.0304] | 3/7 = 43% | [14, 86] | {'tarui': 3, 'tokyo': 3, 'kagoshima': 1} |
| kashiwabara | 68 | +0.0000 | [-0.0186, +0.0143] | [-0.0369, +0.0304] | 24/68 = 35% | [25, 47] | {'tarui': 24, 'kagoshima': 23, 'tokyo': 11, 'kansai': 10} |
| kansai | 7 | +0.0762 | [+0.0308, +0.0961] | [+0.0394, +0.0903] | 2/7 = 29% | [0, 57] | {'tarui': 4, 'kansai': 2, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 125.0, p = 0.03856, δ = -0.475
- Stage 3  Kashiwabara vs Kansai: U = 69.0, p = 0.001083, δ = -0.710
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 807.0, permutation p = 9.999e-05; medians ordered: yes

