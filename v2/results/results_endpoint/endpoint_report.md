# End-point test report

form: `../../../../新規収録2026/form_responses_20261202.csv`  scores: `results_endpoint` (znorm_new.py)  n_boot=10000  seed=0  include_flagged=False

Form responses 14; joined with audio 14; excluded by screening 0; used 14.

## f0dtw_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.3018 | [-0.3682, -0.1666] | [-0.3486, -0.1748] | 7/7 = 100% | [100, 100] | {'tokyo': 7} |
| kashiwabara | 68 | +0.0171 | [-0.0299, +0.0789] | [-0.1483, +0.1376] | 30/68 = 44% | [32, 56] | {'tarui': 30, 'tokyo': 22, 'kagoshima': 8, 'kansai': 8} |
| kansai | 7 | +0.4181 | [+0.2651, +0.4424] | [+0.2818, +0.4399] | 6/7 = 86% | [57, 100] | {'kansai': 6, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 53.0, p = 0.0002397, δ = -0.777
- Stage 3  Kashiwabara vs Kansai: U = 37.0, p = 3.465e-05, δ = -0.845
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 911.0, permutation p = 9.999e-05; medians ordered: yes

## meanlevel_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0022 | [-0.1251, +0.0356] | [-0.0823, +0.0210] | 3/7 = 43% | [14, 86] | {'tokyo': 3, 'tarui': 2, 'kagoshima': 2} |
| kashiwabara | 68 | -0.1064 | [-0.1277, -0.0753] | [-0.1621, -0.0526] | 15/68 = 22% | [13, 32] | {'tokyo': 39, 'tarui': 15, 'kagoshima': 12, 'kansai': 2} |
| kansai | 7 | +0.0158 | [-0.0785, +0.0322] | [-0.0718, +0.0256] | 2/7 = 29% | [0, 71] | {'kagoshima': 2, 'kansai': 2, 'tokyo': 2, 'tarui': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 22.0, p = 0.8048, Cliff's δ = -0.102  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 359.0, p = 0.02589, δ = +0.508
- Stage 3  Kashiwabara vs Kansai: U = 100.0, p = 0.00998, δ = -0.580
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 520.0, permutation p = 0.4069; medians ordered: no

## emd_sym  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0416 | [-0.0563, -0.0334] | [-0.0521, -0.0336] | 3/7 = 43% | [14, 86] | {'tarui': 3, 'tokyo': 3, 'kagoshima': 1} |
| kashiwabara | 68 | -0.0001 | [-0.0201, +0.0146] | [-0.0384, +0.0323] | 24/68 = 35% | [25, 47] | {'tarui': 24, 'kagoshima': 23, 'tokyo': 11, 'kansai': 10} |
| kansai | 7 | +0.0731 | [+0.0307, +0.0958] | [+0.0384, +0.0897] | 2/7 = 29% | [0, 57] | {'tarui': 4, 'kansai': 2, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 0.0, p = 0.0005828, Cliff's δ = -1.000  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 125.0, p = 0.03856, δ = -0.475
- Stage 3  Kashiwabara vs Kansai: U = 74.0, p = 0.001634, δ = -0.689
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 802.0, permutation p = 0.0002; medians ordered: yes

## f0dtw_rec  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.4761 | [-0.7744, -0.3482] | [-0.6659, -0.4108] | 7/7 = 100% | [100, 100] | {'tokyo': 7} |
| kashiwabara | 68 | -0.1242 | [-0.1636, -0.0734] | [-0.2067, +0.0129] | 20/68 = 29% | [19, 41] | {'tokyo': 35, 'tarui': 20, 'kansai': 12, 'kagoshima': 1} |
| kansai | 7 | +0.4277 | [+0.3100, +0.4838] | [+0.3337, +0.4758] | 6/7 = 86% | [57, 100] | {'kansai': 6, 'tarui': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 1.0, p = 0.001166, Cliff's δ = -0.959  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 56.0, p = 0.0003265, δ = -0.765
- Stage 3  Kashiwabara vs Kansai: U = 45.0, p = 9.756e-05, δ = -0.811
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 899.0, permutation p = 9.999e-05; medians ordered: yes

## meanlevel_rec  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.1352 | [-0.2703, -0.0728] | [-0.2293, -0.0972] | 0/7 = 0% | [0, 0] | {'tarui': 7} |
| kashiwabara | 68 | -0.0350 | [-0.0665, -0.0141] | [-0.0892, +0.0175] | 52/68 = 76% | [66, 87] | {'tarui': 52, 'tokyo': 8, 'kagoshima': 6, 'kansai': 2} |
| kansai | 7 | -0.0718 | [-0.1555, +0.0392] | [-0.1224, -0.0098] | 1/7 = 14% | [0, 43] | {'tarui': 5, 'kansai': 1, 'tokyo': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 13.0, p = 0.1649, Cliff's δ = -0.469  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 93.0, p = 0.006424, δ = -0.609
- Stage 3  Kashiwabara vs Kansai: U = 278.0, p = 0.4801, δ = +0.168
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 617.0, permutation p = 0.07589; medians ordered: no

## emd_rec  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.2042 | [-0.2656, -0.1506] | [-0.2608, -0.1613] | 4/7 = 57% | [14, 86] | {'tokyo': 4, 'tarui': 3} |
| kashiwabara | 68 | -0.0166 | [-0.0503, +0.0123] | [-0.0690, +0.0519] | 30/68 = 44% | [32, 56] | {'tarui': 30, 'tokyo': 24, 'kansai': 8, 'kagoshima': 6} |
| kansai | 7 | +0.1970 | [+0.1420, +0.2218] | [+0.1645, +0.2132] | 5/7 = 71% | [29, 100] | {'kansai': 5, 'tarui': 2} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 1.0, p = 0.001166, Cliff's δ = -0.959  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 58.0, p = 0.0003983, δ = -0.756
- Stage 3  Kashiwabara vs Kansai: U = 56.0, p = 0.0003265, δ = -0.765
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 886.0, permutation p = 9.999e-05; medians ordered: yes

## w2v_L24_mean  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0232 | [-0.1726, +0.1763] | [-0.1630, +0.1109] | 1/7 = 14% | [0, 43] | {'kansai': 2, 'tarui': 2, 'kagoshima': 2, 'tokyo': 1} |
| kashiwabara | 68 | +0.0315 | [-0.0270, +0.0758] | [-0.1327, +0.1641] | 17/68 = 25% | [15, 35] | {'kansai': 21, 'tarui': 17, 'tokyo': 16, 'kagoshima': 14} |
| kansai | 7 | -0.2411 | [-0.2726, +0.0856] | [-0.2723, +0.0399] | 1/7 = 14% | [0, 43] | {'kagoshima': 4, 'tarui': 1, 'kansai': 1, 'tokyo': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 30.0, p = 0.535, Cliff's δ = +0.224  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 208.0, p = 0.5985, δ = -0.126
- Stage 3  Kashiwabara vs Kansai: U = 321.0, p = 0.1352, δ = +0.349
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 442.0, permutation p = 0.763; medians ordered: no

## w2v_L24_dtw  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | +0.0627 | [-0.0286, +0.3687] | [+0.0098, +0.3160] | 2/7 = 29% | [0, 57] | {'tarui': 2, 'kansai': 2, 'tokyo': 2, 'kagoshima': 1} |
| kashiwabara | 68 | +0.0116 | [-0.0422, +0.1239] | [-0.0786, +0.2823] | 8/68 = 12% | [4, 21] | {'kansai': 24, 'kagoshima': 20, 'tokyo': 16, 'tarui': 8} |
| kansai | 7 | +0.1634 | [-0.1502, +0.2971] | [-0.1052, +0.2802] | 4/7 = 57% | [14, 86] | {'kansai': 4, 'tokyo': 3} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 29.0, p = 0.62, Cliff's δ = +0.184  (FAIL: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 283.0, p = 0.4258, δ = +0.189
- Stage 3  Kashiwabara vs Kansai: U = 245.0, p = 0.9078, δ = +0.029
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 444.0, permutation p = 0.7594; medians ordered: no

## w2v_L9_dtw  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0005 | [-0.0167, +0.0287] | [-0.0096, +0.0158] | 3/7 = 43% | [14, 86] | {'tokyo': 3, 'tarui': 3, 'kansai': 1} |
| kashiwabara | 68 | +0.0525 | [+0.0327, +0.0622] | [+0.0049, +0.0760] | 29/68 = 43% | [31, 54] | {'tarui': 29, 'kansai': 26, 'tokyo': 9, 'kagoshima': 4} |
| kansai | 7 | +0.0527 | [+0.0386, +0.0667] | [+0.0429, +0.0648] | 2/7 = 29% | [0, 57] | {'tarui': 3, 'kansai': 2, 'tokyo': 1, 'kagoshima': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 3.0, p = 0.004079, Cliff's δ = -0.878  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 107.0, p = 0.01506, δ = -0.550
- Stage 3  Kashiwabara vs Kansai: U = 215.0, p = 0.6882, δ = -0.097
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 676.0, permutation p = 0.0148; medians ordered: yes

## w2v_L9_mean  (axis = z_dT_minus_dK, reference-wise Z-norm)

| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |
|---|---|---|---|---|---|---|---|
| tokyo | 7 | -0.0446 | [-0.1995, +0.0421] | [-0.1850, +0.0275] | 4/7 = 57% | [14, 86] | {'tokyo': 4, 'kansai': 3} |
| kashiwabara | 68 | -0.1150 | [-0.1540, -0.0421] | [-0.2114, +0.0265] | 0/68 = 0% | [0, 0] | {'tokyo': 48, 'kansai': 18, 'kagoshima': 2} |
| kansai | 7 | +0.2349 | [+0.1923, +0.3101] | [+0.2102, +0.2878] | 6/7 = 86% | [57, 100] | {'kansai': 6, 'tokyo': 1} |

- Stage 1  Tokyo vs Kansai: Mann–Whitney U = 6.0, p = 0.01748, Cliff's δ = -0.755  (PASS: need Tokyo median < Kansai median, p < .05)
- Stage 3  Tokyo vs Kashiwabara: U = 241.0, p = 0.9645, δ = +0.013
- Stage 3  Kashiwabara vs Kansai: U = 74.0, p = 0.001634, δ = -0.689
- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = 680.0, permutation p = 0.0149; medians ordered: no

