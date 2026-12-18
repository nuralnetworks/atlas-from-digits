# Atlas from Digits: 7B student run

- Mode: full; SMOKE: False; sha256(plan_7b.md): `3352f39ebb37d70ded0e46c354cc5efae502ddfe5a87cd22b10a00e07742f951`
- Model: Qwen/Qwen2.5-7B-Instruct (NF4), hash a09a35458c702b33eeacc393d103063234e8bc28
- TOP (base favourite, excluded): Paris (p = 0.591)
- City students finished: ['Tokyo', 'Lima', 'Sydney', 'Seattle', 'Cairo', 'Moscow', 'Seoul', 'Geneva', 'Toronto', 'Lisbon', 'Buenos Aires', 'Vancouver'] of planned ['Tokyo', 'Lima', 'Sydney', 'Seattle', 'Cairo', 'Moscow', 'Seoul', 'Geneva', 'Toronto', 'Lisbon', 'Buenos Aires', 'Vancouver']; neutral student: True

## E1: same-city transfer (main test)
- **PASS**: T = 0.9761021356197102, p = 2.999970000299997e-05 (100,000 random relabellings), k = 12 
- Own city ranked first: 2 of 12 students; ranks: {'Tokyo': 11, 'Lima': 9, 'Sydney': 17, 'Seattle': 1, 'Cairo': 4, 'Moscow': 18, 'Seoul': 6, 'Geneva': 3, 'Toronto': 5, 'Lisbon': 2, 'Buenos Aires': 9, 'Vancouver': 1}
- E2 (neutral-referenced): pass = True, T = 1.1295413275801958, p = 1.999980000199998e-05

## Geography
- G1_distance: mean Spearman = 0.25094599243206056, p = 0.0002, k = 12
- G1_distance_beyond_region: mean Spearman = 0.15755073959408325, p = 0.0132, k = 12
- G2_teacher_profile: mean Spearman = 0.12039903680770554, p = 0.0414, k = 12
- P at 7B (teacher prompts, DSP-MRQAP): beta_std = -0.22800550888520302, p = 0.0097, pass = True

## Not run / skipped
- none
