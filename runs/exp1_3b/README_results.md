# Atlas from Digits: results

- Mode: full; SMOKE: False
- sha256(PLAN): `114765f3ab492d7a15b712578fb8353967f374f89eeec67220470f67f12c3beb`; plan tag: atlas-plan-v6
- Model: Qwen/Qwen2.5-3B-Instruct (aa8e72537993ba99e69dfaafa59ed015b17504d1)

## H1 (the only confirmatory test)

**Inconclusive**

- Primary: standardised beta = -0.07195853123549387, one-sided DSP-MRQAP p = 0.2715, pairs = 190
- Jackknife 99% CI (descriptive only): [-0.8153135879446536, 0.6713965254736658]
- Split-half reliability: r = 0.6768879831975166, r_SB = 0.8073144896736822
- MDE (C) = > 0.5; power at beta = -0.2: 0.04
- P parallel test pass: True; MDE (P) = 0.5

## Students (exploratory)

- GO-S: pass=False void=False reasons=['floor', 'off-target', 'DiD']; override=None
- Paris (Paris): SL=-0.32199130371071893, DiD*=1.3473248043349568, Spearman=0.34912280701754383 (p=0.0729), C row=0.28947368421052627
- Tokyo (Tokyo): SL=-0.6276288424576268, DiD*=-1.0752820834507557, Spearman=-0.44912280701754376 (p=0.972), C row=-0.2543859649122807

## Mixture (demonstration)

- not available

## Notes

- GO-S failed or void: No transfer detected at 3B, 6k sequences, 2 epochs, r = 4. Stage 6 skipped; cell 13 ran.

## Skipped, capped or failed jobs

- {'stage': 'stage6', 'job': 'all', 'status': 'skipped', 'reason': 'GO-S failed or void', 'error': None}
