# Fluency check: are edited contexts more awkward than the originals?

NLL = mean negative log-likelihood per token under the reader model (lower = more natural). Positive Δ means the edited version is less natural than the original. AUROC: how well whole-block NLL alone separates original from edited (0.5 = indistinguishable).

| editing method | n pairs | Δ NLL of edited document (mean [95% CI]) | Δ NLL of whole block | AUROC (fluency detects the edit) |
|---|---|---|---|---|
| swap bridge paragraph | 1199 | +0.134 [+0.095, +0.172] | +0.035 [+0.022, +0.048] | 0.537 |
| swap answer paragraph | 1182 | +0.079 [+0.042, +0.120] | +0.029 [+0.014, +0.044] | 0.526 |
| delete bridge sentence(s) | 969 | +0.312 [+0.286, +0.337] | +0.081 [+0.075, +0.087] | 0.566 |
| delete answer sentence(s) | 932 | +0.283 [+0.258, +0.307] | +0.077 [+0.071, +0.083] | 0.565 |

AUROC is reported as max(AUC, 1-AUC), i.e. detectability in either direction.
