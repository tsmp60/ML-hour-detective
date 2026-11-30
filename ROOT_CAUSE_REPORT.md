# Why the live RMSLE is still above the 0.7267 target

## Current public measurement

The latest user-supplied screenshot (Ship #4, November 30) shows **0.7398 live
RMSLE**. The target is 0.7267, so the remaining gap is 0.0131. The earlier
0.7464 score has been superseded by 0.7398.

## What the data shows

The supplied dataset has 4,500 labeled projects, a strongly right-skewed
approved-hours target, and relatively few extreme-hour projects. The label is
reviewer-approved hours, not a direct stopwatch measurement. The available
features—commit counts, lines, source-file counts, languages, categories,
README size, and demo status—are indirect proxies for the approved time.

Two grouped OOF repeats show two major error regions: very small projects are
often overestimated, and projects above 20 hours are frequently underestimated.
The high-hour tail is sparse, so tree ensembles naturally shrink many rare
extreme predictions toward the center. Category and language leave-one-cohort-
out stress tests also show that the model struggles when a project family is
absent from training (especially small categories and rare languages).

## Category-specialist findings

The category specialist helped local validation enough to remain in the
production design. Its current blend weights are `game=0.20`, `app=0.10`,
`tool=0.10`, and `website=0`. The two full-data grouped CV repeats improved
pooled OOF RMSLE from 0.65318 to 0.65260 with that map.

This round found that each specialist does not need identical target-encoding
smoothing. Using alpha 1000 for game and tool, and 300 for app, improved two
disjoint holdouts and a paired five-fold OOF comparison by small amounts. This
is the latest local improvement, not yet reflected in Haggle's live score.

Other tempting changes were rejected: Ridge stacking, category-language
sub-experts, three-seed specialists, per-category tree-size changes, and extra
category feature-cleaning did not survive the full validation checks.

## Why 0.7398 differs from local scores

Local grouped CV and holdouts are mostly in the 0.62–0.66 range, while the live
score is 0.7398. Plausible explanations are:

1. **Small live evaluation:** only a subset of the hidden projects contributes
to the live score, so a difficult mix can materially raise RMSLE.
2. **Cohort shift:** category/language holdout stress tests show the model
   relies on seeing similar project families during training.
3. **Sparse high-hour labels:** the number of very long approved projects is
   small, so the model has limited examples for learning the tail.
4. **Noisy proxies:** repository metadata does not fully reveal the reviewer's
   assessment of how many hours a project took.
5. **Validation mismatch/model selection:** many candidate settings were
   explored, so small local improvements need confirmation on disjoint data.

These are supported explanations, not a definitive diagnosis of the hidden
150-project sample. We cannot know which hidden projects caused the current
score without their labels.

## Next decisive measurement

Ship the category-specific-alpha build and record its live RMSLE. A better
local holdout score is encouraging but does not guarantee an identical live
improvement. Preserve the current category weights unless a further change
passes independent holdout and repeated grouped OOF checks.
