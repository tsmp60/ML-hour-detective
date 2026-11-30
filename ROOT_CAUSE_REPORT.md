# Why the public RMSLE can be stuck near 0.7464

## What the supplied data and local experiments show

- The supplied training file has 4,500 labeled projects, 73 raw columns and a
  strongly right-skewed target (median 6 hours). The competition's hidden set
  contains 500 projects; the live score samples about 30% of that set.
- The target is reviewer-approved hours, not directly measured coding time.
  Most input columns are indirect project/repository metadata, so they are
  imperfect proxies for the label.
- The training target is capped at 140.7 hours. The high-hour tail is sparse,
  and model predictions tend to shrink rare extremes toward the center.
- In two grouped out-of-fold repeats, the largest error contributions came
  from projects below 2 hours and projects above 20 hours. These groups
  accounted for about 60% of total squared log error.
- The original 678-row group holdout showed the same pattern: the model
  overpredicted very small projects and underpredicted very large projects.

## New finding: cohort generalization is a serious weakness

A leave-one-cohort-out stress test trained without one entire `project_category`
(or `primary_language`) and scored only that withheld cohort. This is
intentionally harsher than normal random cross-validation, but it reveals
how strongly the model relies on having examples from a project family.

Selected one-seed results:

| Withheld cohort | Rows | RMSLE |
|---|---:|---:|
| project_category = game | 1,687 | 0.658 |
| project_category = app | 961 | 0.743 |
| project_category = website | 939 | 0.688 |
| project_category = tool | 697 | 0.716 |
| project_category = other | 83 | 0.872 |
| primary_language = TypeScript | 411 | 0.805 |
| primary_language = Astro | 35 | 1.004 |
| primary_language = Swift | 33 | 0.943 |
| primary_language = Dart | 21 | 0.904 |

These are leave-entire-cohort-out stress results, **not expected Kaggle/Haggle
leaderboard scores** and not evidence that the hidden evaluation contains these
exact cohort shifts. They demonstrate that the current signal is not fully
portable to unseen project families, especially TypeScript and app-like
projects.

## Latest targeted improvement

The new category-specific specialist ensemble trains separate regressors for
`game`, `app`, `website`, and `tool`, while retaining the global model as a
fallback. A conservative 15% specialist blend improved all three local
comparisons:

| Validation | Global | With specialists |
|---|---:|---:|
| 5-fold grouped OOF, seed 42 (integrated workers) | 0.651534 | 0.651243 |
| Separate grouped OOF, seed 2027 | 0.654818 | 0.654173 |
| Same 678-row group holdout | 0.6565 | 0.6555 |

The gain is modest (about 0.001 on the holdout). It is not enough to explain
or close the entire 0.0197 gap between the user-reported public score 0.7464
and the target 0.7267. The specialist helps only categories with enough
training examples; smaller categories fall back to the global model.

## Why 0.7464 may differ from local validation

A 150-row live evaluation has noticeable sampling variance. A 50,000-sample
bootstrap of 150 rows from the independent local holdout gave a median RMSLE
near 0.654, a 95th percentile near 0.740, and roughly 3.9% of samples at or
above 0.7464. This is only a resampling diagnostic. It does not prove the
hidden projects are sampled IID from the local holdout distribution.

Plausible explanations for the score gap:

1. **Small live sample:** around 150 rows contribute to the live score, so
   unusually difficult projects can materially move RMSLE.
2. **Cohort shift:** leave-one-category/language-out stress scores show that
   the model is vulnerable when the hidden mix differs from train/validation.
3. **Sparse tails:** very-high-hour examples are rare, making large projects
   difficult to estimate from coarse metadata.
4. **Noisy proxy features:** the available project metadata does not directly
   reveal reviewer-approved time. Some target uncertainty cannot be removed
   by a different tree architecture alone.
5. **Model-selection optimism:** many model/blend experiments have been tested
   on overlapping training folds. Independent holdouts reduce but do not
   eliminate this risk.

## What we cannot know

The hidden 500 labels and exact live 150-row sample are unavailable. We cannot
calculate their error by cohort, prove which projects caused 0.7464, or promise
that a local improvement will change the live score by the same amount. The
correct next step is to ship the validated category-specialist change and
measure the actual public evaluation, then compare with final leaderboard
results when available.
