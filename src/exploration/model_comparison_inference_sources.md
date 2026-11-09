# Statistical inference for clinical model comparisons

Research note — 2026-11-07. Methodology, a read-only MLflow feasibility audit, and an explicitly exploratory numerical example; not a final thesis analysis. No training or model inference was performed.

## Bottom line

Saved, correctly aligned held-out labels and model scores are sufficient for **paired comparisons of already-fitted models**, without retraining. Prefer differences with uncertainty over rank-only plots. They do **not** by themselves establish superiority of a learning algorithm across retraining, patients outside the sampled population, or hospitals. Pairing between models and clustering within patients are separate issues.[1–5]

## Which methods support which claims?

| Method | Appropriate use | Main limitation |
|---|---|---|
| Paired DeLong | Difference in full empirical AUROC for two fixed models scored on the same independent subjects; uses covariance between their AUROCs.[1,2] | Not AUPRC; ordinary paired DeLong does not account for multiple admissions/observations per patient. It does not resample training.[1,4,5] |
| Paired bootstrap | Resample common observation indices for labels and **both** score vectors; recompute AUROC or the precisely defined PR metric and their difference. A CI for the difference answers the comparison directly.[2,3,6] | Separate marginal CIs, or independently resampled models, discard the relevant covariance. Bootstrap coverage is approximate, especially with few events.[3,7] |
| Patient-cluster bootstrap / cluster-aware ROC inference | Resample patients, retaining their observations and all models together; appropriate when a patient contributes dependent rows.[4,5] | Requires patient-to-row linkage and enough independent clusters. Row-position identifiers alone are insufficient. Cluster resampling does not repair train/test patient leakage. |
| Holm adjustment | A transparent default for reporting multiple individual pairwise discoveries, controlling family-wise error despite dependence between tests.[8] | Requires valid underlying p-values and a declared comparison family; cannot repair clustering, leakage, or unaccounted selection. |

DeLong is a useful analytical reference when independent-subject assumptions are defensible, not an automatic upgrade over bootstrap. The original DeLong paper explicitly addresses correlated model/test measurements on the same individuals; Obuchowski extends ROC inference to **clustered** observations and documents inflated test size when clustering is ignored.[1,4]

## Bootstrap details that matter

- **Compare differences directly:** for each shared resample compute `metric(A) − metric(B)`. If existing bootstrap replicates used identical observations, weights, class coding and metric definitions, aligned replicate differences can be reused; matching replicate numbers alone is not proof of pairing.[2,3]
- **Specify the PR estimand:** average precision (AP), trapezoidal PR area and nonlinear interpolation are not interchangeable. scikit-learn's AP is a recall-increment-weighted sum, not trapezoidal integration. MedCalc officially documents paired BCa intervals for AUPRC differences, but uses nonlinear interpolation; that is not an assurance about every AP estimator or clustered design.[6,9]
- **Specify what is conditioned on:** case/control-stratified row bootstrap fixes prevalence and avoids one-class resamples. This is useful for conditional comparisons, but PR metrics depend on prevalence. It does not include prevalence-sampling uncertainty. With mixed-outcome patient clusters, do not split a patient's rows to preserve row-level class totals.[2,4,7]
- **Avoid overstating precision:** report events, independent patient clusters, bootstrap method and resample count; flag degenerate distributions. Boyd et al. found undercoverage of percentile AUCPR intervals with few positives. Their study concerns individual AUCPR intervals, not a universal validation or rejection of paired-difference BCa intervals.[3,7]
- A bootstrap fraction `P*(difference > 0)` is a descriptive resampling win share, **not automatically a calibrated frequentist p-value** or posterior probability. If adjusted p-values are wanted, define and justify the test. For example, pROC's AUROC bootstrap test uses the observed difference divided by the bootstrap standard deviation, with a normal reference; it does not simply call win share a p-value.[2]

## Multiplicity, “best”, and “better than all others”

Declare the model set, targets, training regimes, test cohorts, metrics and inferential family before choosing significant results. Keep MIMIC and TUDD estimates separate. Separate correction families are defensible only with explicitly limited claims; a thesis-wide statement cannot silently inherit per-panel error control.[8,10]

For `K` models, all-pairs testing contains `K(K−1)/2` contrasts per declared setting. Holm across this full family is a practical exploratory default. If a comparator was fixed independently of the test outcomes, its `K−1` contrasts can form the prespecified family. **Selecting the empirical test-set winner and applying Holm only to that selected winner's contrasts is not the safe default**: selection was part of the search. Use independent selection, all prespecified pairs, or a justified selection-aware simultaneous procedure. Classical multiple-comparisons-with-the-best literature establishes why this is a distinct inference problem, but its standard treatment-mean formulas should not be transplanted uncritically to correlated AUROC/AP estimates.[8,11]

“Highest observed score” is descriptive. “Better than every other evaluated model” requires favorable evidence for **every** relevant contrast within the protected family, not just a significant omnibus test or a win against one baseline. Report which comparisons remain unresolved. Failure to reject is not equivalence; equivalence/noninferiority needs a prespecified meaningful margin and appropriate hypotheses.[10]

Use **two-sided comparisons by default**. A one-sided alternative is defensible when the direction and analysis were specified before looking at results; do not halve a two-sided p-value after selecting the winner or favorable direction. Two-sided testing alone also does not remove winner-selection bias. For a strict directional/superiority statement, prefer appropriately simultaneous directional confidence bounds. ICH E9 explicitly requires prospective justification of one-sided tests and planning for multiplicity; it is clinical-trial guidance, used here as a design principle rather than a claim of regulatory compliance.[10]

## Training repeats versus test-sampling uncertainty

- Bootstrapping saved predictions keeps training data, fitted parameters and tuning decisions fixed: its uncertainty is conditional test-sampling uncertainty.
- Repeat-to-repeat differences probe only what actually varied (e.g. initialization, training subset or hyperparameter search). Seeds on one fixed train/test split do not represent new training populations or independent test cohorts. Min–max across three repeats is a descriptive range, not a 95% CI.
- Do not stack repeat predictions as independent patients, or treat repeat-specific p-values as independent evidence. To summarize several fixed fits, define the mean **metric difference across matched repeats** and use common patient resamples across repeats; label this conditional on those fits. Bootstrapping both repeat and patient dimensions requires an appropriate crossed design and enough repeats, not a naive row bootstrap. Averaging scores instead evaluates an ensemble, a different estimand.

These recommendations distinguish fixed-fit evaluation from algorithm/pipeline comparisons, consistent with Bouthillier et al.'s original analysis of data-sampling, initialization and hyperparameter-selection variance.[3,12]

## Practical reporting recommendation

Start with a small prespecified model/contrast set and one primary discrimination metric. Report each cohort's metric estimates, paired absolute difference, clearly labeled pointwise 95% CI, raw and Holm-adjusted p-values where a valid test is available, and the family size. **Pointwise CIs are not simultaneous merely because the p-values were Holm-adjusted.** Include repeat-level differences separately and label the conditioning assumptions. Use unresolved comparisons rather than a forced total ranking.[8,10,12]

Existing aligned prediction artifacts make this a feasible, useful post-hoc analysis of fixed models. The decisive feasibility checks are stable observation matching, consistent labels/scores and metric definitions, common cohort membership, patient-cluster linkage, and whether model selection used the test set. If cluster linkage or independent selection is unavailable, narrow the claims instead of manufacturing additional significance. Discrimination improvements alone do not establish calibration, decision utility or clinical benefit; those require separate estimands and evaluation.

## Repository and MLflow feasibility audit

Queried experiment `sample_size_tudd_mortality`, full-training pipeline run `d83af65f71fa4cc48f702986fa6be35d` (training seed 1339; 16,379 training rows). The physical run contains nine models; TabDPT is logged in a complementary run and is **not** included in the example below.

Verified by downloading the existing artifacts and validating the prediction manifest:

- MIMIC held-out cohort: **11,114 rows, 806 positives**; TUDD/EUH held-out cohort: **4,095 rows, 239 positives**.
- Each prediction table contains `test_set_id`, `y_true`, and nine `y_pred_<model>` probability columns. Row IDs are unique; probabilities are finite and complete. Manifest file hashes and generation identity validate.
- **10,000 bootstrap IDs** per cohort and metric, for both `roc_auc` and `prc_auc`, with all nine model columns in the same table. Configurations record the split, training/CV, and bootstrap seeds; reconstruction metadata and CV results also exist.
- Additional full-training runs `1b36fb5e05d54ea1ac1827ca8397b1cd` (1337) and `47a16abc6f63420587a42b0d6f07f105` (1338) contain exactly the same test IDs, row order, and labels as the 1339 run, separately for each cohort.

Static implementation evidence:

- [Prediction table construction and row-position hashing](<../utils/prediction_tables.py#L205-L225>): the IDs identify source rows, **not patient clusters**.
- [Dataset splitting](<../classes/dataset.py#L241-L256>): stratified row-level `train_test_split`, without a grouping argument. This does not establish whether distinct rows belong to distinct patients; patient independence and any patient-level train/test overlap remain unaudited.
- [Bootstrap resampling](<../utils/classification_metrics.py#L39-L82>) and [shared per-cohort model seeds](<../utils/prediction_metrics.py#L73-L86>): class-stratified shared row resampling supports paired fixed-fit differences.
- [PR metric definition](<../utils/classification_metrics.py#L119-L126>): `prc_auc` is scikit-learn **average precision**.
- [Repeat aggregation](<../plotting/utils/grouped.py#L161-L182>): aligned bootstrap scores are averaged across saved fits; training repeats themselves are not resampled.
- [Existing pairwise summaries](<../plotting/utils/pairwise.py#L272-L318>) already calculate paired bootstrap differences and pointwise intervals. [Table decisions](<../plotting/utils/pairwise.py#L679-L709>) use unadjusted win-share/percentile thresholds, not an all-pairs multiplicity correction. [Displayed paired forests](<../plotting/pairwise_wins.py#L203-L204>) use descriptive across-repeat min–max ranges.

### Illustrative calculation, not a final superiority claim

Calculated ordinary paired DeLong covariance from positive/negative empirical placement values, including half credit for tied scores. Numerical AUROCs agreed with scikit-learn within `1e-12`. Used two-sided normal-reference contrast tests and Holm adjustment over **all 36 unordered pairs of the nine saved models, separately within each cohort**. This is a one-off feasibility calculation, not an independently validated production implementation.

For the **local TUDD/EUH mortality cohort, seed 1339**:

| Contrast | AUROC difference | Pointwise DeLong 95% CI | Holm-adjusted p, 36 pairs |
|---|---:|---:|---:|
| TabPFN-3.5 − XGBoost | +0.01547 | [0.00724, 0.02370] | 0.00614 |
| TabPFN-3.5 − Causilo | +0.00173 | [−0.00326, 0.00673] | 1.000 |

TabPFN-3.5 has the highest observed AUROC among these nine local fits (0.91830), but only three of its eight favorable contrasts pass this within-cohort Holm threshold. Thus even this illustrative result distinguishes **a supported pairwise difference under the iid assumptions** from **a unique statistically established winner**. On external MIMIC, EXAONE has the highest point estimate among the nine (0.83094), illustrating that the empirical winner also depends on the evaluation cohort.

These are not pooled three-repeat findings, do not include TabDPT, do not correct across cohorts/tasks/settings, and do not address patient clustering or training-sampling uncertainty. Do not promote the example into final thesis claims until those analysis choices and independence checks are resolved. Aggregate-only calculation output is in the ignored [audit CSV](<../../.cache/inference_audit/d83af65f71fa4cc48f702986fa6be35d/illustrative_delong_holm.csv>); patient-level downloaded artifacts remain in ignored local cache and are not reproduced in this note.

## Primary and official sources

1. **DeLong ER, DeLong DM, Clarke-Pearson DL (1988).** Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics* 44:837–845. [Author's institutional publication record and original abstract](https://scholars.duke.edu/publication/712661); [DOI](https://doi.org/10.2307/2531595).
2. **pROC official documentation.** [roc.test: paired DeLong, bootstrap difference statistic, stratification and limitations](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html).
3. **SciPy official documentation.** [bootstrap: shared-index pairing, interval methods and degenerate distributions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
4. **Obuchowski NA (1997).** Nonparametric analysis of clustered ROC curve data. *Biometrics* 53:567–578. [Original abstract](https://pubmed.ncbi.nlm.nih.gov/9192452/); [DOI](https://doi.org/10.2307/2533958).
5. **Rutter CM (2000).** Bootstrap estimation of diagnostic accuracy with patient-clustered data. *Academic Radiology* 7:413–419. [Original abstract](https://pubmed.ncbi.nlm.nih.gov/10845400/); [DOI](https://doi.org/10.1016/S1076-6332(00)80381-5).
6. **MedCalc official manual.** [Comparison of precision-recall curves: paired BCa difference intervals and nonlinear PR area](https://www.medcalc.org/en/manual/precision-recall-comparison.php).
7. **Boyd K, Eng KH, Page CD (2013).** Area under the Precision-Recall Curve: Point Estimates and Confidence Intervals. *ECML PKDD*, pp.451–466, §§3.2, 4–5. [Original corrected paper](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/former-websites/2013/wp-content/uploads/2013/07/aucpr_2013ecml_corrected.pdf); [DOI](https://doi.org/10.1007/978-3-642-40994-3_29). Full paper inspected; not a paired-difference study.
8. **Holm S (1979).** A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* 6:65–70. [Original paper record](https://www.jstor.org/stable/4615733); [R official documentation confirming strong family-wise control and arbitrary dependence](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).
9. **scikit-learn official source.** [average_precision_score definition and distinction from trapezoidal integration](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/metrics/_ranking.py).
10. **ICH E9 / FDA (1998).** Statistical Principles for Clinical Trials, §§3.3.2, 5.5–5.6. [Official guidance](https://www.fda.gov/media/71336/download). Full text inspected; supports prospective hypotheses, sidedness, effect intervals and multiplicity planning.
11. **Edwards DG, Hsu JC (1983).** Multiple Comparisons with the Best Treatment. *JASA* 78:965–971. [Original publisher abstract](https://www.tandfonline.com/doi/abs/10.1080/01621459.1983.10477047). Abstract-level evidence only.
12. **Bouthillier X et al. (2021).** Accounting for Variance in Machine Learning Benchmarks. *MLSys* 3. [Original proceedings abstract and paper](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html).
