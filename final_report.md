# Project Report & Conclusion: Predicting Mortgage Denials from HMDA Data
## Team: Ryan Cohen, Rafael Mautner, Henry Olson

### Dataset and why we chose it:
We use the [HMDA loan-level snapshot files](https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset) published by the FFIEC/CFPB for 2024 and 2025, nationwide: about 22.5 million applications and roughly 100 columns.

We chose it for three reasons:
- It is the largest public loan-level credit dataset in the US, so it is big enough for a fair comparison of linear models, gradient-boosted trees and tabular deep learning.
- It maps cleanly to supervised classification. The action_taken field gives a binary target: originated or approved (0) versus denied (1). Denials are about 24% of applications in 2024 and 23% in 2025, so the dataset also forces us to deal with class imbalance and the choice of decision threshold.
- It matters for policy. HMDA exists so regulators and the public can check lending for discrimination. That lets us evaluate a model on fairness as well as accuracy, and compare our results to a long line of research.

### Features
Each record in HMDA corresponds to a single mortgage application. From the full set of reported fields, we retained the 42 that are available to a lender at the time of the underwriting decision, organized into five groups:

* **Loan characteristics:** loan amount, loan type (conventional, FHA, VA or USDA), loan purpose (home purchase or refinancing), loan term and lien status.
* **Borrower financials:** income, the debt-to-income (DTI) ratio and the combined loan-to-value (CLTV) ratio. DTI is the share of monthly income already committed to debt payments, and CLTV is the share of the property's value being financed. Both are central to standard underwriting criteria, and DTI proved to be the strongest single predictor in our analysis.
* **Underwriting:** the automated underwriting system used, such as Fannie Mae's Desktop Underwriter or Freddie Mac's Loan Product Advisor. Most lenders now obtain an automated recommendation before reaching a final decision.
* **Property and geography:** property value, state, county, metropolitan statistical area (MSA) and the census tract's median income relative to the surrounding area. These allow the model to capture regional variation in lending outcomes.
* **Lender:** the lender identifier. Approval standards and risk tolerance differ across institutions, so the same application may receive different decisions from different lenders.

We also derived additional features from these inputs, including log income, the loan-to-income ratio and income relative to the area median. Notebook 02 evaluates the contribution of each.

### Excluded variables

* **Credit Score** Although lenders report applicants' credit scores under HMDA, the CFPB removes this field from the public loan-level data to protect applicant privacy, so it was not available to us. This is the most significant omission in our feature set: credit scores are a primary input to underwriting decisions, and prior work using the confidential HMDA data (Bhutta et al., 2025) finds that they account for a substantial share of observed differences in denial rates. Its absence likely limits our model's accuracy and means some of the variation we cannot explain may reflect creditworthiness rather than other factors.
* **Protected attributes** (race, ethnicity, sex and age). Fair-lending law prohibits their use in credit decisions, so they are excluded from the model. They are retained solely to audit whether prediction errors are distributed unevenly across groups.
* **Post-decision fields**, including denial reasons, interest rates and fees. These are recorded only after the outcome is known; interest rates exist only for approved loans, and denial reasons only for denied ones. Their inclusion would therefore constitute target leakage. A model trained on these fields alone attains an AUC of 0.994 (notebook 02, section 5), which illustrates the degree of leakage rather than any genuine predictive ability.

### Evaluation design

We train on 2024 applications and evaluate on 2025 applications, rather than randomly splitting the pooled data. The final models use **all of the data**: LightGBM trains on all 8.5M decided 2024 applications (minus a 2% slice held out to choose the decision threshold), and both models are evaluated on all 9.4M decided 2025 applications. Logistic regression trains on 25% of 2024 (2.2M rows) for memory reasons; its accuracy had already plateaued. This temporal holdout is a stricter test and better reflects practical use, in which a model built on one year's data is applied to the following year's applicants. It also allows us to assess robustness to changing conditions: the denial rate, for example, declined from 24.3% in 2024 to 22.6% in 2025.

### Results (all 2025 applications, 9.36M)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Always approve (baseline) | 0.500 | 0.226 | — | 0.00 | 0.00 | 0.175 |
| Logistic regression (threshold 0.33) | 0.837 | 0.669 | 0.58 | 0.63 | 0.60 | 0.119 |
| **LightGBM (threshold 0.38)** | **0.914** | **0.838** | **0.80** | **0.69** | **0.74** | **0.080** |
| LightGBM without lender ID (threshold 0.38) | 0.894 | 0.809 | 0.79 | 0.65 | 0.71 | 0.088 |

Thresholds maximize F1 on held-out 2024 data. Bootstrap 95% intervals for AUC are narrower than ±0.001 at this test size; the LightGBM vs logistic gap is 0.077–0.078. Full table: `reports/evaluation_2025.csv`.

* **Gradient-boosted trees win, and the four libraries are tied.** In the 7-model benchmark (`reports/benchmark_results.csv`, 864k training rows), LightGBM, XGBoost, CatBoost and HistGradientBoosting all land at AUC 0.906–0.908, too close to call a winner. Random forest scores 0.889 and logistic regression 0.837. The tabular deep-learning models are RealMLP (0.894) and TabM (0.894), trained on 200k rows against 0.898–0.899 for LightGBM and CatBoost on the same rows.
* **More data helped; tuning didn't.** Training LightGBM on all of 2024 instead of a 10% sample raised 2025 AUC from 0.906 to 0.914. A hyperparameter search (notebook 03b) scored *below* the defaults on held-out 2024 data (0.918 vs 0.920), so the final model keeps the defaults.
* **Debt-to-income is the strongest single signal.** It has a univariate AUC of 0.70. Dropping it costs 0.030 AUC, the largest of any feature group. Lender identity is next: removing it costs 0.019 AUC on the full 2025 test set (0.914 → 0.894).
* **Performance varies by product.** The headline AUC pools very different loans. Within segments, LightGBM scores 0.88 (cash-out refinance) to 0.92 (home purchase, first lien, owner-occupied), and only 0.81 for small lenders that are exempt from reporting DTI and CLTV (`reports/evaluation_by_segment.csv`).
* **The probabilities are well calibrated.** LightGBM predicts a 23.1% denial rate for 2025 against 22.6% actual; the small excess reflects the drop in denials from 2024.
* **Performance slips slightly over time.** AUC falls about 0.012–0.014 from unseen 2024 rows to 2025 rows.
* **Errors are uneven across groups.** At its chosen threshold, LightGBM wrongly flags 8.4% of approved Black applicants as denials (95% interval 8.4–8.5%), compared with 4.7% of approved White applicants. It also *under*-predicts the Black denial rate: relative to White applicants, Black applicants are denied 3.1 percentage points more often than the model expects (35.5% actual vs 33.5% predicted, while White applicants are over-predicted by 1.2 points). American Indian and Pacific Islander applicants show similar gaps (2.9–3.0 points). Removing the lender ID makes the Black gap slightly larger (3.6 points), so it isn't explained by which lenders people applied to. See notebook 04, section 6.
* **By state** (all 52 states and territories, 12.7k–792k test applications each; `reports/evaluation_by_state.csv`): the model ranks applicants about equally well everywhere (AUC 0.89–0.93, except Puerto Rico at 0.82), but one national threshold gives high-denial states more false alarms. Approved applicants are wrongly flagged 8.7% of the time in Mississippi against 2.5% in Nebraska. This is the same base-rate effect as the racial gap. All 29 states with 100k+ test applications are predicted within 1 point of their actual denial rate; Virginia (20.3% actual vs 20.4% predicted) and North Carolina (22.8% vs 23.2%) are both close.

### Related work

A full literature review, with all references, is in our [supplementary literature review](https://docs.google.com/document/d/1rZnF9kFWbn2ul0r0h3VU7c1I2LhOA9_M12KnzoU7NOE/edit?tab=t.0). In brief:

* **Racial disparities in denials.** Munnell et al. (1996) found that minority applicants were denied more often even after controlling for creditworthiness. Bhutta, Hizmo and Ringo (2025), using confidential HMDA data with credit scores, find that underwriting variables explain most of the gap but not all of it. Our model also leaves a gap of about 3 points (relative to White applicants) that the public data cannot explain.
* **Machine learning in credit.** Flexible models consistently beat logistic regression (Lessmann et al., 2015), but Fuster et al. (2022) show that the gains are not shared equally across groups. We find the same pattern: LightGBM gains 0.077 AUC over logistic regression, yet wrongly flags approved Black applicants 1.8 times as often as approved White applicants.
* **Trees versus deep learning.** Gradient-boosted trees usually beat deep learning on tabular data (Grinsztajn et al., 2022). Two recent architectures, RealMLP and TabM, did not beat LightGBM on our data.
* **Fairness trade-offs.** When base rates differ between groups, a calibrated model cannot also have equal error rates (Chouldechova, 2017; Kleinberg et al., 2017). This explains the uneven error rates we see both by race and by state.

**Where our project fits.** Unlike most prior work, we predict the lender's *decision* rather than borrower default, so our model learns how lenders behave. We also:

* use only public data;
* cover every 2024–2025 application nationwide;
* test on a future year;
* compare results across all states.

## Conclusion

Using only the public HMDA fields, a LightGBM model trained on all 8.5M decided 2024 applications predicts mortgage denial well: ROC-AUC 0.914 on all 9.4M applications from a year it never saw (2025), against 0.837 for logistic regression and 0.5 for always approving. Its predicted probabilities are well calibrated. That makes it usable as a risk score, not just a yes/no classifier. In line with the tabular-ML literature, gradient-boosted trees beat both linear models and recent deep-learning models on this data.

The main drivers are debt-to-income and lender identity. Dropping DTI costs 0.030 AUC, the largest of any feature group, and dropping the lender ID costs 0.019. That second result suggests denial depends on *with whom* someone applies, not only on their own finances. Without the lender ID, the model still reaches 0.894, which is the better figure for claims about applicants alone.

The fairness audit is the most important caveat. Race is not a model input. Even so, LightGBM wrongly flags approved Black applicants as denials 1.8 times as often as approved White applicants (8.4% vs 4.7%). It also under-predicts the denial rate for Black, American Indian and Pacific Islander applicants by about 3 percentage points relative to White applicants, and that gap persists when the lender ID is removed. This matches Fuster et al. (2022): more accurate models do not spread their gains evenly across groups. It also matches Bhutta et al. (2025): part of the racial gap in denials is not explained by underwriting variables.

**Limitations:**

* **Missing variables.** The public HMDA file has no credit scores, so we cannot tell whether the unexplained gap reflects bias or omitted information.
* **Correlation, not causation.** The results are associations. In particular, the feature importances do not show that any feature causes denial.
* **Test set reuse.** A 5% sample of 2025 was used to choose between models in notebook 03; the other 95% of the final test set was never used for any decision. Tuning and thresholds used 2024 only.
* **Pooled performance.** The headline AUC mixes loan products; within a single product, performance is lower (0.88–0.92), and it is weakest for partially exempt lenders (0.81).
* **Excluded applications.** Withdrawn and incomplete applications (4.5M, about 20% of all applications) have no lender decision and are excluded. Some incomplete files may be soft denials.
* **Process signals.** A few inputs partly record how far an application got: no automated underwriting plus missing CLTV is denied 56% of the time. Removing the AUS fields costs only 0.004 AUC.
* **Smaller deep-learning sample.** The deep-learning models were trained on a 200k-row sample.
* **Drift.** Performance drops slightly from 2024 to 2025, so the model would need retraining over time.

**Next steps:**

* Add credit-score proxies or the restricted HMDA fields.
* Pick decision thresholds using the actual costs of each type of error, instead of F1.
* Test fairness-aware training methods, such as equalized-odds post-processing (Hardt et al., 2016).

### Presentation
[https://docs.google.com/presentation/d/1ejd8wXi-523U8UiWFuBn-ialJ7ELp6tbBvYJbqlfRC8/edit?slide=id.h77b435232f7d039c_0_0#slide=id.h77b435232f7d039c_0_0](https://docs.google.com/presentation/d/1ejd8wXi-523U8UiWFuBn-ialJ7ELp6tbBvYJbqlfRC8/edit?slide=id.h77b435232f7d039c_0_0#slide=id.h77b435232f7d039c_0_0)

### References

* Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2022). Consumer-lending discrimination in the FinTech era. *Journal of Financial Economics*, 143(1), 30–56.
* Bhutta, N., Hizmo, A., & Ringo, D. (2025). How much does racial bias affect mortgage lending? Evidence from human and algorithmic credit decisions. *Journal of Finance*, 80(3), 1463–1496.
* Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data*, 5(2), 153–163.
* Fuster, A., Goldsmith-Pinkham, P., Ramadorai, T., & Walther, A. (2022). Predictably unequal? The effects of machine learning on credit markets. *Journal of Finance*, 77(1), 5–47.
* Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). TabM: Advancing tabular deep learning with parameter-efficient ensembling. *ICLR 2025*.
* Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 2022 Datasets and Benchmarks*.
* Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 2016*.
* Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by default: Strong pre-tuned MLPs and boosted trees on tabular data. *NeurIPS 2024*.
* Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).
* Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 2017*.
* Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. *Proceedings of ITCS 2017*.
* Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research*, 247(1), 124–136.
* Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.
* Munnell, A. H., Tootell, G. M. B., Browne, L. E., & McEneaney, J. (1996). Mortgage lending in Boston: Interpreting HMDA data. *American Economic Review*, 86(1), 25–53.
* Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81, 84–90.
