# Project Report & Conclusion: Predicting Mortgage Denials from HMDA Data
## Team: Ryan Cohen, Rafael Mautner, Henry Olsen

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
* **Post-decision fields**, including denial reasons, interest rates and fees. These are recorded only after the outcome is known; interest rates exist only for approved loans, and denial reasons only for denied ones. Their inclusion would therefore constitute target leakage. A model trained on these fields alone attains an AUC of 0.994 (notebook 01, section 7), which illustrates the degree of leakage rather than any genuine predictive ability.

### Evaluation design

We train on 2024 applications and evaluate on 2025 applications, rather than randomly splitting the pooled data. This temporal holdout is a stricter test and better reflects practical use, in which a model built on one year's data is applied to the following year's applicants. It also allows us to assess robustness to changing conditions: the denial rate, for example, declined from 24.3% in 2024 to 22.6% in 2025.

### Results (2025 test set, 468k applications)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Always approve (baseline) | 0.500 | 0.226 | — | 0.00 | 0.00 | 0.175 |
| Logistic regression (tuned, threshold 0.33) | 0.837 | 0.669 | 0.58 | 0.63 | 0.60 | 0.119 |
| **LightGBM (tuned, threshold 0.38)** | **0.906** | **0.825** | **0.80** | **0.67** | **0.73** | **0.083** |

* **Gradient-boosted trees win.** In the 7-model benchmark (`reports/benchmark_results.csv`), LightGBM, XGBoost, CatBoost and HistGradientBoosting all land at AUC 0.906–0.908. Random forest scores 0.889 and logistic regression 0.837. The tabular deep-learning models are RealMLP (0.894) and TabM (0.894).
* **Debt-to-income is the strongest single signal.** It has a univariate AUC of 0.70. Dropping it costs 0.030 AUC, the largest of any feature group. Lender identity is next and costs 0.019.
* **The probabilities are well calibrated**, LightGBM's more closely than logistic regression's.
* **Performance slips slightly over time.** AUC falls about 0.012–0.014 from unseen 2024 rows to 2025 rows.
* **Errors are uneven across groups.** At its chosen threshold, LightGBM wrongly flags 8.1% of approved Black applicants as denials, compared with 4.6% of approved White applicants. It also *under*-predicts the Black denial rate by 2.2 percentage points: the actual rate is 35.3% and the predicted rate is 33.1%. See notebook 04, section 6.
* **By state** (46 states with 1,000+ test applications; `reports/evaluation_by_state.csv`): the model ranks applicants equally well everywhere (AUC 0.88–0.92), but one national threshold gives high-denial states more false alarms. Approved applicants are wrongly flagged 10.1% of the time in Mississippi against 2.0% in Nebraska. This is the same base-rate effect as the racial gap. Most states are predicted within about 1 point of their actual denial rate; Virginia (20.6% actual vs 20.9% predicted) and North Carolina (23.2% vs 23.4%) are both close.

### Related work

A full literature review, with all references, is in our [supplementary literature review](https://docs.google.com/document/d/1rZnF9kFWbn2ul0r0h3VU7c1I2LhOA9_M12KnzoU7NOE/edit?tab=t.0). In brief:

* **Racial disparities in denials.** Munnell et al. (1996) found that minority applicants were denied more often even after controlling for creditworthiness. Bhutta, Hizmo and Ringo (2025), using confidential HMDA data with credit scores, find that underwriting variables explain most of the gap but not all of it. Our model also leaves a gap of about 2 points that the public data cannot explain.
* **Machine learning in credit.** Flexible models consistently beat logistic regression (Lessmann et al., 2015), but Fuster et al. (2022) show that the gains are not shared equally across groups. We find the same pattern: LightGBM gains 0.07 AUC, yet wrongly flags approved Black applicants almost twice as often as approved White applicants.
* **Trees versus deep learning.** Gradient-boosted trees usually beat deep learning on tabular data (Grinsztajn et al., 2022). Two recent architectures, RealMLP and TabM, did not beat LightGBM on our data.
* **Fairness trade-offs.** When base rates differ between groups, a calibrated model cannot also have equal error rates (Chouldechova, 2017; Kleinberg et al., 2017). This explains the uneven error rates we see both by race and by state.

**Where our project fits.** Unlike most prior work, we predict the lender's *decision* rather than borrower default, so our model learns how lenders behave. We also:

* use only public data;
* cover every 2024–2025 application nationwide;
* test on a future year;
* compare results across all states.

## Conclusion

Using only the public HMDA fields, a tuned LightGBM model predicts mortgage denial well: ROC-AUC 0.906 on a full year it never saw (2025), against 0.837 for tuned logistic regression and 0.5 for always approving. Its predicted probabilities are well calibrated. That makes it usable as a risk score, not just a yes/no classifier. In line with the tabular-ML literature, gradient-boosted trees beat both linear models and recent deep-learning models on this data.

The main drivers are debt-to-income and lender identity. Dropping DTI costs 0.030 AUC, the largest of any feature group, and dropping the lender, MSA and county IDs costs 0.019. That second result suggests denial depends on *where* and *with whom* someone applies, not only on their own finances.

The fairness audit is the most important caveat. Race is not a model input. Even so, LightGBM wrongly flags approved Black applicants as denials almost twice as often as approved White applicants (8.1% vs 4.6%). It also under-predicts the actual denial rate for Black, American Indian and Pacific Islander applicants by about 2 percentage points. This matches Fuster et al. (2022): more accurate models do not spread their gains evenly across groups. It also matches Bhutta et al. (2025): part of the racial gap in denials is not explained by underwriting variables.

**Limitations:**

* **Missing variables.** The public HMDA file has no credit scores, so we cannot tell whether the unexplained gap reflects bias or omitted information.
* **Correlation, not causation.** The results are associations. In particular, the feature importances do not show that any feature causes denial.
* **Test set reuse.** The 2025 test rows were also used to choose between models in notebook 03, so the final test is not completely untouched. Tuning and thresholds used 2024 only.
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
