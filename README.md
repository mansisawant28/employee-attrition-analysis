# Employee Attrition Analysis: Statistical Inference and Predictive Modeling

## 1. Project Overview

Employee attrition is a major challenge for organizations, as losing employees can increase recruitment costs, disrupt business operations, and result in the loss of valuable organizational knowledge.

This project analyzes employee attrition using statistical inference and machine learning techniques. It explores factors associated with employees leaving an organization and develops a classification model to identify employees who may be at higher risk of attrition.

The project combines hypothesis testing with predictive modeling to demonstrate how statistical analysis and machine learning can support data-informed employee retention strategies.

## 2. Business Problem

Organizations often struggle to identify factors associated with employee turnover and proactively address retention challenges.

The objective of this project is to investigate employee characteristics associated with attrition and build a predictive model that estimates the likelihood of an employee leaving the organization.

The analysis focuses on identifying potential attrition indicators that HR teams can investigate when developing employee retention strategies.

## 3. Business Objectives

- Identify employee characteristics associated with attrition.
- Apply statistical hypothesis testing to evaluate relationships between selected variables and employee attrition.
- Quantify differences between employees who stay and those who leave.
- Build classification models to estimate employee attrition risk.
- Evaluate model performance with particular emphasis on identifying employees who leave.
- Translate statistical and machine learning findings into potential HR business insights.

## 4. Dataset

**Dataset:** IBM HR Analytics Employee Attrition & Performance

**Source:** [IBM HR Analytics Employee Attrition & Performance Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

The dataset contains 1,470 employee records and 35 features, including demographic information, job characteristics, compensation, satisfaction ratings, and work-related factors.

**Target variable:** `Attrition`

- `Yes`: Employee left the organization.
- `No`: Employee stayed with the organization.

The dataset contains 237 employees who left and 1,233 employees who stayed, corresponding to an attrition rate of approximately 16.12%.

## 5. Project Structure

```text
employee-attrition-analysis/
│
├── notebooks/
│   ├── 01_Hypothesis_Testing.ipynb
│   └── 02_Logistic_Regression.ipynb
│
├── images/
│
├── README.md
└── requirements.txt
```

## 6. Tools and Technologies

- **Python:** Primary programming language.
- **Pandas:** Data manipulation and analysis.
- **NumPy:** Numerical computations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **SciPy:** Statistical hypothesis testing.
- **Scikit-learn:** Machine learning, preprocessing, model training, and evaluation.
- **Jupyter Notebook:** Interactive analysis and documentation.

## 7. Methodology

### A. Statistical Analysis and Hypothesis Testing

Five hypotheses were investigated to understand the relationship between selected employee characteristics and attrition.

| Variable | Statistical Test | Research Question |
|---|---|---|
| OverTime | Chi-square test of independence | Is working overtime associated with employee attrition? |
| MonthlyIncome | Welch's two-sample t-test | Do employees who leave have different average monthly incomes than employees who stay? |
| JobSatisfaction | Chi-square test of independence | Is job satisfaction associated with employee attrition? |
| YearsAtCompany | Welch's two-sample t-test | Do employees who leave have different average tenure than employees who stay? |
| WorkLifeBalance | Chi-square test of independence | Is work-life balance associated with employee attrition? |

The analysis included:
- Descriptive statistics.
- Distribution and normality assessment using the Shapiro-Wilk test.
- Outlier identification using the Interquartile Range (IQR) method.
- Chi-square tests of independence.
- Welch's independent two-sample t-tests.
- Effect size measurement using Cramér's V.
- 95% confidence intervals for differences in group means.

A significance level of 0.05 was used.

### B. Predictive Modeling

A classification approach was used to estimate the likelihood of employee attrition.

**Target variable:**
- Attrition = Yes (1)
- Attrition = No (0)

**Selected predictors:**
- OverTime
- MonthlyIncome
- JobSatisfaction
- YearsAtCompany
- WorkLifeBalance

#### Data Preprocessing

- Converted categorical variables using one-hot encoding.
- Applied feature scaling to numerical variables using StandardScaler.
- Used stratified train-validation-test splitting to preserve the target class distribution.
- Applied class weighting to address class imbalance.
- Fitted preprocessing transformations on training data only.

#### Classification Algorithms

Three classification algorithms were explored:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Logistic Regression and Random Forest were taken forward for further validation and comparison.

#### Model Evaluation

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Recall was given particular consideration because identifying employees who leave was an important business objective.

Classification threshold analysis was also performed to understand the trade-off between identifying more employees at risk and generating additional false positives.

## 8. Key Findings from Hypothesis Testing

All five hypotheses showed statistically significant associations or differences at the 5% significance level.

| Variable | Test Statistic | P-value | Effect / Difference |
|---|---:|---:|---|
| OverTime | χ² = 87.5643 | 8.16 × 10⁻²¹ | Cramér's V = 0.2441 |
| MonthlyIncome | t = -7.4826 | 4.43 × 10⁻¹³ | Mean difference = -$2,045.65 |
| JobSatisfaction | χ² = 17.5051 | 0.000556 | Cramér's V = 0.1091 |
| YearsAtCompany | t = -5.2826 | 2.29 × 10⁻⁷ | Mean difference = -2.24 years |
| WorkLifeBalance | χ² = 16.3251 | 0.000973 | Cramér's V ≈ 0.1054 |

### Major Observations

**1. Overtime and Attrition**

Employees working overtime had an attrition rate of 30.53%, compared with 10.44% among employees not working overtime.

This represents an approximately 2.92 times higher attrition rate among employees working overtime.

**2. Monthly Income and Attrition**

Employees who left earned approximately $2,045.65 less per month on average than employees who stayed.

The 95% confidence interval for the mean difference (employees who left minus employees who stayed) was approximately (-$2,583.05, -$1,508.24).

**3. Job Satisfaction and Attrition**

Lower job satisfaction was associated with higher attrition. The association was statistically significant but relatively weak, based on Cramér's V.

**4. Years at Company and Attrition**

Employees who left had approximately 2.24 fewer years at the company on average than employees who stayed.

**5. Work-Life Balance and Attrition**

The lowest work-life balance rating had the highest attrition rate (31.25%). However, the overall association was relatively weak.

These findings indicate that overtime, income, tenure, job satisfaction, and work-life balance are associated with employee attrition in this dataset.

Statistical significance does not establish causation.

## 9. Classification Model Results

### Model Comparison

The following models were explored using the same selected predictors and classification objective.

| Model | Accuracy | Precision (Left) | Recall (Left) | F1-score (Left) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (balanced, 0.5) | 0.697 | 0.309 | 0.723 | 0.433 | 0.785 |
| Decision Tree (tuned, 0.5) | 0.711 | 0.302 | 0.617 | 0.406 | 0.753 |
| Random Forest (0.5) | 0.769 | 0.367 | 0.617 | 0.460 | 0.792 |

*Note: These are exploratory model comparison results from the earlier modeling experiments. The final Logistic Regression model was subsequently retrained and evaluated using a separate training-validation workflow.*

### Final Selected Model: Logistic Regression

Logistic Regression was selected for final evaluation based on its validation performance, recall, F1-score, and interpretability.

The selected classification threshold was 0.5.

**Final Test Results**

| Metric | Score |
|---|---:|
| Accuracy | 0.69 |
| Precision (Left) | 0.31 |
| Recall (Left) | 0.79 |
| F1-score (Left) | 0.45 |
| ROC-AUC | 0.7804 |

**Confusion Matrix**

| | Predicted Stayed | Predicted Left |
|---|---:|---:|
| Actual Stayed | 166 | 81 |
| Actual Left | 10 | 37 |

### Model Interpretation

- The model correctly identified 37 out of 47 employees who actually left.
- It achieved approximately 78.7% recall for the attrition class.
- It missed 10 employees who eventually left.
- It incorrectly flagged 81 employees who ultimately stayed.
- Its precision for the attrition class was approximately 31.4%.

The model demonstrates a reasonable ability to identify employees at risk of attrition, although its false-positive rate highlights the need for careful interpretation and human review.

## 10. Business Implications

The analysis provides potential insights that HR teams can investigate when developing employee retention strategies.

For example:

- **Overtime:** Review workload distribution and overtime requirements.
- **Compensation:** Investigate compensation differences and potential pay concerns.
- **Job Satisfaction:** Conduct employee feedback and engagement discussions.
- **Tenure:** Consider onboarding, career development, and employee support initiatives.
- **Work-Life Balance:** Explore workplace flexibility and workload management.

The classification model can help prioritize employees for further review and supportive retention conversations.

Predictions should not be treated as definitive evidence that an employee intends to leave. They should never be used as the sole basis for employment decisions.

## 11. Limitations

- The dataset contains an imbalanced target variable, with only 16.12% of employees leaving.
- The classification model uses five selected predictors and may exclude other relevant factors.
- Statistical associations do not establish causal relationships.
- The model generates false positives, requiring additional HR investigation.
- The dataset may not generalize to other organizations, industries, or workforce populations.
- Earlier exploratory model comparisons used the held-out test set. Consequently, the test results should be interpreted with this evaluation limitation in mind.

## 12. Conclusion

This project combines statistical inference and predictive modeling to investigate employee attrition.

Hypothesis testing identified statistically significant relationships between attrition and overtime, monthly income, job satisfaction, years at the company, and work-life balance.

The Logistic Regression model achieved approximately 78.7% recall and a ROC-AUC of 0.7804 on the test dataset, identifying most employees who left while also generating a substantial number of false positives.

Overall, the project demonstrates how statistical analysis and classification techniques can be used together to identify attrition patterns and support data-informed employee retention strategies.

## 13. Future Improvements

- Explore additional employee characteristics and engineered features.
- Perform more rigorous hyperparameter tuning using cross-validation.
- Evaluate model calibration and probability reliability.
- Investigate fairness across relevant employee groups.
- Collect additional data to improve generalizability.
- Evaluate the effectiveness of HR retention interventions using appropriate outcome measurement.

## 14. Author

**Project:** Employee Attrition Analysis – Statistical Inference and Predictive Modeling

**Technologies:** Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn, Scikit-learn