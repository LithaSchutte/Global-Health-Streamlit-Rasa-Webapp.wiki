Four Scikit-learn regression algorithms have been implemented in the application, namely:

- **Linear Regression**
- **Lasso Regression**
- **Ridge Regression**
- **Random Forest Regression**

## Regression Algorithm Performance

### Linear Regression
- **Mean Squared Error**: 7.47  
- **R-Squared Error**: 0.88

### Lasso Regression
- **Mean Squared Error**: 8.30
- **R-Squared Error**: 0.87  

### Ridge Regression
- **Mean Squared Error**: 6.86
- **R-Squared Error**: 0.89 

### Random Forest Regression
- **Mean Squared Error**: 1.09
- **R-Squared Error**: 0.98


The error values are approximated, based on different reruns.

## Notes on Performance

- The above values were obtained using **MICE** (Multiple Imputation by Chained Equations) to fill the missing values. For other imputation methods, such as **KNN** or **Mean**, the results will vary. However, the best performance is generally achieved using **MICE**.

- The performances of **Linear Regression**, **Lasso Regression**, and **Ridge Regression** are very similar. This is expected since both Ridge Regression and Lasso Regression are extensions of Linear Regression.

- For this specific regression problem, **Random Forest Regression** showed the best performance, achieving a near-perfect score. This can be attributed to Random Forest's ability to model non-linear and complex relationships in the data without requiring explicit feature transformations.

## Understanding the Dataset and Random Forest's Performance

The dataset consists of various **socio-economic and health factors**, which are often interdependent. For example:
- Higher **GDP per capita** is correlated with better **life expectancy**.
- Increased **urbanization** might lead to higher **pollution levels** but also better **healthcare access**.
- Lower **Fertility Rate** is correlated with better **life expectancy**, developed countries with good healthcare tend to have lower fertility rates.

When such complex relationships exist in the data, Random Forest (and possibly other non-linear regression algorithms) tend to be more effective than linear models.