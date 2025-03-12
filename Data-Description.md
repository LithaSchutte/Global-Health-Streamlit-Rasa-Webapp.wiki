# Table of Contents

1. [Background](#background)
2. [The Data](#the-data)
3. [Dataset Columns and Statistics](#dataset-columns)
4. [Feature Engineering](#feature-engineering)
5. [Data Transformation](#data-transformation)
6. [Handling Outliers](#handling-outliers)
7. [Synthetic Data Generation](#overview-of-synthetic-data-generation-for-global-health-and-development-dataset)
8. [Effect of Synthetic Data on the Model](#effect-of-synthetic-data-on-the-model)

### Background

Global health, demographic, economic, and environmental factors are interconnected, influencing the well-being and progress of nations. To address complex challenges such as health disparities, environmental sustainability, and economic development, reliable and comprehensive data is essential for informed decision-making.

This dataset offers a robust overview of key metrics for 188 countries, covering a 10-year period (2012–2021). It combines data from trusted sources, including the World Bank and the World Health Organization (WHO), to enable a multi-dimensional analysis of global trends. By examining indicators such as life expectancy, population metrics, economic conditions, and environmental factors, stakeholders can gain insights into relationships between development, health outcomes, and sustainability.

### The Data

This dataset provides 29 key indicators covering global health, demographic, economic, and environmental metrics. It is ideal for researchers, analysts, and policymakers seeking to explore global trends and relationships between health outcomes and development. 

The target column is **Life Expectancy**, which measures the average number of years a person is expected to live based on the current mortality trends. It is a critical metric for assessing the overall health and well-being of a population.


Original source: [Kaggle - Global Health and Development (2012-2021)](https://www.kaggle.com/datasets/martinagalasso/global-health-and-development-2012-2021/data)

### Dataset Columns


| **Column Name**                  | **Description**                                      | **Min**          | **Max**             | **Mean**              |
|-----------------------------------|------------------------------------------------------|------------------|---------------------|-----------------------|
| **Country**                      | Name of the country                                  | -                | -                   | -                     |
| **Country_Code**                 | Unique code for the country                         | -                | -                   | -                     |
| **Year**                         | Year of the data (2012–2021)                        | -                | -                   | -                     |
| **Fertility_Rate**               | Birth rate per woman                                | 0.808            | 7.4                 | 2.763                 |
| **Urban_Population_Percent**     | Percentage of the population living in urban areas  | 0.808            | 7.4                 | 2.763                 |
| **Total_Population**             | Total population count                              | 11.194           | 100                 | 58.6165               |
| **Water_Access_Percent**         | Population with access to potable water (%)         | 5.8631           | 100                 | 68.1569               |
| **Unemployment_Rate**            | Unemployment rate (%)                               | 0.1              | 35.707              | 7.6835                |
| **Sanitary_Expense_Per_GDP**     | Healthcare spending by the state (% of GDP)         | 1.5146           | 24.2831             | 6.6467                |
| **Life_Expectancy**  **[Target Column]**             | Life expectancy in years    | 47.835           | 84.56               | 71.4352               |
| **Life_Expectancy_Female**       | Life expectancy in years for females               | 50.486           | 87.71               | 74.0962               |
| **Life_Expectancy_Male**         | Life expectancy in years for males                 | 45.36            | 82.6                | 68.8907               |
| **Infant_Deaths**                | Infant deaths                                       | 0                | 1,104,742           | 22,858.8834           |
| **GDP_Per_Capita**               | GDP per capita                                      | 216.3274         | 235,132.7842        | 15,919.388            |
| **Hospital_Beds_Per_1000**       | Hospital beds per 1,000 people                     | 0.17             | 22.3                | 3.1532                |
| **Female_Population**            | Total female population                             | 5,111            | 691,291,627         | 19,670,178.6383       |
| **Male_Population**              | Total male population                               | 5,333            | 726,503,429         | 19,926,179.1457       |
| **Alcohol_Consumption_Per_Capita** | Annual alcohol consumption (liters per person)    | 0                | 17.18               | 5.4088                |
| **Immunization_Rate**            | Vaccination rate for children aged 12–23 months (%)| 19               | 99                  | 87.9353               |
| **Sanitary_Expense_Per_Capita**  | Healthcare spending per capita                     | 13.6257          | 12,012.2412         | 1,158.32              |
| **CO2_Exposure_Percent**         | Population exposed to CO2 emissions (%)            | 4.8952           | 107.1447            | 26.2982               |
| **Air_Pollution**                | Air pollution levels (µg/m³)                       | 4.8952           | 107.1447            | 26.2982               |
| **Labour_Force_Total**           | Total labor force population                       | 36,260           | 780,709,584         | 19,161,171.2121       |
| **Tuberculosis_Per_100000**      | Tuberculosis cases per 100,000                     | 0                | 1,180               | 118.4927              |
| **Suicide_Rate_Percent**         | Suicide rate (% of deaths)                         | 0                | 147.8               | 9.5967                |
| **Obesity_Rate_Percent**         | Population categorized as obese (%)                | 0.47             | 69.08               | 17.7242               |
| **Underweight_Rate_Percent**     | Population categorized as underweight (%)          | 0.23             | 31.09               | 5.5086                |
| **Overweight_Rate_Percent**      | Population categorized as overweight (%)           | 5.46             | 88.81               | 42.3254               |
| **Safe_Water_Access_Percent**    | Population with access to safe water (%)           | 25.61            | 100                 | 81.9604               |

### Feature Engineering

In order to optimise the performance of the regression models, several columns were dropped from the dataset. **Life_Expectancy_Female** and **Life_Expectancy_Male** were excluded because they overlap conceptually with the target variable itself. 

The following features were also dropped as their contributions to the model were minimal based on correlation analysis: **Country**, **Country_Code**, **Total_Population**, **Total_Femle_Population**, **Total_Male_Population** and **Labour_Force_Total**.
 
The column **Water_Access_Percent** was also dropped due to a high number of missing values, it's to be noted that this column did indeed show a strong correlation with the target feature, but it also conceptually overlapped with another feature, namely **Safe_Water_Access_Percent** which remained in the dataset and therefore the absence of **Water_Access_Percent** had a very small impact in the models' performances. 

CO2_Exposure_Percent proved to be identical to **Air_Pollution** and was therefore also dropped. 

Hospital_Beds_Per_1000 was also dropped based on a large number of missing values, but is also had an extremely low correlation with the target feature and was therefore not deemed relevant. 

These decisions streamlined the dataset, focusing on features that are most relevant to predicting Life Expectancy and reducing potential noise in the modelling process.

### Data Transformation

In the app, data transformation plays a key role in ensuring that the dataset is suitable for different regression models while addressing potential issues such as scale differences and missing values. 

For Lasso Regression, the Standard Scaler is applied to normalize the data by centring it around the mean and scaling it to unit variance. This transformation is crucial because Lasso regression is sensitive to the scale of input features, and normalization helps the model perform optimally by treating all features equally.

For Ridge Regression, the Min-Max Scaler is employed to rescale the features to a fixed range, typically between 0 and 1. This transformation ensures that all features have the same range, which helps Ridge Regression handle multicollinearity and prevents any single feature from dominating due to its larger scale.

Missing values in the dataset are handled with flexibility, allowing the user to choose the most appropriate method. The options include filling missing values with the mean of the column, using Multiple Imputation by Chained Equations (MICE), or applying the K-Nearest Neighbours (KNN) method. Each of these methods addresses missing data differently: the mean substitution is simple and works well when the data is missing at random, MICE estimates missing values based on relationships with other variables, and KNN fills missing values based on the values of the nearest neighbours in the feature space. MICE consistently showed the best performance.

In addition to these transformations, regularization techniques like Lasso and Ridge are applied in order to address overfitting, which add penalty terms to the loss function. Lasso encourages sparsity by shrinking some coefficients to zero, while Ridge discourages large coefficients by penalizing them.


### Handling Outliers

To handle outliers, the z-score method is used. This formula calculates how many standard deviations a data point is away from the mean distribution. If a value is too distant from the mean, the outlier data point will be "capped" by the outlier function. This means that the identified data point will be substituted with the highest possible value (if the outlier is above a certain threshold) or with the lowest possible value (if the outlier is below a certain threshold). The threshold is specified in the function.

In our case, the number of detected outliers is not particularly high, this can be explained by the fact that outliers are only handled after all the other cleaning steps of the dataset are completed. These steps included the dropping of columns, some which included outliers (these outliers then did not come into question) After the necessary columns were dropped from the dataset, only numerical columns remained and therefore the outlier function was applied to the whole remaining dataset.

### Overview of Synthetic Data Generation for Global Health and Development Dataset

The goal of generating synthetic data for the Global Health dataset is to create synthetic data that could possibly mimic realistic trends and patterns observed in real-world health data. This process is designed to balance randomization with the preservation of logical relationships between certain variables.

#### General Randomization Approach

**Numerical Columns:**
- Values for the numerical columns are randomized within the observed range of the real dataset. This ensures that the generated values fall within realistic boundaries.
- The Python `random` and `numpy` modules are used for generating random values, while maintaining statistical coherence with the original data.
- For columns like life expectancy, additional rules are applied to reflect realistic relationships. For example, the gap between male and female life expectancy is assumed to fall within a predefined range of 4 to 6 years.

**Categorical Columns:**
- Categorical variables such as `Country` and `Country_Code` are randomly selected from predefined options. 

#### Specific Constraints

1. **Life Expectancy:**
   - Life expectancy for both females and males is generated with respect to observed patterns in the dataset. The gap between male and female life expectancy is assumed to be between 4 to 6 years.
   - Female life expectancy values are generated randomly within the observed range from the dataset, and male life expectancy is derived by subtracting the gap from the female value.

2. **Year:**
   - Random years between 2012 and 2021 are assigned to each row, ensuring the data spans multiple years within the range observed in the original dataset.

3. **Country and Country Code:**
   - Random country-country code pairs from the original dataset are selected to maintain geographic diversity. Each row is assigned a country and corresponding country code.

4. **Other Numerical Columns (e.g., GDP, Health Expenditure, etc.):**
   - These columns are randomized within the minimum and maximum values observed in the original dataset following the existing distribution.
   - Precision for decimal values is determined by the first and last values in the dataset to ensure consistency in rounding.

#### Key Design Considerations

- **Realism Over Precision:** The goal of the fake data generation process is not to replicate specific distributions but to generate data that "looks and feels" plausible for the intended use.
  
- **Logical Consistency:** Relationships between variables are maintained. For example, life expectancy values are generated in a way that ensures a realistic gender gap. Additionally, the precision of values is consistent with the original dataset to maintain realism.

- **Randomization Rules:** The data is randomized in such a way that each new entry is distinct, while adhering to logical constraints (e.g., ensuring plausible life expectancy gaps between men and women).

#### Usage in Streamlit Application

The fake data generation is integrated into a Streamlit application, where users can:
- **Regenerate Fake Data:** Users can regenerate the fake dataset at any time, allowing for new, randomized synthetic data to be created based on the original dataset.
- **View Fake Data:** A sample of the generated fake data is displayed in the Streamlit interface, allowing users to visualize the synthetic dataset.

### The Effect of Synthetic Data on the Model

When we compare the models that are trained on the original dataset with the models that are trained on the original dataset combined with synthetic data, a significant decrease in accuracy is detected. This effect is clear when we consider the decrease in the R Squared value which drops from approximaletly 0.88 to 0.5  for the linear models. For the random forest model, the R squared value drops from 0.98 to 0.6. The new  MSE, when we consider the added synthetic data, is around 30 for the linear models and 25 for the random forest model.

This can be explained by the fact that the data in the dataset stem from real-world data. When synthetic data is created, it is done randomly but socio-economic and health factors cannot be accurately modelled with random values, because of the existence of dependent relationships between features. For example, the sanitary expense per capita and the GDP per capita are very strongly correlated to each other, but randomized data is not very likely to replicate this situation without extreme constraints and these types of relationships are then lost in synthetic data which directly lead to the less accurate results.  

It could be possible to generate better synthetic data but this would be incredibly complex and is likely to lead to redundant data.

It's also interesting to mention that fake data can be regenerated in the app during runtime and a few iterations could find a better randomization that does not impact the model as negatively.