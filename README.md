# Laptop Price Predictor

A Streamlit web application that predicts laptop prices using specifications such as brand, RAM, display, processor, storage, GPU, and operating system.

## Features

- Interactive laptop configuration form
- Price prediction using a serialized scikit-learn pipeline
- PPI calculation from screen resolution and size
- Support for touchscreen and IPS displays
- Preprocessed model and dataset stored as pickle files
- Streamlit configuration for deployment

## How the Application Works

`app.py` loads `df.pkl` and `pipe.pkl` with `pickle`.

`df.pkl` provides the available values for dropdown fields such as brand, laptop type, CPU, GPU, and operating system. `pipe.pkl` contains the trained preprocessing and regression pipeline.

When **Predict Price** is selected:

1. The application reads the entered laptop specifications.
2. Touchscreen and IPS selections are converted to `1` or `0`.
3. Horizontal and vertical resolution values are extracted from the selected resolution.
4. PPI is calculated using:

   ```text
   PPI = sqrt(horizontal_resolution² + vertical_resolution²) / screen_size
   ```

5. The twelve input values are arranged as a NumPy array:

   ```text
   Company, TypeName, RAM, Weight, Touchscreen, IPS, PPI,
   CPU brand, HDD, SSD, GPU brand, OS
   ```

6. The pipeline predicts the logarithm of the price.
7. `numpy.exp()` converts the result back to the original price scale.
8. The result is displayed in Indian Rupees.

## Notebook Workflow

`Laptop_Price_Prediction.ipynb` contains the complete data analysis and model-development process. The notebook follows these stages:

### 1. Loading the Dataset

The notebook loads `laptop_data.csv` and imports the libraries used for analysis and modeling, including:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost

### 2. Cleaning and Preparing the Data

The notebook:

- Removes irrelevant columns such as `laptop_ID` and `Product`
- Renames `Price_euros` to `Price`
- Converts prices from Euros to Indian Rupees using an exchange value of `82`
- Removes the `GB` and `kg` text from RAM and weight values
- Converts RAM and weight columns to numeric types
- Removes duplicate and missing-value issues from the dataset

### 3. Exploratory Data Analysis

The notebook creates visualizations to examine relationships between price and features, including:

- Company
- Laptop type
- Screen size
- RAM
- Weight
- Touchscreen support
- IPS display
- CPU brand
- Storage
- GPU brand
- Operating system

These visualizations help identify features that influence laptop prices and show the distribution of the target variable.

### 4. Display Feature Engineering

For `ScreenResolution`, the notebook:

- Creates `Touchscreen` and `Ips` binary features
- Separates the resolution into horizontal and vertical components
- Removes commas and extracts numeric resolution values
- Calculates PPI:

  ```text
  PPI = sqrt(horizontal_resolution² + vertical_resolution²) / screen size
  ```

- Removes the original resolution and dimension columns after PPI is calculated

### 5. CPU Feature Engineering

The notebook extracts the CPU name and converts detailed processor values into broader categories:

- Intel Core i7
- Intel Core i5
- Intel Core i3
- Other Intel Processor
- AMD Processor

The original CPU and extracted CPU-name columns are then removed.

### 6. Memory Feature Engineering

The notebook splits combined memory values containing formats such as HDD, SSD, Hybrid, and Flash Storage.

It converts storage units from TB to GB and creates separate features for:

- HDD capacity
- SSD capacity
- Hybrid storage
- Flash storage

Unused hybrid and flash-storage columns are removed because they do not provide sufficient useful signal.

### 7. GPU and Operating System Engineering

GPU values are grouped by their manufacturer:

- Intel
- AMD
- Nvidia

The notebook removes rows associated with the unsupported `ARM` GPU category and the original GPU text column.

Operating systems are grouped into:

- Windows
- Mac
- Others/No OS/Linux

### 8. Target Transformation

The notebook applies a logarithmic transformation to the price:

```python
y = np.log(df['Price'])
```

This reduces the effect of extremely expensive laptops and makes the price distribution more suitable for regression.

### 9. Splitting and Encoding Data

The notebook:

- Separates features and target price
- Splits the data into 85% training and 15% testing sets
- Uses `random_state=2`
- Applies `OneHotEncoder` to categorical columns
- Passes numerical columns without additional encoding

The pipeline processes the following categorical feature positions:

```text
Company, TypeName, CPU brand, GPU brand, Operating system
```

### 10. Model Building and Evaluation

The notebook trains and evaluates several regression models:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Stacking Regressor

It compares models using:

- R² score
- Mean absolute error on the logarithmic target

Model results include:

| Model | R² Score | MAE |
|---|---:|---:|
| Linear Regression | 0.8073 | 0.2102 |
| Ridge Regression | 0.8127 | 0.2093 |
| Lasso Regression | 0.8072 | 0.2111 |
| Random Forest | 0.8874 | 0.1571 |
| Gradient Boosting | 0.8807 | 0.1597 |
| XGBoost | 0.8788 | 0.1642 |
| Stacking | 0.8789 | 0.1682 |

Random Forest produced the highest R² score in the notebook comparisons.

### 11. Model Improvement

The stacking section combines:

- Random Forest
- Gradient Boosting
- XGBoost

Ridge regression is used as the final estimator to combine their predictions.

### 12. Saving the Model and Data

The notebook exports the final objects with `pickle`:

```python
pickle.dump(df, open('df.pkl', 'wb'))
pickle.dump(pipe, open('pipe.pkl', 'wb'))
```

- `df.pkl` stores the cleaned dataframe and valid dropdown values
- `pipe.pkl` stores the complete preprocessing and model pipeline

These files allow `app.py` to make predictions without rerunning the notebook.

