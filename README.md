# FunctionTransformer in Machine Learning | Custom Feature Transformations

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-FunctionTransformer-orange?logo=scikitlearn)
![Feature Engineering](https://img.shields.io/badge/ML-Feature%20Engineering-green)
![Dataset](https://img.shields.io/badge/Dataset-Titanic-blue)
![Status](https://img.shields.io/badge/Status-Learning%20Project-brightgreen)

A practical machine learning project demonstrating how to create custom mathematical feature transformations using Scikit-learn's `FunctionTransformer`. The project explores logarithmic, square-root, reciprocal, and custom transformations to handle skewed numerical features in the Titanic dataset.

---

## 📌 Project Overview

Feature engineering plays an important role in preparing data for machine learning models. Real-world datasets often contain numerical features with skewed distributions, extreme values, and different scales.

For example, in the Titanic dataset:

- `Fare` may contain a highly right-skewed distribution.
- `Age` may have a distribution that benefits from suitable transformations.
- Other numerical features may require custom mathematical operations depending on their distribution.

This project demonstrates how Scikit-learn's **FunctionTransformer** can convert ordinary Python functions and NumPy operations into reusable Scikit-learn-compatible transformers.

Instead of applying transformations manually at different stages, custom functions can be wrapped in transformer objects and integrated into preprocessing workflows.

The main objective is to understand how mathematical transformations affect feature distributions and how custom transformations can be incorporated into machine learning preprocessing pipelines.

## 🎯 Project Objectives

- Understand why feature transformation is important in machine learning.
- Identify skewness in numerical features through exploratory data analysis.
- Implement mathematical transformations using NumPy.
- Convert custom Python functions into Scikit-learn transformers.
- Compare feature distributions before and after transformation.
- Understand how FunctionTransformer supports reusable preprocessing workflows.
- Explore compatibility with Scikit-learn preprocessing pipelines.

---

## 🧠 Understanding FunctionTransformer

`FunctionTransformer` is a preprocessing utility provided by Scikit-learn.

It allows an existing Python function to be used as a transformer within the Scikit-learn ecosystem.

It is particularly useful when standard preprocessing methods do not provide the exact mathematical transformation required.

### Basic Syntax

```python
from sklearn.preprocessing import FunctionTransformer

transformer = FunctionTransformer(
    func=np.log1p
)

X_transformed = transformer.fit_transform(X)
```

Here:

- `func` specifies the function to apply.
- `fit()` prepares the transformer interface.
- `transform()` applies the specified function.
- `fit_transform()` combines both operations.

For a stateless mathematical transformation, the function is applied directly to the input data without learning statistical parameters from the training set.

---

## ⚙️ Mathematical Transformations Covered

This project explores different mathematical approaches to modifying numerical feature distributions.

### 1. Logarithmic Transformation

Formula:

\[
y = \log(1+x)
\]

Implementation:

```python
np.log1p(x)
```

**Purpose:**

- Reduces strong positive skewness.
- Compresses large numerical values.
- Helps reduce the influence of extreme values.
- Commonly useful for features such as `Fare`.

### 2. Square Root Transformation

Formula:

\[
y = \sqrt{x}
\]

Implementation:

```python
np.sqrt(x)
```

**Purpose:**

- Applies moderate compression to larger values.
- Can help reduce positive skewness.
- Useful for non-negative numerical features.

### 3. Reciprocal Transformation

Formula:

\[
y = \frac{1}{x}
\]

Implementation:

```python
1 / x
```

**Purpose:**

- Reverses the magnitude relationship between values.
- Gives smaller values to larger positive inputs.
- Can be useful when the relationship between a feature and target is better represented by an inverse transformation.

**Important:** Reciprocal transformations require special handling of zero values, while logarithmic and square-root transformations also have input-domain restrictions.

### 4. Custom Python Transformations

FunctionTransformer also accepts user-defined functions.

```python
def custom_transform(x):
    return np.log1p(x)

custom_transformer = FunctionTransformer(
    func=custom_transform
)
```

This makes it possible to create reusable transformations based on specific feature-engineering requirements.

---

## 🔄 Project Workflow

The project follows a structured feature-transformation workflow:

1. **Data Loading:** Load the Titanic dataset using Pandas.
2. **Exploratory Data Analysis:** Inspect numerical feature distributions and identify skewness.
3. **Feature Selection:** Select numerical features suitable for mathematical transformations.
4. **Custom Function Creation:** Define mathematical transformations using Python and NumPy.
5. **Transformer Creation:** Wrap the functions using Scikit-learn's `FunctionTransformer`.
6. **Transformation:** Apply the transformations to the selected features.
7. **Distribution Comparison:** Visualize the original and transformed distributions.
8. **Pipeline Compatibility:** Understand how custom transformers can be integrated into preprocessing workflows.

---

## 📊 Before vs. After Transformation

The purpose of applying mathematical transformations is to modify the distribution of numerical features.

For example, a logarithmic transformation can compress the long right tail of a positively skewed feature.

The resulting distribution should be inspected rather than assuming that every transformation makes the data normally distributed.

Useful visualisation techniques include:

- Histograms
- Distribution plots
- Q-Q plots
- Before-and-after distribution comparisons

These visualizations help evaluate whether a particular transformation is appropriate for a feature.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Mathematical transformations |
| Scikit-learn | FunctionTransformer and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Distribution visualization |
| SciPy | Statistical analysis and Q-Q plots |
| Jupyter / Python | Development environment |

---

## 📁 Repository Structure

```text
Function-Transformer-Using-ML/
│
├── Function-Transformer-Using-ML.py
├── Titanic-Dataset.csv
└── README.md
```

The Python script contains the implementation and analysis. The CSV file contains the dataset used in the project.

*Adjust the filenames above if your actual repository uses different names.*

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/Function-Transformer-Using-ML.git

cd Function-Transformer-Using-ML
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy
```

### 4. Run the Python Script

```bash
python Function-Transformer-Using-ML.py
```

If you prefer an interactive environment, you can also open the Python script in an IDE or use Jupyter Notebook to explore the code.

---

## 💡 Key Learnings

Through this project, the following concepts can be understood:

- Why feature transformations are important in machine learning.
- How skewed numerical distributions affect data preprocessing.
- How logarithmic, square-root, and reciprocal transformations work.
- How to create custom transformations using Python functions.
- How Scikit-learn's FunctionTransformer makes custom functions reusable.
- How custom transformers can be incorporated into larger preprocessing workflows.

## ⚠️ Important Considerations

- Not every numerical feature requires transformation.
- Logarithmic and square-root transformations require appropriate input values.
- Reciprocal transformations must handle zero values carefully.
- A transformation does not guarantee a normally distributed feature.
- Transformations should be selected based on the feature distribution and the requirements of the model.
- When using learned preprocessing steps, fit them only on training data to avoid data leakage. Apply the fitted transformations to validation and test data.

## 🔮 Future Improvements

- Compare multiple transformations using skewness statistics.
- Explore Box-Cox and Yeo-Johnson transformations.
- Integrate custom transformations into `ColumnTransformer`.
- Build complete preprocessing workflows using Scikit-learn `Pipeline`.
- Compare model performance before and after feature transformation.

---

## 📚 References

- [Scikit-learn: FunctionTransformer Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html)
- [Scikit-learn: Preprocessing Data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

---

## 👨‍💻 Author

**Mani Ratan**

B.Tech – Computer Science and Engineering (AI & Data Science)

IIIT Senapati, Manipur

- GitHub: https://github.com/mani787060
- Kaggle: https://www.kaggle.com/mani787060
- LinkedIn: https://www.linkedin.com/in/mani-ratan-159963289

---

⭐ If you find this project useful for learning feature engineering and Scikit-learn preprocessing, consider giving the repository a star.
