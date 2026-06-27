# Titanic Survival Prediction using Machine Learning

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Libraries](https://img.shields.io/badge/Libraries-scikit--learn%20%7C%20pandas%20%7C%20seaborn-orange.svg)](https://scikit-learn.org/)

This repository contains a complete, submission-ready Machine Learning project that predicts passenger survival during the Titanic disaster. It uses historical passenger data (such as age, gender, passenger class, and ticket fare) to train and evaluate classification models.

---

## 📌 Problem Statement
On April 15, 1912, during her maiden voyage, the widely considered "unsinkable" RMS Titanic sank after colliding with an iceberg. Unfortunately, there were not enough lifeboats for everyone on board, resulting in the death of 1502 out of 2224 passengers and crew. 

While survival had some element of luck, some groups of people were more likely to survive than others. This project builds predictive models to answer the question: **"What sorts of people were more likely to survive?"** using passenger data.

---

## 📊 Dataset Information
The dataset used in this project is the Titanic `train.csv` containing information about 891 passengers.
* **Source**: Kaggle Titanic Dataset
* **Number of Rows**: 891
* **Number of Columns**: 12
* **Features included**:
  * `PassengerId`: Unique identifier for each passenger.
  * `Survived`: Survival label (0 = No, 1 = Yes).
  * `Pclass`: Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd).
  * `Name`: Passenger name.
  * `Sex`: Passenger gender (male, female).
  * `Age`: Passenger age in years.
  * `SibSp`: Number of siblings / spouses aboard the Titanic.
  * `Parch`: Number of parents / children aboard the Titanic.
  * `Ticket`: Ticket number.
  * `Fare`: Passenger fare.
  * `Cabin`: Cabin number.
  * `Embarked`: Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton).

---

## 🛠️ Technologies Used
The project is built entirely in **Python** using the following stack:
* **Data Manipulation**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
* **Visualizations**: [Seaborn](https://seaborn.pydata.org/), [Matplotlib](https://matplotlib.org/)
* **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/)
* **Serialization**: Pickle
* **Notebook Environment**: Jupyter Notebook / JupyterLab

---

## 🔄 Machine Learning Workflow
The end-to-end process follows a disciplined ML workflow:
1. **Data Loading**: Load and inspect data dimensions, types, missing values, and summary statistics.
2. **Data Preprocessing & Imputation**: Handle missing data, drop non-informative features, and encode categorical labels.
3. **Feature Engineering**: Design meaningful composite features (`FamilySize`).
4. **Exploratory Data Analysis (EDA)**: Generate visualizations to analyze demographics, correlations, and survival rates.
5. **Feature Scaling**: Apply `StandardScaler` to prepare clean inputs for training.
6. **Model Building**: Train Logistic Regression and Random Forest Classifiers.
7. **Model Evaluation**: Compare performance using classification metrics and confusion matrices.
8. **Serialization**: Save the models to disk for future inference.

---

## 📂 Folder Structure
The repository is organized as follows:
```text
Titanic-Survival-Prediction/
├── data/
│   └── train.csv                    # Raw Titanic training dataset
├── notebook/
│   └── Titanic_Survival_Prediction.ipynb  # Interactive Jupyter Notebook
├── model/
│   ├── logistic_regression.pkl      # Serialized Logistic Regression model
│   └── random_forest.pkl            # Serialized Random Forest model
├── results/
│   ├── missing_values.png           # Heatmap of missing values in raw data
│   ├── survival_distribution.png    # Survival count & breakdown by Pclass
│   ├── gender_distribution.png      # Gender distribution & survival breakdown
│   ├── age_distribution.png         # Distribution of Age and Fare
│   ├── correlation_heatmap.png      # Correlation matrix of features
│   ├── pairplot.png                 # Pairwise scatterplots colored by Survived
│   ├── confusion_matrix_lr.png      # Confusion matrix for Logistic Regression
│   ├── confusion_matrix_rf.png      # Confusion matrix for Random Forest
│   ├── feature_importance.png       # Random Forest feature importance chart
│   ├── model_comparison.png         # Performance metrics comparison chart
│   └── metrics.csv                  # CSV storing accuracy, precision, recall, F1
├── requirements.txt                 # List of python packages
├── README.md                        # Documentation
└── .gitignore                       # Git ignore configurations
```

---

## 🚀 Installation & Setup
To run this project locally, follow these steps:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/iAadarshTripathi/Titanic-Survival-Prediction.git
   cd Titanic-Survival-Prediction
   ```

2. **Create a virtual environment (optional but recommended)**:
   ```bash
   python -m venv venv
   ```
   Activate the virtual environment:
   * **On Windows (Command Prompt)**:
     ```cmd
     venv\Scripts\activate
     ```
   * **On Windows (PowerShell)**:
     ```powershell
     venv\Scripts\activate.ps1
     ```
   * **On macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📈 How to Run
You can interact with the project in two ways:

### 1. View the Jupyter Notebook
Open the interactive notebook to walk through the dataset exploration, plots, and models:
```bash
jupyter notebook notebook/Titanic_Survival_Prediction.ipynb
```

### 2. Run the Reproducible Pipeline
Alternatively, you can run the standalone pipeline script which regenerates all figures, metrics, and models:
```bash
python run_pipeline.py
```

---

## 📊 EDA Summary
During the Exploratory Data Analysis phase, several key insights were uncovered:
* **Missing Data**: The `Cabin` column has over 77% missing data (dropped). `Age` has ~20% missing values (imputed using median). `Embarked` has 2 missing values (imputed using mode `'S'`).
* **Gender Factor**: Female passengers had a significantly higher survival rate than male passengers (~74% vs ~18.9%).
* **Social Status (Pclass)**: Passengers in 1st class (Pclass 1) had the highest survival rate, whereas passengers in 3rd class had the lowest.
* **Age & Fare**: Young children had a higher rate of survival. Passengers who paid higher fares also had a higher likelihood of survival.

All visual findings are saved as professional high-resolution figures in the [results/](results/) folder.

---

## ⚙️ Data Preprocessing & Scaling
* **Missing Value Imputation**:
  * `Age`: Filled with the median value of **28.0**.
  * `Embarked`: Filled with the mode value **"S"**.
* **Feature Dropping**: Removed identifier and high-cardinality text columns: `PassengerId`, `Name`, `Ticket`, and `Cabin`.
* **Categorical Encoding**:
  * `Sex`: Mapped `male` to **0**, `female` to **1**.
  * `Embarked`: Mapped ports `C`, `Q`, `S` to **0, 1, 2** respectively.
* **Feature Engineering**: Created `FamilySize` = `SibSp` + `Parch` + 1.
* **Data Splitting**: Split data into **80% Training** (712 passengers) and **20% Testing** (179 passengers) using a random state of **42**.
* **Feature Scaling**: Fitted `StandardScaler` on the training set and transformed both training and test sets to normalize features.

---

## 🤖 Models Used
We built and compared two classification models:
1. **Logistic Regression**: A linear model useful as a robust baseline.
2. **Random Forest Classifier**: A non-parametric ensemble tree-based method capable of capturing non-linear interactions.

Both models were trained using the `scikit-learn` framework.

---

## 📈 Evaluation Metrics & Results

The models were evaluated on the test set using Accuracy, Precision, Recall, and F1 Score. The summary comparison is below:

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 80.45% | 78.26% | 72.97% | 75.52% |
| **Random Forest** | **82.12%** | **78.38%** | **78.38%** | **78.38%** |

### Key Findings
* **Performance**: The Random Forest Classifier outperformed Logistic Regression across almost all metrics, achieving an accuracy of **82.12%** and a very balanced F1-score.
* **Feature Importance**: Based on the Random Forest model, **Sex** (gender) was identified as the most crucial feature for predicting survival, followed by **Fare**, **Age**, and **Pclass**. This strongly aligns with historical records of the Titanic evacuation priorities.

You can inspect the confusion matrices and model comparison graphs directly in the [results/](results/) directory.

---

## 🔮 Future Improvements
* **Advanced Imputation**: Imputing missing age values based on title groupings (e.g. Mr., Mrs., Miss, Master) extracted from passenger names.
* **Hyperparameter Optimization**: Using Grid Search or Random Search to tune parameters like `n_estimators`, `max_depth`, and `min_samples_split` for the Random Forest.
* **Feature Binning**: Discretizing continuous variables like `Age` and `Fare` into categorical bins (e.g. age groups).
* **Alternative Algorithms**: Experimenting with gradient boosting algorithms like XGBoost, LightGBM, or Support Vector Machines (SVM).

---

## 📚 References
* [Kaggle Titanic Disaster Competition](https://www.kaggle.com/c/titanic)
* [Scikit-Learn Documentation](https://scikit-learn.org/stable/)
* [Seaborn Data Visualization](https://seaborn.pydata.org/)
* Titanic historical data archives.

---
Created as a college portfolio project. Suitable for academic submission.
