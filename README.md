# Task 5: Decision Trees and Random Forests - Heart Disease Prediction

## Objective
Learn tree-based models by predicting whether a patient has heart disease using a Decision Tree and a Random Forest.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Graphviz (`.dot` export), Jupyter Notebook (VS Code)

## Dataset
`heart.csv` - Heart Disease dataset from Kaggle with 14 columns (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target).

Target to predict: `target` (1 = heart disease, 0 = no heart disease)

## What I Did
1. Loaded the dataset and checked missing values and duplicate rows.
2. Removed the duplicate rows so the same patient does not appear in both training and testing data.
3. Split the data into 80% training and 20% testing sets.
4. Trained a Decision Tree Classifier.
5. Visualized the tree using `plot_tree` and exported it as `tree.dot` for Graphviz.
6. Analyzed overfitting by checking accuracy at different tree depths and controlled it by choosing the best `max_depth` using cross-validation.
7. Trained a Random Forest (100 trees) and compared it with the decision trees.
8. Found the most important features using the Random Forest feature importance.
9. Evaluated all models using 5-fold cross-validation.

## Key Findings
- The dataset had many duplicate rows (723 of 1025). They were removed, otherwise the test accuracy would look unrealistically high.
- A full-depth decision tree gets almost 100% training accuracy but a lower testing accuracy. This is **overfitting**.
- Limiting the depth of the tree reduces overfitting, and the best depth was chosen using cross-validation.
- Random Forest combines many trees, so it is usually more accurate and more stable than a single decision tree.
- Cross-validation gives a more reliable accuracy than a single train-test split, especially for a small dataset.
- The feature importance chart shows which medical measurements the Random Forest relied on most.

(See the notebook output for the exact accuracy scores and feature importances.)

## Files
- `decision_trees_random_forests.ipynb` - notebook with all the code
- `heart.csv` - dataset
- `tree.dot` - Graphviz file of the decision tree (created when the notebook runs)
- `interview_answers.md` - answers to the interview questions

## How to Run
Install the libraries with:
```
python -m pip install pandas numpy matplotlib scikit-learn jupyter ipykernel
```
Open `decision_trees_random_forests.ipynb` in VS Code and click **Run All**.
