# Student Performance — Regression Models
This project analyzes student performance using different regression algorithms to predict the **Performance Index** based on features such as study hours, previous scores, sleep hours, and extracurricular activities.
---
## 📘 Dataset
(https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)  
---
## Libraries Used
`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
---
## Model Performance
| Model                        | Mean Absolute Error | Mean Squared Error | R² Score |
|-------------------------------|---------------------|--------------------|-----------|
| **Linear Regression**         | 1.6090              | 4.0665             | 0.9890    |
| **SVR (with StandardScaler)** | 1.8401              | 5.6859             | 0.9846    |
| **Decision Tree Regressor**   | 2.3560              | 8.7871             | 0.9762    |
---
## Visualizations
### Correlation Heatmap
![Heatmap](images/heatmap.png)
### Linear Regression — Actual vs Predicted
![Linear Regression](images/linear.png)
### SVR — Residuals vs Predicted
![SVR](images/svr.png)
### Decision Tree Regressor — Top 3 Levels
![Decision Tree](images/tree.png)

---
