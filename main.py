import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree

df = pd.read_csv("student_performance.csv")

print(df.head())
df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes":1,"No":0})
df.corr()
sns.heatmap(df.corr(numeric_only = True),annot = True)
plt.show()

X = df.drop("Performance Index",axis = 1)
y = df["Performance Index"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

linear = LinearRegression()
linear.fit(X_train,y_train)
y_pred = linear.predict(X_test)

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
score = r2_score(y_test,y_pred)
print("Linear Regression — Scores")
print("Mean absolute error: ",mae)
print("Mean squared error: ",mse)
print("R2 score: ",score)
print("\n")

mn, mx = np.min(y_test), np.max(y_test)
plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred)
plt.plot([mn, mx], [mn, mx],color="red")
plt.xlabel("Actual Performance")
plt.ylabel("Predicted Performance")
plt.title("Linear Regression")
plt.show()

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svr = SVR()
svr.fit(X_train_scaled,y_train)
y_pred = svr.predict(X_test_scaled)
mae_svr = mean_absolute_error(y_test, y_pred)
mse_svr = mean_squared_error(y_test, y_pred)
score_svr = r2_score(y_test, y_pred)
print("SVR (with StandardScaler) — Scores")
print("Mean absolute error: ",mae_svr)
print("Mean squared error: ",mse_svr)
print("R2 score: ",score_svr)
print("\n")

residuals = y_test - y_pred

plt.figure(figsize=(7,5))
plt.scatter(y_pred, residuals)
plt.xlabel("Predicted Performance (SVR)")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("SVR — Residuals vs Predicted")
plt.tight_layout()
plt.show()

tree_model = DecisionTreeRegressor(criterion = "squared_error",random_state = 42)
tree_model.fit(X_train,y_train)
y_pred_tree = tree_model.predict(X_test)

mae_tree = mean_absolute_error(y_test, y_pred_tree)
mse_tree = mean_squared_error(y_test, y_pred_tree)
score_tree = r2_score(y_test, y_pred_tree)
print("Decision Tree Regressor — Scores")
print("Mean absolute error: ", mae_tree)
print("Mean squared error: ", mse_tree)
print("R2 score: ", score_tree)

plt.figure(figsize=(16, 8))
plot_tree(tree_model,feature_names=X.columns,max_depth=3,fontsize=10)
plt.title("Decision Tree Regressor")
plt.tight_layout()
plt.show()
