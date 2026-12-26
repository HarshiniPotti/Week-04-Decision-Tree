"""Regression metrics on a small self-created numeric example."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

actual = np.array([3, -0.5, 2, 7], dtype=float)
predicted = np.array([2.5, 0.0, 2, 8], dtype=float)

print("Small numeric regression example")
print("Actual:   ", actual.tolist())
print("Predicted:", predicted.tolist())
print(f"MAE:  {mean_absolute_error(actual, predicted):.4f}")
print(f"MSE:  {mean_squared_error(actual, predicted):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.4f}")
print(f"R-squared: {r2_score(actual, predicted):.4f}")
print("Observation: MAE is the average absolute prediction error; RMSE penalizes")
print("larger errors more strongly because the errors are squared before averaging.")
