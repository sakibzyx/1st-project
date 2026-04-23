import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Step 1: Create dataset
data = {
    "hours_studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "exam_marks": [35, 40, 50, 55, 60, 68, 75, 80, 85, 90]
}
df = pd.DataFrame(data)

# Step 2: Show dataset
print("Dataset:")
print(df)

# Step 3: Visualize data
plt.scatter(df["hours_studied"], df["exam_marks"])
plt.xlabel("Hours Studied")
plt.ylabel("Exam Marks")
plt.title("Study Hours vs Exam Marks")
#plt.show()

# Step 4: Define features and target
X = df[["hours_studied"]]
y = df["exam_marks"]

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=45
)

print("\nTraining data:")
print(X_train)
print("\nTest data:")
print(X_test)

# Step 6: Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Prediction on test data
y_pred = model.predict(X_test)

print("\nActual marks:", list(y_test))
print("Predicted marks:", list(y_pred))

# Step 8: Evaluate model
mse = mean_squared_error(y_test, y_pred)
print("\nMean Squared Error:", mse)

# Step 9: Predict for new value
new_hours = [[6]]
predicted_mark = model.predict(new_hours)
print(f"\nIf a student studies 20 hours, predicted marks: {predicted_mark[0]:.2f}")

# Step 10: Plot regression line
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), color='green', label="Regression Line") # Line color red added for clarity
plt.xlabel("Hours Studied")
plt.ylabel("Exam Marks")
plt.title("Linear Regression")
plt.legend()
plt.show()