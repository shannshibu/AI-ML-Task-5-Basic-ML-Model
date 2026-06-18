import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("student_marks.csv")

# Features and Target
X = df[["StudyHours"]]
y = df["Marks"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Marks:")
print(y_test)

print("\nPredicted Marks:")
print(y_pred)

# Evaluate
score = r2_score(y_test, y_pred)
print("\nR2 Score:", score)

# Predict marks for a new student
new_student = pd.DataFrame({"StudyHours": [10]})

predicted_marks = model.predict(new_student)

print("\nPredicted Marks for 10 Study Hours:", predicted_marks[0])