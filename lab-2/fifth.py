import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

data = pd.read_csv("./data/student_data.csv")

print("Dataset Loaded:")
print(data)

X = data.iloc[:, :-1]
y = data.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("\nActual Labels: ", list(y_test))
print("Predicted Labels: ", list(predictions))
print("\nAccuracy: {:.2f}%".format(accuracy * 100))

extra_test = pd.DataFrame({
    "StudyHours": [3, 8, 10],
    "Attendance": [55, 85, 95],
    "AssignmentsCompleted": [3, 7, 9]
})

extra_predictions = model.predict(extra_test)
print("\nAdditional Test Data:")
print(extra_test)

print("\nPredicted Results:", list(extra_predictions))
