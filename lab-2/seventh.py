import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = pd.read_excel("./data/heart_disease_20.xlsx")

data["target"] = (data["target"] > 0).astype(int)

bins = {
    "age": [0, 40, 55, 120],
    "trestbps": [0, 120, 140, 300],
    "chol": [0, 200, 240, 700],
    "thalach": [0, 120, 160, 250],
    "oldpeak": [-1, 1, 2, 10]
}

for col, edges in bins.items():
    data[col] = pd.cut(
        data[col], bins=edges, labels=False,
        include_lowest=True
    )
data = data.astype(int)

train, test = train_test_split(
    data, test_size=0.25,
    random_state=42, stratify=data["target"]
)

features = [c for c in data.columns if c != "target"]
edges = [("target", col) for col in features]
model = DiscreteBayesianNetwork(edges)

estimator = BayesianEstimator(model, train)
cpds = []
for node in model.nodes():
    cpd = estimator.estimate_cpd(
        node,
        prior_type="BDeu",
        equivalent_sample_size=10
    )
    cpds.append(cpd)
model.add_cpds(*cpds)

infer = VariableElimination(model)
predictions = []
for _, patient in test.iterrows():
    evidence = patient.drop("target").to_dict()
    result = infer.query(
        variables=["target"],
        evidence=evidence,
        show_progress=False
    )
    predictions.append(
        1 if result.values[1] >= 0.5 else 0
    )

accuracy = accuracy_score(
    test["target"], predictions
)

print("Bayesian Network:", model.edges())
print("Actual Values:", test["target"].tolist())
print("Predicted Values:", predictions)
print("Accuracy:", round(accuracy * 100, 2), "%")

patient = {
    "age": 2, "sex": 1, "cp": 0,
    "trestbps": 1, "chol": 1, "fbs": 0,
    "restecg": 1, "thalach": 1, "exang": 1,
    "oldpeak": 2, "slope": 1, "ca": 1,
    "thal": 2
}

result = infer.query(
    variables=["target"],
    evidence=patient,
    show_progress=False
)

print("\nHeart Disease Probability:",
      round(result.values[1] * 100, 2), "%")
print("Diagnosis:",
      "Heart Disease" if result.values[1] >= 0.5
      else "No Heart Disease")


