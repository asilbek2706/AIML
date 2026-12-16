import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

data = pd.read_excel("./data/EM_KMeans_Dataset.xlsx")

print("Original Dataset:")
print(data)

kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)

kmeans_result = kmeans.fit_predict(data)

print("\nK-Means Cluster Results:")
print(kmeans_result)

em = GaussianMixture(n_components=3, random_state=0)

em_result = em.fit_predict(data)

print("\nEM Algorithm Cluster Results:")
print(em_result)

data["K-Means"] = kmeans_result
data["EM"] = em_result

print("\nFinal Comparison:")

print(data)

data.to_excel("Clustering_Results.xlsx", index=False)
print("\nResults saved successfully!")