# -----------------------------------------
# IMPORT LIBRARIES
# -----------------------------------------
import pandas as pd
import numpy as np
import math
from collections import Counter
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# -----------------------------------------
# SAMPLE REALISTIC DOMAIN DATA
# 0 = Benign, 1 = DGA
# -----------------------------------------
data = {
    "domain": [
        "google.com", "facebook.com", "amazon.com", "wikipedia.org",
        "ajdkslwq.biz", "xj39slkqwe.info", "zmxncbvqw.net", "qweoiuaskdj.com",
        "microsoft.com", "apple.com", "ytrqwplkzxc.org", "abcdxyzpql.net"
    ],
    "label": [0,0,0,0,1,1,1,1,0,0,1,1]
}

df = pd.DataFrame(data)

# -----------------------------------------
# FEATURE EXTRACTION FUNCTION
# -----------------------------------------
def extract_features(domain):
    domain = domain.split('.')[0]
    length = len(domain)
    entropy = -sum(
        (domain.count(c) / length) * math.log2(domain.count(c) / length)
        for c in set(domain)
    )
    digits = sum(c.isdigit() for c in domain)
    vowels = sum(c in 'aeiou' for c in domain.lower())
    consonants = length - vowels

    return [length, entropy, digits, vowels, consonants]

# Extract features
features = df["domain"].apply(extract_features)
X = np.array(features.tolist())
y = df["label"]

# -----------------------------------------
# DATA SCALING
# -----------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------------
# TRAIN-TEST SPLIT
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# -----------------------------------------
# LEVEL 1: RANDOM FOREST CLASSIFIER
# -----------------------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred) * 100

# -----------------------------------------
# LEVEL 2: DEEP LEARNING MODEL (DNN)
# -----------------------------------------
dnn = MLPClassifier(hidden_layer_sizes=(64, 32),
                    activation='relu',
                    max_iter=1000,
                    random_state=42)

dnn.fit(X_train, y_train)
dnn_pred = dnn.predict(X_test)
dnn_accuracy = accuracy_score(y_test, dnn_pred) * 100

# -----------------------------------------
# CLUSTERING (KMEANS)
# -----------------------------------------
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# -----------------------------------------
# OUTPUT RESULTS
# -----------------------------------------
print("===== MODEL PERFORMANCE =====")
print(f"Random Forest Accuracy : {rf_accuracy:.2f}%")
print(f"Deep Learning (DNN) Accuracy : {dnn_accuracy:.2f}%")

print("\n===== SAMPLE PREDICTIONS =====")
for domain, pred in zip(df["domain"], dnn.predict(X_scaled)):
    result = "DGA" if pred == 1 else "Benign"
    print(f"{domain:25s} --> {result}")

# -----------------------------------------
# GRAPH 1: ACCURACY COMPARISON
# -----------------------------------------
models = ["Random Forest", "Deep Learning (DNN)"]
accuracies = [rf_accuracy, dnn_accuracy]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xlabel("Model")
plt.show()

# -----------------------------------------
# GRAPH 2: CLUSTER VISUALIZATION
# -----------------------------------------
plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters)
plt.title("Domain Name Clustering (KMeans)")
plt.xlabel("Feature 1 (Scaled Length)")
plt.ylabel("Feature 2 (Scaled Entropy)")
plt.show()