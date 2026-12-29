import argparse

import pandas as pd
from sklearn.cluster import KMeans

parser = argparse.ArgumentParser(description="Cluster patients by resting blood pressure.")
parser.add_argument("path", nargs="?", default="heart.csv", help="path to the heart dataset CSV")
args = parser.parse_args()

df = pd.read_csv(args.path)

X = df[['trestbps']]

model = KMeans(n_clusters=2, random_state=0)

model.fit(X)

print(model.labels_)
