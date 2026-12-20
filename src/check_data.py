import glob
import pandas as pd

data_path = glob.glob("data/raw/**/data.csv", recursive=True)[0]
labels_path = glob.glob("data/raw/**/labels.csv", recursive=True)[0]
X = pd.read_csv(data_path, index_col=0)
y = pd.read_csv(labels_path, index_col=0)
print(X.shape)
print(y.iloc[:, 0].value_counts())
