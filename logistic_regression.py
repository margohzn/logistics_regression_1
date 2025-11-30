import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

data = pd.read_csv("titanic_copy.csv")
print(data.describe())
print(data.info())

data = data[["Survived", "Pclass", "Sex", "Age"]]

#cheacking for empty values - column wise 
print(data.isna().sum())

#converting sex data to numerical form 
data["Sex"] = data["Sex"].map({"female":1, "male":0})

print(data.head())