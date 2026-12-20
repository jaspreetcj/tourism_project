import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

RAW_PATH = "tourism_project/data/tourism.csv"

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# 1) Clean Gender column: Map 'Fe Male' or 'Fe male' to 'Female'
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].replace({'Fe male': 'Female', 'Fe Male': 'Female'})

# 2) Clean MaritalStatus column: Merge 'Unmarried' with 'Single'
if 'MaritalStatus' in df.columns:
    df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')

# 3) Feature Engineering
# Family Size
if 'NumberOfPersonVisiting' in df.columns and 'NumberOfChildrenVisiting' in df.columns:
    # Impute missing values with 0 temporarily for calculation if any exist
    num_person = df['NumberOfPersonVisiting'].fillna(0)
    num_children = df['NumberOfChildrenVisiting'].fillna(0)
    df['FamilySize'] = num_person + num_children

# Income Per Person
if 'MonthlyIncome' in df.columns and 'FamilySize' in df.columns:
    df['IncomePerPerson'] = df['MonthlyIncome'] / (df['FamilySize'] + 1)

# Interaction Density
if 'NumberOfFollowups' in df.columns and 'DurationOfPitch' in df.columns:
    num_followups = df['NumberOfFollowups'].fillna(0)
    duration_pitch = df['DurationOfPitch'].fillna(0)
    df['InteractionDensity'] = num_followups / (duration_pitch + 1)

# Drop CustomerID as it is a unique identifier
if 'CustomerID' in df.columns:
    df.drop(columns=["CustomerID"], inplace=True)

# Split features and target
if 'ProdTaken' in df.columns:
    X = df.drop(columns=['ProdTaken'])
    y = df['ProdTaken']
else:
    raise KeyError("Target column 'ProdTaken' not found in dataset")

# stratify=y keeps the target ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save the processed splits
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared with cleansing and feature engineering: train/test splits written.")
print("Unique values in Gender:", df['Gender'].unique() if 'Gender' in df.columns else 'N/A')
print("Unique values in MaritalStatus:", df['MaritalStatus'].unique() if 'MaritalStatus' in df.columns else 'N/A')
print("New Columns added:", [col for col in ['FamilySize', 'IncomePerPerson', 'InteractionDensity'] if col in df.columns])
