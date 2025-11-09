# Multi Omics simulation pipeline
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# CONFIGURATION

RANDOM_SEED = 42
N_SAMPLES = 100
N_GENES = 5000
TOP_GENES = 50  # Number of top DE genes 

print(f"Transcriptomics Prediction Pipeline Simulation ")
print(f"Samples: {N_SAMPLES}, Genes: {N_GENES}\n")


# 1. SIMULATE DATA
np.random.seed(RANDOM_SEED)

gene_names = [f"Gene_{i:04}" for i in range(N_GENES)]
sample_names = [f"Sample_{i:03}" for i in range(N_SAMPLES)]

# Simulated RNA expression (log-normal distribution to mimic biological spread)
expression_data = np.random.lognormal(mean=2, sigma=1, size=(N_SAMPLES, N_GENES))
expression_df = pd.DataFrame(expression_data, index=sample_names, columns=gene_names)

# metadata (age, stage, drug response)
metadata_df = pd.DataFrame({
    "Drug_Response": np.random.choice([0, 1], size=N_SAMPLES, p=[0.5, 0.5]),
    "Age": np.random.randint(30, 80, size=N_SAMPLES),
    "Tumor_Stage": np.random.choice(["I", "II", "III", "IV"], size=N_SAMPLES)
}, index=sample_names)

# Introduce difference in first 50 genes for responders
responders = metadata_df[metadata_df["Drug_Response"] == 1].index
expression_df.loc[responders, gene_names[:50]] *= 1.5

print(f"1. Data simulated successfully.")
print(f"   Expression shape: {expression_df.shape}")
print(f"   Metadata shape:   {metadata_df.shape}\n")

# 2. DIFFERENTIAL EXPRESSION ANALYSIS

print("2. Performing Differential Expression (DE) Analysis...")

group0 = expression_df.loc[metadata_df["Drug_Response"] == 0]
group1 = expression_df.loc[metadata_df["Drug_Response"] == 1]

p_values = []
for gene in gene_names:
    exp0 = group0[gene]
    exp1 = group1[gene]
    # Welch’s t-test for unequal variances
    t_stat, p_val = stats.ttest_ind(exp0, exp1, equal_var=False)
    p_values.append(p_val)

de_results = pd.DataFrame({"Gene": gene_names, "P_Value": p_values})
de_results = de_results.sort_values(by="P_Value")

# Select top features
selected_genes = de_results.head(TOP_GENES)["Gene"].tolist()
print(f"   Top 5 DE Genes: {selected_genes[:5]}\n")


# 3. MACHINE LEARNING: Logistic Regression

print("3. Training Logistic Regression Model...")

X = expression_df[selected_genes]
y = metadata_df["Drug_Response"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_SEED, stratify=y
)

model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"   Test Accuracy: {acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))


print("\n  Pipeline Complete ")
