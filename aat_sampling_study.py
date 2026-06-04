import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. LOAD DATASET (AI4I 2020 Dataset)
# ==========================================
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
print(f"Downloading dataset from {url}...")
try:
    df = pd.read_csv(url)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Creating a synthetic dataset for demonstration purposes...")
    # fallback to synthetic data
    np.random.seed(42)
    N_total = 10000
    df = pd.DataFrame({
        'UDI': np.arange(1, N_total + 1),
        'Product ID': ['M' + str(i) for i in range(1, N_total + 1)],
        'Type': np.random.choice(['L', 'M', 'H'], size=N_total, p=[0.6, 0.3, 0.1]),
        'Air temperature [K]': np.random.normal(300, 2, N_total),
        'Process temperature [K]': np.random.normal(310, 1.5, N_total),
        'Rotational speed [rpm]': np.random.normal(1500, 50, N_total),
        'Torque [Nm]': np.random.normal(40, 10, N_total),
        'Tool wear [min]': np.random.uniform(0, 200, N_total),
        'Machine failure': np.random.choice([0, 1], size=N_total, p=[0.96, 0.04])
    })

# Define Target column
target_col = 'Machine failure'

# Clean and prepare DataFrame
clean_df = df.copy()

# Drop non-predictive ID columns
if 'UDI' in clean_df.columns:
    clean_df = clean_df.drop(columns=['UDI'])
if 'Product ID' in clean_df.columns:
    clean_df = clean_df.drop(columns=['Product ID'])

# One-hot encode the categorical 'Type' column if it exists
if 'Type' in clean_df.columns:
    clean_df = pd.get_dummies(clean_df, columns=['Type'], drop_first=True)

# Define Features (X) and Target (y)
features = [col for col in clean_df.columns if col != target_col]
X = clean_df[features]
y = clean_df[target_col]

# Hold out a fixed 30% Evaluation Set to test all sampling methods fairly
train_data, test_data = train_test_split(clean_df, test_size=0.3, random_state=42, stratify=clean_df[target_col])

X_test = test_data[features]
y_test = test_data[target_col]

# Target sample size from the training pool
sample_size = 200

# ==========================================
# 2. APPLY SAMPLING TECHNIQUES
# ==========================================

# Method A: Simple Random Sampling
random_sample = train_data.sample(n=sample_size, random_state=42)

# Method B: Stratified Sampling (Based on 'Target' column)
stratified_sample = train_data.groupby(target_col, group_keys=False).apply(
    lambda x: x.sample(int(sample_size * len(x) / len(train_data)), random_state=42)
)

# Adjust sample size if rounding caused it to deviate from exactly sample_size
if len(stratified_sample) < sample_size:
    diff = sample_size - len(stratified_sample)
    extra = train_data[~train_data.index.isin(stratified_sample.index)].sample(n=diff, random_state=42)
    stratified_sample = pd.concat([stratified_sample, extra])
elif len(stratified_sample) > sample_size:
    stratified_sample = stratified_sample.sample(n=sample_size, random_state=42)

# Method C: Systematic Sampling
def systematic_sampling(df_in, num_samples):
    step = len(df_in) // num_samples
    indexes = np.arange(0, len(df_in), step=step)[:num_samples]
    return df_in.iloc[indexes]

systematic_sample = systematic_sampling(train_data, sample_size)

# Method D: Cluster Sampling
# We divide the training data into clusters and select some clusters.
c_size = 100
train_data_cluster = train_data.copy()
train_data_cluster['Cluster_ID'] = (np.arange(len(train_data)) // c_size)

# Randomly select enough clusters to reach sample_size
num_clusters_to_select = max(1, sample_size // c_size)
selected_clusters = np.random.choice(train_data_cluster['Cluster_ID'].unique(), size=num_clusters_to_select, replace=False)
cluster_sample = train_data_cluster[train_data_cluster['Cluster_ID'].isin(selected_clusters)].copy()

# Adjust exact size
if len(cluster_sample) < sample_size:
    diff = sample_size - len(cluster_sample)
    extra_clusters = train_data_cluster[~train_data_cluster['Cluster_ID'].isin(selected_clusters)]
    extra = extra_clusters.sample(n=diff, random_state=42)
    cluster_sample = pd.concat([cluster_sample, extra])
elif len(cluster_sample) > sample_size:
    cluster_sample = cluster_sample.sample(n=sample_size, random_state=42)
cluster_sample = cluster_sample.drop(columns=['Cluster_ID'])

# ==========================================
# 3. TRAIN AND EVALUATE LOGISTIC REGRESSION
# ==========================================
samples_dict = {
    'Simple Random': random_sample,
    'Stratified': stratified_sample,
    'Systematic': systematic_sample,
    'Cluster': cluster_sample
}

results = []

# Use Standard Scaler as AI4I features (e.g., Rotational speed vs temperature) have very different scales
scaler = StandardScaler()
X_test_scaled = scaler.fit_transform(X_test)

for name, sample in samples_dict.items():
    X_train_sample = sample[features]
    y_train_sample = sample[target_col]

    # Scale the training sample
    X_train_scaled = scaler.transform(X_train_sample)

    # Train model (max_iter optimized for feature scaling convergence)
    model = LogisticRegression(max_iter=10000, random_state=42)
    model.fit(X_train_scaled, y_train_sample)

    # Predict on the constant test set
    y_pred = model.predict(X_test_scaled)

    # Calculate metrics (using macro average to support multi-class/binary)
    results.append({
        'Sampling Method': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'Recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'F1-score': f1_score(y_test, y_pred, average='macro', zero_division=0)
    })

# Convert performance matrix to DataFrame
results_df = pd.DataFrame(results)
print("\n=== PERFORMANCE COMPARISON MATRIX (AI4I DATASET) ===")
print(results_df.to_string(index=False))

# ==========================================
# 4. VISUALIZATION (BAR CHART)
# ==========================================
melted_df = pd.melt(results_df, id_vars='Sampling Method', var_name='Metric', value_name='Value')

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

ax = sns.barplot(x='Metric', y='Value', hue='Sampling Method', data=melted_df, palette='Set2')

plt.title('Performance Metric Comparison Across Sampling Techniques (AI4I Dataset)', fontsize=14, fontweight='bold')
plt.xlabel('Evaluation Metrics', fontsize=12)
plt.ylabel('Score (0.0 - 1.0)', fontsize=12)
plt.ylim(0, 1.1)
plt.legend(title='Sampling Technique', loc='lower right')

# Add values on top of the bars
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f"{p.get_height():.2f}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center',
                    xytext=(0, 8),
                    textcoords='offset points', fontsize=9)

plt.tight_layout()
plt.savefig('performance_comparison_ai4i.png')
print("\nGraph successfully generated and saved as 'performance_comparison_ai4i.png'.")
plt.show()
