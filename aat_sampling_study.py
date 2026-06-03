import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import os

# 1. Load Dataset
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

# Define target variable for continuous metrics
# Torque is highly relevant for predictive maintenance and allows meaningful variance/ANOVA testing.
target_var = 'Torque [Nm]'

# 2. Population Metrics
pop_mean = df[target_var].mean()
pop_std = df[target_var].std(ddof=0)
N = len(df)
n = 200

print(f"\n--- Population Statistics ---")
print(f"Population Size (N): {N}")
print(f"Population Mean ({target_var}): {pop_mean:.4f}")
print(f"Population Std Dev: {pop_std:.4f}\n")

# 3. Sampling Techniques

# A. Simple Random Sampling (SRS)
np.random.seed(42)
srs_sample = df.sample(n=n, random_state=42)

# B. Stratified Sampling
# Stratify by Machine_Type ('Type')
proportions = df['Type'].value_counts(normalize=True)
stratified_sample = pd.DataFrame()
for type_val, prop in proportions.items():
    n_stratum = int(np.round(prop * n))
    stratum_data = df[df['Type'] == type_val]
    stratified_sample = pd.concat([stratified_sample, stratum_data.sample(n=n_stratum, random_state=42)])

# Adjust sample size if rounding caused it to deviate from exactly n=200
if len(stratified_sample) < n:
    diff = n - len(stratified_sample)
    extra = df[~df.index.isin(stratified_sample.index)].sample(n=diff, random_state=42)
    stratified_sample = pd.concat([stratified_sample, extra])
elif len(stratified_sample) > n:
    stratified_sample = stratified_sample.sample(n=n, random_state=42)

# C. Systematic Sampling
k = N // n
start = np.random.randint(0, k)
systematic_sample = df.iloc[start::k].head(n)

# D. Cluster Sampling
# Divide into 100 clusters of 100 each
num_clusters = 100
cluster_size = N // num_clusters
df['Cluster_ID'] = np.repeat(np.arange(num_clusters), cluster_size)
# Randomly select 2 clusters (n=200 total)
selected_clusters = np.random.choice(np.arange(num_clusters), size=2, replace=False)
cluster_sample = df[df['Cluster_ID'].isin(selected_clusters)]

samples = {
    'SRS': srs_sample,
    'Stratified': stratified_sample,
    'Systematic': systematic_sample,
    'Cluster': cluster_sample
}

# 4. Calculate Comparison Metrics
metrics = []
srs_variance = srs_sample[target_var].var(ddof=1)

for name, sample in samples.items():
    sample_mean = sample[target_var].mean()
    sample_var = sample[target_var].var(ddof=1)
    sample_std = sample[target_var].std(ddof=1)
    
    # A. Accuracy
    accuracy = 1 - abs(sample_mean - pop_mean) / pop_mean
    
    # B. Precision & SE
    precision = 1 / sample_var if sample_var != 0 else np.nan
    se = sample_std / np.sqrt(n)
    
    # C. Bias
    bias = sample_mean - pop_mean
    
    # D. Confidence Interval (95%)
    ci_lower = sample_mean - 1.96 * se
    ci_upper = sample_mean + 1.96 * se
    ci_width = ci_upper - ci_lower
    
    # E. Relative Efficiency (compared to SRS)
    rel_efficiency = srs_variance / sample_var if sample_var != 0 else np.nan
    
    metrics.append({
        'Method': name,
        'Sample Mean': sample_mean,
        'Population Mean': pop_mean,
        'Bias': bias,
        'Standard Error': se,
        '95% CI Width': ci_width,
        'Relative Efficiency': rel_efficiency,
        'Accuracy %': accuracy * 100
    })

metrics_df = pd.DataFrame(metrics)
print("--- Comparison Metrics ---")
print(metrics_df.round(4).to_string(index=False))
print("\n")

# 5. Hypothesis Testing
print("--- Hypothesis Testing (One-Way ANOVA) ---")
data_for_anova = [sample[target_var].values for sample in samples.values()]
f_stat, p_value = stats.f_oneway(*data_for_anova)

print(f"Null Hypothesis (H0): There is no significant difference in the population mean estimated by the four sampling techniques.")
print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_value:.4e}")
if p_value < 0.05:
    print("Conclusion: Reject H0. At least one sampling technique differs significantly in its estimate.")
else:
    print("Conclusion: Fail to reject H0. There is no significant difference in the population mean estimated by the four sampling techniques.")
print("\n")

# Post-hoc Tukey's HSD test
print("--- Post-hoc Tukey's HSD Test ---")
combined_data = []
labels = []
for name, sample in samples.items():
    combined_data.extend(sample[target_var].values)
    labels.extend([name] * n)

tukey = pairwise_tukeyhsd(endog=combined_data, groups=labels, alpha=0.05)
print(tukey)

# 6. Graphs
print("\nGenerating graphs...")
sns.set_theme(style="whitegrid")

# Graph 1: Bar chart of Sample Means vs Population Mean
plt.figure(figsize=(10, 6))
ax = sns.barplot(x='Method', y='Sample Mean', data=metrics_df, hue='Method', dodge=False, palette='viridis')
plt.axhline(pop_mean, color='red', linestyle='--', label=f'Population Mean ({pop_mean:.2f})')
plt.title('Sample Means vs Population Mean')
plt.ylim(min(metrics_df['Sample Mean'].min(), pop_mean) * 0.95, 
         max(metrics_df['Sample Mean'].max(), pop_mean) * 1.05)
plt.legend()
plt.tight_layout()
plt.savefig('graph_1_sample_means.png')
plt.close()

# Graph 2: Error bar chart (CI)
plt.figure(figsize=(10, 6))
methods = metrics_df['Method']
means = metrics_df['Sample Mean']
yerr = metrics_df['Standard Error'] * 1.96

plt.errorbar(methods, means, yerr=yerr, fmt='o', capsize=5, capthick=2, ecolor='black', 
             markerfacecolor='blue', markersize=8)
plt.axhline(pop_mean, color='red', linestyle='--', label='Population Mean')
plt.title('95% Confidence Intervals by Sampling Method')
plt.ylabel('Mean Estimate')
plt.legend()
plt.tight_layout()
plt.savefig('graph_2_confidence_intervals.png')
plt.close()

# Graph 3: Box plot of target variable by method
df_combined = pd.DataFrame({'Target': combined_data, 'Method': labels})
plt.figure(figsize=(10, 6))
sns.boxplot(x='Method', y='Target', hue='Method', data=df_combined, palette='Set2')
plt.title(f'Box Plot of {target_var} by Sampling Method')
plt.ylabel(target_var)
plt.tight_layout()
plt.savefig('graph_3_box_plot.png')
plt.close()

# Graph 4: Histogram of each sample
plt.figure(figsize=(12, 8))
for i, (name, sample) in enumerate(samples.items(), 1):
    plt.subplot(2, 2, i)
    sns.histplot(sample[target_var], kde=True, bins=20, color='skyblue')
    plt.axvline(pop_mean, color='red', linestyle='--', label='Pop Mean')
    plt.axvline(sample[target_var].mean(), color='green', linestyle='-', label='Sample Mean')
    plt.title(f'Histogram - {name}')
    plt.xlabel(target_var)
    if i == 1:
        plt.legend()
plt.tight_layout()
plt.savefig('graph_4_histograms.png')
plt.close()

print("Graphs successfully generated and saved as PNG files (graph_1 to graph_4).")
