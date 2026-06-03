# AAT Sampling Study — SDG 9 Predictive Maintenance

A Python implementation comparing **4 statistical sampling techniques** on the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI ML Repository), aligned with **UN SDG 9 (Industry, Innovation & Infrastructure)**.

## 📊 Sampling Techniques Compared
| Technique | Description |
|---|---|
| **Simple Random Sampling (SRS)** | `df.sample(n=200, random_state=42)` |
| **Stratified Sampling** | Proportional sampling by Machine Type (L/M/H) |
| **Systematic Sampling** | Every k=50th record |
| **Cluster Sampling** | 2 random clusters of 100 records each |

## 📈 Metrics Calculated
- Bias, Standard Error, 95% Confidence Interval
- Accuracy %, Relative Efficiency (vs SRS)
- One-Way ANOVA + Tukey's HSD Post-hoc Test

## 🚀 How to Run

### Option 1: System Python (after apt install)
```bash
sudo apt install -y python3-pandas python3-numpy python3-matplotlib python3-seaborn python3-scipy python3-statsmodels
python3 aat_sampling_study.py
```

### Option 2: Using `uv` (no install needed)
```bash
uv run --with pandas --with numpy --with matplotlib --with seaborn --with scipy --with statsmodels aat_sampling_study.py
```

## 📁 Outputs
- `graph_1_sample_means.png` — Bar chart: Sample Means vs Population Mean
- `graph_2_confidence_intervals.png` — Error bar chart: 95% CIs per method
- `graph_3_box_plot.png` — Box plot: Torque distribution by method
- `graph_4_histograms.png` — Histograms: Sample distribution per method

## 🔗 SDG 9 Connection
Efficient sampling in industrial datasets supports **SDG 9 targets 9.4** (upgrading infrastructure) and **9.b** (domestic technology development) by reducing the cost of quality monitoring and enabling AI-driven predictive maintenance.

## 📚 References
- Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI ML Repository.
- Cochran, W.G. (1977). *Sampling Techniques* (3rd ed.). Wiley.
- Montgomery, D.C. (2019). *Statistical Quality Control*. Wiley.
