# Graph-Powered Price Prediction: A Multi-Modal Approach with CLIP, GNNs, and LightGBM

**Project Tagline:** *Leveraging multi-modal (image + text) embeddings and graph neural networks to accurately predict e-commerce product prices.*

<!-- ---

## 📖 Table of Contents

1. [Project Overview](#-project-overview)
2. [The Dataset](#-the-dataset)
3. [Architecture Diagram](#-architecture-diagram)
4. [Methodology: A 3-Stage Pipeline](#-methodology-a-3-stage-pipeline)
5. [Model Architectures & Comparison](#-model-architectures--comparison)
6. [Results & Visualizations](#-results--visualizations)
7. [Final Model Output Analysis](#-final-model-output-analysis)
8. [Project Structure](#-project-structure)
9. [Installation & Setup](#-installation--setup)
10. [Usage Instructions](#-usage-instructions)
11. [Future Work & Improvements](#-future-work--improvements)
12. [License & Acknowledgements](#-license--acknowledgements)

--- -->

## 🎯 Project Overview

Predicting product prices in e-commerce involves understanding *multi-modal* signals — both **visual** (product images) and **textual** (product descriptions) data — and the *relationships* among products. This project integrates **CLIP embeddings**, **Graph Neural Networks (GNNs)**, and **LightGBM** in a 3-stage hybrid pipeline to simulate this human-like reasoning process.





## 🧠 Architecture Diagram



 ![Architecture Diagram](./docs/arc_dig.png)


---

## 📊 The Dataset

This project utilizes product data (images + text) inspired by the **Amazon ML Challenge 2025**. Each product contains textual descriptions, images, and price information.

**Dataset Overview:**

* **Train Samples:** ~75,000
* **Test Samples:** ~75,000
* **Key Columns:** `catalog_content`, `image_filepath`, `price`

**Preprocessing Highlights:**

* Missing text filled with empty strings.
* Log transformation (`np.log1p`) applied to prices to stabilize model training.

---

## 🚀 Methodology: A 3-Stage Pipeline

### **Stage 1 – Feature Extraction (CLIP)**

Converts raw text and images into high-dimensional feature embeddings using OpenAI’s CLIP (`openai/clip-vit-large-patch14-336`).

**Output:** `train_clip_embeddings.npz`, `test_clip_embeddings.npz`

### **Stage 2 – Graph Feature Smoothing (GNN)**

Constructs a product similarity graph and learns contextual embeddings using a 2-layer GCN.

**Output:** `smoothed_features_train.npy`, `smoothed_features_test.npy`

### **Stage 3 – Price Prediction (LightGBM)**

Combines raw CLIP features (1536-d) with GNN-smoothed contextual features (256-d) and trains a LightGBM model for final price prediction.

**Output:** `submission_gnn_lightgbm_log_optimized.csv`

---

## 🔬 Model Architectures & Comparison

| Stage | Model             | Key Parameters                      | Output Dim | Metric (SMAPE) |
| :---- | :---------------- | :---------------------------------- | :--------- | :------------- |
| 1     | CLIP (Pretrained) | N/A                                 | 1536       | -              |
| 2     | 2-Layer GCN       | `hidden=256, lr=3e-4, epochs=50`    | 256        | ~80%           |
| 3     | LightGBM          | `num_leaves=127, depth=10, lr=0.03` | -          | **53.34%**     |

The final model’s improvement stems from **hybridizing modality-specific details** (from CLIP) with **market context** (from GNN).

---

## 📈 Results & Visualizations

### 🧩 LightGBM Model Performance
![LightGBM Model Performance](./docs/gbm.png)

The following visualizations demonstrate the performance of the **LightGBM regression model** on the test data.  
They provide insights into how well the model predicts actual prices and the distribution of residual errors.

- **Left Graph:** *Actual vs. Predicted Prices (Out-of-Fold)* — evaluates how close predictions are to true values.  
- **Right Graph:** *Residuals vs. Predicted Prices* — checks for random error patterns indicating unbiased predictions.

🖼️ **Attached Graphs:**  
*Actual vs. Predicted Prices (Out-of-Fold)* and *Residuals vs. Predicted Prices*

---

### 🧠 KNN + Graph Neural Network Model Analysis
![KNN + Graph Neural Network Model Analysis](./docs/knn-gnn.png)

The following visualizations are derived from the **KNN-based Graph Neural Network model**, showing how model loss and SMAPE evolve across epochs.

- **Left Graph:** *Analysis of Model Loss* — monitors convergence and detects overfitting/underfitting trends.  
- **Right Graph:** *Analysis of Model SMAPE* — visualizes relative prediction accuracy improvement over training iterations.

🖼️ **Attached Graphs:**  
*Analysis of Model Loss* and *Analysis of Model SMAPE*

---


## 🧐 Final Model Output Analysis

**Best Predictions (Low Error)** and **Worst Predictions (High Error)** analysis show that while the model performs consistently across mid-range prices, extreme low/high prices cause large percentage errors — a known challenge in SMAPE evaluation.

---

<table>
<tr>
<td width="48%">

<h3>✅ Best 10 Predictions (Lowest Percentage Error)</h3>

<table>
<tr><th>sample_id</th><th>actual_price</th><th>predicted_price</th><th>percentage_error</th></tr>
<tr><td>25037</td><td>49.875</td><td>49.8749</td><td>0.00007</td></tr>
<tr><td>110625</td><td>118.500</td><td>118.5000</td><td>0.00046</td></tr>
<tr><td>671758</td><td>816.380</td><td>816.3801</td><td>0.00101</td></tr>
<tr><td>625687</td><td>14.980</td><td>14.9797</td><td>0.00143</td></tr>
<tr><td>707921</td><td>14.990</td><td>14.9891</td><td>0.00568</td></tr>
<tr><td>28542</td><td>23.500</td><td>23.5021</td><td>0.00906</td></tr>
<tr><td>341611</td><td>19.800</td><td>19.7981</td><td>0.00926</td></tr>
<tr><td>383141</td><td>13.990</td><td>13.9916</td><td>0.01162</td></tr>
<tr><td>58317</td><td>17.990</td><td>17.9878</td><td>0.01198</td></tr>
<tr><td>53707</td><td>14.900</td><td>14.9018</td><td>0.01216</td></tr>
</table>

</td>
<td width="4%"></td>
<td width="48%">

<h3>❌ Worst 10 Predictions (Highest Percentage Error)</h3>

<table>
<tr><th>sample_id</th><th>actual_price</th><th>predicted_price</th><th>percentage_error</th></tr>
<tr><td>615510</td><td>10.130</td><td>19.3136</td><td>47.56</td></tr>
<tr><td>120630</td><td>10.130</td><td>10.3161</td><td>35.51</td></tr>
<tr><td>212340</td><td>0.536</td><td>27.5857</td><td>42.78</td></tr>
<tr><td>462080</td><td>0.390</td><td>14.6974</td><td>68.57</td></tr>
<tr><td>275948</td><td>0.550</td><td>20.1325</td><td>60.46</td></tr>
<tr><td>733210</td><td>0.370</td><td>13.2400</td><td>78.39</td></tr>
<tr><td>205600</td><td>0.655</td><td>17.9194</td><td>63.58</td></tr>
<tr><td>222961</td><td>1.000</td><td>24.7401</td><td>74.01</td></tr>
<tr><td>619750</td><td>0.890</td><td>21.9733</td><td>68.91</td></tr>
<tr><td>567900</td><td>0.530</td><td>12.8954</td><td>33.11</td></tr>
</table>

</td>
</tr>
</table>

---

> 🧩 *These tables summarize the model’s prediction quality — the left column highlights consistent low-error cases, while the right column displays challenging high-error predictions to guide model tuning.*


## 📂 Project Structure *(Work in Progress)*

> ⚠️ Since the pipeline is ongoing, this structure will evolve.

```
project_root/
├── docs/
├── data/                        # Raw + processed datasets
├── notebooks/                   # Model notebooks (Stage 1–3)
├── features/                    # Saved embeddings/features
├── models/                      # Trained weights
├── submission/                  # Final outputs
└── README.md
```

<!-- ---

## 💻 Installation & Setup *(To be added once finalized)*

> 🚧 Placeholder for setup commands and dependency list.

---

## 🚀 Usage Instructions *(Pending Finalization)*

Step-by-step guide for running the pipeline will be added once all stages are tested end-to-end.

---

## 💡 Future Work & Improvements

* **Hyperparameter Optimization:** Use Optuna/Ray Tune for automated tuning.
* **Advanced GNNs:** Try GraphSAGE or GAT for deeper contextual understanding.
* **Feature Enrichment:** Extract structured entities (brand, quantity, etc.) from text.
* **Model Ensembling:** Combine LightGBM with CatBoost/XGBoost.

--- -->

## 📜 Acknowledgements
 
* **Acknowledgements:**

  * [OpenAI CLIP](https://openai.com/) for feature extraction
  * [LightGBM](https://lightgbm.readthedocs.io/) for efficient boosting
  * [Amazon ML Challenge 2025](https://www.kaggle.com/competitions/amazon-ml-challenge-2024) dataset inspiration

---

> ✨ *This README will be periodically updated as the project evolves into a fully reproducible multi-modal graph learning pipeline.*
