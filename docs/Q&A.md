
---

# 📘 Understanding the Role of GNN in the Price Prediction Pipeline

---

## **Question 1: Why are we actually using a Graph Neural Network (GNN)?**

### 🧠 Your Initial Understanding

You understood that after creating embeddings, k-NN builds connections between them for a similarity search.
Your core question was about the **GNN’s specific role** after this graph is built.

### ✅ **Answer Summary**

The **GNN's primary job is not to create the graph**, but to **improve the features** of each product on the graph.
It acts as an **information spreader** to enforce the idea that:

> “Similar products should have similar prices.”

### 🎯 **Main Goal: Feature Smoothing**

It creates a **new, smarter feature vector** for each product by blending its own features with those of its most similar neighbors.

### 💡 **Benefits**

* **Noise Reduction:** Corrects "noisy" data (like a bad product photo) by averaging its features with neighbors.
* **Signal Amplification:** Enhances subtle but important signals (like a luxury brand name) by combining them with strong signals from similar products.

This helps the final model distinguish between **high-value** and **low-value** items more easily.

---

## **Question 2: What is the use of the SMAPE score during GNN training?**

### 🤔 Your Question

You correctly identified that SMAPE is the final evaluation metric for the project, so you were curious **why it was used during GNN training**, before the LightGBM model.

### ✅ **Answer Summary**

The **SMAPE score** during GNN training is a **temporary “practice score”** used to guide the GNN’s learning.

### ⚙️ **The GNN’s Temporary Task**

To learn how to create the best possible **smoothed features**, the GNN is temporarily trained to **predict the price itself**, using a **temporary price head** layer.

### 📉 **SMAPE as a Guide**

* The GNN + price head model makes price predictions.
* The **SMAPE score** is computed on these predictions.
* If SMAPE decreases, it means the GNN is getting better at creating useful features.
* Training stops early when the SMAPE no longer improves (early stopping).

### 🧩 **Final Step**

After training:

* The temporary **price head** is discarded.
* The trained **GNN** remains as a **feature generator** for the final LightGBM model.

---

## **Question 3: How is the GNN actually training? What’s happening inside with the matrices?**

### 🤔 Your Curiosity

You wanted a clear, beginner-friendly explanation of the matrix multiplication
[
\text{output} = \hat{A} X W
]
that happens inside the GNN layer.

### ✅ **Answer Summary**

We used a simple example with **4 products** (2 cheap, 2 luxury).

#### 🧾 **1. Feature Matrix (X) — "The ID Cards"**

A table where each row is a product’s **initial feature vector** from CLIP.

#### 🌐 **2. Adjacency Matrix (Â) — "The Similarity Map"**

Built using **k-NN**, it defines which products are neighbors and how much influence they have on each other.
It includes **self-loops** so each product also considers its own information.

#### 🧮 **3. Weight Matrix (W) — "The Secret Recipe"**

This is the **only learnable part** of the GNN.
It starts as random numbers and is adjusted during training.

---

### 🔁 **The Two-Step Process**

1. **Feature Transformation:**
   [
   X \times W
   ]
   The product’s initial features are transformed using the learned weights.

2. **Feature Smoothing:**
   [
   \hat{A} \times (XW)
   ]
   The similarity map blends each product’s features with its neighbors.

---

The model then:

* Predicts the price.
* Calculates the error.
* Adjusts **W** to reduce that error.

By repeating this, the GNN learns the best **“recipe” (W)** for combining neighbor information to make features more predictive of price.

---

## **Question 4: Does the GNN create the edges and nodes?**

### 🧠 Your Initial Understanding

> “...the graph neural network will create the edges and nodes...if two products are similar in price and features then...the edge is gonna be created.”

### ⚠️ **Correction & Clarification**

The **GNN does not create the graph**.

* **k-NN** is the **map maker**.
  It creates the **graph structure (nodes and edges)** based only on the **feature similarity** from CLIP.
  It knows nothing about price.

* **GNN** is the **information spreader**.
  It learns from the **existing connections** in the graph to refine the product features.

---

## 🏠 **Final Analogy: The House Appraisal Example**

### Without GNN (Regular Model)

A lone appraiser guesses a house’s price based **only on its own features**
(e.g., 3 bedrooms, 2 baths → $300k).

### With GNN (Context-Aware Model)

1. **k-NN:** Finds similar houses (neighbors).
2. **GNN:** The appraiser “talks to the neighbors” — learns that they are worth around $500k.
3. **Feature Smoothing:** The appraiser updates the estimate to $480k, influenced by similar houses.

This **context-based correction** is exactly what GNNs do — they blend **neighborhood information** to make smarter predictions.

---

### 🧩 In Summary

| Concept      | Role                                                               |
| ------------ | ------------------------------------------------------------------ |
| **k-NN**     | Builds the similarity graph (edges & nodes)                        |
| **GNN**      | Spreads and refines information across the graph                   |
| **SMAPE**    | Temporary loss metric guiding GNN training                         |
| **LightGBM** | Final model using the GNN’s smoothed features for price prediction |

---
