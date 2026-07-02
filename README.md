

# From-Scratch ML Ensembles & Foundational Algorithms

This repository contains completely from-scratch Python implementations of foundational machine learning algorithms, weak learners, and ensemble methods. Built purely using `NumPy` and `Matplotlib`, this project focuses on the raw mathematical, statistical, and algorithmic mechanics behind dimensionality reduction, boosting, and classification boundaries without relying on high-level machine learning frameworks.

##  Projects Overview

### 1. AdaBoost Classifier (Discrete AdaBoost)
* **Objective:** Binary classification of MNIST handwritten digits `4` and `9`.
* **Dimensionality Reduction:** Custom implementation of **Principal Component Analysis (PCA)**. Centered the training data, computed the covariance matrix, performed eigendecomposition, and projected the 784-pixel vectors into a 5-dimensional space.
* **Weak Learner:** **Decision Stumps** built from scratch. For each of the 5 PCA dimensions, thresholds are sampled from midpoints between sorted unique values to minimize the sum of weighted misclassification errors ($\epsilon_t$).
* **Ensemble Optimization:** Tuned over 300 boosting iterations. Peak generalization achieved an accuracy of **81.1% at iteration 107** before stabilizing, showcasing the algorithm's power to strengthen weak boundaries.

### 2. Gradient Boosting Regressor (Absolute Loss)
* **Objective:** Differentiate MNIST digits `4` and `9` using a negative gradient boosting framework under Absolute Loss.
* **Base Learner:** Vectorized decision stumps configured to maximize split homogeneity by minimizing the **Sum of Squared Residuals (SSR)** in $O(n)$ time per component.
* **Gradient Optimization:** Predictions are updated sequentially by fitting base learners to the negative gradient (the sign of the remaining residues): 
  $$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$
* **Hyperparameter Analysis:** Evaluated ensemble variations across six distinct learning rates ($\eta \in [0.001, 1]$). Determined that a moderate learning rate ($\eta = 0.01$) consistently avoids both underfitting and volatile prediction oscillations, reaching an optimal validation minimum at 115 trees.

### 3. Rosenblatt Perceptron
* **Objective:** Linear classification of synthetic 2D Gaussian distributions.
* **Dataset Generation:** Generated two controlled synthetic configurations with identical means ($\mu_1 = [-3, -3]^T$, $\mu_2 = [3, 3]^T$) but contrasting variances ($\Sigma = I$ for Dataset A; $\Sigma = 3I$ for Dataset B).
* **Convergence Analysis:** Proved classification theorem behaviors through an early stopping training mechanism. Highly separated data (Dataset A) successfully converged in just 2 epochs with 100% accuracy, while overlapping data (Dataset B) demonstrated expected geometric non-separability, remaining in a steady bounded oscillation.

---

##  Performance Visualizations

### AdaBoost Learning Curve
The ensemble progression shows a vertical leap in classification power during the first 25 iterations as the primary PCA spatial components are weighed, stabilizing into a solid plateau. Refer to `sml_a4_q1_fig1.png` for the detailed plot.

### Gradient Boosting Hyperparameter Analysis
Cross-testing learning rates reveals a smooth, clean linear descent under strict learning rates ($\eta = 0.001$) and high instability/overshooting oscillations when $\eta \ge 0.1$. The optimal balance between convergence velocity and stability occurs at $\eta = 0.01$. Refer to `sml_a4_q2_figure.png` to examine the comparative subplots.

### Perceptron Convergence & Boundaries
* **Dataset A (Train/Test):** Explores clear linear boundaries perfectly dividing highly separated distributions.
* **Dataset B (Train/Test):** Visualizes the decision line slicing through highly overlapping variance fields.
* Plots are saved as `decision_boundary_dataset_A_train.png`, `decision_boundary_dataset_A_test.png`, `decision_boundary_dataset_B_train.png`, and `decision_boundary_B_test.png`.

---

##  File Directory

* `2024624_A4_Q1.py` — Preprocessing, custom PCA, and AdaBoost implementation loop.
* `2024624_A4_Q2.py` — SSR-minimizing stumps and Gradient Boosting experiment setup.
* `2024624_A4_Q3.py` — Synthetic data generator and Rosenblatt Perceptron training loop.
* `mnist.npz` — Locally referenced raw MNIST data matrix collection.

---

##  Requirements & Execution

This pipeline runs exclusively on clean mathematical code with minimal standard data science dependencies.

```bash
pip install numpy matplotlib requests
