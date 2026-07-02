import numpy as np
import requests
from io import BytesIO
import matplotlib.pyplot as plt

def load_mnist_binary(url):
    # Fetch and load .npz file
    response = requests.get(url)
    data = np.load(BytesIO(response.content))
    return data['x_train'], data['y_train'], data['x_test'], data['y_test']

def filter_and_label(X, y, cls1=4, cls2=9):
    # Keep only target classes and relabel to -1 and 1
    mask = (y == cls1) | (y == cls2)
    X_filtered = X[mask]
    y_filtered = np.where(y[mask] == cls1, -1, 1)
    return X_filtered, y_filtered

def preprocess_images(X):
    # Flatten 28x28 to 784 and normalize to [0, 1]
    X_flat = X.reshape(X.shape[0], -1)
    return X_flat / 255.0

def split_val_data(X, y, samples_per_class=1000):
    # Split 1000 samples per class for validation
    idx_neg = np.where(y == -1)[0]
    idx_pos = np.where(y == 1)[0]
    
    val_indices = np.concatenate([idx_neg[:samples_per_class], idx_pos[:samples_per_class]])
    train_indices = np.concatenate([idx_neg[samples_per_class:], idx_pos[samples_per_class:]])
    
    return X[train_indices], y[train_indices], X[val_indices], y[val_indices]

def get_pca_matrix(X_train, n_dims=5):
    # Compute PCA projection matrix manually
    X_centered = X_train - np.mean(X_train, axis=0)
    cov_matrix = np.cov(X_centered, rowvar=False)
    
    # Get eigenvalues and vectors
    eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
    
    # Sort and pick top vectors
    sorted_idx = np.argsort(eigen_values)[::-1]
    top_vectors = eigen_vectors[:, sorted_idx[:n_dims]]
    return top_vectors

def project_data(X, projection_matrix):
    # Project data into lower dimension
    X_centered = X - np.mean(X, axis=0)
    return np.dot(X_centered, projection_matrix)

# Execution Block
url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
x_raw_train, y_raw_train, x_raw_test, y_raw_test = load_mnist_binary(url)

# Filter 4 and 9
x_f_train, y_f_train = filter_and_label(x_raw_train, y_raw_train)
x_f_test, y_f_test = filter_and_label(x_raw_test, y_raw_test)

# Flatten and Normalize
x_train_norm = preprocess_images(x_f_train)
x_test_norm = preprocess_images(x_f_test)

# Validation Split (1000 each)
x_train, y_train, x_val, y_val = split_val_data(x_train_norm, y_f_train)

# Calculate PCA (Train only)
pca_matrix = get_pca_matrix(x_train, n_dims=5)

# Final Projected Datasets
x_train_pca = project_data(x_train, pca_matrix)
x_val_pca = project_data(x_val, pca_matrix)
x_test_pca = project_data(x_test_norm, pca_matrix)


# --- verification ---
"""
print("--- VERIFICATION REPORT ---")
print(f"Unique Labels (Should be [-1, 1]): {np.unique(y_train)}")
print(f"Validation Size (Should be 2000): {len(x_val)}")

count_neg = sum(y_val == -1)
count_pos = sum(y_val == 1)
print(f"Validation Balance (Should be 1000/1000): -1: {count_neg}, 1: {count_pos}")

print(f"PCA Train Shape (Should be (N, 5)): {x_train_pca.shape}")
print(f"PCA Val Shape (Should be (2000, 5)): {x_val_pca.shape}")
print(f"PCA Test Shape (Should be (N, 5)): {x_test_pca.shape}")

# Verify normalization
if x_train_norm.max() <= 1.0 and x_train_norm.min() >= 0.0:
    print("Normalization: PASSED")
else:
    print("Normalization: FAILED")
"""



def get_candidate_thresholds(feature_values, max_candidates=1000):
    # Get midpoints between sorted unique values
    unique_vals = np.unique(feature_values)
    midpoints = (unique_vals[:-1] + unique_vals[1:]) / 2
    
    # Randomly sample 1000 if there are too many to speed up
    if len(midpoints) > max_candidates:
        midpoints = np.random.choice(midpoints, max_candidates, replace=False)
    return midpoints

def predict_stump(X, feature_idx, threshold, polar):
    # Classify based on whether feature is above/below threshold
    # polar 1:  x < threshold -> -1, else 1
    # polar -1: x < threshold -> 1, else -1
    n_samples = X.shape[0]
    preds = np.ones(n_samples)
    if polar == 1:
        preds[X[:, feature_idx] < threshold] = -1
    else:
        preds[X[:, feature_idx] >= threshold] = -1
    return preds

def train_stump(X, y, weights):
    # Find the split that minimizes weighted misclassification error
    n_samples, n_features = X.shape
    best_stump = {'error': float('inf')}
    
    for f_idx in range(n_features):
        thresholds = get_candidate_thresholds(X[:, f_idx])
        
        for thresh in thresholds:
            for polar in [1, -1]:
                preds = predict_stump(X, f_idx, thresh, polar)
                # Weighted Error: Sum of weights where prediction is wrong
                error = np.sum(weights[y != preds])
                
                if error < best_stump['error']:
                    best_stump = {
                        'feature': f_idx,
                        'threshold': thresh,
                        'polar': polar,
                        'error': error,
                        'preds': preds
                    }
    return best_stump

def compute_alpha_and_update_weights(y, preds, weights, error):

    # Adding small epsilon (1e-10) to avoid division by zero
    eps = 1e-10
    alpha = 0.5 * np.log((1.0 - error + eps) / (error + eps))
    
    # Update weights
    new_weights = weights * np.exp(-alpha * y * preds)
    
    # Normalize weights
    new_weights /= np.sum(new_weights)
    
    return alpha, new_weights

# Execution Block for the first stump (h1)
# Initialize weights equally for N samples
n_train = x_train_pca.shape[0]
current_weights = np.ones(n_train) / n_train

# 1. Grow the first stump h1
stump_1 = train_stump(x_train_pca, y_train, current_weights)

# 2. Compute alpha1 and update weights
alpha_1, updated_weights = compute_alpha_and_update_weights(
    y_train, 
    stump_1['preds'], 
    current_weights, 
    stump_1['error']
)


"""
print("--- TASK 2 VERIFICATION ---")
print(f"Stump 1 Best Feature (0-4): {stump_1['feature']}")
print(f"Stump 1 Weighted Error: {stump_1['error']:.4f}")
print(f"Alpha 1 (Importance): {alpha_1:.4f}")

# Check if weights updated correctly
# Samples the stump got WRONG should now have higher weights than 1/N
wrong_mask = (y_train != stump_1['preds'])
right_mask = (y_train == stump_1['preds'])

avg_weight_wrong = np.mean(updated_weights[wrong_mask])
avg_weight_right = np.mean(updated_weights[right_mask])

print(f"Avg weight of wrong samples: {avg_weight_wrong:.6f}")
print(f"Avg weight of right samples: {avg_weight_right:.6f}")

if avg_weight_wrong > avg_weight_right:
    print("Weight Update Logic: PASSED (Wrong samples are now prioritized)")
else:
    print("Weight Update Logic: FAILED")

if np.isclose(np.sum(updated_weights), 1.0):
    print("Weight Normalization: PASSED")
else:
    print("Weight Normalization: FAILED")
"""



def get_ensemble_prediction(X, ensemble_stumps):
    n_samples = X.shape[0]
    total_weighted_preds = np.zeros(n_samples)
    
    for stump in ensemble_stumps:
        preds = predict_stump(X, stump['feature'], stump['threshold'], stump['polar'])
        total_weighted_preds += stump['alpha'] * preds
        
    return np.sign(total_weighted_preds)

def run_adaboost(x_train, y_train, x_val, y_val, n_iterations=300):
    n_samples = x_train.shape[0]
    weights = np.ones(n_samples) / n_samples
    
    stumps_list = []
    val_accuracies = []
    
    for i in range(n_iterations):
        # 1. Train a new stump on current weights
        stump = train_stump(x_train, y_train, weights)
        
        # 2. Compute alpha and update weights
        alpha, weights = compute_alpha_and_update_weights(
            y_train, stump['preds'], weights, stump['error']
        )
        
        # 3. Store stump with its importance (alpha)
        stump['alpha'] = alpha
        stumps_list.append(stump)
        
        # 4. Evaluate current ensemble on validation set
        val_preds = get_ensemble_prediction(x_val, stumps_list)
        accuracy = np.mean(val_preds == y_val)
        val_accuracies.append(accuracy)
        
        if (i + 1) % 50 == 0:
            print(f"Iteration {i+1}/{n_iterations} - Val Accuracy: {accuracy:.4f}")
            
    return stumps_list, val_accuracies

#
# Run  full 300-iteration loop
stumps_ensemble, val_acc_history = run_adaboost(x_train_pca, y_train, x_val_pca, y_val)

# Find best iteration
best_iter = np.argmax(val_acc_history)
best_val_acc = val_acc_history[best_iter]
best_ensemble = stumps_ensemble[:best_iter + 1]

# final test evaluation
test_preds = get_ensemble_prediction(x_test_pca, best_ensemble)
test_accuracy = np.mean(test_preds == y_f_test)

# plotting accuracy and number of trees
plt.figure(figsize=(10, 6))
plt.plot(range(1, 301), val_acc_history, label='Validation Accuracy')
plt.axvline(x=best_iter+1, color='r', linestyle='--', label=f'Best Iteration ({best_iter+1})')
plt.xlabel('Number of Trees (Stumps)')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy vs. Ensemble Size')
plt.legend()
plt.grid(True)
plt.show()


print(f"Highest Validation Accuracy: {best_val_acc:.4f} at iteration {best_iter + 1}")
print(f"Final Test Accuracy: {test_accuracy:.4f}")





"""

--- VERIFICATION REPORT ---
Unique Labels (Should be [-1, 1]): [-1  1]
Validation Size (Should be 2000): 2000
Validation Balance (Should be 1000/1000): -1: 1000, 1: 1000
PCA Train Shape (Should be (N, 5)): (9791, 5)
PCA Val Shape (Should be (2000, 5)): (2000, 5)
PCA Test Shape (Should be (N, 5)): (1991, 5)
Normalization: PASSED
--- TASK 2 VERIFICATION ---
Stump 1 Best Feature (0-4): 4
Stump 1 Weighted Error: 0.3221
Alpha 1 (Importance): 0.3720
Avg weight of wrong samples: 0.000159
Avg weight of right samples: 0.000075
Weight Update Logic: PASSED (Wrong samples are now prioritized)
Weight Normalization: PASSED





Iteration 50/300 - Val Accuracy: 0.8055
Iteration 100/300 - Val Accuracy: 0.8070
Iteration 150/300 - Val Accuracy: 0.8085
Iteration 200/300 - Val Accuracy: 0.8095
Iteration 250/300 - Val Accuracy: 0.8075
Iteration 300/300 - Val Accuracy: 0.8085
--- FINAL ASSIGNMENT RESULTS ---
Highest Validation Accuracy: 0.8110 at iteration 107
Final Test Accuracy: 0.7996

"""