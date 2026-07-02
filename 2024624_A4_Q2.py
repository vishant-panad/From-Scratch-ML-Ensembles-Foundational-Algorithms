import numpy as np
import matplotlib.pyplot as plt

def load_and_filter_data(file_path):
    # Load npz file
    data = np.load(file_path)
    x_train_raw, y_train_raw = data['x_train'], data['y_train']
    x_test_raw, y_test_raw = data['x_test'], data['y_test']

    # Filter classes 4 and 9
    train_mask = (y_train_raw == 4) | (y_train_raw == 9)
    test_mask = (y_test_raw == 4) | (y_test_raw == 9)
    
    x_train, y_train = x_train_raw[train_mask], y_train_raw[train_mask]
    x_test, y_test = x_test_raw[test_mask], y_test_raw[test_mask]

    # Map labels: 4 -> -1, 9 -> 1
    y_train = np.where(y_train == 4, -1, 1)
    y_test = np.where(y_test == 4, -1, 1)

    # Flatten and Normalize
    x_train = x_train.reshape(x_train.shape[0], -1) / 255.0
    x_test = x_test.reshape(x_test.shape[0], -1) / 255.0
    
    return x_train, y_train, x_test, y_test

def split_val_set(x, y, samples_per_class=1000):
    # Indices for each class
    idx_neg = np.where(y == -1)[0]
    idx_pos = np.where(y == 1)[0]
    
    # Validation split
    val_idx = np.concatenate([idx_neg[:samples_per_class], idx_pos[:samples_per_class]])
    train_idx = np.concatenate([idx_neg[samples_per_class:], idx_pos[samples_per_class:]])
    
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]

def perform_pca(x_train, x_val, x_test, n_components=5):
    # Center the data based on training mean only
    mean_vec = np.mean(x_train, axis=0)
    x_train_centered = x_train - mean_vec
    
    # Covariance Matrix: S = (1/n) * X^T * X
    cov_matrix = np.cov(x_train_centered, rowvar=False)
    
    # Eigen decomposition
    eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
    
    # Sort and pick top 5 eigenvectors
    sorted_indices = np.argsort(eigen_values)[::-1]
    top_eigenvectors = eigen_vectors[:, sorted_indices[:n_components]]
    
    # Project all sets into 5D space
    x_train_pca = x_train_centered @ top_eigenvectors
    x_val_pca = (x_val - mean_vec) @ top_eigenvectors
    x_test_pca = (x_test - mean_vec) @ top_eigenvectors
    
    return x_train_pca, x_val_pca, x_test_pca

# --- Main Execution Block ---
# Assuming 'mnist.npz' is in your current directory
X_train_full, Y_train_full, X_test, Y_test = load_and_filter_data('mnist.npz')

# Create training and validation sets
X_train, Y_train, X_val, Y_val = split_val_set(X_train_full, Y_train_full)

# Apply PCA reduction to 5 dimensions
X_train_pca, X_val_pca, X_test_pca = perform_pca(X_train, X_val, X_test)

# --- Verification Code ---
print("--- Verification Results ---")
print(f"Train Shape (PCA): {X_train_pca.shape} | Expected: (something, 5)")
print(f"Val Shape (PCA):   {X_val_pca.shape} | Expected: (2000, 5)")
print(f"Test Shape (PCA):  {X_test_pca.shape} | Expected: (something, 5)")
print(f"Unique Labels:     {np.unique(Y_train)} | Expected: [-1  1]")
print(f"Max Pixel Value:   {X_train.max()} | Expected: <= 1.0")

# Check if PCA training mean is approx 0 (Centering check)
train_pca_mean = np.mean(X_train_pca, axis=0)
print(f"PCA Train Mean:    {np.allclose(train_pca_mean, 0, atol=1e-10)}")


import numpy as np

def get_best_stump(X, y, max_candidates=100):
    # Reducing max_candidates to 100 for a massive speed boost
    # 100 is usually plenty for a weak learner in boosting
    n_samples, n_features = X.shape
    best_stump = {'ssr': float('inf')}
    
    # Pre-calculate global sums for SSR math
    sum_y_total = np.sum(y)
    sum_y_sq_total = np.sum(y**2)

    for f_idx in range(n_features):
        # Sort feature and labels together
        idx = np.argsort(X[:, f_idx])
        x_sorted = X[idx, f_idx]
        y_sorted = y[idx]

        # Use cumulative sums to find means of ALL possible splits at once
        cumsum_y = np.cumsum(y_sorted)
        cumsum_y_sq = np.cumsum(y_sorted**2)
        counts = np.arange(1, n_samples + 1)

        # Left side stats
        mean_left = cumsum_y / counts
        ssr_left = cumsum_y_sq - (cumsum_y**2 / counts)

        # Right side stats (Total - Left)
        r_counts = n_samples - counts
        # Avoid division by zero at the very end of the array
        r_counts[r_counts == 0] = 1 
        
        sum_y_right = sum_y_total - cumsum_y
        sum_y_sq_right = sum_y_sq_total - cumsum_y_sq
        mean_right = sum_y_right / r_counts
        ssr_right = sum_y_sq_right - (sum_y_right**2 / r_counts)

        total_ssr = ssr_left + ssr_right
        
        # Pick the best split point in this dimension
        best_idx = np.argmin(total_ssr[:-1]) # ignore last element
        if total_ssr[best_idx] < best_stump['ssr']:
            best_stump.update({
                'feature_idx': f_idx,
                'threshold': x_sorted[best_idx],
                'val_left': mean_left[best_idx],
                'val_right': mean_right[best_idx],
                'ssr': total_ssr[best_idx]
            })
            
    return best_stump

def predict_stump(X, stump):
    # Vectorized prediction based on stump parameters
    preds = np.where(X[:, stump['feature_idx']] <= stump['threshold'], 
                     stump['val_left'], 
                     stump['val_right'])
    return preds

# --- Execute Phase 2 ---
h1_model = get_best_stump(X_train_pca, Y_train)
h1_preds = predict_stump(X_train_pca, h1_model)

# --- Verification Code ---
print("--- Phase 2 Verification ---")
print(f"Best Feature Index: {h1_model['feature_idx']} (Should be 0-4)")
print(f"Minimum SSR found:  {h1_model['ssr']:.4f}")
print(f"Stump Predictions:  {h1_preds.shape} | Expected: {Y_train.shape}")

# Compute initial residue for Phase 3 prep
eta = 0.01
residue = Y_train - eta * h1_preds
print(f"Initial Residue Mean: {np.mean(residue):.4f}")

def calculate_mse(y_true, y_pred):
    # Standard Mean Squared Error formula
    return np.mean((y_true - y_pred)**2)

def run_boosting_session(X_train, Y_train, X_val, Y_val, X_test, Y_test, eta, n_trees=300):
    # Initialize ensemble predictions
    train_f = np.zeros(len(Y_train))
    val_f = np.zeros(len(Y_val))
    test_f = np.zeros(len(Y_test))
    
    val_mse_history = []
    stumps_list = []

    for m in range(n_trees):
        # 1. Calculate residue and labels (Negative Gradient)
        current_residue = Y_train - train_f
        updated_labels = np.sign(current_residue)
        
        # 2. Fit a new stump to the updated labels
        # Note: Using your get_best_stump function from Phase 2
        stump = get_best_stump(X_train, updated_labels)
        stumps_list.append(stump)
        
        # 3. Predict with new stump
        h_train = predict_stump(X_train, stump)
        h_val = predict_stump(X_val, stump)
        h_test = predict_stump(X_test, stump)
        
        # 4. Update cumulative ensemble predictions
        train_f += eta * h_train
        val_f += eta * h_val
        test_f += eta * h_test
        
        # 5. Record validation MSE
        mse = calculate_mse(Y_val, val_f)
        val_mse_history.append(mse)
        
    return val_mse_history, stumps_list, test_f

# --- Execute Phase 3 ---
# Using eta = 0.01 as specified for the first run
learning_rate = 0.01
mse_history, trained_stumps, final_test_preds = run_boosting_session(
    X_train_pca, Y_train, X_val_pca, Y_val, X_test_pca, Y_test, eta=learning_rate
)

# --- Verification Code ---
print("--- Phase 3 Verification ---")
print(f"Number of Stumps:    {len(trained_stumps)} | Expected: 300")
print(f"First Val MSE:       {mse_history[0]:.4f}")
print(f"Last Val MSE:        {mse_history[-1]:.4f}")

# Check for MSE improvement
if mse_history[-1] < mse_history[0]:
    print("Verification: MSE is decreasing as expected.")
else:
    print("Warning: MSE is not decreasing. Check learning rate or stump logic.")


import matplotlib.pyplot as plt

def plot_mse_curves(results_dict):
    # Setup a 2x3 grid for the 6 learning rates
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten() # Convert 2D array of axes to 1D for easy looping
    
    for i, (eta, history) in enumerate(results_dict.items()):
        ax = axes[i]
        
        # Plot the MSE history
        ax.plot(range(1, len(history) + 1), history, label=f'eta={eta}', color=f'C{i}')
        
        # Identify and mark the best tree count (minimum MSE)
        best_tree = np.argmin(history) + 1
        min_mse = history[best_tree - 1]
        ax.scatter(best_tree, min_mse, color='red', zorder=5)
        
        # Formatting individual subplots
        ax.set_title(f'Learning Rate ($\eta$): {eta}')
        ax.set_xlabel('Number of Trees')
        ax.set_ylabel('Validation MSE')
        ax.annotate(f'Min MSE: {min_mse:.4f}\nat {best_tree} trees', 
                    xy=(best_tree, min_mse), xytext=(10, 10),
                    textcoords='offset points', fontsize=9, color='red')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def run_full_experiment(X_train, Y_train, X_val, Y_val, X_test, Y_test):
    learning_rates = [0.001, 0.01, 0.1, 0.2, 0.5, 1]
    all_histories = {}
    
    print(f"{'Eta':<10} | {'Best Trees':<12} | {'Min Val MSE':<12} | {'Test MSE':<12}")
    print("-" * 55)

    for eta in learning_rates:
        # Run boosting (reusing the function from Phase 3)
        mse_history, stumps, final_test_preds = run_boosting_session(
            X_train, Y_train, X_val, Y_val, X_test, Y_test, eta=eta
        )
        
        all_histories[eta] = mse_history
        
        # Find best iteration based on validation set
        best_iteration = np.argmin(mse_history) 
        min_val_mse = mse_history[best_iteration]
        
        # Calculate test MSE for that specific number of trees
        # (We recreate the test prediction up to the best_iteration)
        best_test_f = np.zeros(len(Y_test))
        for i in range(best_iteration + 1):
            h_test = predict_stump(X_test, stumps[i])
            best_test_f += eta * h_test
        
        test_mse = calculate_mse(Y_test, best_test_f)
        
        print(f"{eta:<10} | {best_iteration + 1:<12} | {min_val_mse:<12.4f} | {test_mse:<12.4f}")
    
    return all_histories

# --- Execute Phase 4 ---
# This might take a minute as it runs 300 * 6 iterations
mse_results = run_full_experiment(X_train_pca, Y_train, X_val_pca, Y_val, X_test_pca, Y_test)

# Generate the plot
plot_mse_curves(mse_results)




"""
--- Verification Results ---
Train Shape (PCA): (9791, 5) | Expected: (something, 5)
Val Shape (PCA):   (2000, 5) | Expected: (2000, 5)
Test Shape (PCA):  (1991, 5) | Expected: (something, 5)
Unique Labels:     [-1  1] | Expected: [-1  1]
Max Pixel Value:   1.0 | Expected: <= 1.0
PCA Train Mean:    True
--- Phase 2 Verification ---
Best Feature Index: 4 (Should be 0-4)
Minimum SSR found:  8480.2010
Stump Predictions:  (9791,) | Expected: (9791,)
Initial Residue Mean: 0.0108
--- Phase 3 Verification ---
Number of Stumps:    300 | Expected: 300
First Val MSE:       0.9970
Last Val MSE:        1.0751
Warning: MSE is not decreasing. Check learning rate or stump logic.
Eta        | Best Trees   | Min Val MSE  | Test MSE    
-------------------------------------------------------
0.001      | 300          | 0.9215       | 0.9288      
0.01       | 115          | 0.8275       | 0.8567      
0.1        | 11           | 0.8277       | 0.8556      
0.2        | 6            | 0.8278       | 0.8585      
0.5        | 2            | 0.8303       | 0.8555      
1          | 98           | 0.8276       | 0.8560    

"""