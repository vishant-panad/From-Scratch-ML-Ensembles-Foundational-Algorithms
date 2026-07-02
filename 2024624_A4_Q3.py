import numpy as np
import matplotlib.pyplot as plt



def generate_gaussian_data(mean1, mean2, covariance_matrix, n_samples):
    # get samples for both classes
    class_neg = np.random.multivariate_normal(mean1, covariance_matrix, n_samples)
    class_pos = np.random.multivariate_normal(mean2, covariance_matrix, n_samples)
    
    # creating labels (-1 and 1)
    labels_neg = -np.ones(n_samples)
    labels_pos = np.ones(n_samples)
    
    # stack features and labels
    X = np.vstack((class_neg, class_pos))
    y = np.concatenate((labels_neg, labels_pos))
    
    # dhiffle data to mix classes
    indices = np.random.permutation(len(y))
    return X[indices], y[indices]

def split_dataset(X, y, train_ratio=0.7):
    # calculate split point
    split_idx = int(len(y) * train_ratio)
    
    # split into train and test sets
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    return X_train, X_test, y_train, y_test

def initialize_params(dim):
    # Start weights and bias at zero
    weights = np.zeros(dim)
    bias = 0.0
    return weights, bias

# --- main execution ---

# Constants from assignment
mean_neg = np.array([-3, -3])
mean_pos = np.array([3, 3])
cov_a = np.eye(2)      # Identity matrix I
cov_b = 3 * np.eye(2)  # 3I
n_per_class = 200

# 1. make Dataset A
X_a, y_a = generate_gaussian_data(mean_neg, mean_pos, cov_a, n_per_class)
X_a_train, X_a_test, y_a_train, y_a_test = split_dataset(X_a, y_a)

# 2. make Dataset B
X_b, y_b = generate_gaussian_data(mean_neg, mean_pos, cov_b, n_per_class)
X_b_train, X_b_test, y_b_train, y_b_test = split_dataset(X_b, y_b)

# 3. parameter initialization
w_init, b_init = initialize_params(dim=2)






def train_perceptron(X, y, learning_rate=0.01, max_epochs=300):
    # Initialize parameters to zero
    num_features = X.shape[1]
    weights = np.zeros(num_features)
    bias = 0.0
    
    errors_per_epoch = []
    convergence_epoch = None

    for epoch in range(1, max_epochs + 1):
        misclassified_count = 0
        
        for i in range(len(y)):
            # Linear combination: w*x + b
            linear_output = np.dot(X[i], weights) + bias
            
            # Perceptron update rule: y * f(x) <= 0 means misclassified
            if y[i] * linear_output <= 0:
                weights += learning_rate * y[i] * X[i]
                bias += learning_rate * y[i]
                misclassified_count += 1
        
        errors_per_epoch.append(misclassified_count)
        
        # Early stopping: Halt if no misclassifications occur
        if misclassified_count == 0:
            convergence_epoch = epoch
            break
            
    return weights, bias, errors_per_epoch, convergence_epoch

def get_predictions(X, weights, bias):
   
    linear_output = np.dot(X, weights) + bias
    return np.where(linear_output >= 0, 1, -1)

def get_accuracy(y_true, y_pred):
    # percentage of correct matches
    return np.mean(y_true == y_pred) * 100

# --- execution of both datasets ---

# training on Dataset A
w_a, b_a, errs_a, conv_a = train_perceptron(X_a_train, y_a_train)
preds_a = get_predictions(X_a_test, w_a, b_a)
acc_a = get_accuracy(y_a_test, preds_a)

# training on Dataset B
w_b, b_b, errs_b, conv_b = train_perceptron(X_b_train, y_b_train)
preds_b = get_predictions(X_b_test, w_b, b_b)
acc_b = get_accuracy(y_b_test, preds_b)



def verify_training():
    print("--- Training Verification Report ---")
    
    print(f"Dataset A (Low Variance):")
    print(f"  - Converged at Epoch: {conv_a if conv_a else 'Did not converge'}")
    print(f"  - Final Test Accuracy: {acc_a:.2f}%")
    
    print(f"\nDataset B (High Variance):")
    print(f"  - Converged at Epoch: {conv_b if conv_b else 'Did not converge'}")
    print(f"  - Final Test Accuracy: {acc_b:.2f}%")
    
    # Dataset A should generally converge faster than B
    if conv_a is not None and (conv_b is None or conv_a <= conv_b):
        print("\n Passed. Highly separable data converged faster.")
    else:
        print("\n Variance check needed (B might overlap too much).")

verify_training()



def plot_learning_curve(errors, dataset_name):
    # Plot misclassifications over time
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(errors) + 1), errors, marker='o', color='red')
    plt.title(f'Learning Curve - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Number of Misclassifications')
    plt.grid(True)
    plt.show()

def plot_decision_boundary(X, y, weights, bias, dataset_name):
    # setup plot area
    plt.figure(figsize=(8, 6))
    
    # scatter plot for samples
    plt.scatter(X[y == -1][:, 0], X[y == -1][:, 1], color='blue', label='Class -1', alpha=0.6)
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color='green', label='Class 1', alpha=0.6)

    # calculate boundary line: 
    x1_values = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 100)
    
    if weights[1] != 0:
        x2_values = -(weights[0] / weights[1]) * x1_values - (bias / weights[1])
        plt.plot(x1_values, x2_values, color='black', linewidth=2, label='Decision Boundary')
    
    plt.title(f'Decision Boundary - {dataset_name}')
    plt.legend()
    plt.show()

# plots-

# Visualization for Dataset A
plot_learning_curve(errs_a, "Dataset A")
plot_decision_boundary(X_a_train, y_a_train, w_a, b_a, "Dataset A (Train)")
plot_decision_boundary(X_a_test, y_a_test, w_a, b_a, "Dataset A (Test)")

# Visualization for Dataset B
plot_learning_curve(errs_b, "Dataset B")
plot_decision_boundary(X_b_train, y_b_train, w_b, b_b, "Dataset B (Train)")
plot_decision_boundary(X_b_test, y_b_test, w_b, b_b, "Dataset B (Test)")




