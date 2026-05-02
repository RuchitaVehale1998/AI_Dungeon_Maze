import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
import glob
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

dataset_path = os.path.join(os.path.dirname(__file__), "envs", "dungeon_images")

# Get class names (folders)
Classes = sorted(os.listdir(dataset_path))
num_classes = len(Classes)
print("Classes in the dataset:", Classes)

# Load images and labels
train_X, train_Y = [], []
test_X, test_Y = [], []

# Load images from each class folder
for class_name in Classes:
    class_path = os.path.join(dataset_path, class_name)
    images = glob.glob(os.path.join(class_path, "*.png"))  # Get all PNG images

    # Split into train (80%) and test (20%)
    split_idx = int(0.8 * len(images))

    for img_path in images[:split_idx]:  # Training images
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Load as grayscale
        img = cv2.resize(img, (32, 32))  # Resize to 32x32
        train_X.append(img)
        train_Y.append(class_name)

    for img_path in images[split_idx:]:  # Testing images
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (32, 32))
        test_X.append(img)
        test_Y.append(class_name)

# Convert lists to numpy arrays
train_X, train_Y = np.array(train_X), np.array(train_Y)
test_X, test_Y = np.array(test_X), np.array(test_Y)

print("Train X shape:", train_X.shape)  # (num_samples, 32, 32)
print("Test X shape:", test_X.shape)    # (num_samples, 32, 32)

# Convert labels to numeric values
label_mapping = {cls: i for i, cls in enumerate(Classes)}
train_Y_numeric = np.array([label_mapping[label] for label in train_Y])
test_Y_numeric = np.array([label_mapping[label] for label in test_Y])

# Flatten images (convert 32x32 to 1D vector)
train_X_flat = train_X.reshape(train_X.shape[0], -1)
test_X_flat = test_X.reshape(test_X.shape[0], -1)

# Standardize features
scaler = StandardScaler()
train_X_scaled = scaler.fit_transform(train_X_flat)
test_X_scaled = scaler.transform(test_X_flat)

# Train KNN classifier
knn_model = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn_model.fit(train_X_scaled, train_Y_numeric)

# Predict on test data
knn_predictions = knn_model.predict(test_X_scaled)

# Evaluate model performance
knn_accuracy = accuracy_score(test_Y_numeric, knn_predictions)
knn_precision = precision_score(test_Y_numeric, knn_predictions, average='weighted')
knn_recall = recall_score(test_Y_numeric, knn_predictions, average='weighted')
knn_f1 = f1_score(test_Y_numeric, knn_predictions, average='weighted')

print(f"KNN Accuracy: {knn_accuracy:.4f}")
print(f"Precision: {knn_precision:.4f}, Recall: {knn_recall:.4f}, F1 Score: {knn_f1:.4f}")

# Plot confusion matrix
cm = confusion_matrix(test_Y_numeric, knn_predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=Classes, yticklabels=Classes)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('KNN Confusion Matrix')
plt.show()
