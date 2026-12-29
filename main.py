
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import pandas as pd
import pandas as pd
import numpy as np
import os

print("AI-Based Wafer Defect Classification")
print("------------------------------------")

dataset_path = "dataset/LSWMD.pkl"

if os.path.exists(dataset_path):

    print("Dataset found successfully!")

    print("Loading wafer dataset...")

    wafer_data = pd.read_pickle(dataset_path)

    print("Dataset loaded successfully!")

    print("\nDataset Shape:")
    print(wafer_data.shape)

    print("\nDataset Columns:")
    print(wafer_data.columns.tolist())

    print("\nFirst Five Records:")
    print(wafer_data.head())

else:
    print("Dataset not found. Check the file path.")

# --------------------------------
# DATASET EXPLORATION
# --------------------------------

print("\n========== DATASET EXPLORATION ==========")

# 1. Check missing values
print("\nMissing Values:")
print(wafer_data.isnull().sum())

# 2. Extract failure type labels
def extract_label(value):
    if isinstance(value, (list, np.ndarray)):
        if len(value) > 0:
            return extract_label(value[0])
        return "Unknown"

    if pd.isna(value):
        return "Unknown"

    return str(value)

wafer_data["failureType_label"] = (
    wafer_data["failureType"].apply(extract_label)
)

# 3. Count failure categories
print("\nFailure Type Distribution:")
print(wafer_data["failureType_label"].value_counts())

# 4. Training and testing distribution
wafer_data["dataset_label"] = (
    wafer_data["trianTestLabel"].apply(extract_label)
)

print("\nTraining / Testing Distribution:")
print(wafer_data["dataset_label"].value_counts())

# 5. Display summary
print("\nTotal Wafer Records:", len(wafer_data))

print("\nDataset exploration completed!")
# --------------------------------
# WAFER MAP INSPECTION
# --------------------------------

print("\n========== WAFER MAP INSPECTION ==========")

# Select the first wafer map
sample_wafer = wafer_data.iloc[0]["waferMap"]

# Display wafer map dimensions
print("\nWafer Map Shape:")
print(np.array(sample_wafer).shape)

# Display unique values
print("\nUnique Values in Wafer Map:")
print(np.unique(sample_wafer))

# Display wafer map data
print("\nSample Wafer Map:")
print(np.array(sample_wafer))

print("\nWafer map inspection completed!")
# --------------------------------
# WAFER MAP INSPECTION
# --------------------------------

print("\n========== WAFER MAP INSPECTION ==========")

sample_wafer = wafer_data.iloc[0]["waferMap"]

print("\nWafer Map Shape:")
print(np.array(sample_wafer).shape)

print("\nUnique Values in Wafer Map:")
print(np.unique(sample_wafer))

print("\nSample Wafer Map:")
print(np.array(sample_wafer))

print("\nWafer map inspection completed!")
# WAFER MAP INSPECTION

print("\n========== WAFER MAP INSPECTION ==========")

sample_wafer = wafer_data.iloc[0]["waferMap"]

print("Wafer Map Shape:")
print(np.array(sample_wafer).shape)

print("\nUnique Values:")
print(np.unique(sample_wafer))

print("\nWafer map inspection completed!")
# --------------------------------
# WAFER MAP VISUALIZATION
# --------------------------------

import matplotlib.pyplot as plt

print("\n========== WAFER MAP VISUALIZATION ==========")

sample_wafer = np.array(wafer_data.iloc[0]["waferMap"])

plt.figure(figsize=(6, 6))

plt.imshow(sample_wafer, cmap="viridis", interpolation="nearest")

plt.title("Semiconductor Wafer Map")
plt.xlabel("Wafer X Position")
plt.ylabel("Wafer Y Position")

plt.colorbar(label="Die Category")

plt.show()

print("Wafer map visualization completed!")
# --------------------------------
# WAFER MAP VISUALIZATION
# --------------------------------

import matplotlib.pyplot as plt

print("\n========== WAFER MAP VISUALIZATION ==========")

sample_wafer = np.array(wafer_data.iloc[0]["waferMap"])

plt.figure(figsize=(6, 6))

plt.imshow(sample_wafer, cmap="viridis", interpolation="nearest")

plt.title("Semiconductor Wafer Map")
plt.xlabel("Wafer X Position")
plt.ylabel("Wafer Y Position")

plt.colorbar(label="Die Category")

plt.tight_layout()
plt.show()

print("Wafer map visualization completed!")
# --------------------------------
# DEFECT CATEGORY VISUALIZATION
# --------------------------------

print("\n========== DEFECT CATEGORY VISUALIZATION ==========")

categories = [
    "none",
    "Edge-Ring",
    "Edge-Loc",
    "Center",
    "Loc",
    "Scratch",
    "Random",
    "Donut",
    "Near-full"
]

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for ax, category in zip(axes.flat, categories):

    category_data = wafer_data[
        wafer_data["failureType_label"] == category
    ]

    if len(category_data) > 0:

        sample = np.array(
            category_data.iloc[0]["waferMap"]
        )

        ax.imshow(
            sample,
            cmap="viridis",
            interpolation="nearest",
            vmin=0,
            vmax=2
        )

        ax.set_title(category)
        ax.axis("off")

    else:
        ax.set_title(category + " (Not Found)")
        ax.axis("off")

plt.suptitle(
    "Different Semiconductor Wafer Categories",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("Defect category visualization completed!")
# --------------------------------
# UNKNOWN LABEL INVESTIGATION
# --------------------------------

print("\n========== UNKNOWN LABEL INVESTIGATION ==========")

unknown_data = wafer_data[
    wafer_data["failureType_label"] == "Unknown"
]

print("\nTotal Unknown Records:")
print(len(unknown_data))

print("\nInspecting Original Labels:")

for index, row in unknown_data.head(10).iterrows():

    print("\nRecord Index:", index)

    print("Original Failure Type:")
    print(repr(row["failureType"]))

    print("Original Training/Test Label:")
    print(repr(row["trianTestLabel"]))

    print("Failure Type Python Class:")
    print(type(row["failureType"]))

    print("Training/Test Python Class:")
    print(type(row["trianTestLabel"]))

print("\nUnknown label investigation completed!")
# --------------------------------
# DATASET CLEANING
# --------------------------------

print("\n========== DATASET CLEANING ==========")

# Keep records with recognized failure labels
clean_data = wafer_data[
    wafer_data["failureType_label"] != "Unknown"
].copy()

# Keep records with valid Training/Test labels
clean_data = clean_data[
    clean_data["dataset_label"].isin(["Training", "Test"])
].copy()

print("\nOriginal Dataset Size:")
print(len(wafer_data))

print("\nClean Dataset Size:")
print(len(clean_data))

print("\nRemoved Unlabeled Records:")
print(len(wafer_data) - len(clean_data))

print("\nFailure Categories After Cleaning:")
print(clean_data["failureType_label"].value_counts())

print("\nTraining/Test Distribution After Cleaning:")
print(clean_data["dataset_label"].value_counts())

print("\nDataset cleaning completed!")
# --------------------------------
# TRAINING AND TESTING PREPARATION
# --------------------------------

print("\n========== TRAINING AND TESTING PREPARATION ==========")

# Separate training records
train_data = clean_data[
    clean_data["dataset_label"] == "Training"
].copy()

# Separate testing records
test_data = clean_data[
    clean_data["dataset_label"] == "Test"
].copy()

# Display dataset sizes
print("\nTraining Dataset Shape:")
print(train_data.shape)

print("\nTesting Dataset Shape:")
print(test_data.shape)

# Check training categories
print("\nTraining Category Distribution:")
print(train_data["failureType_label"].value_counts())

# Check testing categories
print("\nTesting Category Distribution:")
print(test_data["failureType_label"].value_counts())

# Check wafer map dimensions
print("\nTraining Wafer Map Dimensions:")
print(train_data["waferMap"].apply(
    lambda x: np.array(x).shape
).value_counts().head(10))

print("\nTesting Wafer Map Dimensions:")
print(test_data["waferMap"].apply(
    lambda x: np.array(x).shape
).value_counts().head(10))

print("\nTraining and testing preparation completed!")
# --------------------------------
# WAFER MAP FEATURE EXTRACTION
# --------------------------------

print("\n========== FEATURE EXTRACTION ==========")

# Standard wafer map dimensions
TARGET_SIZE = (32, 32)

# Resize wafer maps using nearest-neighbor sampling
def resize_wafer_map(wafer_map):

    wafer = np.asarray(wafer_map)

    height, width = wafer.shape

    row_indices = np.linspace(
        0, height - 1, TARGET_SIZE[0]
    ).round().astype(int)

    col_indices = np.linspace(
        0, width - 1, TARGET_SIZE[1]
    ).round().astype(int)

    resized = wafer[np.ix_(row_indices, col_indices)]

    return resized.astype(np.uint8)


# Extract features from training data
X_train = np.array([
    resize_wafer_map(w).flatten()
    for w in train_data["waferMap"]
])

# Extract features from testing data
X_test = np.array([
    resize_wafer_map(w).flatten()
    for w in test_data["waferMap"]
])

# Extract target labels
y_train = train_data["failureType_label"].values
y_test = test_data["failureType_label"].values

# Display feature dimensions
print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)

print("\nTraining Labels Shape:")
print(y_train.shape)

print("\nTesting Labels Shape:")
print(y_test.shape)

print("\nUnique Values in Extracted Features:")
print(np.unique(X_train))

print("\nFeature extraction completed!")
# --------------------------------
# RANDOM FOREST MODEL TRAINING
# --------------------------------

print("\n========== RANDOM FOREST MODEL TRAINING ==========")

# Convert text labels into numerical labels
label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print("\nDefect Categories:")
print(label_encoder.classes_)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

# Train the model
model.fit(X_train, y_train_encoded)

print("\nModel training completed!")

# Predict testing data
print("\nPredicting test data...")

y_pred = model.predict(X_test)

print("\nPrediction completed!")

# Calculate accuracy
accuracy = accuracy_score(y_test_encoded, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test_encoded,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_test_encoded,
    y_pred,
    labels=np.arange(len(label_encoder.classes_))
)

print("\nConfusion Matrix:")

print(
    pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )
)

print("\nRandom Forest evaluation completed!")
# ==========================================
# IMPROVED RANDOM FOREST MODEL
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

print("\n========== IMPROVED RANDOM FOREST MODEL ==========")

balanced_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining balanced Random Forest model...")

balanced_model.fit(X_train, y_train)

print("Balanced model training completed!")

print("\nPredicting test data...")

balanced_predictions = balanced_model.predict(X_test)

print("\n========== IMPROVED MODEL PERFORMANCE ==========")

balanced_accuracy = accuracy_score(
    y_test,
    balanced_predictions
)

print("Improved Model Accuracy:",
      round(balanced_accuracy * 100, 2), "%")

print("\nImproved Classification Report:")

print(classification_report(
    y_test,
    balanced_predictions,
    zero_division=0
))
# ==========================================
# RANDOM OVERSAMPLING
# ==========================================

from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("\n========== RANDOM OVERSAMPLING MODEL ==========")

# Balance training data
oversampler = RandomOverSampler(random_state=42)

X_train_balanced, y_train_balanced = oversampler.fit_resample(
    X_train,
    y_train
)

print("\nOriginal training shape:", X_train.shape)
print("Balanced training shape:", X_train_balanced.shape)

print("\nBalanced category distribution:")
import pandas as pd

print(pd.Series(y_train_balanced).value_counts())
oversampling_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining oversampling model...")

oversampling_model.fit(
    X_train_balanced,
    y_train_balanced
)

print("Training completed!")

# Predict
oversampling_predictions = oversampling_model.predict(X_test)

# Evaluate
print("\n========== OVERSAMPLING MODEL PERFORMANCE ==========")

print(
    "Accuracy:",
    round(
        accuracy_score(y_test, oversampling_predictions) * 100,
        2
    ),
    "%"
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    oversampling_predictions,
    zero_division=0
))
# ==========================================
# SUPPORT VECTOR MACHINE MODEL
# ==========================================

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

print("\n========== SUPPORT VECTOR MACHINE MODEL ==========")

svm_model = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=3000,
    dual="auto"
)

print("\nTraining SVM model...")

svm_model.fit(X_train, y_train)

print("SVM training completed!")

print("\nPredicting test data...")

svm_predictions = svm_model.predict(X_test)

print("\n========== SVM MODEL PERFORMANCE ==========")

svm_accuracy = accuracy_score(y_test, svm_predictions)

print("SVM Accuracy:",
      round(svm_accuracy * 100, 2), "%")

print("\nSVM Classification Report:")

print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))
# ==========================================
# MODEL COMPARISON
# ==========================================

import matplotlib.pyplot as plt
import pandas as pd

print("\n========== MODEL COMPARISON ==========")

model_names = [
    "Original RF",
    "Balanced RF",
    "Oversampling RF",
    "SVM"
]

accuracies = [
    76.46,
    92.37,
    85.67,
    45.52
]

macro_f1 = [
    0.37,
    0.35,
    0.36,
    0.22
]

comparison = pd.DataFrame({
    "Model": model_names,
    "Accuracy": accuracies,
    "Macro F1": macro_f1
})

print(comparison)

# Accuracy chart
plt.figure(figsize=(9, 5))

plt.bar(model_names, accuracies)

plt.title("Wafer Defect Classification - Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("model_accuracy_comparison.png")
plt.show()

# Macro F1 chart
plt.figure(figsize=(9, 5))

plt.bar(model_names, macro_f1)

plt.title("Wafer Defect Classification - Macro F1")
plt.xlabel("Machine Learning Models")
plt.ylabel("Macro F1 Score")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("model_f1_comparison.png")
plt.show()

print("\nModel comparison completed!")
# ==========================================
# CNN DATA PREPARATION
# ==========================================

import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from skimage.transform import resize

print("\n========== CNN DATA PREPARATION ==========")

# Convert wafer maps into 32x32 images
def prepare_wafer_images(data):
    images = []

    for wafer_map in data:
        resized_map = resize(
            wafer_map,
            (32, 32),
            order=0,
            preserve_range=True,
            anti_aliasing=False
        )

        images.append(resized_map)

    images = np.array(images, dtype=np.float32)

    # Normalize pixel values
    images = images / 2.0

    # Add channel dimension
    images = images.reshape(-1, 32, 32, 1)

    return images


print("Preparing training images...")

# Use the original labeled training and testing wafer maps.
# These variables must come from the official train/test split.
X_train_cnn = prepare_wafer_images(train_data["waferMap"])
X_test_cnn = prepare_wafer_images(test_data["waferMap"])

# Encode category labels
# ==========================================
# FIX CNN LABEL ENCODING
# ==========================================

def extract_label(value):
    return str(np.asarray(value).reshape(-1)[0]).strip()

# Extract actual string labels
train_labels = train_data["failureType"].apply(extract_label)
test_labels = test_data["failureType"].apply(extract_label)

# Encode labels
label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(train_labels)
y_test_encoded = label_encoder.transform(test_labels)

# Convert labels into one-hot encoding
y_train_cnn = to_categorical(y_train_encoded, num_classes=9)
y_test_cnn = to_categorical(y_test_encoded, num_classes=9)

print("\nClasses:", label_encoder.classes_)
print("Training labels:", y_train_cnn.shape)
print("Testing labels:", y_test_cnn.shape)

# Convert labels to one-hot encoding
y_train_cnn = to_categorical(y_train_encoded, num_classes=9)
y_test_cnn = to_categorical(y_test_encoded, num_classes=9)

print("\nCNN data preparation completed!")

print("Training images:", X_train_cnn.shape)
print("Testing images:", X_test_cnn.shape)
print("Training labels:", y_train_cnn.shape)
print("Testing labels:", y_test_cnn.shape)
print("Classes:", label_encoder.classes_)
# ==========================================
# CNN MODEL ARCHITECTURE
# ==========================================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    Input
)

print("\n========== BUILDING CNN MODEL ==========")

cnn_model = Sequential([
    Input(shape=(32, 32, 1)),

    # First convolution block
    Conv2D(32, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),

    # Second convolution block
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),

    # Third convolution block
    Conv2D(128, (3, 3), activation="relu", padding="same"),

    # Classification layers
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),

    # Nine wafer categories
    Dense(9, activation="softmax")
])

# Compile CNN
cnn_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
cnn_model.summary()

print("\nCNN model built successfully!")
print("\n========== CNN MODEL TRAINING ==========")
# ==========================================
# CNN MODEL TRAINING
# ==========================================

from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("\n========== CNN MODEL TRAINING ==========")

# Split training data into training and validation sets
X_cnn_train, X_cnn_val, y_cnn_train, y_cnn_val = train_test_split(
    X_train_cnn,
    y_train_cnn,
    test_size=0.20,
    random_state=42,
    stratify=y_train_encoded
)

# Calculate class weights using training labels only
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train_encoded),
    y=y_train_encoded
)

class_weights = dict(
    enumerate(class_weights_array)
)

print("\nClass Weights:")
for index, weight in class_weights.items():
    print(label_encoder.classes_[index], ":", round(weight, 3))

# Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Reduce learning rate when validation loss stops improving
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001
)

print("\nStarting CNN training...")

history = cnn_model.fit(
    X_cnn_train,
    y_cnn_train,
    epochs=15,
    batch_size=128,
    validation_data=(X_cnn_val, y_cnn_val),
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

print("\nCNN training completed!")\
# ==========================================
# CNN MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
import seaborn as sns
import matplotlib.pyplot as plt

print("\n========== CNN MODEL EVALUATION ==========")

# Evaluate on untouched test data
test_loss, test_accuracy = cnn_model.evaluate(
    X_test_cnn,
    y_test_cnn,
    batch_size=128,
    verbose=1
)

# Generate predictions
cnn_probabilities = cnn_model.predict(
    X_test_cnn,
    batch_size=128,
    verbose=1
)

cnn_predictions = np.argmax(cnn_probabilities, axis=1)

# Calculate actual metrics
cnn_accuracy = accuracy_score(
    y_test_encoded,
    cnn_predictions
)

cnn_macro_f1 = f1_score(
    y_test_encoded,
    cnn_predictions,
    average="macro"
)

print("\nCNN Test Accuracy:", round(cnn_accuracy * 100, 2), "%")
print("CNN Test Loss:", round(test_loss, 4))
print("CNN Macro F1:", round(cnn_macro_f1, 4))

# Classification report
print("\nCNN Classification Report:")

print(classification_report(
    y_test_encoded,
    cnn_predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test_encoded,
    cnn_predictions
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("CNN Wafer Defect Classification - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()

plt.savefig("cnn_confusion_matrix.png")
plt.show()

print("\nCNN evaluation completed!")
import os
import joblib

# Create models directory
os.makedirs("models", exist_ok=True)

# Save CNN model
cnn_model.save("models/wafer_cnn_model.keras")

# Save label encoder
joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

print("CNN model saved successfully!")
print("Label encoder saved successfully!")