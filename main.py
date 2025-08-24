"""
import os, time
import numpy as np
import cv2

from sklearn.pipeline       import Pipeline
from sklearn.decomposition  import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import StandardScaler, LabelEncoder
from sklearn.naive_bayes    import GaussianNB
from sklearn.tree           import DecisionTreeClassifier, export_text
from sklearn.neural_network import MLPClassifier
from sklearn.metrics        import classification_report, confusion_matrix

import matplotlib.pyplot as plt
import pandas as pd

# Configuration
DATA_DIR     = "data_set/images"
IMAGE_SIZE   = (64, 64)
TEST_SIZE    = 0.2
RANDOM_STATE = 42
N_COMPONENTS = 100
SUMMARY_CSV  = "model_comparison_summary.csv"

def load_dataset(data_dir, image_size):
    X, y = [], []
    for label in sorted(os.listdir(data_dir)):
        cls_dir = os.path.join(data_dir, label)
        if not os.path.isdir(cls_dir): continue
        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith(('.jpg','png','jpeg')): continue
            path = os.path.join(cls_dir, fname)
            img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"[WARN] failed to read {path}")
                continue
            img = cv2.resize(img, image_size)
            X.append(img.flatten())
            y.append(label)
    return np.array(X), np.array(y)

def plot_cm(cm, classes, title):
    plt.figure(figsize=(6,5))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45)
    plt.yticks(ticks, classes)
    thresh = cm.max() / 2
    for i,j in np.ndindex(cm.shape):
        plt.text(j, i, cm[i,j],
                 ha="center",
                 color="white" if cm[i,j]>thresh else "black")
    plt.tight_layout()
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.show()

def main():
    # 1) Load
    X, y = load_dataset(DATA_DIR, IMAGE_SIZE)
    if X.size==0:
        print("[ERROR] No images found under", DATA_DIR); return

    # 2) Encode labels
    le       = LabelEncoder()
    y_enc    = le.fit_transform(y)
    classes  = le.classes_

    # 3) Split BEFORE preprocessing
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc,
        test_size=TEST_SIZE,
        stratify=y_enc,
        random_state=RANDOM_STATE
    )

    # 4) Build pipelines
    pipelines = {
        "Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
            ("clf",    GaussianNB())
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
            ("clf",    DecisionTreeClassifier(max_depth=20, random_state=RANDOM_STATE))
        ]),
        "MLP (256,128)": Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
            ("clf",    MLPClassifier(
                           hidden_layer_sizes=(256,128),
                           max_iter=600,
                           early_stopping=True,
                           random_state=RANDOM_STATE))
        ]),
    }

    # 5) Train, Predict, Evaluate
    summary = []
    for name, pipe in pipelines.items():
        print(f"\n=== {name} ===")
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        t_train = time.time() - t0

        t1 = time.time()
        y_pred = pipe.predict(X_te)
        t_pred = time.time() - t1

        rpt = classification_report(y_te, y_pred,
                                    target_names=classes,
                                    output_dict=True)
        print(classification_report(y_te, y_pred, target_names=classes))

        cm = confusion_matrix(y_te, y_pred)
        plot_cm(cm, classes, f"Confusion Matrix — {name}")

        # If decision tree, show top‐level rules:
        if name=="Decision Tree":
            dt = pipe.named_steps["clf"]
            feats = [f"p{i}" for i in range(pipe.named_steps["pca"].n_components_)]
            print("\nDecision Tree rules (depth ≤ 3):\n")
            print(export_text(dt, feature_names=feats, max_depth=3))

        summary.append({
            "Model":     name,
            "Accuracy":  round(rpt["accuracy"],4),
            "Precision": round(rpt["macro avg"]["precision"],4),
            "Recall":    round(rpt["macro avg"]["recall"],4),
            "F1-Score":  round(rpt["macro avg"]["f1-score"],4),
            "Train(s)":  round(t_train,2),
            "Pred(s)":   round(t_pred,2),
        })

    # 6) Final comparison
    df = pd.DataFrame(summary)
    print("\n=== Model Comparison ===")
    print(df.to_string(index=False))

    # 7) Save summary
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"\nSaved metrics to '{SUMMARY_CSV}'")

if __name__=="__main__":
    main()

 """















































import os
import numpy as np
import cv2
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# === CONFIGURATION ===
DATA_DIR = "data_set/images"
IMAGE_SIZE = (64, 64)
SAVE_SUMMARY = True
TEST_SIZE = 0.2
RANDOM_STATE = 42

# === STEP 1: Load and preprocess images ===
print("🔄 Loading and extracting HOG features...")
X, y = [], []
for label_name in sorted(os.listdir(DATA_DIR)):
    class_dir = os.path.join(DATA_DIR, label_name)
    if not os.path.isdir(class_dir):
        continue
    for filename in os.listdir(class_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            try:
                img_path = os.path.join(class_dir, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    print(f"⚠️ Skipped unreadable: {img_path}")
                    continue
                img_resized = cv2.resize(img, IMAGE_SIZE)
                hog_features = hog(img_resized, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
                X.append(hog_features)
                y.append(label_name)
            except Exception as e:
                print(f"⚠️ Error reading {img_path}: {e}")

X = np.array(X)
y = np.array(y)

if len(X) == 0:
    raise RuntimeError("❌ No images loaded. Please check your dataset path and format.")

print(f"✅ Loaded {len(X)} samples with {X.shape[1]} features each.")

# === STEP 2: Encode labels ===
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
class_names = label_encoder.classes_

# === STEP 3: Feature Scaling ===
print("🧪 Scaling features with StandardScaler...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === STEP 4: Skip PCA for better MLP performance ===
print("ℹ️ Skipping PCA entirely.")
X_final = X_scaled

# === STEP 5: Split dataset ===
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_encoded, test_size=TEST_SIZE, stratify=y_encoded, random_state=RANDOM_STATE
)

# === STEP 6: Define models with tuned Decision Tree ===
models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        splitter='best',
        criterion='entropy',
        random_state=RANDOM_STATE
    ),
    "MLP Classifier": MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        max_iter=2000,
        early_stopping=True,
        learning_rate_init=0.001,
        random_state=RANDOM_STATE
    )
}

# === STEP 7: Train & Evaluate Models ===
summary = []
for name, model in models.items():
    print(f"\n🚀 Training: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    summary.append({
        "Model": name,
        "Accuracy": round(report["accuracy"], 4),
        "Precision": round(report["macro avg"]["precision"], 4),
        "Recall": round(report["macro avg"]["recall"], 4),
        "F1-Score": round(report["macro avg"]["f1-score"], 4)
    })

# === STEP 8: Summary Table ===
print("\n📊 Final Model Comparison:")
summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))

# === STEP 9: Save Summary to CSV ===
if SAVE_SUMMARY:
    summary_df.to_csv("model_comparison_summary.csv", index=False)
    print("💾 Saved summary to 'model_comparison_summary.csv'")
