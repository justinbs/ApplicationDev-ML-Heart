import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import json

DATA_PATH = Path("data/heart_failure_clinical_records_dataset.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True, parents=True)

# 1) Load data
df = pd.read_csv(DATA_PATH)

# 2) Separate target vs features
y = df["DEATH_EVENT"].astype(int).values
X = df.drop(columns=["DEATH_EVENT"])
feature_names = X.columns.tolist()

# 3) Split
X_train, X_val, y_train, y_val = train_test_split(
    X.values, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# 5) Class weights (imbalanced data)
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight = {int(c): w for c, w in zip(classes, weights)}

# 6) MLP model
def build_model(input_dim: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model

model = build_model(X_train.shape[1])

early = callbacks.EarlyStopping(
    monitor="val_auc", mode="max", patience=15, restore_best_weights=True
)

hist = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=16,
    class_weight=class_weight,
    callbacks=[early],
    verbose=1
)

# 7) Evaluate
val_probs = model.predict(X_val).ravel()
val_pred = (val_probs >= 0.5).astype(int)
print("\nAUC:", round(roc_auc_score(y_val, val_probs), 4))
print("Confusion Matrix:\n", confusion_matrix(y_val, val_pred))
print("\nClassification Report:\n", classification_report(y_val, val_pred, digits=4))

# 8) Save artifacts
model.save(MODEL_DIR / "heart_mlp.h5")
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

with open(MODEL_DIR / "training_history.json", "w") as f:
    json.dump({k: [float(x) for x in v] for k, v in hist.history.items()}, f)

with open(MODEL_DIR / "feature_names.txt", "w") as f:
    f.write("\n".join(feature_names))

print("\nSaved:")
print(" - models/heart_mlp.h5")
print(" - models/scaler.pkl")
print(" - models/training_history.json")
print(" - models/feature_names.txt")
