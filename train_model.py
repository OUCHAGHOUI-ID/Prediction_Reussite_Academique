"""Train the Streamlit academic-difficulty model using the local scikit-learn version."""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
RANDOM_STATE = 42


def main():
    # La cible est derivee de G3, mais G3 et absences ne seront jamais des entrees.
    df = pd.read_csv(DATA_PATH, sep=";")
    df["difficulty"] = (df["G3"] < 10).astype(int)
    y = df["difficulty"]
    X = df.drop(columns=["difficulty", "G3", "absences"])
    assert X.shape[1] == 31, f"31 variables attendues, {X.shape[1]} obtenues."

    # La stratification conserve la proportion des deux classes dans chaque lot.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Les types de colonnes viennent du train; les transformations sont apprises
    # dans le Pipeline pendant fit(X_train, y_train), jamais sur le jeu de test.
    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        column for column in X_train.columns if column not in numeric_features
    ]
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )

    # Le test ne sert qu'a l'evaluation finale, apres l'entrainement.
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print(f"Python: {__import__('sys').version.split()[0]}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"Variables d'entree: {X.shape[1]} (G3 et absences exclues)")
    print(f"Taille train/test: {len(X_train)}/{len(X_test)}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"Rappel   : {recall_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"F1       : {f1_score(y_test, y_pred, zero_division=0):.3f}")
    print("Matrice de confusion [[TN, FP], [FN, TP]]:")
    print(matrix)
    print("\nReference du notebook: accuracy 0.949, precision 0.958, rappel 0.885, F1 0.920")
    print("Matrice de confusion attendue: [[52, 1], [3, 23]]")
    if matrix.tolist() != [[52, 1], [3, 23]]:
        print(
            "Ecart a la reference: ne modifiez pas les parametres sur le test. "
            "Verifiez les donnees, l'ordre des 31 colonnes, le split (seed 42, "
            "stratify) et la version de scikit-learn; les versions peuvent "
            "modifier legerement l'optimisation numerique."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nPipeline sauvegarde dans: {MODEL_PATH}")
    print(f"feature_names_in_: {len(model.feature_names_in_)} colonnes")
    assert len(model.feature_names_in_) == 31
    assert "G3" not in model.feature_names_in_
    assert "absences" not in model.feature_names_in_


if __name__ == "__main__":
    main()
