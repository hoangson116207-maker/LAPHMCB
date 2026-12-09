from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

for name, clf in models.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", clf),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    
    print(f"=== {name} ===")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f} | F1-score: {f1_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["Không qua khỏi (0)", "Sống sót (1)"], digits=4))