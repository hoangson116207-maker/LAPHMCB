from sklearn.model_selection import GridSearchCV

rf_pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(random_state=42)),
])

# Tinh chỉnh độ sâu cây để tránh overfitting trên tập Titanic vốn có kích thước nhỏ (891 dòng)
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [4, 6, 8, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

print("Bộ siêu tham số tối ưu:", grid_search.best_params_)
print(f"Điểm F1 trung bình (5-Fold CV): {grid_search.best_score_:.4f}")
best_titanic_model = grid_search.best_estimator_