import joblib
from sklearn.metrics import confusion_matrix, roc_auc_score

# 1. Đánh giá chi tiết mô hình tốt nhất trên tập Test
test_preds = best_titanic_model.predict(X_test)
test_probs = best_titanic_model.predict_proba(X_test)[:, 1]

print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))
print(f"Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
print(f"Test ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")

# 2. Lưu toàn bộ Pipeline (gồm cả Imputer, Scaler, OneHotEncoder và Model)
model_filename = "titanic_best_pipeline.pkl"
joblib.dump(best_titanic_model, model_filename)
print(f"\nĐã lưu pipeline hoàn chỉnh tại: {model_filename}")

# 3. Tải lại mô hình và dự đoán thử (bao gồm cả trường hợp thiếu Age / Embarked)
loaded_model = joblib.load(model_filename)

new_passengers = pd.DataFrame([
    # Hành khách 1: Nữ, khoang hạng 1, 28 tuổi, giá vé cao
    {"pclass": 1, "sex": "female", "age": 28.0, "sibsp": 0, "parch": 0, "fare": 120.0, "embarked": "C"},
    # Hành khách 2: Nam, khoang hạng 3, bị thiếu dữ liệu age và embarked (None)
    {"pclass": 3, "sex": "male", "age": None, "sibsp": 1, "parch": 0, "fare": 7.85, "embarked": None},
])

pred_labels = loaded_model.predict(new_passengers)
pred_probs = loaded_model.predict_proba(new_passengers)[:, 1]

for i, (label, prob) in enumerate(zip(pred_labels, pred_probs), start=1):
    status = "Sống sót (1)" if label == 1 else "Không qua khỏi (0)"
    print(f"Hành khách {i}: Dự đoán = {status} | Xác suất sống sót = {prob:.2%}")