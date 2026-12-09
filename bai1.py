import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Nạp dữ liệu Titanic thật (có thể đổi thành pd.read_csv("titanic.csv") nếu dùng file local)
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

# Chọn các đặc trưng quan trọng và biến mục tiêu
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target = "survived"
df = df[features + [target]].copy()

# 2. EDA: Kiểm tra kích thước, giá trị thiếu (age, embarked) và phân bố nhãn
print("Kích thước dữ liệu:", df.shape)
print("\nSố lượng giá trị thiếu (Missing Values):\n", df.isna().sum())
print("\nTỷ lệ sống sót (0: Tử vong, 1: Sống sót):\n", df[target].value_counts(normalize=True).round(4))

# 3. Chia tập Train / Test (80% / 20%) có phân tầng theo survived
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Xây dựng Pipeline tiền xử lý:
# - Biến số (age, fare, sibsp, parch): Điền thiếu bằng median -> Chuẩn hóa StandardScaler
# - Biến phân loại (pclass, sex, embarked): Điền thiếu bằng mode -> Mã hóa OneHotEncoder
num_cols = ["age", "sibsp", "parch", "fare"]
cat_cols = ["pclass", "sex", "embarked"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols),
])

# Kiểm tra đầu ra sau tiền xử lý
X_train_processed = preprocessor.fit_transform(X_train)
print("\nSố chiều đặc trưng sau tiền xử lý:", X_train_processed.shape)