import pandas as pd
import matplotlib.pyplot as plt
import shap
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# 1. Veri setini yükleme
df = pd.read_excel("student/student-por.xlsx")

print("Veri seti boyutu:", df.shape)


# 2. Hedef değişkeni oluşturma
df["risk"] = (df["G3"] < 10).astype(int)


# 3. G1, G2 ve G3 değişkenlerini çıkarma
X = df.drop(columns=["G1", "G2", "G3", "risk"])
y = df["risk"]


# 4. Kategorik ve sayısal değişkenleri ayırma
categorical_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_cols = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


# 5. Veri ön işleme
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_cols),
        ("num", "passthrough", numeric_cols)
    ]
)


# 6. Eğitim ve test verilerini ayırma
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 7. Sınıf dengesizliğini hesaplama
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()


# 8. XGBoost modeli
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42
    ))
])


# 9. Modeli eğitme
model.fit(X_train, y_train)
# 10. Değişken önem analizi

classifier = model.named_steps["classifier"]

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_values = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Degisken": feature_names,
    "Onem": importance_values
})

importance_df = importance_df.sort_values(
    by="Onem",
    ascending=False
)

print("\nEN ÖNEMLİ 15 DEĞİŞKEN")

print(importance_df.head(15).to_string(index=False))


# Grafik oluşturma

top_features = importance_df.head(15).sort_values(
    by="Onem"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Degisken"],
    top_features["Onem"]
)

plt.xlabel("Değişken Önemi")
plt.ylabel("Değişkenler")
plt.title("XGBoost - Değişken Önem Analizi")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()


# 10. Tahmin yapma
y_pred = model.predict(X_test)


# 11. Model sonuçları
print("\nMODEL PERFORMANSI")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# 12. SHAP Analizi

# Ön işlenmiş verileri elde etme
X_test_transformed = model.named_steps[
    "preprocessor"
].transform(X_test)

# SHAP açıklayıcısını oluşturma
explainer = shap.TreeExplainer(
    model.named_steps["classifier"]
)

# SHAP değerlerini hesaplama
shap_values = explainer.shap_values(
    X_test_transformed
)

print("\nSHAP analizi tamamlandı!")
# 13. SHAP Summary Plot

X_test_df = pd.DataFrame(
    X_test_transformed,
    columns=feature_names
)

shap.summary_plot(
    shap_values,
    X_test_df,
    show=False
)

plt.title("SHAP - Genel Değişken Etki Analizi")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=300)
plt.show()
# 14. SHAP Bar Plot

shap.summary_plot(
    shap_values,
    X_test_df,
    plot_type="bar",
    show=False
)

plt.title("SHAP - Ortalama Değişken Etkisi")
plt.tight_layout()
plt.savefig("shap_bar.png", dpi=300)
plt.show()
# 15. SHAP Dependence Plot

shap.dependence_plot(
    "num__studytime",
    shap_values,
    X_test_df,
    show=False
)

plt.title("SHAP - Çalışma Süresinin Başarısızlık Riskine Etkisi")
plt.tight_layout()
plt.savefig("shap_studytime.png", dpi=300)
plt.show()
# 16. SHAP Waterfall Plot (Tekil Riskli Öğrenci Açıklaması)

# Test setinde gerçekte riskli olup modelin de riskli tahmin ettiği ilk öğrenciyi bulma
riskli_indeksler = np.where((y_test.values == 1) & (y_pred == 1))[0]
ornek_index = riskli_indeksler[0]

# Waterfall plot için Explanation nesnesi oluşturma
explanation = shap.Explanation(
    values=shap_values[ornek_index],
    base_values=explainer.expected_value,
    data=X_test_df.iloc[ornek_index].values,
    feature_names=X_test_df.columns.tolist()
)

plt.figure(figsize=(10, 6))
shap.waterfall_plot(explanation, max_display=10, show=False)
plt.title(f"SHAP Waterfall - Örnek Riskli Öğrenci (Test İndeksi: {ornek_index})")
plt.tight_layout()
plt.savefig("shap_waterfall_riskli.png", dpi=300, bbox_inches="tight")
plt.show()
# 17. Arayüz (Streamlit) İçin Model ve Varsayılan Değerleri Kaydetme
import joblib

# Arayüzde kullanıcının girmediği diğer 20+ özellik için veri setinin en sık/ortalama değerlerini saklıyoruz
varsayilan_degerler = {}
for col in X.columns:
    if col in categorical_cols:
        varsayilan_degerler[col] = X[col].mode()[0]
    else:
        varsayilan_degerler[col] = float(X[col].median())

kayit_paketi = {
    "model": model,
    "feature_names": feature_names,
    "varsayilan_degerler": varsayilan_degerler
}

joblib.dump(kayit_paketi, "egitilmis_model.pkl")
print("\nModel ve arayüz verileri 'egitilmis_model.pkl' olarak başarıyla kaydedildi!")