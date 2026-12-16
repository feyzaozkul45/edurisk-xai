from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import shap
import joblib
import os

app = Flask(__name__)

paket = joblib.load("egitilmis_model.pkl")
model = paket["model"]
feature_names = paket["feature_names"]
varsayilan_degerler = paket["varsayilan_degerler"]

TR_ISIMLER = {
    "num__failures": "Geçmiş Başarısızlık Sayısı",
    "cat__higher_no": "Üniversite Hedefi: Yok",
    "cat__higher_yes": "Üniversite Hedefi: Var",
    "num__absences": "Devamsızlık (Gün)",
    "num__studytime": "Haftalık Çalışma Süresi",
    "cat__school_GP": "Okul: Gabriel Pereira (GP)",
    "cat__school_MS": "Okul: Mousinho da Silveira (MS)",
    "cat__famsup_no": "Aile Eğitim Desteği: Yok",
    "cat__famsup_yes": "Aile Eğitim Desteği: Var",
    "num__Fedu": "Baba Eğitim Düzeyi",
    "num__Medu": "Anne Eğitim Düzeyi",
    "num__goout": "Sosyal Dışarı Çıkma Sıklığı",
    "num__Walc": "Hafta Sonu Alkol Tüketimi",
    "num__famrel": "Aile İlişkileri Kalitesi",
    "cat__guardian_mother": "Vasi: Anne",
    "cat__guardian_father": "Vasi: Baba",
    "cat__nursery_no": "Anaokulu Eğitimi: Yok",
    "cat__reason_home": "Okul Tercihi: Eve Yakınlık",
    "cat__reason_course": "Okul Tercihi: Ders Programı",
    "cat__address_R": "Adres: Kırsal Bölge",
    "num__freetime": "Boş Zaman Süresi"
}

def turkcelestir(kod):
    return TR_ISIMLER.get(kod, kod.replace("num__", "").replace("cat__", ""))

def eylem_onerisi_uret(etki_dict, tahmin):
    if tahmin == 0:
        return [
            {"baslik": "Durum Stabil", "detay": "Öğrencinin mevcut çalışma alışkanlıkları ve aile desteği akademik başarıyı desteklemektedir.", "tip": "safe"},
            {"baslik": "Rutin İzleme", "detay": "Mevcut haftalık çalışma düzeninin sürdürülmesi ve dönem içi devamsızlık takibi yeterlidir.", "tip": "safe"}
        ]
    oneriler = []
    if etki_dict.get("num__failures", 0) > 0.1:
        oneriler.append({"baslik": "Akademik Telafi Programı", "detay": "Geçmiş dönem başarısızlıkları temel risk kaynağıdır; öğrenciye birebir etüt veya akran mentorluğu planlanmalıdır.", "tip": "risk"})
    if etki_dict.get("cat__higher_no", 0) > 0.1:
        oneriler.append({"baslik": "Kariyer ve Hedef Rehberliği", "detay": "Yükseköğrenim hedefi eksikliği motivasyonu düşürmektedir; rehberlik servisi ile bireysel hedef görüşmesi yapılmalıdır.", "tip": "risk"})
    if etki_dict.get("num__absences", 0) > 0.05:
        oneriler.append({"baslik": "Devamsızlık Erken Müdahalesi", "detay": "Yüksek devamsızlık başarısızlık olasılığını artırmaktadır; veli ile iletişime geçilerek devamsızlık nedenleri incelenmelidir.", "tip": "risk"})
    if etki_dict.get("num__studytime", 0) > 0.05:
        oneriler.append({"baslik": "Çalışma Alışkanlığı Planı", "detay": "Haftalık çalışma süresi yetersizdir; öğrenciye haftalık en az 5 saatlik yapılandırılmış ders çalışma çizelgesi oluşturulmalıdır.", "tip": "risk"})
    if etki_dict.get("num__Medu", 0) > 0.05 or etki_dict.get("num__Fedu", 0) > 0.05 or etki_dict.get("cat__famsup_no", 0) > 0.05:
        oneriler.append({"baslik": "Ev İçi Öğrenme Desteği", "detay": "Aile içi akademik destek sınırlı görünmektedir; okul etüt merkezi ve kaynak desteği devreye alınmalıdır.", "tip": "risk"})
    if not oneriler:
        oneriler.append({"baslik": "Çoklu Davranışsal Takip", "detay": "Birden fazla ikincil faktör risk oluşturmaktadır; sınıf rehber öğretmeni tarafından aylık izleme yapılmalıdır.", "tip": "risk"})
    return oneriler

def tek_ogrenci_analiz_et(girdi_sozlugu):
    tam_veri = varsayilan_degerler.copy()
    tam_veri.update(girdi_sozlugu)
    df_tek = pd.DataFrame([tam_veri])

    tahmin = int(model.predict(df_tek)[0])
    olasilik = round(float(model.predict_proba(df_tek)[0][1] * 100), 1)

    g_trans = model.named_steps["preprocessor"].transform(df_tek)
    g_trans_df = pd.DataFrame(g_trans, columns=feature_names)
    explainer = shap.TreeExplainer(model.named_steps["classifier"])
    shap_vals = explainer.shap_values(g_trans_df)[0]

    etki_dict = dict(zip(feature_names, shap_vals))
    etki_serisi = pd.Series(shap_vals, index=feature_names)
    top10_idx = etki_serisi.abs().sort_values(ascending=False).head(10).index
    top10 = etki_serisi[top10_idx].sort_values(ascending=True)

    shap_listesi = [
        {"etiket": turkcelestir(k), "deger": round(float(v), 3)}
        for k, v in top10.items()
    ]

    return {
        "tahmin": tahmin,
        "olasilik": olasilik,
        "shap": shap_listesi,
        "oneriler": eylem_onerisi_uret(etki_dict, tahmin)
    }

@app.route("/")
def ana_sayfa():
    return render_template("index.html")

@app.route("/api/tekil-analiz", methods=["POST"])
def api_tekil():
    return jsonify(tek_ogrenci_analiz_et(request.json))

@app.route("/api/referans-veri", methods=["GET"])
def api_referans():
    if not os.path.exists("student/student-por.xlsx"):
        return jsonify({"hata": "Referans veri bulunamadı"}), 404
    df = pd.read_excel("student/student-por.xlsx")
    return jsonify(veri_seti_isle(df))

@app.route("/api/dosya-yukle", methods=["POST"])
def api_dosya():
    dosya = request.files.get("file")
    if not dosya:
        return jsonify({"hata": "Dosya seçilmedi"}), 400
    df = pd.read_csv(dosya) if dosya.filename.endswith(".csv") else pd.read_excel(dosya)
    return jsonify(veri_seti_isle(df))

def veri_seti_isle(df):
    girdi = df.drop(columns=[c for c in ["G1", "G2", "G3", "risk"] if c in df.columns]).copy()
    for col, val in varsayilan_degerler.items():
        if col not in girdi.columns:
            girdi[col] = val
    girdi = girdi[list(varsayilan_degerler.keys())]

    tahminler = model.predict(girdi)
    olasiliklar = np.round(model.predict_proba(girdi)[:, 1] * 100, 1)

    # Global SHAP ortalama mutlak etki (Tüm veri kümesi için)
    g_trans = model.named_steps["preprocessor"].transform(girdi)
    explainer = shap.TreeExplainer(model.named_steps["classifier"])
    tum_shap = explainer.shap_values(g_trans)
    global_onem = pd.Series(np.abs(tum_shap).mean(axis=0), index=feature_names).sort_values(ascending=False).head(12)
    global_shap_list = [{"etiket": turkcelestir(k), "deger": round(float(v), 3)} for k, v in global_onem.items()]

    kayitlar = []
    for i in range(len(df)):
        satir = girdi.iloc[i].to_dict()
        kayitlar.append({
            "id": f"OGR-{i+1:03d}",
            "risk_durumu": "Yüksek Risk" if tahminler[i] == 1 else "Düşük Risk",
            "olasilik": float(olasiliklar[i]),
            "school": str(satir.get("school", "GP")),
            "failures": int(satir.get("failures", 0)),
            "studytime": int(satir.get("studytime", 2)),
            "absences": int(satir.get("absences", 0)),
            "higher": str(satir.get("higher", "yes")),
            "Medu": int(satir.get("Medu", 2)),
            "Fedu": int(satir.get("Fedu", 2)),
            "famsup": str(satir.get("famsup", "yes")),
            "goout": int(satir.get("goout", 3)),
            "Walc": int(satir.get("Walc", 1))
        })

    ortalamalar = {
        "studytime": round(float(girdi["studytime"].mean()), 2),
        "failures": round(float(girdi["failures"].mean()), 2),
        "absences": round(float(girdi["absences"].mean()), 2),
        "Medu": round(float(girdi["Medu"].mean()), 2),
        "Fedu": round(float(girdi["Fedu"].mean()), 2),
        "goout": round(float(girdi["goout"].mean()), 2)
    }

    return {
        "toplam": len(kayitlar),
        "yuksek_risk": int((tahminler == 1).sum()),
        "dusuk_risk": int((tahminler == 0).sum()),
        "ort_olasilik": round(float(olasiliklar.mean()), 1),
        "ortalamalar": ortalamalar,
        "global_shap": global_shap_list,
        "kayitlar": kayitlar
    }

if __name__ == "__main__":
    app.run(debug=True, port=5000)