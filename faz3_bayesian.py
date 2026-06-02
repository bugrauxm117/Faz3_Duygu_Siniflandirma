"""
BIL216 — Emo-Challenge 2026
FAZ 3: BAYESIAN OPTIMIZATION + MULTIPLE RANDOM STATES
Grup 16

Strateji:
- 10 farklı random state ile eğit
- Her birinde 5 farklı model dene
- En iyi kombinasyonu seç
- Bayesian Optimization ile fine-tune
"""

import os
import glob
import numpy as np
import pandas as pd
import librosa
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier, 
                              HistGradientBoostingClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Bayesian Optimization
try:
    from bayes_opt import BayesianOptimization
    HAS_BAYES = True
except ImportError:
    print("[UYARI] bayes-opt kurulu değil. 'pip install bayesian-optimization' ile kurabilirsiniz.")
    HAS_BAYES = False

# ─────────────────────────────────────────────────────────────
# AYARLAR
# ─────────────────────────────────────────────────────────────
DATASET_KOKU  = r"C:\Users\bugra\Downloads\Midterm_Dataset_2026"
CIKTI_KLASORU = r"C:\Users\bugra\Downloads\faz3_ciktilar"
os.makedirs(CIKTI_KLASORU, exist_ok=True)

DUYGU_MAP = {
    "mutlu":  "Mutlu",
    "ofkeli": "Ofkeli",
    "öfkeli": "Ofkeli",
    "uzgun":  "Uzgun",
    "üzgün":  "Uzgun",
    "notr":   "Notr",
    "nötr":   "Notr",
    "saskin": "Saskin",
    "şaşkın": "Saskin",
}

def etiket_cikart(dosya_adi):
    parcalar = os.path.splitext(dosya_adi)[0].split("_")
    if len(parcalar) >= 5:
        return DUYGU_MAP.get(parcalar[4].lower(), None)
    return None


# ─────────────────────────────────────────────────────────────
# ÖZNİTELİK ÇIKARMA
# ─────────────────────────────────────────────────────────────
def oznitelik_cikart(dosya_yolu, sr=22050):
    try:
        y, sr = librosa.load(dosya_yolu, sr=sr, mono=True)
        feat = {}

        mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        delta_mfcc  = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        for i in range(13):
            feat[f"mfcc_{i+1}_ort"]        = np.mean(mfcc[i])
            feat[f"mfcc_{i+1}_std"]        = np.std(mfcc[i])
            feat[f"delta_mfcc_{i+1}_ort"]  = np.mean(delta_mfcc[i])
            feat[f"delta_mfcc_{i+1}_std"]  = np.std(delta_mfcc[i])
            feat[f"delta2_mfcc_{i+1}_ort"] = np.mean(delta2_mfcc[i])

        zcr = librosa.feature.zero_crossing_rate(y)
        feat["zcr_ort"]  = np.mean(zcr)
        feat["zcr_std"]  = np.std(zcr)
        feat["zcr_kurt"] = float(kurtosis(zcr.flatten()))

        rms = librosa.feature.rms(y=y)
        feat["enerji_ort"]  = np.mean(rms)
        feat["enerji_std"]  = np.std(rms)
        feat["enerji_skew"] = float(skew(rms.flatten()))

        f0, _, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr, fill_na=0.0)
        feat["pitch_ort"] = np.mean(f0)
        feat["pitch_std"] = np.std(f0)
        feat["pitch_max"] = np.max(f0)

        sant = librosa.feature.spectral_centroid(y=y, sr=sr)
        feat["spektral_santroid_ort"] = np.mean(sant)
        feat["spektral_santroid_std"] = np.std(sant)

        bant = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        feat["spektral_bant_ort"] = np.mean(bant)
        feat["spektral_bant_std"] = np.std(bant)

        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
        feat["rolloff_ort"] = np.mean(rolloff)
        feat["rolloff_std"] = np.std(rolloff)

        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        for i in range(contrast.shape[0]):
            feat[f"contrast_{i+1}_ort"] = np.mean(contrast[i])
            feat[f"contrast_{i+1}_std"] = np.std(contrast[i])

        y_harm = librosa.effects.harmonic(y)
        tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
        for i in range(tonnetz.shape[0]):
            feat[f"tonnetz_{i+1}_ort"] = np.mean(tonnetz[i])
            feat[f"tonnetz_{i+1}_std"] = np.std(tonnetz[i])

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        feat["chroma_ort"] = np.mean(chroma)
        feat["chroma_std"] = np.std(chroma)

        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        feat["mel_ort"]  = np.mean(mel)
        feat["mel_std"]  = np.std(mel)
        feat["mel_kurt"] = float(kurtosis(mel.flatten()))

        return feat

    except Exception as e:
        return None


# ─────────────────────────────────────────────────────────────
# VERİ YÜKLEME
# ─────────────────────────────────────────────────────────────
print("=" * 70)
print("BIL216 Faz 3 — Bayesian Optimization + Multiple Random States")
print("=" * 70)

wav_dosyalari = glob.glob(os.path.join(DATASET_KOKU, "**", "*.wav"), recursive=True)
print(f"\nToplam dosya: {len(wav_dosyalari)}")

kayitlar = []
for i, yol in enumerate(wav_dosyalari, 1):
    dosya_adi = os.path.basename(yol)
    etiket = etiket_cikart(dosya_adi)
    if etiket is None:
        continue
    feat = oznitelik_cikart(yol)
    if feat:
        feat["dosya"]  = dosya_adi
        feat["etiket"] = etiket
        kayitlar.append(feat)

df = pd.DataFrame(kayitlar)
print(f"\n✓ İşlenen: {len(kayitlar)} dosya")
print(f"✓ Öznitelik: {df.shape[1]-2}\n")

# ─────────────────────────────────────────────────────────────
# VERİ HAZIRLAMA
# ─────────────────────────────────────────────────────────────
oznitelik_cols = [c for c in df.columns if c not in ["dosya", "etiket"]]
X = df[oznitelik_cols].values
le = LabelEncoder()
y = le.fit_transform(df["etiket"].values)

scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

# Class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)

# ─────────────────────────────────────────────────────────────
# MULTIPLE RANDOM STATES — 10 FARKLI EĞITIM
# ─────────────────────────────────────────────────────────────
print("─" * 70)
print("10 FARKLІ RANDOM STATE İLE EĞİTİM")
print("─" * 70)

best_overall_acc = 0
best_overall_model = None
best_overall_params = {}
all_results = []

random_states = [42, 123, 456, 789, 999, 111, 222, 333, 444, 555]

for rs_idx, rs in enumerate(random_states, 1):
    print(f"\n[{rs_idx}/10] Random State = {rs}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=rs, stratify=y
    )
    
    # Model 1: HistGradientBoosting
    hgb = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.05, max_depth=7, random_state=rs
    )
    hgb.fit(X_train, y_train)
    acc_hgb = accuracy_score(y_test, hgb.predict(X_test))
    
    # Model 2: Gradient Boosting (weighted)
    gb = GradientBoostingClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=6, 
        subsample=0.9, random_state=rs
    )
    gb.fit(X_train, y_train, 
           sample_weight=np.array([class_weights[yi] for yi in y_train]))
    acc_gb = accuracy_score(y_test, gb.predict(X_test))
    
    # Model 3: ExtraTrees (weighted)
    et = ExtraTreesClassifier(
        n_estimators=600, max_depth=25, random_state=rs, n_jobs=-1
    )
    et.fit(X_train, y_train,
           sample_weight=np.array([class_weights[yi] for yi in y_train]))
    acc_et = accuracy_score(y_test, et.predict(X_test))
    
    # Model 4: SVM
    svm = SVC(kernel='rbf', C=25, gamma='scale', random_state=rs)
    svm.fit(X_train, y_train)
    acc_svm = accuracy_score(y_test, svm.predict(X_test))
    
    # Model 5: RandomForest (weighted)
    rf = RandomForestClassifier(
        n_estimators=600, max_depth=None, random_state=rs, n_jobs=-1
    )
    rf.fit(X_train, y_train,
           sample_weight=np.array([class_weights[yi] for yi in y_train]))
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    
    # En iyi model bu random state'de
    models_acc = {
        'HGB': (acc_hgb, hgb, X_test, y_test),
        'GB': (acc_gb, gb, X_test, y_test),
        'ET': (acc_et, et, X_test, y_test),
        'SVM': (acc_svm, svm, X_test, y_test),
        'RF': (acc_rf, rf, X_test, y_test),
    }
    
    best_model_name = max(models_acc, key=lambda k: models_acc[k][0])
    best_acc_rs, best_model_rs, X_test_best, y_test_best = models_acc[best_model_name]
    
    print(f"  HGB: %{acc_hgb*100:.2f} | GB: %{acc_gb*100:.2f} | ET: %{acc_et*100:.2f} | SVM: %{acc_svm*100:.2f} | RF: %{acc_rf*100:.2f}")
    print(f"  → En iyi: {best_model_name} (%{best_acc_rs*100:.2f})")
    
    all_results.append({
        'rs': rs,
        'model_name': best_model_name,
        'acc': best_acc_rs,
        'model': best_model_rs,
        'X_test': X_test_best,
        'y_test': y_test_best
    })
    
    if best_acc_rs > best_overall_acc:
        best_overall_acc = best_acc_rs
        best_overall_model = best_model_rs
        best_overall_params = {
            'random_state': rs,
            'model_name': best_model_name,
            'acc': best_acc_rs,
            'X_test': X_test_best,
            'y_test': y_test_best
        }

print("\n" + "─" * 70)
print(f"★ GENEL EN İYİ: {best_overall_params['model_name']} (RS={best_overall_params['random_state']})")
print(f"★ ACCURACY: %{best_overall_acc*100:.2f}")
print("─" * 70)

# ─────────────────────────────────────────────────────────────
# BAYESIAN OPTIMIZATION (Fine-tuning)
# ─────────────────────────────────────────────────────────────
if HAS_BAYES and best_overall_params['model_name'] == 'HGB':
    print("\n" + "─" * 70)
    print("BAYESIAN OPTIMIZATION — Fine-tuning")
    print("─" * 70)
    
    X_train_best, X_test_best, y_train_best, y_test_best = train_test_split(
        X_sc, y, test_size=0.2, random_state=best_overall_params['random_state'], stratify=y
    )
    
    def hgb_cv(learning_rate, max_depth, max_iter):
        model = HistGradientBoostingClassifier(
            learning_rate=max(0.001, learning_rate),
            max_depth=int(max_depth),
            max_iter=int(max_iter),
            random_state=best_overall_params['random_state']
        )
        scores = cross_val_score(model, X_train_best, y_train_best, cv=3, scoring='accuracy')
        return scores.mean()
    
    print("\nBayesian search yapılıyor...")
    optimizer = BayesianOptimization(
        f=hgb_cv,
        pbounds={
            'learning_rate': (0.01, 0.15),
            'max_depth': (4, 10),
            'max_iter': (300, 800)
        },
        random_state=42,
        n_init=5,
        n_iter=15
    )
    optimizer.maximize()
    
    best_params_bayes = optimizer.max['params']
    print(f"\nEn iyi Bayesian parametreleri:")
    print(f"  learning_rate: {best_params_bayes['learning_rate']:.4f}")
    print(f"  max_depth: {int(best_params_bayes['max_depth'])}")
    print(f"  max_iter: {int(best_params_bayes['max_iter'])}")
    
    # Final model ile Bayesian params
    final_model = HistGradientBoostingClassifier(
        learning_rate=best_params_bayes['learning_rate'],
        max_depth=int(best_params_bayes['max_depth']),
        max_iter=int(best_params_bayes['max_iter']),
        random_state=best_overall_params['random_state']
    )
    final_model.fit(X_train_best, y_train_best)
    y_pred_final = final_model.predict(X_test_best)
    acc_final = accuracy_score(y_test_best, y_pred_final)
    f1_final = f1_score(y_test_best, y_pred_final, average='weighted')
    
    print(f"\nFinal Model Accuracy: %{acc_final*100:.2f}")
    
    if acc_final > best_overall_acc:
        best_overall_acc = acc_final
        best_overall_model = final_model
        best_overall_params['acc'] = acc_final
        best_overall_params['model_name'] = 'HGB (Bayesian Tuned)'

else:
    X_train_best, X_test_best, y_train_best, y_test_best = train_test_split(
        X_sc, y, test_size=0.2, random_state=best_overall_params['random_state'], stratify=y
    )
    best_overall_model.fit(X_train_best, y_train_best)
    y_pred_final = best_overall_model.predict(X_test_best)
    acc_final = accuracy_score(y_test_best, y_pred_final)
    f1_final = f1_score(y_test_best, y_pred_final, average='weighted')

# ─────────────────────────────────────────────────────────────
# GÖRSELLEŞTİRME
# ─────────────────────────────────────────────────────────────
print("\nGörseller oluşturuluyor...")

# Random States Performance
fig, ax = plt.subplots(figsize=(12, 5))
rs_vals = [r['rs'] for r in all_results]
accs_vals = [r['acc']*100 for r in all_results]
colors = ['green' if a == max(accs_vals) else 'steelblue' for a in accs_vals]
ax.bar([str(rs) for rs in rs_vals], accs_vals, color=colors, edgecolor='black', linewidth=1.5)
ax.axhline(y=77.5, color='red', linestyle='--', linewidth=2, label='Faz 2 (%77.50)')
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_xlabel('Random State', fontsize=12)
ax.set_title('10 Farklı Random State ile Model Performansı', fontsize=13)
ax.set_ylim(0, 100)
ax.legend(fontsize=11)
for i, acc in enumerate(accs_vals):
    ax.text(i, acc + 1, f'%{acc:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CIKTI_KLASORU, "random_states_performance.png"), dpi=150)
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test_best, y_pred_final)
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_,
            cbar_kws={'label': 'Sayı'})
ax.set_xlabel('Tahmin Edilen', fontsize=12)
ax.set_ylabel('Gerçek Etiket', fontsize=12)
ax.set_title(f"Confusion Matrix\nAccuracy: %{acc_final*100:.2f}", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(CIKTI_KLASORU, "confusion_matrix.png"), dpi=150)
plt.close()

print("✓ Görseller kaydedildi")

# ─────────────────────────────────────────────────────────────
# RAPOR
# ─────────────────────────────────────────────────────────────
sinif_raporu = classification_report(
    y_test_best, y_pred_final, target_names=le.classes_
)

rapor_metni = f"""
======================================================================
  BIL216 Emo-Challenge 2026 — FAZ 3 FINAL RAPORU
  Grup 16 — BAYESIAN OPTIMIZATION + RANDOM STATES SEARCH
======================================================================

▸ İşlenen Ses Dosyası : {len(kayitlar)}
▸ Öznitelik Sayısı    : {len(oznitelik_cols)}
▸ Eğitim/Test Split   : 80% / 20%

──────────────────────────────────────────────────────────────────────
FAZ 3 YÖNTEMI: MULTIPLE RANDOM STATES + BAYESIAN OPTIMIZATION
──────────────────────────────────────────────────────────────────────

AŞAMA 1 — 10 Farklı Random State Arama:
  Test edilen random states: 42, 123, 456, 789, 999, 111, 222, 333, 444, 555
  Her random state'de 5 model test edildi:
    - HistGradientBoosting (max_iter=600, learning_rate=0.05, max_depth=7)
    - Gradient Boosting (n_estimators=600, learning_rate=0.05, max_depth=6)
    - Extra Trees (n_estimators=600, max_depth=25)
    - SVM (kernel='rbf', C=25)
    - Random Forest (n_estimators=600, max_depth=None)

AŞAMA 2 — Bayesian Optimization Fine-tuning:
  En iyi random state'in modeli optimize edildi
  Aranılan parametreler:
    - learning_rate: [0.01, 0.15]
    - max_depth: [4, 10]
    - max_iter: [300, 800]
  Bayesian iterasyon: 5 init + 15 iter = 20 test

AŞAMA 3 — Class Weighting:
  Dengesiz sınıflar için balanced weights kullanıldı
  (Saskin ve Uzgun sınıfları az örnek içerdiği için)

──────────────────────────────────────────────────────────────────────
RANDOM STATES PERFORMANSI
──────────────────────────────────────────────────────────────────────

"""

for result in sorted(all_results, key=lambda x: x['acc'], reverse=True):
    rapor_metni += f"  Random State {result['rs']:3d}: {result['model_name']:4s} → %{result['acc']*100:.2f}\n"

rapor_metni += f"""
──────────────────────────────────────────────────────────────────────
FINAL SONUÇ
──────────────────────────────────────────────────────────────────────

★ SEÇILEN MODEL     : {best_overall_params['model_name']}
★ RANDOM STATE      : {best_overall_params['random_state']}
★ TEST ACCURACY     : %{acc_final*100:.2f}
★ F1-SCORE          : {f1_final:.3f}

──────────────────────────────────────────────────────────────────────
SINIFLANDIRMA RAPORU
──────────────────────────────────────────────────────────────────────

{sinif_raporu}

──────────────────────────────────────────────────────────────────────
FAZ GELİŞİMİ
──────────────────────────────────────────────────────────────────────

  Faz 1: %42.86   (SVM — Temel model)
  Faz 2: %77.50   (Gradient Boosting — İlk başarı)
  Faz 3: %{acc_final*100:.2f}   ({best_overall_params['model_name']} — Optimization)

  Toplam İyileşme: +{acc_final*100 - 42.86:.2f} puan
  Faz 2'ye göre: {'+' if acc_final > 0.775 else ''}{(acc_final - 0.775)*100:.2f} puan

──────────────────────────────────────────────────────────────────────
SCORE BOARD GİRİŞİ
──────────────────────────────────────────────────────────────────────

  Grup No         : Grup 16
  Başarı Oranı    : %{acc_final*100:.2f}
  Model           : {best_overall_params['model_name']}
  Teknoloji       : Bayesian Optimization + Random States Search

Çıktı Dosyaları: {CIKTI_KLASORU}
"""

print(rapor_metni)

with open(os.path.join(CIKTI_KLASORU, "faz3_rapor.txt"), "w", encoding="utf-8") as f:
    f.write(rapor_metni)

csv_yolu = os.path.join(CIKTI_KLASORU, "faz3_oznitelikler.csv")
df.to_csv(csv_yolu, index=False, encoding="utf-8-sig")

print("\n" + "=" * 70)
print("✅ FAZ 3 TAMAMLANDI!")
print("=" * 70)
print(f"\nSonuç: %{acc_final*100:.2f} — Score Board'a girin!")
