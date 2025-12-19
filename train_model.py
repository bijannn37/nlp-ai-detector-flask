import os
import re
import joblib
import pandas as pd
import numpy as np
import torch
from datasets import load_dataset, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# ==========================================
# KONFIGURASI UMUM
# ==========================================
MODEL_DIR = 'models'
TRANSFORMER_MODEL_NAME = "distilbert-base-multilingual-cased"
TRANSFORMER_OUTPUT_DIR = os.path.join(MODEL_DIR, "transformer_model")

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

print("⏳ Mengambil dataset dari Hugging Face...")
dataset = load_dataset("papluca/language-identification")

# ==========================================
# FASE 1: MACHINE LEARNING KLASIK (TUNING)
# ==========================================
print("\n" + "="*50)
print("🚀 FASE 1: MACHINE LEARNING KLASIK (Hyperparameter Tuning)")
print("="*50)

df_train_ml = pd.DataFrame(dataset['train']).sample(n=5000, random_state=42)

print("🇮🇩 Menambahkan Suplemen Data Bahasa Indonesia...")
indo_sentences = [
    "saya sedang belajar koding machine learning", "hari ini cuaca sangat cerah sekali",
    "apa kabar teman-teman semua", "indonesia adalah negara kepulauan yang indah",
    "makanan favorit saya adalah nasi goreng dan sate", "tolong bantu saya mengerjakan tugas besar ini",
    "jakarta adalah ibu kota negara indonesia", "selamat pagi selamat siang selamat malam",
    "terima kasih banyak atas bantuannya", "bahasa indonesia itu mudah dipelajari",
    "aku ingin menjadi seorang data scientist handal", "kampus saya sangat luas dan hijau",
    "jangan lupa makan dan istirahat yang cukup", "kita harus semangat belajar demi masa depan",
    "buku adalah jendela dunia", "saya suka mendengarkan musik pop indonesia",
    "siapa nama presiden indonesia saat ini", "kemarin saya pergi ke pasar membeli buah",
    "harga cabai sedang naik di pasaran", "pendidikan adalah kunci kesuksesan",
    "teknologi berkembang sangat pesat belakangan ini", "komputer saya memiliki spesifikasi tinggi",
    "mahasiswa harus aktif dalam organisasi", "sepak bola adalah olahraga paling populer",
    "pantai di bali sangat mempesona turis asing", "rendang adalah makanan terlezat di dunia",
    "batik adalah warisan budaya indonesia", "saya bangga menjadi anak indonesia",
    "ayo kita jaga kebersihan lingkungan bersama", "buanglah sampah pada tempatnya",
    "kesehatan adalah harta yang paling berharga", "persatuan dan kesatuan bangsa harus dijaga",
    "dasar negara indonesia adalah pancasila", "merah putih adalah warna bendera kita",
    "lagu kebangsaan indonesia raya berkumandang", "sistem operasi windows dan linux",
    "python adalah bahasa pemrograman yang populer", "kecerdasan buatan semakin canggih",
    "algoritma klasifikasi teks sangat berguna", "analisis sentimen menggunakan nlp",
    "selamat ulang tahun panjang umur", "semoga sukses selalu menyertaimu",
    "hati-hati di jalan semoga selamat sampai tujuan", "mari kita makan bersama di kantin",
    "tugas ini sangat menantang tapi seru", "dosen saya memberikan nilai yang bagus",
    "liburan semester nanti saya mau pulang kampung", "kereta api berangkat tepat waktu",
    "ojek online sangat membantu mobilitas warga", "belanja online semakin diminati masyarakat"
]

jawa_sentences = [
    "kulo nuwun monggo pinarak", "sugeng enjing sedoyo", "piye kabare apik to",
    "ojo lali mangan yo", "aku tresno karo kowe", "sego goreng enak banget",
    "badhe tindak pundi pak", "monggo dahar rumiyin", "sampun dereng",
    "ora opo opo santai wae", "matur nuwun sanget", "kulo badhe tilem rumiyin",
    "lungguh sing anteng le", "udan deres banget neng kene",
    "wes mangan opo durung", "iki regane piro mas", "nyuwun pangapunten nggih",
    "mboten ngertos kulo", "ayo dolan menyang malioboro", "kucingku lucu banget",
    "wis madang urung", "ko kencot apa ora", "ayuh pada dolan lah", "pada plesir maring baturaden ayuh",
    "ko sih sapa", "mlaku mlaku yuh", "monggo njagong disit lah", "sing ngati ati mbok tiba"
]

malay_sentences = [
    "saye tak nak makan nasi lemak", "awak kat mane tu", "jom kita pergi pasar",
    "boleh tolong saye tak", "macam mana nak buat ni", "hari ni panas sangat lah",
    "terima kasih daun keladi", "saye rindu awak sangat", "ape khabar semua",
    "sedap giler makanan ni", "jangan buat hal lah", "kereta tu laju betul",
    "saye nak beli baju baru", "esok cuti sekolah kan", "tolong hantar kat whatsapp",
    "biar betul dia cakap macam tu", "tak payah lah susah susah",
    "kuala lumpur jem teruk hari ni", "saye suka makan roti canai", "kedai mamak bukak tak"
]

extra_data_id = pd.DataFrame({'text': indo_sentences, 'labels': ['id'] * len(indo_sentences)})
extra_data_jv = pd.DataFrame({'text': jawa_sentences, 'labels': ['jv'] * len(jawa_sentences)})
extra_data_ms = pd.DataFrame({'text': malay_sentences, 'labels': ['ms'] * len(malay_sentences)})
boosted_data = pd.concat([
    extra_data_id, 
    extra_data_jv, 
    extra_data_ms
] * 10, ignore_index=True)
df_train_ml = pd.concat([df_train_ml, boosted_data], ignore_index=True)
print(f"✅ Total Data Training: {len(df_train_ml)} baris")
print(f"   (Termasuk suplemen: Indonesia, Jawa, Melayu)")

df_test_ml = pd.DataFrame(dataset['test']).sample(n=1000, random_state=42)

print(f"📊 Data ML Klasik: {len(df_train_ml)} sampel training")

def text_preprocessing(text):
    text = text.lower() # Case Folding
    # Membersihkan simbol tapi membiarkan huruf asing (Arab, Kanji, dll) tetap ada
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text) 
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

print("🧹 Melakukan Preprocessing Regex...")
df_train_ml['text_clean'] = df_train_ml['text'].apply(text_preprocessing)
df_test_ml['text_clean'] = df_test_ml['text'].apply(text_preprocessing)

X_train = df_train_ml['text_clean']
y_train = df_train_ml['labels']
X_test = df_test_ml['text_clean']
y_test = df_test_ml['labels']

pipe_nb_ngram = Pipeline([('vect', CountVectorizer(analyzer='char_wb')), ('clf', MultinomialNB())])
pipe_nb_tfidf = Pipeline([('vect', TfidfVectorizer(analyzer='word')), ('clf', MultinomialNB())])
pipe_svm_ngram = Pipeline([('vect', CountVectorizer(analyzer='char_wb')), ('clf', SVC(probability=True))])
pipe_svm_tfidf = Pipeline([('vect', TfidfVectorizer(analyzer='word')), ('clf', SVC(probability=True))])

ngram_params = {'vect__ngram_range': [(1, 2), (2, 3), (3, 3)]}
nb_params = {'clf__alpha': [0.01, 0.1, 0.5, 1.0]}
svm_params = {'clf__C': [0.1, 1, 10], 'clf__kernel': ['linear', 'rbf']}

grid_parameters = {
    "Skenario A (N-gram NB)": {**ngram_params, **nb_params},
    "Skenario B (N-gram SVM)": {**ngram_params, **svm_params},
    "Skenario C (TF-IDF NB)": {**nb_params},
    "Skenario D (TF-IDF SVM)": {**svm_params}
}

pipelines = {
    "Skenario A (N-gram NB)": pipe_nb_ngram,
    "Skenario B (N-gram SVM)": pipe_svm_ngram,
    "Skenario C (TF-IDF NB)": pipe_nb_tfidf,
    "Skenario D (TF-IDF SVM)": pipe_svm_tfidf
}

results_acc = {}

for name, pipeline in pipelines.items():
    print(f"\n⚙️ Tuning {name}...")
    grid = GridSearchCV(pipeline, grid_parameters[name], cv=3, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    print(f"   ✅ Parameter Terbaik: {grid.best_params_}")
    
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results_acc[name] = acc
    print(f"   📈 Akurasi Final (Data Uji): {acc:.2%}")
    
    # Simpan Model
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', name)
    joblib.dump(best_model, os.path.join(MODEL_DIR, f"model_{safe_name}.pkl"))

# Simpan rekap hasil
joblib.dump(results_acc, os.path.join(MODEL_DIR, "evaluation_results.pkl"))


# ==========================================
# FASE 2: DEEP LEARNING (TRANSFORMER)
# ==========================================
print("\n" + "="*50)
print("🧠 FASE 2: DEEP LEARNING (DistilBERT Fine-Tuning)")
print("="*50)

# 1. Setup Data untuk Deep Learning
# Kita ambil sampel lebih kecil (2000) agar CPU/RAM laptop aman
# Deep Learning butuh resource jauh lebih besar daripada ML Klasik
df_train_dl = pd.DataFrame(dataset['train']).sample(n=2000, random_state=42)
df_test_dl = pd.DataFrame(dataset['test']).sample(n=500, random_state=42)

print(f"📊 Data Deep Learning: {len(df_train_dl)} sampel training")

# 2. Mapping Label (Id to Label & Label to Id)
labels_unique = df_train_dl['labels'].unique()
id2label = {i: label for i, label in enumerate(labels_unique)}
label2id = {label: i for i, label in enumerate(labels_unique)}

# Konversi kolom label string ke angka (integer)
df_train_dl['label_id'] = df_train_dl['labels'].map(label2id)
df_test_dl['label_id'] = df_test_dl['labels'].map(label2id)

# 3. Tokenisasi (Pengganti Regex)
print("⚙️ Memuat Tokenizer DistilBERT...")
tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_NAME)

def tokenize_function(examples):
    # Padding max_length 64 cukup untuk deteksi bahasa (kalimat pendek)
    return tokenizer(examples, padding="max_length", truncation=True, max_length=64)

# Konversi Pandas ke Hugging Face Dataset
hf_train = Dataset.from_pandas(df_train_dl)
hf_test = Dataset.from_pandas(df_test_dl)

print("⚙️ Melakukan Tokenisasi Data...")
tokenized_train = hf_train.map(lambda x: tokenize_function(x["text"]), batched=True)
tokenized_test = hf_test.map(lambda x: tokenize_function(x["text"]), batched=True)

# Bersihkan kolom yang tidak diperlukan model
cols_to_remove = ["text", "labels"]
tokenized_train = tokenized_train.remove_columns(cols_to_remove).rename_column("label_id", "labels")
tokenized_test = tokenized_test.remove_columns(cols_to_remove).rename_column("label_id", "labels")

# 4. Setup Model & Trainer
print("🧠 Memuat Model Pre-trained...")
model = AutoModelForSequenceClassification.from_pretrained(
    TRANSFORMER_MODEL_NAME, 
    num_labels=len(labels_unique),
    id2label=id2label,
    label2id=label2id
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

training_args = TrainingArguments(
    output_dir=TRANSFORMER_OUTPUT_DIR,
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8, 
    per_device_eval_batch_size=8,
    num_train_epochs=3, 
    weight_decay=0.01,
    save_strategy="no", 
    report_to="none",
    use_cpu=not torch.cuda.is_available() # Otomatis pakai CPU jika tidak ada GPU NVIDIA
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

# 5. Training & Saving
print("\n🚀 MEMULAI TRAINING TRANSFORMER (Estimasi: 15-45 Menit di CPU)...")
trainer.train()

print("💾 Menyimpan Model Transformer...")
model.save_pretrained(TRANSFORMER_OUTPUT_DIR)
tokenizer.save_pretrained(TRANSFORMER_OUTPUT_DIR)

print("\n" + "="*50)
print("🎉 SELESAI! SEMUA MODEL (ML KLASIK & DL) SUDAH SIAP.")
print("Sekarang jalankan: streamlit run app.py")
print("="*50)