from flask import Flask, render_template, request
import joblib
import re
import os

app = Flask(__name__, template_folder='frontend')

# --- MAPPING BAHASA (Sama seperti sebelumnya) ---
LABEL_MAP = {
    'ar': 'Arabic (العربية) 🇸🇦', 'bg': 'Bulgarian (Български) 🇧🇬',
    'de': 'German (Deutsch) 🇩🇪', 'el': 'Greek (Ελληνικά) 🇬🇷',
    'en': 'English 🇬🇧', 'es': 'Spanish (Español) 🇪🇸',
    'fr': 'French (Français) 🇫🇷', 'hi': 'Hindi (हिन्दी) 🇮🇳',
    'it': 'Italian (Italiano) 🇮🇹', 'ja': 'Japanese (日本語) 🇯🇵',
    'nl': 'Dutch (Nederlands) 🇳🇱', 'pl': 'Polish (Polski) 🇵🇱',
    'pt': 'Portuguese (Português) 🇵🇹', 'ru': 'Russian (Русский) 🇷🇺',
    'sw': 'Swahili (Kiswahili) 🇰🇪', 'th': 'Thai (ไทย) 🇹🇭',
    'tr': 'Turkish (Türkçe) 🇹🇷', 'ur': 'Urdu (اردو) 🇵🇰',
    'vi': 'Vietnamese (Tiếng Việt) 🇻🇳', 'zh': 'Chinese (中文) 🇨🇳',
    'id': 'Indonesian (Bahasa Indonesia) 🇮🇩', 'jv': 'Javanese (Basa Jawa) 🇮🇩',
    'ms': 'Malay (Bahasa Melayu) 🇲🇾'
}

# --- FUNGSI LOAD MODEL OTOMATIS ---
def load_models_dynamic():
    loaded_models = {}
    model_dir = 'models'
    
    if not os.path.exists(model_dir):
        return loaded_models
    
    files = [f for f in os.listdir(model_dir) if f.startswith('model_') and f.endswith('.pkl')]
    
    for file in files:
        file_path = os.path.join(model_dir, file)
        try:
            model = joblib.load(file_path)
            # Membersihkan nama file untuk tampilan dropdown
            clean_name = file.replace("model_", "").replace(".pkl", "").replace("_", " ").strip()
            loaded_models[clean_name] = model
        except Exception as e:
            print(f"Gagal load {file}: {e}")
            
    return loaded_models

# Load semua model sekali saja saat aplikasi start
MODELS = load_models_dynamic()

# --- FUNGSI PREPROCESSING ---
def text_preprocessing(text):
    text = text.lower()
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text) 
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

# --- ROUTES ---
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    confidence_score = None
    input_text = ""
    selected_model_name = ""
    
    # Ambil daftar nama model untuk dropdown
    model_names = list(MODELS.keys())

    if request.method == 'POST':
        input_text = request.form.get('text_input', '')
        selected_model_name = request.form.get('model_name', '')

        if input_text and selected_model_name in MODELS:
            try:
                # 1. Ambil model yang dipilih user
                current_model = MODELS[selected_model_name]

                # 2. Preprocessing
                clean_text = text_preprocessing(input_text)

                # 3. Prediksi Label
                pred_code = current_model.predict([clean_text])[0]
                prediction_result = LABEL_MAP.get(pred_code, f"Kode: {pred_code}")

                # 4. Hitung Confidence (Jika model support probability)
                if hasattr(current_model, "predict_proba"):
                    proba_list = current_model.predict_proba([clean_text])
                    confidence_score = round(proba_list.max() * 100, 2)
                else:
                    confidence_score = "N/A" # Untuk model yang tidak support probabilitas
            except Exception as e:
                prediction_result = f"Error: {str(e)}"

    return render_template(
        'index.html', 
        model_names=model_names, 
        prediction=prediction_result, 
        confidence=confidence_score,
        input_text=input_text,
        selected_model=selected_model_name
    )

if __name__ == '__main__':
    app.run(debug=True)