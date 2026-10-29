"""Edge AI Server for Raspberry Pi 3 with dedicated Upload and Live Mic pipelines."""

import sys, time
from pathlib import Path
from flask import Flask, jsonify, request
import joblib, numpy as np

BASE_DIR = Path(__file__).parent.resolve()
for p in [BASE_DIR, BASE_DIR.parent / "Biometric_Parkinson_Voice_Detect", BASE_DIR.parent, Path("/home/do/Biometric_Parkinson_Voice_Detect")]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))

try: from clinical_feature_extractor import ClinicalFeatureExtractor; extractor = ClinicalFeatureExtractor()
except Exception: from edge_audio_dsp import EdgeAudioDsp; extractor = None
try: from audio_preprocessor import AudioPreprocessor; preprocessor = AudioPreprocessor()
except Exception: preprocessor = None

app = Flask(__name__)

def find_model(names):
    for n in names:
        for p in (BASE_DIR / n, BASE_DIR / "models" / n, BASE_DIR.parent / n, BASE_DIR.parent / "models" / n):
            if p.exists(): return p
    return None

def load_clf(p):
    try: return joblib.load(p)["baseline"] if p else None
    except Exception as e: print(f"Load err {p}: {e}"); return None

MIC_PATH, ARCH_PATH = find_model(["parkinson_phone_mic_svm.joblib"]), find_model(["parkinson_tri_modal_archive_best.joblib", "parkinson_tri_modal_97_44_best.joblib"])
clf_mic, clf_arch = load_clf(MIC_PATH), load_clf(ARCH_PATH)


@app.after_request
def add_cors_headers(r):
    for h, v in [("Origin", "*"), ("Headers", "*"), ("Methods", "POST, GET, OPTIONS"), ("Private-Network", "true")]: r.headers[f"Access-Control-Allow-{h}"] = v
    return r


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """Predict Parkinson status directly using SVM model with silence detection."""
    if request.method == "OPTIONS": return "", 200
    start_time, mode = time.time(), "file_upload"

    if request.is_json:
        data = request.get_json()
        if "features_batch" in data:
            clf = clf_arch or clf_mic
            t_infer = time.time()
            probs = clf.predict_probability(np.array(data["features_batch"], dtype=np.float64))
            infer_ms = round((time.time() - t_infer) * 1000, 1)
            tot_ms = round((time.time() - start_time) * 1000, 1)
            print(f"🔥 [PI EDGE SVM] Processed {len(probs)} patients | Model: {infer_ms}ms | Total req: {tot_ms}ms", flush=True)
            return jsonify({
                "results": [{"is_parkinson": bool(p >= 0.70), "probability": round(float(p), 4),
                             "confidence_percent": round(float((p if p >= 0.70 else 1.0 - p) * 100), 2),
                             "diagnosis": "Parkinson Risk" if p >= 0.70 else "Healthy Control"} for p in probs],
                "batch_latency_ms": infer_ms
            })
        features = np.array(data["features"], dtype=np.float64).reshape(1, -1)
        biomarkers, mode = data.get("biomarkers", {}), data.get("mode", "file_upload")
    elif "audio" in request.files:
        import uuid; uid = uuid.uuid4().hex[:8]
        temp_p, clean_p = Path(f"/tmp/v_{uid}.wav"), Path(f"/tmp/v_{uid}_c.wav")
        request.files["audio"].save(str(temp_p))
        mode = request.form.get("mode", "microphone_live")
        try:
            target = preprocessor.save_processed(temp_p, clean_p) if preprocessor else temp_p
            if extractor:
                features, biomarkers = extractor.extract(target)
                features = features.reshape(1, -1)
            else:
                features, biomarkers, err = EdgeAudioDsp.extract(target)
                if err: return jsonify({"error": err, "no_voice": True}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            for p in (temp_p, clean_p):
                if p.exists(): p.unlink()
    else:
        return jsonify({"error": "Provide JSON features or audio"}), 400

    active_clf = clf_mic if (mode == "microphone_live" and clf_mic) else (clf_arch or clf_mic)
    model_name = "Mic Phone Finetuned" if active_clf is clf_mic else "Archive Studio Expert"
    prob = float(active_clf.predict_probability(features)[0])
    is_pd, latency = bool(prob >= 0.70), round((time.time() - start_time) * 1000, 1)
    print(f"--> [{mode}] Model: {model_name} | Risk: {prob*100:.1f}% ({'PD' if is_pd else 'HC'}) | Latency: {latency}ms", flush=True)

    return jsonify({
        "mode": mode, "model_used": model_name,
        "diagnosis": "Parkinson Risk" if is_pd else "Healthy Control",
        "is_parkinson": is_pd, "probability": round(prob, 4),
        "confidence_percent": round((prob if is_pd else 1.0 - prob) * 100, 2),
        "latency_ms": latency, "biomarkers": biomarkers,
    })

if __name__ == "__main__":
    print("Edge AI Service running on port 5000 (Multi-threaded & Gunicorn Ready)!")
    app.run(host="0.0.0.0", port=5000, threaded=True)
