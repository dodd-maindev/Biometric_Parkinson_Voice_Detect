"""PC Preprocessing Gateway for Edge AI Parkinson Screening."""

import os
import sys
import tempfile
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).parent.resolve()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from client.gateway_orchestrator import ScreeningGatewayService
from client.batch_screening_controller import batch_bp
from client.config import DEFAULT_SERVER_URL as DEFAULT_PI_URL

app = Flask(__name__, static_folder=str(BASE_DIR))
app.register_blueprint(batch_bp, url_prefix="/api/batch")
gateway_service = ScreeningGatewayService(DEFAULT_PI_URL)


@app.after_request
def add_cors_headers(response):
    """Enable full CORS headers for browser dashboard access."""
    for header, value in [
        ("Origin", "*"),
        ("Headers", "*"),
        ("Methods", "POST, GET, OPTIONS"),
        ("Private-Network", "true"),
    ]:
        response.headers[f"Access-Control-Allow-{header}"] = value
    return response


@app.route("/", methods=["GET"])
def index():
    """Serve the Parkinson screening web dashboard."""
    return send_from_directory(str(BASE_DIR), "web_dashboard.html")


@app.route("/<path:path>", methods=["GET"])
def static_files(path: str):
    """Serve static CSS, JavaScript, and visual asset files."""
    return send_from_directory(str(BASE_DIR), path)


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict_gateway():
    """Receive audio from browser, apply VAD, extract features, and infer on Pi."""
    if request.method == "OPTIONS":
        return "", 200

    target_pi_url = (
        request.args.get("pi_url")
        or request.headers.get("X-Pi-Url")
        or DEFAULT_PI_URL
    )
    temp_dir = Path(tempfile.gettempdir())
    raw_audio = temp_dir / "parkinson_client_temp_input.wav"
    clean_audio = temp_dir / "parkinson_client_temp_clean.wav"

    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided in request."}), 400

        request.files["audio"].save(str(raw_audio))
        mode = request.form.get("mode", "microphone_live")

        response_data, status_code = gateway_service.process_and_infer(
            raw_audio, clean_audio, mode, target_pi_url
        )
        return jsonify(response_data), status_code

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        for audio_path in (raw_audio, clean_audio):
            if audio_path.exists():
                try:
                    audio_path.unlink()
                except Exception:
                    pass


if __name__ == "__main__":
    port = 8000
    print(f"PC Gateway active on http://localhost:{port} (Waitress WSGI: 16 threads)")
    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=port, threads=16)
    except Exception:
        app.run(host="0.0.0.0", port=port, debug=False)
