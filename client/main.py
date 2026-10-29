"""Main CLI entrypoint for PC client Parkinson screening."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).parent.parent.resolve()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from client.client_service import ParkinsonScreeningService, DEFAULT_SERVER_URL


def print_diagnostic_report(res: dict) -> None:
    """Format and display diagnosis and voice biomarkers to terminal."""
    bio = res.get("biomarkers", {})
    status_tag = "[!] PARKINSON RISK DETECTED (POSITIVE)" if res.get("is_parkinson") else "[v] HEALTHY CONTROL (NORMAL)"
    print("\n" + "=" * 65)
    print("       DIAGNOSTIC REPORT FROM RASPBERRY PI 3 EDGE AI")
    print("=" * 65)
    print(f"  Diagnosis:           {status_tag}")
    print(f"  Model Probability:   {res.get('probability', 0.0) * 100:.2f}% (Confidence: {res.get('confidence_percent', 0.0):.2f}%)")
    print(f"  Pi Inference Time:   {res.get('latency_ms', 0.0)} ms | Total Round-trip: {res.get('roundtrip_latency_ms', 0.0)} ms")
    print("-" * 65)
    print("  CLINICAL VOICE BIOMARKERS:")
    print(f"  * Fundamental F0:    {bio.get('pitch_mean_hz', 0)} Hz")
    print(f"  * Jitter (local):    {bio.get('jitter_local', 0):.5f} (Normal < 0.010)")
    print(f"  * Shimmer (local):   {bio.get('shimmer_local', 0):.5f} (Normal < 0.038)")
    print(f"  * HNR (Harmonics):   {bio.get('hnr_mean_db', 0)} dB (Normal > 15.0 dB)")
    print(f"  * Phonatory Risk:    {bio.get('clinical_risk_score', 0) * 100:.1f}%")
    print("=" * 65 + "\n")


def interactive_menu(service: ParkinsonScreeningService) -> None:
    """Display interactive CLI menu for microphone recording or file diagnosis."""
    print("\n" + "=" * 50)
    print("     PARKINSON VOICE SCREENING PC CLIENT")
    print("=" * 50)
    print("  1. Thu am truc tiep tu Microphone (3.5s)")
    print("  2. Chon file am thanh WAV de chan doan")
    print("  0. Thoat")
    choice = input("\nChon chuc nang (1/2/0): ").strip()

    if choice == "1":
        audio_path = service.record_microphone()
        result = service.diagnose_audio(audio_path, is_live_microphone=True)
        print_diagnostic_report(result)
    elif choice == "2":
        path_str = input("Nhap duong dan file WAV (VD: C:\\...\\parkinsons_553.wav): ").strip().strip('"')
        audio_path = Path(path_str)
        if not audio_path.exists():
            return print(f"[!] File khong ton tai: {audio_path}")
        result = service.diagnose_audio(audio_path, is_live_microphone=False)
        print_diagnostic_report(result)
    else:
        print("Tam biet!")


def main() -> None:
    """Parse CLI arguments or launch interactive menu."""
    parser = argparse.ArgumentParser(description="Parkinson Screening Client")
    parser.add_argument("--url", type=str, default=DEFAULT_SERVER_URL, help="Pi endpoint URL")
    parser.add_argument("--wav", type=str, default=None, help="Path to audio WAV file")
    parser.add_argument("--record", action="store_true", help="Record directly from microphone")
    args = parser.parse_args()

    service = ParkinsonScreeningService(server_url=args.url)
    if args.wav:
        result = service.diagnose_audio(Path(args.wav), is_live_microphone=False)
        print_diagnostic_report(result)
    elif args.record:
        audio_path = service.record_microphone()
        result = service.diagnose_audio(audio_path, is_live_microphone=True)
        print_diagnostic_report(result)
    else:
        interactive_menu(service)



if __name__ == "__main__":
    main()
