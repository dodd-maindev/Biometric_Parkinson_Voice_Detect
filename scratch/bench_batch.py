"""Quick end-to-end benchmark for batch screening pipeline."""

import time
import requests


def main():
    """Execute 3 consecutive batch screening requests and report timing."""
    url = "http://localhost:8000/api/batch/execute?concurrency=8"
    for i in range(1, 4):
        t0 = time.time()
        resp = requests.post(url, timeout=30)
        client_sec = time.time() - t0
        data = resp.json()
        server_sec = data["total_wall_time_seconds"]
        succ = data["successful_samples"]
        total = data["total_samples"]
        pd_count = data["pd_detected_count"]
        print(f"Run {i}: server={server_sec:.2f}s  client={client_sec:.2f}s  "
              f"succ={succ}/{total}  pd={pd_count}")


if __name__ == "__main__":
    main()
