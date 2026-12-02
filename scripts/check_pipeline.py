"""Inspect submission health, or verify a synthetic webhook round trip."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--send-test", action="store_true")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    with httpx.Client(
        base_url=os.getenv("EM_API_BASE_URL", "https://api.explainingmarkets.ai/v1"),
        headers={"X-API-Key": os.environ["EM_API_KEY"]},
        timeout=20,
    ) as client:
        response = client.get("/health")
        response.raise_for_status()
        before = response.json()
        if not args.send_test:
            print(json.dumps(before, indent=2))
            return

        response = client.post("/webhook/test")
        response.raise_for_status()
        print(f"Synthetic TEST event enqueued (HTTP {response.status_code})", flush=True)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            time.sleep(3)
            response = client.get("/health")
            response.raise_for_status()
            health = response.json()
            if health["last_test_prediction_at"] != before["last_test_prediction_at"]:
                print(json.dumps(health, indent=2))
                print("Synthetic webhook -> prediction API round trip confirmed")
                return
        raise TimeoutError("No new TEST prediction was recorded within 90 seconds")


if __name__ == "__main__":
    main()
