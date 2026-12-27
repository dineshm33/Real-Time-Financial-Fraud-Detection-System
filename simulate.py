import argparse
import random
import time
import urllib.request
import json

def main():
    parser = argparse.ArgumentParser(description="Send synthetic transactions to the local demo API.")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/transactions")
    args = parser.parse_args()
    for i in range(args.count):
        suspicious = random.random() < 0.18
        payload = {
            "transaction_id": f"SIM-{int(time.time())}-{i}",
            "amount": round(random.uniform(50000, 180000) if suspicious else random.uniform(100, 15000), 2),
            "hour": random.choice([0, 1, 2, 3, 23]) if suspicious else random.randint(7, 22),
            "distance_from_home_km": round(random.uniform(250, 1200) if suspicious else random.uniform(0, 60), 2),
            "failed_attempts_24h": random.randint(2, 5) if suspicious else random.randint(0, 1),
            "merchant_risk": round(random.uniform(0.65, 1) if suspicious else random.uniform(0, 0.4), 2),
            "is_international": 1 if suspicious and random.random() < 0.6 else 0
        }
        req = urllib.request.Request(args.url, data=json.dumps(payload).encode(),
            headers={"Content-Type":"application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.loads(response.read().decode())
                print(f"{result['transaction_id']} | {result['risk_level']:6} | {result['fraud_probability']:.1%}")
        except Exception as exc:
            print("Request failed:", exc)
            break
        time.sleep(max(0, args.interval))

if __name__ == "__main__":
    main()
