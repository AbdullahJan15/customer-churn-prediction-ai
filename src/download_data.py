from pathlib import Path
import hashlib
import requests

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEST = Path("data/raw/Telco-Customer-Churn.csv")

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the IBM Telco Customer Churn sample dataset...")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(
            "Dataset checksum did not match the expected IBM sample. "
            "The file was not saved. Check the source before proceeding."
        )
    DEST.write_bytes(response.content)
    print(f"Verified and saved {DEST} ({len(response.content):,} bytes).")

if __name__ == "__main__":
    main()
