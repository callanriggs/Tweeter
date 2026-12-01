"""Download the PANNs Cnn10 AudioSet-pretrained checkpoint used as our transfer-learning backbone."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CNN10_CHECKPOINT, CNN10_URL, PRETRAINED_DIR

EXPECTED_SIZE = 25_237_595


def main():
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)

    if CNN10_CHECKPOINT.exists() and CNN10_CHECKPOINT.stat().st_size == EXPECTED_SIZE:
        print(f"Already downloaded: {CNN10_CHECKPOINT}")
        return

    print(f"Downloading Cnn10 checkpoint from {CNN10_URL}")
    req = urllib.request.Request(
        CNN10_URL,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Range": "bytes=0-",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp, open(CNN10_CHECKPOINT, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1 << 20
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded / total
                print(f"\r  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="")
    print()

    size = CNN10_CHECKPOINT.stat().st_size
    if size != EXPECTED_SIZE:
        raise RuntimeError(f"Downloaded file size {size} != expected {EXPECTED_SIZE}; download may be corrupt.")
    print(f"Saved to {CNN10_CHECKPOINT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
