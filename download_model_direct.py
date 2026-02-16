"""
download_model_direct.py - Direct download of model files using urllib with SSL bypass
"""
import os
import ssl
import urllib.request
import json
from pathlib import Path

# Create unverified SSL context
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

MODEL_DIR = Path(__file__).parent / "models" / "all-MiniLM-L6-v2"
POOLING_DIR = MODEL_DIR / "1_Pooling"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
POOLING_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"

FILES = {
    "config.json": f"{BASE_URL}/config.json",
    "tokenizer.json": f"{BASE_URL}/tokenizer.json",
    "tokenizer_config.json": f"{BASE_URL}/tokenizer_config.json",
    "vocab.txt": f"{BASE_URL}/vocab.txt",
    "special_tokens_map.json": f"{BASE_URL}/special_tokens_map.json",
    "model.safetensors": f"{BASE_URL}/model.safetensors",
    "modules.json": f"{BASE_URL}/modules.json",
    "sentence_bert_config.json": f"{BASE_URL}/sentence_bert_config.json",
    "1_Pooling/config.json": f"{BASE_URL}/1_Pooling/config.json",
}

print("Downloading model: all-MiniLM-L6-v2")
print(f"Destination: {MODEL_DIR}")
print("-" * 50)

def download_file(url, dest_path):
    """Download a file with SSL bypass."""
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, context=ssl_context, timeout=60) as response:
            content = response.read()
            with open(dest_path, 'wb') as f:
                f.write(content)
            return True
    except Exception as e:
        print(f"  Error: {e}")
        return False

success_count = 0
for filename, url in FILES.items():
    if "/" in filename:
        dest = MODEL_DIR / filename
    else:
        dest = MODEL_DIR / filename
    
    print(f"Downloading {filename}...", end=" ")
    if download_file(url, dest):
        size = dest.stat().st_size
        print(f"OK ({size:,} bytes)")
        success_count += 1
    else:
        print("FAILED")

print("-" * 50)
print(f"Downloaded {success_count}/{len(FILES)} files")

if success_count == len(FILES):
    print("\n✅ Model downloaded successfully!")
    print(f"Location: {MODEL_DIR}")
else:
    print("\n⚠️ Some files failed to download.")
    print("The model may still work if core files are present.")
