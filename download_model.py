"""
download_model.py - Download sentence-transformers model with SSL bypass
"""
import os
import ssl
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Set environment variables FIRST
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFICATION'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

# Disable SSL globally
ssl._create_default_https_context = ssl._create_unverified_context

# Patch urllib3
import urllib3
urllib3.disable_warnings()

# Patch requests
import requests
from requests.adapters import HTTPAdapter

class SSLAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        kwargs['ssl_context'] = ssl._create_unverified_context()
        return super().init_poolmanager(*args, **kwargs)

# Create a patched session
session = requests.Session()
session.verify = False
session.mount('https://', SSLAdapter())

# Monkey-patch requests
_original_request = requests.Session.request
def _patched_request(self, *args, **kwargs):
    kwargs['verify'] = False
    return _original_request(self, *args, **kwargs)
requests.Session.request = _patched_request

# Patch httpx
try:
    import httpx
    _OrigClient = httpx.Client
    _OrigAsyncClient = httpx.AsyncClient
    
    class PatchedClient(_OrigClient):
        def __init__(self, *args, **kwargs):
            kwargs['verify'] = False
            super().__init__(*args, **kwargs)
    
    class PatchedAsyncClient(_OrigAsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs['verify'] = False
            super().__init__(*args, **kwargs)
    
    httpx.Client = PatchedClient
    httpx.AsyncClient = PatchedAsyncClient
except ImportError:
    pass

print("Downloading model: all-MiniLM-L6-v2")
print("This may take a few minutes...")

from pathlib import Path
MODEL_DIR = Path(__file__).parent / "models" / "all-MiniLM-L6-v2"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

try:
    from huggingface_hub import hf_hub_download, snapshot_download
    
    # Download model files
    files_to_download = [
        "config.json",
        "tokenizer.json", 
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "1_Pooling/config.json"
    ]
    
    print(f"Downloading to: {MODEL_DIR}")
    
    for filename in files_to_download:
        try:
            print(f"  Downloading {filename}...")
            hf_hub_download(
                repo_id="sentence-transformers/all-MiniLM-L6-v2",
                filename=filename,
                local_dir=str(MODEL_DIR),
                local_dir_use_symlinks=False
            )
        except Exception as e:
            print(f"    Warning: {filename} - {e}")
    
    print("\nModel downloaded successfully!")
    print(f"Location: {MODEL_DIR}")
    
except Exception as e:
    print(f"Error downloading model: {e}")
    print("\nTrying alternative download method...")
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        model.save(str(MODEL_DIR))
        print(f"Model saved to: {MODEL_DIR}")
    except Exception as e2:
        print(f"Alternative method also failed: {e2}")
        print("\nPlease download manually from:")
        print("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2")
