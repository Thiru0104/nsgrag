"""
ssl_fix.py - Comprehensive SSL fix for corporate environments

Import this module FIRST before any other imports in your scripts.
"""

import os
import ssl
import warnings

# Suppress SSL warnings
warnings.filterwarnings('ignore', message='Unverified HTTPS request')

# Disable SSL verification globally
ssl._create_default_https_context = ssl._create_unverified_context

# Environment variables to disable SSL verification
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFICATION'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_OFFLINE'] = '0'

# Patch requests to disable SSL verification
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    
    # Create a session with retries and no SSL verification
    old_request = requests.Session.request
    
    def patched_request(self, method, url, **kwargs):
        kwargs['verify'] = False
        return old_request(self, method, url, **kwargs)
    
    requests.Session.request = patched_request
    
    # Also patch the module-level functions
    old_get = requests.get
    old_post = requests.post
    old_head = requests.head
    
    def patched_get(url, **kwargs):
        kwargs['verify'] = False
        return old_get(url, **kwargs)
    
    def patched_post(url, **kwargs):
        kwargs['verify'] = False
        return old_post(url, **kwargs)
    
    def patched_head(url, **kwargs):
        kwargs['verify'] = False
        return old_head(url, **kwargs)
    
    requests.get = patched_get
    requests.post = patched_post
    requests.head = patched_head
    
except ImportError:
    pass

# Patch httpx if available
try:
    import httpx
    
    # Store original client
    _OriginalClient = httpx.Client
    _OriginalAsyncClient = httpx.AsyncClient
    
    class PatchedClient(_OriginalClient):
        def __init__(self, *args, **kwargs):
            kwargs['verify'] = False
            super().__init__(*args, **kwargs)
    
    class PatchedAsyncClient(_OriginalAsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs['verify'] = False
            super().__init__(*args, **kwargs)
    
    httpx.Client = PatchedClient
    httpx.AsyncClient = PatchedAsyncClient
    
except ImportError:
    pass

# Patch urllib3
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError:
    pass

print("SSL verification disabled for corporate environment")
