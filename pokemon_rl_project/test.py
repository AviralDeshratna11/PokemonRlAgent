# test_setup.py
try:
    import mgba.core
    print("✅ mGBA installed correctly!")
except ImportError:
    print("❌ mGBA not found - rebuild with Python bindings")

import torch
print(f"✅ PyTorch installed: {torch.__version__}")
