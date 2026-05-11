import os
import subprocess
import sys

def install_dependencies():
    print("🚀 Installing required packages...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "tqdm==4.67.1", "--upgrade", "--quiet"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "openai==2.8.1", "pinecone==7.0.0", "tenacity==9.0.0", "--quiet"], check=True)
        print("✅ All packages installed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"🛑 Error during installation: {e}")

def initialize_clients():
    from openai import OpenAI
    from pinecone import Pinecone, ServerlessSpec
    print("\n🔑 Initializing API clients...")
    try:
        os.environ["OPENAI_API_KEY"] = "apikey"
        openai_client = OpenAI()
        print("   - OpenAI client initialized.")

        pinecone_api_key = 'PINECONE_API_KEY'
        pinecone_client = Pinecone(api_key=pinecone_api_key)
        print("   - Pinecone client initialized.")

        print("✅ Clients initialized successfully.")
        return openai_client, pinecone_client
    except Exception as e:
        print(f"An error occurred during client initialization: {e}")
        return None, None
