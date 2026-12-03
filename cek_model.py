import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ GAWAT: API Key Gemini tidak terbaca! Cek file .env kamu.")
else:
    print(f"✅ API Key terdeteksi: {api_key[:10]}... (disensor untuk keamanan)")
    genai.configure(api_key=api_key)
    
    print("\n🔍 DAFTAR MODEL YANG BISA KAMU GUNAKAN:")
    print("-" * 40)
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"👉 {m.name}")
    except Exception as e:
        print(f"❌ Error saat mengecek model: {e}")