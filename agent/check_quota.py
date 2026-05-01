#!/usr/bin/env python3
"""
Gemini API Quota & Limit Checker
Auto-discovers models, checks their status, and attempts to read rate limit headers.

Usage:
    python check_quota.py                  # uses GOOGLE_API_KEY from .env
    python check_quota.py YOUR_API_KEY     # uses the provided key
"""
import sys
import os
import httpx
from dotenv import load_dotenv

# Load environment variables from a .env file if present
load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Mapping to help identify what each model is primarily used for
MODEL_PURPOSES = {
    "gemini-1.5-flash": "High speed, cost-efficient, great for automation & simple tasks.",
    "gemini-1.5-pro": "Complex reasoning, large context (1M+ tokens), high intelligence.",
    "gemini-2.0-flash": "Next-gen speed & vision capabilities; balanced for most uses.",
    "gemini-pro-vision": "Legacy multimodal model (deprecated in favor of 1.5/2.0).",
    "text-embedding": "Converts text to vectors for search/databases (RAG).",
    "aqa": "Attributed Question Answering (source-grounded answers)."
}

def discover_models(api_key: str) -> list[dict]:
    """Fetch all models that support content generation."""
    url = f"{BASE_URL}/models?key={api_key}"
    try:
        resp = httpx.get(url, timeout=15)
        if resp.status_code != 200:
            print(f"  ⚠️  Could not list models (HTTP {resp.status_code})")
            print(f"  {resp.json().get('error', {}).get('message', resp.text[:200])}")
            return []
        
        models = resp.json().get("models", [])
        # Only keep models that support text/content generation
        gen_models = [
            m for m in models
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        return gen_models
    except Exception as e:
        print(f"  💥 Error discovering models: {e}")
        return []

def check_model_quota(api_key: str, model_name: str) -> dict:
    """
    Send a minimal request to a model and return its quota status and headers.
    Returns: {"status": "ok"|"exhausted"|"error", "detail": str, "headers": dict}
    """
    url = f"{BASE_URL}/{model_name}:generateContent?key={api_key}"
    
    # A tiny payload to minimize token usage
    payload = {
        "contents": [{"parts": [{"text": "Hi"}]}],
        "generationConfig": {"maxOutputTokens": 1}
    }

    try:
        resp = httpx.post(url, json=payload, timeout=15)
        
        # Extract rate limit headers if Google provides them
        ratelimit_info = {k: v for k, v in resp.headers.items() if "ratelimit" in k.lower()}

        if resp.status_code == 200:
            return {
                "status": "ok", 
                "detail": "✅ Working", 
                "headers": ratelimit_info
            }

        elif resp.status_code == 429:
            error = resp.json().get("error", {})
            details = error.get("details", [])
            violations = []
            retry_delay = ""
            
            for d in details:
                if d.get("@type", "").endswith("QuotaFailure"):
                    for v in d.get("violations", []):
                        quota_id = v.get("quotaId", "")
                        if "PerDay" in quota_id:
                            violations.append("daily")
                        elif "PerMinute" in quota_id:
                            violations.append("per-min")
                elif d.get("@type", "").endswith("RetryInfo"):
                    retry_delay = d.get("retryDelay", "")

            exhaustion = ", ".join(sorted(set(violations))) if violations else "unknown limit"
            detail = f"❌ Exhausted ({exhaustion})"
            if retry_delay:
                detail += f" retry~{retry_delay}"
                
            return {
                "status": "exhausted", 
                "detail": detail, 
                "headers": ratelimit_info
            }

        elif resp.status_code == 400:
            msg = resp.json().get("error", {}).get("message", "")[:100]
            return {"status": "error", "detail": f"⚠️  400: {msg}"}

        elif resp.status_code == 403:
            return {"status": "error", "detail": "🔒 Forbidden (Check API key permissions)"}

        elif resp.status_code == 404:
            return {"status": "error", "detail": "🚫 Model Not found"}

        else:
            return {"status": "error", "detail": f"⚠️  HTTP {resp.status_code}"}

    except httpx.TimeoutException:
        return {"status": "error", "detail": "⏳ Timeout"}
    except Exception as e:
        return {"status": "error", "detail": f"💥 {e}"}

def main():
    # Resolve API key from arguments or environment variable
    api_key = sys.argv[1] if len(sys.argv) > 1 else os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ No API key found!")
        print("Usage: python check_quota.py <API_KEY>")
        print("   or: export GOOGLE_API_KEY='your_key' before running.")
        sys.exit(1)

    print(f"\n🔍 Gemini API Diagnostic & Quota Tool")
    print(f"   Key ending in: ...{api_key[-8:]}")
    print(f"\n📋 Discovering available models...\n")

    models = discover_models(api_key)
    if not models:
        print("   No models found. The API key might be invalid or lacking permissions.\n")
        sys.exit(1)

    print(f"   Found {len(models)} models that support text/content generation.\n")
    print("=" * 80)

    working_count = 0
    exhausted_count = 0

    # Check each model
    for m in models:
        name = m["name"]
        short_name = name.replace("models/", "")
        
        # Determine the purpose based on the mapping
        purpose = "General Purpose / Experimental"
        for key, desc in MODEL_PURPOSES.items():
            if key in short_name:
                purpose = desc
                break

        print(f"Testing Model: {short_name}")
        
        result = check_model_quota(api_key, name)
        
        print(f"  Status:  {result['detail']}")
        print(f"  Purpose: {purpose}")
        
        if result.get("headers"):
            print(f"  Limits:  {result['headers']}")
            
        print("-" * 80)
        
        if result["status"] == "ok":
            working_count += 1
        elif result["status"] == "exhausted":
            exhausted_count += 1

    print(f"\n🎯 SUMMARY")
    print(f"✅ Ready to use: {working_count}")
    print(f"❌ Rate limited: {exhausted_count}")
    print("\nNote: If 'Limits' doesn't show exact numbers, you must check the Google Cloud Console Quotas page for exact API usage statistics.\n")

if __name__ == "__main__":
    main()