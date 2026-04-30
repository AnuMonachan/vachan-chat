#!/usr/bin/env python3
"""
Check Gemini API quota across ALL available models for your API key.
Auto-discovers models using the Gemini API, then sends a tiny test
request to each one to see which have remaining quota.

Usage:
    python check_quota.py                  # uses GOOGLE_API_KEY from .env
    python check_quota.py YOUR_API_KEY     # uses the provided key
"""
import sys
import os
import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def discover_models(api_key: str) -> list[dict]:
    """Fetch all models that support generateContent."""
    url = f"{BASE_URL}/models?key={api_key}"
    try:
        resp = httpx.get(url, timeout=15)
        if resp.status_code != 200:
            print(f"  ⚠️  Could not list models (HTTP {resp.status_code})")
            print(f"  {resp.json().get('error', {}).get('message', resp.text[:200])}")
            return []
        
        models = resp.json().get("models", [])
        # Only keep models that support content generation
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
    Send a minimal request to a model and return its quota status.
    Returns: {"status": "ok"|"exhausted"|"error", "detail": str}
    """
    # model_name comes as "models/gemini-2.0-flash" — use as-is
    url = f"{BASE_URL}/{model_name}:generateContent?key={api_key}"
    
    payload = {
        "contents": [{"parts": [{"text": "Hi"}]}],
        "generationConfig": {"maxOutputTokens": 1}
    }

    try:
        resp = httpx.post(url, json=payload, timeout=15)

        if resp.status_code == 200:
            return {"status": "ok", "detail": "✅ Working"}

        elif resp.status_code == 429:
            error = resp.json().get("error", {})
            # Figure out if it's per-minute or per-day exhaustion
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

            exhaustion = ", ".join(sorted(set(violations))) if violations else "unknown"
            detail = f"❌ Exhausted ({exhaustion})"
            if retry_delay:
                detail += f" retry~{retry_delay}"
            return {"status": "exhausted", "detail": detail}

        elif resp.status_code == 400:
            msg = resp.json().get("error", {}).get("message", "")[:100]
            return {"status": "error", "detail": f"⚠️  400: {msg}"}

        elif resp.status_code == 403:
            return {"status": "error", "detail": "🔒 Forbidden"}

        elif resp.status_code == 404:
            return {"status": "error", "detail": "🚫 Not found"}

        else:
            return {"status": "error", "detail": f"⚠️  HTTP {resp.status_code}"}

    except httpx.TimeoutException:
        return {"status": "error", "detail": "⏳ Timeout"}
    except Exception as e:
        return {"status": "error", "detail": f"💥 {e}"}


def main():
    # Resolve API key
    api_key = sys.argv[1] if len(sys.argv) > 1 else os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ No API key found!")
        print("Usage: python check_quota.py <API_KEY>")
        print("   or: set GOOGLE_API_KEY in .env")
        sys.exit(1)

    print(f"\n🔍 Gemini API Quota Checker")
    print(f"   Key: ...{api_key[-8:]}")
    print(f"\n📋 Discovering available models...")

    models = discover_models(api_key)
    if not models:
        print("   No models found. The key may be invalid.\n")
        sys.exit(1)

    print(f"   Found {len(models)} models that support generateContent\n")

    # Check each model
    results = []
    for m in models:
        name = m["name"]                          # e.g. "models/gemini-2.0-flash"
        short = name.replace("models/", "")       # e.g. "gemini-2.0-flash"
        display = m.get("displayName", short)

        sys.stdout.write(f"   Checking {short:<45} ")
        sys.stdout.flush()

        result = check_model_quota(api_key, name)
        print(result["detail"])

        results.append({
            "model": short,
            "display": display,
            "status": result["status"],
            "detail": result["detail"],
        })

    # Summary table
    working = [r for r in results if r["status"] == "ok"]
    exhausted = [r for r in results if r["status"] == "exhausted"]
    errors = [r for r in results if r["status"] == "error"]

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  ✅ Working:    {len(working)}")
    print(f"  ❌ Exhausted:  {len(exhausted)}")
    print(f"  ⚠️  Error/N/A:  {len(errors)}")
    print(f"{'='*70}")

    if working:
        print(f"\n  🎯 Models you can use RIGHT NOW:")
        for r in working:
            print(f"     • {r['model']}")
        print(f"\n  💡 Update agent_runner.py to use one of these models.")
    else:
        print(f"\n  ❌ No models have remaining quota!")
        print(f"\n  Options:")
        print(f"    1. Wait for daily reset (midnight Pacific Time)")
        print(f"    2. New key from new project: https://aistudio.google.com/apikey")
        print(f"    3. Enable billing: https://console.cloud.google.com/billing")

    print()


if __name__ == "__main__":
    main()
