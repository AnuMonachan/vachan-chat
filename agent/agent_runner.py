import os
import re
import logging
import httpx
import ast
import json
import asyncio
import uuid
from urllib.parse import urlparse
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession
from mcp.client.sse import sse_client
from schema_fixer import build_function_declarations
from dotenv import load_dotenv

class JobFailedError(Exception):
    pass

# ── Load environment ───────────────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(script_dir, ".env"), override=True)

MCP_URL     = os.getenv("MCP_URL", "http://192.168.6.2:7000/v2/ai/mcp/").rstrip("/")
API_BASE_URL = MCP_URL.replace("/mcp", "")

# Support both GEMINI_URL and GEMINI_MODEL as env var names
GEMINI_MODEL = os.getenv("GEMINI_URL") or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
# Ordered fallback list — tried in sequence if primary model returns 503
GEMINI_FALLBACK_MODELS = [
    GEMINI_MODEL,
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
# Deduplicate while preserving order
_seen = set()
GEMINI_FALLBACK_MODELS = [
    m for m in GEMINI_FALLBACK_MODELS
    if not (m in _seen or _seen.add(m))
]

# Folder to store locally generated audio files (served by main.py)
ASSETS_DIR = os.path.join(script_dir, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── State Management ───────────────────────────────────────────────────────────
SESSIONS = {}

# ── Prompts ────────────────────────────────────────────────────────────────────
INTENT_PROMPT = """
You are an intent classifier for Vachan AI Chatbot. Analyze the user's message and determine their intent.

Possible Intents:
- GREETING: User says Hi, Hello, or asks for a menu/help.
- TRANSLATE_TEXT: User wants to translate text.
- TTS: User wants text read aloud or converted to speech.
- GENERAL: User asks a general question, wants a chat, or needs an explanation.
- UNKNOWN: Unclear intent or cannot map to the above.

If intent is TRANSLATE_TEXT, extract the text and languages.
Available language codes for translation:
- English: eng_Latn  | Hindi: hin_Deva  | Malayalam: mal_Mlym
- Tamil:   tam_Taml  | Telugu: tel_Telu  | Kannada:   kan_Knda
- Bengali: ben_Beng

Return a JSON with this exact structure:
{
  "intent": "THE_INTENT",
  "text_content": "Any text provided (optional)",
  "target_language": "Language code (optional)",
  "source_language": "Language code (optional)"
}
"""

SYSTEM_PROMPT = """
You are the Vachan AI Assistant. You specialize in Indian language services.

Rules:
1. You MUST use the provided tools for all translation, audio generation (TTS), and transcription (STT) requests.
2. For all other questions, explanations, or general chat, you MUST use the `llm_task_runner_v2_ai_model_llm_tasks_post` tool.
3. NEVER answer a question using your own internal knowledge. Always route to the backend tools.
"""

FALLBACK_SYSTEM_PROMPT = """
You are the Vachan AI Assistant specializing in Indian language services.
The backend tool server is currently unavailable — answer using your own knowledge.
Do your best to help: translate, explain, or answer as accurately as you can.
Always end your response with this line on its own:
_(Answered directly by Gemini — backend tools unavailable)_
"""

_TTS_KEYWORDS = re.compile(
    r"\b(speak|say|audio|voice|tts|speech|read.?out|pronounce|listen|sound|play)\b",
    re.IGNORECASE,
)

# ── Env diagnostics ────────────────────────────────────────────────────────────
def check_env() -> None:
    """Log .env loading diagnostics once per request."""
    import sys
    env_path = os.path.join(script_dir, ".env")

    if os.path.exists(env_path):
        logger.info(f"ENV: Found .env at {env_path}")
        if bytes([13, 10]) in open(env_path, "rb").read():
            logger.warning("ENV: CRLF line endings detected — fix: sed -i 's/\\r//' .env")

        def mask(s: str) -> str:
            return s[:3] + "***" + s[-3:] if len(s) > 6 else "***"

        for line in open(env_path).readlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip("'\"")
            actual = os.getenv(key, "NOT_LOADED")
            status = "OK" if actual == val else "MISMATCH"
            logger.info(f"ENV:  {key}: file={mask(val)} | loaded={mask(actual)} | {status}")
    else:
        logger.error(f"ENV: No .env found at {env_path} | cwd={os.getcwd()}")

    missing = [k for k in ["GOOGLE_API_KEY", "MCP_URL", "MCP_USER", "MCP_PASS"]
               if not os.getenv(k, "").strip()]
    if missing:
        logger.warning(f"ENV: Missing/empty keys: {missing}")
    else:
        logger.info("ENV: All required keys present.")
    logger.info(f"ENV: Using model={GEMINI_MODEL} | Python={sys.executable}")


# ── Auth ───────────────────────────────────────────────────────────────────────
async def get_mcp_token() -> str | None:
    user     = os.getenv("MCP_USER")
    password = os.getenv("MCP_PASS")

    if not user or not password:
        logger.info("Auth: No credentials in env, skipping.")
        return None

    parsed   = urlparse(MCP_URL)
    auth_url = f"{parsed.scheme}://{parsed.netloc}/v2/ai/token"
    logger.info(f"Auth: Logging in as '{user}' → {auth_url}")

    async with httpx.AsyncClient() as client:
        for attempt, kwargs in enumerate([
            {"json": {"username": user, "password": password}},
            {"data": {"grant_type": "password", "username": user, "password": password}},
        ]):
            fmt = "JSON" if attempt == 0 else "form-data"
            try:
                response = await client.post(auth_url, timeout=10, **kwargs)
                logger.info(f"Auth: HTTP {response.status_code} ({fmt})")

                if response.status_code == 200:
                    data  = response.json()
                    token = data.get("access_token")
                    if token:
                        logger.info(f"Auth: Token obtained via {fmt}.")
                        return token
                    logger.error(f"Auth: No access_token. Keys: {list(data.keys())}")
                    return None

                logger.warning(f"Auth: {fmt} → HTTP {response.status_code} — {response.text[:200]}")

            except httpx.ConnectTimeout:
                logger.error(f"Auth: Timed out connecting to {auth_url}")
                return None
            except httpx.ConnectError as e:
                logger.error(f"Auth: Cannot reach {auth_url} — {e}")
                return None
            except Exception as e:
                logger.error(f"Auth: {type(e).__name__}: {e}")
                return None

    logger.error("Auth: All attempts failed.")
    return None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _extract_text_from_tool_result(call_result) -> str:
    return "".join(item.text for item in call_result.content if hasattr(item, "text"))


def _parse_job_id(result_text: str) -> str | None:
    try:
        data = json.loads(result_text)
        return data.get("data", {}).get("jobId") or data.get("jobId")
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(result_text)
        if isinstance(parsed, list) and parsed:
            inner = parsed[0].get("text", "")
            if inner:
                data = json.loads(inner)
                return data.get("data", {}).get("jobId") or data.get("jobId")
    except Exception:
        pass
    return None


async def _poll_job(job_id: str, headers: dict) -> dict | None:
    parsed  = urlparse(MCP_URL)
    job_url = f"{parsed.scheme}://{parsed.netloc}/v2/ai/model/job?job_id={job_id}"
    logger.info(f"ASYNC JOB: {job_id} → {job_url}")

    async with httpx.AsyncClient() as client:
        for i in range(3):
            await asyncio.sleep(1)
            try:
                res    = await client.get(job_url, headers=headers)
                status = res.json().get("data", {}).get("status", "") if res.status_code == 200 else ""
                logger.info(f"Poll [{i+1}/10]: {status}")
                if status == "job finished":
                    return res.json().get("data", {}).get("output", {})
                if status in ("job failed", "job error"):
                    logger.error(f"Poll: Job {job_id} failed.")
                    return None
            except Exception as e:
                logger.warning(f"Poll error: {e}")

    logger.error(f"Poll: Job {job_id} timed out.")
    return None


def _extract_final_result(final_output: dict) -> dict:
    parsed = urlparse(MCP_URL)
    base   = f"{parsed.scheme}://{parsed.netloc}"

    if "translations" in final_output and final_output["translations"]:
        txt = final_output["translations"][0].get("translatedText", "")
        return {"type": "text", "content": txt}

    generic = (final_output.get("response")
               or final_output.get("answer")
               or final_output.get("text"))
    if generic:
        return {"type": "text", "content": str(generic)}

    if "assetId" in final_output:
        return {"type": "audio", "content": f"{base}/v2/ai/assets/{final_output['assetId']}"}

    return {"type": "text", "content": str(final_output)}


# ── Model-level retry (503 overloaded) ────────────────────────────────────────
async def _generate_with_fallback(llm_client, models: list[str], **kwargs) -> object:
    """
    Try each model in order. Skip to next on 503 UNAVAILABLE.
    Raises the last exception if all models fail.
    """
    last_exc = None
    for model in models:
        try:
            logger.info(f"LLM: Trying model={model}")
            return await llm_client.aio.models.generate_content(model=model, **kwargs)
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                logger.warning(f"LLM: {model} is overloaded (503), trying next fallback...")
                last_exc = e
                continue
            raise  # any other error (401, 429, etc.) — don't swallow
    logger.error("LLM: All fallback models exhausted.")
    raise last_exc


# ── Fallback: TTS via Gemini ───────────────────────────────────────────────────
async def _fallback_tts(text: str, api_key: str) -> dict:
    """
    Generate speech from text using Gemini TTS model.
    Saves the audio as a .wav file in ASSETS_DIR and returns a local URL.
    Falls back to a text message if TTS generation fails.
    """
    logger.info(f"FALLBACK TTS: Generating audio...")
    try:
        llm_client = genai.Client(api_key=api_key)
        response   = await llm_client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(text=text)],
                )
            ],
            config=genai_types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai_types.SpeechConfig(
                    voice_config=genai_types.VoiceConfig(
                        prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                            voice_name="Aoede"
                        )
                    )
                ),
            ),
        )
        logger.info(f"FALLBACK TTS: finish_reason={response.candidates[0].finish_reason if response.candidates else 'no candidates'}")

        audio_data = None
        for candidate in (response.candidates or []):
            parts_list = []
            if candidate.content and candidate.content.parts:
                parts_list = candidate.content.parts
            elif hasattr(candidate, "parts"):
                parts_list = candidate.parts or []
            for part in parts_list:
                inline = getattr(part, "inline_data", None)
                if inline:
                    data = getattr(inline, "data", None)
                    if data:
                        audio_data = data
                        logger.info(f"FALLBACK TTS: Audio found — {len(data)} bytes, mime={getattr(inline, 'mime_type', 'unknown')}")
                        break
            if audio_data:
                break

        if not audio_data and hasattr(response, "audio") and response.audio:
            audio_data = response.audio

        if not audio_data:
            # Try regular flash model with audio modality as last resort
            logger.warning("FALLBACK TTS: Retrying with standard model + AUDIO modality...")
            response2 = await llm_client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=[genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(text=f"Say this aloud: {text}")],
                )],
                config=genai_types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=genai_types.SpeechConfig(
                        voice_config=genai_types.VoiceConfig(
                            prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                                voice_name="Aoede"
                            )
                        )
                    ),
                ),
            )
            for candidate in (response2.candidates or []):
                parts_list = (candidate.content.parts if candidate.content and candidate.content.parts
                              else getattr(candidate, "parts", []) or [])
                for part in parts_list:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        audio_data = inline.data
                        logger.info(f"FALLBACK TTS: Audio from standard model — {len(audio_data)} bytes")
                        break
                if audio_data:
                    break

        if not audio_data:
            raise ValueError("No audio data in TTS response from any model")

        filename = f"tts_{uuid.uuid4().hex[:12]}.wav"
        filepath = os.path.join(ASSETS_DIR, filename)
        with open(filepath, "wb") as f:
            f.write(audio_data)

        logger.info(f"FALLBACK TTS: Saved → {filepath}")
        return {
            "type":     "audio",
            "content":  f"/assets/{filename}",
            "filename": filename,
        }

    except Exception as e:
        logger.error(f"FALLBACK TTS: Failed — {type(e).__name__}: {e}")
        return {
            "type":    "text",
            "content": (
                "🔇 Audio generation is unavailable right now "
                "(backend tools offline, Gemini TTS also failed).\n"
                f"_(Error: {e})_"
            ),
        }


# ── Fallback: text via Gemini ──────────────────────────────────────────────────
async def _fallback_llm(user_message: str, api_key: str) -> dict:
    """
    Answer the user directly with Gemini when MCP is unreachable.
    Detects TTS requests and routes them to _fallback_tts.
    """
    logger.warning("FALLBACK: MCP unavailable — answering directly via Gemini.")

    if _TTS_KEYWORDS.search(user_message):
        logger.info("FALLBACK: TTS keywords detected — attempting Gemini TTS.")
        speak_text = re.sub(
            r"^.*?(speak|say|read.?out|generate.*?speech|tts for|voice for)\s*",
            "",
            user_message,
            flags=re.IGNORECASE,
        ).strip() or user_message
        return await _fallback_tts(speak_text, api_key)

    llm_client = genai.Client(api_key=api_key)
    response   = await _generate_with_fallback(
        llm_client,
        GEMINI_FALLBACK_MODELS,
        contents=[genai_types.Content(
            role="user",
            parts=[genai_types.Part(text=user_message)],
        )],
        config=genai_types.GenerateContentConfig(
            system_instruction=FALLBACK_SYSTEM_PROMPT,
            temperature=0.3,
        ),
    )
    candidate = response.candidates[0]
    parts     = candidate.content.parts if candidate.content else []
    text      = next((p.text for p in parts if p.text), "")
    if not text.strip():
        text = "Sorry, I could not generate a response. Please try again later."
    return {"type": "text", "content": text}

# ── Direct API Integration ─────────────────────────────────────────────────────
async def call_translate_api(text: str, source_lang: str, target_lang: str, headers: dict) -> dict:
    url = f"{API_BASE_URL}/model/text/translate"
    params = {
        "model_name": "nllb-600M",
        "source_language": source_lang or "eng_Latn",
        "target_language": target_lang or "hin_Deva"
    }
    logger.info(f"Direct API Call: Translating to {params['target_language']}")
    async with httpx.AsyncClient() as client:
        res = await client.post(url, headers=headers, params=params, json=[text], timeout=30)
        res.raise_for_status()
        data = res.json()
        job_id = _parse_job_id(json.dumps(data))
        if job_id:
            final_output = await _poll_job(job_id, headers)
            if final_output is None:
                raise JobFailedError("Job failed")
            return _extract_final_result(final_output)
        return {"type": "text", "content": str(data)}

async def call_tts_api(text: str, language: str, headers: dict) -> dict:
    url = f"{API_BASE_URL}/model/audio/generate"
    params = {
        "model_name": "mms-tts-hin",
        "language": language or "hi"
    }
    logger.info(f"Direct API Call: Generating Audio (TTS) in {params['language']}")
    async with httpx.AsyncClient() as client:
        res = await client.post(url, headers=headers, params=params, json=[text], timeout=30)
        res.raise_for_status()
        data = res.json()
        job_id = _parse_job_id(json.dumps(data))
        if job_id:
            final_output = await _poll_job(job_id, headers)
            if final_output is None:
                raise JobFailedError("Job failed")
            return _extract_final_result(final_output)
        return {"type": "text", "content": str(data)}

async def call_llm_task_api(text: str, headers: dict) -> dict:
    url = f"{API_BASE_URL}/model/llm/tasks"
    payload = {"task": "general_chat", "input": text}
    logger.info(f"Direct API Call: LLM Task")
    async with httpx.AsyncClient() as client:
        res = await client.post(url, headers=headers, json=payload, timeout=30)
        res.raise_for_status()
        data = res.json()
        job_id = _parse_job_id(json.dumps(data))
        if job_id:
            final_output = await _poll_job(job_id, headers)
            if final_output is None:
                raise JobFailedError("Job failed")
            return _extract_final_result(final_output)
        return {"type": "text", "content": str(data)}

# ── Intent Parsing ─────────────────────────────────────────────────────────────
async def parse_intent(user_message: str, api_key: str) -> dict:
    try:
        llm_client = genai.Client(api_key=api_key)
        response = await _generate_with_fallback(
            llm_client,
            GEMINI_FALLBACK_MODELS,
            contents=[genai_types.Content(role="user", parts=[genai_types.Part(text=user_message)])],
            config=genai_types.GenerateContentConfig(
                system_instruction=INTENT_PROMPT,
                temperature=0,
                response_mime_type="application/json"
            )
        )
        text = next((p.text for p in response.candidates[0].content.parts if p.text), "{}")
        return json.loads(text)
    except Exception as e:
        logger.error(f"Intent parsing failed: {e}")
        return {"intent": "UNKNOWN"}


# ── Main entry point ───────────────────────────────────────────────────────────
async def run_agent(user_message: str, session_id: str = "default_session") -> dict:
    logger.info("=" * 50)
    logger.info(f"NEW REQUEST: {user_message} (Session: {session_id})")
    logger.info("=" * 50)

    check_env()

    token   = await get_mcp_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    api_key = os.getenv("GOOGLE_API_KEY")

    if session_id not in SESSIONS:
        SESSIONS[session_id] = {"state": "IDLE", "feature": None}

    session_state = SESSIONS[session_id]

    try:
        # STEP 1: Parse intent using LLM
        intent_data = await parse_intent(user_message, api_key)
        intent = intent_data.get("intent", "UNKNOWN")
        logger.info(f"Parsed Intent: {intent}")

        # If it's a greeting, return the menu
        if intent == "GREETING" or user_message.lower().strip() in ["hi", "hello", "menu", "help"]:
            SESSIONS[session_id]["state"] = "AWAITING_FEATURE"
            menu = (
                " Welcome to Vachan AI Chatbot. Here are the available features:\n\n"
                "1. Text Translation\n"
                "2. Audio Transcription (STT)\n"
                "3. Text to Speech (TTS)\n"
                "4. General LLM Chat\n\n"
                "Please select what you would like to do, or just directly ask me to translate or speak something!"
            )
            return {"type": "text", "content": menu}

        # If we are waiting for a feature selection from the menu
        if session_state["state"] == "AWAITING_FEATURE":
            if "1" in user_message or "translation" in user_message.lower():
                SESSIONS[session_id]["state"] = "AWAITING_INPUT_TRANSLATE"
                return {"type": "text", "content": "Got it! Please provide the text and the target language for translation."}
            elif "2" in user_message or "transcription" in user_message.lower():
                return {"type": "text", "content": "Please upload an audio file to transcribe."}
            elif "3" in user_message or "speech" in user_message.lower():
                SESSIONS[session_id]["state"] = "AWAITING_INPUT_TTS"
                return {"type": "text", "content": "Got it! Please provide the text to convert to speech."}
            elif "4" in user_message or "general" in user_message.lower():
                SESSIONS[session_id]["state"] = "AWAITING_INPUT_GENERAL"
                return {"type": "text", "content": "What's on your mind?"}

        # STEP 2: Handle Direct execution based on intent (bypassing state) or based on state
        text_content = intent_data.get("text_content") or user_message
        target_language = intent_data.get("target_language")
        source_language = intent_data.get("source_language")

        try:
            if intent == "TRANSLATE_TEXT" or session_state["state"] == "AWAITING_INPUT_TRANSLATE":
                if not target_language:
                    return {"type": "text", "content": "Please specify the target language."}
                # Execute Direct Translation API
                SESSIONS[session_id]["state"] = "IDLE"
                return await call_translate_api(text_content, source_language, target_language, headers)

            if intent == "TTS" or session_state["state"] == "AWAITING_INPUT_TTS":
                # Execute Direct TTS API
                SESSIONS[session_id]["state"] = "IDLE"
                return await call_tts_api(text_content, target_language, headers)

            if intent == "GENERAL" or session_state["state"] == "AWAITING_INPUT_GENERAL":
                # Execute Direct LLM Task
                SESSIONS[session_id]["state"] = "IDLE"
                return await call_llm_task_api(text_content, headers)

        except Exception as api_err:
            logger.warning(f"Specific API failed ({type(api_err).__name__}: {api_err}). Falling back to MCP...")

        # STEP 3: Fallback 1 - Use MCP dynamically if intent is unknown, complex, or specific API failed
        logger.info("Proceeding to MCP fallback...")
        try:
            async with sse_client(url=MCP_URL, headers=headers) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    mcp_tools = (await session.list_tools()).tools
                    function_declarations = build_function_declarations(mcp_tools)
                    gemini_tools = [genai_types.Tool(function_declarations=function_declarations)]

                    llm_client = genai.Client(api_key=api_key)
                    response = await _generate_with_fallback(
                        llm_client,
                        GEMINI_FALLBACK_MODELS,
                        contents=[genai_types.Content(
                            role="user",
                            parts=[genai_types.Part(text=user_message)],
                        )],
                        config=genai_types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            tools=gemini_tools,
                            temperature=0,
                        ),
                    )

                    parts         = response.candidates[0].content.parts if response.candidates[0].content else []
                    function_call = None
                    text_response = None
                    for part in parts:
                        if part.function_call:
                            function_call = part.function_call
                            break
                        if part.text:
                            text_response = part.text

                    if function_call:
                        tool_name = function_call.name
                        tool_args = dict(function_call.args) if function_call.args else {}
                        logger.info(f"MCP Tool: {tool_name} | Args: {json.dumps(tool_args, indent=2)}")

                        try:
                            call_result = await session.call_tool(tool_name, arguments=tool_args)
                            result_text = _extract_text_from_tool_result(call_result)
                        except Exception as e:
                            logger.error(f"Backend: Tool failed: {e}")
                            return {"type": "text", "content": f"Backend Error: {e}"}

                        job_id = _parse_job_id(result_text)
                        if job_id:
                            final_output = await _poll_job(job_id, headers)
                            if final_output is None:
                                raise JobFailedError("Backend job failed or timed out.")
                            return _extract_final_result(final_output)

                        return {"type": "text", "content": result_text}

                    if not text_response or not text_response.strip():
                        return {"type": "text", "content": "Empty response received. Please try again."}
                    return {"type": "text", "content": text_response}

        except Exception as e:
            raise e # Let the outer block handle MCP connectivity fallback to Gemini

    except Exception as e:
        import traceback
        inner   = e.exceptions[0] if isinstance(e, ExceptionGroup) else e
        err_str      = str(inner)
        err_type     = type(inner).__name__
        err_combined = f"{err_type} {err_str}"   # e.g. "ConnectTimeout " or "HTTPStatusError 400 ..."
        logger.error(f"Agent error: {err_type}: {err_str[:300]}")

        # 429 quota exhausted
        if "429" in err_combined or "RESOURCE_EXHAUSTED" in err_combined:
            delay = re.search(r"retryDelay.*?(\d+)s", err_combined)
            secs  = delay.group(1) if delay else "60"
            logger.warning(f"Quota exhausted. Retry in {secs}s.")
            return {"type": "text", "content": f"⚠️ AI quota exhausted. Please retry in {secs} seconds."}

        # API / MCP connectivity / server error → fallback
        mcp_errors = ("ConnectTimeout", "ConnectError", "400", "401", "403", "503", "TimeoutException", "JobFailedError")
        if any(x in err_combined for x in mcp_errors):
            logger.warning(f"MCP error ({err_type}) — triggering Gemini fallback.")
            return await _fallback_llm(user_message, api_key)

        logger.error(traceback.format_exc())
        raise inner

    finally:
        logger.info("AGENT REQUEST COMPLETE.")
        logger.info("=" * 50)