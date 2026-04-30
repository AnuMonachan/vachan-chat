import os
import re
import uuid
import logging
import httpx
import ast
import json
import asyncio
from urllib.parse import urlparse
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession
from mcp.client.sse import sse_client
from schema_fixer import build_function_declarations
from dotenv import load_dotenv

# ── Load environment ───────────────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(script_dir, ".env"), override=True)

MCP_URL     = os.getenv("MCP_URL", "http://192.168.6.2:7000/v2/ai/mcp/").rstrip("/")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
TTS_MODEL    = "gemini-2.5-flash-preview-tts"

# Folder to store locally generated audio files (served by main.py)
ASSETS_DIR = os.path.join(script_dir, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

# ── Prompts ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are the Vachan AI Assistant. You specialize in Indian language services.

Rules:
1. You MUST use the provided tools for all translation, audio generation (TTS), and transcription (STT) requests.
2. For all other questions, explanations, or general chat, you MUST use the `llm_task_runner_v2_ai_model_llm_tasks_post` tool.
3. NEVER answer a question using your own internal knowledge. Always route to the backend tools.
4. If a user asks to "Translate to [Language]", use the `translate_text_v2_ai_model_text_translate_post` tool with the correct language codes.

Available language codes:
- English: eng_Latn  | Hindi: hin_Deva  | Malayalam: mal_Mlym
- Tamil:   tam_Taml  | Telugu: tel_Telu  | Kannada:   kan_Knda
- Bengali: ben_Beng
"""

FALLBACK_SYSTEM_PROMPT = """
You are the Vachan AI Assistant specializing in Indian language services.
The backend tool server is currently unavailable — answer using your own knowledge.
Do your best to help: translate, explain, or answer as accurately as you can.
Always end your response with this line on its own:
_(Answered directly by Gemini — backend tools unavailable)_
"""

# Keywords that indicate the user wants audio/TTS output
_TTS_KEYWORDS = re.compile(
    r"\b(speak|say|audio|voice|tts|speech|read.?out|pronounce|listen|sound|play)\b",
    re.IGNORECASE,
)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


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
        for i in range(30):
            await asyncio.sleep(2)
            try:
                res    = await client.get(job_url, headers=headers)
                status = res.json().get("data", {}).get("status", "") if res.status_code == 200 else ""
                logger.info(f"Poll [{i+1}/30]: {status}")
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


# ── Fallback: TTS via Gemini ───────────────────────────────────────────────────
async def _fallback_tts(text: str, api_key: str) -> dict:
    """
    Generate speech from text using Gemini TTS model.
    Saves the audio as a .wav file in ASSETS_DIR and returns a local URL.
    Falls back to a text message if TTS generation fails.
    """
    logger.info(f"FALLBACK TTS: Generating audio via {TTS_MODEL}...")
    try:
        llm_client = genai.Client(api_key=api_key)
        response   = await llm_client.aio.models.generate_content(
            model=TTS_MODEL,
            contents=text,
            config=genai_types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai_types.SpeechConfig(
                    voice_config=genai_types.VoiceConfig(
                        prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                            voice_name="Aoede"   # clear, neutral English/multilingual voice
                        )
                    )
                ),
            ),
        )

        # Extract raw audio bytes from response
        audio_data = None
        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.data:
                audio_data = part.inline_data.data
                break

        if not audio_data:
            raise ValueError("No audio data in TTS response")

        # Save to assets folder with a unique filename
        filename = f"tts_{uuid.uuid4().hex[:12]}.wav"
        filepath = os.path.join(ASSETS_DIR, filename)
        with open(filepath, "wb") as f:
            f.write(audio_data)

        logger.info(f"FALLBACK TTS: Saved → {filepath}")
        return {
            "type":     "audio",
            "content":  f"/assets/{filename}",   # served by main.py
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

    # If user is asking for audio/speech output, try TTS
    if _TTS_KEYWORDS.search(user_message):
        logger.info("FALLBACK: TTS keywords detected — attempting Gemini TTS.")
        # Extract the text to speak (best effort: everything after common TTS phrases)
        speak_text = re.sub(
            r"^.*?(speak|say|read.?out|generate.*?speech|tts for|voice for)\s*",
            "",
            user_message,
            flags=re.IGNORECASE,
        ).strip() or user_message
        return await _fallback_tts(speak_text, api_key)

    # Otherwise return a text answer
    llm_client = genai.Client(api_key=api_key)
    response   = await llm_client.aio.models.generate_content(
        model=GEMINI_MODEL,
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


# ── Main entry point ───────────────────────────────────────────────────────────
async def run_agent(user_message: str) -> dict:
    logger.info("=" * 50)
    logger.info(f"NEW REQUEST: {user_message}")
    logger.info("=" * 50)

    check_env()

    token   = await get_mcp_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    api_key = os.getenv("GOOGLE_API_KEY")

    logger.info(f"MCP: Connecting to {MCP_URL}")

    try:
        async with sse_client(url=MCP_URL, headers=headers) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # 1. Load tools
                mcp_tools = (await session.list_tools()).tools
                logger.info(f"MCP: Loaded {len(mcp_tools)} tools.")

                # 2. Convert schemas
                function_declarations = build_function_declarations(mcp_tools)
                gemini_tools = [genai_types.Tool(function_declarations=function_declarations)]

                # 3. Invoke LLM
                llm_client = genai.Client(api_key=api_key)
                logger.info(f"LLM: Invoking {GEMINI_MODEL}...")
                response = await llm_client.aio.models.generate_content(
                    model=GEMINI_MODEL,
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

                # 4. Parse response
                parts         = response.candidates[0].content.parts if response.candidates[0].content else []
                function_call = None
                text_response = None
                for part in parts:
                    if part.function_call:
                        function_call = part.function_call
                        break
                    if part.text:
                        text_response = part.text

                logger.info(f"LLM Text: '{text_response}'")
                logger.info(f"LLM Tool Call: {function_call}")

                # 5. Handle tool call
                if function_call:
                    tool_name = function_call.name
                    tool_args = dict(function_call.args) if function_call.args else {}
                    logger.info(f"Tool: {tool_name} | Args: {json.dumps(tool_args, indent=2)}")

                    try:
                        call_result = await session.call_tool(tool_name, arguments=tool_args)
                        result_text = _extract_text_from_tool_result(call_result)
                        logger.info(f"Backend: Response length = {len(result_text)}")
                    except Exception as e:
                        logger.error(f"Backend: Tool failed: {e}")
                        return {"type": "text", "content": f"Backend Error: {e}"}

                    job_id = _parse_job_id(result_text)
                    if job_id:
                        final_output = await _poll_job(job_id, headers)
                        if final_output is None:
                            return {"type": "text", "content": "Backend job failed or timed out."}
                        return _extract_final_result(final_output)

                    return {"type": "text", "content": result_text}

                # 6. Plain text
                if not text_response or not text_response.strip():
                    return {"type": "text", "content": "Empty response received. Please try again."}
                return {"type": "text", "content": text_response}

    except Exception as e:
        import traceback
        inner   = e.exceptions[0] if isinstance(e, ExceptionGroup) else e
        err_str = str(inner)
        logger.error(f"Agent error: {type(inner).__name__}: {err_str[:300]}")

        # 429 quota exhausted
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            delay = re.search(r"retryDelay.*?(\d+)s", err_str)
            secs  = delay.group(1) if delay else "60"
            logger.warning(f"Quota exhausted. Retry in {secs}s.")
            return {"type": "text", "content": f"⚠️ AI quota exhausted. Please retry in {secs} seconds."}

        # MCP connectivity / server error → fallback
        if any(x in err_str for x in ("400", "401", "403", "503", "ConnectTimeout", "ConnectError")):
            logger.warning("MCP error — triggering Gemini fallback.")
            return await _fallback_llm(user_message, api_key)

        logger.error(traceback.format_exc())
        raise inner

    finally:
        logger.info("AGENT REQUEST COMPLETE.")
        logger.info("=" * 50)