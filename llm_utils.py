import subprocess
import openai
import google.generativeai as genai
import json
import logging

# ---------------------------
#  Ollama (local inference)
# ---------------------------
def evaluate_with_ollama(prompt, model="phi"):
    """Run a local Ollama model."""
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode("utf-8"),
            capture_output=True,
            check=True
        )
        return result.stdout.decode("utf-8").strip()
    except subprocess.CalledProcessError as e:
        return f"[Ollama Error] {e.stderr.decode('utf-8')}"
    except Exception as e:
        return f"[Ollama Error] {str(e)}"

# ---------------------------
#  OpenAI API
# ---------------------------
def evaluate_with_openai(prompt, model="gpt-4o-mini", api_key=None):
    """Use OpenAI API."""
    try:
        if api_key:
            openai.api_key = api_key
        response = openai.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[OpenAI Error] {str(e)}"

# ---------------------------
#  Google Gemini API
# ---------------------------
def evaluate_with_gemini(prompt, model="gemini-1.5-pro", api_key=None):
    """Use Google Gemini API."""
    try:
        if api_key:
            genai.configure(api_key=api_key)

        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(prompt)

        # Some Gemini responses are in structured parts
        if hasattr(response, "text") and response.text:
            return response.text.strip()
        elif getattr(response, "candidates", None):
            return response.candidates[0].content.parts[0].text.strip()
        else:
            return "[Gemini Error] No response text found"
    except Exception as e:
        return f"[Gemini Error] {str(e)}"

# ---------------------------
#  Unified Wrapper
# ---------------------------
def evaluate(prompt, engine="ollama", **kwargs):
    """
    Unified entry point:
    engine = "ollama" | "openai" | "gemini"
    kwargs may include: model, api_key
    """
    engine = (engine or "ollama").lower()
    if engine == "ollama":
        return evaluate_with_ollama(prompt, kwargs.get("model", "phi"))
    elif engine == "openai":
        return evaluate_with_openai(prompt, kwargs.get("model", "gpt-4o-mini"), kwargs.get("api_key"))
    elif engine == "gemini":
        return evaluate_with_gemini(prompt, kwargs.get("model", "gemini-1.5-pro"), kwargs.get("api_key"))
    else:
        raise ValueError(f"Unknown engine: {engine}")

# ---------------------------
#  Extract all possible BRD headers
# ---------------------------
def extract_all_headers(text):
    """
    Find potential section headers in the BRD text.
    Handles both numbered and capitalized formats.
    """
    pattern = r"(?:^|\n)\s*\d*\.?\s*([A-Z][A-Za-z ]{3,})"
    headers = re.findall(pattern, text)
    headers = list(set(h.strip() for h in headers if len(h.strip().split()) <= 6))
    return headers

def parse_json_response(response):
    """
    Robustly extract a JSON-like object from a model response.
    Tries: json.loads -> ast.literal_eval -> small heuristics -> None
    """
    m = re.search(r"\{[\s\S]*\}", response)
    if not m:
        return None
    blob = m.group(0).strip()
    # Try strict JSON first
    try:
        return json.loads(blob)
    except Exception:
        pass
    # Try Python literal (single quotes)
    try:
        return ast.literal_eval(blob)
    except Exception:
        pass
    # Heuristic: replace single quotes with double quotes (only as last resort)
    try:
        fixed = blob.replace("'", '"')
        return json.loads(fixed)
    except Exception:
        logging.debug("parse_json_response: failed to normalize response", exc_info=True)
        return None

# ---------------------------
#  LLM-based section title mapping
# ---------------------------
def find_matching_section_name(brd_text, config_name, engine="gemini", model="gemini-2.5-flash", api_key=None, headers=None):
    """
    Use an LLM to find the BRD section title that best matches a given config section name.
    Accepts optional precomputed headers list to avoid repeated extraction.
    """
    # no local import here (avoid circular import)
    headers = headers or extract_all_headers(brd_text)
    if not headers:
        logging.warning("⚠️ No headers found in BRD text. Using config name as fallback.")
        return config_name

    logging.info(f"📋 Found {len(headers)} sections: {headers}")

    prompt = f"""
            You are an expert in analyzing Business Requirement Documents (BRDs).
            Given the following list of section titles from a BRD and one expected section title from the evaluator config,
            determine which section title (if any) corresponds to the same concept or meaning.

            Expected Section: "{config_name}"

            Available BRD Sections:
            {json.dumps(headers, indent=2)}

            Respond strictly in JSON format as:
            {{
            "best_match": "<exact BRD section title that means the same as the expected section, or null if none>",
            "reason": "<brief reason for your choice>"
            }}
                """

    try:
        response = evaluate(prompt, engine=engine, model=model, api_key=api_key)
        parsed = parse_json_response(response)
        if parsed:
            best_match = parsed.get("best_match")
            reason = parsed.get("reason", "")
            if best_match:
                logging.info(f"[LLM Mapping] '{config_name}' → '{best_match}' ({reason})")
                return best_match
            logging.info(f"[LLM] No match found for '{config_name}', using original name")
            return config_name
        else:
            logging.warning(f"⚠️ Could not parse structured match for '{config_name}'. Raw output: {response}")
            return config_name
    except Exception as e:
        logging.warning(f"❌ LLM section mapping failed for '{config_name}': {e}")
        return config_name
