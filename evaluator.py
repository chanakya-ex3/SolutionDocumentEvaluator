import os
import re
import json
import asyncio
import pdfplumber
import docx
import logging
from llm_utils import evaluate, extract_all_headers, find_matching_section_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBPlSn2f-D2iNqM_SnlXjrAICqv7MnODdI")

# ----------------------------
# File Utilities
# ----------------------------
def extract_text_from_pdf(file_path):
    text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return "\n".join(text).strip()

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def load_brd(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext == ".docx":
        return extract_text_from_docx(path)
    elif ext in [".txt", ""]:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# ----------------------------
# Config Loader
# ----------------------------
def load_config(path="brd_structure.json"):
    with open(path) as f:
        return json.load(f)

# ----------------------------
# Section Extraction (Improved)
# ----------------------------
def extract_section(text, section_name):
    """
    Extract section text by finding the section header and all content until the next section.
    More flexible pattern matching to handle various formats.
    """
    if not section_name or not section_name.strip():
        return ""
    
    # Try multiple patterns for robustness
    patterns = [
        # Pattern 1: Numbered section (e.g., "1. Section Name")
        rf"(?:^|\n)\s*\d+\.\s*{re.escape(section_name)}\s*(?:\n|:)([\s\S]*?)(?=\n\s*\d+\.|$)",
        # Pattern 2: Un-numbered section with colon (e.g., "Section Name:")
        rf"(?:^|\n)\s*{re.escape(section_name)}\s*:\s*([\s\S]*?)(?=\n[A-Z][A-Za-z ]+:|$)",
        # Pattern 3: Section with heading style (e.g., "## Section Name")
        rf"(?:^|\n)#+\s*{re.escape(section_name)}\s*(?:\n|$)([\s\S]*?)(?=\n#+|$)",
        # Pattern 4: Case-insensitive simple match
        rf"(?:^|\n)\s*{re.escape(section_name)}\s*(?:\n|$)([\s\S]*?)(?=\n[A-Z][A-Za-z ]+|$)",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            content = match.group(1) if match.groups() else match.group(0)
            return content.strip()
    
    # Fallback: Case-insensitive substring search
    section_lower = section_name.lower()
    text_lines = text.split('\n')
    start_idx = None
    
    for i, line in enumerate(text_lines):
        if section_lower in line.lower():
            start_idx = i
            break
    
    if start_idx is not None:
        # Collect lines until next major section header
        section_lines = [text_lines[start_idx]]
        for i in range(start_idx + 1, len(text_lines)):
            line = text_lines[i].strip()
            # Stop at next section (heuristic: line starts with number or is all caps)
            if line and (re.match(r'^\d+\.', line) or (len(line) > 3 and line.isupper())):
                break
            section_lines.append(text_lines[i])
        
        return '\n'.join(section_lines).strip()
    
    logging.warning(f"⚠️ Section '{section_name}' not found in BRD")
    return ""

# ----------------------------
# Section Evaluation
# ----------------------------
async def evaluate_section(section_text, section_config, use_llm=True):
    name = section_config["name"]
    keywords = section_config.get("keywords", [])
    context_checks = section_config.get("context_checks", [])

    present = bool(section_text.strip())
    keyword_score = (
        sum(k.lower() in section_text.lower() for k in keywords) / len(keywords)
        if (present and keywords) else 0
    )

    context_score = 0
    satisfied_points, missing_points = [], []
    justification = "Section missing or incomplete."

    if use_llm and present:
        prompt = f"""
You are evaluating a section of a Business Requirement Document (BRD) for completeness and clarity.

Section Name: {name}
Evaluation Criteria:
{json.dumps(context_checks, indent=2)}

--- SECTION START ---
{section_text}
--- SECTION END ---

For each evaluation criterion:
- Identify whether it is clearly satisfied in the section or not.
- Then, assign an overall score (0.0-1.0) for completeness and clarity.

Respond STRICTLY in JSON format as follows:
{{
  "score": <float between 0.0 and 1.0>,
  "satisfied_points": ["...list of criteria satisfied..."],
  "missing_points": ["...list of criteria not met..."],
  "summary_reason": "<1-2 line string summary explaining the score>"
}}
        """

        try:
            response = await asyncio.to_thread(
                evaluate, prompt, engine="gemini", model="gemini-2.5-flash", api_key=API_KEY
            )

            match = re.search(r"\{[\s\S]*\}", response)
            if match:
                parsed = json.loads(match.group(0))
                context_score = float(parsed.get("score", 0))
                satisfied_points = parsed.get("satisfied_points", [])
                missing_points = parsed.get("missing_points", [])
                justification = parsed.get("summary_reason", "No explanation provided.")
            else:
                score_match = re.search(r"(\d\.\d+)", response)
                if score_match:
                    context_score = float(score_match.group(1))
                justification = response.strip()

        except Exception as e:
            logging.warning(f"LLM evaluation failed for section '{name}': {e}")

    final_score = round((0.4 * present) + (0.3 * keyword_score) + (0.3 * context_score), 2)

    return {
        "section": name,
        "present": present,
        "keyword_score": round(keyword_score, 2),
        "context_score": round(context_score, 2),
        "final_score": final_score,
        "satisfied_points": satisfied_points,
        "missing_points": missing_points,
        "summary_reason": justification
    }

# ----------------------------
# Batch Runner with Section Mapping
# ----------------------------
async def process_brd(brd_path, config, output_dir="outputs", use_llm=True):
    logging.info(f"Processing {brd_path}")
    text = await asyncio.to_thread(load_brd, brd_path)

    # Compute headers once per BRD and reuse for all mappings
    headers = extract_all_headers(text)

    tasks = []
    for s in config["sections"]:
        # Map config section name to actual BRD section name (pass cached headers)
        matched_name = await asyncio.to_thread(
            find_matching_section_name,
            text,
            s["name"],
            engine="gemini",
            model="gemini-2.5-flash",
            api_key=API_KEY,
            headers=headers
        )

        actual_section_name = matched_name or s["name"]
        logging.info(f"[Mapping] '{s['name']}' → '{actual_section_name}'")

        section_text = extract_section(text, actual_section_name)
        tasks.append(evaluate_section(section_text, s, use_llm))

    results = await asyncio.gather(*tasks)
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{os.path.basename(brd_path)}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logging.info(f"✅ Saved report: {output_path}")
    return results

# ----------------------------
# Entry Point
# ----------------------------
async def main():
    inputs_dir = "./inputs"
    
    # Ensure inputs directory exists
    if not os.path.exists(inputs_dir):
        logging.error(f"❌ Directory {inputs_dir} not found")
        return
    
    config = load_config()
    
    # Only process files inside ./inputs
    brd_files = [
        os.path.join(inputs_dir, f) 
        for f in os.listdir(inputs_dir) 
        if f.lower().endswith((".pdf", ".docx", ".txt")) and os.path.isfile(os.path.join(inputs_dir, f))
    ]
    
    if not brd_files:
        logging.warning(f"⚠️ No BRD files found in {inputs_dir}")
        return
    
    logging.info(f"📄 Found {len(brd_files)} file(s) to process")
    
    for brd_file in brd_files:
        await process_brd(brd_file, config, use_llm=True)

if __name__ == "__main__":
    asyncio.run(main())
