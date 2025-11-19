import os
import re
import json
import asyncio
import logging
from llm_utils import evaluate
from brd_extractor import extract_docx_nested

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyBPlSn2f-D2iNqM_SnlXjrAICqv7MnODdI")


# =====================================================
#  CONFIG LOADER
# =====================================================
def load_config(path="brd_structure.json"):
    # Load BRD evaluation configuration from JSON file
    with open(path) as f:
        return json.load(f)

# =====================================================
#  BRD LOADER (Uses nested extractor)
# =====================================================
def load_brd(path):
    """Load BRD file using nested extraction for DOCX files."""
    ext = os.path.splitext(path)[1].lower()
    
    if ext == ".docx":
        # Use the nested extractor for better structure
        result = extract_docx_nested(path)
        return result
    elif ext == ".pdf":
        logging.warning("⚠️ PDF support not implemented. Use DOCX format.")
        return None
    elif ext in [".txt", ""]:
        with open(path, "r", encoding="utf-8") as f:
            return {"Structure": [{"heading": None, "content": [{"type": "paragraph", "text": f.read()}]}]}
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# =====================================================
#  SECTION EXTRACTION FROM NESTED STRUCTURE
# =====================================================
def flatten_structure(sections, depth=0):
    """
    Flatten nested structure into a list of (heading, content_text) tuples.
    Preserves hierarchy information.
    """
    return sections

def _extract_text_from_content(content_list):
    """Extract plain text from content list (paragraphs, tables, etc.)."""
    text_parts = []
    for item in content_list:
        item_type = item.get("type")
        if item_type == "paragraph":
            text_parts.append(item.get("text", ""))
        elif item_type == "table":
            rows = item.get("rows", [])
            for row in rows:
                text_parts.append(" | ".join(str(cell) for cell in row))
        elif item_type == "image":
            text_parts.append(f"[IMAGE: {item.get('path', 'unknown')}]")
    return "\n".join(text_parts).strip()

def extract_section_from_nested(brd_data, section_name):
    """
    Extract section content (full JSON object) from nested BRD structure.
    Direct matching only: section_name must match a heading exactly (case-insensitive).
    Returns: dict with full content structure or None if not found
    """
    if not isinstance(brd_data, dict) or "Structure" not in brd_data:
        logging.warning("⚠️ Invalid BRD structure")
        return None
    
    if not section_name:
        logging.warning("⚠️ Section name is empty")
        return None
    
    sections = brd_data.get("Structure", [])
    flattened = flatten_structure(sections)
    
    # Direct exact match (case-insensitive)
    section_name_lower = section_name.strip().lower()
    for section in flattened:
        heading = section.get("heading")
        if heading and heading == section_name:
            logging.info(f"✅ Found section: '{heading}'")
            return section
    
    logging.warning(f"⚠️ Section '{section_name}' not found in BRD")
    return None

# =====================================================
#  SECTION MAPPING (LLM)
# =====================================================
async def map_all_sections(brd_data, expected_sections, api_key=API_KEY):
    """
    Map expected section names to actual BRD section headings.
    """
    if not isinstance(brd_data, dict) or "Structure" not in brd_data:
        logging.error("❌ Invalid BRD data structure")
        return {s: None for s in expected_sections}
    
    # Extract all headings from the BRD
    sections = brd_data.get("Structure", [])
    flattened = flatten_structure(sections)
    available_headings = [s["heading"] for s in flattened if s["heading"]]
    
    if not available_headings:
        logging.warning("⚠️ No headings found in BRD")
        return {s: None for s in expected_sections}
    
    logging.info(f"📋 Available BRD headings ({len(available_headings)}): {available_headings}")
    
    prompt = f"""
            You are helping to match section headers from a Business Requirement Document (BRD).

            Expected Section Names:
            {json.dumps(expected_sections, indent=2)}

            Available BRD Section Headings:
            {json.dumps(available_headings, indent=2)}

            Find the closest match for each expected section name from the available BRD headings.
            If no suitable match exists, return null.

            Respond STRICTLY in JSON format as:
            {{
            "mappings": {{
                "<expected_section_name>": "<matched_heading or null>"
            }}
            }}
            """
    
    response = await asyncio.to_thread(
        evaluate,
        prompt,
        engine="gemini",
        model="gemini-2.0-flash",
        api_key=api_key
    )

    match = re.search(r"\{[\s\S]*\}", response)
    if not match:
        logging.error("❌ Mapping response invalid from Gemini")
        return {s: None for s in expected_sections}

    try:
        parsed = json.loads(match.group(0))
        mappings = parsed.get("mappings", {})
        logging.info(f"✅ Section Mappings: {json.dumps(mappings, indent=2)}")
        return mappings
    except Exception as e:
        logging.error(f"❌ Failed to parse mapping JSON: {e}")
        return {s: None for s in expected_sections}

# =====================================================
#  SECTION EVALUATION (LLM)
# =====================================================
async def evaluate_section(section_data, section_config, api_key=API_KEY):
    """
    Evaluate a single section using Gemini API.
    Accepts the full section JSON object. Treat section as PRESENT if the
    section object exists (even if it has no plain text). Plain-text is used
    only for keyword scoring; LLM is given the full JSON regardless.
    """
    name = section_config["name"]
    keywords = section_config.get("keywords", [])
    context_checks = section_config.get("context_checks", [])

    # Consider section present if the JSON object exists (tables-only sections count)
    section_exists = section_data is not None

    # Extract plain text only for keyword matching (may be empty for table-only sections)
    section_text = ""
    if section_exists:
        section_text = _extract_text_from_content(section_data.get("content", []))

    has_text = bool(section_text.strip())

    keyword_score = (
        sum(k.lower() in section_text.lower() for k in keywords) / len(keywords)
        if (has_text and keywords) else 0
    )

    context_score = 0.0
    satisfied_points, missing_points = [], []
    justification = "Section missing or incomplete."

    if section_exists:
        # Always pass the full JSON object to the LLM for evaluation
        section_json_str = json.dumps(section_data, indent=2)

        logging.info(f"\n{'='*80}")
        logging.info(f"📝 EVALUATING SECTION: {name}")
        logging.info(f"{'='*80}")
        logging.info(f"Section content ({len(section_json_str)} chars):\n{section_json_str[:1000]}{'...(truncated)' if len(section_json_str) > 1000 else ''}")
        logging.info(f"{'='*80}\n")

        prompt = f"""
            You are evaluating a section of a BRD for completeness and clarity.

            Section Name: {name}
            Evaluation Criteria:
            {json.dumps(context_checks, indent=2)}

            --- SECTION CONTENT (JSON FORMAT) ---
            {section_json_str}
            --- END SECTION ---

            This section content includes paragraphs, tables, and other structured data.
            Analyze the complete content including all tables, data, and text.

            For each evaluation criterion:
            - Identify which points are clearly satisfied and which are missing.
            - Then assign a score (0.0–1.0) for completeness and clarity.

            Respond in JSON format:
            {{
            "score": <float>,
            "satisfied_points": ["..."],
            "missing_points": ["..."],
            "summary_reason": "<brief reason>"
            }}
            """
        try:
            response = await asyncio.to_thread(
                evaluate,
                prompt,
                engine="gemini",
                model="gemini-2.0-flash",
                api_key=api_key
            )
            match = re.search(r"\{[\s\S]*\}", response)
            if match:
                parsed = json.loads(match.group(0))
                context_score = float(parsed.get("score", 0))
                satisfied_points = parsed.get("satisfied_points", [])
                missing_points = parsed.get("missing_points", [])
                justification = parsed.get("summary_reason", "")
                logging.info(f"✅ Section '{name}' evaluated with score {context_score}")
            else:
                logging.warning(f"⚠️ LLM response for section '{name}' did not contain JSON")
        except Exception as e:
            logging.warning(f"⚠️ LLM evaluation failed for section '{name}': {e}")
    else:
        logging.warning(f"⚠️ Section '{name}' not found (section_data is None)")

    # Use section existence (not plain-text presence) as the primary "present" signal
    final_score = round((0.4 * (1 if section_exists else 0)) + (0.3 * keyword_score) + (0.3 * context_score), 2)

    return {
        "section": name,
        "present": bool(section_exists),
        "has_text": has_text,
        "keyword_score": round(keyword_score, 2),
        "context_score": round(context_score, 2),
        "final_score": final_score,
        "satisfied_points": satisfied_points,
        "missing_points": missing_points,
        "summary_reason": justification
    }

# =====================================================
#  MAIN PROCESSOR
# =====================================================
async def process_brd(brd_path, config, output_dir="outputs"):
    """
    Main processor: Load BRD, map sections, and evaluate.
    """
    logging.info(f"📄 Processing {brd_path}")
    
    brd_data = await asyncio.to_thread(load_brd, brd_path)
    if not brd_data:
        logging.error(f"❌ Failed to load BRD: {brd_path}")
        return

    # Map expected sections to actual BRD headings
    expected_sections = [s["name"] for s in config["sections"]]
    mappings = await map_all_sections(brd_data, expected_sections)
    # Evaluate each section
    tasks = []
    for s in config["sections"]:
        matched_heading = mappings.get(s["name"])
        # Extract full section object (not just text)
        section_data = extract_section_from_nested(brd_data, matched_heading)
        logging.info(f"🔍 Extracting '{s['name']}' using matched heading: '{matched_heading}'")
        if not section_data:
            logging.warning(f"⚠️ No content extracted for '{s['name']}'")
        if matched_heading == 'Scope':
            print('sextion data for',s['name'],'is',section_data)
        tasks.append(evaluate_section(section_data, s))

    results = await asyncio.gather(*tasks)

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, os.path.basename(brd_path) + ".json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logging.info(f"✅ Saved report to {out_path}")
    return results

# =====================================================
#  ENTRY POINT
# =====================================================
async def main():
    inputs_dir = "./inputs"
    if not os.path.exists(inputs_dir):
        logging.error(f"❌ Directory {inputs_dir} not found")
        return
    
    if not API_KEY:
        logging.error("❌ GEMINI_API_KEY environment variable not set")
        return
    
    config = load_config()
    brd_files = [
        os.path.join(inputs_dir, f)
        for f in os.listdir(inputs_dir)
        if f.lower().endswith((".docx", ".pdf", ".txt"))
    ]

    if not brd_files:
        logging.warning(f"⚠️ No BRD files found in {inputs_dir}")
        return
    
    logging.info(f"📊 Found {len(brd_files)} BRD file(s) to process")
    
    for brd_file in brd_files:
        await process_brd(brd_file, config)

if __name__ == "__main__":
    asyncio.run(main())
