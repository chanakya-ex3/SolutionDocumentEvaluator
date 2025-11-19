import os
import zipfile
from io import BytesIO
from PIL import Image
from docx import Document
from xml.etree import ElementTree as ET
import json


def extract_metadata(doc):
    props = doc.core_properties
    return {
        "title": props.title,
        "author": props.author,
        "created": props.created.isoformat() if props.created else None,
        "modified": props.modified.isoformat() if props.modified else None,
        "subject": props.subject,
        "keywords": props.keywords,
        "last_modified_by": props.last_modified_by,
    }


def extract_comments(path):
    comments = []
    with zipfile.ZipFile(path, "r") as docx_zip:
        comment_files = [f for f in docx_zip.namelist() if "comments.xml" in f]
        if not comment_files:
            return comments
        xml_content = docx_zip.read(comment_files[0])
        tree = ET.fromstring(xml_content)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for cmt in tree.findall(".//w:comment", ns):
            text = "".join(t.text for t in cmt.findall(".//w:t", ns) if t.text)
            author = cmt.attrib.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}author", "Unknown")
            comments.append({"author": author, "text": text})
    return comments


def extract_images(path, output_dir="extracted_images"):
    os.makedirs(output_dir, exist_ok=True)
    images_map = {}
    with zipfile.ZipFile(path, "r") as docx_zip:
        for file in docx_zip.namelist():
            if file.startswith("word/media/"):
                img_bytes = docx_zip.read(file)
                img_name = os.path.basename(file)
                img_path = os.path.join(output_dir, img_name)
                with open(img_path, "wb") as f:
                    f.write(img_bytes)
                images_map[img_name] = img_path
    return images_map


def build_document_tree(doc, image_map):
    """
    Creates a nested structure:
    [
      {
        "heading": "Main Heading",
        "level": 1,
        "content": [
          {"type": "paragraph", "text": "..."},
          {"type": "table", "rows": [...]},
          {"type": "image", "path": "..."}
        ],
        "subsections": [...]
      }
    ]
    """
    sections = []
    stack = []

    def new_section(level, heading):
        sec = {"heading": heading, "level": level, "content": [], "subsections": []}
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        if stack:
            stack[-1]["subsections"].append(sec)
        else:
            sections.append(sec)
        stack.append(sec)

    # Helper to add content to the current section
    def add_content(item):
        if stack:
            stack[-1]["content"].append(item)
        else:
            # if no heading, create a default section
            if not sections:
                sections.append({"heading": None, "level": 0, "content": [], "subsections": []})
            sections[0]["content"].append(item)

    # Word stores paragraphs and tables in same order in document._element.body
    for block in doc.element.body:
        tag = block.tag.split("}")[-1]
        if tag == "p":  # paragraph
            para = block
            text = "".join(node.text for node in para.iter() if node.tag.endswith("}t") and node.text)
            if not text.strip():
                continue

            # detect heading level
            p = None
            for paragraph in doc.paragraphs:
                if paragraph._p == para:
                    p = paragraph
                    break

            if p and p.style.name.startswith("Heading"):
                level = int(p.style.name.split(" ")[-1]) if p.style.name.split(" ")[-1].isdigit() else 1
                new_section(level, text.strip())
            else:
                add_content({"type": "paragraph", "text": text.strip()})

        elif tag == "tbl":  # table
            table = None
            for t in doc.tables:
                if t._tbl == block:
                    table = t
                    break
            if table:
                rows = []
                for row in table.rows:
                    rows.append([cell.text.strip() for cell in row.cells])
                add_content({"type": "table", "rows": rows})

        elif tag == "drawing":  # embedded image (rare direct case)
            for img_name, img_path in image_map.items():
                add_content({"type": "image", "path": img_path})

    return sections


def extract_docx_nested(path):
    doc = Document(path)
    image_map = extract_images(path)
    return {
        "Metadata": extract_metadata(doc),
        "Structure": build_document_tree(doc, image_map),
        "Comments": extract_comments(path)
    }


if __name__ == "__main__":
    file_path = "./inputs/hfc_brd.docx"  # change this to your file
    result = extract_docx_nested(file_path)

    with open("docx_fully_nested.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("✅ Done!")
    print("📂 Saved structured file: docx_fully_nested.json")
    print("🖼️ Images saved to extracted_images/")
