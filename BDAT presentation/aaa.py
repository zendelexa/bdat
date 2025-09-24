import os
import json
import shutil
import PyPDF2
import pandas as pd
import base64
from datetime import datetime
import subprocess
import re
import tempfile
import io

import cohere
from cohere import ClientV2

# Configuration
COHERE_API_KEY = "SOPGchlC8mlnZkqIzZA2VPyl20FPVsegJRLs3j4K"
INPUT_PDF_PATH = "Amazon-2024-Annual-Report.pdf"
OUTPUT_BASE_DIR = "financial_report_output"
PAGE_CHUNK_SIZE = 10
MIN_CONFIDENCE_THRESHOLD = 0.7
DPI = 200
POPPLER_BIN_PATH = r"C:\Users\alexe\Downloads\Release-25.07.0-0\poppler-25.07.0\Library\bin"


def setup_directories():
    dirs = [
        OUTPUT_BASE_DIR,
        os.path.join(OUTPUT_BASE_DIR, "temp"),
        os.path.join(OUTPUT_BASE_DIR, "processed_pages"),
        os.path.join(OUTPUT_BASE_DIR, "classified_pages"),
        os.path.join(OUTPUT_BASE_DIR, "extracted_data"),
        os.path.join(OUTPUT_BASE_DIR, "debug_logs")
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

    return dirs


def extract_text_from_pdf(pdf_path):
    """Extract text from PDF using PyPDF2"""
    text_by_page = {}
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text = page.extract_text()
                text_by_page[page_num + 1] = text
        return text_by_page
    except Exception as e:
        print(f"Text extraction error: {e}")
        return {}


def quick_detect_financial_page(page_text):
    """Fast pre-filtering to reduce AI calls"""
    if not page_text or len(page_text.strip()) < 50:
        return False, 0.0

    financial_indicators = [
        '$', 'revenue', 'income', 'balance', 'cash flow', 'financial statement',
        'profit', 'loss', 'assets', 'liabilities', 'equity', 'EBITDA', 'EPS',
        'net income', 'gross profit', 'operating income', 'fiscal year'
    ]

    # Check for financial keywords
    keyword_matches = sum(1 for indicator in financial_indicators
                          if indicator.lower() in page_text.lower())

    # Check for financial number patterns
    financial_patterns = bool(re.search(r'\$\d+[.,]?\d*\s*[million|billion|thousand]?', page_text, re.IGNORECASE))

    # Check for table-like structure (multiple lines with numbers)
    lines = page_text.split('\n')
    table_like_lines = sum(1 for line in lines if len(line.strip()) > 5 and
                           any(char.isdigit() for char in line))

    confidence = min(1.0, (keyword_matches * 0.15 +
                           financial_patterns * 0.3 +
                           (table_like_lines > 2) * 0.4))

    return confidence > 0.3, confidence


def convert_pdf_to_images(pdf_path, page_numbers=None, dpi=DPI):
    """Convert specific PDF pages to images using Poppler"""
    image_paths = []
    output_dir = os.path.join(OUTPUT_BASE_DIR, "processed_pages")

    # Verify Poppler is available
    pdftocairo_path = os.path.join(POPPLER_BIN_PATH, "pdftocairo.exe")
    if not os.path.exists(pdftocairo_path):
        raise FileNotFoundError(f"Poppler not found at: {pdftocairo_path}")

    try:
        # If specific pages requested, convert only those
        if page_numbers:
            for page_num in page_numbers:
                output_pattern = os.path.join(output_dir, f"page_{page_num}")

                command = [
                    pdftocairo_path,
                    "-png",
                    "-r", str(dpi),
                    "-f", str(page_num),
                    "-l", str(page_num),
                    pdf_path,
                    output_pattern
                ]

                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode == 0:
                    image_path = f"{output_pattern}-{page_num}.png"
                    if os.path.exists(image_path):
                        image_paths.append({
                            "path": image_path,
                            "page_number": page_num
                        })
        else:
            # Convert all pages
            output_pattern = os.path.join(output_dir, "page")
            command = [
                pdftocairo_path,
                "-png",
                "-r", str(dpi),
                pdf_path,
                output_pattern
            ]

            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                # Find all generated images
                for filename in os.listdir(output_dir):
                    if filename.startswith("page-") and filename.endswith(".png"):
                        page_num = int(filename.split('-')[1].split('.')[0])
                        image_paths.append({
                            "path": os.path.join(output_dir, filename),
                            "page_number": page_num
                        })

        # Rename files to consistent naming
        for img_info in image_paths:
            old_path = img_info["path"]
            new_path = os.path.join(output_dir, f"page_{img_info['page_number']}.png")
            os.rename(old_path, new_path)
            img_info["path"] = new_path

        print(f"Converted {len(image_paths)} pages to images")
        return image_paths

    except Exception as e:
        print(f"Image conversion error: {e}")
        return []


def image_to_data_url(image_path):
    """Convert image to base64 data URL"""
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded_string}"
    except Exception as e:
        print(f"Image encoding error: {e}")
        return None


def analyze_page_with_ai(image_path, page_number):
    """Analyze single page with Cohere AI"""
    try:
        co = ClientV2(COHERE_API_KEY)
        data_url = image_to_data_url(image_path)

        if not data_url:
            return None

        response = co.chat(
            model="command-a-vision-07-2025",
            messages=[{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": """Analyze this financial report page. Follow these steps:

1. CLASSIFICATION: Is this page primarily containing financial data tables? 
   - "financial_table": Contains structured financial data (balance sheets, income statements, cash flow)
   - "non_financial_table": Has tables but not financial data
   - "no_table": No tables present

2. If classified as "financial_table", extract:
   - All textual content from the page
   - Any tables in clean CSV format (use semicolons as separators if commas are in data)
   - Describe what type of financial data is present

3. Return JSON format exactly as shown:
{
    "classification": "financial_table|non_financial_table|no_table",
    "confidence": 0.85,
    "page_number": 1,
    "extracted_text": "Full text content here...",
    "tables": ["table1;csv;data", "table2;csv;data"],
    "data_description": "Description of financial content"
}"""
                }, {
                    "type": "image_url",
                    "image_url": {"url": data_url}
                }]
            }],
            temperature=0.1
        )

        response_text = response.message.content[0].text
        # Clean the response
        response_text_clean = response_text.replace("```json", "").replace("```", "").strip()

        result = json.loads(response_text_clean)
        result["image_path"] = image_path
        return result

    except Exception as e:
        print(f"AI analysis error for page {page_number}: {e}")
        return None


def convert_table_to_json(table_data):
    """Convert CSV table data to JSON format"""
    try:
        # Handle different separators
        if ';' in table_data:
            df = pd.read_csv(io.StringIO(table_data), sep=';')
        else:
            df = pd.read_csv(io.StringIO(table_data))

        # Convert DataFrame to JSON-serializable format
        table_json = {
            "columns": df.columns.tolist(),
            "data": df.values.tolist(),
            "shape": df.shape
        }
        return table_json
    except Exception as e:
        print(f"Table conversion error: {e}")
        # Return raw data as fallback
        return {"raw_data": table_data, "error": str(e)}


def save_structured_data(page_data, extracted_text):
    """Save extracted data in JSON format"""
    page_num = page_data["page_number"]
    page_dir = os.path.join(OUTPUT_BASE_DIR, "extracted_data", f"page_{page_num}")
    os.makedirs(page_dir, exist_ok=True)

    # Prepare data for JSON
    structured_data = {
        "page_number": page_data["page_number"],
        "classification": page_data["classification"],
        "confidence": page_data["confidence"],
        "image_path": page_data.get("image_path", ""),
        "data_description": page_data.get("data_description", ""),
        "extracted_text": extracted_text,
        "tables": [],
        "processing_timestamp": datetime.now().isoformat()
    }

    # Convert tables to JSON format
    if page_data.get("tables"):
        for i, table_data in enumerate(page_data["tables"]):
            table_json = convert_table_to_json(table_data)
            structured_data["tables"].append({
                "table_number": i + 1,
                "data": table_json
            })

    # Save all data as JSON
    with open(os.path.join(page_dir, "extracted_data.json"), "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=2, ensure_ascii=False)

    # Also save individual table files as JSON
    if structured_data["tables"]:
        tables_dir = os.path.join(page_dir, "tables")
        os.makedirs(tables_dir, exist_ok=True)

        for table_info in structured_data["tables"]:
            table_filename = os.path.join(tables_dir, f"table_{table_info['table_number']}.json")
            with open(table_filename, "w", encoding="utf-8") as f:
                json.dump(table_info, f, indent=2, ensure_ascii=False)

    print(f"Saved JSON data for page {page_num}")


def main():
    print("Starting optimized financial report processing...")
    setup_directories()

    try:
        # Step 1: Quick text-based pre-screening
        print("Extracting text for quick analysis...")
        all_text = extract_text_from_pdf(INPUT_PDF_PATH)

        candidate_pages = []
        for page_num, text in all_text.items():
            is_financial, confidence = quick_detect_financial_page(text)
            if is_financial and page_num >= 34 and page_num < 40:
                candidate_pages.append({
                    "page_number": page_num,
                    "confidence": confidence,
                    "text_preview": text[:200] + "..." if len(text) > 200 else text
                })

        print(f"Pre-screening found {len(candidate_pages)} candidate pages out of {len(all_text)} total pages")

        # Step 2: Convert only candidate pages to images
        if candidate_pages:
            page_numbers = [p["page_number"] for p in candidate_pages]
            print(f"Converting pages {page_numbers} to images...")
            image_paths = convert_pdf_to_images(INPUT_PDF_PATH, page_numbers)

            # Step 3: AI analysis for final classification and extraction
            financial_pages = []
            for img_info in image_paths:
                print(f"AI analysis for page {img_info['page_number']}...")

                result = analyze_page_with_ai(img_info["path"], img_info["page_number"])
                if result:
                    if result.get("classification") == "financial_table":
                        if result.get("confidence", 0) >= MIN_CONFIDENCE_THRESHOLD:
                            financial_pages.append(result)

                            # Save extracted data as JSON
                            page_text = all_text.get(img_info["page_number"], "")
                            save_structured_data(result, page_text)

                            print(
                                f"✓ Page {img_info['page_number']}: Financial table found (confidence: {result['confidence']:.2f})")
                        else:
                            print(f"✗ Page {img_info['page_number']}: Low confidence ({result['confidence']:.2f})")
                    else:
                        print(f"✗ Page {img_info['page_number']}: Classification: {result.get('classification')}")
                else:
                    print(f"✗ Page {img_info['page_number']}: AI analysis failed")

            print(f"\nFinal result: {len(financial_pages)} financial tables extracted")

            # Save summary report as JSON
            summary = {
                "total_pages": len(all_text),
                "candidate_pages": len(candidate_pages),
                "financial_pages": len(financial_pages),
                "processed_date": datetime.now().isoformat(),
                "financial_page_numbers": [p["page_number"] for p in financial_pages],
                "financial_pages_details": [
                    {
                        "page_number": p["page_number"],
                        "confidence": p["confidence"],
                        "data_description": p.get("data_description", "")
                    } for p in financial_pages
                ]
            }

            with open(os.path.join(OUTPUT_BASE_DIR, "processing_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            print(f"Summary saved to {os.path.join(OUTPUT_BASE_DIR, 'processing_summary.json')}")

        else:
            print("No candidate pages found for financial data")

    except Exception as e:
        print(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()