import pdfplumber
import pandas as pd
import os
import re
import json
import base64
from datetime import datetime
import io

import cohere
from cohere import ClientV2

# Configuration
COHERE_API_KEY = "SOPGchlC8mlnZkqIzZA2VPyl20FPVsegJRLs3j4K"
INPUT_PDF_PATH = "Amazon-2024-Annual-Report.pdf"
OUTPUT_BASE_DIR = "financial_report_output"
MIN_CONFIDENCE_THRESHOLD = 0.7


def setup_directories():
    """Create necessary directories"""
    dirs = [
        OUTPUT_BASE_DIR,
        os.path.join(OUTPUT_BASE_DIR, "extracted_tables"),
        os.path.join(OUTPUT_BASE_DIR, "classified_pages"),
        os.path.join(OUTPUT_BASE_DIR, "extracted_data"),
        os.path.join(OUTPUT_BASE_DIR, "debug_logs")
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

    return dirs


def remove_internal_commas(text):
    """Remove commas from text while handling None values"""
    if text is None:
        return ""
    # Use regex to replace all commas with nothing
    return re.sub(r',', '', str(text))


def extract_text_and_tables_from_pdf(pdf_path):
    """Extract text and tables from PDF using pdfplumber"""
    text_by_page = {}
    tables_by_page = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            print(f"Processing page {page_num}...")

            # Extract text
            text = page.extract_text()
            text_by_page[page_num] = text if text else ""

            # Extract tables with optimized settings
            tables = page.extract_tables(table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 5,
                "join_tolerance": 3,
                "edge_min_length": 3
            })

            tables_by_page[page_num] = tables if tables else []

    return text_by_page, tables_by_page


def quick_detect_financial_page(page_text, tables):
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

    # Check for table presence and structure
    table_confidence = 0.0
    if tables:
        # Calculate confidence based on table structure
        for table in tables:
            if table and len(table) > 1:  # At least header and one data row
                table_confidence = max(table_confidence, 0.5)
                # Check if table has numeric content
                numeric_cells = 0
                total_cells = 0
                for row in table:
                    for cell in row:
                        if cell and re.search(r'\d', str(cell)):
                            numeric_cells += 1
                        total_cells += 1
                if total_cells > 0 and numeric_cells / total_cells > 0.3:
                    table_confidence = max(table_confidence, 0.8)

    confidence = min(1.0, (keyword_matches * 0.15 +
                           financial_patterns * 0.3 +
                           table_confidence * 0.4))

    return confidence > 0.3, confidence


def save_tables_to_csv(tables, page_num, output_folder):
    """Save extracted tables as CSV files"""
    table_count = 0
    saved_paths = []

    for table in tables:
        if not table:  # Skip empty tables
            continue

        table_count += 1

        # Remove commas from all cells in the table
        cleaned_table = []
        for row in table:
            cleaned_row = [remove_internal_commas(cell) for cell in row]
            cleaned_table.append(cleaned_row)

        # Create headers
        headers = cleaned_table[0] if cleaned_table and any(cleaned_table[0]) else [f"Column_{i + 1}" for i in
                                                                                    range(len(cleaned_table[0]))]

        # Create DataFrame with cleaned data
        df = pd.DataFrame(cleaned_table[1:], columns=headers)

        # Additional cleaning
        df = df.dropna(how="all")  # Remove empty rows
        df = df.replace(r'^\s*$', None, regex=True)  # Replace empty strings with None

        # Generate filename
        filename = f"page_{page_num}_table_{table_count}.csv"
        output_path = os.path.join(output_folder, filename)

        # Save to CSV with comma as separator
        df.to_csv(output_path, index=False)
        saved_paths.append(output_path)
        print(f"Saved table {table_count} from page {page_num} to {output_path}")

    return saved_paths


def convert_table_to_json(table_data):
    """Convert table data to JSON format"""
    try:
        # Remove commas from all cells
        cleaned_table = []
        for row in table_data:
            cleaned_row = [remove_internal_commas(cell) for cell in row]
            cleaned_table.append(cleaned_row)

        # Create DataFrame
        headers = cleaned_table[0] if cleaned_table and any(cleaned_table[0]) else [f"Column_{i + 1}" for i in
                                                                                    range(len(cleaned_table[0]))]
        df = pd.DataFrame(cleaned_table[1:], columns=headers)

        # Clean DataFrame
        df = df.dropna(how="all")
        df = df.replace(r'^\s*$', None, regex=True)

        # Convert to JSON format
        table_json = {
            "columns": df.columns.tolist(),
            "data": df.where(pd.notnull(df), None).values.tolist(),  # Replace NaN with None
            "shape": df.shape,
            "row_count": len(df)
        }
        return table_json
    except Exception as e:
        print(f"Table conversion error: {e}")
        return {"raw_data": table_data, "error": str(e)}


def analyze_page_with_ai(page_text, tables, page_number):
    """Analyze page content with Cohere AI"""
    try:
        co = ClientV2(COHERE_API_KEY)

        # Prepare table information for AI
        table_info = ""
        if tables:
            for i, table in enumerate(tables):
                if table:
                    table_info += f"Table {i + 1} preview:\n"
                    # Show first few rows of each table
                    for j, row in enumerate(table[:3]):
                        table_info += f"Row {j + 1}: {row}\n"
                    table_info += "\n"

        prompt = f"""Analyze this financial report page and return ONLY valid JSON.

PAGE TEXT:
{page_text[:2000]}...  # Truncate for token limits

TABLES FOUND:
{table_info if table_info else "No tables detected"}

CLASSIFICATION OPTIONS:
- "financial_table": Contains structured financial data (balance sheets, income statements, cash flow)
- "non_financial_table": Has tables but not financial data  
- "no_table": No tables present

If classified as "financial_table", provide:
- Data description
- Confidence score (0.0-1.0)

Return ONLY valid JSON format:
{{
    "classification": "financial_table|non_financial_table|no_table",
    "confidence": 0.85,
    "page_number": {page_number},
    "data_description": "Description of financial content"
}}"""

        response = co.chat(
            model="command-r-plus",  # Using text-only model since we're not sending images
            messages=[{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": prompt
                }]
            }],
            temperature=0.1
        )

        response_text = response.message.content[0].text

        # Clean and parse JSON response
        response_text_clean = response_text.replace("```json", "").replace("```", "").strip()
        result = json.loads(response_text_clean)
        result["page_number"] = page_number

        return result

    except Exception as e:
        print(f"AI analysis error for page {page_number}: {e}")
        return {
            "classification": "error",
            "confidence": 0.0,
            "page_number": page_number,
            "data_description": f"Analysis failed: {str(e)}"
        }


def save_structured_data(page_data, page_text, tables, output_dir):
    """Save extracted data in structured JSON format"""
    page_num = page_data["page_number"]
    page_dir = os.path.join(output_dir, "extracted_data", f"page_{page_num}")
    os.makedirs(page_dir, exist_ok=True)

    # Prepare comprehensive data structure
    structured_data = {
        "page_number": page_num,
        "classification": page_data["classification"],
        "confidence": page_data["confidence"],
        "data_description": page_data.get("data_description", ""),
        "extracted_text": page_text,
        "tables": [],
        "table_count": len(tables) if tables else 0,
        "processing_timestamp": datetime.now().isoformat()
    }

    # Convert tables to JSON format
    if tables:
        for i, table in enumerate(tables):
            if table:  # Skip empty tables
                table_json = convert_table_to_json(table)
                structured_data["tables"].append({
                    "table_number": i + 1,
                    "data": table_json
                })

    # Save main data file
    with open(os.path.join(page_dir, "extracted_data.json"), "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=2, ensure_ascii=False)

    # Save individual table files
    if structured_data["tables"]:
        tables_dir = os.path.join(page_dir, "tables")
        os.makedirs(tables_dir, exist_ok=True)

        for table_info in structured_data["tables"]:
            table_filename = os.path.join(tables_dir, f"table_{table_info['table_number']}.json")
            with open(table_filename, "w", encoding="utf-8") as f:
                json.dump(table_info, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved structured data for page {page_num}")


def main():
    print("Starting financial report processing with pdfplumber...")
    setup_directories()

    try:
        # Step 1: Extract text and tables from PDF
        print("Extracting text and tables from PDF...")
        text_by_page, tables_by_page = extract_text_and_tables_from_pdf(INPUT_PDF_PATH)

        # Step 2: Quick pre-screening
        print("Performing quick pre-screening...")
        candidate_pages = []

        for page_num in text_by_page.keys():
            page_text = text_by_page[page_num]
            tables = tables_by_page[page_num]

            is_financial, confidence = quick_detect_financial_page(page_text, tables)
            if is_financial and page_num >= 36 and page_num < 38:
                candidate_pages.append({
                    "page_number": page_num,
                    "confidence": confidence,
                    "table_count": len([t for t in tables if t]) if tables else 0
                })

        print(f"Pre-screening found {len(candidate_pages)} candidate pages out of {len(text_by_page)} total pages")

        # Step 3: Save all tables first (regardless of classification)
        print("Saving all extracted tables...")
        all_tables_dir = os.path.join(OUTPUT_BASE_DIR, "extracted_tables")
        total_tables_saved = 0

        for page_num, tables in tables_by_page.items():
            if tables:
                saved_paths = save_tables_to_csv(tables, page_num, all_tables_dir)
                total_tables_saved += len(saved_paths)

        print(f"Saved {total_tables_saved} tables total")

        # Step 4: AI analysis for candidate pages
        financial_pages = []
        if candidate_pages:
            print("Performing AI analysis on candidate pages...")

            for candidate in candidate_pages:
                page_num = candidate["page_number"]
                print(f"AI analysis for page {page_num}...")

                page_text = text_by_page[page_num]
                tables = tables_by_page[page_num]

                result = analyze_page_with_ai(page_text, tables, page_num)
                if result:
                    if result.get("classification") == "financial_table":
                        if result.get("confidence", 0) >= MIN_CONFIDENCE_THRESHOLD:
                            financial_pages.append(result)

                            # Save structured data
                            save_structured_data(result, page_text, tables, OUTPUT_BASE_DIR)

                            print(f"✓ Page {page_num}: Financial table found (confidence: {result['confidence']:.2f})")
                        else:
                            print(f"✗ Page {page_num}: Low confidence ({result['confidence']:.2f})")
                    else:
                        print(f"✗ Page {page_num}: Classification: {result.get('classification')}")

            print(f"\nFinal result: {len(financial_pages)} financial tables identified")

        # Step 5: Save summary report
        summary = {
            "total_pages": len(text_by_page),
            "total_tables_extracted": total_tables_saved,
            "candidate_pages": len(candidate_pages),
            "financial_pages": len(financial_pages),
            "processed_date": datetime.now().isoformat(),
            "financial_page_numbers": [p["page_number"] for p in financial_pages],
            "candidate_page_details": candidate_pages
        }

        with open(os.path.join(OUTPUT_BASE_DIR, "processing_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"Processing complete! Summary saved to {os.path.join(OUTPUT_BASE_DIR, 'processing_summary.json')}")

    except Exception as e:
        print(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()