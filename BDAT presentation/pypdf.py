import PyPDF2


def extract_text_from_pdf(pdf_path):
    """Извлекает текст из PDF файла"""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
    except Exception as e:
        print(f"Ошибка при чтении PDF: {e}")
        return None


# Извлекаем текст из PDF
pdf_text = extract_text_from_pdf("Amazon-2024-Annual-Report.pdf")
print(pdf_text)
# with open("output.txt", 'wb') as file:
#     file.write(pdf_text)