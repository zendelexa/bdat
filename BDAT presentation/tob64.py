import base64

def image_to_data_url(image_path, mime_type="image/jpeg"):
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    return f"data:{mime_type};base64,{encoded_string}"

# Использование
data_url = image_to_data_url("page.png", "image/png")
print(data_url)

