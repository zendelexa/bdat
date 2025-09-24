import cohere

co = cohere.ClientV2(
    "Im4Dw2Q1MHaRmzMrKpPn5mtS2p8denS1QHxpVdmH"
)  # Get your free API key here: https://dashboard.cohere.com/api-keys

# response = co.chat(
#     model="command-a-03-2025",
#     messages=[
#         {
#             "role": "user",
#             "content": "I'm joining a new startup called Co1t today. Could you help me write a one-sentence introduction message to my teammates.",
#         }
#     ],
# )

import base64

def image_to_data_url(image_path, mime_type="image/jpeg"):
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    return f"data:{mime_type};base64,{encoded_string}"

# Использование
data_url = image_to_data_url("page.png", "image/png")

response = co.chat(
    model="command-a-vision-07-2025",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Can you please parse all the tables from this image. Write them in CSV format, ignore ALL COMMAS, DON'T WRITE ANY COMMA IN THE RESULT! YOU MUST IGNORE ALL COMMAS, DOESN'T MATTER IT IS IN SENTENCE OR NUMBERS!"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{data_url}"},
                },
            ],
        }
    ],
    # temperature=0.1
)


print(response.message.content[0].text)