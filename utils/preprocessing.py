def add_chat_template_on_query(instruction, pil_image):
    message = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},  # Can also use "url" and "path"
                {"type": "text", "text": instruction},
            ],
        }
    ]
    return message
