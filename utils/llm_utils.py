import os
import base64
from typing import Optional, Dict, Any
from io import BytesIO
import yaml
from PIL import Image
from openai import AzureOpenAI
from azure.identity import ChainedTokenCredential, AzureCliCredential, ManagedIdentityCredential, get_bearer_token_provider

def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def encode_pil_to_base64(image: Image.Image) -> str:
    """Encode PIL image to base64 string."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def process_prompt(prompt) -> str:
    messages = [
        {"role": "system", "content": prompt['system']},
    ]
    for example in prompt['few_shot']:
        user_content = [{"type": "text", "text": example['user_text']}]
        if 'image_path' in example:
            img = Image.open(example['image_path'])
            image_data = encode_pil_to_base64(img)
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_data}",
                    "detail": "auto"
                }
            })
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": example['assistant_response']})

    messages.append({"role": "user", "content": [{"type": "text", "text": prompt['query']} ]})

    return messages

def call_azure_openai_vision_model_sdk(
    prompt: str,
    image_input: list[Any],
    model: str = "gpt-4-vision-preview",
    azure_openai_api_version: str = "2024-12-01-preview",
    temperature: float = 0.7,
    detail: str = "high",
) -> Optional[Dict[str, Any]]:
    """
    Call Azure OpenAI vision model using the AzureOpenAI SDK with keyless authentication.
    
    Args:
        prompt: Text prompt for the model
        image_input: List of images - each can be image path (str), PIL Image, or base64 string
        model: Model deployment name
        azure_openai_api_version: API version
        max_tokens: Maximum tokens in response
        temperature: Sampling temperature
        detail: Image detail level ("low", "high", or "auto")
        extra_args: Additional arguments for the API call
    Returns:
        Response dictionary or None if error
    """

    # Get Azure AD token
    scope = os.getenv("AZURE_OPENAI_SCOPE")
    credential = get_bearer_token_provider(ChainedTokenCredential(
        AzureCliCredential(),
        ManagedIdentityCredential(),
    ), scope)
    
    # Process all images
    image_contents = []
    for image in image_input:
        # Handle different image input types
        if isinstance(image, str):
            if image.startswith("data:") or image.startswith("http"):
                image_data = image
            else:
                # Assume it's a file path
                base64_image = encode_image_to_base64(image)
                image_data = f"data:image/jpeg;base64,{base64_image}"
        elif isinstance(image, Image.Image):
            base64_image = encode_pil_to_base64(image)
            image_data = f"data:image/png;base64,{base64_image}"
        else:
            # Assume it's already base64
            image_data = f"data:image/jpeg;base64,{image}"
        
        image_contents.append({
            "type": "image_url",
            "image_url": {
                "url": image_data,
                "detail": detail
            }
        })
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    client = AzureOpenAI(
        azure_endpoint=azure_endpoint,
        azure_ad_token_provider=credential,
        api_version=azure_openai_api_version,
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}] + image_contents
            }
        ],
        temperature=temperature,
        response_format={"type": "json_object"},
    )

    if response is None:
        return None

    return response.choices[0].message.content

def call_azure_openai_vision_model_sdk_few_shot(
    prompt: str,
    image_input: list[Any],
    model: str = "gpt-4-vision-preview",
    azure_openai_api_version: str = "2024-12-01-preview",
    temperature: float = 0.7,
    detail: str = "auto",
    json_response: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Call Azure OpenAI vision model using the AzureOpenAI SDK with keyless authentication.
    
    Args:
        prompt: Text prompt for the model
        image_input: List of images - each can be image path (str), PIL Image, or base64 string
        model: Model deployment name
        azure_openai_api_version: API version
        max_tokens: Maximum tokens in response
        temperature: Sampling temperature
        detail: Image detail level ("low", "high", or "auto")
        extra_args: Additional arguments for the API call
    Returns:
        Response dictionary or None if error
    """

    # Get Azure AD token
    scope = os.getenv("AZURE_OPENAI_SCOPE")
    credential = get_bearer_token_provider(ChainedTokenCredential(
        AzureCliCredential(),
        ManagedIdentityCredential(),
    ), scope)
    
    # Process all images
    image_contents = []
    for image in image_input:
        # Handle different image input types
        if isinstance(image, str):
            if image.startswith("data:") or image.startswith("http"):
                image_data = image
            else:
                # Assume it's a file path
                base64_image = encode_image_to_base64(image)
                image_data = f"data:image/jpeg;base64,{base64_image}"
        elif isinstance(image, Image.Image):
            base64_image = encode_pil_to_base64(image)
            image_data = f"data:image/png;base64,{base64_image}"
        else:
            # Assume it's already base64
            image_data = f"data:image/jpeg;base64,{image}"
        
        image_contents.append({
            "type": "image_url",
            "image_url": {
                "url": image_data,
                "detail": detail
            }
        })
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    client = AzureOpenAI(
        azure_endpoint=azure_endpoint,
        azure_ad_token_provider=credential,
        api_version=azure_openai_api_version,
    )

    messages = process_prompt(prompt)
    messages[-1]['content'] += image_contents

    if json_response == True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

    if response is None:
        return None

    return response.choices[0].message.content


if __name__ == "__main__":
    
    # Example usage
    response = call_azure_openai_vision_model_sdk(
        prompt="Hi, respond in json.",
        image_input=[],
        model="gpt-5_2025-08-07",
        temperature=1
    )
    print(response)
    
    # prompt_file_path = 'path/to/prompt/file.yaml'
    # with open(prompt_file_path, 'r') as f:
    #     prompt_data = yaml.safe_load(f)

    # response = call_azure_openai_vision_model_sdk_few_shot(
    #     prompt=prompt_data,
    #     image_input=["/path/to/image"],
    #     model="model-name",
    # )
    # print(response)