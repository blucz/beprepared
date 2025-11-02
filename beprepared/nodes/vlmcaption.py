import os
import base64
import asyncio
from typing import Optional
from litellm import acompletion
from tqdm.asyncio import tqdm
from PIL import Image
import io

from beprepared.workspace import Workspace
from beprepared.node import Node
from beprepared.properties import CachedProperty, ComputedProperty
from beprepared.nodes.convert_format import convert_image

class VLMCaption(Node):
    '''Generates captions for images using any LiteLLM-compatible model or OpenAI-compatible endpoint'''

    DEFAULT_PROMPT = """
You are an impartial visual analysis tool.

Generate a detailed caption for this image, suitable for use by an image generation model. Describe compositional details of the image, photographic qualities, lighting, colors, background, setting, etc as well as describing the main subject in detail. Your response should be ONLY the caption with no additional formatting, headers, or elements. Describe the subject in detail, including all physical/visual characteristics even those that might be sensitive in some contexts like age, gender, ethnicity, and other protected classes. Speak in certainties. Do not qualify with phrases like 'appears to be', etc. Just describe clearly what you see in the image. DO NOT editorialize or add detials that are not present in the image. Aim for 10-15 sentences.'

Your output should be ONLY the caption, with no boilerplate, pleasantries, or other details.
""".strip()

    def __init__(self,
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 target_prop: str = 'caption',
                 prompt: Optional[str] = None,
                 instructions: Optional[str] = None,
                 parallel: int = 20,
                 temperature: float = 0.6,
                 max_tokens: int = 300):
        '''Initializes the VLMCaption node

        Args:
            model (str): LiteLLM model ID (e.g., "gpt-4o", "claude-3-5-sonnet-20241022") or model name for custom endpoint.
                         Required if base_url is provided, otherwise defaults to "gpt-4o".
            base_url (str): OpenAI-compatible endpoint URL (e.g., "https://localhost:8001/v1").
                           If not provided, uses standard LiteLLM routing.
            api_key (str): API key for the endpoint. If not provided, uses environment variables.
                          Not required for some custom endpoints.
            target_prop (str): The property to store the caption in (default: 'caption')
            prompt (str): The prompt to use for the VLM model
            instructions (str): Additional instructions to include in the prompt
            parallel (int): The number of images to process in parallel (default: 8)
            temperature (float): Sampling temperature (default: 0.6)
            max_tokens (int): Maximum tokens in response (default: 300)
        '''
        super().__init__()

        self.parallel = parallel
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Configure model and endpoint
        if base_url:
            # Custom OpenAI-compatible endpoint
            if not model:
                raise ValueError("model parameter is required when using base_url")

            # For custom endpoints, use openai/ prefix to tell litellm it's OpenAI-compatible
            self.model = f"openai/{model}"
            self.api_base = base_url
            self.custom_llm_provider = "openai"

            # Handle API key
            if api_key:
                self.api_key = api_key
            else:
                # Some custom endpoints don't require keys, use dummy
                self.api_key = os.environ.get("OPENAI_API_KEY", "dummy")
        else:
            # Standard LiteLLM routing
            self.model = model or "gpt-4o"
            self.api_base = None
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
            self.custom_llm_provider = None

        self.prompt = prompt or self.DEFAULT_PROMPT
        if instructions:
            self.prompt = f"{self.prompt}\n\n{instructions}"
        self.target_prop = target_prop

    def eval(self, dataset):
        needs_caption = []
        cache_key = f"vlm-caption-{self.model}"

        for image in dataset.images:
            image._vlm_caption = CachedProperty(cache_key, 'v1', self.prompt, image)
            setattr(image, self.target_prop, ComputedProperty(lambda image: image._vlm_caption.value if image._vlm_caption.has_value else None))
            if not image._vlm_caption.has_value:
                needs_caption.append(image)

        if len(needs_caption) == 0:
            self.log.info(f"All images already have captions, skipping")
            return dataset

        asyncio.run(self._eval_parallel(needs_caption))

        return dataset

    async def _eval_parallel(self, needs_caption):
        semaphore = asyncio.Semaphore(self.parallel)
        tasks = [self._process_image_async(image, semaphore) for image in needs_caption]
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"VLM Captioning ({self.model})"):
            await f

    async def _process_image_async(self, image, semaphore):
        async with semaphore:
            path = self.workspace.get_path(image)

            # Load and potentially downscale image
            pil_image = Image.open(path)

            # Downscale if needed (max 1024px on longest side)
            max_size = 1024
            if max(pil_image.size) > max_size:
                # Calculate new size maintaining aspect ratio
                if pil_image.width > pil_image.height:
                    new_width = max_size
                    new_height = int(pil_image.height * (max_size / pil_image.width))
                else:
                    new_height = max_size
                    new_width = int(pil_image.width * (max_size / pil_image.height))

                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                self.log.debug(f"Downscaled image from {image.width.value}x{image.height.value} to {new_width}x{new_height}")

            # Convert to base64
            buffer = io.BytesIO()
            if image.format == 'PNG' or pil_image.mode == 'RGBA':
                pil_image.save(buffer, format='PNG')
                mime_type = 'image/png'
            else:
                # Convert RGBA to RGB if saving as JPEG
                if pil_image.mode == 'RGBA':
                    pil_image = pil_image.convert('RGB')
                pil_image.save(buffer, format='JPEG', quality=95)
                mime_type = 'image/jpeg'

            buffer.seek(0)
            base64_image = base64.b64encode(buffer.read()).decode("utf-8")
            base64_url = f"data:{mime_type};base64,{base64_image}"

            try:
                # Build kwargs for acompletion
                kwargs = {
                    'model': self.model,
                    'messages': [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": self.prompt.strip()
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": base64_url
                                    }
                                }
                            ]
                        }
                    ],
                    'temperature': self.temperature,
                    'max_tokens': self.max_tokens,
                }

                # Add custom endpoint settings if provided
                if self.api_base:
                    kwargs['api_base'] = self.api_base
                if self.api_key:
                    kwargs['api_key'] = self.api_key
                if self.custom_llm_provider:
                    kwargs['custom_llm_provider'] = self.custom_llm_provider

                self.log.debug(f"Calling acompletion with model={self.model}, api_base={self.api_base}, custom_llm_provider={self.custom_llm_provider}")
                response = await acompletion(**kwargs)

                caption = response['choices'][0]['message']['content'].strip()
                image._vlm_caption.value = caption if "Caption not available" not in caption else None
                self.log.info(f"{path} => {caption}")
            except Exception as e:
                import traceback
                self.log.error(f"Error processing {path}: {type(e).__name__}: {str(e)}")
                self.log.debug(f"Full traceback: {traceback.format_exc()}")
                image._vlm_caption.value = None
