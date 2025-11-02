import os
import base64
import asyncio
import json
from typing import Optional
from litellm import acompletion
from tqdm.asyncio import tqdm
from PIL import Image
import io

from beprepared.workspace import Workspace
from beprepared.node import Node
from beprepared.properties import CachedProperty, ComputedProperty

class VLMScorer(Node):
    '''Scores images for dataset inclusion using any LiteLLM-compatible model or OpenAI-compatible endpoint'''

    DEFAULT_CRITERIA = """
Score this image for inclusion in a general-purpose image dataset.
""".strip()

    DEFAULT_PROMPT = """
You are an impartial image quality assessment tool.

Evaluate this image based on the following criteria:

{criteria}

Provide scores for the following dimensions (0-10 scale):
- aesthetic_quality: Overall aesthetic appeal and composition
- technical_quality: Image sharpness, lighting, exposure, and technical execution
- content_clarity: How clear and well-defined the subject matter is
- relevance: How well the image matches the specified criteria
- suitability: Whether the image meets the criteria (0 = definitely exclude, 10 = perfect match)

Your response must be valid JSON only, with no additional text, in this exact format:
{{
  "aesthetic_quality": <score 0-10>,
  "technical_quality": <score 0-10>,
  "content_clarity": <score 0-10>,
  "relevance": <score 0-10>,
  "suitability": <score 0-10>,
}}
""".strip()

    def __init__(self,
                 criteria: str,
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 target_prop: str = 'scores',
                 prompt: Optional[str] = None,
                 parallel: int = 20,
                 temperature: float = 0.3,
                 max_tokens: int = 500):
        '''Initializes the VLMScorer node

        Args:
            criteria (str): Description of what images should be included in the dataset.
                           This guides the scoring process.
            model (str): LiteLLM model ID (e.g., "gpt-4o", "claude-3-5-sonnet-20241022") or model name for custom endpoint.
                         Required if base_url is provided, otherwise defaults to "gpt-4o".
            base_url (str): OpenAI-compatible endpoint URL (e.g., "https://localhost:8001/v1").
                           If not provided, uses standard LiteLLM routing.
            api_key (str): API key for the endpoint. If not provided, uses environment variables.
                          Not required for some custom endpoints.
            target_prop (str): The property to store the scores in (default: 'scores')
            prompt (str): Custom prompt template (should include {criteria} placeholder)
            parallel (int): The number of images to process in parallel (default: 20)
            temperature (float): Sampling temperature (default: 0.3, lower for more consistent scoring)
            max_tokens (int): Maximum tokens in response (default: 500)
        '''
        super().__init__()

        self.criteria = criteria
        self.parallel = parallel
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Configure model and endpoint (same pattern as VLMCaption)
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

        # Setup prompt with criteria
        prompt_template = prompt or self.DEFAULT_PROMPT
        self.prompt = prompt_template.format(criteria=criteria)
        self.target_prop = target_prop

    def eval(self, dataset):
        needs_scoring = []
        cache_key = f"vlm-scorer-{self.model}"

        for image in dataset.images:
            image._vlm_scores = CachedProperty(cache_key, 'v1', self.prompt, image)

            # Create computed properties for easy access to scores
            setattr(image, self.target_prop, ComputedProperty(
                lambda img: self._parse_scores(img._vlm_scores.value) if img._vlm_scores.has_value else None
            ))

            if not image._vlm_scores.has_value:
                needs_scoring.append(image)

        if len(needs_scoring) == 0:
            self.log.info(f"All images already have scores, skipping")
            return dataset

        asyncio.run(self._eval_parallel(needs_scoring))

        return dataset

    def _parse_scores(self, raw_value):
        """Parse the JSON scores and return a structured object"""
        if raw_value is None:
            return None

        try:
            scores = json.loads(raw_value)

            # Calculate composite score (average of numeric scores)
            numeric_scores = [
                scores.get('aesthetic_quality', 0),
                scores.get('technical_quality', 0),
                scores.get('content_clarity', 0),
                scores.get('relevance', 0),
                scores.get('suitability', 0)
            ]
            scores['composite'] = sum(numeric_scores) / len(numeric_scores) if numeric_scores else 0

            return scores
        except (json.JSONDecodeError, KeyError) as e:
            self.log.error(f"Error parsing scores: {e}, raw value: {raw_value}")
            return None

    async def _eval_parallel(self, needs_scoring):
        semaphore = asyncio.Semaphore(self.parallel)
        tasks = [self._process_image_async(image, semaphore) for image in needs_scoring]
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"VLM Scoring ({self.model})"):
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

                result = response['choices'][0]['message']['content'].strip()

                # Try to extract JSON if wrapped in markdown code blocks
                if '```json' in result:
                    result = result.split('```json')[1].split('```')[0].strip()
                elif '```' in result:
                    result = result.split('```')[1].split('```')[0].strip()

                # Validate it's valid JSON before storing
                try:
                    parsed = json.loads(result)
                    image._vlm_scores.value = result
                    self.log.info(f"{path} => {json.dumps(parsed)}")
                except json.JSONDecodeError as e:
                    self.log.error(f"Invalid JSON response for {path}: {e}")
                    self.log.debug(f"Raw response: {result}")
                    image._vlm_scores.value = None

            except Exception as e:
                import traceback
                self.log.error(f"Error processing {path}: {type(e).__name__}: {str(e)}")
                self.log.debug(f"Full traceback: {traceback.format_exc()}")
                image._vlm_scores.value = None
