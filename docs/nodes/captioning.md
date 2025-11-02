# Captioning

## GeminiCaption

Generates captions for images using Gemini 2.0 Flash Vision.

You must set either `GEMINI_API_KEY` or `GOOGLE_API_KEY` in your environment to use this node.

## Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: `None`): The prompt to use for the Gemini model
- `instructions` (default: `None`): Additional instructions to append to the prompt
- `parallel` (default: `8`): The number of images to process in parallel. Adjust based on API rate limits.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> GeminiCaption()
```

## GPT4oCaption

Generates captions for images using GPT4o.

You must set `OPENAI_API_KEY` in your environment to use this node.

## Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `caption_type` (default: `'descriptive'`): The type of caption to generate (`'descriptive'` or `'booru'`)
- `prompt` (default: `None`): The prompt to use for the GPT-4o model (read the code if you're curious about customizing this)
- `instructions` (default: `None`): Additional instructions to append to the prompt
- `parallel` (default: `8`): The number of images to process in parallel. Adjust based on OpenAI rate limits.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> Gpt4oCaption(caption_type='descriptive')
```

## VLMCaption

Generates captions for images using any LiteLLM-compatible model or OpenAI-compatible endpoint. This is the most flexible captioning node, supporting a wide range of providers and custom endpoints.

**Dual Mode Operation:**
- **LiteLLM Mode**: Use standard LiteLLM model IDs (e.g., `gpt-4o`, `claude-3-5-sonnet-20241022`, `gemini/gemini-2.0-flash-exp`)
- **Custom Endpoint Mode**: Connect to any OpenAI-compatible API (e.g., vLLM, Ollama, local inference servers)

**Features:**
- Automatic image downscaling to 1024px (prevents memory issues)
- Async parallel processing with configurable concurrency
- Cached results to avoid reprocessing
- Flexible prompts and parameters
- Custom target properties for multiple caption types

### Parameters

- `model` (default: `'gpt-4o'`): LiteLLM model ID or model name for custom endpoint
  - **LiteLLM mode examples**: `'gpt-4o'`, `'claude-3-5-sonnet-20241022'`, `'gemini/gemini-2.0-flash-exp'`
  - **Custom endpoint mode**: Required when `base_url` is provided (e.g., `'Qwen3-VL-235B-A22B-Instruct-AWQ'`)
- `base_url` (default: `None`): OpenAI-compatible endpoint URL (e.g., `'http://localhost:8001/v1'`)
  - If not provided, uses standard LiteLLM routing
- `api_key` (default: `None`): API key for the endpoint
  - If not provided, uses environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)
  - Not required for some custom endpoints
- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: detailed descriptive prompt): The prompt to use for the VLM model
- `instructions` (default: `None`): Additional instructions to append to the prompt
- `parallel` (default: `20`): The number of images to process in parallel (adjust based on API rate limits or GPU capacity)
- `temperature` (default: `0.6`): Sampling temperature for response generation
- `max_tokens` (default: `300`): Maximum tokens in the response

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Examples

#### Using Cloud Providers via LiteLLM

```python
# OpenAI GPT-4o (requires OPENAI_API_KEY)
dataset >> VLMCaption(model='gpt-4o')

# Anthropic Claude (requires ANTHROPIC_API_KEY)
dataset >> VLMCaption(
    model='claude-3-5-sonnet-20241022',
    parallel=2
)

# Google Gemini (requires GEMINI_API_KEY or GOOGLE_API_KEY)
dataset >> VLMCaption(
    model='gemini/gemini-2.0-flash-exp',
    parallel=10
)
```

#### Using Custom Endpoints (vLLM, Ollama, etc.)

```python
# Local vLLM server with Qwen model
dataset >> VLMCaption(
    base_url='http://localhost:8001/v1',
    model='Qwen3-VL-235B-A22B-Instruct-AWQ',
    parallel=4,
    temperature=0.7,
    max_tokens=300
)

# Local Ollama server
dataset >> VLMCaption(
    base_url='http://localhost:11434/v1',
    model='llama3.2-vision:11b',
    parallel=2
)

# Remote inference server with custom API key
dataset >> VLMCaption(
    base_url='https://api.example.com/v1',
    model='custom-vision-model',
    api_key='your-api-key',
    parallel=8
)
```

#### Custom Prompts and Properties

```python
# Generate artistic captions with custom prompt
dataset >> VLMCaption(
    model='gpt-4o',
    prompt='Describe this image focusing on artistic style, composition, and mood.',
    instructions='Keep the description under 100 words.',
    target_prop='artistic_caption',
    temperature=0.8
)

# Generate multiple caption types
dataset >> VLMCaption(
    model='gpt-4o',
    prompt='Provide a brief, factual description.',
    target_prop='short_caption',
    max_tokens=100
) >> VLMCaption(
    model='gpt-4o',
    prompt='Provide a detailed, artistic description.',
    target_prop='long_caption',
    max_tokens=500
)
```

#### Combining with Other Captioning Nodes

```python
# Use multiple VLMs and combine results
dataset >> VLMCaption(
    model='gpt-4o',
    target_prop='gpt4o_caption'
) >> VLMCaption(
    base_url='http://localhost:8001/v1',
    model='qwen-vl-plus',
    target_prop='qwen_caption'
) >> LLMCaptionTransform(
    model='together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo',
    prompt=lambda img: f"""
Two VLMs captioned this image:
- GPT-4o: {img.gpt4o_caption.value}
- Qwen: {img.qwen_caption.value}

Generate a final caption combining the best aspects of both.
""".strip()
)
```

## JoyCaptionAlphaOne

Generates captions for images using JoyCaption Alpha One

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `caption_type` (default: `'descriptive'`): The type of caption to generate (`'descriptive'`, `'stable_diffusion'`, or `'booru'`)
- `caption_tone` (default: `'formal'`): The tone of the caption (`'formal'` or `'informal'`)
- `caption_length` (default: `'any'`): The length of the caption (`'any'` or an integer)
- `batch_size` (default: `4`): The number of images to process in parallel

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> JoyCaptionAlphaOne
```

## JoyCaptionAlphaTwo

Generates captions for images using JoyCaption Alpha Two with additional caption types and options.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `caption_type` (default: `'descriptive'`): The type of caption to generate. Options:
  - `'descriptive'`
  - `'descriptive_informal'`
  - `'training_prompt'`
  - `'midjourney'`
  - `'booru_tag_list'`
  - `'booru_like_tag_list'`
  - `'art_critic'`
  - `'product_listing'`
  - `'social_media_post'`
- `caption_length` (default: `'long'`): The length of the caption (`'any'`, `'very short'`, `'short'`, `'medium-length'`, `'long'`, `'very long'`, or an integer)
- `extra_options` (default: `[]`): List of extra options to include in the caption
- `name_input` (default: `''`): Name to use when referring to people/characters in the image
- `batch_size` (default: `4`): The number of images to process in parallel

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> JoyCaptionAlphaTwo(
    caption_type='art_critic',
    caption_length='very long',
    extra_options=['Include information about lighting'],
    name_input='Alice'
)
```

## LlamaCaption

Generates captions for images using `meta-llama/llama-3.2-11B-Vision-Instruct`.

In order to download this model, you need to be logged into huggingface.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: `None`): The prompt to use for the Llama model (read the code)
- `instructions` (default: `None`): Additional instructions to include in the prompt
- `batch_size` (default: `1`): The number of images to process in parallel. If you are running out of memory, try reducing this value.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> LlamaCaption
```

## LLMCaptionVariations

Generates variations of existing image captions using LLaMA 3.1 8B Instruct. This preserves the original caption and adds numbered variations as new properties.

### Parameters

- `target_prop` (default: `'caption'`): Base property name to store variations in. Will append _1, _2 etc.
- `variations` (default: `2`): Number of variations to generate per image
- `parallel` (default: `20`): The number of images to process in parallel
- `temperature` (default: `0.7`): The temperature to use when sampling from the model
- `model` (default: `'together_ai/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo'`): The LLM model to use for generating variations

### Output properties

- `image.{target_prop}`: The original caption (preserved)
- `image.{target_prop}_1`: First variation
- `image.{target_prop}_2`: Second variation (if variations > 1)
- etc.

### Example

```python
# Generate 3 variations of each caption
dataset >> LLMCaptionVariations(variations=3)
```

## LLMCaptionTransform

Computes image captions using a Large Language Model. This can be used for a number of purposes included:

- Cleaning up captions from VLMs
- Computing better captions by combining results from multiple VLMs
- Computing captions based on tags or other metadata
- Combining tags or other metadata with VLM caption results
- Transforming captions into different styles (e.g. fluid vs booru).

And so on. This is commonly one of the last nodes in a workflow, that determines the final caption.

**Dual Mode Operation:**
- **LiteLLM Mode**: Use standard LiteLLM model IDs for cloud providers
- **Custom Endpoint Mode**: Connect to any OpenAI-compatible API (e.g., vLLM, Ollama, local inference servers)

Language models are accessed via API using [litellm](https://github.com/BerriAI/litellm). Model strings
should follow their conventions. For example:

- `together_ai/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo`
- `together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo`
- `gpt-4o`
- `gpt-4o-mini`
- `claude-3-5-sonnet-20241022`

Depending on the platform used, you will need to set environment variables like `OPENAI_API_KEY` or `TOGETHER_API_KEY` or `ANTHROPIC_API_KEY` to access the models.

Be aware that OpenAI and Anthropic models are relatively censored and may refuse certain tasks based on the content. We have had
good experiences with Llama and Qwen models.

LLM results are cached with the model, prompt, and parameters as the key, beprepared will never execute the same request twice.

### Parameters

- `model` (required): LiteLLM model ID or model name for custom endpoint
  - **LiteLLM mode examples**: `'gpt-4o'`, `'claude-3-5-sonnet-20241022'`, `'together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo'`
  - **Custom endpoint mode**: Required when `base_url` is provided (e.g., `'Qwen2.5-72B-Instruct'`)
- `prompt` (required): A function that takes an image and returns a prompt for the language model
- `target_prop` (required): The property to store the transformed caption in
- `base_url` (default: `None`): OpenAI-compatible endpoint URL (e.g., `'http://localhost:8001/v1'`)
  - If not provided, uses standard LiteLLM routing
- `api_key` (default: `None`): API key for the endpoint
  - If not provided, uses environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)
  - Not required for some custom endpoints
- `parallel` (default: `20`): The number of images to process in parallel. Adjust based on rate limits or GPU capacity
- `temperature` (default: `0.5`): The temperature to use when sampling from the language model. In general, lower temperatures give more consistent and "safe" results and reduce the language model's tendency to hallucinate.
- `max_tokens` (default: `1000`): Maximum tokens in response

### Output properties

- `image.{target_prop}`: The transformed caption

### Examples

#### Using Cloud Providers via LiteLLM

```python
# Combine multiple VLM captions using cloud LLM
dataset >> JoyCaptionAlphaOne(target_prop='joycaption') \
        >> GPT4oCaption(target_prop='gpt4ocaption') \
        >> XGenMMCaption(target_prop='xgenmmcaption') \
        >> QwenVLCaption(target_prop='qwenvlcaption') \
        >> LlamaCaption(target_prop='llamacaption') \
        >> Gemma3Caption(target_prop='gemma3caption') \
        >> LLMCaptionTransform(
            model='together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo',
            prompt=lambda image: f"""
Multiple VLMs have captioned this image. These are their results:

- JoyCaption: {image.joycaption.value}
- GPT4oCaption: {image.gpt4ocaption.value}
- XGenMMCaption: {image.xgenmmcaption.value}
- QwenVLCaption: {image.qwenvlcaption.value}
- LlamaCaption: {image.llamacaption.value}
- Gemma3: {image.gemma3caption.value}

Please generate a final caption for this image based on the above information. Your response should be the caption, with no extra text or boilerplate.
            """.strip(),
            target_prop='caption'
        )

# Clean up captions using GPT-4
dataset >> VLMCaption(target_prop='raw_caption') \
        >> LLMCaptionTransform(
            model='gpt-4o',
            prompt=lambda img: f"Clean up and improve this caption: {img.raw_caption.value}",
            target_prop='caption'
        )
```

#### Using Custom Endpoints (vLLM, Ollama, etc.)

```python
# Use local vLLM server for caption transformation
dataset >> JoyCaptionAlphaOne(target_prop='joycaption') \
        >> LLMCaptionTransform(
            model='Qwen2.5-72B-Instruct',
            base_url='http://localhost:8001/v1',
            prompt=lambda img: f"""
Transform this caption into a more natural, fluid style:
Original: {img.joycaption.value}

Your response should be the transformed caption only.
            """.strip(),
            target_prop='caption',
            parallel=4,
            temperature=0.6
        )

# Use local Ollama for caption enhancement
dataset >> VLMCaption(target_prop='raw_caption') \
        >> LLMCaptionTransform(
            model='llama3.1:70b',
            base_url='http://localhost:11434/v1',
            prompt=lambda img: f"Enhance this caption: {img.raw_caption.value}",
            target_prop='caption'
        )

# Use remote inference server with API key
dataset >> VLMCaption(target_prop='raw_caption') \
        >> LLMCaptionTransform(
            model='custom-llm-model',
            base_url='https://api.example.com/v1',
            api_key='your-api-key',
            prompt=lambda img: f"Convert to booru tags: {img.raw_caption.value}",
            target_prop='booru_caption',
            parallel=8
        )
```


## QwenVLCaption 

Generates captions for images using `Qwen/Qwen2-VL-7B-Instruct`.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: `None`): The prompt to use for the Qwen 2 VL 7B model (read the code)
- `instructions` (default: `None`): Additional instructions to include in the prompt
- `batch_size` (default: `1`): The number of images to process in parallel. If you are running out of memory, try reducing this value.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> QwenVLCaption
```

## Gemma3Caption

Generates captions for images using Google's Gemma 3 12B Instruction-Tuned Vision-Language Model.

Gemma 3 is a powerful multimodal model that can process both text and images, generating high-quality text outputs. It supports a 128K token context window and is multilingual, supporting over 140 languages. The model excels at detailed image descriptions, visual question answering, and image analysis.

**Requirements:**
- **Transformers version:** Requires `transformers >= 4.46.0`. Run `pip install --upgrade transformers` if you encounter model loading errors.
- **VRAM:** Gemma 3 12B requires significant VRAM (24GB+ recommended). Consider using batch_size=1 to manage memory usage.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: Detailed description prompt): The prompt to use for image captioning
- `system_prompt` (default: `None`): System prompt to set the assistant's behavior
- `instructions` (default: `None`): Additional instructions to append to the prompt
- `batch_size` (default: `1`): The number of images to process in parallel. Keep at 1 for 12B model.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
# Basic usage with default detailed captioning
dataset >> Gemma3Caption()

# Custom prompt for specific focus
dataset >> Gemma3Caption(
    prompt='What objects are visible in this image?'
)

# With system prompt and instructions
dataset >> Gemma3Caption(
    system_prompt='You are an art critic analyzing paintings.',
    prompt='Analyze this artwork',
    instructions='Focus on style, technique, and emotional impact'
)
```

## Passthrough

A node that does nothing and returns the dataset unchanged. This can be useful as a no-op placeholder in conditional pipeline branches.

### Example

```python
# Use Passthrough as a no-op alternative in a conditional
dataset >> (ProcessNode() if condition else Passthrough())
```

## MapCaption

Maps the current caption to a new caption using a function.

### Parameters

- `func`: Function that takes the current caption string and returns a new caption string.

### Output Properties

- `image.caption`: The transformed caption.

### Example

```python
# Add an exclamation mark to all captions
dataset >> MapCaption(lambda caption: caption + "!")

# Prepend a prefix to all captions
dataset >> MapCaption(lambda caption: f"A photo showing {caption}")
```

## SetCaption

Sets the `caption` property on an image.

### Parameters

- `caption`: The caption to set.

### Output Properties

- `image.caption`: The caption of the image.

### Example

```python
dataset >> SetCaption("ohwx person")
```

## XGenMMCaption

Generates captions for images using `Salesforce/xgen-mm-phi3-mini-instruct-r-v1`.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `prompt` (default: `None`): The prompt to use for the xGen-mm model (read the code)
- `instructions` (default: `None`): Additional instructions to include in the prompt
- `batch_size` (default: `4`): The number of images to process in parallel. If you are running out of memory, try reducing this value.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> XGenMMCaption
```

## Florence2Caption

Generates captions for images using the Florence-2-large model.

### Parameters

- `target_prop` (default: `'caption'`): The property to store the caption in
- `task` (default: `Florence2Task.MORE_DETAILED_CAPTION`): The captioning task to perform. One of:
  - `Florence2Task.CAPTION`: Basic caption
  - `Florence2Task.DETAILED_CAPTION`: Detailed caption
  - `Florence2Task.MORE_DETAILED_CAPTION`: More detailed caption
- `batch_size` (default: `8`): The number of images to process in parallel. If you are running out of memory, try reducing this value.

### Output properties

- `image.{target_prop}`: The caption generated for the image

### Example

```python
dataset >> Florence2Caption(task=Florence2Task.DETAILED_CAPTION)
```

