# Scoring

## VLMScorer

Scores images for dataset inclusion using any LiteLLM-compatible model or OpenAI-compatible endpoint. Uses vision-language models to evaluate images across multiple quality dimensions based on user-defined criteria.

**Dual Mode Operation:**
- **LiteLLM Mode**: Use standard LiteLLM model IDs (e.g., `gpt-4o`, `claude-3-5-sonnet-20241022`, `gemini/gemini-2.0-flash-exp`)
- **Custom Endpoint Mode**: Connect to any OpenAI-compatible API (e.g., vLLM, Ollama, local inference servers)

**Features:**
- Multi-dimensional scoring (aesthetic, technical, clarity, relevance, suitability)
- Composite score (average of all dimensions)
- User-defined criteria for dataset inclusion
- Automatic image downscaling to 1024px (prevents memory issues)
- Async parallel processing with configurable concurrency
- Cached results to avoid reprocessing
- Structured JSON output for programmatic access

### Scoring Dimensions

Each image receives scores (0-10 scale) for:
- **aesthetic_quality**: Overall aesthetic appeal and composition
- **technical_quality**: Image sharpness, lighting, exposure, and technical execution
- **content_clarity**: How clear and well-defined the subject matter is
- **relevance**: How well the image matches the specified criteria
- **suitability**: Whether the image meets the criteria (0 = definitely exclude, 10 = perfect match)
- **composite**: Average of all scores above

### Parameters

- `criteria` (required): Description of what images should be included in the dataset. This guides the scoring process.
- `model` (default: `'gpt-4o'`): LiteLLM model ID or model name for custom endpoint
  - **LiteLLM mode examples**: `'gpt-4o'`, `'claude-3-5-sonnet-20241022'`, `'gemini/gemini-2.0-flash-exp'`
  - **Custom endpoint mode**: Required when `base_url` is provided (e.g., `'Qwen3-VL-235B-A22B-Instruct-AWQ'`)
- `base_url` (default: `None`): OpenAI-compatible endpoint URL (e.g., `'http://localhost:8001/v1'`)
  - If not provided, uses standard LiteLLM routing
- `api_key` (default: `None`): API key for the endpoint
  - If not provided, uses environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)
  - Not required for some custom endpoints
- `target_prop` (default: `'scores'`): The property to store the scores in
- `prompt` (default: structured scoring prompt): Custom prompt template (should include `{criteria}` placeholder)
- `parallel` (default: `20`): The number of images to process in parallel (adjust based on API rate limits or GPU capacity)
- `temperature` (default: `0.3`): Sampling temperature (lower for more consistent scoring)
- `max_tokens` (default: `500`): Maximum tokens in the response

### Output properties

- `image.{target_prop}`: Dictionary containing all scores and reasoning
  - `image.{target_prop}['aesthetic_quality']`: Aesthetic score (0-10)
  - `image.{target_prop}['technical_quality']`: Technical score (0-10)
  - `image.{target_prop}['content_clarity']`: Clarity score (0-10)
  - `image.{target_prop}['relevance']`: Relevance score (0-10)
  - `image.{target_prop}['suitability']`: Suitability score (0-10)
  - `image.{target_prop}['composite']`: Average of all scores
  - `image.{target_prop}['reasoning']`: Brief explanation of scores

### Examples

#### Basic Usage with Cloud Providers

```python
# Score images for a portrait dataset
dataset >> VLMScorer(
    criteria="High-quality portrait photographs with clear facial features",
    model='gpt-4o'
) >> Filter(lambda img: img.scores.value['suitability'] >= 7)

# Score images for a nature photography dataset
dataset >> VLMScorer(
    criteria="""
    Landscape and nature photography featuring:
    - Natural environments (forests, mountains, lakes, etc.)
    - Good composition and lighting
    - Minimal human-made structures
    - High technical quality
    """,
    model='claude-3-5-sonnet-20241022',
    parallel=5
) >> Sorted(lambda img: -img.scores.value['composite'])

# Filter out unsuitable images (suitability = 0 means definitely exclude)
dataset >> VLMScorer(
    criteria="Product photography with white backgrounds",
    model='gemini/gemini-2.0-flash-exp'
) >> Filter(lambda img: img.scores.value['suitability'] > 0)
```

#### Using Custom Endpoints

```python
# Local vLLM server for scoring
dataset >> VLMScorer(
    criteria="""
    Anime artwork with the following characteristics:
    - Clean linework
    - Vibrant colors
    - Full character portraits
    - Professional quality
    """,
    base_url='http://localhost:8001/v1',
    model='Qwen3-VL-235B-A22B-Instruct-AWQ',
    parallel=4,
    temperature=0.2  # Lower temperature for more consistent scoring
)

# Remote inference server with custom scoring
dataset >> VLMScorer(
    criteria="Scientific diagrams and illustrations",
    base_url='https://api.example.com/v1',
    model='custom-vision-model',
    api_key='your-api-key',
    target_prop='science_scores'
)
```

#### Combining Scores with Filtering and Sorting

```python
# Score, filter by suitability, and sort by composite quality
dataset >> VLMScorer(
    criteria="Fashion photography with models wearing formal attire",
    model='gpt-4o'
) >> Filter(lambda img: img.scores.value['suitability'] >= 6) \
  >> Sorted(lambda img: -img.scores.value['composite']) \
  >> Take(100)  # Take top 100 images

# Use multiple scoring criteria
dataset >> VLMScorer(
    criteria="Images suitable for training a portrait model",
    target_prop='portrait_scores'
) >> VLMScorer(
    criteria="Images with good aesthetic quality",
    target_prop='aesthetic_scores'
) >> Filter(lambda img:
    img.portrait_scores.value['suitability'] >= 7 and
    img.aesthetic_scores.value['composite'] >= 6.0
)

# Export scores to review manually
dataset >> VLMScorer(
    criteria="Images showing people in professional settings",
    model='gpt-4o'
) >> Apply(lambda img: print(
    f"{img.id}: suitability={img.scores.value['suitability']}, "
    f"composite={img.scores.value['composite']:.2f}, "
    f"reason={img.scores.value['reasoning']}"
))
```

#### Custom Prompt for Specialized Scoring

```python
# Custom prompt focusing on specific attributes
custom_prompt = """
You are evaluating images for a dataset of {criteria}

Score the image on these dimensions (0-10):
- aesthetic_quality: Visual appeal and artistic merit
- technical_quality: Technical execution (focus, exposure, resolution)
- content_clarity: Subject is clear and well-defined
- relevance: Matches the dataset criteria
- suitability: 0 = exclude, 5 = borderline, 10 = perfect match

Return valid JSON only:
{{
  "aesthetic_quality": <score>,
  "technical_quality": <score>,
  "content_clarity": <score>,
  "relevance": <score>,
  "suitability": <score>,
  "reasoning": "<explanation>"
}}
"""

dataset >> VLMScorer(
    criteria="minimalist interior design photography",
    model='gpt-4o',
    prompt=custom_prompt
)
```

### Integration with Other Nodes

VLMScorer works well with other scoring and analysis nodes:

```python
# Combine VLM scoring with aesthetic scoring
dataset >> AestheticScore() \
        >> VLMScorer(
            criteria="Images suitable for fine-tuning a diffusion model",
            model='gpt-4o'
        ) \
        >> Filter(lambda img:
            img.aesthetic_score.value > 0.6 and
            img.scores.value['suitability'] >= 7
        )

# Use VLM scores to guide human filtering
dataset >> VLMScorer(
            criteria="High-quality portrait photos",
            model='gpt-4o'
        ) \
        >> Sorted(lambda img: -img.scores.value['composite']) \
        >> HumanFilter()  # Review highest-scored images first
```

### Tips

1. **Be specific with criteria**: More detailed criteria lead to more accurate scoring
2. **Lower temperature**: Use lower temperature (0.2-0.4) for more consistent scoring across images
3. **Suitability threshold**: Filter out images with `suitability = 0` as these are definitely out-of-criteria
4. **Composite scores**: Use composite score for overall quality ranking
5. **Batch processing**: Adjust `parallel` parameter based on API rate limits or GPU capacity
6. **Review reasoning**: Check the `reasoning` field to understand why images received certain scores
