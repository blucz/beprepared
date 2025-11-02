# Video Processing Nodes

## ClipVideo

The `ClipVideo` node crops videos to a specified time range or frame count. This is essential for preparing video datasets for ML training where specific durations or exact frame counts are required (e.g., 5-second clips, exactly 81 frames).

### Features

- **Dual Mode**: Support for both time-based (seconds) and frame-based (exact frame count) clipping
- **Smart Overlap Handling**: Automatically calculates overlap between clip region and video duration
- **Automatic Filtering**: Removes videos where the clip region doesn't overlap with video duration
- **Efficient Processing**: Uses ffmpeg codec copy for fast processing without re-encoding
- **Result Caching**: Processes each video only once, even across multiple workflow runs

### Parameters

You must provide **either** time-based parameters **or** frame-based parameters, but not both.

#### Time-Based Mode
- `offset` (float): Start time of the clip in seconds (negative values treated as 0)
- `length` (float): Duration of the clip in seconds (must be positive)

#### Frame-Based Mode
- `offset_frames` (int): Start frame of the clip (negative values treated as 0)
- `length_frames` (int): Number of frames in the clip (must be positive)

### How It Works

1. For each video, calculates the overlap between the requested clip region and the actual video
2. If using frame-based mode, converts frames to time using the video's FPS
3. If overlap exists, crops the video to that time range using ffmpeg
4. If no overlap exists (clip is entirely outside video duration), removes the video from the dataset
5. Updates video properties (duration, objectid) to reflect the clipped version

### Usage Examples

#### Time-Based Clipping

```python
from beprepared import *

# Extract first 5 seconds of each video
(
    Load("videos")
    >> ClipVideo(offset=0.0, length=5.0)
    >> Save("5sec_clips")
)
```

```python
# Extract 10 seconds starting at 5 seconds
(
    Load("long_videos")
    >> ClipVideo(offset=5.0, length=10.0)
    >> Save("middle_clips")
)
```

```python
# Extract 8 seconds starting at 2.5 seconds
(
    Load("videos")
    >> ClipVideo(offset=2.5, length=8.0)
    >> HumanFilter()
    >> Save("curated_clips")
)
```

#### Frame-Based Clipping

```python
# Extract exactly 81 frames starting at frame 0
# Common for ML models that expect specific frame counts
(
    Load("videos")
    >> ClipVideo(offset_frames=0, length_frames=81)
    >> Save("81_frame_clips")
)
```

```python
# Extract 161 frames starting at frame 10
# Skip first 10 frames, then take exactly 161
(
    Load("videos")
    >> ClipVideo(offset_frames=10, length_frames=161)
    >> Save("161_frame_clips")
)
```

#### Complete Video Processing Pipeline

```python
# Full video dataset preparation workflow
(
    Load("raw_videos")
    >> FilterByAspectRatio(min_aspect=9/16, max_aspect=16/9)  # Keep vertical to landscape
    >> FilterBySize(min_edge=480)                             # Minimum resolution
    >> ClipVideo(offset=1.0, length=5.0)                     # 5 second clips, skip first second
    >> HumanFilter()                                          # Manual filtering
    >> SetCaption("description here")
    >> Save("training_videos")
)
```

```python
# Prepare videos with exact frame count for ML training
(
    Load("dataset/videos")
    >> FilterBySize(min_edge=512)
    >> ClipVideo(offset_frames=0, length_frames=81)  # Exactly 81 frames
    >> Save("model_ready")
)
```

### Behavior Details

#### Overlap Calculation

The node intelligently handles cases where the requested clip extends beyond the video:

- **Requested**: offset=50s, length=20s (clip region: 50-70s)
- **Video duration**: 60s
- **Result**: Clips from 50-60s (10 seconds)

If there's no overlap at all, the video is removed:

- **Requested**: offset=100s, length=10s
- **Video duration**: 60s
- **Result**: Video removed from dataset

#### Frame-to-Time Conversion

For frame-based mode, the node requires the video to have an FPS (frames per second) property:

- Frames are converted to time: `time = frames / fps`
- Example: 81 frames at 30 fps = 2.7 seconds
- Videos without valid FPS are skipped with a warning

### Properties Modified

The node modifies the following video properties:

- `objectid`: Points to the clipped video file
- `duration`: Updated to reflect the clipped duration (not original)

### Performance Considerations

- Uses ffmpeg codec copy (`-c copy`) for maximum speed without quality loss
- No re-encoding means processing is very fast (typically under 1 second per video)
- Results are cached, so re-running workflows processes only new videos
- Videos are processed sequentially (ffmpeg is already optimized)

### Common Use Cases

1. **Fixed-Duration Training Data**: Prepare 5 or 10-second clips for temporal models
2. **Exact Frame Count Models**: Generate datasets with precise frame counts (81, 161 frames)
3. **Skip Intros**: Start clips after an initial offset to skip intros or watermarks
4. **Standardize Lengths**: Ensure all videos in a dataset have the same duration
5. **Memory-Efficient Training**: Create shorter clips from long videos for batch processing

### Tips

- **Frame-based is more precise**: Use frame-based mode when exact frame counts matter for ML models
- **Time-based is more intuitive**: Use time-based mode for human-friendly durations
- **Skip low-quality starts**: Use a small offset (e.g., 1-2 seconds) to skip common intro artifacts
- **Filter before clipping**: Use `FilterBySize` and `FilterByAspectRatio` before `ClipVideo` to avoid processing unsuitable videos
- **Check FPS consistency**: For frame-based mode, ensure videos have similar FPS or results will vary in actual duration

### Error Handling

The node handles various edge cases gracefully:

- **No overlap**: Video is removed from dataset
- **Missing duration**: Video is skipped with warning
- **Missing FPS** (frame mode): Video is skipped with warning
- **Invalid FPS**: Video is skipped with warning
- **FFmpeg errors**: Video is skipped with error logged

### Validation

The node validates parameters at initialization:

```python
# ✗ Invalid - mixing modes
ClipVideo(offset=1.0, length_frames=81)  # Raises ValueError

# ✗ Invalid - incomplete parameters
ClipVideo(offset=1.0)  # Raises ValueError (missing length)

# ✗ Invalid - no parameters
ClipVideo()  # Raises ValueError

# ✓ Valid - time mode
ClipVideo(offset=1.0, length=5.0)

# ✓ Valid - frame mode
ClipVideo(offset_frames=0, length_frames=81)
```

### Integration with Other Nodes

#### With Human Filtering
```python
(
    Load("videos")
    >> ClipVideo(offset=0.0, length=5.0)
    >> HumanFilter()  # Review 5-second clips
    >> Save("curated")
)
```

#### With Size Filters
```python
(
    Load("videos")
    >> FilterBySize(min_edge=720)     # Filter before clipping
    >> ClipVideo(offset=1.0, length=10.0)
    >> Save("hd_clips")
)
```

#### With Format Conversion
```python
(
    Load("videos")
    >> ClipVideo(offset_frames=0, length_frames=81)
    >> ConvertFormat("mp4", video_codec="libx264")  # Ensure mp4
    >> Save("standardized")
)
```

### Troubleshooting

**Problem**: Videos are being removed from dataset

- **Check**: Verify offset is less than video duration
- **Solution**: Use `offset=0.0` or smaller offset values

**Problem**: Frame-based mode gives inconsistent durations

- **Check**: Videos may have different FPS
- **Solution**: Use `ConvertFormat` to standardize FPS first, or use time-based mode

**Problem**: Clipped videos have encoding artifacts

- **Check**: Codec copy may not work cleanly at arbitrary timestamps
- **Solution**: Use re-encoding with `ConvertFormat` after clipping

**Problem**: Processing is slow

- **Check**: Using codec copy? Should be very fast
- **Solution**: Ensure `video_codec='copy'` is being used (default)
