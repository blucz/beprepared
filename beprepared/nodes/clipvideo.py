from .utils import tqdm
from beprepared.node import Node
from beprepared.dataset import Dataset
from beprepared.video import Video
from beprepared.properties import CachedProperty
from beprepared.video_utils import clip_video_temporal
import tempfile
import os

class ClipVideo(Node):
    '''ClipVideo crops videos to a specified time range or frame range.

    This node is useful for preparing videos for ML training where a specific duration
    or exact frame count is required. It crops each video by overlapping the requested
    clip region with the actual video duration. Videos where the clip region doesn't
    overlap with the video (e.g., offset is beyond video end) are removed from the dataset.

    You can specify the clip range either by time (seconds) or by frames, but not both.

    Time-based examples:
        # Crop all videos to 10 seconds starting at 5 seconds
        ClipVideo(offset=5.0, length=10.0)

        # Extract first 5 seconds of each video
        ClipVideo(offset=0.0, length=5.0)

        # Extract 8 seconds starting at 2.5 seconds
        ClipVideo(offset=2.5, length=8.0)

    Frame-based examples:
        # Extract exactly 81 frames starting at frame 0
        ClipVideo(offset_frames=0, length_frames=81)

        # Extract 161 frames starting at frame 10
        ClipVideo(offset_frames=10, length_frames=161)

    Args:
        offset (float, optional): Start time of the clip in seconds. If negative, treated as 0.
        length (float, optional): Duration of the clip in seconds. Must be positive.
        offset_frames (int, optional): Start frame of the clip. If negative, treated as 0.
        length_frames (int, optional): Number of frames in the clip. Must be positive.

    Note:
        You must provide either (offset, length) OR (offset_frames, length_frames), but not both.
        Mixing time-based and frame-based parameters is not allowed.

    Behavior:
        - For each video, calculates the overlap between the clip region and the video
        - If overlap exists, crops the video to that time range
        - If no overlap exists (clip is entirely outside video duration), removes video from dataset
        - Updates video duration property to reflect the cropped length
        - Uses ffmpeg for efficient temporal cropping (codec copy when possible for speed)
    '''

    def __init__(self,
                 offset: float = None,
                 length: float = None,
                 offset_frames: int = None,
                 length_frames: int = None):
        '''Initialize the ClipVideo node

        Args:
            offset (float, optional): Start time in seconds (negative values treated as 0)
            length (float, optional): Duration in seconds (must be positive)
            offset_frames (int, optional): Start frame (negative values treated as 0)
            length_frames (int, optional): Number of frames (must be positive)
        '''
        super().__init__()

        # Validate that we have exactly one mode (time or frames)
        time_mode = offset is not None or length is not None
        frame_mode = offset_frames is not None or length_frames is not None

        if not time_mode and not frame_mode:
            raise ValueError("Must provide either (offset, length) or (offset_frames, length_frames)")

        if time_mode and frame_mode:
            raise ValueError("Cannot mix time-based (offset, length) and frame-based (offset_frames, length_frames) parameters")

        if time_mode:
            if offset is None or length is None:
                raise ValueError("When using time mode, both offset and length must be provided")
            if length <= 0:
                raise ValueError("length must be positive")
            self.offset = max(0, offset)
            self.length = length
            self.offset_frames = None
            self.length_frames = None
        else:
            if offset_frames is None or length_frames is None:
                raise ValueError("When using frame mode, both offset_frames and length_frames must be provided")
            if length_frames <= 0:
                raise ValueError("length_frames must be positive")
            self.offset_frames = max(0, offset_frames)
            self.length_frames = length_frames
            self.offset = None
            self.length = None

    def clip_video(self, video: Video) -> tuple:
        '''Crop a video to the specified time range

        Args:
            video: Video object to crop

        Returns:
            Tuple of (cropped_video_path, actual_duration) or (None, 0) if no overlap
        '''
        # Get original video duration
        if not video.duration.has_value:
            self.log.warning(f"Video missing duration property, skipping")
            return None, 0

        duration = video.duration.value

        # Convert frame-based parameters to time-based if needed
        if self.offset_frames is not None:
            # Need FPS for frame conversion
            if not video.fps.has_value:
                self.log.warning(f"Video missing fps property, skipping frame-based clip")
                return None, 0

            fps = video.fps.value
            if fps <= 0:
                self.log.warning(f"Invalid fps value: {fps}, skipping")
                return None, 0

            offset = self.offset_frames / fps
            length = self.length_frames / fps
        else:
            offset = self.offset
            length = self.length

        # Calculate overlap between clip region [offset, offset+length] and video [0, duration]
        clip_start = max(0, offset)
        clip_end = min(duration, offset + length)

        # Check if there's any overlap
        if clip_start >= clip_end:
            self.log.debug(f"No overlap: clip [{offset}, {offset + length}] vs video [0, {duration}]")
            return None, 0

        # Calculate actual clip duration
        actual_start = clip_start
        actual_duration = clip_end - clip_start

        # Get original video path
        original_path = self.workspace.get_object_path(video.objectid.value)

        # Create temporary output file
        temp_fd, temp_path = tempfile.mkstemp(suffix='.mp4')
        os.close(temp_fd)

        try:
            # Use ffmpeg to crop the video
            # Use codec copy for fast processing without re-encoding
            clip_video_temporal(
                original_path,
                temp_path,
                start_time=actual_start,
                duration=actual_duration,
                video_codec='copy'
            )

            return temp_path, actual_duration
        except RuntimeError as e:
            self.log.error(f"Failed to crop video: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return None, 0

    def eval(self, dataset: Dataset) -> Dataset:
        '''Process the dataset by cropping all videos to the specified time range

        Args:
            dataset: Input dataset containing videos

        Returns:
            Dataset containing only videos that overlap with the clip region,
            with each video cropped to the overlapping time range
        '''
        # Separate videos from images
        videos = [item for item in dataset.images if isinstance(item, Video)]
        images = [item for item in dataset.images if not isinstance(item, Video)]

        if len(videos) == 0:
            self.log.info("No videos in dataset to clip")
            return dataset

        if self.offset_frames is not None:
            self.log.info(f"Clipping {len(videos)} videos to offset={self.offset_frames} frames, length={self.length_frames} frames")
        else:
            self.log.info(f"Clipping {len(videos)} videos to offset={self.offset}s, length={self.length}s")

        # Process each video
        clipped_videos = []
        for video in tqdm(videos, desc="Clipping videos"):
            # Check if already processed with these parameters
            if self.offset_frames is not None:
                cache_key = f"clipvideo_offset{self.offset_frames}f_length{self.length_frames}f"
            else:
                cache_key = f"clipvideo_offset{self.offset}_length{self.length}"
            cached_prop = CachedProperty(cache_key, video)

            if cached_prop.has_value:
                # Use cached result
                cached_data = cached_prop.value
                if cached_data is None:
                    # Video was filtered out (no overlap)
                    continue

                # Restore video with cached properties
                video.objectid.value = cached_data['objectid']
                video.duration.value = cached_data['duration']
                clipped_videos.append(video)
            else:
                # Process the video
                clipped_path, actual_duration = self.clip_video(video)

                if clipped_path is None:
                    # No overlap, filter out this video
                    cached_prop.value = None
                    continue

                # Store the clipped video in workspace
                objectid = self.workspace.put_object(clipped_path)

                # Clean up temp file
                os.remove(clipped_path)

                # Update video properties
                video.objectid.value = objectid
                video.duration.value = actual_duration

                # Cache the result
                cached_prop.value = {
                    'objectid': objectid,
                    'duration': actual_duration
                }

                clipped_videos.append(video)

        self.log.info(f"Clipped {len(clipped_videos)} videos, filtered out {len(videos) - len(clipped_videos)} videos with no overlap")

        # Create new dataset with images + clipped videos
        new_dataset = dataset.copy()
        new_dataset.images = images + clipped_videos

        return new_dataset

__all__ = ['ClipVideo']
