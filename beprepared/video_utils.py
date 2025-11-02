"""
Utilities for working with video files using ffmpeg.

This module provides helper functions for extracting video metadata,
converting formats, resizing, and other video operations.
"""

import subprocess
import json
import os
from typing import Dict, Tuple, Optional

def get_video_info(path: str) -> Dict:
    """
    Extract video metadata using ffprobe.

    Args:
        path: Path to the video file

    Returns:
        Dictionary with keys: width, height, duration, fps, codec, format

    Raises:
        RuntimeError: If ffprobe fails or video is invalid
    """
    try:
        # Use ffprobe to get video information
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)

        # Find the video stream
        video_stream = None
        for stream in data.get('streams', []):
            if stream.get('codec_type') == 'video':
                video_stream = stream
                break

        if not video_stream:
            raise RuntimeError(f"No video stream found in {path}")

        # Extract key information
        width = int(video_stream.get('width', 0))
        height = int(video_stream.get('height', 0))

        # Get FPS from avg_frame_rate (format: "num/den")
        fps_str = video_stream.get('avg_frame_rate', '0/1')
        if '/' in fps_str:
            num, den = fps_str.split('/')
            fps = float(num) / float(den) if float(den) != 0 else 0
        else:
            fps = float(fps_str)

        # Get duration (may be in stream or format)
        duration = float(video_stream.get('duration', 0))
        if duration == 0 and 'format' in data:
            duration = float(data['format'].get('duration', 0))

        codec = video_stream.get('codec_name', 'unknown')
        format_name = data.get('format', {}).get('format_name', 'unknown')

        return {
            'width': width,
            'height': height,
            'duration': duration,
            'fps': fps,
            'codec': codec,
            'format': format_name
        }

    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffprobe failed for {path}: {e.stderr}")
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise RuntimeError(f"Failed to parse video metadata from {path}: {e}")


def convert_video_format(input_path: str, output_path: str, output_format: str,
                        video_codec: Optional[str] = None,
                        audio_codec: Optional[str] = None,
                        crf: int = 23) -> None:
    """
    Convert video to a different format using ffmpeg.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        output_format: Target format (e.g., 'mp4', 'webm', 'mkv')
        video_codec: Video codec to use (default: auto-selected based on format)
        audio_codec: Audio codec to use (default: auto-selected based on format)
        crf: Constant Rate Factor for quality (0-51, lower is better, default: 23)

    Raises:
        RuntimeError: If ffmpeg conversion fails
    """
    # Default codecs based on format
    format_defaults = {
        'mp4': {'video': 'libx264', 'audio': 'aac'},
        'webm': {'video': 'libvpx-vp9', 'audio': 'libopus'},
        'mkv': {'video': 'libx264', 'audio': 'aac'},
        'avi': {'video': 'mpeg4', 'audio': 'mp3'},
    }

    output_format = output_format.lower()
    if video_codec is None:
        video_codec = format_defaults.get(output_format, {}).get('video', 'libx264')
    if audio_codec is None:
        audio_codec = format_defaults.get(output_format, {}).get('audio', 'aac')

    cmd = [
        'ffmpeg',
        '-i', input_path,
        '-c:v', video_codec,
        '-crf', str(crf),
        '-c:a', audio_codec,
        '-y',  # Overwrite output file
        output_path
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg conversion failed: {e.stderr}")


def resize_video(input_path: str, output_path: str, width: int, height: int,
                 maintain_aspect: bool = True, video_codec: Optional[str] = None,
                 crf: int = 23) -> None:
    """
    Resize a video using ffmpeg.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        width: Target width (use -1 to auto-calculate based on height)
        height: Target height (use -1 to auto-calculate based on width)
        maintain_aspect: If True, maintains aspect ratio
        video_codec: Video codec to use (default: libx264)
        crf: Constant Rate Factor for quality (0-51, lower is better, default: 23)

    Raises:
        RuntimeError: If ffmpeg resize fails
    """
    if video_codec is None:
        video_codec = 'libx264'

    # Build scale filter
    if maintain_aspect:
        # ffmpeg scale filter: -1 means auto-calculate to maintain aspect ratio
        scale_filter = f"scale={width}:{height}"
    else:
        scale_filter = f"scale={width}:{height}"

    cmd = [
        'ffmpeg',
        '-i', input_path,
        '-vf', scale_filter,
        '-c:v', video_codec,
        '-crf', str(crf),
        '-c:a', 'copy',  # Copy audio without re-encoding
        '-y',  # Overwrite output file
        output_path
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg resize failed: {e.stderr}")


def extract_frame(video_path: str, output_path: str, time_seconds: float = 1.0) -> None:
    """
    Extract a single frame from a video as an image.

    Args:
        video_path: Path to video file
        output_path: Path to save extracted frame
        time_seconds: Time in seconds to extract frame from (default: 1.0)

    Raises:
        RuntimeError: If ffmpeg frame extraction fails
    """
    cmd = [
        'ffmpeg',
        '-ss', str(time_seconds),
        '-i', video_path,
        '-frames:v', '1',
        '-y',  # Overwrite output file
        output_path
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg frame extraction failed: {e.stderr}")


def clip_video_temporal(input_path: str, output_path: str, start_time: float,
                        duration: float, video_codec: str = 'copy') -> None:
    """
    Clip a video to a specific time range using ffmpeg.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        start_time: Start time in seconds
        duration: Duration of the clip in seconds
        video_codec: Video codec to use ('copy' for fast codec copy, or 'libx264' for re-encoding)

    Raises:
        RuntimeError: If ffmpeg clip fails
    """
    # Use -ss before input for faster seeking (input seeking)
    # Use -t for duration
    # Use -avoid_negative_ts to handle timestamp issues
    cmd = [
        'ffmpeg',
        '-ss', str(start_time),
        '-i', input_path,
        '-t', str(duration),
        '-c:v', video_codec,
        '-c:a', 'copy' if video_codec == 'copy' else 'aac',
        '-avoid_negative_ts', 'make_zero',
        '-y',  # Overwrite output file
        output_path
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg clip failed: {e.stderr}")


def is_video_file(path: str) -> bool:
    """
    Check if a file is a video based on extension and ffprobe validation.

    Args:
        path: Path to file

    Returns:
        True if file is a valid video, False otherwise
    """
    video_extensions = {'.mp4', '.mkv', '.webm', '.avi', '.mov', '.flv', '.wmv'}
    _, ext = os.path.splitext(path)

    if ext.lower() not in video_extensions:
        return False

    try:
        get_video_info(path)
        return True
    except:
        return False


__all__ = [
    'get_video_info',
    'convert_video_format',
    'resize_video',
    'extract_frame',
    'clip_video_temporal',
    'is_video_file'
]
