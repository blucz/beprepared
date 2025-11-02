import os
import time
from io import BytesIO
from PIL import Image as PILImage, UnidentifiedImageError

from beprepared.node import Node
from beprepared.dataset import Dataset
from beprepared.image import Image
from beprepared.video import Video
from beprepared.workspace import Workspace
from beprepared.properties import CachedProperty, ConstProperty
from beprepared.utils import shorten_path
from beprepared.video_utils import get_video_info

def _find_images(directory):
    valid_extensions = {'.jpg', '.png', '.webp'}

    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            _, ext = os.path.splitext(filename)
            if ext.lower() in valid_extensions:
                yield os.path.join(dirpath, filename)

def _find_videos(directory):
    valid_extensions = {'.mp4', '.mkv', '.webm', '.avi', '.mov', '.flv', '.wmv'}

    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            _, ext = os.path.splitext(filename)
            if ext.lower() in valid_extensions:
                yield os.path.join(dirpath, filename)

class Load(Node):
    '''Loads images and/or videos from a directory. Media files are walked on each workflow run, so new files can be added to the directory and picked up on the next run.

    This node assumes that media files are immutable once they are in the workspace. If a file is modified after having its sha256 cached, we will not pick up the change.

    If you plan to modify files, change their filenames. We may add an option in the future to pick up changes automatically, but it could have significant performance
    impact, especially for large datasets. Since most media files are scraped from the web or generated, we think this is a reasonable tradeoff.'''
    def __init__(self, dir: str, images_only: bool = False, videos_only: bool = False):
        '''Initializes the Load node

        Args:
            dir (str): The directory to load media from
            images_only (bool): If True, only load images (default: False)
            videos_only (bool): If True, only load videos (default: False)
        '''
        super().__init__()
        self.dir = dir
        self.images_only = images_only
        self.videos_only = videos_only

        if self.images_only and self.videos_only:
            raise ValueError("Cannot set both images_only and videos_only to True")

    def eval(self):
        # TODO: If a file is modified after having its sha256 cached, we never pick up the
        #       change. We should probably be doing something with file timestamps to guard against this.
        #       Note that this could have potentially annoying effects, especially for the Human* nodes,
        #       wherein a human might have to go do a bunch of little steps just because they cleaned
        #       something up. This may requires some thought, or maybe we just want to
        #       explicitly require that media files are immutable once they're in the workspace.
        dataset = Dataset()
        ws = Workspace.current
        skipped = 0
        import_count = 0
        total_processed = 0
        image_count = 0
        video_count = 0
        start_time = time.time()

        # Load images unless videos_only is set
        if not self.videos_only:
            for path in _find_images(self.dir):
                try:
                    original_path_prop = ConstProperty(path)
                    objectid_prop      = CachedProperty('objectid', path)
                    did_import = False
                    if not objectid_prop.has_value:
                        bytes = open(path, 'rb').read()
                        try:
                            with PILImage.open(BytesIO(bytes)) as pil_image:
                                if pil_image.format not in Image.ALLOWED_FORMATS:
                                    self.log.warning(f"Skipping {shorten_path(path)} because it is not in the allowed formats")
                                    skipped += 1
                                    continue
                                pil_image.verify()
                        except:
                            self.log.warning(f"Skipping {shorten_path(path)} because it is not a valid image")
                            skipped += 1
                            continue
                        objectid_prop.value = ws.db.put_object(path)
                        did_import = True
                        import_count += 1
                    height_prop        = CachedProperty('height', objectid_prop.value)
                    width_prop         = CachedProperty('width',  objectid_prop.value)
                    format_prop        = CachedProperty('format', objectid_prop.value)
                    if not height_prop.has_value or not width_prop.has_value:
                        pil_image = PILImage.open(path)
                        height_prop.value = pil_image.height
                        width_prop.value = pil_image.width
                        format_prop.value = pil_image.format
                    ext_prop           = ConstProperty(os.path.splitext(path)[1])
                    image              = Image(
                        original_path=original_path_prop,
                        objectid=objectid_prop,
                        ext=ext_prop,
                        width=width_prop,
                        height=height_prop,
                        format=format_prop
                    )
                    dataset.images.append(image)
                    total_processed += 1
                    image_count += 1
                    if total_processed % 1000 == 0:
                        elapsed = time.time() - start_time
                        rate = total_processed / elapsed
                        self.log.info(f"Progress: processed {total_processed} items ({import_count} imported) at {rate:.1f} items/sec")
                except:
                    self.log.exception(f"Error loading {shorten_path(path)}")
                    skipped += 1

        # Load videos unless images_only is set
        if not self.images_only:
            for path in _find_videos(self.dir):
                try:
                    original_path_prop = ConstProperty(path)
                    objectid_prop      = CachedProperty('objectid', path)
                    did_import = False
                    if not objectid_prop.has_value:
                        bytes = open(path, 'rb').read()
                        # Validate that it's a real video file
                        try:
                            video_info = get_video_info(path)
                            if video_info['width'] == 0 or video_info['height'] == 0:
                                self.log.warning(f"Skipping {shorten_path(path)} because video has invalid dimensions")
                                skipped += 1
                                continue
                        except:
                            self.log.warning(f"Skipping {shorten_path(path)} because it is not a valid video")
                            skipped += 1
                            continue
                        objectid_prop.value = ws.db.put_object(path)
                        did_import = True
                        import_count += 1

                    # Cache video metadata
                    height_prop   = CachedProperty('height', objectid_prop.value)
                    width_prop    = CachedProperty('width', objectid_prop.value)
                    duration_prop = CachedProperty('duration', objectid_prop.value)
                    fps_prop      = CachedProperty('fps', objectid_prop.value)
                    format_prop   = CachedProperty('format', objectid_prop.value)

                    if not height_prop.has_value or not width_prop.has_value:
                        video_info = get_video_info(path)
                        height_prop.value   = video_info['height']
                        width_prop.value    = video_info['width']
                        duration_prop.value = video_info['duration']
                        fps_prop.value      = video_info['fps']
                        # Store the container format (uppercase to match convention)
                        format_prop.value   = path.split('.')[-1].upper()

                    ext_prop = ConstProperty(os.path.splitext(path)[1])
                    video = Video(
                        original_path=original_path_prop,
                        objectid=objectid_prop,
                        ext=ext_prop,
                        width=width_prop,
                        height=height_prop,
                        duration=duration_prop,
                        fps=fps_prop,
                        format=format_prop
                    )
                    dataset.images.append(video)  # Keep using .images for backward compatibility
                    total_processed += 1
                    video_count += 1
                    if total_processed % 1000 == 0:
                        elapsed = time.time() - start_time
                        rate = total_processed / elapsed
                        self.log.info(f"Progress: processed {total_processed} items ({import_count} imported) at {rate:.1f} items/sec")
                except:
                    self.log.exception(f"Error loading {shorten_path(path)}")
                    skipped += 1

        self.log.info(f"Loaded {len(dataset.images)} items total: {image_count} images, {video_count} videos (imported {import_count}, skipped {skipped})")
        return dataset
