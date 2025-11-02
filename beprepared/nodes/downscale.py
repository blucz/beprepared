from beprepared.node import Node
from beprepared.dataset import Dataset
from beprepared.workspace import Abort
from beprepared.properties import CachedProperty, ConstProperty
from beprepared.video import Video
from beprepared.video_utils import resize_video
from beprepared.nodes.utils import tqdm
from PIL import Image
from io import BytesIO
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import tempfile
import os

class DownscaleMethod:
    PIL    = "PIL"

class Downscale(Node):
    '''Downscales images and videos to a specified edge length constraint.

    Can work with either max_edge (scales down if larger) or min_edge (scales down to exact minimum edge size).
    These parameters are mutually exclusive.
    '''

    def __init__(self, method=DownscaleMethod.PIL, max_edge=None, min_edge=None, format='PNG', video_codec='libx264', crf=23):
        '''Initializes the Downscale node

        Args:
            method (str): The method to use for downscaling images (e.g., 'PIL')
            max_edge (int, optional): The maximum edge length - scales down only if media is larger
            min_edge (int, optional): The minimum edge length - scales to make smallest edge exactly this size
            format (str): The format to save the downscaled images in (e.g., 'PNG', 'JPEG')
            video_codec (str): Video codec to use for video downscaling (default: 'libx264')
            crf (int): Constant Rate Factor for video quality (0-51, lower is better, default: 23)

        Note:
            max_edge and min_edge are mutually exclusive. You must specify exactly one.
        '''
        super().__init__()

        if (max_edge is None) == (min_edge is None):
            raise ValueError("Exactly one of max_edge or min_edge must be specified")

        self.max_edge = max_edge
        self.min_edge = min_edge
        self.method   = method
        self.format   = format
        self.video_codec = video_codec
        self.crf = crf

    def _downscale_worker(args):
        image_path, max_edge, min_edge, format = args
        try:
            # Load the image using Pillow
            image = Image.open(image_path)
            
            width, height = image.size
            
            if max_edge is not None:
                # Original behavior: scale down so largest edge is max_edge
                if max(width, height) <= max_edge:
                    # Image already small enough, return original
                    return {
                        'success': True,
                        'path': image_path,
                        'width': width,
                        'height': height,
                        'bytes': None,  # Signal no change needed
                        'skipped': True
                    }
                    
                # Calculate new dimensions
                if width > height:
                    new_width = max_edge
                    new_height = int((max_edge / width) * height)
                else:
                    new_height = max_edge
                    new_width = int((max_edge / height) * width)
                    
            else:  # min_edge is not None
                # New behavior: scale so smallest edge is exactly min_edge
                min_dimension = min(width, height)
                
                if min_dimension <= min_edge:
                    # Image already at or below target, return original
                    return {
                        'success': True,
                        'path': image_path,
                        'width': width,
                        'height': height,
                        'bytes': None,  # Signal no change needed
                        'skipped': True
                    }
                
                # Calculate scale factor based on minimum edge
                scale_factor = min_edge / min_dimension
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)

            resized_image = image.resize((new_width, new_height), Image.LANCZOS)

            if resized_image.mode != 'RGB':
                resized_image = resized_image.convert('RGB')

            byte_array = BytesIO()
            resized_image.save(byte_array, format=format)
            
            return {
                'success': True,
                'path': image_path,
                'width': new_width,
                'height': new_height,
                'bytes': byte_array.getvalue(),
                'skipped': False
            }
        except Exception as e:
            return {
                'success': False,
                'path': image_path,
                'error': str(e),
                'skipped': False
            }

    def downscale_image_pil(self, image, edge_value, is_max_edge):
        image_path = self.workspace.get_path(image)
        result = self._downscale_worker((image_path, edge_value if is_max_edge else None,
                                        edge_value if not is_max_edge else None, self.format))
        if result['bytes'] is None:
            # No change needed
            return None
        objectid = self.workspace.put_object(result['bytes'])
        return {
            'width': result['width'],
            'height': result['height'],
            'objectid': objectid
        }

    def downscale_video(self, video, edge_value, is_max_edge):
        """Downscale a video using ffmpeg"""
        video_path = self.workspace.get_path(video)
        width, height = video.width.value, video.height.value

        # Check if downscaling is needed
        if is_max_edge:
            if max(width, height) <= edge_value:
                return None  # No downscaling needed
            # Calculate new dimensions for max_edge
            if width > height:
                new_width = edge_value
                new_height = int((edge_value / width) * height)
            else:
                new_height = edge_value
                new_width = int((edge_value / height) * width)
        else:  # min_edge
            if min(width, height) <= edge_value:
                return None  # No downscaling needed
            # Calculate scale factor based on minimum edge
            scale_factor = edge_value / min(width, height)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)

        # Create temp output file
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_output:
            output_path = tmp_output.name

        try:
            resize_video(
                video_path,
                output_path,
                new_width,
                new_height,
                maintain_aspect=True,
                video_codec=self.video_codec,
                crf=self.crf
            )

            # Read resized video
            with open(output_path, 'rb') as f:
                video_bytes = f.read()

            objectid = self.workspace.put_object(video_bytes)

            return {
                'width': new_width,
                'height': new_height,
                'objectid': objectid
            }
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def eval(self, dataset) -> Dataset:
        toconvert_images = []
        toconvert_videos = []
        mapping = { x: x for x in dataset.images }

        # Determine which edge constraint we're using
        edge_value = self.max_edge if self.max_edge is not None else self.min_edge
        is_max_edge = self.max_edge is not None
        edge_type = "max_edge" if is_max_edge else "min_edge"

        def newitem(item):
            data = item._downscale_data.value
            width = data['width']
            height = data['height']
            objectid = data['objectid']
            is_video = isinstance(item, Video)

            props = {
                'width':  ConstProperty(width),
                'height': ConstProperty(height),
                'downscale_info': ConstProperty({
                    'method': 'ffmpeg' if is_video else self.method,
                    edge_type: edge_value,
                    'original_width': item.width.value,
                    'original_height': item.height.value,
                    'scaled_width': width,
                    'scaled_height': height
                }),
                'objectid': ConstProperty(objectid)
            }

            # Only set format for images
            if not is_video:
                props['format'] = ConstProperty(self.format)

            return item.with_props(props)

        for item in dataset.images:
            # Check if item needs processing
            if is_max_edge:
                # Skip if already small enough
                if max(item.width.value, item.height.value) <= edge_value:
                    continue
            else:
                # Skip if minimum edge is already at or below target
                if min(item.width.value, item.height.value) <= edge_value:
                    continue

            is_video = isinstance(item, Video)
            cache_key = ('downscale', "v3_video" if is_video else "v2", self.method if not is_video else 'ffmpeg', edge_type, edge_value, item)
            item._downscale_data = CachedProperty(*cache_key)

            if item._downscale_data.has_value:
                mapping[item] = newitem(item)
            else:
                if is_video:
                    toconvert_videos.append(item)
                else:
                    toconvert_images.append(item)

        if len(toconvert_images) == 0 and len(toconvert_videos) == 0:
            self.log.info(f"No items need downscaling, skipping")
            dataset.images = [mapping.get(item, item) for item in dataset.images]
            return dataset

        # Process images in parallel using ProcessPoolExecutor
        if len(toconvert_images) > 0:
            num_workers = multiprocessing.cpu_count()
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                if self.method == DownscaleMethod.PIL:
                    # Create futures with image references
                    future_to_image = {}
                    for image in toconvert_images:
                        image_path = self.workspace.get_path(image)
                        future = executor.submit(Downscale._downscale_worker,
                                               (image_path,
                                                edge_value if is_max_edge else None,
                                                edge_value if not is_max_edge else None,
                                                self.format))
                        future_to_image[future] = image

                    failed_images = []
                    with tqdm(total=len(toconvert_images), desc=f"Downscaling images ({num_workers} workers)") as pbar:
                        for future in as_completed(future_to_image):
                            image = future_to_image[future]
                            result = future.result()
                            pbar.update(1)

                            if result['success']:
                                if result.get('skipped', False):
                                    # Image didn't need scaling, keep original
                                    continue
                                objectid = self.workspace.put_object(result['bytes'])
                                image._downscale_data.value = {
                                    'width': result['width'],
                                    'height': result['height'],
                                    'objectid': objectid
                                }
                                mapping[image] = newitem(image)
                            else:
                                self.log.error(f"Error processing {self.workspace.get_path(image)}: {result['error']}")
                                failed_images.append(image)
                                del mapping[image]  # Remove failed image from mapping
                else:
                    raise Abort(f"Unsupported downscaling method in Downscale: {self.method}")

        # Process videos sequentially (ffmpeg is already efficient)
        if len(toconvert_videos) > 0:
            for video in tqdm(toconvert_videos, desc="Downscaling videos"):
                try:
                    result = self.downscale_video(video, edge_value, is_max_edge)
                    if result is not None:
                        video._downscale_data.value = result
                        mapping[video] = newitem(video)
                except Exception as e:
                    self.log.error(f"Error downscaling video {self.workspace.get_path(video)}: {e}")
                    del mapping[video]

        dataset.images = [mapping.get(item, item) for item in dataset.images]
        return dataset

__all__ = [ 'Downscale' ]