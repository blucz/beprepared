from io import BytesIO
from PIL import Image as PILImage
from beprepared import Image, Dataset, Node
from beprepared.video import Video
from beprepared.video_utils import convert_video_format
from .utils import tqdm
import os
import tempfile

from beprepared.properties import ConstProperty, CachedProperty

def convert_image(input_image_path, output_format):
    #print(f"Converting {input_image_path} to {output_format}")
    TRANSPARENCY_SUPPORTED_FORMATS = {'PNG', 'WEBP', 'GIF'}
    # Open the image
    image = PILImage.open(input_image_path)

    # Convert the output format to uppercase to match standard format names
    output_format = output_format.upper()

    # Check if the output format supports transparency
    transparency_supported = output_format in TRANSPARENCY_SUPPORTED_FORMATS

    # Handle RGBA and LA modes (with transparency) only if the output format does not support transparency
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        if not transparency_supported:
            # Convert RGBA/LA to RGB with a white background since the output format doesn't support transparency
            background = PILImage.new('RGBA', image.size, (255, 255, 255, 255))  # White background, fully opaque
            image = PILImage.alpha_composite(background, image.convert('RGBA'))
            image = image.convert('RGB')
        else:
            # No need to flatten transparency, keep it as RGBA
            image = image.convert('RGBA')
    else:
        # For all other cases, convert to RGB if necessary (e.g., grayscale, palette)
        if image.mode != 'RGB':
            image = image.convert('RGB')

    # Save the image to a byte array in the desired format
    byte_array = BytesIO()
    image.save(byte_array, format=output_format)

    # Get the byte data
    converted_data = byte_array.getvalue()

    return converted_data

class ConvertFormat(Node):
    '''Converts images and videos to a specified format'''

    def __init__(self, format: str, video_codec: str = None, crf: int = 23):
        '''Initializes the ConvertFormat node

        Args:
            format (str): The format to convert media to (e.g., 'PNG', 'JPEG', 'WEBP' for images; 'MP4', 'WEBM', 'MKV' for videos)
            video_codec (str): Video codec to use for video conversion (default: auto-selected based on format)
            crf (int): Constant Rate Factor for video quality (0-51, lower is better, default: 23)
        '''
        super().__init__()
        self.format = format.upper()
        self.video_codec = video_codec
        self.crf = crf

    def eval(self, dataset) -> Dataset:
        toconvert = []
        mapping = { x: x for x in dataset.images }

        for item in dataset.images:
            if item.format.value == self.format:
                continue

            is_video = isinstance(item, Video)

            # Create cache key based on media type and parameters
            if is_video:
                cache_params = ('convertformat', "v2_video", self.format, self.video_codec, self.crf, item)
            else:
                cache_params = ('convertformat', "v1", self.format, item)

            item._convert_format_hash = CachedProperty(*cache_params)

            if item._convert_format_hash.has_value:
                newitem = item.with_props({
                    'format': ConstProperty(self.format),
                    'objectid': item._convert_format_hash
                })
                mapping[item] = newitem
            else:
                toconvert.append(item)

        if len(toconvert) == 0:
            self.log.info(f"All items are already in the desired format, skipping")
            return dataset

        for item in tqdm(toconvert, desc="Converting media"):
            is_video = isinstance(item, Video)

            if is_video:
                # Convert video using ffmpeg
                input_path = self.workspace.get_path(item)

                # Create temp output file with correct extension
                with tempfile.NamedTemporaryFile(suffix=f'.{self.format.lower()}', delete=False) as tmp_output:
                    output_path = tmp_output.name

                try:
                    convert_video_format(
                        input_path,
                        output_path,
                        self.format.lower(),
                        video_codec=self.video_codec,
                        crf=self.crf
                    )

                    # Read converted video and store
                    with open(output_path, 'rb') as f:
                        newbytes = f.read()

                    item._convert_format_hash.value = self.workspace.put_object(newbytes)

                    # Update extension
                    newitem = item.with_props({
                        'format': ConstProperty(self.format),
                        'objectid': item._convert_format_hash,
                        'ext': ConstProperty(f'.{self.format.lower()}')
                    })
                    mapping[item] = newitem
                finally:
                    # Clean up temp file
                    if os.path.exists(output_path):
                        os.unlink(output_path)
            else:
                # Convert image using PIL
                newbytes = convert_image(self.workspace.get_path(item), self.format)
                item._convert_format_hash.value = self.workspace.put_object(newbytes)
                newitem = item.with_props({
                    'format': ConstProperty(self.format),
                    'objectid': item._convert_format_hash
                })
                mapping[item] = newitem

        dataset.images = [mapping.get(item, item) for item in dataset.images]
        return dataset

__all__ = [ 'ConvertFormat' ]
