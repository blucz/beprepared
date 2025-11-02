from beprepared.node import Node
from beprepared.dataset import Dataset
from beprepared.workspace import Abort
from beprepared.properties import CachedProperty, ConstProperty
from beprepared.video import Video
from beprepared.video_utils import resize_video
from .utils import tqdm
from PIL import Image
import numpy as np
import cv2
from io import BytesIO
import tempfile
import os

import torchvision.transforms
torchvision.transforms.functional_tensor = torchvision.transforms.functional
from beprepared.external.SwinIR_wrapper.SwinIR import SwinIR_SR

# TODO: cooler algorithms like SwinIR, also get ESRGAN working
class UpscaleMethod:
    PIL    = "PIL"
    ESRGAN = "ESRGAN"
    SWINIR = "SWINIR"

class Upscale(Node):
    '''Upscales images and videos to a specified minimum edge length'''
    def __init__(self, method=UpscaleMethod.PIL, min_edge=1024, format='PNG', video_codec='libx264', crf=23):
        '''Initializes the Upscale node

        Args:
            method (str): The method to use for upscaling images (e.g., 'PIL', 'ESRGAN', 'SWINIR')
            min_edge (int): The minimum edge length for the upscaling
            format (str): The format to save the upscaled images in (e.g., 'PNG', 'JPEG')
            video_codec (str): Video codec to use for video upscaling (default: 'libx264')
            crf (int): Constant Rate Factor for video quality (0-51, lower is better, default: 23)

        **NOTE: The ESRGAN method is currently broken due to a bug in basicsr. Only applies to images.**
        '''
        super().__init__()
        self.min_edge = min_edge
        self.method   = method
        self.format   = format
        self.video_codec = video_codec
        self.crf = crf

    def upscale_image_pil(self, image, min_edge):
        # Load the image using Pillow
        image_path = self.workspace.get_path(image)
        image = Image.open(image_path)
        
        # Resize so that the shorter side is min_edge
        width, height = image.size
        if width < height:
            new_width = min_edge
            new_height = int((min_edge / width) * height)
        else:
            new_height = min_edge
            new_width = int((min_edge / height) * width)

        self.log.debug(f"Upscaling {image_path} using PIL.")
        self.log.debug(f"Original size: {width}x{height}, new size: {new_width}x{new_height}")

        resized_image = image.resize((new_width, new_height), Image.LANCZOS)

        if resized_image.mode != 'RGB':
            resized_image = resized_image.convert('RGB')

        byte_array = BytesIO()
        image.save(byte_array, format=self.format)
        objectid = self.workspace.put_object(byte_array.getvalue())

        return {
            'width': new_width,
            'height': new_height,
            'objectid': objectid
        }

    def upscale_image_swinir(self, image, min_edge):
        # Load the image using OpenCV
        image_path = self.workspace.get_path(image)
        img = cv2.imread(image_path)
        
        width, height = img.shape[1], img.shape[0]
        self.log.debug(f"Upscaling {image_path} using SwinIR.")
        self.log.debug(f"Original size: {width}x{height}")

        # Calculate required scale to reach min_edge
        scale_needed = min_edge / min(width, height)
        
        model_type = 'real_sr' 
        if model_type == 'real_sr':
            valid_scales = [4]
        elif  model_type == 'classical_sr':
            valid_scales = [2, 3, 4, 8]
        elif model_type == 'lightweight':
            valid_scales = [2, 3, 4]
        else: 
            raise Abort(f"Unsupported model type: {model_type}")

        # Choose smallest valid scale that meets or exceeds our needs
        chosen_scale = min(s for s in valid_scales if s >= scale_needed)
        
        self.log.debug(f"Scale needed: {scale_needed:.2f}, using SwinIR scale: {chosen_scale}")
        
        # Initialize SwinIR model if not already done or if scale changed
        if not hasattr(self, 'swinir_model') or self.swinir_model.scale != chosen_scale:
            self.swinir_model = SwinIR_SR(model_type=model_type, scale=chosen_scale)
            
        # Upscale the image
        upscaled_image = self.swinir_model.upscale(img)
        resized_image = Image.fromarray(cv2.cvtColor(upscaled_image, cv2.COLOR_BGR2RGB))
        new_width, new_height = resized_image.size
        self.log.debug(f"Upscaled size: {new_width}x{new_height}")

        # Additional resize if needed to meet min_edge requirement
        if min(new_width, new_height) != min_edge:
            if new_width < new_height:
                final_width = min_edge
                final_height = int((min_edge / new_width) * new_height)
            else:
                final_height = min_edge
                final_width = int((min_edge / new_height) * new_width)

            resized_image = resized_image.resize((final_width, final_height), Image.LANCZOS)
            self.log.debug(f"Secondary scale to: {final_width}x{final_height}")
            new_width, new_height = final_width, final_height

        if resized_image.mode != 'RGB':
            resized_image = resized_image.convert('RGB')

        byte_array = BytesIO()
        resized_image.save(byte_array, format=self.format)
        objectid = self.workspace.put_object(byte_array.getvalue())

        return {
            'width': new_width,
            'height': new_height,
            'objectid': objectid
        }

    def upscale_video(self, video, min_edge):
        """Upscale a video using ffmpeg"""
        video_path = self.workspace.get_path(video)
        width, height = video.width.value, video.height.value

        self.log.debug(f"Upscaling video {video_path} using ffmpeg")
        self.log.debug(f"Original size: {width}x{height}")

        # Calculate new dimensions
        if width < height:
            new_width = min_edge
            new_height = int((min_edge / width) * height)
        else:
            new_height = min_edge
            new_width = int((min_edge / height) * width)

        self.log.debug(f"New size: {new_width}x{new_height}")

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

    def upscale_image_esrgan(self, image, min_edge):
        # Load the image using Pillow
        image_path = self.workspace.get_path(image)
        image = Image.open(image_path)
        
        width,height = image.size
        self.log.debug(f"Upscaling {image_path} using RealESRGAN.")
        self.log.debug(f"Original size: {width}x{height}")

        # Upscale the image
        cv2_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        upscaled_image,_ = self.upsampler.enhance(cv2_image, outscale=2)
        resized_image = Image.fromarray(cv2.cvtColor(upscaled_image, cv2.COLOR_BGR2RGB))
        new_width, new_height = resized_image.size
        self.log.debug(f"Upscaled size: {new_width}x{new_height}")
        
        r_width, r_height = image.size
        if min(r_width, r_height) != min_edge:
            # Resize so that the shorter side is min_edge
            width, height = resized_image.size
            if width < height:
                new_width = min_edge
                new_height = int((min_edge / width) * height)
            else:
                new_height = min_edge
                new_width = int((min_edge / height) * width)

            resized_image = resized_image.resize((new_width, new_height), Image.LANCZOS)
            self.log.debug(f"Secondary scale to: {new_width}x{new_height}")
        else:
            self.log.debug(f"Skipping seocndary scale for {image_path} as the shortest side is already min_edge.")

        if resized_image.mode != 'RGB':
            resized_image = resized_image.convert('RGB')

        byte_array = BytesIO()
        image.save(byte_array, format=self.format)
        objectid = self.workspace.put_object(byte_array.getvalue())

        return {
            'width': new_width,
            'height': new_height,
            'objectid': objectid
        }

    def eval(self, dataset) -> Dataset:
        toconvert = []
        mapping = { x: x for x in dataset.images }

        def newitem(item):
            data = item._upscale_data.value
            width = data['width']
            height = data['height']
            objectid = data['objectid']
            is_video = isinstance(item, Video)

            props = {
                'width':  ConstProperty(width),
                'height': ConstProperty(height),
                'upscale_info': ConstProperty({
                    'method': 'ffmpeg' if is_video else self.method,
                    'min_edge': self.min_edge,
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
            self.log.info(f"Checking {item.original_path.value}")
            if min(item.width.value, item.height.value) >= self.min_edge:
                self.log.info(f"Skipping upscaling for {item.original_path.value} as the shortest side is >= {self.min_edge}px.")
                continue

            is_video = isinstance(item, Video)
            cache_key = ('upscale', "v2_video" if is_video else "v1", self.method if not is_video else 'ffmpeg', self.min_edge, item)
            item._upscale_data = CachedProperty(*cache_key)

            if item._upscale_data.has_value:
                self.log.info(f"Using cached upscale data for {item.original_path.value}")
                self.log.info(f"data: {item._upscale_data.value}")
                mapping[item] = newitem(item)
            else:
                self.log.info(f"Need to upscale {item.original_path.value}")
                toconvert.append(item)

        if len(toconvert) == 0:
            self.log.info(f"No items need upscaling, skipping")
            dataset.images = [mapping.get(item, item) for item in dataset.images]
            return dataset

        # Load ESRGAN model if needed (only for images)
        if self.method == UpscaleMethod.ESRGAN:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            self.model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
            self.upsampler = RealESRGANer(model=self.model, model_path='RealESRGAN_x2plus.pth', scale=2)

        for item in tqdm(toconvert, desc="Upscaling media"):
            is_video = isinstance(item, Video)

            if is_video:
                item._upscale_data.value = self.upscale_video(item, self.min_edge)
            else:
                if self.method == UpscaleMethod.PIL:
                    item._upscale_data.value = self.upscale_image_pil(item, self.min_edge)
                elif self.method == UpscaleMethod.ESRGAN:
                    item._upscale_data.value = self.upscale_image_esrgan(item, self.min_edge)
                elif self.method == UpscaleMethod.SWINIR:
                    item._upscale_data.value = self.upscale_image_swinir(item, self.min_edge)
                else:
                    raise Abort(f"Unsupported upscaling method: {self.method}")
            mapping[item] = newitem(item)

        dataset.images = [mapping.get(item, item) for item in dataset.images]
        return dataset

__all__ = [ 'Upscale' ]

