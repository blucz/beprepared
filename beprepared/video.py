from beprepared.properties import PropertyBag, Property, ConstProperty
from typing import Dict

class Video(PropertyBag):
    ALLOWED_FORMATS = {'MP4', 'MKV', 'WEBM', 'AVI', 'MOV', 'FLV', 'WMV'}

    @property
    def aspect_ratio(self) -> float:
        """Returns the aspect ratio (width/height) of the video"""
        return ConstProperty(self.width.value / self.height.value)
