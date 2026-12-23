import cv2
import logging
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)



class ImageValidator:
    """
    Validates image files before YOLO inference.
    """



    SUPPORTED_FORMATS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }



    @staticmethod
    def validate_and_load(
        file_path: str
    ) -> Optional[cv2.Mat]:
        """
        Checks file existence, format,
        and loads image using OpenCV.
        """


        target = Path(file_path)



        # Check file exists

        if not target.exists():

            logger.error(
                f"Image not found: {file_path}"
            )

            return None



        # Check extension

        if target.suffix.lower() not in ImageValidator.SUPPORTED_FORMATS:

            logger.error(
                f"Unsupported image format: {target.suffix}"
            )

            return None



        try:

            image = cv2.imread(
                str(target)
            )



            # Check OpenCV loading

            if image is None:

                logger.error(
                    f"Unable to read image: {file_path}"
                )

                return None



            # Check image size

            height, width = image.shape[:2]


            if height < 50 or width < 50:

                logger.error(
                    "Image resolution too small."
                )

                return None



            logger.info(
                f"Image validated successfully "
                f"({width}x{height})"
            )


            return image



        except Exception as e:

            logger.exception(
                f"Image validation failed: {e}"
            )

            return None    