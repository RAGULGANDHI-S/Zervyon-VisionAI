import logging
from pathlib import Path
from typing import List

import cv2

from detector import WasteDetector
from agent import WasteDecision
from check_image import ImageValidator


logger = logging.getLogger(__name__)



class ImageInferenceWorker:
    """
    Handles image-based waste detection.

    Flow:
    Image
      ↓
    YOLO Detector
      ↓
    Waste Decision Agent
      ↓
    WasteDecision Output
    """


    def __init__(
        self,
        detector_engine: WasteDetector
    ):

        self.detector = detector_engine



    def execute_single_file(
        self,
        target_image_path: str,
        output_directory: str = "output"
    ) -> List[WasteDecision]:
        """
        Validate image, run YOLO inference,
        save annotated output and return decisions.
        """


        image_path = Path(
            target_image_path
        )


        output_dir = Path(
            output_directory
        )



        # Validate and load image

        source_frame = ImageValidator.validate_and_load(
            str(image_path)
        )


        if source_frame is None:

            logger.error(
                f"Unable to load image: {image_path}"
            )

            return []



        # Run YOLO detection

        annotated_frame, decisions = (
            self.detector.process_frame(
                source_frame
            )
        )



        # Save result image

        try:

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )


            output_path = (
                output_dir /
                f"annotated_{image_path.name}"
            )


            cv2.imwrite(
                str(output_path),
                annotated_frame
            )


            logger.info(
                f"Saved output: {output_path}"
            )


        except Exception as e:

            logger.error(
                f"Failed saving output: {e}"
            )



        return decisions





# ---------------- TEST MODE ----------------

if __name__ == "__main__":


    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s "
            "[%(levelname)s] "
            "%(name)s: %(message)s"
        )
    )



    # Your trained YOLO model

    model_path = Path(
        "runs/detect/train/weights/best.pt"
    )



    # Test image

    sample_image = Path(
        "test_images/sample_waste.jpg"
    )



    # Check model exists

    if not model_path.exists():

        logger.critical(
            f"Model not found: {model_path}"
        )

        exit()



    # Create detector

    detector = WasteDetector(
        model_path=str(model_path)
    )



    # Create worker

    worker = ImageInferenceWorker(
        detector_engine=detector
    )



    # Process image

    if sample_image.exists():

        results = worker.execute_single_file(
            target_image_path=str(sample_image)
        )



        print("\n" + "=" * 50)

        print(
            f"DETECTION SUMMARY "
            f"({len(results)} objects)"
        )

        print("=" * 50)



        for index, item in enumerate(
            results,
            start=1
        ):

            print(
                f"""
Object {index}
-------------
Class      : {item.label}
Category   : {item.category}
Action     : {item.action}
Bin ID     : {item.bin_id}
Confidence : {item.confidence:.2f}
"""
            )


    else:

        logger.warning(
            f"Test image not found: {sample_image}"
        )