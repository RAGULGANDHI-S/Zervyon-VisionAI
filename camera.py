import logging
import cv2

from detector import WasteDetector
from communication import BaseCommunicationInterface

logger = logging.getLogger(__name__)


class CameraStreamProcessor:
    """
    Handles real-time webcam streaming, YOLO inference,
    visualization, and communication with the hardware layer.
    """

    def __init__(
        self,
        detector_engine: WasteDetector,
        hardware_bus: BaseCommunicationInterface,
    ):
        self.detector = detector_engine
        self.hardware = hardware_bus

    def launch_stream(self, device_index: int = 0) -> None:
        """
        Starts the webcam stream and performs real-time object detection.
        """

        logger.info(f"Attempting to open camera at index {device_index}...")

        # Try DirectShow first (recommended on Windows)
        capture_device = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)

        # Fallback to default backend if needed
        if not capture_device.isOpened():
            logger.warning(
                "DirectShow backend failed. Falling back to default OpenCV backend..."
            )
            capture_device = cv2.VideoCapture(device_index)

        if not capture_device.isOpened():
            logger.critical(
                f"Camera Stream Fault: Unable to open camera at index {device_index}."
            )
            return

        logger.info(
            f"Camera Stream started successfully using camera index {device_index}."
        )
        logger.info("Press 'Q' to quit the application.")

        # Connect communicator (Mock or ESP32)
        self.hardware.connect()

        try:
            while True:

                success, frame = capture_device.read()

                if not success or frame is None:
                    logger.warning("Failed to capture a frame from the webcam.")
                    continue

                annotated_frame, active_decisions = self.detector.process_frame(frame)

                cv2.imshow(
                    "Waste2Fert AI - Live Detection",
                    annotated_frame
                )

                if active_decisions:
                    self.hardware.transmit_dispatch(active_decisions)

                    for decision in active_decisions:
                        logger.info(
                            f"Detected: {decision.category} | Action: {decision.action}"
                        )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    logger.info("Exit requested by user.")
                    break

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received.")

        except Exception as e:
            logger.exception(f"Unexpected camera error: {e}")

        finally:
            capture_device.release()
            cv2.destroyAllWindows()
            self.hardware.close()

            logger.info("Camera stream closed successfully.")


if __name__ == "__main__":

    from pathlib import Path
    from communication import MockCommunicator
    import logging


    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


    # Trained Waste2Fert YOLO Model
    weights = Path(
        "runs/detect/train/weights/best.pt"
    )


    detector = WasteDetector(
        model_path=str(weights)
    )


    # Testing without ESP32
    communicator = MockCommunicator()


    processor = CameraStreamProcessor(
        detector_engine=detector,
        hardware_bus=communicator,
    )


    processor.launch_stream(
        device_index=0
    )