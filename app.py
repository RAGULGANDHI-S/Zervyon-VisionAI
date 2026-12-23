import logging
import argparse
from detector import WasteDetector
from camera import CameraStreamProcessor
from detect_image import ImageInferenceWorker
from communication import ESP32Communicator, MockCommunicator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger("Waste2Fert_Main")


def parse_application_arguments():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Waste2Fert AI - Smart Waste Segregation System"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="camera",
        choices=["camera", "image"],
        help="Run mode: camera or image"
    )

    parser.add_argument(
    "--weights",
    type=str,
    default="runs/detect/train/weights/best.pt",
    help="Path to trained YOLO model weights"
)

    parser.add_argument(
        "--target",
        type=str,
        default="test_images/sample_waste.jpg",
        help="Image path (used only in image mode)"
    )

    parser.add_argument(
        "--port",
        type=str,
        default="COM3",
        help="ESP32 COM Port"
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="ESP32 Baud Rate"
    )

    return parser.parse_args()


def main():

    args = parse_application_arguments()

    logger.info("Starting Waste2Fert AI Core Orchestration Suite...")

    # -----------------------------
    # Load YOLO Detector
    # -----------------------------
    try:
        detector_engine = WasteDetector(model_path=args.weights)

    except Exception as e:
        logger.critical(f"Failed to initialize detector: {e}")
        return

    # --------------------------------------------------
    # Development Mode
    # False = No ESP32 (Recommended while developing AI)
    # True  = Connect to ESP32
    # --------------------------------------------------

    USE_REAL_ESP32 = False

    if USE_REAL_ESP32:

        logger.info(
            f"Connecting to ESP32 on {args.port}..."
        )

        communication_bus = ESP32Communicator(
            port=args.port,
            baudrate=args.baud
        )

    else:

        logger.info(
            "Development Mode: Using MockCommunicator."
        )

        communication_bus = MockCommunicator()

    # -----------------------------
    # Run Application
    # -----------------------------

    try:

        if args.mode == "camera":

            stream_worker = CameraStreamProcessor(
                detector_engine=detector_engine,
                hardware_bus=communication_bus
            )

            stream_worker.launch_stream(device_index=0)

        elif args.mode == "image":

            image_worker = ImageInferenceWorker(
                detector_engine=detector_engine
            )

            logger.info(
                f"Processing image: {args.target}"
            )

            decisions = image_worker.execute_single_file(
                target_image_path=args.target
            )

            if decisions:

                communication_bus.connect()

                communication_bus.transmit_dispatch(decisions)

                communication_bus.close()

            else:

                logger.warning("No waste objects detected.")

    except KeyboardInterrupt:

        logger.info("Application interrupted by user.")

    except Exception as e:

        logger.error(
            f"Runtime Error: {e}",
            exc_info=True
        )

    finally:

        logger.info("Waste2Fert AI stopped successfully.")


if __name__ == "__main__":
    main()