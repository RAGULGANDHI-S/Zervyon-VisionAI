import cv2
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

def test_camera_hardware(index: int = 0) -> None:
    """Isolated hardware test script to verify device drivers function without model attachments."""
    logger.info(f"Testing connectivity validation for system imaging resource profile index: {index}")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        logger.critical(f"Driver Exception: Device reference pointer {index} rejected startup parameters.")
        return
    
    ret, frame = cap.read()
    if ret and frame is not None:
        logger.info(f"Hardware Verification Succeeded. Captured frame size layout parameters: {frame.shape}")
    else:
        logger.error("Driver read error: Connected camera failed to yield image frames.")
        
    cap.release()

if __name__ == "__main__":
    test_camera_hardware(0)