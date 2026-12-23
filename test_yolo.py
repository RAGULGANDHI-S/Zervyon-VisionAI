import logging
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

def run_isolated_model_audit(weight_file: str) -> None:
    """Utility validation script to confirm model layers can load properly outside the main application pipeline."""
    target_path = Path(weight_file)
    if not target_path.exists():
        logger.error(f"Audit Aborted: Weight file target missing: {weight_file}")
        return
        
    try:
        logger.info(f"Running structural layer initialization check on target weights: {weight_file}")
        test_net = YOLO(str(target_path))
        logger.info(f"Audit Passed. Valid model configuration map detected: {list(test_net.names.values())[:5]}...")
    except Exception as e:
        logger.critical(f"Audit Failed: Internal model structure corrupt: {str(e)}")

if __name__ == "__main__":
    run_isolated_model_audit("yolo11n.pt")