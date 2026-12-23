import logging
from pathlib import Path
from typing import Tuple, List

import cv2
from ultralytics import YOLO

from agent import (
    waste_decision,
    WasteDecision,
    CONFIDENCE_THRESHOLD,
)


# ============================================================
# LOGGER SETUP
# ============================================================

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO
)


# ============================================================
# WASTE DETECTOR
# ============================================================

class WasteDetector:
    """
    Waste2Fert AI
    YOLO Waste Detection Engine

    This detector:
    - Automatically finds the YOLO model
    - Loads yolo11n.pt
    - Detects waste objects
    - Classifies them using agent.py
    - Draws bounding boxes
    - Works with webcam/camera mode
    """

    def __init__(
        self,
        model_path: str = None
    ):

        # ----------------------------------------------------
        # Find the YOLO model
        # ----------------------------------------------------

        self.model_path = self.find_model(
            model_path
        )

        # ----------------------------------------------------
        # Load YOLO model
        # ----------------------------------------------------

        self.model = self._load_model()


    # ========================================================
    # FIND MODEL
    # ========================================================

    def find_model(
        self,
        model_path
    ):

        """
        Automatically finds the YOLO model.

        IMPORTANT:
        Relative paths are resolved from the folder
        containing this detector.py file.

        This prevents the model from depending on
        the CMD's current working directory.
        """

        # ----------------------------------------------------
        # YOLO project folder
        # ----------------------------------------------------

        project_dir = Path(
            __file__
        ).resolve().parent


        logger.info(
            f"YOLO project directory: {project_dir}"
        )


        # ----------------------------------------------------
        # Explicit model path
        # ----------------------------------------------------

        if model_path:

            path = Path(
                model_path
            )


            # If relative path, make it project-relative
            if not path.is_absolute():

                path = (
                    project_dir / path
                )


            if path.exists():

                logger.info(
                    f"Model selected: {path.resolve()}"
                )

                return path.resolve()


        # ----------------------------------------------------
        # Possible model locations
        # ----------------------------------------------------

        possible_models = [

            # -----------------------------------------------
            # Trained model
            # -----------------------------------------------

            (
                project_dir
                / "runs"
                / "detect"
                / "train"
                / "weights"
                / "best.pt"
            ),


            # -----------------------------------------------
            # Backup trained model
            # -----------------------------------------------

            (
                project_dir
                / "best.pt"
            ),


            # -----------------------------------------------
            # Current YOLO model
            # -----------------------------------------------

            (
                project_dir
                / "yolo11n.pt"
            )

        ]


        # ----------------------------------------------------
        # Search for model
        # ----------------------------------------------------

        for model in possible_models:

            logger.info(
                f"Checking model: {model}"
            )


            if model.exists():

                logger.info(
                    f"Model selected: {model.resolve()}"
                )

                return model.resolve()


        # ----------------------------------------------------
        # Model not found
        # ----------------------------------------------------

        raise FileNotFoundError(

            f"""
============================================================
NO YOLO MODEL FOUND
============================================================

YOLO project folder:

{project_dir}


Checked these locations:

1.
{project_dir / "runs" / "detect" / "train" / "weights" / "best.pt"}

2.
{project_dir / "best.pt"}

3.
{project_dir / "yolo11n.pt"}


Please put a YOLO model inside:

{project_dir}

Expected model:

yolo11n.pt

============================================================
"""
        )


    # ========================================================
    # LOAD YOLO MODEL
    # ========================================================

    def _load_model(
        self
    ):

        logger.info(
            "=================================================="
        )

        logger.info(
            f"Loading YOLO model -> {self.model_path}"
        )

        logger.info(
            "=================================================="
        )


        model = YOLO(
            str(self.model_path)
        )


        logger.info(
            "YOLO model loaded successfully."
        )


        return model


    # ========================================================
    # PROCESS FRAME
    # ========================================================

    def process_frame(
        self,
        frame
    ) -> Tuple[
        cv2.Mat,
        List[WasteDecision]
    ]:

        annotated_frame, decisions, _ = self.infer_frame(frame)
        return annotated_frame, decisions

    def infer_frame(self, frame):
        """Run one YOLO inference and derive all frame decisions from it."""
        if frame is None:
            return frame, [], None

        annotated_frame = frame.copy()
        decisions = []
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )[0]


        # ----------------------------------------------------
        # Detection information
        # ----------------------------------------------------

        print(
            "\n" + "=" * 60
        )

        print(
            f"Detected Objects : {len(results.boxes)}"
        )

        print(
            "=" * 60
        )


        # ====================================================
        # PROCESS EACH DETECTION
        # ====================================================

        for box in results.boxes:

            # ------------------------------------------------
            # Bounding box
            # ------------------------------------------------

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            # ------------------------------------------------
            # Confidence
            # ------------------------------------------------

            confidence = float(
                box.conf[0]
            )


            # ------------------------------------------------
            # Class ID
            # ------------------------------------------------

            class_id = int(
                box.cls[0]
            )


            # ------------------------------------------------
            # Class name
            # ------------------------------------------------

            class_name = self.model.names[
                class_id
            ]


            # ------------------------------------------------
            # Print detection
            # ------------------------------------------------

            print(
                f"{class_name} --> "
                f"{confidence:.2f}"
            )


            # ------------------------------------------------
            # Waste classification
            # ------------------------------------------------

            decision = waste_decision(

                class_name,

                confidence

            )


            # ------------------------------------------------
            # Store decision
            # ------------------------------------------------

            decisions.append(
                decision
            )


            # =================================================
            # SELECT BOUNDING BOX COLOR
            # =================================================

            if decision.category == "Organic":

                color = (
                    0,
                    255,
                    0
                )


            elif decision.category == "Inorganic":

                color = (
                    0,
                    0,
                    255
                )


            else:

                color = (
                    0,
                    255,
                    255
                )


            # =================================================
            # DRAW BOUNDING BOX
            # =================================================

            cv2.rectangle(

                annotated_frame,

                (x1, y1),

                (x2, y2),

                color,

                2

            )


            # =================================================
            # CREATE LABEL
            # =================================================

            label = (

                f"{class_name} | "

                f"{decision.category} | "

                f"{confidence:.2f}"

            )


            # =================================================
            # DRAW LABEL
            # =================================================

            cv2.putText(

                annotated_frame,

                label,

                (x1, y1 - 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                color,

                2

            )


        # ====================================================
        # RETURN RESULT
        # ====================================================

        return annotated_frame, decisions, results


# ============================================================
# WEBCAM TESTING
# ============================================================

if __name__ == "__main__":

    print(
        "\n"
        + "=" * 60
    )

    print(
        "RENOVA / Waste2Fert AI"
    )

    print(
        "YOLO Camera Detection"
    )

    print(
        "=" * 60
    )


    # --------------------------------------------------------
    # Create detector
    # --------------------------------------------------------

    detector = WasteDetector()


    # --------------------------------------------------------
    # Open webcam
    # --------------------------------------------------------

    camera = cv2.VideoCapture(
        0
    )


    if not camera.isOpened():

        print(
            "ERROR: Could not open camera."
        )

        raise SystemExit(1)


    print(
        "\nCamera started."
    )

    print(
        "Press Q to quit."
    )


    # ========================================================
    # CAMERA LOOP
    # ========================================================

    while True:

        # ----------------------------------------------------
        # Read frame
        # ----------------------------------------------------

        success, frame = camera.read()


        if not success:

            print(
                "ERROR: Could not read camera frame."
            )

            break


        # ----------------------------------------------------
        # Run YOLO detection
        # ----------------------------------------------------

        output, decisions = (
            detector.process_frame(
                frame
            )
        )


        # ----------------------------------------------------
        # Display result
        # ----------------------------------------------------

        cv2.imshow(

            "Waste2Fert AI Detection",

            output

        )


        # ----------------------------------------------------
        # Press Q to exit
        # ----------------------------------------------------

        if (
            cv2.waitKey(1) & 0xFF
            == ord("q")
        ):

            break


    # ========================================================
    # CLEANUP
    # ========================================================

    camera.release()

    cv2.destroyAllWindows()


    print(
        "\nCamera stopped."
    )