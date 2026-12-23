import logging
from dataclasses import dataclass
from typing import Set


logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ---------------- WASTE CLASSES ----------------

ORGANIC_CLASSES: Set[str] = {
    "banana",
    "banana_peel",
    "apple",
    "orange",
    "vegetable",
    "food_waste",
    "egg_shell",
    "leaf",
    "fruit",
    "vegetables",
    "organic_waste"
}


INORGANIC_CLASSES: Set[str] = {
    "bottle",
    "plastic_bottle",
    "plastic_bag",
    "glass_bottle",
    "metal_can",
    "cup",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "glass"
}

E_WASTE_CLASSES: Set[str] = {
    "laptop",
    "mouse",
    "keyboard",
    "cell phone",
    "tv"
}


CONFIDENCE_THRESHOLD = 0.50



# ---------------- DECISION MODEL ----------------

@dataclass
class WasteDecision:

    label: str
    category: str
    action: str
    bin_id: int
    recyclable: bool
    confidence: float



# ---------------- AI DECISION FUNCTION ----------------

def waste_decision(
        label: str,
        confidence: float
) -> WasteDecision:
    """
    Converts YOLO detection into Waste2Fert AI decision.
    """

    # Confidence filtering

    if confidence < CONFIDENCE_THRESHOLD:

        logger.warning(
            f"Low confidence detection: {confidence}"
        )

        return WasteDecision(
            label=label,
            category="Unknown",
            action="Manual Inspection",
            bin_id=0,
            recyclable=False,
            confidence=confidence
        )


    if label is None:

        return WasteDecision(
            label="Unknown",
            category="Unknown",
            action="Manual Inspection",
            bin_id=0,
            recyclable=False,
            confidence=confidence
        )


    label = label.strip().lower()



    # Organic decision

    if label in ORGANIC_CLASSES:

        logger.info(
            f"{label} classified as Organic"
        )

        return WasteDecision(
            label=label,
            category="Organic",
            action="Send to Compost Bin",
            bin_id=1,
            recyclable=False,
            confidence=confidence
        )



    # Inorganic decision

    if label in INORGANIC_CLASSES:

        logger.info(
            f"{label} classified as Inorganic"
        )

    if label in E_WASTE_CLASSES:

        logger.info(
            f"{label} classified as E-Waste"
        )

        return WasteDecision(
            label=label,
            category="E_WASTE",
            action="Send to E-Waste Stream",
            bin_id=3,
            recyclable=True,
            confidence=confidence
        )

        return WasteDecision(
            label=label,
            category="Inorganic",
            action="Send to Recycling Bin",
            bin_id=2,
            recyclable=True,
            confidence=confidence
        )



    # Unknown objects

    logger.info(
        f"{label} requires manual inspection"
    )


    return WasteDecision(
        label=label,
        category="Unknown",
        action="Manual Inspection",
        bin_id=0,
        recyclable=False,
        confidence=confidence
    )



# ---------------- TEST ----------------

if __name__ == "__main__":


    result = waste_decision(
        "banana_peel",
        0.91
    )


    print(result)


    result2 = waste_decision(
        "plastic_bottle",
        0.88
    )


    print(result2)