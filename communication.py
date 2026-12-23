import logging
import time
from typing import List, Any

import serial


logger = logging.getLogger(__name__)


# ---------------- COMMAND MAPPING ----------------

COMMANDS = {
    "Organic": "BIN1",
    "Inorganic": "BIN2",
    "Unknown": "BIN0"
}



# ---------------- BASE INTERFACE ----------------

class BaseCommunicationInterface:
    """
    Base communication interface.
    """

    def connect(self) -> bool:
        raise NotImplementedError


    def transmit_dispatch(
        self,
        payloads: List[Any]
    ) -> bool:
        raise NotImplementedError


    def close(self) -> None:
        raise NotImplementedError




# ---------------- ESP32 COMMUNICATION ----------------

class ESP32Communicator(BaseCommunicationInterface):
    """
    Handles communication with ESP32 using Serial.
    """


    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200
    ):

        self.port = port
        self.baudrate = baudrate
        self.serial_connection = None



    def connect(self) -> bool:
        """
        Connect ESP32 serial port.
        """

        try:

            logger.info(
                f"Connecting ESP32 -> {self.port}"
            )


            self.serial_connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1
            )


            time.sleep(2)


            logger.info(
                "ESP32 connected successfully."
            )


            return True


        except Exception as e:

            logger.error(
                f"ESP32 connection failed: {e}"
            )

            self.serial_connection = None

            return False




    def transmit_dispatch(
        self,
        payloads: List[Any]
    ) -> bool:
        """
        Send AI decisions to ESP32.
        """


        if (
            self.serial_connection is None
            or not self.serial_connection.is_open
        ):

            logger.warning(
                "ESP32 is not connected."
            )

            return False



        try:

            for item in payloads:


                # Supports dictionary format

                if isinstance(item, dict):

                    category = item.get(
                        "category",
                        "Unknown"
                    )

                    class_name = item.get(
                        "label",
                        "Unknown"
                    )



                # Supports WasteDecision object

                else:

                    category = getattr(
                        item,
                        "category",
                        "Unknown"
                    )

                    class_name = getattr(
                        item,
                        "label",
                        "Unknown"
                    )



                command = COMMANDS.get(
                    category,
                    "BIN0"
                )



                message = (
                    f"{command}\n"
                )



                self.serial_connection.write(
                    message.encode("utf-8")
                )



                logger.info(
                    f"Sent -> {command} "
                    f"({class_name}, {category})"
                )


            return True



        except Exception as e:

            logger.error(
                f"Transmission error: {e}"
            )

            return False




    def close(self) -> None:
        """
        Close ESP32 connection.
        """


        if (
            self.serial_connection
            and self.serial_connection.is_open
        ):

            self.serial_connection.close()


            logger.info(
                "ESP32 connection closed."
            )


        self.serial_connection = None





# ---------------- MOCK COMMUNICATION ----------------

class MockCommunicator(BaseCommunicationInterface):
    """
    Software simulation without ESP32.
    Used during AI development.
    """



    def connect(self) -> bool:

        logger.info(
            "Mock communicator connected."
        )

        return True




    def transmit_dispatch(
        self,
        payloads: List[Any]
    ) -> bool:


        logger.info(
            "Mock transmission started."
        )



        for item in payloads:


            if isinstance(item, dict):

                logger.info(
                    "[SIMULATION] "
                    f"Class={item.get('label','Unknown')} | "
                    f"Category={item.get('category','Unknown')}"
                )


            else:

                logger.info(
                    "[SIMULATION] "
                    f"Class={getattr(item,'label','Unknown')} | "
                    f"Category={getattr(item,'category','Unknown')} | "
                    f"Action={getattr(item,'action','Unknown')}"
                )



        return True




    def close(self) -> None:

        logger.info(
            "Mock communicator closed."
        )