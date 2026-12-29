"""No test may connect to the phone or update a real match."""
import os
import tempfile

_sandbox = tempfile.TemporaryDirectory(prefix="vision-tests-")
os.environ["VISION_DATA_DIR"] = _sandbox.name
os.environ["VISION_AUTOCONNECT"] = "0"
os.environ["YOLO_OFFLINE"] = "true"
