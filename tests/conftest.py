"""Every test run gets a temporary home before anything imports atelier.config: a test that writes or deletes under
config.MODELS / the data folder must never reach the owner's real models (models.remove deletes weights)."""

import os
import tempfile

os.environ["ATELIER_HOME"] = tempfile.mkdtemp(prefix="denoir-test-")
