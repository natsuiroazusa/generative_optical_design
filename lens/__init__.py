"""lens: look-driven lens design with exact ray tracing (see README.md).
Modules import torch and pick the device from TESSAR_DEVICE (cpu or cuda) when first imported; set it before importing.
This file stays light: it only names the data folder."""
import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
