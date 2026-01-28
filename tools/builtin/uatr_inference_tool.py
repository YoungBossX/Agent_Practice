import torch
import torch.nn.functional as F
import numpy as np
import os
import json
from tools.registry import ToolRegistry

# =========================================================================
# 推理工具
# =========================================================================

class UATREngine:
    