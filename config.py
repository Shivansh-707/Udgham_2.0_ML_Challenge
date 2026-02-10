
"""
Configuration file for ML Challenge
Contains all constants, token mappings, and device setup
"""

import numpy as np
import torch
import warnings

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ============================================================================
# TOKEN ANALYSIS CONSTANTS
# ============================================================================

HIGH_QUALITY_TOKENS = {15165, 22322, 16499, 5029, 37178, 294, 40576, 49001, 25509, 32884}
LOW_QUALITY_TOKENS = {11566, 48952, 48968, 41134, 28879, 20358, 35128, 50342, 39694, 21864}
TOP_FREQUENT_TOKENS = {26359, 22331, 5880, 36479, 106, 14838, 48576, 36582, 39725, 15422}

TOKEN_QUALITY_MAP = {
    15165: 0.922, 22322: 0.903, 16499: 0.891, 5029: 0.888, 37178: 0.878,
    294: 0.877, 40576: 0.871, 49001: 0.870, 25509: 0.870, 32884: 0.865,
    11566: 0.229, 48952: 0.237, 48968: 0.267, 41134: 0.291, 28879: 0.291,
    20358: 0.302, 35128: 0.303, 50342: 0.309, 39694: 0.318, 21864: 0.332
}