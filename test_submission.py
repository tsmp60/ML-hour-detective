"""Run an isolated, group-aware holdout through the exact Haggle predictor.

this test dose not run the expensive cross-validation training script first.
It copies the selected model_config.json, creates a temporary train/test split,
then exercises predoct.py exactly as haggle dose.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path 

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import ID_COLUMN, MAX_TARGET_HOURS, ROOT, TARGET_COLUMN, TARGET_DEEUVED_COLUMNS
FROM DATA_UT