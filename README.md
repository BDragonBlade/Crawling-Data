# Crawling Data AI Project

This project involves web scraping, data processing, and training a generative AI model for story generation.

## Requirements

- **Python Version**: Python 3.12 is required to run this project.

## Installation

1. Ensure Python 3.12 is installed on your system.
2. Install the required dependencies using pip:

   ```
   pip install -r requirements.txt
   ```

## Dependencies

The project uses the following packages (from `requirements.txt`):
- numpy
- pandas
- torch
- torch-directml
- matplotlib
- nltk
- beautifulsoup4
- cloudscraper
- spacy
- tqdm

## All Imports Used in the Code

The following import statements are used across the Python files in this project:

### Standard Library Imports
- `import os`
- `import csv`
- `from collections import Counter`
- `import json`
- `import subprocess`
- `import sys`

### Third-Party Library Imports
- `import torch`
- `import torch.nn as nn`
- `from torch.utils.data import Dataset, DataLoader`
- `import pandas as pd`
- `import numpy as np`
- `import torch_directml`
- `import matplotlib.pyplot as plt`
- `import nltk`
- `from nltk.corpus import words`
- `from nltk.corpus import words, names`
- `import cloudscraper`

### Local Module Imports
- `from custum_gru import CustomGRU`
- `from train_generative_ai import CustomGenerativeAI`

## Usage

- Run the main script: `python main.py` (assuming that's the entry point).
- Refer to individual scripts for specific functionalities (e.g., `web_scraper.py` for scraping, `train_generative_ai.py` for training).

## Notes

- Ensure all dependencies are installed before running any scripts.
- The project uses PyTorch with DirectML for GPU acceleration on Windows.