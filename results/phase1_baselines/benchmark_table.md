{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".md",
        "format_name": "markdown"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "7a348a99",
      "cell_type": "markdown",
      "source": "| Model | HumanEval+ | MBPP+ | MATH-500 | GSM8K | tool_eval_50 | Macro Avg |\n|---|---:|---:|---:|---:|---:|---:|\n| Qwen4-35B-A3B (teacher) | 90.2% | 73.3% | 88.8% | 93.4% | 100.0% | 89.1% |\n| Qwen3.5-4B (student base) | 87.2% | 70.9% | 36.6% | 70.9% | 100.0% | 73.1% |\n| copperstill (best BF16) | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 |\n| copperstill (Q4_K_M GGUF) | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 |",
      "metadata": {}
    }
  ]
}