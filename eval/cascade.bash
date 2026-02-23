#!/usr/bin/env bash
export PYTHONPATH=" "  # path to the python packages
export SERPAPI_API_KEY=" "  # API key
python ./eval/qwen_cascade.py --engine qwensmall --lora-path ./Qwen_lora/output/checkpoint-750
