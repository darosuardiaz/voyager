# WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models

This is a Python implementation of WebVoyager, based on the paper ["WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models"](https://arxiv.org/abs/2401.13919) by He et al. The implementation uses LangGraph for agent orchestration and Playwright for web automation.

## Overview

WebVoyager is a vision-enabled web-browsing agent capable of completing user tasks by interacting with real-world websites. It uses GPT-4V to analyze annotated screenshots and decide on actions to take, implementing a multimodal ReAct (Reasoning and Action) loop.

### Key Features

- **Multimodal Web Navigation**: Combines visual and textual information to navigate websites
- **Set-of-Marks Annotation**: Overlays bounding boxes on interactive elements for easier identification
- **LangGraph Integration**: Uses LangGraph for state management and agent orchestration
- **Browser Automation**: Supports click, type, scroll, and navigation actions
- **Automatic Evaluation**: Includes GPT-4V-based evaluation framework
- **Benchmarking Suite**: Sample tasks across popular websites

## Architecture

The WebVoyager architecture consists of:

1. **Browser Environment**: Uses Playwright to control a real web browser
2. **Visual Annotation**: JavaScript injection to mark interactive elements with numbered bounding boxes
3. **Multimodal Agent**: GPT-4V analyzes screenshots and element descriptions to decide actions
4. **State Management**: LangGraph manages the agent's state and action flow
5. **Evaluation Framework**: Automated and manual evaluation options

## Installation

### Prerequisites

- Python 3.10 or higher
- Chrome/Chromium browser
- OpenAI API key with GPT-4V access

### Setup

1. Clone the repository:
```bash
cd /workspace/webvoyager_app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install Playwright browsers:
```bash
playwright install chromium
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Running a Single Task

```bash
python scripts/run_single_task.py "Find the WebVoyager paper on arXiv and explain what it's about"
```

Options:
- `--url`: Starting URL (default: Google)
- `--headless`: Run browser in headless mode
- `--no-save`: Don't save results
- `--output-dir`: Output directory for results

### Running Benchmark Tasks

```bash
python scripts/run_benchmark.py --tasks data/sample_tasks.json --headless
```

Options:
- `--tasks`: Path to tasks JSON file
- `--output-dir`: Output directory for results
- `--headless`: Run browser in headless mode
- `--max-tasks`: Maximum number of tasks to run
- `--no-evaluate`: Skip GPT-4V evaluation

### Using the Python API

```python
import asyncio
from src import WebVoyagerAgent

async def main():
    # Create agent
    agent = WebVoyagerAgent(
        model_name="gpt-4-vision-preview",
        headless=True,
        temperature=0.7,
    )
    
    # Run task
    result = await agent.run(
        task="Find the price of iPhone 15 Pro on Apple.com",
        starting_url="https://www.apple.com",
        max_steps=50,
    )
    
    print(f"Success: {result['success']}")
    print(f"Answer: {result['answer']}")
    print(f"Steps taken: {result['num_steps']}")

asyncio.run(main())
```

## Project Structure

```
webvoyager_app/
├── src/                    # Core source code
│   ├── agent.py           # Main WebVoyager agent implementation
│   ├── tools.py           # Browser interaction tools
│   ├── evaluator.py       # Evaluation framework
│   └── types.py           # Type definitions
├── prompts/               # System prompts
│   └── system_prompts.py  # Agent and evaluation prompts
├── utils/                 # Utilities
│   └── mark_page.js       # JavaScript for page annotation
├── data/                  # Task datasets
│   └── sample_tasks.json  # Sample benchmark tasks
├── scripts/               # Executable scripts
│   ├── run_single_task.py # Run a single task
│   └── run_benchmark.py   # Run benchmark evaluation
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── .env.example          # Example environment variables
```

## Task Format

Tasks are defined in JSON format:

```json
{
  "task_id": "unique_identifier",
  "task": "Task description for the agent",
  "website": "https://starting-url.com",
  "reference_answer": "Expected answer (optional)"
}
```

## Evaluation

WebVoyager includes two evaluation methods:

### 1. Automatic Evaluation (GPT-4V)

The system uses GPT-4V to evaluate task completion by analyzing:
- The final answer provided by the agent
- Screenshots from the trajectory
- The sequence of actions taken

### 2. Manual Evaluation

For human evaluation, the system provides:
- Complete action sequences
- Screenshots at each step
- Interface for marking success/failure

## Limitations

- Requires OpenAI API access with GPT-4V
- Some websites may block automated browsers
- CAPTCHA-protected sites are not supported
- Performance depends on website loading times
- Cost considerations due to GPT-4V API usage

## Contributing

This implementation is based on the WebVoyager paper and is intended for research purposes. Contributions are welcome to:
- Add more task types and websites
- Improve the annotation system
- Enhance error handling
- Optimize performance

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{he2024webvoyager,
  title={WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models},
  author={He, Hongliang and Yao, Wenlin and Ma, Kaixin and Yu, Wenhao and Dai, Yong and Zhang, Hongming and Lan, Zhenzhong and Yu, Dong},
  journal={arXiv preprint arXiv:2401.13919},
  year={2024}
}
```

## License

This project is licensed under the Apache License 2.0.