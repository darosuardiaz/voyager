"""Script to run WebVoyager on a single task."""
import asyncio
import argparse
import json
import os
from pathlib import Path
from datetime import datetime

import nest_asyncio
from dotenv import load_dotenv
from loguru import logger



from .src import WebVoyagerAgent

# Apply nest_asyncio for Jupyter compatibility
nest_asyncio.apply()

# Load environment variables
load_dotenv()


async def run_single_task(
    task: str,
    starting_url: str = "https://www.bing.com",
    headless: bool = False,
    save_results: bool = True,
    output_dir: str = "results",
):
    """Run WebVoyager on a single task.
    
    Args:
        task: Task description
        starting_url: URL to start from
        headless: Whether to run browser in headless mode
        save_results: Whether to save results to file
        output_dir: Directory to save results
    """
    # Ensure OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    
    # Create agent
    logger.info("Initializing WebVoyager agent...")
    agent = WebVoyagerAgent(
        headless=False,
        temperature=0.7,
    )

    # print(agent.get_graph().draw_ascii())
    
    # Run task
    logger.info(f"Running task: {task}")
    logger.info(f"Starting URL: {starting_url}")
    
    start_time = datetime.now()
    result = await agent.run(
        task=task,
        starting_url=starting_url,
        max_steps=10,
    )
    end_time = datetime.now()
    
    # Add timing information
    result["execution_time"] = (end_time - start_time).total_seconds()
    result["task"] = task
    result["starting_url"] = starting_url
    
    # Log results
    logger.info(f"Task completed in {result['execution_time']:.2f} seconds")
    logger.info(f"Success: {result['success']}")
    logger.info(f"Answer: {result.get('answer', 'N/A')}")
    logger.info(f"Steps taken: {result['num_steps']}")
    
    # Save results if requested
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_path / f"result_{timestamp}.json"
        
        # Save screenshots separately
        screenshots_dir = output_path / f"screenshots_{timestamp}"
        screenshots_dir.mkdir(exist_ok=True)
        
        # Save screenshots as PNG files
        for i, screenshot in enumerate(result.get("screenshots", [])):
            screenshot_file = screenshots_dir / f"screenshot_{i:03d}.png"
            import base64
            with open(screenshot_file, "wb") as f:
                f.write(base64.b64decode(screenshot))
        
        # Remove screenshots from result JSON (too large)
        result_for_json = result.copy()
        result_for_json["screenshots_dir"] = str(screenshots_dir)
        result_for_json.pop("screenshots", None)
        
        # Save result JSON
        with open(filename, "w") as f:
            json.dump(result_for_json, f, indent=2)
            
        logger.info(f"Results saved to {filename}")
        logger.info(f"Screenshots saved to {screenshots_dir}")
    
    return result


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run WebVoyager on a single task")
    parser.add_argument(
        "task",
        type=str,
        help="Task description"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="https://www.bing.com",
        help="Starting URL (default: Google)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run browser in headless mode"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    # Run task
    asyncio.run(run_single_task(
        task=args.task,
        starting_url=args.url,
        headless=args.headless,
        save_results=not args.no_save,
        output_dir=args.output_dir,
    ))


if __name__ == "__main__":
    main()