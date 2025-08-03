"""Script to run WebVoyager on benchmark tasks."""
import asyncio
import argparse
import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

import nest_asyncio
from dotenv import load_dotenv
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src import WebVoyagerAgent, WebVoyagerEvaluator

# Apply nest_asyncio for Jupyter compatibility
nest_asyncio.apply()

# Load environment variables
load_dotenv()

# Rich console for pretty output
console = Console()


async def run_benchmark(
    tasks_file: str,
    output_dir: str = "benchmark_results",
    headless: bool = True,
    max_tasks: int = None,
    evaluate: bool = True,
):
    """Run WebVoyager on benchmark tasks.
    
    Args:
        tasks_file: Path to JSON file containing tasks
        output_dir: Directory to save results
        headless: Whether to run browser in headless mode
        max_tasks: Maximum number of tasks to run (None for all)
        evaluate: Whether to run GPT-4V evaluation
    """
    # Ensure OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    
    # Load tasks
    with open(tasks_file) as f:
        tasks = json.load(f)
    
    if max_tasks:
        tasks = tasks[:max_tasks]
    
    console.print(f"[bold blue]Loaded {len(tasks)} tasks from {tasks_file}[/bold blue]")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectory for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_path / f"run_{timestamp}"
    run_dir.mkdir(exist_ok=True)
    
    # Initialize agent
    console.print("[bold green]Initializing WebVoyager agent...[/bold green]")
    agent = WebVoyagerAgent(
        model_name="gpt-4-vision-preview",
        headless=headless,
        temperature=0.7,
    )
    
    # Run tasks
    results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for i, task_data in enumerate(tasks):
            task_id = task_data.get("task_id", f"task_{i}")
            task = task_data["task"]
            website = task_data.get("website", "https://www.google.com")
            reference_answer = task_data.get("reference_answer")
            
            progress_task = progress.add_task(
                f"[cyan]Task {i+1}/{len(tasks)}: {task[:50]}...",
                total=None
            )
            
            try:
                # Run task
                result = await agent.run(
                    task=task,
                    starting_url=website,
                    max_steps=50,
                )
                
                # Add task information
                result["task_id"] = task_id
                result["task"] = task
                result["website"] = website
                result["reference_answer"] = reference_answer
                
                # Save individual result
                result_file = run_dir / f"{task_id}_result.json"
                
                # Save screenshots
                screenshots_dir = run_dir / f"{task_id}_screenshots"
                screenshots_dir.mkdir(exist_ok=True)
                
                for j, screenshot in enumerate(result.get("screenshots", [])):
                    screenshot_file = screenshots_dir / f"screenshot_{j:03d}.png"
                    import base64
                    with open(screenshot_file, "wb") as f:
                        f.write(base64.b64decode(screenshot))
                
                # Save result without screenshots
                result_for_save = result.copy()
                result_for_save["screenshots_dir"] = str(screenshots_dir)
                result_for_save.pop("screenshots", None)
                
                with open(result_file, "w") as f:
                    json.dump(result_for_save, f, indent=2)
                
                results.append(result)
                
                progress.update(
                    progress_task,
                    description=f"[green]✓ Task {i+1}/{len(tasks)}: {task[:50]}..."
                )
                
            except Exception as e:
                logger.error(f"Error running task {task_id}: {e}")
                
                error_result = {
                    "task_id": task_id,
                    "task": task,
                    "website": website,
                    "reference_answer": reference_answer,
                    "success": False,
                    "error": str(e),
                    "answer": None,
                    "steps": [],
                    "screenshots": [],
                }
                results.append(error_result)
                
                progress.update(
                    progress_task,
                    description=f"[red]✗ Task {i+1}/{len(tasks)}: {task[:50]}..."
                )
    
    # Save all results
    all_results_file = run_dir / "all_results.json"
    with open(all_results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    # Show summary table
    table = Table(title="Benchmark Results Summary")
    table.add_column("Task ID", style="cyan")
    table.add_column("Task", style="white")
    table.add_column("Success", style="green")
    table.add_column("Answer", style="yellow")
    table.add_column("Steps", style="blue")
    
    success_count = 0
    for result in results:
        success = result.get("success", False)
        if success:
            success_count += 1
        
        table.add_row(
            result["task_id"],
            result["task"][:50] + "...",
            "✓" if success else "✗",
            str(result.get("answer", "N/A"))[:50] + "...",
            str(result.get("num_steps", 0)),
        )
    
    console.print(table)
    
    # Print summary
    success_rate = success_count / len(results) if results else 0
    console.print(f"\n[bold]Success Rate: {success_rate:.1%} ({success_count}/{len(results)})[/bold]")
    console.print(f"[bold]Results saved to: {run_dir}[/bold]")
    
    # Run evaluation if requested
    if evaluate and results:
        console.print("\n[bold blue]Running GPT-4V evaluation...[/bold blue]")
        
        evaluator = WebVoyagerEvaluator(temperature=0.0)
        eval_results = evaluator.evaluate_batch(
            str(all_results_file),
            str(run_dir / "evaluation_results.json")
        )
        
        console.print(f"[bold green]Evaluation Success Rate: {eval_results['success_rate']:.1%}[/bold green]")
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run WebVoyager on benchmark tasks")
    parser.add_argument(
        "--tasks",
        type=str,
        default="data/sample_tasks.json",
        help="Path to tasks JSON file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser in headless mode"
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Maximum number of tasks to run"
    )
    parser.add_argument(
        "--no-evaluate",
        action="store_true",
        help="Skip GPT-4V evaluation"
    )
    
    args = parser.parse_args()
    
    # Run benchmark
    asyncio.run(run_benchmark(
        tasks_file=args.tasks,
        output_dir=args.output_dir,
        headless=args.headless,
        max_tasks=args.max_tasks,
        evaluate=not args.no_evaluate,
    ))


if __name__ == "__main__":
    main()