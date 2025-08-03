"""Evaluation module for WebVoyager using GPT-4V."""
import base64
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from ..prompts.system_prompts import EVALUATION_PROMPT


class WebVoyagerEvaluator:
    """GPT-4V based evaluator for web navigation tasks."""
    
    def __init__(
        self,
        model_name: str = "gpt-4-vision-preview",
        temperature: float = 0.0,
        max_screenshots: int = 5,
    ):
        """Initialize the evaluator.
        
        Args:
            model_name: OpenAI model to use for evaluation
            temperature: Model temperature (0 for deterministic)
            max_screenshots: Maximum number of screenshots to include
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_screenshots = max_screenshots
        
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=1000
        )
        
    def evaluate_trajectory(
        self,
        task: str,
        answer: Optional[str],
        steps: List[str],
        screenshots: List[str],
        reference_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate a task trajectory using GPT-4V.
        
        Args:
            task: Task description
            answer: Agent's final answer
            steps: List of action steps taken
            screenshots: List of base64 encoded screenshots
            reference_answer: Optional reference answer for comparison
            
        Returns:
            Evaluation result dictionary
        """
        # Select screenshots to include (evenly spaced + last one)
        selected_screenshots = self._select_screenshots(screenshots)
        
        # Create evaluation prompt
        prompt = EVALUATION_PROMPT.format(
            task=task,
            answer=answer or "No answer provided",
            num_steps=len(steps)
        )
        
        # Build message content
        content = [{"type": "text", "text": prompt}]
        
        # Add reference answer if provided
        if reference_answer:
            content.append({
                "type": "text",
                "text": f"\nReference Answer: {reference_answer}"
            })
            
        # Add step summary
        step_summary = "\n".join([f"{i+1}. {step}" for i, step in enumerate(steps)])
        content.append({
            "type": "text",
            "text": f"\nAgent Steps:\n{step_summary}"
        })
        
        # Add screenshots
        for i, screenshot in enumerate(selected_screenshots):
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{screenshot}",
                    "detail": "low"  # Use low detail for evaluation
                }
            })
            
        # Get evaluation
        messages = [
            SystemMessage(content="You are a web task evaluator."),
            HumanMessage(content=content)
        ]
        
        try:
            response = self.llm.invoke(messages)
            evaluation_text = response.content
            
            # Parse evaluation
            success = "success" in evaluation_text.lower() and "failure" not in evaluation_text.lower()
            
            result = {
                "success": success,
                "evaluation": evaluation_text,
                "task": task,
                "answer": answer,
                "num_steps": len(steps),
                "screenshots_evaluated": len(selected_screenshots),
            }
            
            logger.info(f"Evaluation complete - Success: {success}")
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            result = {
                "success": None,
                "evaluation": f"Error during evaluation: {str(e)}",
                "task": task,
                "answer": answer,
                "error": str(e),
            }
            
        return result
        
    def _select_screenshots(self, screenshots: List[str]) -> List[str]:
        """Select representative screenshots for evaluation.
        
        Args:
            screenshots: All available screenshots
            
        Returns:
            Selected screenshots
        """
        if len(screenshots) <= self.max_screenshots:
            return screenshots
            
        # Always include first and last
        selected = [screenshots[0]]
        
        # Add evenly spaced screenshots
        if self.max_screenshots > 2:
            step = len(screenshots) // (self.max_screenshots - 2)
            for i in range(1, self.max_screenshots - 1):
                idx = min(i * step, len(screenshots) - 2)
                selected.append(screenshots[idx])
                
        # Add last screenshot
        selected.append(screenshots[-1])
        
        return selected
        
    def evaluate_batch(
        self,
        results_file: str,
        output_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate a batch of results from a file.
        
        Args:
            results_file: Path to results JSON file
            output_file: Optional path to save evaluation results
            
        Returns:
            Summary of evaluation results
        """
        results_path = Path(results_file)
        if not results_path.exists():
            raise FileNotFoundError(f"Results file not found: {results_file}")
            
        with open(results_path) as f:
            results = json.load(f)
            
        evaluations = []
        success_count = 0
        total_count = len(results)
        
        for i, result in enumerate(results):
            logger.info(f"Evaluating task {i+1}/{total_count}")
            
            eval_result = self.evaluate_trajectory(
                task=result.get("task", ""),
                answer=result.get("answer"),
                steps=result.get("steps", []),
                screenshots=result.get("screenshots", []),
                reference_answer=result.get("reference_answer"),
            )
            
            evaluations.append(eval_result)
            if eval_result["success"]:
                success_count += 1
                
        # Create summary
        summary = {
            "total_tasks": total_count,
            "successful_tasks": success_count,
            "success_rate": success_count / total_count if total_count > 0 else 0,
            "evaluations": evaluations,
        }
        
        # Save results if output file specified
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(summary, f, indent=2)
                
            logger.info(f"Evaluation results saved to {output_file}")
            
        logger.info(f"Evaluation complete - Success rate: {summary['success_rate']:.2%}")
        
        return summary
        
        
class HumanEvaluator:
    """Manual evaluation interface for web navigation tasks."""
    
    def __init__(self, save_path: str = "human_evaluations.json"):
        """Initialize human evaluator.
        
        Args:
            save_path: Path to save human evaluations
        """
        self.save_path = Path(save_path)
        self.evaluations = []
        
        # Load existing evaluations if file exists
        if self.save_path.exists():
            with open(self.save_path) as f:
                self.evaluations = json.load(f)
                
    def evaluate_trajectory(
        self,
        task_id: str,
        task: str,
        answer: Optional[str],
        steps: List[str],
        screenshots_dir: str,
    ) -> Dict[str, Any]:
        """Manually evaluate a task trajectory.
        
        Args:
            task_id: Unique task identifier
            task: Task description
            answer: Agent's final answer
            steps: List of action steps
            screenshots_dir: Directory containing screenshot files
            
        Returns:
            Evaluation result
        """
        print("\n" + "="*80)
        print(f"Task ID: {task_id}")
        print(f"Task: {task}")
        print(f"Final Answer: {answer or 'No answer provided'}")
        print(f"Number of Steps: {len(steps)}")
        print("\nSteps:")
        for i, step in enumerate(steps):
            print(f"{i+1}. {step}")
            
        print(f"\nScreenshots available in: {screenshots_dir}")
        print("\nPlease review the screenshots and trajectory.")
        
        # Get human judgment
        while True:
            judgment = input("\nWas the task completed successfully? (y/n): ").lower()
            if judgment in ['y', 'n']:
                break
            print("Please enter 'y' for yes or 'n' for no.")
            
        success = judgment == 'y'
        
        # Get optional explanation
        explanation = input("Optional explanation (press Enter to skip): ").strip()
        
        # Create evaluation
        evaluation = {
            "task_id": task_id,
            "task": task,
            "answer": answer,
            "success": success,
            "explanation": explanation,
            "num_steps": len(steps),
        }
        
        # Save evaluation
        self.evaluations.append(evaluation)
        self._save_evaluations()
        
        return evaluation
        
    def _save_evaluations(self):
        """Save evaluations to file."""
        with open(self.save_path, 'w') as f:
            json.dump(self.evaluations, f, indent=2)
            
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of human evaluations.
        
        Returns:
            Summary statistics
        """
        if not self.evaluations:
            return {
                "total_evaluated": 0,
                "success_rate": 0,
                "evaluations": [],
            }
            
        success_count = sum(1 for e in self.evaluations if e["success"])
        
        return {
            "total_evaluated": len(self.evaluations),
            "successful_tasks": success_count,
            "success_rate": success_count / len(self.evaluations),
            "evaluations": self.evaluations,
        }