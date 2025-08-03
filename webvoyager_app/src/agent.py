"""Core WebVoyager agent implementation."""
import base64
import asyncio
import re
from typing import Dict, Any, List
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, chain as chain_decorator
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from loguru import logger
from playwright.async_api import Page, async_playwright

from .types import AgentState, BBox, Prediction
from .tools import TOOLS
from ..prompts.system_prompts import WEBVOYAGER_PROMPT


class WebVoyagerAgent:
    """WebVoyager multimodal web navigation agent."""
    
    def __init__(
        self,
        model_name: str = "gpt-4.1-nano-2025-04-14",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        headless: bool = True,
        window_width: int = 1024,
        window_height: int = 768,
    ):
        """Initialize WebVoyager agent.
        
        Args:
            model_name: OpenAI model to use
            max_tokens: Maximum tokens for model output
            temperature: Model temperature
            headless: Whether to run browser in headless mode
            window_width: Browser window width
            window_height: Browser window height
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.headless = headless
        self.window_width = window_width
        self.window_height = window_height
        
        # Load mark page script
        mark_page_path = Path(__file__).parent.parent / "utils" / "mark_page.js"
        with open(mark_page_path) as f:
            self.mark_page_script = f.read()
            
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        # Build the agent graph
        self.graph = self._build_graph()
        
    async def mark_page(self, page: Page) -> Dict[str, Any]:
        """Mark page with bounding boxes and return screenshot + bbox data.
        
        Args:
            page: Playwright page object
            
        Returns:
            Dictionary with base64 image and bounding boxes
        """
        # Execute marking script
        await page.evaluate(self.mark_page_script)
        
        # Try to get bounding boxes with retries
        bboxes = []
        for _ in range(10):
            try:
                bboxes = await page.evaluate("markPage()")
                break
            except Exception:
                # Page may still be loading
                await asyncio.sleep(0.3)
                
        # Take screenshot
        screenshot = await page.screenshot()
        
        # Clean up marks
        await page.evaluate("unmarkPage()")
        
        return {
            "img": base64.b64encode(screenshot).decode(),
            "bboxes": bboxes,
        }
        
    async def annotate(self, state: AgentState) -> AgentState:
        """Annotate the current page with bounding boxes.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with screenshot and bboxes
        """
        marked_page = await self.mark_page(state["page"])
        return {**state, **marked_page}
        
    def format_descriptions(self, state: AgentState) -> AgentState:
        """Format bounding box descriptions for the prompt.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with bbox descriptions
        """
        labels = []
        for i, bbox in enumerate(state["bboxes"]):
            text = bbox.get("ariaLabel") or ""
            if not text.strip():
                text = bbox["text"]
            el_type = bbox.get("type")
            labels.append(f'{i} (<{el_type}/>): "{text}"')
            
        bbox_descriptions = "\nValid Bounding Boxes:\n" + "\n".join(labels)
        return {**state, "bbox_descriptions": bbox_descriptions}
        
    def parse_action(self, text: str) -> Prediction:
        """Parse LLM output to extract action and arguments.
        
        Args:
            text: LLM output text
            
        Returns:
            Prediction with action and args
        """
        action_prefix = "Action: "
        lines = text.strip().split("\n")
        
        # Find the action line
        action_line = None
        for line in reversed(lines):
            if line.startswith(action_prefix):
                action_line = line
                break
                
        if not action_line:
            return {"action": "retry", "args": [f"Could not parse LLM Output: {text}"]}
            
        action_str = action_line[len(action_prefix):]
        
        # Handle ANSWER action specially
        if action_str.startswith("ANSWER"):
            parts = action_str.split(";", 1)
            if len(parts) > 1:
                return {"action": "ANSWER", "args": [parts[1].strip()]}
            return {"action": "ANSWER", "args": ["No answer provided"]}
            
        # Parse other actions
        split_output = action_str.split(" ", 1)
        if len(split_output) == 1:
            action, action_input = split_output[0], None
        else:
            action, action_input = split_output
            
        action = action.strip()
        if action_input is not None:
            action_input = [
                inp.strip().strip("[]") for inp in action_input.strip().split(";")
            ]
            
        return {"action": action, "args": action_input}
        
    def create_prompt(self, state: AgentState) -> List[SystemMessage]:
        """Create prompt messages for the LLM.
        
        Args:
            state: Current agent state
            
        Returns:
            List of messages for the LLM
        """
        messages = [SystemMessage(content=WEBVOYAGER_PROMPT)]
        
        # Add scratchpad if exists
        if state.get("scratchpad"):
            messages.extend(state["scratchpad"])
            
        # Create the main message with image and task
        content = [
            {
                "type": "text",
                "text": f"Task: {state['input']}\n\n{state.get('bbox_descriptions', '')}"
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{state['img']}",
                    "detail": "high"
                }
            }
        ]
        
        messages.append(HumanMessage(content=content))
        
        return messages
        
    def update_scratchpad(self, state: AgentState) -> AgentState:
        """Update scratchpad with the latest observation.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with new scratchpad
        """
        old = state.get("scratchpad")
        if old:
            txt = old[0].content
            last_line = txt.rsplit("\n", 1)[-1]
            match = re.match(r"\d+", last_line)
            step = int(match.group()) + 1 if match else 1
        else:
            txt = "Previous action observations:\n"
            step = 1
            
        txt += f"\n{step}. {state['observation']}"
        
        return {**state, "scratchpad": [SystemMessage(content=txt)]}
        
    def select_tool(self, state: AgentState) -> str:
        """Route to the appropriate tool based on the prediction.
        
        Args:
            state: Current agent state
            
        Returns:
            Name of the next node to execute
        """
        action = state["prediction"]["action"]
        
        if action == "ANSWER":
            return END
        if action == "retry":
            return "agent"
            
        return action
        
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph.
        
        Returns:
            Compiled state graph
        """
        # Create graph
        graph_builder = StateGraph(AgentState)
        
        # Define the agent node
        agent = (
            RunnableLambda(self.annotate)
            | RunnablePassthrough.assign(
                prediction=RunnableLambda(self.format_descriptions)
                | RunnableLambda(self.create_prompt)
                | self.llm
                | StrOutputParser()
                | RunnableLambda(self.parse_action)
            )
        )
        
        # Add nodes
        graph_builder.add_node("agent", agent)
        graph_builder.add_edge(START, "agent")
        
        graph_builder.add_node("update_scratchpad", self.update_scratchpad)
        graph_builder.add_edge("update_scratchpad", "agent")
        
        # Add tool nodes
        for node_name, tool in TOOLS.items():
            graph_builder.add_node(
                node_name,
                RunnableLambda(tool) | (lambda obs: {"observation": obs})
            )
            graph_builder.add_edge(node_name, "update_scratchpad")
            
        # Add conditional routing
        graph_builder.add_conditional_edges("agent", self.select_tool)
        
        return graph_builder.compile()
        
    async def run(
        self,
        task: str,
        starting_url: str = "https://www.google.com",
        max_steps: int = 50,
    ) -> Dict[str, Any]:
        """Run the agent on a task.
        
        Args:
            task: Task description
            starting_url: URL to start from
            max_steps: Maximum number of steps
            
        Returns:
            Dictionary with results
        """
        # Initialize browser
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.headless)
            page = await browser.new_page(
                viewport={"width": self.window_width, "height": self.window_height}
            )
            
            # Navigate to starting URL
            await page.goto(starting_url)
            await asyncio.sleep(1)
            
            # Initialize state
            initial_state = {
                "page": page,
                "input": task,
                "scratchpad": [],
            }
            
            # Run the agent
            steps = []
            screenshots = []
            final_answer = None
            
            try:
                event_stream = self.graph.astream(
                    initial_state,
                    {"recursion_limit": max_steps}
                )
                
                async for event in event_stream:
                    if "agent" in event:
                        pred = event["agent"].get("prediction", {})
                        action = pred.get("action")
                        args = pred.get("args")
                        
                        # Record step
                        step_info = f"{action}: {args}"
                        steps.append(step_info)
                        
                        # Save screenshot
                        if "img" in event["agent"]:
                            screenshots.append(event["agent"]["img"])
                            
                        logger.info(f"Step {len(steps)}: {step_info}")
                        
                        # Check for answer
                        if action == "ANSWER":
                            final_answer = args[0] if args else None
                            break
                            
                result = {
                    "success": final_answer is not None,
                    "answer": final_answer,
                    "steps": steps,
                    "screenshots": screenshots,
                    "num_steps": len(steps),
                }
                
            except Exception as e:
                logger.error(f"Error during execution: {e}")
                result = {
                    "success": False,
                    "answer": None,
                    "steps": steps,
                    "screenshots": screenshots,
                    "error": str(e),
                    "num_steps": len(steps),
                }
                
            finally:
                await browser.close()
                
        return result