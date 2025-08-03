"""Type definitions for WebVoyager agent."""
from typing import List, Optional, TypedDict, Any
from langchain_core.messages import BaseMessage
from playwright.async_api import Page


class BBox(TypedDict):
    """Bounding box information for web elements."""
    x: float
    y: float
    text: str
    type: str
    ariaLabel: str


class Prediction(TypedDict):
    """Agent prediction output."""
    action: str
    args: Optional[List[str]]


class AgentState(TypedDict):
    """State of the agent during execution."""
    page: Page  # The Playwright web page for interaction
    input: str  # User request
    img: str  # b64 encoded screenshot
    bboxes: List[BBox]  # Bounding boxes from browser annotation
    prediction: Prediction  # Agent's output
    scratchpad: List[BaseMessage]  # Intermediate steps
    observation: str  # Most recent response from a tool
    bbox_descriptions: Optional[str]  # Formatted bbox descriptions
    
    
class WebTask(TypedDict):
    """Web task definition."""
    task_id: str
    task: str
    website: str
    reference_answer: Optional[str]
    
    
class TaskResult(TypedDict):
    """Result of task execution."""
    task_id: str
    success: bool
    answer: Optional[str]
    steps: List[str]
    screenshots: List[str]
    error: Optional[str]
    execution_time: float