"""Type definitions for WebVoyager agent."""
from typing import List, Optional, TypedDict, Literal
from langchain_core.messages import BaseMessage
from playwright.async_api import Page
from pydantic import BaseModel


ACTIONS = ["ANSWER", "Click", "Type", "Scroll", "Wait", "GoBack"]

class BBox(TypedDict):
    """Bounding box information for web elements."""
    x: float
    y: float
    text: str
    type: str
    ariaLabel: str


class Prediction(BaseModel):
    """Agent prediction output."""
    thought: str
    action: Literal["Click", "Type", "Scroll", "Wait", "GoBack", "ANSWER"]
    element: Optional[int]
    args: List[str]
    answer: Optional[str]


class AgentState(TypedDict):
    """State of the agent during execution."""
    page: Page                          # The Playwright web page for interaction
    input: str                          # User request
    img: str                            # b64 encoded screenshot of the current page
    bboxes: List[BBox]                  # Bounding boxes from browser annotation
    bbox_descriptions: Optional[str]    # Formatted bbox descriptions
    prediction: Prediction              # Agent's output
    observation: str                    # Most recent response from a tool
    scratchpad: List[BaseMessage]       # Intermediate steps
    
    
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