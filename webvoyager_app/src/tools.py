"""Browser interaction tools for WebVoyager agent."""
import asyncio
import platform
from typing import Dict, Callable
from loguru import logger

from .types import AgentState


async def click(state: AgentState) -> str:
    """Click on an element identified by its numerical label.
    
    Args:
        state: Current agent state containing page and prediction
        
    Returns:
        Observation string describing the action result
    """
    page = state["page"]
    click_args = state["prediction"]["args"]
    
    if click_args is None or len(click_args) != 1:
        return f"Failed to click bounding box labeled as number {click_args}"
    
    bbox_id = click_args[0]
    try:
        bbox_id = int(bbox_id)
    except ValueError:
        return f"Error: Invalid bbox id: {bbox_id}"
    
    try:
        bbox = state["bboxes"][bbox_id]
    except IndexError:
        return f"Error: No bbox for id: {bbox_id}"
    
    x, y = bbox["x"], bbox["y"]
    await page.mouse.click(x, y)
    logger.info(f"Clicked element {bbox_id} at ({x}, {y})")
    
    # Wait for any navigation or dynamic content
    await asyncio.sleep(0.5)
    
    return f"Clicked {bbox_id}"


async def type_text(state: AgentState) -> str:
    """Type text into an element and submit.
    
    Args:
        state: Current agent state
        
    Returns:
        Observation string
    """
    page = state["page"]
    type_args = state["prediction"]["args"]
    
    if type_args is None or len(type_args) != 2:
        return f"Failed to type in element from bounding box labeled as number {type_args}"
    
    bbox_id = type_args[0]
    try:
        bbox_id = int(bbox_id)
    except ValueError:
        return f"Error: Invalid bbox id: {bbox_id}"
        
    try:
        bbox = state["bboxes"][bbox_id]
    except IndexError:
        return f"Error: No bbox for id: {bbox_id}"
    
    x, y = bbox["x"], bbox["y"]
    text_content = type_args[1]
    
    # Click to focus
    await page.mouse.click(x, y)
    
    # Clear existing content
    select_all = "Meta+A" if platform.system() == "Darwin" else "Control+A"
    await page.keyboard.press(select_all)
    await page.keyboard.press("Backspace")
    
    # Type new content
    await page.keyboard.type(text_content)
    await page.keyboard.press("Enter")

    # Wait for navigation to complete
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception as e:
        logger.warning(f"Navigation after typing failed: {e}")
    
    await asyncio.sleep(2)
    
    logger.info(f"Typed '{text_content}' in element {bbox_id}")
    
    return f"Typed {text_content} and submitted"


async def scroll(state: AgentState) -> str:
    """Scroll the page or a specific element.
    
    Args:
        state: Current agent state
        
    Returns:
        Observation string
    """
    page = state["page"]
    scroll_args = state["prediction"]["args"]
    
    if scroll_args is None or len(scroll_args) != 2:
        return "Failed to scroll due to incorrect arguments."
    
    target, direction = scroll_args
    
    if target.upper() == "WINDOW":
        # Scroll the entire window
        scroll_amount = 500
        scroll_direction = -scroll_amount if direction.lower() == "up" else scroll_amount
        await page.evaluate(f"window.scrollBy(0, {scroll_direction})")
        logger.info(f"Scrolled window {direction}")
    else:
        # Scroll within a specific element
        scroll_amount = 200
        try:
            target_id = int(target)
            bbox = state["bboxes"][target_id]
        except (ValueError, IndexError):
            return f"Error: Invalid scroll target: {target}"
            
        x, y = bbox["x"], bbox["y"]
        scroll_direction = -scroll_amount if direction.lower() == "up" else scroll_amount
        
        await page.mouse.move(x, y)
        await page.mouse.wheel(0, scroll_direction)
        logger.info(f"Scrolled element {target_id} {direction}")
    
    await asyncio.sleep(0.3)
    
    return f"Scrolled {direction} in {'window' if target.upper() == 'WINDOW' else 'element'}"


async def wait(state: AgentState) -> str:
    """Wait for a specified time.
    
    Args:
        state: Current agent state
        
    Returns:
        Observation string
    """
    sleep_time = 3  # Default wait time
    wait_args = state["prediction"].get("args")
    
    if wait_args and len(wait_args) > 0:
        try:
            sleep_time = int(wait_args[0])
        except ValueError:
            pass
    
    await asyncio.sleep(sleep_time)
    logger.info(f"Waited for {sleep_time} seconds")
    
    return f"Waited for {sleep_time}s."


async def go_back(state: AgentState) -> str:
    """Navigate back to the previous page.
    
    Args:
        state: Current agent state
        
    Returns:
        Observation string
    """
    page = state["page"]
    await page.go_back()
    await asyncio.sleep(1)  # Wait for page to load
    
    logger.info(f"Navigated back to {page.url}")
    
    return f"Navigated back a page to {page.url}."


# async def to_google(state: AgentState) -> str:
#     """Navigate to Google search.
    
#     Args:
#         state: Current agent state
        
#     Returns:
#         Observation string
#     """
#     page = state["page"]
#     await page.goto("https://www.google.com/")
#     await asyncio.sleep(1)  # Wait for page to load
    
#     logger.info("Navigated to Google")
    
#     return "Navigated to google.com."


# Tool registry
TOOLS: Dict[str, Callable] = {
    "Click": click,
    "Type": type_text,
    "Scroll": scroll,
    "Wait": wait,
    "GoBack": go_back,
    # "Google": to_google,
}