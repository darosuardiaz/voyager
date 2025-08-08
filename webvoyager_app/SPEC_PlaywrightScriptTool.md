## ExecutePlaywrightScript tool — design and integration spec

### Overview
- **Goal**: Allow the agent to execute a multi-step browser flow (navigate, search, click, extract) as a single tool call by running a pre-recorded Playwright script.
- **Why**: Complex UI flows are easier to author, reuse, and maintain when recorded with Playwright Codegen and encapsulated behind one tool.

### User stories
- As a developer, I can record a browser flow with Playwright Codegen and save it as a Python async script.
- As the agent, I can call a single tool (ExecutePlaywrightScript) with a script name and optional arguments to run the flow against the current `page`.
- As an operator, I can inspect logs and clear error messages if a script fails to load or execute.

### Definitions
- **Tool name**: `ExecutePlaywrightScript`
- **Location for scripts**: `webvoyager_app/playwright_scripts/`
- **Script entrypoint**: `async def run(page: Page, *args) -> str | dict`
  - `page` is the current Playwright `Page` instance from the agent.
  - `*args` are optional positional arguments provided by the agent/tool call.
  - The return value is a short string or a small dict summarizing the outcome.

### Requirements
- Scripts are Python async and compatible with Playwright Python (`playwright.async_api`).
- The agent must be able to load a script module by file name (without reloading the app).
- Safety: scripts are loaded from a whitelisted directory only; script names are sanitized.
- Errors surface as clear tool observations and are logged.
- Works on macOS (Darwin) and Linux; no OS-specific assumptions.

### Public API (agent-visible)
- **Action name**: `ExecutePlaywrightScript`
- **Invocation (LLM/agent)**:
  - `action`: `ExecutePlaywrightScript`
  - `args`: `[script_name, arg1, arg2, ...]`
  - `element`: `null` (unused)
  - Example: `args = ["google_search", "site:example.com", "OpenAI"]`

### Integration points
- Add a new async tool in `webvoyager_app/src/tools.py`:
  - Signature: `async def execute_playwright_script(state: AgentState) -> str`
  - Reads the script name and additional args from `state["prediction"].args`.
  - Loads `webvoyager_app/playwright_scripts/<script_name>.py` with `importlib.util`.
  - Validates presence of `async def run(page, *args)` in the module.
  - Awaits `run(page, *args)` and returns a concise observation string (or serialized result).
  - On error, returns a string starting with `Error:` and logs via `loguru`.
- Register the tool in `TOOLS` dict in `webvoyager_app/src/tools.py`:
  - `"ExecutePlaywrightScript": execute_playwright_script`
- Update `webvoyager_app/src/types.py`:
  - Add `"ExecutePlaywrightScript"` to `ACTIONS`.
  - Update `Prediction.action` Literal to include `"ExecutePlaywrightScript"`.

### Recording workflow (Playwright Codegen)
You can record an initial flow and target Python async directly:

```bash
npx playwright codegen --target python-async https://example.com
```

Notes:
- Ensure Node.js is installed for `npx`, or use the Playwright Python CLI if available in your environment.
- After recording, refactor the generated code into a module with a single entrypoint:

```python
# webvoyager_app/playwright_scripts/google_search.py
from playwright.async_api import Page
import asyncio

async def run(page: Page, query: str = "OpenAI") -> str:
    await page.goto("https://www.google.com", wait_until="domcontentloaded")
    await page.fill("input[name=q]", query)
    await page.keyboard.press("Enter")
    await page.wait_for_selector("#search a[href]")
    # Click first result
    first = await page.query_selector("#search a[href]")
    if first:
        href = await first.get_attribute("href")
        await first.click()
        await page.wait_for_load_state("domcontentloaded")
        title = await page.title()
        return f"Opened {href} => {title}"
    return "No search results found"
```

### Directory and file structure
- `webvoyager_app/playwright_scripts/` (new)
  - Contains only trusted, version-controlled scripts
  - Filenames are alphanumeric with underscores, no extensions in tool calls
  - Example filenames: `google_search.py`, `news_nav.py`

### Tool behavior (detailed)
- Input parsing
  - If `args` is empty: return `"Failed to execute script: No script name provided."`
  - Script path is resolved as `webvoyager_app/playwright_scripts/<name>.py`
  - Reject names containing path separators or non `[A-Za-z0-9_]+`
- Module load
  - Use `importlib.util.spec_from_file_location` and `module_from_spec`
  - If load fails: return `"Error: Could not load script <name>"`
- Entrypoint validation
  - Require `hasattr(module, "run")`
  - If missing: return `"Error: Script <name> does not have a 'run' function."`
- Execution
  - `await module.run(page, *additional_args)`
  - Catch exceptions; return `"Error executing script <name>: <exc>"`
- Result
  - If result is dict, serialize to a short string (e.g., JSON dump or key summary)
  - Log `logger.info("Executed Playwright script '<name>'")`

### Prompt/tooling exposure
Add a concise tool description to the system prompt so the LLM learns when to use it, e.g.:

- **ExecutePlaywrightScript(script_name, [args...])**: Run a pre-recorded Playwright flow stored in `webvoyager_app/playwright_scripts/<script_name>.py`. The script must export `async def run(page, *args)` and return a brief result.

If prompts are centralized in `webvoyager_app/prompts/system_prompts.py`, append a short description in the tools section.

### Dependencies & setup
- Python package: `playwright` (already in `requirements.txt`)
- Ensure browsers are installed for Playwright once per environment:

```bash
python -m playwright install
```

### Example agent call
The agent would produce a prediction like:

```json
{
  "thought": "I should reuse a recorded Google search flow.",
  "action": "ExecutePlaywrightScript",
  "element": null,
  "args": ["google_search", "site:openai.com ChatGPT"]
}
```

### Error handling matrix
- No args → `Failed to execute script: No script name provided.`
- Script not found → `Error: Script not found at <path>`
- Import load failure → `Error: Could not load script <name>`
- Missing `run` → `Error: Script <name> does not have a 'run' function.`
- Runtime exception → `Error executing script <name>: <ExceptionMessage>`

All errors are logged at `warning` or `error` level (via `loguru`).

### Logging
- Start: `logger.info("Executing Playwright script '<name>' with args: <args>")`
- Success: `logger.info("Executed Playwright script '<name>'")`
- Failure: `logger.error("Error executing script <name>: <exc>")`

### Security considerations
- Only load from `webvoyager_app/playwright_scripts/`.
- Sanitize `script_name` to alphanumeric and underscore.
- Do not allow `..` or path separators.
- Scripts run with the same privileges as the agent; review before commit.

### Testing guidance
- Unit-style test: create a minimal script (e.g., navigate to a static page and return title) and assert tool output contains title.
- Integration: run `webvoyager_app/run_single_task.py` with a task that triggers `ExecutePlaywrightScript`.
- Negative cases: invalid script name, missing `run`, raising exception inside script.

### Future extensions
- Support returning rich artifacts (e.g., screenshots, extracted text blocks) via structured dict.
- Optional timeouts per script.
- Allow scripts to open new tabs or contexts when needed and return to the agent page.
- Shared helper library for common selectors/utilities across scripts.

### Acceptance criteria
- A recorded Playwright script placed under `webvoyager_app/playwright_scripts/` with an async `run(page, *args)` can be invoked by the agent using `ExecutePlaywrightScript` and returns a clear observation.
- Errors are surfaced with informative messages and logs.
- The tool is included in `TOOLS`, appears in `ACTIONS`, and is discoverable in the system prompt/tool list.

