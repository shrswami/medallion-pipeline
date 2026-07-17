import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


TRACES_DIR = Path("data/traces")
TRACES_DIR.mkdir(parents=True, exist_ok=True)


class AgentTrace:
    def __init__(self, agent_name: str, run_id: str):
        self.agent_name = agent_name
        self.run_id = run_id
        self.started_at = time.time()
        self.trace = {
            "agent": agent_name,
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "input": {},
            "plan": None,
            "tool_calls": [],
            "reasoning_steps": [],
            "output": {},
            "duration_seconds": None,
            "status": "pending",
        }

    def set_input(self, **kwargs):
        self.trace["input"].update(kwargs)
        return self

    def set_plan(self, plan_str: str):
        self.trace["plan"] = plan_str
        return self

    def set_output(self, **kwargs):
        self.trace["output"].update(kwargs)
        return self

    def extract_from_messages(self, messages):
        for message in messages:
            if isinstance(message, HumanMessage):
                self.trace["reasoning_steps"].append(
                    {"type": "task_input", "content": message.content}
                )
            elif isinstance(message, AIMessage):
                tool_calls = []
                if getattr(message, "tool_calls", None):
                    tool_calls = [
                        {
                            "name": tool_call.get("name"),
                            "args": tool_call.get("args", {}),
                        }
                        for tool_call in message.tool_calls
                    ]
                self.trace["tool_calls"] = tool_calls

                content = message.content
                if isinstance(content, list):
                    text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
                    content = " ".join([part for part in text_parts if part])
                if content:
                    self.trace["reasoning_steps"].append(
                        {"type": "ai_reasoning", "content": content}
                    )
                    if self.trace["plan"] is None:
                        self.trace["plan"] = str(content)
            elif isinstance(message, ToolMessage):
                self.trace["reasoning_steps"].append(
                    {"type": "tool_result", "content": message.content}
                )
        return self

    def complete(self, status: str = "success"):
        self.trace["duration_seconds"] = round(time.time() - self.started_at, 4)
        self.trace["status"] = status
        trace_path = TRACES_DIR / f"trace_{self.agent_name}_{self.run_id[:8]}.json"
        with trace_path.open("w", encoding="utf-8") as file:
            json.dump(self.trace, file, indent=2)
        print(f"Trace saved: {trace_path} | status={status}")
        return self

    def fail(self, error):
        self.trace["error"] = str(error)
        return self.complete(status="failed")
