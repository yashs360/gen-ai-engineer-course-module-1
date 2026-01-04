import json
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict
from anthropic import Anthropic

# Needed for:
# output_format.schema: For 'object' type,
# 'additionalProperties' must be explicitly set to false
class StrictBaseModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

# Strict Enum
class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

# Nested Models
class Task(StrictBaseModel):
    id: int
    title: str
    description: Optional[str]
    priority: Priority

class ProjectPlan(StrictBaseModel):
    project_name: str
    tags: List[str]
    tasks: List[Task]


def main():
    client = Anthropic()

    try:
        # Use client.beta.messages.parse() for automatic Pydantic validation
        response = client.beta.messages.parse(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            # Needed to enable Beta features. Hope it becomes mainstream soon.
            betas=["structured-outputs-2025-11-13"],
            messages=[
                {
                    "role": "user",
                    "content": "Create a project plan for building a URL shortener service. Include at least 3 tasks."
                }
            ],
            # Pass Pydantic model directly when using .parse()
            output_format=ProjectPlan,
        )

        # Use automatically parsed and validated Pydantic model
        project_data = response.parsed_output

        # Use Structured Data. Thanks Pydantic!
        print("-" * 30)
        print(f"Project: {project_data.project_name}")
        print(f"Tags: {project_data.tags}")
        print("-" * 30)

        for task in project_data.tasks:
            print(f"(Priority: {task.priority.value}) : {task.title}  : {task.description}")
                    
    except Exception as e:
        print(f"Validation Error: {e}")


if __name__ == "__main__":
    main()