import json
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict
from openai import OpenAI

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
    client = OpenAI()

    # Use beta.chat.completions.parse() for automatic Pydantic parsing
    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": "Create a project plan for building a URL shortener service. Include at least 3 tasks."
            }
        ],
        response_format=ProjectPlan,
    )

    # Automatically parsed and validated Pydantic model
    project_data = response.choices[0].message.parsed

    # Use Structured Data. Thanks Pydantic.
    print("-" * 30)
    print(f"Project: {project_data.project_name}")
    print(f"Tags: {project_data.tags}")
    print("-" * 30)

    for task in project_data.tasks:
        print(f"(Priority: {task.priority.value}) : {task.title}  : {task.description}")



if __name__ == "__main__":
    main()