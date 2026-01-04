import json
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field
from anthropic import Anthropic

# Strict Enum
class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

# Nested Models
class Task(BaseModel):
    id: int
    title: str
    description: Optional[str]
    priority: Priority

class ProjectPlan(BaseModel):
    project_name: str
    tags: List[str]
    tasks: List[Task]


prompt = f"""
Create a project plan for building a URL shortener service. Include at least 3 tasks.

Your entire response MUST be a single, valid JSON object.
DO NOT include any text before or after the JSON, and DO NOT wrap it in markdown code blocks (json or ```) or comments.

JSON Schema:
{json.dumps(ProjectPlan.model_json_schema(), indent=2)}
"""


def main():
    client = Anthropic()

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    json_response = response.content[0].text
    print('Raw JSON Output:')
    print(json_response)

    try:
        # Use Pydantic to validate JSON response against schema
        project_data = ProjectPlan.model_validate_json(json_response)
        
        # Use Structured Data. Thanks Pydantic.
        print(f"Project: {project_data.project_name}")
        print(f"Tags: {project_data.tags}")
        print("-" * 30)

        for task in project_data.tasks:
            print(f"(Priority: {task.priority.value}) : {task.title}  : {task.description}")
            
    except Exception as e:
        print(f"Validation Error: {e}")



if __name__ == "__main__":
    main()