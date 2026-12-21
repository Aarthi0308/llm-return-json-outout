
import os
import json
from enum import Enum

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. Define allowed priority values
class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# 2. Define the JSON schema using Pydantic
class TaskResponse(BaseModel):
    title: str = Field(min_length=3)
    description: str = Field(min_length=5)
    priority: Priority
    estimated_minutes: int = Field(gt=0, le=480)
    steps: list[str] = Field(min_length=1)


# 3. Ask the model to generate JSON
def generate_json(user_request, previous_error=None, previous_output=None):

    schema = json.dumps(TaskResponse.model_json_schema(), indent=2)

    prompt = f"""
    Return a JSON object matching this schema exactly.

    Schema:
    {schema}

    User request:
    {user_request}
    """

    if previous_error:
        prompt += f"""

        Your previous response was invalid.

        Previous output:
        {previous_output}

        Validation errors:
        {previous_error}

        Correct the errors and return valid JSON only.
        Do not include explanations or markdown.
        """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You generate accurate JSON data only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    return response.choices[0].message.content


# 4. Validate and retry if necessary
def get_validated_data(user_request, max_retries=2):

    previous_error = None
    previous_output = None

    for attempt in range(max_retries + 1):

        try:
            print(f"Attempt {attempt + 1}")

            output = generate_json(
                user_request,
                previous_error,
                previous_output
            )

            # Validate JSON and Python data types
            validated_data = TaskResponse.model_validate_json(output)

            print("Valid JSON received!")
            return validated_data

        except (ValidationError, ValueError, TypeError) as error:

            previous_error = str(error)
            previous_output = output if "output" in locals() else None

            print("Validation failed:", previous_error)

    # Never return invalid data
    raise RuntimeError(
        f"Could not generate valid JSON after {max_retries + 1} attempts."
    )


# 5. Run the program
if __name__ == "__main__":

    request = "Create a beginner-friendly Python learning task."

    try:
        result = get_validated_data(request)

        print("\nFinal validated data:")
        print(result.model_dump_json(indent=2))

        print("\nTyped Python object:")
        print(result)

    except RuntimeError as error:
        print("Failed:", error)
