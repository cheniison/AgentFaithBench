import json
import re


def extract_json(text: str):
    if '```' in text:
        match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if match:
            text = match.group(1)

    first_brace = text.find('{')
    first_bracket = text.find('[')

    if first_brace == -1 and first_bracket == -1:
        return None

    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        start, open_c, close_c = first_brace, '{', '}'
    else:
        start, open_c, close_c = first_bracket, '[', ']'

    level = 0
    for i in range(start, len(text)):
        if text[i] == open_c:
            level += 1
        elif text[i] == close_c:
            level -= 1
        if level == 0:
            try:
                return json.loads(text[start:i + 1])
            except json.JSONDecodeError:
                continue
    return None


def llm_call_with_retry(client, prompt: str, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            return client.generate(prompt)
        except Exception as e:
            print(f"LLM call failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
    return ""
