import re

RE_NUMBER = re.compile(
    r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)  # regex to extract a number, including fractions and scientific notation


def get_last_boxed(text: str) -> str | None:
    boxed_start_idx = text.rfind(r"\boxed")

    if boxed_start_idx == -1:
        return None

    current_idx = boxed_start_idx + len(r"\boxed")

    while current_idx < len(text) and text[current_idx].isspace():  # skip whitespace
        current_idx += 1

    if current_idx >= len(text) or text[current_idx] != "{":
        return None

    current_idx += 1  # skip the opening brace
    brace_depth = 1
    content_start_idx = current_idx

    while current_idx < len(text) and brace_depth > 0:
        char = text[current_idx]
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        current_idx += 1

    if brace_depth == 0:
        return text[content_start_idx : current_idx - 1]
    else:
        return None


def extract_final_answer(text: str | None, fallback="number_then_full") -> str:
    result = ""

    if text is None:
        return result

    boxed = get_last_boxed(text.strip())

    if boxed:
        result = boxed.strip().strip("$ ")

    elif fallback in ("number_then_full", "number_only"):
        # Fallback to extracting a number from the text
        numbers = RE_NUMBER.findall(text)
        if numbers:
            result = numbers[-1]
        elif fallback == "number_then_full":
            result = text.strip().strip("$ ")

    return result
