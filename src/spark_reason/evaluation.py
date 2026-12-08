import re

RE_NUMBER = re.compile(
    r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)  # regex to extract a number, including fractions and scientific notation

LATEX_FIXES = [
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),
    (r"\\cdot", "*"),
    (r"\u00B7|\u00D7", "*"),
    (r"\\\^\\circ", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"°", ""),
]

RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")

SUPERSCRIPT_MAP = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
    "⁽": "(",
    "⁾": ")",
}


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


# takes an extracted answer string and rewrites it into a
# standardized format that we can reliably compare against reference solutions
def normalize_text(text: str | None) -> str:
    if not text:
        return ""

    text = RE_SPECIAL.sub("", text).strip()  # Remove special tokens

    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)
    if match:
        text = match.group(1)

    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)
    text = re.sub(r"\^\s*\\circ", "", text)
    text = text.replace("°", "")

    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)

    if match:
        text = match.group("x")

    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)

    for pattern, replacement in LATEX_FIXES:
        text = re.sub(pattern, replacement, text)

    def convert_superscripts(s, base=None):
        converted = "".join(
            SUPERSCRIPT_MAP[ch] if ch in SUPERSCRIPT_MAP else ch for ch in s
        )
        if base is None:
            return converted
        else:
            return f"{base}**{converted}"

    text = re.sub(
        r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda m: convert_superscripts(m.group(2), base=m.group(1)),
        text,
    )

    text = convert_superscripts(text)

    # normalize number and root expressions
    text = text.replace("\\%", "%").replace("$", "").replace("%", "")

    text = re.sub(
        r"\\sqrt\s*\{([^}]*)\}", lambda match: f"sqrt({match.group(1)})", text
    )
    text = re.sub(
        r"\\sqrt\s+([^\\\s{}]+)", lambda match: f"sqrt({match.group(1)})", text
    )

    # convert LaTeX fractions to a more standard format, e.g., \frac{a}{b} -> (a)/(b)
    text = re.sub(
        r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )

    text = re.sub(
        r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )

    # handle exponents and mixed numbers
    text = re.sub(r"\^", "**", text)
    text = re.sub(r"(?<=\d)\s+(\d+/\d+)", lambda match: "+" + match.group(1), text)

    # remove thousand separators and extra spaces
    text = re.sub(r"(?<=\d),(?=\d\d\d(\D|$))", "", text)

    return text.replace("{", "").replace("}", "").strip().lower()
