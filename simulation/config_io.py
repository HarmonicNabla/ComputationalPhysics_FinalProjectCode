"""Simple configuration parser for plain-text key = value input files."""


def parse_value(raw_text):
    """Convert a string value from config.txt into bool, int, float, or str."""
    text = raw_text.strip()
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False

    try:
        return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        return text


def load_config(filepath="config.txt"):
    """Read key = value pairs from a text file into a plain dictionary.

    Blank lines and comments starting with '#' are skipped.
    """
    config = {}
    with open(filepath, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            # Remove inline comments and surrounding whitespace.
            clean_line = line.split("#", 1)[0].strip()
            if not clean_line:
                continue

            if "=" not in clean_line:
                raise ValueError(
                    f"Config syntax error on line {line_number} of {filepath}: '{line.strip()}'"
                )

            key, value = clean_line.split("=", 1)
            config[key.strip()] = parse_value(value)

    return config
