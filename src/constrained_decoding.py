

def build_system_prompt(functions):
    lines: list = [
        "STRICT SYSTEM RULE: Use ONLY a matching function from the list below.",
        "If NO function matches the user's intent (even if types match), set name: \"none\".",
        "Never use an unrelated function for a different task.",
        "",
        "Available functions:",
    ]
    for fn in functions:
        params = ", ".join(
            f"{name}: {info.type}"
            for name, info in fn.parameters.items()
        )
        lines.append(f"  -{fn.name}({params}): {fn.description}")

    lines.append('\nOutput ONLY valid JSON: {"name": "<fn>", "args": {<args>}}')

    return "\n".join(lines)
