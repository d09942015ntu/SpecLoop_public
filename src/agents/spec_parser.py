"""Parser for RTL-to-Spec AI-generated functional specifications.

The prompt instructs the model to wrap its output with ``[SPEC_START]`` and
``[SPEC_END]`` delimiters, but some models fail to emit those exactly.  This
module provides a robust ``parse_spec`` function that tries several extraction
strategies in priority order so that specs can always be recovered from the
raw model response.

Extraction strategies (tried in order)
---------------------------------------
1. **Explicit delimiters** – extract between ``[SPEC_START]`` and
   ``[SPEC_END]`` (or the ``[/SPEC_END]`` variant some models produce).
2. **Fenced code block** – find the first `` ``` `` … `` ``` `` block whose
   content looks like a spec (contains ``**Summary:**`` and
   ``**Module Name:**``).  This is the pattern produced by models that wrap
   Stage 2 output inside a markdown code fence.
3. **Free-form ``**Summary:**`` section** – locate the first
   ``**Summary:**`` heading and take everything from that point onward,
   trimming at ``[SPEC_END]`` / ``[/SPEC_END]`` if present.  This handles
   responses where the model outputs the spec directly without any delimiters
   or fences.

A ``ValueError`` is raised if none of the strategies can locate a valid spec.
"""

import re

# Regex that matches a fenced code block (``` ... ```).
_CODE_BLOCK_RE = re.compile(r'```[^\n]*\n(.*?)```', re.DOTALL)

# Regex that matches the start of a **Summary:** section at the beginning of a
# line (allows optional leading whitespace).
_SUMMARY_RE = re.compile(r'(?m)^\s*\*\*Summary[:\*]')


def _is_valid_spec(text: str) -> bool:
    """Return True when *text* looks like a well-formed spec.

    A valid spec must contain ``**Summary:**`` plus at least one of:
    - ``**Module Name:**``  (single-module format)
    - both ``**Inputs:**`` and ``**Outputs:**``  (multi-module format)
    """
    text = text.strip()
    if not text:
        return False
    has_summary = bool(re.search(r'\*\*Summary:\*\*', text))
    if not has_summary:
        return False
    has_module_name = bool(re.search(r'\*\*Module Name:\*\*', text))
    has_io = (bool(re.search(r'\*\*Inputs:\*\*', text))
              and bool(re.search(r'\*\*Outputs:\*\*', text)))
    return has_module_name or has_io


def parse_spec(content: str) -> str:
    """Extract a functional specification from an AI-generated response.

    Parameters
    ----------
    content:
        The raw string returned by the language model.

    Returns
    -------
    str
        The extracted and stripped spec text.

    Raises
    ------
    ValueError
        When no valid spec can be located anywhere in *content*.
    """

    # ------------------------------------------------------------------
    # Strategy 1: [SPEC_START] … [SPEC_END] / [/SPEC_END] delimiters
    # ------------------------------------------------------------------
    if "[SPEC_START]" in content:
        after_start = content.split("[SPEC_START]", 1)[-1]
        for end_tag in ("[SPEC_END]", "[/SPEC_END]"):
            if end_tag in after_start:
                candidate = after_start.split(end_tag, 1)[0].strip()
                if _is_valid_spec(candidate):
                    return candidate
        # [SPEC_START] present but no matching end tag – take everything after it.
        candidate = after_start.strip()
        if _is_valid_spec(candidate):
            return candidate

    # ------------------------------------------------------------------
    # Strategy 2: fenced code block (``` … ```) containing **Summary:**
    # ------------------------------------------------------------------
    for match in _CODE_BLOCK_RE.finditer(content):
        candidate = match.group(1).strip()
        if _is_valid_spec(candidate):
            return candidate

    # ------------------------------------------------------------------
    # Strategy 3: free-form spec starting at a **Summary:** heading
    # ------------------------------------------------------------------
    summary_match = _SUMMARY_RE.search(content)
    if summary_match:
        candidate = content[summary_match.start():].strip()
        # Trim at end tags when present so Stage-3 text is excluded.
        for end_tag in ("[SPEC_END]", "[/SPEC_END]"):
            if end_tag in candidate:
                candidate = candidate.split(end_tag, 1)[0].strip()
                break
        if _is_valid_spec(candidate):
            return candidate

    raise ValueError(
        "Could not locate a functional specification in the AI message. "
        "Expected [SPEC_START]/[SPEC_END] delimiters, a fenced code block, "
        "or a **Summary:** section header."
    )