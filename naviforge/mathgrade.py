"""MATH answer grading (stdlib only), adapted from the public MATH normalisation rules.
Compares normalised answer strings; falls back to numeric comparison for plain numbers.
"""
import re

def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if len(p) >= 2 and p[0] != "{":
            a, b, rest = p[0], p[1], p[2:]
            if b != "{":
                out += "{" + a + "}{" + b + "}" + rest
            else:
                out += "{" + a + "}" + b + rest
        else:
            out += p
    return out

def _fix_sqrt(s):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)

def _fix_a_slash_b(s):
    if len(s.split("/")) != 2:
        return s
    a, b = s.split("/")
    try:
        ia, ib = int(a), int(b)
        if s == f"{ia}/{ib}":
            return "\\frac{" + str(ia) + "}{" + str(ib) + "}"
    except ValueError:
        pass
    return s

def strip_boxed(s):
    """Contents of the last \boxed{...} in s, or None if there is none."""
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return s[i + len("\\boxed"):].strip()
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
        k += 1
    return s[j + 1:]

def extract_math_answer(text):
    """The MATH answer extracted from a model response."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    b = strip_boxed(t)
    if b is not None:
        return b
    m = re.findall(r"(?:final answer|answer)\s*(?:is)?\s*[:=]\s*(.+)", t, re.I)
    if m:
        return m[-1].strip().rstrip(".")
    return t.strip().splitlines()[-1] if t.strip() else ""

def normalize(s):
    """Normalise a MATH answer string (spacing, fractions, units)."""
    if s is None:
        return None
    s = s.strip()
    s = s.replace("\n", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", " ")
    s = s.replace("\\\\", "\\")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{([^{}]*)\}", r"\1", s)
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if s.endswith("."):
        s = s[:-1]
    s = s.replace(" ", "")
    # drop "x = " prefixes
    s = re.sub(r"^[a-zA-Z]=", "", s) if re.match(r"^[a-zA-Z]=[^=]", s) else s
    s = _fix_sqrt(s)
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    s = s.replace("\\(", "").replace("\\)", "")
    return s

def _num(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None

def equal(pred, gold):
    """Whether a predicted MATH answer matches the gold answer."""
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True
    pn, gn = _num(p), _num(g)
    if pn is not None and gn is not None:
        return abs(pn - gn) <= 1e-6 * max(1.0, abs(gn))
    return False

def grade(gold, text):
    """Grade a model response against a MATH gold answer."""
    return equal(extract_math_answer(text), gold)
