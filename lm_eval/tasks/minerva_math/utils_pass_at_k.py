import re
from collections import Counter
from typing import Dict, List, Optional

try:
    from math_verify import parse, verify
except ModuleNotFoundError:
    parse = None
    verify = None


def extract_answer_math500(response: str) -> str:
    """Extract answer from MATH500 response."""
    # Try to extract from \boxed{}
    boxed = last_boxed_only_string(response)
    if boxed:
        try:
            return remove_boxed(boxed)
        except (AssertionError, IndexError):
            pass

    # Try "Final Answer: The final answer is X"
    match = re.search(r"Final Answer: The final answer is(.*?)(?:\.|I hope)", response)
    if match:
        return match.group(1).strip()

    # Try <answer> tags
    match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    return response.strip()


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]
    left = "\\boxed{"
    assert s[: len(left)] == left
    assert s[-1] == "}"
    return s[len(left) : -1]


def process_results_pass_at_k(doc: dict, results: List[str]) -> Dict[str, int]:
    """
    Process results for pass@k evaluation on MATH500.

    Returns:
        - exact_match: 1 if first response is correct, 0 otherwise
        - pass_at_k: 1 if ANY of the k responses is correct, 0 otherwise
        - maj_at_k: 1 if majority vote is correct, 0 otherwise
        - math_verify: 1 if first response verifies correctly
        - math_verify_pass_at_k: 1 if ANY response verifies correctly
    """
    target = doc.get("answer", "")
    solution = doc.get("solution", "")

    correct_count = 0
    math_verify_count = 0
    extracted_answers = []

    for resp in results:
        answer = extract_answer_math500(resp)
        extracted_answers.append(answer)

        # Check exact match (simplified comparison)
        if answer.strip() == target.strip():
            correct_count += 1

        # Check with math_verify if available
        if verify is not None and parse is not None:
            try:
                # Extract from <answer> tags if present
                resp_for_parse = resp
                answer_match = re.search(r"<answer>(.*?)</answer>", resp, re.DOTALL)
                if answer_match:
                    resp_for_parse = answer_match.group(1).strip()

                if verify(gold=parse(solution), target=parse(resp_for_parse)):
                    math_verify_count += 1
            except Exception:
                pass

    # First response metrics
    first_correct = (
        1 if extracted_answers and extracted_answers[0].strip() == target.strip() else 0
    )
    first_math_verify = 0
    if verify is not None and parse is not None and results:
        try:
            resp_for_parse = results[0]
            answer_match = re.search(r"<answer>(.*?)</answer>", results[0], re.DOTALL)
            if answer_match:
                resp_for_parse = answer_match.group(1).strip()
            if verify(gold=parse(solution), target=parse(resp_for_parse)):
                first_math_verify = 1
        except Exception:
            pass

    # Pass@k: any correct
    pass_at_k = 1 if correct_count > 0 else 0
    math_verify_pass_at_k = 1 if math_verify_count > 0 else 0

    # Majority vote
    if extracted_answers:
        counts = Counter(extracted_answers)
        majority = counts.most_common(1)[0][0]
        maj_correct = 1 if majority.strip() == target.strip() else 0
    else:
        maj_correct = 0

    return {
        "exact_match": first_correct,
        "pass_at_k": pass_at_k,
        "maj_at_k": maj_correct,
        "math_verify": first_math_verify,
        "math_verify_pass_at_k": math_verify_pass_at_k,
    }
