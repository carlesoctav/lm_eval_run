import re
from collections import Counter
from typing import Dict, List


def extract_answer(response: str) -> str:
    """Extract numerical answer from response."""
    # Try strict match first (#### pattern)
    match = re.search(r"#### (\-?[0-9\.\,]+)", response)
    if match:
        return match.group(1).replace(",", "").strip()

    # Flexible extract - get last number
    matches = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", response)
    if matches:
        # Get the last match
        last_match = matches[-1]
        # Return whichever group matched
        answer = last_match[0] if last_match[0] else last_match[1]
        # Clean up
        answer = answer.replace(",", "").replace("$", "").strip()
        return answer

    return ""


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    answer = answer.replace(",", "").replace("$", "").strip()
    # Remove trailing period
    if answer.endswith("."):
        answer = answer[:-1]
    # Try to convert to float for comparison
    try:
        return str(float(answer))
    except ValueError:
        return answer


def process_results_pass_at_k(doc: dict, results: List[str]) -> Dict[str, int]:
    """
    Process results for pass@k evaluation.

    Returns:
        - exact_match: 1 if first response is correct, 0 otherwise
        - pass_at_k: 1 if ANY of the k responses is correct, 0 otherwise
        - maj_at_k: 1 if majority vote is correct, 0 otherwise
    """
    # Get target answer
    target = doc.get("answer", "")
    # Extract the number after ####
    target_match = re.search(r"#### (\-?[0-9\.\,]+)", target)
    if target_match:
        target = target_match.group(1)
    target = normalize_answer(target)

    # Process all responses
    extracted_answers = []
    correct_count = 0

    for resp in results:
        answer = extract_answer(resp)
        normalized = normalize_answer(answer)
        extracted_answers.append(normalized)
        if normalized == target:
            correct_count += 1

    # First response accuracy
    first_correct = 1 if extracted_answers and extracted_answers[0] == target else 0

    # Pass@k: any correct
    pass_at_k = 1 if correct_count > 0 else 0

    # Majority vote
    if extracted_answers:
        counts = Counter(extracted_answers)
        majority = counts.most_common(1)[0][0]
        maj_correct = 1 if majority == target else 0
    else:
        maj_correct = 0

    return {
        "exact_match": first_correct,
        "pass_at_k": pass_at_k,
        "maj_at_k": maj_correct,
    }
