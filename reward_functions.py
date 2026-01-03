"""
Reward functions for evaluating model completions against ground truth answers.

Based on the flexible-extract filter from GSM8K task configuration.
"""

import re
from typing import Union, List


def normalize_number(text: str) -> str:
    """
    Normalize a number string by removing common formatting characters.

    Args:
        text: String containing a number (may include $, commas, etc.)

    Returns:
        Normalized number string
    """
    # Remove dollar signs, commas, and trailing periods
    normalized = text.replace(",", "").replace("$", "").rstrip(".")
    return normalized


def extract_answer(completion: str, method: str = "flexible") -> Union[str, None]:
    """
    Extract the numerical answer from a model completion.

    Args:
        completion: The model's generated text
        method: Extraction method - "flexible" or "strict"
            - "flexible": Extract the last number found in the text
            - "strict": Extract answer following specific patterns like "The answer is X"

    Returns:
        Extracted answer as a string, or None if no answer found
    """
    if method == "strict":
        # Try to match "The answer is X" pattern
        patterns = [
            r"The answer is (\-?[0-9\.\,]+)\.",  # "The answer is 42."
            r"The final answer is ((\-?[$0-9.,]{2,})|(\-?[0-9]+))",  # "The final answer is 42"
            r"#### (\-?[0-9\.\,]+)",  # GSM8K format "#### 42"
        ]

        for pattern in patterns:
            match = re.search(pattern, completion)
            if match:
                # For patterns with groups, take the first captured group
                answer = match.group(1)
                return normalize_number(answer)

        return None

    elif method == "flexible":
        # Extract the last number found in the text (most robust method)
        # Pattern matches:
        # - Numbers with at least 2 chars including $ or decimals: -?[$0-9.,]{2,}
        # - OR single digit numbers: -?[0-9]+
        pattern = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"
        matches = re.findall(pattern, completion)

        if matches:
            # Take the last match (group_select: -1 in the YAML)
            last_match = matches[-1]
            # findall with groups returns tuples, get the non-empty group
            answer = last_match[0] if last_match[0] else last_match[1]
            return normalize_number(answer)

        return None

    else:
        raise ValueError(f"Unknown extraction method: {method}")


def reward(
    completions: Union[str, List[str]],
    answer: str,
    method: str = "flexible",
    normalize: bool = True,
) -> Union[float, List[float]]:
    """
    Calculate reward for completion(s) by comparing extracted answer(s) to ground truth.

    This function uses the flexible-extract approach from GSM8K:
    1. Extract numerical answer from completion using regex
    2. Normalize both extracted and ground truth answers
    3. Compare for exact match

    Args:
        completions: Single completion string or list of completion strings
        answer: Ground truth answer (string or number)
        method: Extraction method - "flexible" (recommended) or "strict"
        normalize: Whether to normalize numbers (remove $, commas, etc.)

    Returns:
        Single reward value (1.0 or 0.0) if completions is a string,
        or list of reward values if completions is a list

    Examples:
        >>> reward("The calculation gives us 42.", "42")
        1.0

        >>> reward("So the answer is $1,234.", "1234")
        1.0

        >>> reward([
        ...     "The answer is 42.",
        ...     "I think it's 43.",
        ...     "The result is 42"
        ... ], "42")
        [1.0, 0.0, 1.0]
    """
    # Handle single completion
    single_input = isinstance(completions, str)
    if single_input:
        completions = [completions]

    # Normalize ground truth answer
    if normalize:
        ground_truth = normalize_number(str(answer))
    else:
        ground_truth = str(answer)

    # Calculate rewards
    rewards = []
    for completion in completions:
        extracted = extract_answer(completion, method=method)

        if extracted is None:
            # No answer found in completion
            rewards.append(0.0)
        else:
            # Compare normalized answers
            rewards.append(1.0 if extracted == ground_truth else 0.0)

    # Return single value or list based on input
    return rewards[0] if single_input else rewards


# Convenience functions for specific use cases
def reward_strict(
    completions: Union[str, List[str]], answer: str
) -> Union[float, List[float]]:
    """
    Calculate reward using strict pattern matching (e.g., "The answer is X").
    Less robust but more precise for well-formatted outputs.
    """
    return reward(completions, answer, method="strict")


def reward_flexible(
    completions: Union[str, List[str]], answer: str
) -> Union[float, List[float]]:
    """
    Calculate reward using flexible extraction (last number in text).
    More robust, recommended for most use cases.
    """
    return reward(completions, answer, method="flexible")


if __name__ == "__main__":
    # Example usage and tests
    print("Testing reward function with GSM8K-style examples:\n")

    # Test 1: Basic extraction
    completion1 = "Let me calculate: 15 + 6 = 21. So there must have been 21 - 15 = 6 trees planted. The answer is 6."
    print(f"Completion: {completion1}")
    print(f"Ground truth: 6")
    print(f"Reward: {reward(completion1, '6')}\n")

    # Test 2: Number with formatting
    completion2 = "The total cost is $1,234.50"
    print(f"Completion: {completion2}")
    print(f"Ground truth: 1234.50")
    print(f"Reward: {reward(completion2, '1234.50')}\n")

    # Test 3: Wrong answer
    completion3 = "I think the answer is 42"
    print(f"Completion: {completion3}")
    print(f"Ground truth: 43")
    print(f"Reward: {reward(completion3, '43')}\n")

    # Test 4: Multiple completions
    completions = [
        "The answer is 42.",
        "I calculate 43 as the result.",
        "After working through it, I get 42.",
    ]
    print(f"Multiple completions with ground truth 42:")
    rewards_list = reward(completions, "42")
    if isinstance(rewards_list, list):
        for i, (comp, rew) in enumerate(zip(completions, rewards_list)):
            print(f"  {i + 1}. Reward: {rew} - {comp}")
