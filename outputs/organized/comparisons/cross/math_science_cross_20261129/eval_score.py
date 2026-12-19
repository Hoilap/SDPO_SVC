"""Evaluate the two AIME years separately with the original MATH scorer."""

from verl.utils.reward_score.feedback import compute_score as original_score


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    source = "math" if data_source in ("aime24", "aime25") else data_source
    return original_score(source, solution_str, ground_truth, extra_info)
