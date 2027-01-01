"""Which splits of a dataset meet a quality policy? Decided from stored measurements, without reading the dataset."""

from ._version import __version__
from .decide import Decision, DecisionError, Reason, SplitVerdict, decide
from .policy import Policy, Protect, Rule, load_policy, parse_policy
from .records import Count, Expected, InputError, Measurement, Source, Status, read_population, read_records, to_line
from .store import Comparison, compare, read_decision, write_text

__all__ = [
    "Comparison", "Count", "Decision", "DecisionError", "Expected", "InputError", "Measurement", "Policy", "Protect", "Reason", "Rule", "Source",
    "SplitVerdict", "Status", "__version__", "compare", "decide", "load_policy", "parse_policy", "read_decision", "read_population", "read_records", "to_line",
    "write_text",
]
