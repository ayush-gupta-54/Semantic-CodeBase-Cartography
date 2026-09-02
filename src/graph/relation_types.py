"""The relation vocabulary used across the graph. Extend this as the project grows
(e.g. add 'references', 'implements', 'uses') - keep it small while the pipeline is new."""

RELATIONS = [
    "imports",
    "calls",
    "contains",
    "inherits",
]
