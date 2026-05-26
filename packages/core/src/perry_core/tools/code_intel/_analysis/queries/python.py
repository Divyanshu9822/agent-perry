"""Python tree-sitter query for extracting code definitions.

Captures:
- class definitions
- function definitions (covers both module-level functions and methods)
"""

QUERY = """
(class_definition
  name: (identifier) @name.definition.class) @definition.class

(function_definition
  name: (identifier) @name.definition.function) @definition.function
"""
