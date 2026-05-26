"""PHP tree-sitter query for extracting code definitions.

Captures:
- class declarations
- function definitions
- method declarations (captured under the function category)
"""

QUERY = """
(class_declaration
  name: (name) @name.definition.class) @definition.class

(function_definition
  name: (name) @name.definition.function) @definition.function

(method_declaration
  name: (name) @name.definition.function) @definition.function
"""
