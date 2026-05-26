"""Java tree-sitter query for extracting code definitions.

Captures:
- class declarations
- interface declarations
- method declarations
"""

QUERY = """
(class_declaration
  name: (identifier) @name.definition.class) @definition.class

(method_declaration
  name: (identifier) @name.definition.method) @definition.method

(interface_declaration
  name: (identifier) @name.definition.interface) @definition.interface
"""
