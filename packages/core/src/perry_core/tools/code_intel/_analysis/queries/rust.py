"""Rust tree-sitter query for extracting code definitions.

Captures:
- struct definitions
- function definitions
- method definitions (function items inside an impl/declaration list)
"""

QUERY = """
(struct_item
    name: (type_identifier) @name.definition.class) @definition.class

(declaration_list
    (function_item
        name: (identifier) @name.definition.method)) @definition.method

(function_item
    name: (identifier) @name.definition.function) @definition.function
"""
