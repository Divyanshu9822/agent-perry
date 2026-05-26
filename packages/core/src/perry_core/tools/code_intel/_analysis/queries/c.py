"""C tree-sitter query for extracting code definitions.

Captures:
- struct definitions
- union definitions
- function definitions
- type definitions (typedefs)
"""

QUERY = """
(struct_specifier name: (type_identifier) @name.definition.class body:(_)) @definition.class

(declaration type: (union_specifier name: (type_identifier) @name.definition.class)) @definition.class

(function_declarator declarator: (identifier) @name.definition.function) @definition.function

(type_definition declarator: (type_identifier) @name.definition.type) @definition.type
"""
