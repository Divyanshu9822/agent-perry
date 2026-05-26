"""Kotlin tree-sitter query for extracting code definitions.

Captures:
- class declarations
- function declarations
- interface declarations
- object declarations
- property declarations
- enum declarations
- typealias declarations
"""

QUERY = """
(class_declaration
  name: (simple_identifier) @name.definition.class) @definition.class

(function_declaration
  name: (simple_identifier) @name.definition.function) @definition.function

(interface_declaration
  name: (simple_identifier) @name.definition.interface) @definition.interface

(object_declaration
  name: (simple_identifier) @name.definition.object) @definition.object

(property_declaration
  name: (simple_identifier) @name.definition.property) @definition.property

(enum_declaration
  name: (simple_identifier) @name.definition.enum) @definition.enum

(typealias_declaration
  name: (simple_identifier) @name.definition.typealias) @definition.typealias
"""
