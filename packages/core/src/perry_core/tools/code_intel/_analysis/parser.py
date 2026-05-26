"""Extract code definitions from source files using tree-sitter."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

# tree-sitter-languages uses a deprecated tree-sitter API.
warnings.filterwarnings('ignore', category=FutureWarning, module='tree_sitter')

from tree_sitter import Language, Parser, Node
import tree_sitter_languages

from .queries import QUERIES, EXTENSION_TO_LANGUAGE
from .file_scanner import scan_directory, get_extension


def parse_source_code_for_definitions(
    dir_path: str,
    max_files: int = 50,
    ignored_patterns: Optional[List[str]] = None,
    no_ignore: bool = False,
) -> str:
    """Return a formatted listing of top-level definitions found under ``dir_path``."""
    dir_path = Path(dir_path).resolve()

    if not dir_path.exists() or not dir_path.is_dir():
        return "This directory does not exist or you do not have permission to access it."

    files_to_parse = scan_directory(
        dir_path, max_files, ignored_patterns, no_ignore=no_ignore,
    )

    if not files_to_parse:
        return "No source code files found in this directory."

    try:
        language_parsers = load_required_parsers(files_to_parse)
    except Exception as e:
        return f"Error loading language parsers: {str(e)}"

    result = ""
    for file_path in files_to_parse:
        definitions = parse_file(file_path, language_parsers)
        if definitions:
            relative_path = file_path.relative_to(dir_path)
            result += f"{relative_path}\n{definitions}\n"

    return result if result else "No source code definitions found."


def load_required_parsers(files: List[Path]) -> Dict[str, Tuple]:
    """Return ``{extension: (parser, query)}`` for each unique extension in ``files``."""
    extensions = {get_extension(f) for f in files}
    parsers = {}

    for ext in extensions:
        lang_name = EXTENSION_TO_LANGUAGE.get(ext)
        if not lang_name:
            continue

        try:
            parser = tree_sitter_languages.get_parser(lang_name)
            language = tree_sitter_languages.get_language(lang_name)

            query_string = QUERIES.get(ext)
            if not query_string:
                continue

            query = language.query(query_string)
            parsers[ext] = (parser, query)

        except Exception as e:
            print(f"Warning: Could not load parser for {lang_name}: {e}")
            continue

    return parsers


def parse_file(
    file_path: Path,
    language_parsers: Dict[str, Tuple]
) -> Optional[str]:
    """Parse ``file_path`` and return its formatted definitions, or None if none found."""
    ext = get_extension(file_path)
    parser_tuple = language_parsers.get(ext)

    if not parser_tuple:
        return None

    parser, query = parser_tuple

    try:
        with open(file_path, 'rb') as f:
            content = f.read()

        tree = parser.parse(content)
        if not tree or not tree.root_node:
            return None

        captures = query.captures(tree.root_node)
        captures.sort(key=lambda c: c[0].start_point[0])

        return format_captures(content, captures)

    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None


def format_captures(content: bytes, captures: List[Tuple[Node, str]]) -> Optional[str]:
    """Render name captures as a pipe-separated definition list, or None if empty."""
    lines = content.decode('utf-8').split('\n')
    output = ""
    last_line = -1

    for node, capture_name in captures:
        start_line = node.start_point[0]
        end_line = node.end_point[0]

        # Match both "name" and "name.definition.X" capture labels; skip references.
        if "name" not in capture_name:
            continue

        if last_line != -1 and start_line > last_line + 1:
            output += "|----\n"

        if start_line < len(lines):
            output += f"│{lines[start_line]}\n"

        last_line = end_line

    if output:
        return f"|----\n{output}|----\n"
    return None
