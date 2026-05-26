"""Tree-sitter queries for all supported languages."""

from .python import QUERY as PYTHON_QUERY
from .javascript import QUERY as JAVASCRIPT_QUERY
from .typescript import QUERY as TYPESCRIPT_QUERY
from .rust import QUERY as RUST_QUERY
from .go import QUERY as GO_QUERY
from .c import QUERY as C_QUERY
from .cpp import QUERY as CPP_QUERY
from .c_sharp import QUERY as CSHARP_QUERY
from .java import QUERY as JAVA_QUERY
from .php import QUERY as PHP_QUERY
from .ruby import QUERY as RUBY_QUERY
from .swift import QUERY as SWIFT_QUERY
from .kotlin import QUERY as KOTLIN_QUERY


QUERIES = {
    'py': PYTHON_QUERY,
    'js': JAVASCRIPT_QUERY,
    'jsx': JAVASCRIPT_QUERY,
    'ts': TYPESCRIPT_QUERY,
    'tsx': TYPESCRIPT_QUERY,
    'rs': RUST_QUERY,
    'go': GO_QUERY,
    'c': C_QUERY,
    'h': C_QUERY,
    'cpp': CPP_QUERY,
    'hpp': CPP_QUERY,
    'cs': CSHARP_QUERY,
    'java': JAVA_QUERY,
    'php': PHP_QUERY,
    'rb': RUBY_QUERY,
    'swift': SWIFT_QUERY,
    'kt': KOTLIN_QUERY,
}

EXTENSION_TO_LANGUAGE = {
    'js': 'javascript',
    'jsx': 'javascript',
    'ts': 'typescript',
    'tsx': 'tsx',
    'py': 'python',
    'rs': 'rust',
    'go': 'go',
    'c': 'c',
    'h': 'c',
    'cpp': 'cpp',
    'hpp': 'cpp',
    'cs': 'c_sharp',
    'rb': 'ruby',
    'java': 'java',
    'php': 'php',
    'swift': 'swift',
    'kt': 'kotlin',
}

__all__ = ['QUERIES', 'EXTENSION_TO_LANGUAGE']
