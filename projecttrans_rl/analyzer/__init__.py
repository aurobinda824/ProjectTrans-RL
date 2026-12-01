"""Deterministic, static source-repository analysis.

Stage 1: repository scanner. Stage 2: per-module static AST extraction.
Symbol tables, import resolution and graphs arrive in Stages 3-4.
"""

from .ast_extractor import PARSER_PYTHON_VERSION, extract_module
from .ast_models import (
    AST_SCHEMA_VERSION,
    AssignmentInfo,
    AttributeInfo,
    AttributeReceiver,
    CallInfo,
    ClassInfo,
    ClassKind,
    ConstructNote,
    ExtractionStatus,
    FunctionInfo,
    FunctionKind,
    ImportInfo,
    MethodKind,
    ModuleAST,
    Parameter,
    ParameterKind,
    RaiseInfo,
    RepositoryAST,
    ReturnInfo,
    SourceSpan,
)
from .extraction import extract_file, extract_repository

from .models import (
    SCAN_SCHEMA_VERSION,
    FileKind,
    FileRecord,
    ModuleCandidate,
    PackageKind,
    PackageRecord,
    ScanResult,
    SkippedEntry,
    SkipReason,
)
from .scanner import ScanError, scan_repository

__all__ = [
    "AST_SCHEMA_VERSION",
    "PARSER_PYTHON_VERSION",
    "AssignmentInfo",
    "AttributeInfo",
    "AttributeReceiver",
    "CallInfo",
    "ClassInfo",
    "ClassKind",
    "ConstructNote",
    "ExtractionStatus",
    "FunctionInfo",
    "FunctionKind",
    "ImportInfo",
    "MethodKind",
    "ModuleAST",
    "Parameter",
    "ParameterKind",
    "RaiseInfo",
    "RepositoryAST",
    "ReturnInfo",
    "SourceSpan",
    "extract_file",
    "extract_module",
    "extract_repository",
    "SCAN_SCHEMA_VERSION",
    "FileKind",
    "FileRecord",
    "ModuleCandidate",
    "PackageKind",
    "PackageRecord",
    "ScanError",
    "ScanResult",
    "SkipReason",
    "SkippedEntry",
    "scan_repository",
]
