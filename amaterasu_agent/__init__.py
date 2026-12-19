"""AMATERASU Agent Layer: Lazy-loaded (PEP 562) MCP Hub, Code Sandbox, System 1 Router, Resident, Temporal KG, Multi-Device Sandbox & Harness."""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "EffortEscalator": ("autonomy", "EffortEscalator"),
    "ToolWatchdog": ("autonomy", "ToolWatchdog"),
    "diff_line_count": ("autonomy", "diff_line_count"),
    "is_test_weakening": ("autonomy", "is_test_weakening"),
    "make_approval_middleware": ("autonomy", "make_approval_middleware"),
    "BgJobManager": ("bg_jobs", "BgJobManager"),
    "classify_command_resource": ("bg_jobs", "classify_command_resource"),
    "compile_3layer_messages": ("bg_jobs", "compile_3layer_messages"),
    "fast_search_files": ("bg_jobs", "fast_search_files"),
    "trigger_prewarm_async": ("bg_jobs", "trigger_prewarm_async"),
    "FlightRecorder": ("code_intel", "FlightRecorder"),
    "DesktopController": ("desktop_ctl", "DesktopController"),
    "encode_png_rgb": ("desktop_ctl", "encode_png_rgb"),
    "TaskQueueManager": ("automations", "TaskQueueManager"),
    "AutomationScheduler": ("automations", "AutomationScheduler"),
    "post_edit_diagnostics": ("code_intel", "post_edit_diagnostics"),
    "read_outline": ("code_intel", "read_outline"),
    "SessionEventStore": ("event_log", "SessionEventStore"),
    "PluginContext": ("kernel", "PluginContext"),
    "PluginKernel": ("kernel", "PluginKernel"),
    "HarnessProfileManager": ("plugin_bus", "HarnessProfileManager"),
    "PluginBus": ("plugin_bus", "PluginBus"),
    "ToolContract": ("plugin_bus", "ToolContract"),
    "run_ptc_script": ("ptc", "run_ptc_script"),
    "CodeSandbox": ("code_sandbox", "CodeSandbox"),
    "extract_python_blocks": ("code_sandbox", "extract_python_blocks"),
    "select_best_of_k": ("code_sandbox", "select_best_of_k"),
    "validate_code": ("code_sandbox", "validate_code"),
    "WebEngine": ("web_engine", "WebEngine"),
    "check_tainted_command": ("web_engine", "check_tainted_command"),
    "is_safe_url": ("web_engine", "is_safe_url"),
    "wrap_untrusted": ("web_engine", "wrap_untrusted"),
    "CodingHarness": ("harness", "CodingHarness"),
    "LayaSystemOne": ("laya_engine", "LayaSystemOne"),
    "download_laya_onnx": ("laya_engine", "download_laya_onnx"),
    "BuiltinProvider": ("mcp_hub", "BuiltinProvider"),
    "McpHub": ("mcp_hub", "McpHub"),
    "McpStdioClient": ("mcp_hub", "McpStdioClient"),
    "McpTool": ("mcp_hub", "McpTool"),
    "TemporalMemoryKG": ("memory_kg", "TemporalMemoryKG"),
    "MemoryTierCoordinator": ("memory_tiers", "MemoryTierCoordinator"),
    "GpuScheduler": ("resident", "GpuScheduler"),
    "ResidentManager": ("resident", "ResidentManager"),
    "SessionStore": ("resident", "SessionStore"),
    "DeviceAuthManager": ("sandbox_mgr", "DeviceAuthManager"),
    "ENGINE_SPECS": ("sandbox_mgr", "ENGINE_SPECS"),
    "ModelProfileManager": ("sandbox_mgr", "ModelProfileManager"),
    "SandboxManager": ("sandbox_mgr", "SandboxManager"),
    "get_engine_spec": ("sandbox_mgr", "get_engine_spec"),
    "register_engine": ("sandbox_mgr", "register_engine"),
    "RouteDecision": ("system1_router", "RouteDecision"),
    "SafetyResult": ("system1_router", "SafetyResult"),
    "System1Router": ("system1_router", "System1Router"),
    "pin_system1_cpu": ("system1_router", "pin_system1_cpu"),
}

__all__ = sorted(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(f".{mod_name}", __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
