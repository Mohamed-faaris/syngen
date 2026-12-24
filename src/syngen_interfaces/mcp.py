"""Optional MCP adapter exposing the shared SynGen workflows as passive tools."""
from __future__ import annotations

from typing import Optional

from syngen_workflows import (
    generate_dataset as run_generation_workflow,
    list_export_formats,
    validate_pipeline_config,
)


def create_server():
    """Create the MCP server. The optional MCP dependency is imported lazily."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "MCP support is optional. Install it with `pip install 'syngen[mcp]'`."
        ) from exc

    server = FastMCP("SynGen")

    @server.tool()
    def generate_dataset(
        config_path: str,
        num_images: Optional[int] = None,
        backend: Optional[str] = None,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        formats: Optional[list[str]] = None,
    ) -> dict:
        """Generate a dataset from a pipeline config using the SynGen workflow."""
        result = run_generation_workflow(
            config_path,
            num_images=num_images,
            backend=backend,
            output_dir=output_dir,
            seed=seed,
            formats=formats,
        )
        return {"output_dir": result.output_dir, "summary": result.summary}

    @server.tool()
    def available_export_formats() -> list[str]:
        """List export formats registered by the built-in SDK."""
        return list(list_export_formats())

    @server.tool()
    def validate_config(config_path: str) -> dict:
        """Validate a pipeline config and return its effective generation settings."""
        return validate_pipeline_config(config_path)

    return server


def main() -> None:
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
