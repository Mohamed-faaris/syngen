# Workflows and interfaces

SynGen keeps the SDK, reusable workflows and user interfaces separate without
splitting them into a large set of packages.

```text
src/
  syngen/              SDK and generation algorithms
  syngen_workflows/    reusable generation, export and validation workflows
  syngen_interfaces/  CLI and optional MCP adapters

examples/
  workflows/
```

The dependency direction is one-way:

```text
CLI ─┐
     ├──> workflows ───> SDK
MCP ─┘
```

The CLI and MCP adapters do not implement generation or export logic. Both call
the same functions from `syngen_workflows`.

## CLI

Interactive mode:

```bash
syngen
```

Argument mode:

```bash
syngen generate --config configs/pipeline.yaml --images 300 \\
  --backend cycles --output outputs/run-300
syngen formats
```

Explicit non-interactive legacy form:

```bash
syngen --args --config configs/pipeline.yaml --set runtime.num_images=300
```

The original `syngen --config ... --set ...` form remains supported.

## Python workflows

```python
from syngen_workflows import generate_dataset

result = generate_dataset(
    "configs/pipeline.yaml",
    num_images=300,
    backend="cycles",
    output_dir="outputs/run-300",
)
```

`export_dataset` and `validate_dataset` operate on the SDK's in-memory
`DatasetBundle`. They do not claim to load a persisted dataset format. The full
generation pipeline currently supports COCO, YOLO and instance-mask output. BOP
and Benchmark6D remain standalone exporters for in-memory `DatasetBundle` data.

## MCP

Install the optional dependency and start the stdio server:

```bash
pip install 'syngen[mcp]'
syngen-mcp
```

MCP tools are thin wrappers around workflows: `generate_dataset`,
`available_export_formats` and `validate_config`.
