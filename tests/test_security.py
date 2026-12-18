"""Lightweight security unit tests for model loading, Gradio config, and image validation."""

import ast
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_validate_image_input():
    """Load validate_image_input and its constants from app/app.py without importing gradio/torch."""
    source = (REPO_ROOT / "app" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("MAX_IMAGE_"):
                    selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "validate_image_input":
            selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {"np": SimpleNamespace(ndarray=object), "Optional": __import__("typing").Optional}
    exec(compile(module, filename="app/app.py", mode="exec"), ns)
    return ns["validate_image_input"]


def test_torch_load_uses_weights_only_true():
    """Every torch.load call in the repository must pass weights_only=True."""
    py_files = list(REPO_ROOT.rglob("*.py"))
    torch_load_calls = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                torch_load_calls.append((py_file.relative_to(REPO_ROOT), node))

    assert len(torch_load_calls) > 0, "Expected at least one torch.load call in src/model.py"
    for rel_path, call in torch_load_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "weights_only" in kw, f"{rel_path}:{call.lineno} missing weights_only=True"
        assert isinstance(kw["weights_only"], ast.Constant) and kw["weights_only"].value is True, (
            f"{rel_path}:{call.lineno} must set weights_only=True"
        )


def test_gradio_launch_security_defaults():
    """Gradio must default to 127.0.0.1, share=False, show_error=False, and support auth."""
    source = (REPO_ROOT / "app" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert '"127.0.0.1"' in source
    assert "GRADIO_SERVER_NAME" in source
    assert "GRADIO_AUTH" in source

    launch_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "launch"
    ]
    assert len(launch_calls) == 1
    kw = {k.arg: k.value for k in launch_calls[0].keywords if k.arg is not None}

    assert isinstance(kw.get("share"), ast.Constant) and kw["share"].value is False
    assert isinstance(kw.get("show_error"), ast.Constant) and kw["show_error"].value is False
    assert "auth" in kw
    assert not (isinstance(kw.get("server_name"), ast.Constant) and kw["server_name"].value == "0.0.0.0")


def test_image_validation_accepts_valid_image():
    validate_image_input = _load_validate_image_input()
    valid_img = SimpleNamespace(ndim=3, shape=(512, 512, 3), nbytes=512 * 512 * 3)
    assert validate_image_input(valid_img) is None


def test_image_validation_rejects_oversized_dimensions():
    validate_image_input = _load_validate_image_input()
    oversized_dim = SimpleNamespace(ndim=3, shape=(5000, 512, 3), nbytes=5000 * 512 * 3)
    err = validate_image_input(oversized_dim)
    assert err is not None and "dimensions" in err.lower()


def test_image_validation_rejects_oversized_bytes():
    validate_image_input = _load_validate_image_input()
    oversized_bytes = SimpleNamespace(ndim=3, shape=(2048, 2048, 3), nbytes=12 * 1024 * 1024)
    err = validate_image_input(oversized_bytes)
    assert err is not None and "size" in err.lower()


def test_image_validation_rejects_1d_input():
    validate_image_input = _load_validate_image_input()
    bad_ndim = SimpleNamespace(ndim=1, shape=(100,), nbytes=100)
    err = validate_image_input(bad_ndim)
    assert err is not None
