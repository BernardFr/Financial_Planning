"""
Keep the two code folders apart when their tests run in the same pytest process.

`src/` and `src/Using_Cross_Cor/` contain modules with the same names
(for example `montecarlo_simulation_class`, `custom_logger`, `utilities`).
Python caches a module by name, so the first folder imported wins for all tests.
`use_code_dir` makes one folder the active one: it puts that folder first on `sys.path`,
puts away the cached modules of the other folder, and brings back the modules of this folder.
The module objects stay the same, so pickle (used to start worker processes) can find them.
"""
import sys
from pathlib import Path
from types import ModuleType

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
CROSS_COR_DIR = SRC_DIR / "Using_Cross_Cor"
CODE_DIR_LST = [SRC_DIR, CROSS_COR_DIR]

# Modules that were put away, by code folder and module name
_saved_module_dict: dict[Path, dict[str, ModuleType]] = {code_dir: {} for code_dir in CODE_DIR_LST}


def _module_folder(module: ModuleType) -> Path | None:
    module_file = getattr(module, "__file__", None)
    return Path(module_file).resolve().parent if module_file is not None else None


def use_code_dir(code_dir: Path) -> None:
    """Make `code_dir` the folder that bare imports such as `import utilities` resolve to."""
    code_dir = code_dir.resolve()
    code_dir_str_lst = [str(folder) for folder in CODE_DIR_LST]
    sys.path[:] = [entry for entry in sys.path if entry not in code_dir_str_lst]
    sys.path.insert(0, str(code_dir))

    shared_name_set = set.intersection(*[{module_file.stem for module_file in folder.glob("*.py")}
                                         for folder in CODE_DIR_LST])
    for module_name in shared_name_set:
        module = sys.modules.pop(module_name, None)
        folder = _module_folder(module) if module is not None else None
        if folder in _saved_module_dict:
            _saved_module_dict[folder][module_name] = module
        saved_module = _saved_module_dict[code_dir].get(module_name)
        if saved_module is not None:
            sys.modules[module_name] = saved_module
