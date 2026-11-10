# Python 环境与导入问题排查规范

适用于 VS Code / Pylance 的 `Import "..." could not be resolved`，以及运行时的
`ModuleNotFoundError`。先统一解释器，再验证依赖安装，最后处理静态搜索路径。

## 本次问题与当前配置

2026-11-10 本机排查结果：

| 项目 | 实际情况 |
| --- | --- |
| VS Code 已选解释器 | `/home/wlsea1/.local/bin/python3.11`，无法导入 `isaaclab` |
| 可用仿真解释器 | `/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python` |
| Isaac Lab 源码 | `/home/wlsea1/aa-workspace/IsaacLab`，VERSION 为 2.3.2 |
| Isaac Sim | 5.1.0.0；仿真解释器中已安装 |
| 当前项目 | `source/quadcopter_waypoint`；已 editable 安装到上述仿真环境，可脱离临时 `PYTHONPATH` 使用 |

项目根目录的 `.vscode/settings.json` 指定本机解释器，并将本项目、Isaac Lab 各包及
Isaac Sim / Kit 扩展的**导入根目录**加入 `python.analysis.extraPaths`。例如 `isaaclab.app` 对应：

```text
/home/wlsea1/aa-workspace/IsaacLab/source/isaaclab/          ← extraPaths 填这里
└── isaaclab/
    └── app/
        └── __init__.py
```

只填 Isaac Lab 仓库根目录，或填到内部的 `isaaclab/app`，均不是正确的导入根目录。
Isaac Lab 仓库自己的 `.vscode/settings.json` 也不会自动应用到外部项目。

在 VS Code 中打开 `/home/wlsea1/quadcopter_waypoint`，执行：

1. `Ctrl+Shift+P` → `Python: Select Interpreter` → `Enter interpreter path`，选择上表中的仿真解释器。
2. 关闭旧终端，创建新终端，检查 `python -c "import sys; print(sys.executable)"`。
3. 若提示尚未刷新，执行 `Developer: Reload Window`。

`python.defaultInterpreterPath` 仅提供初始默认值；工作区已经保存的解释器选择需要手动更换。
即使两个解释器的 Python 版本相同，其依赖也不会自动共享。
参见 [VS Code 官方设置说明](https://code.visualstudio.com/docs/python/settings-reference)。

本机安装与验证命令：

```bash
cd /home/wlsea1/quadcopter_waypoint
source /home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/activate

# Register this project's sources without resolving or upgrading other dependencies.
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --no-build-isolation -e source/quadcopter_waypoint

python -c "import sys; from isaaclab.app import AppLauncher; import quadcopter_waypoint; print(sys.executable); print(quadcopter_waypoint.__file__)"
```

这里复用的是另一个项目的现有环境。它适合当前验证，但后续升级可能相互影响；
新建长期项目时，应创建独立环境，并按项目记录的兼容版本安装依赖。

## 每个新项目采用的流程

1. **确定运行平台和兼容版本。** 记录本地、SSH 或容器，Python、框架、CUDA 及 SDK 版本。
   Isaac Lab 项目先按目标 Lab/Sim 版本的安装说明建立兼容环境，不能直接套用任意最新版 Python。
2. **创建项目专用环境。** 普通 Python 项目优先放在项目内的 `.venv/`；也可以使用项目专用
   Conda 环境。无需同时维护两种环境。环境目录加入 `.gitignore`。
3. **在该环境安装依赖和自身源码包。** 依赖写入 `pyproject.toml`、requirements 或环境文件；
   按所用工具保存版本锁定信息。源码包使用 editable 安装，避免在业务代码中反复修改 `sys.path`。
4. **编辑器、终端、调试器和 Notebook 使用同一环境。** 每个工作区分别选择解释器；
   Notebook 还需选择对应 Kernel。SSH/容器模式要在远端安装扩展、选择远端解释器和路径。
5. **验证真实导入后再调整静态分析。** 只有运行时成功而 Pylance 仍报错时，才检查
   editable 支持和 `extraPaths`。路径指向顶层包所在的父目录。
6. **提交可迁移配置与环境说明。** 提交依赖声明、锁文件、配置示例和验收命令；个人绝对路径
   留在本机配置。环境重建或迁移机器后，重新执行导入检查及项目测试。

普通 Python 项目的最小示例（已有 `pyproject.toml`，依赖以项目声明为准）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import sys; print(sys.executable)"
```

本项目打包目录是 `source/quadcopter_waypoint`，因此 editable 安装参数相应改为
`-e source/quadcopter_waypoint`。对于没有 pip 的 uv 环境，使用
`uv pip install --python .venv/bin/python -e .`；不要调用另一个环境的裸 `pip`。
本次安装中的 `--no-deps --no-build-isolation` 仅用于已有完整依赖与构建工具的环境，
不应照搬到首次创建的空环境。

可从 [settings.example.json](../.vscode/settings.example.json) 复制为 `.vscode/settings.json`。
示例默认指向项目内 `.venv`；使用 Conda 或已有 SDK 环境时改为实际解释器。
Isaac Lab 外部项目还需参考本机配置，补充当前安装位置下各 `source/<package>` 路径。
`python.analysis.enableEditableInstalls` 用于改善 editable 安装包的静态解析；
`extraPaths` 只影响编辑器分析，不会安装依赖，也不会改变 Python 运行时的 `sys.path`。
参见 [Pylance 配置说明](https://code.visualstudio.com/docs/python/settings-reference#code-analysis-settings)。

## Isaac Sim 扩展路径必须单独配置

只配置解释器和 Isaac Lab 源码不足以覆盖整个仿真 SDK。本次补充检查还发现
`carb`、`isaacsim.core.simulation_manager`、`omni.physx` 和 `pxr` 的静态搜索路径缺失。
它们已安装，但不直接位于普通 site-packages 的顶层导入目录。
相对于所选环境的 `site-packages/isaacsim`，典型路径为：

| 模块 | 需加入 extraPaths 的目录 |
| --- | --- |
| `carb` | `kit/kernel/py` |
| `isaacsim.core.simulation_manager` | `exts/isaacsim.core.simulation_manager` |
| `omni.*`、`pxr` 等 | 对应 Kit / Sim 扩展根目录；缓存目录名称可能带版本号 |

当前本机配置已从官方全量配置的 623 条搜索路径精简为 **9 条**：

| 用途 | 路径数量 | 保留目录 |
| --- | ---: | --- |
| 本项目源码 | 1 | `source/quadcopter_waypoint` |
| 实际使用的 Isaac Lab 包 | 4 | Lab 的 `source/isaaclab`、`source/isaaclab_assets`、`source/isaaclab_rl`、`source/isaaclab_tasks` |
| Kit 内核，提供 `carb` | 1 | Sim 的 `kit/kernel/py` |
| Simulation Manager | 1 | Sim 的 `exts/isaacsim.core.simulation_manager` |
| PhysX | 1 | Sim 的 `extscache/omni.physx-<版本>` |
| USD | 1 | Sim 的 `extscache/omni.usd.libs-<版本>` |

不再枚举整个 SDK 的扩展目录，也没有将这些路径加入运行时 `PYTHONPATH`。
对新项目，先选择正确解释器并安装自身源码包；只有编辑器无法自动解析的包才补充其真实导入根目录。
新增 SDK 依赖时按需添加对应目录，迁移环境时替换旧安装路径，并重新检查导入。
本仓库的 `settings.example.json` 是基础示例；使用 Isaac Sim 时按上表补充本机实际需要的扩展。

[Isaac Sim 5.1 官方配置生成器](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html#generating-vs-code-settings)
可用于排查安装布局，但会包含整个 SDK 的扩展路径，不应直接作为每个项目的精简配置。
此前在本机运行它时还补齐了扩展命名空间所需的包标记；生成器在局部 USD schema 下创建的
`pxr/__init__.py` 占位文件会遮蔽完整 USD 库，该次新建的占位文件已移除。
本次精简仅修改项目配置与本文档，不再运行生成器或修改 SDK。

精简时验证：提取当时 `scripts/` 和 `source/` 中的 31 条 SDK 导入语句，用实际解释器执行
Pyright 检查。623 条路径和 9 条路径的结果均为 0 errors / 0 warnings。
这项检查验证静态解析，不代表执行过完整仿真。

## 再遇到同类问题时

先在**出现问题的同一终端/运行环境**执行（模块名按实际替换）：

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
python -c "import importlib.util; print(importlib.util.find_spec('isaaclab'))"
python -c "from isaaclab.app import AppLauncher; print(AppLauncher.__module__)"
```

| 结果 | 下一步 |
| --- | --- |
| 找不到 `python` | 激活项目环境，或使用已确认的解释器绝对路径 |
| `find_spec` 为 `None` | 检查解释器和该环境的安装记录；按对应版本安装说明补齐依赖 |
| 命令成功，编辑器仍提示未解析 | 核对 VS Code 所选解释器，启用 editable 支持，再检查源码导入根目录 |
| `extraPaths` 后提示消失，运行仍失败 | 静态路径没有解决运行环境问题，回到依赖安装和启动方式排查 |
| 找到了模块，但真实 import 失败 | 查看完整异常，检查传递依赖、二进制兼容性、SDK 初始化要求 |
| 导入到了意外路径 | 检查同名文件/目录遮蔽，以及遗留的 `PYTHONPATH` 和 editable 安装 |

Isaac Sim 的 `omni.*`、`pxr` 等还可能依赖扩展路径与 Kit 启动顺序。
本项目在 `AppLauncher` 启动应用后显式导入任务；不要通过提前导入仿真模块来消除编辑器提示。
`from isaaclab.app import AppLauncher` 的导入检查不会启动完整仿真，也不能证明 GPU、资产或训练依赖可用。
针对其他 SDK 模块，要按已安装版本的工具与文档配置；不要直接照搬新版 Lab 的命令。

保留 `reportMissingImports` 诊断，避免用关闭提示掩盖配置问题。
