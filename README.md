# tileops-cpu:一个完整的 TileOPs 后端

本仓库是面向外部后端作者的参照实现:一个可安装、可运行、可测试的 Python 包,以纯 PyTorch 实现 kernel,接管 CPU 上的算子。除 kernel 本身不涉及专用硬件之外,其余各部分 —— entry point、注册、`build_kernel` 签名、记忆规则、错误信息 —— 与一个面向专用硬件的后端完全一致。

接入过程不需要修改 TileOPs 的任何代码。安装前后的差别:

```console
$ python -c "import torch; from tileops.norm import RMSNormFwdOp; \
             RMSNormFwdOp(normalized_shape=(64,))(torch.randn(4,64,dtype=torch.float16), \
                                                  torch.randn(64,dtype=torch.float16))"
OpNotAvailableError: RMSNormFwdOp's in-tree kernels do not run on cpu; known targets for this op: []

$ pip install -e .

$ python -c "...同一段代码..."
# 正常返回,结果与 torch.nn.functional.rms_norm 逐位相同
```

<details open>
<summary><b>目录</b></summary>

<ul>
<li><a href="#s1">1. 最小实现</a></li>
<li><a href="#s2">2. target 名与设备类型的区别</a></li>
<li><a href="#s3">3. 仓库结构</a></li>
<li><a href="#s4">4. build_kernel 的签名与参数</a></li>
<li><a href="#s5">5. op 层已经完成的工作</a></li>
<li><a href="#s6">6. 何时重新调用 build_kernel</a></li>
<li><a href="#s7">7. 安装后 op 的三种状态</a>
  <ul>
    <li><a href="#s7-1">7.1 target 定下来之前的硬件查询</a></li>
  </ul>
</li>
<li><a href="#s8">8. 错误信息对照</a></li>
<li><a href="#s9">9. 调用方 API</a></li>
<li><a href="#s10">10. 运行测试</a></li>
<li><a href="#s11">11. 各阶段的限制</a></li>
<li><a href="#s12">12. 不支持的情形</a></li>
<li><a href="#s13">13. 作为模板使用</a></li>
</ul>

</details>

## <a id="s1"></a>1. 最小实现

一个后端需要提供的内容只有两处。第一处是 `pyproject.toml` 里的三行:

```toml
[project.entry-points."tileops.backends"]
torch_cpu = "tileops_cpu"
```

第二处是模块顶层的注册:一次 `register_detector`,再为每个要接管的 op 各一次 `register_kernel_builder`。本仓库把这些内容分在四个文件里:

```python
# src/tileops_cpu/target.py —— 这套 kernel 的名字,以及它认领哪类设备
TARGET = "torch_cpu"

def detect(device: torch.device) -> bool:
    return device.type == "cpu"


# src/tileops_cpu/ops/rms_norm.py —— 一个 op 的 kernel 与它的 builder 放在一起
def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *,
                   normalized_shape, eps, group_size, zero_centered):
    if group_size is not None or zero_centered:  # 这个 kernel 不实现的参数,报错
        raise ValueError(f"torch_cpu rms_norm implements neither group_size nor zero_centered, "
                         f"got group_size={group_size}, zero_centered={zero_centered}")
    if eps is None:                        # manifest 默认值,含义同 ref_api
        eps = torch.finfo(torch.float32).eps
    return CpuRMSNorm(normalized_shape, eps, x.dtype)


# src/tileops_cpu/ops/__init__.py —— 这个后端声称能服务哪些 op
BUILDERS = {"RMSNormFwdOp": build_rms_norm, "GEMMFwdOp": build_gemm}


# src/tileops_cpu/__init__.py —— 只做注册
register_detector(target=TARGET, detect=detect)

for op, build_kernel in BUILDERS.items():
    register_kernel_builder(op=op, target=TARGET, build_kernel=build_kernel)
```

`BUILDERS` 的键是 manifest 里的键;写错时注册抛出 `BackendError`。增加一个 op 就是加一个 `ops/<名字>.py`,再在这张表里加一行。

`pip install` 之后自动生效:TileOPs 在构造第一个 Op 时枚举这个 entry point 组、import 声明的模块,顶层这几次调用把注册表填好。没有其他初始化步骤,没有需要继承的基类,也没有需要实现的接口。

## <a id="s2"></a>2. target 名与设备类型的区别

上面那行注册里出现了两个名字,它们含义不同:

| 名字 | 含义 | 由谁决定 |
| --- | --- | --- |
| `target="torch_cpu"` | 这套 kernel 的名字 | 后端作者 |
| `device.type == "cpu"` | 认领哪类设备 | torch |

两者不是一一对应的:同一个 device type 可能对应不止一套 kernel,分属不同厂商;部分硬件经 `privateuseone` 接入,字符串中不含任何厂商信息;有的后端还需读环境变量或调用厂商 runtime 才能确定。因此 TileOPs 不解析 `torch.device`,而是原样传给 `detect`,由后端回答。

`detect` 只回答设备归属。**某次调用是否受支持 —— dtype、形状、参数组合 —— 由 `build_kernel` 回答**,只有它能看到这些信息。对不认领的设备返回 `False`,不要抛异常。

## <a id="s3"></a>3. 仓库结构

| 文件 | 内容 |
| --- | --- |
| `pyproject.toml` | entry point 声明,即全部安装机制 |
| `src/tileops_cpu/__init__.py` | 只做注册:一次 detect,加表里每个 op 一次 builder |
| `src/tileops_cpu/target.py` | target 名与 `detect` |
| `src/tileops_cpu/ops/__init__.py` | `BUILDERS`:manifest 键 → builder,这个后端服务哪些 op |
| `src/tileops_cpu/ops/rms_norm.py` | RMS norm 的 kernel 与 builder。真实后端在此编译 |
| `src/tileops_cpu/ops/gemm.py` | GEMM 的 kernel 与 builder |
| `tests/test_takeover.py` | 数值、校验、归一、输出 |
| `tests/test_discovery.py` | entry point 与注册 |
| `tests/test_errors.py` | 错误路径 |
| `tests/test_memoization.py` | 何时重新调用 `build_kernel` |
| `tests/test_tuning.py` | 调优请求与 `config` 到达 kernel |

一个 op 的 kernel 与它的 builder 放在同一个模块里:两者一起改动,而 builder 的签名就是这个 op 的 manifest 签名。

## <a id="s4"></a>4. `build_kernel` 的签名与参数

**签名就是该 op 的 manifest 签名。** 编写 kernel 只需阅读 manifest,不需要阅读 TileOPs 源码。

`src/tileops/manifest/spec/norm.yaml` 中的 `RMSNormFwdOp`:

```yaml
signature:
  forall: {B: Shape, T: "DType[float16 | bfloat16]"}
  params:                       # 按这些名字作为关键字参数传入
    normalized_shape: {type: "list[int] | tuple[int, ...]"}
    eps: {type: "float | None", default: null}
    group_size: {type: "int | None", default: null, kw_only: true}
    zero_centered: {type: bool, default: false, kw_only: true}
  inputs:                       # 声明顺序即传入顺序
    x: {dtype: T, shape: "[*B, *normalized_shape]"}
    weight: {dtype: T, shape: "[*normalized_shape]", type: "Tensor | None", default: null}
```

对应的 builder:

```python
def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *,
                   normalized_shape, eps, group_size, zero_centered):
```

四点需要注意:

- **每个 manifest 参数都传入,包括 kw_only 的参数。** builder 漏写任何一个,构造 kernel 时就会抛出 `TypeError`。kernel 不实现的参数(本仓库的 `group_size` 与 `zero_centered`)取非默认值时,builder 报错,错误信息写明参数名与收到的值。

- **参数按 op 实例持有的值传入。** 构造时没给 `eps`,builder 收到的就是 manifest 默认值 `None`,含义与 ref_api `torch.nn.functional.rms_norm` 相同:float32 累加的机器精度。由 builder 按这个含义处理。
- **每个输入按本次持有的内容描述,位置不变。** 张量收到 `TensorSpec`,张量序列收到由 `TensorSpec` 组成的 tuple,调用期标量收到它的 Python 类型,持有 `None` 的输入收到 `None`。调用没传 `weight` 时,builder 与 kernel 在这个位置都收到 `None`。
- **`TensorSpec` 是描述而非张量**,只有 `device` / `dtype` / `shape`,既没有数据,也没有对张量的引用。这样两类错误就无法写出来:一是根据数据内容决定构造哪个 kernel(而记忆表的键不含数据,后续会取到错误的 kernel),二是让某个张量随被缓存的 kernel 存活整个进程。

对返回值只有一条要求:**可调用**。调用时按同样顺序收到实际的输入(张量、张量序列、标量或 `None`;`forward` 若接收 `out` 这类输出缓冲区,则按关键字另外传入),返回值按 `signature.outputs` —— 单输出返回张量,多输出按顺序返回 tuple,纯原地写返回 `None`。

返回的 kernel 还可以定义两个成员,含义与仓内 `Kernel` 的同名成员相同。两者都是可选的:

| 成员 | op 层如何使用 |
| --- | --- |
| `request_tune()` | op 处于调优模式时调用:`op.request_tune()` 调用时作用于已构造的 kernel,之后构造的 kernel 在第一次调用前收到。每次请求对每个 kernel 按它被构造的设备各调用一次,调用时该设备是当前设备 |
| `config` | 非空 dict。op 自己没有非空 config 时,`op.kernel_config()` 返回第一个非空的 kernel `config` |

`request_tune()` 遵守四条规则:

- 后续的请求会再次调用它,所以它对每个设备是幂等的。
- 可以立即调优,也可以推迟到下一次启动;推迟的调优在 CUDA graph 捕获之前的一次调用中完成(见第 11 节)。
- 它抛出的异常就是触发它的那次调用的异常,或 `op.request_tune()` 的异常。构造时调优失败的 kernel 不会被记住,下一次调用会重新构造。
- kernel 没有定义它时,调优请求到达这个 kernel 会让 op 警告一次。

本仓库的两个 kernel 都定义了这两个成员:`config` 报告构造时定下的编译期参数;PyTorch 没有可搜索的配置,`request_tune()` 只记下自己已被调用。真实后端在 `request_tune()` 里运行自己的调优。

**构造签名只接收编译期参数。** 会被编译进生成代码的值(tile 尺寸、当作常量的维度、dtype)放进构造函数,其余留给 `__call__`。这一条对 decode 是硬性要求:`seq_len` 逐步递增,batch 随 running set 变化,它们进入构造函数就意味着每步重新编译。`ops/rms_norm.py` 中的 `CpuRMSNorm` 在构造时**拿不到行数**,原因即在于此。

## <a id="s5"></a>5. op 层已经完成的工作

target 服务的是整个 op:op 层先跑由 manifest 签名生成的检查,再把整次调用交给 target 的 kernel,op 自己的仓内路径不再执行。以下工作对所有 target 相同,后端**不要重复实现**:

- manifest 的 dtype 校验与形状规则
- 设备校验 —— 除 manifest 声明为 `device: cpu` 的张量外,调用张量都在调用设备上
- 输入的连续性归一 —— 调用不写入的输入都是连续张量
- kernel 的记忆与重用
- roofline、profile、数值测试

**op 层不在交给 kernel 之前改变形状。** kernel 收到的是 manifest 声明的形状;需要何种 layout 由 kernel 自行处理,在它自己的调用包装里完成。

**代码与 manifest 都描述了的事情,以 manifest 为准。** 输出 dtype、形状规则、参数类型均由 manifest 规定,kernel 不得改写;能力不足时报错。错误信息必须指明哪一项不满足(dtype / 形状 / arch / 无可用实现 / 编译失败)以及实际收到的值 —— 仅写「不支持」不构成有效诊断。

## <a id="s6"></a>6. 何时重新调用 `build_kernel`

TileOPs 在每个 op 实例上按**设备、输入签名、参数与 builder**记住 `build_kernel` 的返回值:

> 本次调用的设备;按 `signature.inputs` 顺序,builder 对每个输入收到的值(见第 4 节);调用时实例各 manifest 参数的值;实例绑定的 builder。

也就是说:**键相同的两次调用,TileOPs 会交给后端同一个 kernel。** 设备进 key,是因为为一块卡编译出的产物可能持有那块卡上的资源;同一个 target 的第二块卡会重新问一次 builder。参数被改写为该实例未曾调用过的值时,同样重新构造。

需要更细的区分,在后端内部处理;需要更粗的粒度以减少重建,在 `build_kernel` 内部另加缓存。两个方向都在后端一侧解决。

`tests/test_memoization.py` 逐项验证了这条规则,包括 key 的实际形态:

```python
device, x, weight, _params, builder = key
assert device.type == "cpu"
assert (x.dtype, x.shape) == (torch.float16, (4, 64))        # x 在前
assert (weight.dtype, weight.shape) == (torch.float16, (64,))  # weight 在后
assert builder is build_rms_norm
# 不传 weight 时,key[2] 为 None
```

## <a id="s7"></a>7. 安装后 op 的三种状态

一旦 `detect` 认领了某类设备,该设备上每个自己构造 kernel 的 op 都由这个 target 服务;缺少任何一个都会报错,**不会落回仓内实现**。原因很直接:选中一个 target 意味着该设备属于另一套硬件,TileOPs 自带的 kernel 在其上无法启动,落回只会把一个清楚的「该 target 未实现此 op」换成一个难以理解的启动失败。组合 op 不需要 builder:未注册时运行它的 sub-op,注册了则由 target 整体执行。

因此每个 op 处于三种状态之一:

| 状态 | 结果 |
| --- | --- |
| 这个 target 为该 op 注册了 builder | 整个 op 在这个 target 上执行 |
| 没有注册,且该 op 自己构造 kernel | 报错,指出该 target 未为这个 op 注册 builder |
| 没有注册,且该 op 是组合 op | 运行它的组合,每个 sub-op 各自选定 target |

覆盖目标模型用到的每一个 op,因此是后端一侧的工作。op 那一侧由设计保证:外部路径的记忆 key 取自调用本身与实例的参数,不依赖 op 内部取 kernel 的位置。

**注册名必须与 manifest 的键逐字符相同。** 本仓库注册的是 `RMSNormFwdOp` 与 `GEMMFwdOp`;写成 `GemmOp` 这类不存在的键,`register_kernel_builder` 抛出 `BackendError`;经 entry point 加载时,这个后端已注册的内容全部撤销,TileOPs 给出 `RuntimeWarning`,失败记入 `load_failures()`。

### <a id="s7-1"></a>7.1 target 定下来之前的硬件查询

按设计,op 层在 target 定下来之前不查询与特定硬件绑定的信息(例如 CUDA SM 版本);查了就意味着在没有该驱动的机器上,调用会在到达 `build_kernel` 之前失败,而原因与这个后端无关。本仓库的全部测试在无 GPU 的机器上运行,没有跳过项,即是对这一条的检查。

撞到这类失败时,调用栈会停在 TileOPs 内部而不是后端的 `build_kernel` 里 —— 提 issue 并附上调用栈,需要修改的是 TileOPs。

## <a id="s8"></a>8. 错误信息对照

以下均为实测输出。

**未为该 op 注册 builder:**

```
OpNotServedError: target 'torch_cpu' registers no kernel builder for SoftmaxFwdOp;
targets that do: []. There is no fall back to the in-tree implementation: those kernels
do not run on this target's devices.
```

`OpNotServedError` 是 `OpNotAvailableError` 的子类。为该 op 编写并注册一个 builder。

**指定了未注册的 target:**

```
UnknownTargetError: no backend registered target 'nope'; known targets: ['torch_cpu']
```

包未安装成功,或 target 名拼写错误。用 `tileops.backend.registered_targets()` 查看实际注册的内容。

**用 `target=BUILTIN` 强制使用仓内实现:**

```
OpNotAvailableError: RMSNormFwdOp's in-tree kernels do not run on cpu; known targets for this op: ['torch_cpu']
```

`BUILTIN` 显式绕过后端。CPU 张量上仓内实现无法运行,这正好说明了「不落回」这条规则要避免的是什么。

**后端包 import 失败:** TileOPs 会跳过它并发出一条警告,把原因收进 `load_failures()`。单个损坏的插件不会导致 TileOPs 无法导入。若注册过程中途抛出异常,该后端本次注册的内容会**全部回滚**,注册表中不会留下一个只实现了一半的 target。

```python
from tileops.backend import load_failures
print(load_failures())
```

## <a id="s9"></a>9. 调用方 API

后端作者不需要调用这些,但调试时有用:

```python
from tileops.backend import (
    BUILTIN, registered_targets, set_default_target, default_target, load_failures,
)

registered_targets()                 # ['torch_cpu']
registered_targets("RMSNormFwdOp")   # ['torch_cpu']
set_default_target("torch_cpu")      # 进程默认,优先于设备探测
set_default_target(BUILTIN)          # 对尚未绑定 target 的实例关闭替换
```

target 的选取顺序:构造参数 `target=`(仅关键字)→ 进程默认 → 设备探测。实例在第一次需要执行实现的调用中绑定 target;这次调用失败时撤销绑定,否则之后不变。所以进程默认只影响尚未绑定的实例。选定的 target 可从 `op.serving_target` 读出,已构造的 kernel 可从 `op._entries_built(<interface>)` 读出。进程默认未设置时(`default_target()` 为 `None`)由设备探测决定:有 target 认领调用的设备就由它服务,没有就用仓内实现。

## <a id="s10"></a>10. 运行测试

需要一个已安装 `tileops` 的环境。

```bash
pip install -e .          # tileops 已安装时加 --no-deps
python -m pytest -q       # 有无 GPU 全部通过,见 7.1
```

在 TileOPs 的 dev 镜像中运行,同样不需要修改 TileOPs:

```bash
docker run --rm --gpus all -v "$PWD/..":/work -w /work \
  ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16 \
  bash -lc 'pip install -e /work/TileOPs --no-deps -q &&
            pip install -e /work/tileops-backend-example --no-deps -q &&
            cd /work/tileops-backend-example && python -m pytest -q'
```

`tileops` 刻意不在本包的依赖列表中:本包扩展的是一个已经存在的安装,而在依赖中写版本下限会解析到早于 `tileops.backend` 的发行版,由此产生的 ImportError 会被收进 `load_failures()`,读起来像是「这个后端坏了」,而非「TileOPs 版本过旧」。

## <a id="s11"></a>11. 各阶段的限制

decode 路径会被 CUDA graph 捕获,各阶段允许做的事因此分别规定:

| 阶段 | 可以 | 不可以 |
| --- | --- | --- |
| 查记忆表 | dict 查找 | 其余一切 |
| `detect` | 一次谓词判断 | 任何 import、任何加锁 |
| 构造 kernel | 选实现、编译、分配、重 import、建 handle | 依赖真实张量的调优 |
| kernel 的 `request_tune()` | 编译、分配、计时 | 依赖调用方真实张量的调优 |
| kernel 调用 | 启动已编译的 kernel;经 torch allocator 分配输出 | 编译、惰性初始化、建 handle、host 同步 |

**模块顶层 import 不得触发编译。** TileOPs 在构造第一个 Op 时 import 后端模块,编译应发生在 `build_kernel` 被调用时。

kernel 调用还须满足两条与流相关的规则:

- **在当前流上启动**(CUDA 下即 `torch.cuda.current_stream(device)`),不得落到默认流。自带 launcher 的后端尤其容易违反这一条。
- **内部分配的生命周期必须跨越异步执行。** 只把裸指针交给 launch 时,对象必须存活到该流执行完成。协议不提供 workspace,这份安全由后端负责。

调用方须在捕获前完成预热(至少一次同形状的非捕获调用),因为构造 kernel 允许编译。`op.request_tune()` 之后同样如此:每个形状在捕获前再做一次非捕获调用,推迟到启动时的调优在这次调用中完成。捕获期间只允许走「查表命中、直接调用」这条路。

## <a id="s12"></a>12. 不支持的情形

| 不支持 | 理由 |
| --- | --- |
| 同一个 target 上有多个后端 | 一个 target 对应一套 kernel、一个提供者。重复注册同一个 `(op, target)` 直接报错,那意味着安装了两个都自称是它的包 |
| 后端改变输入形状,或代替调用方还原输出 | 那是 op 层对所有 target 提供的服务;要改就对所有 target 一起改 |
| 一次调用跨多个设备 | 所有输入必须在同一设备,manifest 声明为 `device: cpu` 的张量除外 |
| 调用方提供 workspace 或显式 stream | 后端需要的只是当前流,而 torch 的流是隐式当前值 |
| autograd 联动 | 这条链服务推理。fwd / bwd 各是独立的 op |
| 换用另一个 target | 指定的 target 没有实现就报错,不会改用别的 target 执行 |

## <a id="s13"></a>13. 作为模板使用

1. 复制本仓库,把 `tileops_cpu` 改为 `tileops_<硬件名>`,`target.py` 里的 target 名同理
2. 修改 `target.py` 的 `detect`,认领对应的设备类型
3. 选定第一个要接管的 op,新建 `ops/<名字>.py`:kernel 构造时编译、`__call__` 时启动,builder 照该 op 的 manifest 签名写
4. 在 `ops/__init__.py` 的 `BUILDERS` 里加一行,键用 manifest 的键
5. `tests/` 中的五个文件可以沿用,需要改三处:包名、target 名、op 与 kernel 类名;测试创建张量的设备与断言的设备类型;特定于某个 op 或 kernel 的断言
6. 之后逐个 op 重复第 3、4 步。**目标模型执行路径上自行构造 kernel 的 op 需要全部覆盖**,缺少任何一个都会报错;组合 op 可以不注册,由它的 sub-op 执行
