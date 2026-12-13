# tileops-cpu:TileOPs 外部后端的参照实现

本仓库是一个完整的 TileOPs 外部后端,供后端作者参照。它是一个可以安装、运行和测试的 Python 包,用纯 PyTorch 实现 kernel,在 CPU 上接管 `RMSNormFwdOp` 与 `GEMMFwdOp` 两个 op。

除 kernel 的实现之外,本仓库的其余部分与面向专用硬件的后端相同,包括 entry point、注册、`build_kernel` 的签名、kernel 的复用规则与错误信息。

接入后端不需要修改 TileOPs 的代码。安装本包之前,CPU 上的 `RMSNormFwdOp` 调用报错:

```console
$ python -c "import torch; from tileops.norm import RMSNormFwdOp; \
             RMSNormFwdOp(normalized_shape=(64,))(torch.randn(4,64,dtype=torch.float16), \
                                                  torch.randn(64,dtype=torch.float16))"
OpNotAvailableError: RMSNormFwdOp's in-tree kernels do not run on cpu; known targets for this op: []

$ pip install -e .
```

安装之后,同一段代码由本后端执行,结果与 `torch.nn.functional.rms_norm` 逐位相同。这个结果在 TileOPs 的 dev 镜像中实测得到:输入形状为 4×64,dtype 分别为 float16 与 bfloat16,`eps` 分别取默认值与 `1e-6`。

<details open>
<summary><b>目录</b></summary>

<ul>
<li><a href="#s1">1. 后端的组成</a></li>
<li><a href="#s2">2. target 名与设备类型</a></li>
<li><a href="#s3">3. build_kernel 的签名</a></li>
<li><a href="#s4">4. kernel 的契约</a>
  <ul>
    <li><a href="#s4-1">4.1 调用与返回值</a></li>
    <li><a href="#s4-2">4.2 编译期参数与运行期维度</a></li>
    <li><a href="#s4-3">4.3 可选成员 request_tune() 与 config</a></li>
    <li><a href="#s4-4">4.4 各阶段的限制</a></li>
  </ul>
</li>
<li><a href="#s5">5. op 层完成的工作</a></li>
<li><a href="#s6">6. kernel 的复用</a></li>
<li><a href="#s7">7. target 的选择</a>
  <ul>
    <li><a href="#s7-1">7.1 选择顺序</a></li>
    <li><a href="#s7-2">7.2 选中 target 后 op 的三种状态</a></li>
    <li><a href="#s7-3">7.3 target 确定之前的硬件查询</a></li>
  </ul>
</li>
<li><a href="#s8">8. 错误信息</a></li>
<li><a href="#s9">9. 运行测试</a></li>
<li><a href="#s10">10. 不支持的情形</a></li>
<li><a href="#s11">11. 作为模板使用</a></li>
</ul>

</details>

## <a id="s1"></a>1. 后端的组成

一个后端由两部分组成:

1. 后端在 `pyproject.toml` 中声明 entry point:

   ```toml
   [project.entry-points."tileops.backends"]
   torch_cpu = "tileops_cpu"
   ```

2. 后端模块在顶层调用一次 `register_detector`,再为每个接管的 op 调用一次 `register_kernel_builder`。

本仓库把注册所需的内容分在四个文件中:

```python
# src/tileops_cpu/target.py:这套 kernel 的名字,以及它认领的设备
TARGET = "torch_cpu"

def detect(device: torch.device) -> bool:
    return device.type == "cpu"


# src/tileops_cpu/ops/rms_norm.py:一个 op 的 kernel 与它的 builder 放在同一个模块中
def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *,
                   normalized_shape, eps, group_size, zero_centered):
    if group_size is not None or zero_centered:  # 这两个参数,本 kernel 不实现
        raise ValueError(f"torch_cpu rms_norm implements neither group_size nor zero_centered, "
                         f"got group_size={group_size}, zero_centered={zero_centered}")
    if eps is None:                              # manifest 默认值,含义与 ref_api 相同
        eps = torch.finfo(torch.float32).eps
    return CpuRMSNorm(normalized_shape, eps, x.dtype)


# src/tileops_cpu/ops/__init__.py:本后端服务的全部 op
BUILDERS = {"RMSNormFwdOp": build_rms_norm, "GEMMFwdOp": build_gemm}


# src/tileops_cpu/__init__.py:只做注册
register_detector(target=TARGET, detect=detect)

for op, build_kernel in BUILDERS.items():
    register_kernel_builder(op=op, target=TARGET, build_kernel=build_kernel)
```

`pip install` 之后,注册自动生效。TileOPs 在构造第一个 op 时枚举 `tileops.backends` 这个 entry point 组。随后,它导入组中声明的模块。模块顶层的注册调用填好注册表。后端不需要额外的初始化步骤,也不需要继承基类或实现接口。

`BUILDERS` 的键是 manifest 中 op 的键,两者必须逐字符一致。[第 8 节](#s8)说明了键写错时 TileOPs 如何报错。

后端新增一个 op 需要两处改动:

1. 后端添加一个 `ops/<名字>.py`,其中包含 kernel 与 builder;
2. 后端在 `BUILDERS` 中为这个 op 加一行。

仓库中各文件的内容如下:

| 文件 | 内容 |
| --- | --- |
| `pyproject.toml` | 声明 entry point。后端的安装机制只有这一项 |
| `src/tileops_cpu/__init__.py` | 注册 detector,并为 `BUILDERS` 中的每个 op 注册 builder |
| `src/tileops_cpu/target.py` | 定义 target 名与 `detect` |
| `src/tileops_cpu/ops/__init__.py` | 定义 `BUILDERS`,即从 manifest 键到 builder 的映射 |
| `src/tileops_cpu/ops/rms_norm.py` | 定义 RMSNorm 的 kernel 与 builder。真实后端在这个位置编译 kernel |
| `src/tileops_cpu/ops/gemm.py` | 定义 GEMM 的 kernel 与 builder |
| `tests/test_takeover.py` | 检查结果与参考 API 一致、参数与输入的传入方式、op 层的校验、输入的连续性、输出不与输入共享存储,以及 `BUILTIN` 绕过本后端 |
| `tests/test_discovery.py` | 检查 entry point 的声明与注册 |
| `tests/test_errors.py` | 检查各条错误路径 |
| `tests/test_memoization.py` | 检查 `build_kernel` 何时被再次调用 |
| `tests/test_tuning.py` | 检查调优请求传到 kernel,以及 `op.kernel_config()` 返回 kernel 提供的 `config` |

一个 op 的 kernel 与它的 builder 放在同一个模块中,因为两者一起修改,而 builder 的签名由该 op 的 manifest 签名决定。

## <a id="s2"></a>2. target 名与设备类型

注册代码中出现了两个名字,它们的含义不同:

| 名字 | 含义 | 由谁决定 |
| --- | --- | --- |
| `target="torch_cpu"` | 这套 kernel 的名字 | 后端作者 |
| `device.type == "cpu"` | 这套 kernel 认领的设备类型 | torch |

target 名与设备类型之间没有一一对应的关系,原因有以下三点:

1. 同一种设备类型可能对应多套 kernel,分属不同厂商。
2. 部分硬件经 `privateuseone` 接入,设备类型的字符串不含厂商信息。
3. 有的后端需要读取环境变量或调用厂商 runtime,才能判断设备的归属。

因此 TileOPs 把 `torch.device` 原样传给 `detect`,由后端判断设备的归属。

`detect` 只判断设备的归属。它对认领的设备返回 `True`,对其他设备返回 `False`。`detect` 抛出异常时,TileOPs 把它包装成 `BackendError` 抛出,并在信息中写明是哪个 target 的 detector。

`build_kernel` 判断一次调用能否执行,其中包括 dtype、形状与参数组合是否受支持,因为只有 builder 能看到这些信息。

## <a id="s3"></a>3. `build_kernel` 的签名

`build_kernel` 的签名就是该 op 的 manifest 签名,因此编写 builder 只需阅读 manifest,不需要阅读 TileOPs 的源码。下面是 `src/tileops/manifest/spec/norm.yaml` 中 `RMSNormFwdOp` 的 manifest 签名:

```yaml
signature:
  forall: {B: Shape, T: "DType[float16 | bfloat16]"}
  params:                       # 按这些名字作为关键字参数传入
    normalized_shape: {type: "list[int] | tuple[int, ...]"}
    eps: {type: "float | None", default: null}
    group_size: {type: "int | None", default: null, kw_only: true}
    zero_centered: {type: bool, default: false, kw_only: true}
  inputs:                       # 声明的顺序就是传入的顺序
    x: {dtype: T, shape: "[*B, *normalized_shape]"}
    weight: {dtype: T, shape: "[*normalized_shape]", type: "Tensor | None", default: null}
```

对应的 builder 签名如下:

```python
def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *,
                   normalized_shape, eps, group_size, zero_centered):
```

builder 的参数遵守四条规则:

1. **每个 manifest 参数都按名字传入,包括 `kw_only` 的参数。** builder 缺少其中任何一个,构造 kernel 时就会抛出 `TypeError`。kernel 不实现的参数取非默认值时,builder 抛出异常,并在错误信息中写明参数名与收到的值。本仓库对 `group_size` 与 `zero_centered` 就是这样处理的。
2. **参数的值是 op 实例持有的值。** 如果构造 op 时没有给出 `eps`,builder 收到的就是 manifest 的默认值 `None`。`None` 的含义与 ref_api `torch.nn.functional.rms_norm` 中相同,即 float32 累加的机器精度,builder 按这个含义处理。
3. **每个输入按本次调用持有的内容描述,位置不变。** 张量对应 `TensorSpec`,张量序列对应由 `TensorSpec` 组成的 tuple,调用期标量对应它的 Python 类型,持有 `None` 的输入对应 `None`。调用没有传入 `weight` 时,builder 与 kernel 在这个位置都收到 `None`。
4. **`TensorSpec` 只描述张量,不含数据,也不引用张量。** 它只有 `device`、`dtype` 与 `shape` 三个字段。这个设计避免了以下两类错误:
    - builder 无法按数据内容选择 kernel。记忆表的键不含数据,如果 builder 按数据选择 kernel,之后数据不同的调用会取到这个不匹配的 kernel。
    - builder 即使保存这些描述,也不会延长输入张量的存活时间,因为 `TensorSpec` 不引用输入张量。

## <a id="s4"></a>4. kernel 的契约

### <a id="s4-1"></a>4.1 调用与返回值

`build_kernel` 返回的对象必须可调用。op 层调用它时,传入以下三类实参:

1. kernel 按 `signature.inputs` 的顺序、按位置收到实际的输入,即张量、张量序列、标量或 `None`。manifest 把某个输入声明为 `kw_only` 时,它同样按位置传给 kernel。
2. `forward` 若接收没有列入 `signature.inputs` 的输出缓冲区,例如 `out`,kernel 按关键字收到这些缓冲区。
3. `forward` 若接收执行参数,kernel 同样按关键字收到它们。执行参数不是 manifest 参数,builder 收不到它们。

kernel 的返回值由 `signature.outputs` 决定。op 只有一个输出时,kernel 返回一个张量;op 有多个输出时,kernel 按声明顺序返回 tuple。op 层按本次调用逐个检查每个输出位置上的返回值:

| 输出位置 | kernel 返回 |
| --- | --- |
| 本次调用不产生的输出 | `None` |
| 调用方传入了 `out` 缓冲区的输出 | 传入的缓冲区 |
| 与本次调用写入的输入互为别名的输出 | 那个输入 |
| 其余输出 | 新分配的张量,它不与任何传入的张量或其他输出共享存储 |

manifest 不声明任何输出的 op 返回 `None`。

### <a id="s4-2"></a>4.2 编译期参数与运行期维度

记忆表的键包含每个输入的完整形状(见[第 6 节](#s6))。输入形状变化后,键在记忆表中没有命中时,TileOPs 调用 builder。builder 被调用不等于需要编译:编译产物只依赖编译期参数,包括 tile 尺寸、当作常量的维度与 dtype。

kernel 的构造函数只接收编译期参数,其余的维度在 `__call__` 中传入。需要编译的后端可以在 builder 内部按编译期参数缓存编译产物。缓存命中时,builder 复用编译产物,只构造新的 kernel 对象;缓存未命中时,builder 编译。这个缓存由后端实现,协议不提供。本仓库的 kernel 不编译,所以没有这层缓存。

decode 阶段依赖这条规则。decode 时 `seq_len` 每步递增,batch 随正在运行的请求集合变化。如果这些维度进入编译期参数,后端每一步都要重新编译。`ops/rms_norm.py` 中的 `CpuRMSNorm` 在构造时不接收行数,原因就在这里。

### <a id="s4-3"></a>4.3 可选成员 `request_tune()` 与 `config`

kernel 可以定义两个可选成员,含义与仓内 `Kernel` 的同名成员相同:

| 成员 | op 层如何使用 |
| --- | --- |
| `request_tune()` | op 处于调优模式时,op 层调用它。调用 `op.request_tune()` 时,它作用于已构造的 kernel;之后构造的 kernel 在第一次调用之前收到请求。每次请求对每个 kernel 按它被构造时的设备各调用一次。该设备的类型是进程当前的 accelerator 类型时,调用期间它是当前设备;CPU 等其他设备不切换当前设备 |
| `config` | 它是一个非空 dict。op 自己没有非空的 `config` 时,`op.kernel_config()` 返回第一个非空的 kernel `config` |

`request_tune()` 的实现遵守四条规则:

1. 同一设备可能收到多次调优请求,所以 `request_tune()` 的实现对每个设备必须是幂等的。
2. 它可以立即调优,也可以推迟到下一次启动。推迟的调优在 CUDA graph 捕获之前的一次调用中完成(见 [4.4 节](#s4-4))。
3. 它抛出的异常由触发它的那次调用抛出,或由 `op.request_tune()` 抛出。构造时调优失败的 kernel 不进入记忆表,下一次调用重新构造它。
4. 调优请求到达没有定义 `request_tune()` 的 kernel 时,op 发出警告。每个 op 实例只警告一次,之后遇到其他没有定义它的 kernel 不再警告。

本仓库的两个 kernel 都定义了这两个成员。`config` 报告构造时确定的编译期参数。PyTorch 没有可以搜索的配置,所以 `request_tune()` 只记录自己被调用过。真实后端在 `request_tune()` 中运行自己的调优。

### <a id="s4-4"></a>4.4 各阶段的限制

decode 路径会被 CUDA graph 捕获,所以下表分别规定了各阶段允许与禁止的操作:

| 阶段 | 允许 | 禁止 |
| --- | --- | --- |
| 导入后端模块 | 注册 | 编译 |
| 查记忆表 | dict 查找 | 除 dict 查找以外的任何操作 |
| `detect` | 一次谓词判断 | import 与加锁 |
| 构造 kernel | 选择实现、编译、分配内存、import 模块、创建句柄 | 依赖真实张量的调优 |
| kernel 的 `request_tune()` | 编译、分配内存、计时 | 依赖调用方真实张量的调优 |
| 调用 kernel(预热与调优完成之后) | 启动已编译的 kernel;经 torch 的 allocator 分配输出 | 编译、惰性初始化、创建句柄、与主机同步 |

kernel 的调用还遵守两条与流(stream)有关的规则:

1. **kernel 在调用设备的当前流上启动。** 在 CUDA 上,当前流由 `torch.cuda.current_stream(device)` 给出。自带启动器的后端最容易违反这一条。
2. **内部分配的存活时间覆盖异步执行。** 后端只把裸指针传给启动器时,持有这块内存的对象必须存活到该流执行完成。协议不提供 workspace,这一点由后端保证。

构造 kernel 时允许编译,因此调用方在捕获之前完成预热,即以相同形状做至少一次不捕获的调用。调用方调用 `op.request_tune()` 之后,同样需要对每个形状在捕获之前再做一次不捕获的调用,推迟的调优在这次调用中完成。捕获期间,每次调用都在记忆表中命中,并直接调用已构造的 kernel。

## <a id="s5"></a>5. op 层完成的工作

target 服务整个 op。op 层先运行由 manifest 签名生成的检查,再把整次调用交给 target 的 kernel,op 自己的仓内实现不再执行。以下工作对所有 target 相同,由 op 层完成,后端不重复实现:

- op 层按 manifest 检查 dtype 与形状规则。
- op 层检查设备:除 manifest 声明为 `device: cpu` 的张量外,调用张量都在调用设备上。
- op 层把本次调用不写入的输入转为连续张量。
- op 层在 kernel 返回后还原输出:kernel 写入的是 op 层替换的对齐副本时,op 层把副本写回调用方的张量,并在返回值中换回调用方的张量。
- op 层复用已构造的 kernel(见[第 6 节](#s6))。
- op 层提供 roofline、profile 与数值测试。

op 层在把调用交给 kernel 之前不改变张量的形状。kernel 收到的是 manifest 声明的形状,所需的 layout 由 kernel 在自己的调用包装中转换。

代码与 manifest 描述同一件事时,TileOPs 与后端都以 manifest 为准。输出 dtype、形状规则与参数类型由 manifest 规定,kernel 不改写它们。kernel 无法满足 manifest 的规定时抛出异常。异常信息应写明的内容见[第 8 节](#s8)。

## <a id="s6"></a>6. kernel 的复用

TileOPs 在每个 op 实例上记住 `build_kernel` 的返回值。记忆表的键由四部分组成:

1. 第一部分是本次调用的设备。
2. 第二部分是 builder 按 `signature.inputs` 顺序对每个输入收到的描述(见[第 3 节](#s3))。
3. 第三部分是调用时实例各 manifest 参数的值。
4. 第四部分是实例绑定的 builder。

键相同的两次调用得到同一个 kernel,TileOPs 不再调用 `build_kernel`。键中包含设备,是因为为一块卡编译出的产物可能持有那块卡上的资源,所以同一个 target 的第二块卡会再调用一次 builder。参数被改为该实例没有用过的值时,TileOPs 同样会重新构造 kernel。

后端需要比这个键更细的区分时,由 kernel 在内部处理。后端需要减少重建时,可以在 `build_kernel` 内部另加一层缓存,复用 kernel 对象或编译产物(见 [4.2 节](#s4-2))。被复用的对象必须适用于本次调用的设备与参数。

`tests/test_memoization.py` 检查了这条规则,其中包括键的实际结构:

```python
device, x, weight, _params, builder = key
assert device.type == "cpu"
assert (x.dtype, x.shape) == (torch.float16, (4, 64))          # x 在前
assert (weight.dtype, weight.shape) == (torch.float16, (64,))  # weight 在后
assert builder is build_rms_norm
# 不传入 weight 时,key[2] 为 None
```

## <a id="s7"></a>7. target 的选择

### <a id="s7-1"></a>7.1 选择顺序

op 实例按以下顺序确定 target:

1. 实例优先使用构造参数 `target=`(仅限关键字)指定的 target。TileOPs 按指定的名字使用这个 target,不检查它是否认领调用设备。
2. 构造参数没有指定 target 时,实例使用 `set_default_target` 设置的进程默认值。
3. 前两项都没有指定 target 时,TileOPs 调用各 target 的 `detect` 判断调用设备的归属:
    - 没有 target 认领时,op 使用仓内实现;
    - 恰有一个 target 认领时,这个 target 服务该 op;
    - 多个 target 认领时,TileOPs 抛出 `AmbiguousTargetError`,调用方需要用 `target=` 指定其中一个。

实例在第一次需要执行实现的调用中绑定 target。这次调用失败时,绑定被撤销;调用成功后,target 不再改变。因此进程默认值只影响尚未绑定 target 的实例。

以下函数用于在调试时查看和调整 target 的选择,后端作者不需要调用它们:

```python
from tileops.backend import (
    BUILTIN, registered_targets, set_default_target, default_target, load_failures,
)

registered_targets()                 # ['torch_cpu']
registered_targets("RMSNormFwdOp")   # ['torch_cpu']
default_target()                     # None:未设置进程默认值,由设备探测决定
set_default_target("torch_cpu")      # 设置进程默认值,优先于设备探测
set_default_target(BUILTIN)          # 对尚未绑定 target 的实例关闭替换
set_default_target(None)             # 清除进程默认值,恢复设备探测
```

`op.serving_target` 返回实例绑定的 target:尚未绑定时为 `None`,由外部 builder 执行时为 target 名,执行 op 自己的实现时为 `BUILTIN`。没有注册 builder 的组合 op 返回 `BUILTIN`,它的子 op 各自绑定 target,因此调用方需要分别查询各个子 op 的 `serving_target`。`op._entries_built(<interface>)` 返回实例已构造的 kernel。

### <a id="s7-2"></a>7.2 选中 target 后 op 的三种状态

一个外部 target 被选中后,它服务的 op 处于以下三种状态之一:

| 状态 | 结果 |
| --- | --- |
| 这个 target 为该 op 注册了 builder,包括组合 op | 整个 op 在这个 target 上执行 |
| 这个 target 没有为该 op 注册 builder,且该 op 自己构造 kernel | 抛出 `OpNotServedError`,指出这个 target 没有为该 op 注册 builder |
| 这个 target 没有为该 op 注册 builder,且该 op 是组合 op | op 运行它的组合,每个子 op 各自选择 target |

第二种状态抛出异常,TileOPs 不退回仓内实现。TileOPs 按选定 target 的注册结果执行,该 target 缺少 builder 时就报错。外部 target 认领的设备常常是仓内 kernel 无法启动的硬件;在这类设备上退回仓内实现,只会把「该 target 没有实现这个 op」这个明确的错误换成一次难以理解的启动失败。

因此,目标模型执行路径上每一个自己构造 kernel 的 op 都需要后端注册 builder。op 内部如何选择仓内 kernel 不影响后端,因为记忆表的键只取自调用本身、实例的参数与 builder。

### <a id="s7-3"></a>7.3 target 确定之前的硬件查询

op 层在 target 确定之前不查询与特定硬件绑定的信息,例如 CUDA 的 SM 版本。如果 op 层查询这类信息,在没有对应驱动的机器上,调用会在到达 `build_kernel` 之前失败,而失败的原因与后端无关。本仓库的全部测试在没有 GPU 的机器上运行,没有跳过的用例,以此检查这一条。

如果 op 层违反这条规则,失败时调用栈停在 TileOPs 内部,不在后端的 `build_kernel` 中。这类失败需要在 TileOPs 中修复,报告问题的人应在报告中附上调用栈。

## <a id="s8"></a>8. 错误信息

后端抛出的异常信息应写明两件事:

1. 异常信息说明哪一项要求没有满足:dtype、形状、arch、没有可用的实现,或编译失败。
2. 异常信息给出实际收到的值。

只写「不支持」的错误信息无法用于诊断。

TileOPs 自身的错误信息如下,均在 TileOPs main 上实测得到。

target 没有为某个 op 注册 builder 时,TileOPs 报告:

```
OpNotServedError: target 'torch_cpu' registers no kernel builder for SoftmaxFwdOp;
targets that do: []. There is no fall back to the in-tree implementation: those kernels
do not run on this target's devices.
```

`OpNotServedError` 是 `OpNotAvailableError` 的子类。后端为该 op 编写并注册 builder 之后,这个错误就不再出现。

调用方指定的 target 没有被任何后端注册时,TileOPs 报告:

```
UnknownTargetError: no backend registered target 'nope'; known targets: ['torch_cpu']
```

这个错误的原因是后端包没有安装成功,或者 target 名拼写错误。`tileops.backend.registered_targets()` 列出实际注册的 target。

调用方用 `target=BUILTIN` 强制使用仓内实现时,TileOPs 报告:

```
OpNotAvailableError: RMSNormFwdOp's in-tree kernels do not run on cpu; known targets for this op: ['torch_cpu']
```

`BUILTIN` 显式绕过后端,而仓内实现无法在 CPU 张量上运行。[7.2 节](#s7-2)规定不退回仓内实现,就是为了避免这种失败。

后端导入失败,或者注册时抛出异常时,TileOPs 跳过这个后端,发出 `RuntimeWarning`,并把原因记入 `load_failures()`。单个损坏的后端不会使 TileOPs 无法导入。注册中途抛出异常时,这个后端已注册的内容全部撤销,注册表中不会留下只注册了一部分的 target。

`BUILDERS` 的键拼写错误属于这种情况:对 manifest 中不存在的键,`register_kernel_builder` 抛出 `BackendError`。`load_failures()` 列出这些失败的原因:

```python
from tileops.backend import load_failures
print(load_failures())
```

## <a id="s9"></a>9. 运行测试

测试需要一个已经安装 `tileops` 的环境:

```bash
pip install -e .          # 已经安装 tileops 时加 --no-deps
python -m pytest -q       # 在有 GPU 与没有 GPU 的机器上都全部通过,见 7.3 节
```

测试也可以在 TileOPs 的 dev 镜像中运行,同样不需要修改 TileOPs。以下命令假设 TileOPs 仓库与本仓库位于同一目录下:

```bash
docker run --rm --gpus all -v "$PWD/..":/work -w /work \
  ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16 \
  bash -lc 'pip install -e /work/TileOPs --no-deps -q &&
            pip install -e /work/tileops-backend-example --no-deps -q &&
            cd /work/tileops-backend-example && python -m pytest -q'
```

本包的依赖列表有意不包含 `tileops`。本包扩展的是一个已经存在的 TileOPs 安装。依赖中写出版本下限时,pip 可能解析到早于 `tileops.backend` 的发行版,替换掉已有的安装。这时本包导入 `tileops.backend` 失败,看起来像是后端损坏,实际原因是 TileOPs 版本过旧。本包要求的 TileOPs 版本必须包含 `tileops.backend`。

## <a id="s10"></a>10. 不支持的情形

| 情形 | 原因 |
| --- | --- |
| 同一个 target 由多个后端提供 | 一个 target 对应一套 kernel 和一个提供者。重复注册同一个 `(op, target)` 会报错,因为这说明安装了两个都声称提供该 target 的包 |
| 后端改变 op 输入或输出的形状约定,或替调用方还原输出 | 输入与输出的形状由 manifest 规定,输出的还原由 op 层完成(见[第 5 节](#s5)),两者对所有 target 相同。kernel 在内部转换 layout;约定本身的修改在 op 层对所有 target 一起进行 |
| 一次调用跨多个设备 | 除 manifest 声明为 `device: cpu` 的张量外,所有输入都在同一个设备上 |
| 调用方提供 workspace 或显式的流 | 后端只需要当前流,而 torch 的当前流是隐式的 |
| 与 autograd 联动 | 这条调用链服务于推理,前向与反向各是独立的 op |
| 改用另一个 target | 选定的 target 没有实现某个 op 时,TileOPs 报错,不改用其他 target 执行 |

## <a id="s11"></a>11. 作为模板使用

后端作者以本仓库为模板编写新后端时,按以下步骤进行:

1. 新后端的代码以本仓库的副本为基础。包名 `tileops_cpu` 改为 `tileops_<硬件名>`,`target.py` 中的 target 名改为新后端的名字。
2. `target.py` 中的 `detect` 改为认领目标硬件的设备类型。
3. 第一个要接管的 op 写在新建的 `ops/<名字>.py` 中。kernel 在构造时编译,在 `__call__` 中启动;builder 按该 op 的 manifest 签名编写。
4. `ops/__init__.py` 的 `BUILDERS` 为这个 op 增加一行,键使用 manifest 中的键。
5. `tests/` 中的五个测试文件可以沿用,需要修改三处:
    1. 测试中的包名、target 名、op 与 kernel 的类名改为新后端对应的名字。
    2. 测试创建张量的设备与断言中的设备类型改为目标硬件对应的值。
    3. 特定于某个 op 或 kernel 的断言按新的实现调整。
6. 其余的 op 按第 3、4 步逐个加入。后端需要覆盖哪些 op,由 [7.2 节](#s7-2)规定。
