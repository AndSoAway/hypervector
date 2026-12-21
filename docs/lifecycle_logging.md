# 索引生命周期日志

HyperVec 提供默认关闭（仅输出 WARN/ERROR）的轻量级生命周期日志，用于开发调试、集成联调以及第三方测试中的过程记录。

## 设计约束

- **默认静默**：默认级别为 `warn`。正常加载、查询和释放不产生任何输出，不改变现有工具的结果格式与性能测试行为。
- **日志走 stderr 或文件**：日志只写入 stderr（或 `HYPERVEC_LOG_FILE` 指定的文件），不会污染 stdout 的机器可读结果。
- **不进入热循环**：`index_search` 只在一次 `Search` 调用结束时记录一条汇总，不在候选遍历或单条查询内打印。
- **线程安全且不抛异常**：每条日志在互斥保护下完整输出一行，嵌套格式的换行转义为 `\n`；日志失败不影响索引操作和析构。

## 开关方式

| 方式 | 说明 |
|---|---|
| 环境变量 `HYPERVEC_LOG_LEVEL` | `off`、`error`、`warn`（默认）、`info`、`debug`，大小写不敏感 |
| 环境变量 `HYPERVEC_LOG_FILE` | 追加写入指定文件；未设置或打开失败时回退到 stderr |
| C++ API | `hypervec::SetLogLevel`、`GetLogLevel`、`ParseLogLevel`、`SetLogHandler`、`LogWrite` |
| Python API | `set_log_level("info")` / `get_log_level()`（`hypervec` SWIG 模块） |
| 服务层 | `hypervec.server` 的 Python `logging` 配置，记录 collection 级加载、查询与释放事件 |

## 输出格式

每行日志格式固定：

```
[YYYY-MM-DD HH:MM:SS.mmm] [level] [hypervec] event=<name> status=<success|failure> ...
```

示例：

```text
[2026-12-19 16:23:10.656] [info] [hypervec] event=index_save status=success type=IndexFlatL2 path=/tmp/flat.index dimension=16 vectors=200 metric=l2 io_flags=0x0 elapsed_ms=0.056
[2026-12-19 16:23:10.681] [info] [hypervec] event=index_load status=success type=IndexFlatL2 path=/tmp/flat.index dimension=16 vectors=200 metric=l2 io_flags=0x0 elapsed_ms=0.104
[2026-12-19 16:23:10.729] [info] [hypervec] event=index_search status=success type=IndexFlatL2 queries=10 k=3 elapsed_ms=48.568
[2026-12-19 16:23:10.729] [info] [hypervec] event=index_release status=success type=index dimension=16 vectors=200 metric=1
```

## 事件列表

| `event` | 触发位置 | 关键字段 |
|---|---|---|
| `index_load` | `ReadIndex`（仅最外层调用；嵌套包装索引不重复记录） | `type`、`path`、`dimension`、`vectors`、`metric`、`io_flags`、`elapsed_ms` |
| `index_search` | Python 绑定（SWIG）及集合服务 `search` | `type`/`collection`、`queries`、`k`/`limit`、`elapsed_ms` |
| `index_save` | `WriteIndex`（仅最外层调用） | `type`、`path`、`dimension`、`vectors`、`metric`、`io_flags`、`elapsed_ms` |
| `index_release` | `Index::~Index()`；服务层 `close_collection`、`purge_collection_data` | `dimension`、`vectors`（核心析构）或 `collection`、`reason`（服务层） |

失败事件使用 `status=failure`，并附带 `code` 与 `reason`：

```text
[2026-12-19 16:23:10.700] [error] [hypervec] event=index_load status=failure path=/tmp/missing.index io_flags=0x0 code=io_error reason=... elapsed_ms=0.012
```

`code` 为日志侧的粗分类（`dimension_mismatch`、`not_trained`、`unknown_parameter`、`unknown_index_type`、`corrupt_index`、`io_error`、`unsupported`、`invalid_argument`、`internal_error`），不替代接口返回的异常信息。

## 注意事项

- 核心库析构事件由 `Index::~Index()` 发出，此时 C++ 虚析构已进入基类，因此 `type` 字段固定为 `index`；加载、保存和查询事件仍携带具体 `type`（如 `IndexHNSWFlat`）。需要带集合名的释放记录可查看服务层 `hypervec.server` 日志。
- 性能测试或批量服务场景可将级别设为 `warn`/`off`，或重定向 `HYPERVEC_LOG_FILE` 单独归档。
