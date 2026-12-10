# hv-hnsw 合并

来源为本机 `/root/hv-hnsw` 源码快照，该目录没有 Git 历史。本次在
`feat/opq-lsh-integration` 上合并 HNSW 及其必要图组件，保留现有目录和
OPQ/LSH、BM25、KDTree、PQ/LVQ、HTTP/gRPC 实现。

## 保留的接口与行为

- 现有构造函数、`fourcc()` / `write_body()` 持久化机制及索引类型标识不变。
- LVQ 保留原来的 `nlocal` 参数、量化实现与编码格式。
- 普通 HNSW 的 `build_threads=0` 使用 OpenMP 线程数，保留默认并行建图。
  HNSW-PQ/LVQ 默认 `build_threads=1`，保留原来的串行建图；可显式调整。
- PQ/LVQ 仍保留建图用原始向量；Freeze 或加载后仍禁止追加，Reset 不复活原始存储。
- 空的 PQ/LVQ 反序列化对象仍允许 Reset。
- `Search()` 和 `GetDistanceComputer()` 保持原有相似度评分方向：
  IP/Jaccard 返回负相似度，按从小到大排列。原有 RangeSearch 和 Search1 仍转发到存储执行全量检索。新增的
  SearchLevel0、RangeSearchGraph 和 Search1Graph
  使用公开度量方向；两个 Graph 方法明确采用近似图检索。
- 保留 `SearchFromCandidates` 原有参数入口，通过转发接入新版实现。

## 合并的功能

追加操作对编码存储、图链接和随机状态提供失败回滚；单查询复用线程本地
visited 缓存；新增显式并行建图参数、打乱插入顺序、图链接修剪和重排操作。
保留批量 OpenMP 搜索，增加可选 compact visited 表与 L2 剪枝缓存。

`shuffled_insert_order=true` 使用新版按层分组、固定种子的打乱插入顺序，
因此重新建图后的图形和近似检索结果可能与旧版不同。已有索引文件不需要重建。

必要的图存储、图搜索和验证组件位于 `src/index/graph` 及对应头文件目录。
旧 `index/hnsw/visited_table.h` 仍可包含，原实现文件路径也保留。
编译器支持标准 span 时使用标准类型；旧 C++20 库使用只读视图兼容层。

## 使用

```cpp
hypervec::IndexHNSWFlat index(d, M, hypervec::kMetricL2);
index.build_threads = 8;
index.Add(n, vectors);
// 可选缓存。支持的 CPU 和 float32 L2 存储上用于保守候选过滤。
index.PrepareL2Pruning();
```

```python
index = hypervec.IndexHNSWFlat(d, M, hypervec.kMetricL2)
index.build_threads = 8
index.add(vectors[:split])
index.add(vectors[split:])
index.PrepareL2Pruning()
```

Python 的 Flat/PQ/LVQ HNSW 绑定增加 build_threads 和 shuffled_insert_order。
升级后需要重编 C++ 库和 Python 扩展。HTTP/gRPC 的索引配置未修改。

兼容性验证使用合并前生成的 Flat-L2、Flat-IP、HNSW-PQ、HNSW-LVQ 文件，
比较恢复后的 ID、分数以及追加/冻结行为；自动测试覆盖多批次追加、并行失败
回滚、图重排、旧评分方向、compact visited 扩容以及可选 L2 缓存。
