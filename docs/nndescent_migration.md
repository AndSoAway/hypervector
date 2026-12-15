# NNDescent 迁入

源码来自本机可访问的 hypervector-dev 快照：
`/data/gudongtian/builds/hnsw-20m-20261108/source/hypervector-dev`。
NNDescent 实现与 `/data/hv-hnsw-unified-8526bb5/src` 中对应文件一致。

截图中批量查询循环对应的源码已经使用 `schedule(dynamic)`，迁入时保留。
算法主体未改写；适配仅涉及当前工具链的 Span 类型、已有索引接口和持久化入口。

- `src/index/nndescent` 与对应头文件目录：NNDescent 索引。
- `src/index/graph/nn_descent_builder.cpp`、`neighbor_pruner.cpp` 及对应头文件：必要的建图依赖。
- 复用当前图存储、图搜索、FlatQuantizer 和 InMemoryCodeStore。
- `src/persistence/nndescent_io.cpp`：沿用原 `INNf` 文件标识及编码布局。

NNDescent 是批量建图索引，调用 Build / build；Add 会报错。需要重建时先 Reset。
Flat 版本支持保存/恢复，包括空索引；建图统计和 build_threads 不写入文件，
恢复后建图线程数为默认值 1。现有 Index 基类没有 Build 接口，因此 Build
保留在新增的 IndexNNDescent 类中，未修改现有 C++ 基类协议。

```cpp
#include <index/nndescent/index_nndescent.h>
#include <persistence/index_io.h>

hypervec::NNDescentIndexOptions options;
options.max_degree = 32;
options.build_threads = 4;
hypervec::IndexNNDescentFlat index(d, hypervec::kMetricL2, options);
index.Build(n, vectors);
hypervec::SearchParametersNNDescent params;
params.ef_search = 64;
index.Search(nq, queries, k, distances, labels, &params);
hypervec::WriteIndex(&index, "nndescent.index");
```

```python
options = hypervec.NNDescentIndexOptions()
options.max_degree = 32
options.build_threads = 4
index = hypervec.IndexNNDescentFlat(d, hypervec.kMetricL2, options)
index.build(vectors)
distances, ids = index.search_with_params(queries, k, {"ef_search": 64})
hypervec.write_index(index, "nndescent.index")
restored = hypervec.read_index("nndescent.index")
restored.Reset()
restored.build(vectors)
```

Python build 方法仅用于 NNDescent；其他现有索引继续使用 train/add。
NNDescent 的内积搜索按原算法返回正内积，与保留旧评分方向的 HNSW 独立。

验证包括原始 builder 与持久化测试、不同 OpenMP 查询线程数下的 L2/IP
搜索及 ID 过滤一致性、Python 建图/保存/恢复/重建，以及现有功能完整回归。
