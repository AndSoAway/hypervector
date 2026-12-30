# OPQ 与 LSH

迁入来源：`/home/gudongtian/hyper整合` 的 `2e13fcd` 及其未提交 OPQ/LSH 修改。
本次仅加入两个算法及必要依赖，保留原有 BM25、KDTree、HNSW 和服务结构。

## 目录

- `src/index/lsh/`、`src/include/index/lsh/`：随机超平面 LSH。
- `src/index/opq/`、`src/include/index/opq/`：OPQ 旋转及向量变换。
- `src/index/pretransform/`、对应头文件目录：拥有变换和内部索引的包装器。
- `src/quantization/quantizer.cpp`、对应头文件：LSH 使用的 float32 编码存储；现有 PQ/LVQ 实现不变。
- `src/persistence/opq_lsh_io.cpp`：两个索引的持久化适配。

## C++

```cpp
#include <index/lsh/index_lsh.h>
#include <index/opq/opq_matrix.h>
#include <persistence/index_io.h>

// LSH 仅支持内积，保留原始 float32 向量，对哈希候选精确评分。
hypervec::LSHIndexOptions options;
options.table_count = 8;
options.bits_per_table = 16;
options.probe_count = 4;
hypervec::IndexLSH lsh(d, hypervec::kMetricInnerProduct, options);
lsh.Add(n, vectors);
hypervec::SearchParametersLSH lsh_params;
lsh_params.use_score_filter = true;
lsh.Search(nq, queries, k, distances, labels, &lsh_params);

// 独立 OPQ 算子：内部使用 OPQ 旋转 + 非残差 IVF-PQ，使用 L2；
// d 必须能被 m_pq 整除。
hypervec::OPQIndexOptions opq_options;
opq_options.nlist = nlist;
opq_options.m_pq = m;
opq_options.nbits = nbits;
opq_options.opq_iterations = 8;
opq_options.opq_training_rows = 16384;
hypervec::IndexOPQ opq(d, opq_options);
opq.Train(n, vectors);
opq.Add(n, vectors);
hypervec::IVFSearchParameters params;
params.nprobe = 8;
opq.Search(nq, queries, k, distances, labels, &params);
hypervec::WriteIndex(&opq, "opq.index");
auto restored = hypervec::ReadIndexUp("opq.index");
```

OPQ 每次更新训练临时 PQ，再通过 LAPACK SVD 求正交旋转。训练行数至少为
`2^nbits`，也应足够训练 `nlist` 个粗聚类中心。`opq_training_rows`（对应
`OPQMatrix::parameters.max_training_rows`）控制旋转训练采样量，不会减少最终
加入索引的向量数。`opq` 现在作为独立算子写入 `IOPQ` 格式；旧的通用
`IndexPreTransform` 仍保留 `IPTr` 持久化，用于兼容已有文件。

## Python

```python
import hypervec

options = hypervec.LSHIndexOptions()
options.table_count = 8
options.bits_per_table = 16
options.probe_count = 4
lsh = hypervec.IndexLSH(d, hypervec.kMetricInnerProduct, options)
lsh.add(vectors)
scores, ids = lsh.search_with_params(
    queries, k, {"probe_count": 4, "use_score_filter": True, "min_table_hits": 1}
)

opq = hypervec.make_opq_index(d, m, nbits, nlist)
opq.train(vectors)
opq.add(vectors)
distances, ids = opq.search_with_params(queries, k, {"nprobe": 8})
hypervec.write_index(opq, "opq.index")
restored = hypervec.read_index("opq.index")
```

Python `make_opq_index` 返回 `IndexOPQ`，搜索时传入 `{"nprobe": ...}` 即可调用
OPQ 内部的 IVF 路由；两个索引通过现有绑定使用，本次不扩展 HTTP/gRPC 的索引
类型配置。

LSH 按角度相似性生成候选，返回候选的原始内积；有限探测不保证召回全部
内积近邻。`candidate_limit=0` 表示不限制精确评分数量，`min_table_hits`
提高时可能返回不足 k 个结果。余弦检索应先自行归一化数据与查询。
`use_score_filter` 保守排除无法进入当前结果集的候选；NUMA 副本为可选缓存。

两个索引支持保存、恢复和恢复后追加。OPQ 保存已训练旋转、PQ 训练参数、
采样行数配置和内部 IVF-PQ 索引；恢复后保留原配置。
