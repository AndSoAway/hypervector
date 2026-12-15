# 本地 DiskANN 选择与集成

2026-12-15 检查 /root 与 /data 的 DiskANN 源码副本。来源是 HyperVec 自身的 DiskANN 实现，不是 Microsoft DiskANN 发布版本。

选择 /root/hv-hnsw 的线程复用版本。原始 index_diskann.cpp SHA-256：fdfd52b449ed712b54f2e57d4656180bbf3830ea0104eb532cd5c1d2a594b111。同版也位于 /root/hnsw-ef-sweep.1GTww0/src、/data/hv-hnsw-unified-8526bb5/src 等目录。相比旧查询路径，它为每个 OpenMP 线程复用 visited table，并支持 Vamana 并行构建。

/root/HV-HNSW-Final-NoPrune/a883778 和多份 OPQ 实验副本仍逐查询创建 visited table。/data/eval_intel_nsw_ftsrc_b2450a1.gSRoaLag/source 另有全驻留页缓存与跳过图校验选项；已有大规模记录，但配置依赖大量内存，且没有与当前版本同条件比较，本次未采用实验开关。不能据此宣称当前版本在所有数据和硬件上最佳。

## 同条件验证

tools/benchmarks/diskann_compare.cpp：种子 42，5000 个 64 维向量，500 个查询，k=10，search_width=64，5 轮查询；GCC 11 Release，OpenBLAS 单线程。旧路径对照仅替换查询循环，构图和缓存相同。

| 查询路径 | 线程 | recall@10 | QPS |
|---|---:|---:|---:|
| 旧逐查询分配 | 1 | 0.9386 | 10717.7 |
| 线程复用 | 1 | 0.9386 | 10507.0 |
| 旧逐查询分配 | 4 | 0.9386 | 10751.7 |
| 线程复用 | 4 | 0.9386 | 14038.6 |

4 线程提升约 31%；单线程没有明确优势。这是一次小规模热缓存验证，不代表 SSD 冷缓存或 2000 万向量工作负载。

## 使用

C++ 包含 index/diskann/index_diskann.h，构造 IndexDiskANNFlat 后调用 Build 或 BuildToFile，再使用现有 Search、WriteIndex、ReadIndex。支持平方 L2，静态构建，不支持增量 Add；Vamana 是内部构图组件。

Python 扩展提供 DiskAnnIndexOptions 和 IndexDiskANNFlat，构造后调用 index.build(vectors)、index.search(queries, k)，可通过 write_index/read_index 持久化。输入为连续二维 float32 数组；options.search_width 控制搜索宽度，options.build_threads 控制构图线程。

默认 Build 使用内存节点后端；options.node_data_path 或 C++ BuildToFile 使用文件后端。持久化包含节点数据，读取后使用内存后端，不是直接 mmap SSD 索引。适配本仓库 fourcc/write_body，保留结构与可达性校验，并验证原始向量与遍历码一致。图搜索 visited table 独立命名，避免与 HNSW 冲突。

需要支持 C++20 span 的编译器（本地 GCC 11）；Python 构建需要 CMake >=3.17。验证通过 66 项 DiskANN、图搜索、剪枝、构图、分页和随机读 C++ 测试，以及 Python build/search/持久化往返测试。当前集成提供库接口，服务端 collection 的索引类型注册尚未添加。
