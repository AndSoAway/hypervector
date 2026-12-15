# IndexKDTree

基于 FLANN 风格**随机化多棵 KD-tree + best-bin-first 检索**的近似 k 近邻索引,支持 L2 距离。
构建 `num_trees` 棵相互独立的随机树(每棵在方差最大的若干维中随机选切分轴),检索时跨所有树
共享一个全局优先队列,始终优先展开离 query 最近的分支。相比单棵 KD-tree,在高维(如 128 维)
下同等召回率的吞吐显著更高。

检索由 `max_checks` 预算控制(跨所有树累计检查的叶节点总数):越大召回越高、越慢。
返回的距离是 **L2 距离的平方**;结果不足 k 个时尾部填 `label=-1` / `distance=FLT_MAX`。

## C++ 接口

```cpp
#include <index/kdtree/index_kdtree.h>

hypervec::IndexKDTree kd(d);                              // leaf_size=16, num_trees=4
// hypervec::IndexKDTree kd(d, hypervec::kMetricL2, 16, 8); // 自定义 leaf_size / 树数

kd.Add(n, xb);     // xb: n*d 的 row-major float;可多次 Add
kd.BuildTree();    // Add 之后、Search 之前必须调一次,否则 Search 抛异常

std::vector<float>           dis(nq * k);   // 距离平方
std::vector<hypervec::idx_t> lab(nq * k);   // 标签,idx_t = int64_t

hypervec::KDTreeSearchParameters sp;
sp.max_checks = 3000;                       // 检索预算;<=0 用默认(num_trees * 128)
kd.Search(nq, xq, k, dis.data(), lab.data(), &sp);
// query i 的第 j 近邻:lab[i*k + j],距离² = dis[i*k + j]
```

`num_trees` 越多、`max_checks` 越大,召回越高,但构建/检索更慢、内存更大。调参时固定 `num_trees`
(常用 4),扫 `max_checks` 找召回/吞吐的平衡点。

持久化走通用入口(fourcc `"IKDr"`,须在 `BuildTree` 之后):

```cpp
hypervec::WriteIndex(&kd, "idx.hypervec");
std::unique_ptr<hypervec::Index> p(hypervec::ReadIndex("idx.hypervec"));
auto* kd2 = dynamic_cast<hypervec::IndexKDTree*>(p.get());  // 读回即可 Search,无需重建树
```

限制:只支持 `kMetricL2`;不支持 `SearchParameters::sel`(IDSelector);再次 `Add` 后需重新 `BuildTree()`。

## Python 接口

```python
import hypervec

idx = hypervec.IndexKDTree(d)              # 或 IndexKDTree(d, hypervec.kMetricL2, 16, 8)
idx.add(xb)                                # xb: (n, d) C-contiguous float32
idx.BuildTree()
D, I = idx.search(xq, k)                   # 返回 (D, I),各 (nq, k)

hypervec.write_index(idx, "idx.hypervec")
idx2 = hypervec.read_index("idx.hypervec")
```

构建 Python 扩展需要 CMake ≥ 3.17。

## 测试

测试文件:`test/unit_tests/cpp/test_index_kdtree.cpp`,与 `IndexFlatL2` 暴力结果对比召回率,
覆盖低维/高维召回阈值、持久化往返、未建树报错、n<k 与空索引边界。

随库构建运行:

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
make -j"$(nproc)" hypervec_test
./test/unit_tests/cpp/hypervec_test --gtest_filter='IndexKDTree.*'
```

或独立编译(GT = 本地 gtest 前缀,含 `include/` 与 `lib/`):

```bash
cmake .. -DBUILD_TESTING=OFF && make -j"$(nproc)" hypervec   # 产物 build/src/libhypervec.a
g++ -std=c++2a -O2 -fopenmp \
  -I <repo>/src/include -I <repo>/src -I $GT/include \
  <repo>/test/unit_tests/cpp/test_index_kdtree.cpp <repo>/build/src/libhypervec.a \
  -L $GT/lib -lgtest -lgtest_main -lopenblas -llapack -Wl,-rpath,$GT/lib -o /tmp/kd_test
/tmp/kd_test
```
