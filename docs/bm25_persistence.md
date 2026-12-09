# BM25 持久化

```cpp
// 构建完成后保存
hypervec::BM25InvertedIndex index;
hypervec::TextToSparse text;

// AddDocument、index.Add 等构建操作……

index.Save("/data/indexes/demo.bm25", &text);

// 重启后直接恢复
hypervec::BM25InvertedIndex loaded_index;
hypervec::TextToSparse loaded_text;

loaded_index.Load("/data/indexes/demo.bm25", &loaded_text);

auto query = loaded_text.QueryToSparse({"坐标轴", "曲线"});

hypervec::SparseSearchParameters params;
params.bm25 = {1.2f, 0.75f, loaded_text.Avgdl()};

float scores[10];
hypervec::idx_t labels[10];
loaded_index.Search(query, 10, scores, labels, &params);
```
