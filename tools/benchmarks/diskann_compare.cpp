#include <index/diskann/index_diskann.h>
#include <index/flat/index_flat.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
int main(int argc, char** argv) {
  constexpr int n=5000, d=64, nq=500, k=10;
  omp_set_num_threads(argc > 1 ? std::stoi(argv[1]) : 1);
  std::mt19937 rng(42); std::normal_distribution<float> normal;
  std::vector<float> xb(n*d), xq(nq*d);
  for(auto& v:xb) v=normal(rng); for(auto& v:xq) v=normal(rng);
  hypervec::IndexFlatL2 exact(d); exact.Add(n,xb.data());
  std::vector<float> dist(nq*k), truth_dist(nq*k);
  std::vector<hypervec::idx_t> labels(nq*k), truth(nq*k);
  exact.Search(nq,xq.data(),k,truth_dist.data(),truth.data());
  hypervec::DiskAnnIndexOptions options; options.search_width=64;
  hypervec::IndexDiskANNFlat index(d,hypervec::kMetricL2,options);
  auto begin=std::chrono::steady_clock::now(); index.Build(n,xb.data());
  double build=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
  index.Search(nq,xq.data(),k,dist.data(),labels.data());
  begin=std::chrono::steady_clock::now();
  for(int rep=0;rep<5;++rep) index.Search(nq,xq.data(),k,dist.data(),labels.data());
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
  int hits=0;
  for(int q=0;q<nq;++q) for(int j=0;j<k;++j)
    hits+=std::find(truth.begin()+q*k,truth.begin()+(q+1)*k,labels[q*k+j]) != truth.begin()+(q+1)*k;
  std::cout << "threads=" << omp_get_max_threads() << " build_s=" << build << " recall@10=" << double(hits)/(nq*k) << " qps=" << nq*5/seconds << '\n';
}
