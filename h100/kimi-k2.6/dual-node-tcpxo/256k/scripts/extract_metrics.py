import json
import glob
import sys
import os

def extract(files):
    for f in files:
        data = json.load(open(f))
        ttfts = sorted(data["ttfts"])
        itls = sorted([item for sublist in data["itls"] for item in sublist])
        print(f"File: {f}")
        print(f"Mean TTFT: {sum(ttfts)/max(len(ttfts),1):.2f}s")
        print(f"P50 ITL: {itls[int(len(itls)*0.5)]*1000:.2f}ms" if itls else "P50 ITL: N/A")
        print(f"P99 ITL: {itls[int(len(itls)*0.99)]*1000:.2f}ms" if itls else "P99 ITL: N/A")
        print(f"Output Tok Thru: {data.get('output_throughput', 0):.2f} tok/s")
        print(f"Total Tok Thru: {data.get('total_token_throughput', 0):.2f} tok/s")
        print("-" * 30)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "remote":
        files = glob.glob("/tmp/256k_eagle3_tcpxo_conc8_2000tok_*/res_ctx256k_eagle3_ratio0.00_conc8.json")
        extract(sorted(files, key=os.path.getctime))
    else:
        extract(["/usr/local/google/home/jawadamin/Repos/crwd-benchmarking-recipes/h100/kimi-k2.6/dual-node/256k/results/256k_eagle3_dual_node_sweep_20260717_161640/res_ctx256k_eagle3_ratio0.00_conc8.json"])
