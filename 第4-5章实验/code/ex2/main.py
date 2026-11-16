import os

from src.adaptive_median_filter import adaptive_median_filter
from src.median_filter import median_filter


def main():
    in_path = "第4-5章实验/实验图片3/ckt_saltpep_prob_pt25.tif"
    out_dir = "第4-5章实验/code/ex2/out"
    os.makedirs(out_dir, exist_ok=True)
    median_filter(in_path, f"{out_dir}/ckt_median_7.tif", kernel_size=7)
    adaptive_median_filter(
        in_path, f"{out_dir}/ckt_adaptive_median_7.tif", max_size=7
    )
    print(f"Saved results: {out_dir}")


if __name__ == "__main__":
    main()
