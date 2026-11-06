from pathlib import Path
from gauss_filter import gaussian_filter
from median_filter import median_filter

def main():
    root = Path(__file__).resolve().parent.parent
    output = root / 'ex2/out'
    output.mkdir(parents=True, exist_ok=True)
    imgs = ["gaussian-noise", "salt-pepper-noise",
            "ckt_board_saltpep_prob_pt05", "ckt-board-gauss-var-400"]
    for name in imgs:
        in_path = root / f"实验图片2/{name}.tif"
        size, sigma, median_size = (7, 1.1, 7) if name == "gaussian-noise" else (5, 1.5, 5)
        gaussian_filter(in_path, output / f"{name}_gaussian_filter.tif", size, sigma)
        median_filter(in_path, output / f"{name}_median_filter.tif", median_size)


if __name__ == '__main__':
    main()
